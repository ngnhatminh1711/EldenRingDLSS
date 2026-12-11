// SPDX-License-Identifier: MIT
#include "rcas.hpp"

#include "d3d12_util.hpp"
#include "dred.hpp"
#include "kRcasCs.h"

#include <algorithm>

namespace erdlss {
namespace {

constexpr uint32_t kFallbackSlots = 64;  // 32 dispatches of 2 descriptors (SRV + UAV)

DXGI_FORMAT UavViewFormat(DXGI_FORMAT fmt) {
  switch (fmt) {
    case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
    case DXGI_FORMAT_R8G8B8A8_TYPELESS: return DXGI_FORMAT_R8G8B8A8_UNORM;
    case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
    case DXGI_FORMAT_B8G8R8A8_TYPELESS: return DXGI_FORMAT_B8G8R8A8_UNORM;
    case DXGI_FORMAT_R16G16B16A16_TYPELESS: return DXGI_FORMAT_R16G16B16A16_FLOAT;
    case DXGI_FORMAT_R10G10B10A2_TYPELESS: return DXGI_FORMAT_R10G10B10A2_UNORM;
    default: return fmt;
  }
}

bool SupportsUavFormat(DXGI_FORMAT fmt) {
  switch (UavViewFormat(fmt)) {
    case DXGI_FORMAT_R16G16B16A16_FLOAT:
    case DXGI_FORMAT_R11G11B10_FLOAT:
    case DXGI_FORMAT_R10G10B10A2_UNORM:
    case DXGI_FORMAT_R8G8B8A8_UNORM:
    case DXGI_FORMAT_B8G8R8A8_UNORM: return true;
    default: return false;
  }
}

}  // namespace

bool Rcas::Init(ID3D12Device* device, SharedSrvRing* shared_ring) {
  if (pso_ != nullptr) return true;
  device_ = device;
  shared_ring_ = shared_ring;

  D3D12_DESCRIPTOR_RANGE ranges[2] = {};
  ranges[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
  ranges[0].NumDescriptors = 1;
  ranges[0].BaseShaderRegister = 0;
  ranges[0].OffsetInDescriptorsFromTableStart = 0;
  ranges[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
  ranges[1].NumDescriptors = 1;
  ranges[1].BaseShaderRegister = 0;
  ranges[1].OffsetInDescriptorsFromTableStart = 1;

  D3D12_ROOT_PARAMETER params[2] = {};
  params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
  params[0].Constants = {0, 0, 4};  // width, height, sharpness, hdr_mode
  params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
  params[1].DescriptorTable = {2, ranges};
  params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

  D3D12_ROOT_SIGNATURE_DESC rs_desc = {};
  rs_desc.NumParameters = 2;
  rs_desc.pParameters = params;
  ID3DBlob* blob = nullptr;
  ID3DBlob* err = nullptr;
  if (FAILED(D3D12SerializeRootSignature(&rs_desc, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &err))) {
    Release(err);
    status_ = "root signature serialization failed";
    return false;
  }
  Release(err);
  const HRESULT r_rs = device_->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(),
                                                    IID_PPV_ARGS(&rs_));
  blob->Release();
  if (FAILED(r_rs)) {
    status_ = "CreateRootSignature failed";
    return false;
  }

  D3D12_COMPUTE_PIPELINE_STATE_DESC pso_desc = {};
  pso_desc.pRootSignature = rs_;
  pso_desc.CS = {kRcasCs, sizeof(kRcasCs)};
  if (FAILED(device_->CreateComputePipelineState(&pso_desc, IID_PPV_ARGS(&pso_)))) {
    Release(rs_);
    status_ = "CreateComputePipelineState failed";
    return false;
  }

  desc_inc_ = device_->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
  if (shared_ring_ == nullptr || !shared_ring_->ready()) {
    D3D12_DESCRIPTOR_HEAP_DESC hd = {};
    hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    hd.NumDescriptors = kFallbackSlots;
    hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    if (FAILED(device_->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&heap_)))) {
      Release(pso_);
      Release(rs_);
      status_ = "CreateDescriptorHeap failed";
      return false;
    }
  }
  status_ = "ready";
  return true;
}

void Rcas::RetireOutput(uint64_t frame) {
  if (output_ != nullptr) {
    retired_.push_back({output_, frame});
    output_ = nullptr;
    width_ = 0;
    height_ = 0;
    format_ = DXGI_FORMAT_UNKNOWN;
  }
}

void Rcas::Shutdown() {
  Release(output_);
  for (const Retired& r : retired_) r.res->Release();
  retired_.clear();
  Release(heap_);
  Release(pso_);
  Release(rs_);
  device_ = nullptr;
  shared_ring_ = nullptr;
  width_ = height_ = 0;
  format_ = DXGI_FORMAT_UNKNOWN;
  last_used_frame_ = 0;
  last_direct_ = false;
  status_ = "off";
}

uint64_t Rcas::bytes() const {
  if (output_ == nullptr || width_ == 0 || height_ == 0) return 0;
  const uint64_t bpp = (format_ == DXGI_FORMAT_R16G16B16A16_FLOAT) ? 8ull : 4ull;
  return static_cast<uint64_t>(width_) * height_ * bpp;
}

bool Rcas::EnsureOutput(uint32_t width, uint32_t height, DXGI_FORMAT format, uint64_t frame) {
  const DXGI_FORMAT view_fmt = UavViewFormat(format);
  if (!SupportsUavFormat(view_fmt)) return false;
  if (output_ != nullptr && width_ == width && height_ == height && format_ == view_fmt) return true;
  RetireOutput(frame);

  D3D12_HEAP_PROPERTIES hp = {};
  hp.Type = D3D12_HEAP_TYPE_DEFAULT;
  D3D12_RESOURCE_DESC rd = {};
  rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
  rd.Width = width;
  rd.Height = height;
  rd.DepthOrArraySize = 1;
  rd.MipLevels = 1;
  rd.Format = view_fmt;
  rd.SampleDesc.Count = 1;
  rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
  if (FAILED(device_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                              nullptr, IID_PPV_ARGS(&output_)))) {
    output_ = nullptr;
    status_ = "output texture creation failed";
    return false;
  }
  output_->SetName(L"EldenRingDLSS RCAS output");
  width_ = width;
  height_ = height;
  format_ = view_fmt;
  return true;
}

ID3D12Resource* Rcas::Run(ID3D12GraphicsCommandList* cmd, ID3D12Resource* input, uint32_t width, uint32_t height,
                          DXGI_FORMAT format, float sharpness, float exposure, uint64_t frame) {
  if (pso_ == nullptr || cmd == nullptr || input == nullptr || width == 0 || height == 0) return nullptr;
  if (!EnsureOutput(width, height, format, frame)) return nullptr;

  ID3D12DescriptorHeap* heap = nullptr;
  D3D12_CPU_DESCRIPTOR_HANDLE cpu = {};
  D3D12_GPU_DESCRIPTOR_HANDLE gpu = {};
  if (shared_ring_ != nullptr && shared_ring_->ready()) {
    const auto alloc = shared_ring_->Allocate(2);
    heap = alloc.heap;
    cpu = alloc.cpu;
    gpu = alloc.gpu;
  } else if (heap_ != nullptr) {
    if (heap_slot_ + 2 > kFallbackSlots) heap_slot_ = 0;
    heap = heap_;
    cpu = heap_->GetCPUDescriptorHandleForHeapStart();
    gpu = heap_->GetGPUDescriptorHandleForHeapStart();
    cpu.ptr += static_cast<SIZE_T>(heap_slot_) * desc_inc_;
    gpu.ptr += static_cast<UINT64>(heap_slot_) * desc_inc_;
    heap_slot_ += 2;
  } else {
    return nullptr;
  }

  D3D12_SHADER_RESOURCE_VIEW_DESC srv = {};
  srv.Format = format_;
  srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
  srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
  srv.Texture2D.MipLevels = 1;
  device_->CreateShaderResourceView(input, &srv, cpu);

  D3D12_CPU_DESCRIPTOR_HANDLE uav_cpu = cpu;
  uav_cpu.ptr += desc_inc_;
  D3D12_UNORDERED_ACCESS_VIEW_DESC uav = {};
  uav.Format = format_;
  uav.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
  device_->CreateUnorderedAccessView(output_, nullptr, &uav, uav_cpu);

  D3D12_RESOURCE_BARRIER to_srv = {};
  to_srv.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
  to_srv.Transition.pResource = input;
  to_srv.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
  to_srv.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
  to_srv.Transition.StateAfter = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
  cmd->ResourceBarrier(1, &to_srv);

  struct Constants {
    uint32_t width;
    uint32_t height;
    float sharpness;
    float exposure;
  } c = {width, height, std::clamp(sharpness, 0.0f, 1.0f), exposure > 0.0f ? exposure : 0.0f};

  Marker(cmd, L"ERDLSS RCAS");
  cmd->SetDescriptorHeaps(1, &heap);
  cmd->SetComputeRootSignature(rs_);
  cmd->SetPipelineState(pso_);
  cmd->SetComputeRoot32BitConstants(0, 4, &c, 0);
  cmd->SetComputeRootDescriptorTable(1, gpu);
  cmd->Dispatch((width + 7) / 8, (height + 7) / 8, 1);

  // Restore `input` to UNORDERED_ACCESS and insert UAV barrier on `output_` before the copy to render target.
  D3D12_RESOURCE_BARRIER post[2] = {};
  post[0].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
  post[0].Transition.pResource = input;
  post[0].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
  post[0].Transition.StateBefore = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
  post[0].Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
  post[1].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
  post[1].UAV.pResource = output_;
  cmd->ResourceBarrier(2, post);

  last_used_frame_ = frame;
  last_direct_ = false;
  return output_;
}

ID3D12Resource* Rcas::RunDirect(ID3D12GraphicsCommandList* cmd, ID3D12Resource* input, ID3D12Resource* external_target,
                                D3D12_RESOURCE_STATES target_state, uint32_t width, uint32_t height, DXGI_FORMAT format,
                                float sharpness, float exposure, uint64_t frame, bool* wrote_direct) {
  if (wrote_direct != nullptr) *wrote_direct = false;
  if (pso_ == nullptr || cmd == nullptr || input == nullptr || width == 0 || height == 0) return nullptr;

  const DXGI_FORMAT view_fmt = UavViewFormat(format);
  bool can_direct = false;
  if (external_target != nullptr && external_target != input && SupportsUavFormat(view_fmt)) {
    const D3D12_RESOURCE_DESC td = external_target->GetDesc();
    can_direct = td.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && td.Width == width && td.Height == height &&
                 td.SampleDesc.Count == 1 && (td.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) != 0 &&
                 UavViewFormat(td.Format) == view_fmt;
  }
  if (!can_direct) return Run(cmd, input, width, height, format, sharpness, exposure, frame);

  // Release any previously allocated internal output once direct-to-target is active.
  if (output_ != nullptr) RetireOutput(frame);

  ID3D12DescriptorHeap* heap = nullptr;
  D3D12_CPU_DESCRIPTOR_HANDLE cpu = {};
  D3D12_GPU_DESCRIPTOR_HANDLE gpu = {};
  if (shared_ring_ != nullptr && shared_ring_->ready()) {
    const auto alloc = shared_ring_->Allocate(2);
    heap = alloc.heap;
    cpu = alloc.cpu;
    gpu = alloc.gpu;
  } else if (heap_ != nullptr) {
    if (heap_slot_ + 2 > kFallbackSlots) heap_slot_ = 0;
    heap = heap_;
    cpu = heap_->GetCPUDescriptorHandleForHeapStart();
    gpu = heap_->GetGPUDescriptorHandleForHeapStart();
    cpu.ptr += static_cast<SIZE_T>(heap_slot_) * desc_inc_;
    gpu.ptr += static_cast<UINT64>(heap_slot_) * desc_inc_;
    heap_slot_ += 2;
  } else {
    return nullptr;
  }

  D3D12_SHADER_RESOURCE_VIEW_DESC srv = {};
  srv.Format = view_fmt;
  srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
  srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
  srv.Texture2D.MipLevels = 1;
  device_->CreateShaderResourceView(input, &srv, cpu);

  D3D12_CPU_DESCRIPTOR_HANDLE uav_cpu = cpu;
  uav_cpu.ptr += desc_inc_;
  D3D12_UNORDERED_ACCESS_VIEW_DESC uav = {};
  uav.Format = view_fmt;
  uav.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
  device_->CreateUnorderedAccessView(external_target, nullptr, &uav, uav_cpu);

  D3D12_RESOURCE_BARRIER pre[2] = {};
  UINT pre_n = 0;
  pre[pre_n].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
  pre[pre_n].Transition.pResource = input;
  pre[pre_n].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
  pre[pre_n].Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
  pre[pre_n].Transition.StateAfter = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
  ++pre_n;
  if (target_state != D3D12_RESOURCE_STATE_UNORDERED_ACCESS) {
    pre[pre_n].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    pre[pre_n].Transition.pResource = external_target;
    pre[pre_n].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    pre[pre_n].Transition.StateBefore = target_state;
    pre[pre_n].Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    ++pre_n;
  }
  cmd->ResourceBarrier(pre_n, pre);

  struct Constants {
    uint32_t width;
    uint32_t height;
    float sharpness;
    float exposure;
  } c = {width, height, std::clamp(sharpness, 0.0f, 1.0f), exposure > 0.0f ? exposure : 0.0f};

  Marker(cmd, L"ERDLSS RCAS");
  cmd->SetDescriptorHeaps(1, &heap);
  cmd->SetComputeRootSignature(rs_);
  cmd->SetPipelineState(pso_);
  cmd->SetComputeRoot32BitConstants(0, 4, &c, 0);
  cmd->SetComputeRootDescriptorTable(1, gpu);
  cmd->Dispatch((width + 7) / 8, (height + 7) / 8, 1);

  D3D12_RESOURCE_BARRIER post[2] = {};
  post[0].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
  post[0].Transition.pResource = input;
  post[0].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
  post[0].Transition.StateBefore = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
  post[0].Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
  if (target_state != D3D12_RESOURCE_STATE_UNORDERED_ACCESS) {
    post[1].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    post[1].Transition.pResource = external_target;
    post[1].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    post[1].Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    post[1].Transition.StateAfter = target_state;
  } else {
    post[1].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    post[1].UAV.pResource = external_target;
  }
  cmd->ResourceBarrier(2, post);

  last_used_frame_ = frame;
  last_direct_ = true;
  if (wrote_direct != nullptr) *wrote_direct = true;
  return external_target;
}

void Rcas::Trim(uint64_t frame, bool keep) {
  for (auto it = retired_.begin(); it != retired_.end();) {
    if (frame > it->frame + 8) {
      it->res->Release();
      it = retired_.erase(it);
    } else {
      ++it;
    }
  }
  if (!keep && output_ != nullptr && last_used_frame_ != 0 && frame > last_used_frame_ + 600) {
    RetireOutput(frame);
  }
}

}  // namespace erdlss
