// SPDX-License-Identifier: MIT

#include "stretch.hpp"

#include <algorithm>
#include <climits>

#include "d3d12_util.hpp"
#include "kStretchPsColor.h"
#include "kStretchPsColorLinear.h"
#include "kStretchPsCopyDepth.h"
#include "kStretchPsDepth.h"
#include "kStretchVs.h"

namespace erdlss {
namespace {

bool IsDepthFormat(DXGI_FORMAT f) {
  return f == DXGI_FORMAT_R32G8X24_TYPELESS || f == DXGI_FORMAT_D32_FLOAT_S8X24_UINT || f == DXGI_FORMAT_R32_TYPELESS ||
         f == DXGI_FORMAT_D32_FLOAT;
}

bool HasStencil(DXGI_FORMAT f) { return f == DXGI_FORMAT_R32G8X24_TYPELESS || f == DXGI_FORMAT_D32_FLOAT_S8X24_UINT; }

// Records a transition unless the states are equal (D3D12 rejects those).
void Move(ID3D12GraphicsCommandList* cmd, ID3D12Resource* res, D3D12_RESOURCE_STATES from, D3D12_RESOURCE_STATES to) {
  if (from == to) return;
  const D3D12_RESOURCE_BARRIER b = Transition(res, from, to);
  cmd->ResourceBarrier(1, &b);
}

}  // namespace

bool Stretch::Init(ID3D12Device* device, SharedSrvRing* shared_ring) {
  device_ = device;
  shared_ring_ = (shared_ring != nullptr && shared_ring->ready()) ? shared_ring : nullptr;
  const D3D12_DESCRIPTOR_RANGE srv = Range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0, 0);
  D3D12_ROOT_PARAMETER params[2] = {};
  params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
  params[0].DescriptorTable = {1, &srv};
  params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
  params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
  params[1].Constants = {0, 0, 4};
  params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
  D3D12_STATIC_SAMPLER_DESC linear = {};
  linear.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
  linear.AddressU = linear.AddressV = linear.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
  linear.MaxLOD = D3D12_FLOAT32_MAX;
  linear.ShaderRegister = 0;
  linear.ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
  const D3D12_ROOT_SIGNATURE_DESC rs = {2, params, 1, &linear, D3D12_ROOT_SIGNATURE_FLAG_NONE};
  rs_ = CreateRootSignature(device, rs);
  D3D12_DESCRIPTOR_HEAP_DESC heap = {};
  bool heaps = true;
  if (shared_ring_ == nullptr) {
    heap = {D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, kSlots * 2, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0};
    heaps = SUCCEEDED(device->CreateDescriptorHeap(&heap, IID_PPV_ARGS(&srv_heap_)));
  }
  heaps = heaps &&
          (heap = {D3D12_DESCRIPTOR_HEAP_TYPE_RTV, kSlots, D3D12_DESCRIPTOR_HEAP_FLAG_NONE, 0},
           SUCCEEDED(device->CreateDescriptorHeap(&heap, IID_PPV_ARGS(&rtv_heap_)))) &&
          (heap = {D3D12_DESCRIPTOR_HEAP_TYPE_DSV, kSlots, D3D12_DESCRIPTOR_HEAP_FLAG_NONE, 0},
           SUCCEEDED(device->CreateDescriptorHeap(&heap, IID_PPV_ARGS(&dsv_heap_))));
  if (rs_ == nullptr || !heaps) {
    status_ = "root signature or descriptor heap creation failed";
    Shutdown();
    return false;
  }
  srv_increment_ = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
  rtv_increment_ = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
  dsv_increment_ = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV);
  status_ = "ready";
  return true;
}

void Stretch::Shutdown() {
  std::lock_guard lock(temps_mutex_);
  for (Temp& t : temps_) Release(t.res);
  temps_.clear();
  for (Retired& r : retired_) Release(r.res);
  retired_.clear();
  Release(r11g11b10_);
  Release(r16g16_);
  Release(d32s8_);
  Release(d32_);
  Release(copy_depth_);
  Release(srv_heap_);
  Release(rtv_heap_);
  Release(dsv_heap_);
  Release(rs_);
  shared_ring_ = nullptr;
  device_ = nullptr;
}

ID3D12PipelineState* Stretch::Pipeline(DXGI_FORMAT target_format, bool depth) {
  ID3D12PipelineState** slot;
  DXGI_FORMAT view;
  if (depth) {
    slot = HasStencil(target_format) ? &d32s8_ : &d32_;
    view = HasStencil(target_format) ? DXGI_FORMAT_D32_FLOAT_S8X24_UINT : DXGI_FORMAT_D32_FLOAT;
  } else if (target_format == DXGI_FORMAT_R11G11B10_FLOAT) {
    slot = &r11g11b10_;
    view = target_format;
  } else if (target_format == DXGI_FORMAT_R16G16_FLOAT) {
    slot = &r16g16_;
    view = target_format;
  } else {
    return nullptr;
  }
  if (*slot != nullptr) return *slot;
  D3D12_GRAPHICS_PIPELINE_STATE_DESC pso = {};
  pso.pRootSignature = rs_;
  pso.VS = {kStretchVs, sizeof(kStretchVs)};
  pso.SampleMask = UINT_MAX;
  pso.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
  pso.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
  pso.RasterizerState.DepthClipEnable = TRUE;
  pso.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
  pso.SampleDesc.Count = 1;
  if (depth) {
    pso.PS = {kStretchPsDepth, sizeof(kStretchPsDepth)};
    pso.DepthStencilState.DepthEnable = TRUE;
    pso.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
    pso.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_ALWAYS;
    pso.DSVFormat = view;
  } else {
    // Emissive (R11G11B10_FLOAT) gets bilinear filtering to eliminate 2x2 glow stair-stepping; motion (R16G16_FLOAT)
    // stays nearest so object boundaries never blend.
    if (target_format == DXGI_FORMAT_R11G11B10_FLOAT)
      pso.PS = {kStretchPsColorLinear, sizeof(kStretchPsColorLinear)};
    else
      pso.PS = {kStretchPsColor, sizeof(kStretchPsColor)};
    pso.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
    pso.NumRenderTargets = 1;
    pso.RTVFormats[0] = view;
  }
  if (FAILED(device_->CreateGraphicsPipelineState(&pso, IID_PPV_ARGS(slot)))) *slot = nullptr;
  return *slot;
}

ID3D12PipelineState* Stretch::CopyDepthPipeline() {
  if (copy_depth_ != nullptr) return copy_depth_;
  D3D12_GRAPHICS_PIPELINE_STATE_DESC pso = {};
  pso.pRootSignature = rs_;
  pso.VS = {kStretchVs, sizeof(kStretchVs)};
  pso.PS = {kStretchPsCopyDepth, sizeof(kStretchPsCopyDepth)};
  pso.SampleMask = UINT_MAX;
  pso.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
  pso.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
  pso.RasterizerState.DepthClipEnable = TRUE;
  pso.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
  pso.SampleDesc.Count = 1;
  pso.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
  pso.NumRenderTargets = 1;
  pso.RTVFormats[0] = DXGI_FORMAT_R32_FLOAT;
  if (FAILED(device_->CreateGraphicsPipelineState(&pso, IID_PPV_ARGS(&copy_depth_)))) copy_depth_ = nullptr;
  return copy_depth_;
}

void Stretch::Trim(uint64_t frame, bool keep) {
  std::lock_guard lock(temps_mutex_);
  if (!keep && !temps_.empty()) {
    for (Temp& t : temps_)
      if (t.res != nullptr) retired_.push_back({t.res, frame});
    temps_.clear();
  }
  std::erase_if(retired_, [frame](Retired& r) {
    if (frame <= r.frame + 8) return false;
    Release(r.res);
    return true;
  });
}

Stretch::Temp* Stretch::TempFor(uint32_t width, uint32_t height, DXGI_FORMAT format, bool rt, bool depth,
                                uint64_t frame) {
  for (Temp& t : temps_) {
    if (t.format != format || t.rt != rt || t.depth != depth) continue;
    if (depth ? (t.width == width && t.height == height) : (t.width >= width && t.height >= height)) return &t;
  }
  // Retire any smaller obsolete temp of the exact same kind before creating the larger one.
  std::erase_if(temps_, [&](Temp& t) {
    if (t.format == format && t.rt == rt && t.depth == depth) {
      if (t.res != nullptr) retired_.push_back({t.res, frame});
      return true;
    }
    return false;
  });
  D3D12_HEAP_PROPERTIES heap = {};
  heap.Type = D3D12_HEAP_TYPE_DEFAULT;
  D3D12_RESOURCE_DESC desc = {};
  desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
  desc.Width = width;
  desc.Height = height;
  desc.DepthOrArraySize = 1;
  desc.MipLevels = 1;
  desc.Format = format;
  desc.SampleDesc.Count = 1;
  desc.Flags = rt ? D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET
                  : (depth ? D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL : D3D12_RESOURCE_FLAG_NONE);
  Temp t;
  t.format = format;
  t.width = width;
  t.height = height;
  t.rt = rt;
  t.depth = depth;
  if (FAILED(device_->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc,
                                              D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, nullptr,
                                              IID_PPV_ARGS(&t.res))))
    return nullptr;
  t.res->SetName(L"EldenRingDLSS stretch copy");
  temps_.push_back(t);
  return &temps_.back();
}

bool Stretch::Run(ID3D12GraphicsCommandList* cmd, ID3D12Resource* target, D3D12_RESOURCE_STATES state, uint32_t width,
                  uint32_t height, bool set_heap, uint64_t frame) {
  std::lock_guard lock(temps_mutex_);
  if (rs_ == nullptr || target == nullptr) return false;
  const D3D12_RESOURCE_DESC desc = target->GetDesc();
  if (desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || desc.MipLevels != 1 || desc.DepthOrArraySize != 1 ||
      width == 0 || height == 0 || width > desc.Width || height > desc.Height)
    return false;
  if (width == desc.Width && height == desc.Height) return true;  // already full size
  const bool depth = IsDepthFormat(desc.Format);
  ID3D12PipelineState* const pso = Pipeline(desc.Format, depth);
  if (pso == nullptr) return false;

  const uint32_t view_slot = next_++ % kSlots;
  const auto alloc_srv = [&](uint32_t count) -> SharedSrvRing::Allocation {
    if (shared_ring_ != nullptr) return shared_ring_->Allocate(count);
    SharedSrvRing::Allocation a;
    a.heap = srv_heap_;
    a.increment = srv_increment_;
    const uint32_t base = view_slot * 2;
    a.cpu = srv_heap_->GetCPUDescriptorHandleForHeapStart();
    a.cpu.ptr += static_cast<SIZE_T>(base) * srv_increment_;
    a.gpu = srv_heap_->GetGPUDescriptorHandleForHeapStart();
    a.gpu.ptr += static_cast<UINT64>(base) * srv_increment_;
    return a;
  };

  // Fast path for depth buffers that allow shader-resource reads (all of Elden Ring's depth/depth_copy/half_depth):
  // copy only the active render subrect into a render-size R32_FLOAT RT (exact float32 bits, skipping the unused
  // 56-75% region and the stencil plane), then stretch back into `target` DSV.
  if (depth && (desc.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) == 0) {
    ID3D12PipelineState* const copy_pso = CopyDepthPipeline();
    Temp* const temp = TempFor(width, height, DXGI_FORMAT_R32_FLOAT, true, false, frame);
    if (copy_pso == nullptr || temp == nullptr) return false;
    const SharedSrvRing::Allocation alloc = alloc_srv(2);
    if (alloc.heap == nullptr) return false;

    D3D12_SHADER_RESOURCE_VIEW_DESC sv = {};
    sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    sv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    sv.Texture2D.MipLevels = 1;
    sv.Format = HasStencil(desc.Format) ? DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS : DXGI_FORMAT_R32_FLOAT;
    device_->CreateShaderResourceView(target, &sv, alloc.cpu);
    D3D12_CPU_DESCRIPTOR_HANDLE cpu1 = alloc.cpu;
    cpu1.ptr += alloc.increment;
    sv.Format = DXGI_FORMAT_R32_FLOAT;
    device_->CreateShaderResourceView(temp->res, &sv, cpu1);

    const bool readable = (state & D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE) != 0;
    const D3D12_RESOURCE_STATES read_state = readable ? state : D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
    D3D12_RESOURCE_BARRIER barriers[2];
    UINT n = 0;
    barriers[n++] =
        Transition(temp->res, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET);
    if (!readable) barriers[n++] = Transition(target, state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    cmd->ResourceBarrier(n, barriers);

    if (set_heap) cmd->SetDescriptorHeaps(1, &alloc.heap);
    cmd->SetGraphicsRootSignature(rs_);
    cmd->SetPipelineState(copy_pso);
    cmd->SetGraphicsRootDescriptorTable(0, alloc.gpu);
    cmd->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    D3D12_CPU_DESCRIPTOR_HANDLE rtv = rtv_heap_->GetCPUDescriptorHandleForHeapStart();
    rtv.ptr += static_cast<SIZE_T>(view_slot) * rtv_increment_;
    D3D12_RENDER_TARGET_VIEW_DESC rv = {};
    rv.Format = DXGI_FORMAT_R32_FLOAT;
    rv.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2D;
    device_->CreateRenderTargetView(temp->res, &rv, rtv);
    cmd->OMSetRenderTargets(1, &rtv, FALSE, nullptr);
    const D3D12_VIEWPORT copy_vp = {0, 0, static_cast<float>(width), static_cast<float>(height), 0, 1};
    const D3D12_RECT copy_sc = {0, 0, static_cast<LONG>(width), static_cast<LONG>(height)};
    cmd->RSSetViewports(1, &copy_vp);
    cmd->RSSetScissorRects(1, &copy_sc);
    cmd->DrawInstanced(3, 1, 0, 0);

    barriers[0] =
        Transition(temp->res, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    barriers[1] = Transition(target, read_state, D3D12_RESOURCE_STATE_DEPTH_WRITE);
    cmd->ResourceBarrier(2, barriers);

    D3D12_GPU_DESCRIPTOR_HANDLE gpu1 = alloc.gpu;
    gpu1.ptr += alloc.increment;
    cmd->SetPipelineState(pso);
    cmd->SetGraphicsRootDescriptorTable(0, gpu1);
    const float params[4] = {static_cast<float>(width) / static_cast<float>(desc.Width),
                             static_cast<float>(height) / static_cast<float>(desc.Height), 0.0f, 0.0f};
    cmd->SetGraphicsRoot32BitConstants(1, 4, params, 0);
    D3D12_CPU_DESCRIPTOR_HANDLE dsv = dsv_heap_->GetCPUDescriptorHandleForHeapStart();
    dsv.ptr += static_cast<SIZE_T>(view_slot) * dsv_increment_;
    D3D12_DEPTH_STENCIL_VIEW_DESC dv = {};
    dv.Format = HasStencil(desc.Format) ? DXGI_FORMAT_D32_FLOAT_S8X24_UINT : DXGI_FORMAT_D32_FLOAT;
    dv.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2D;
    device_->CreateDepthStencilView(target, &dv, dsv);
    cmd->OMSetRenderTargets(0, nullptr, FALSE, &dsv);
    const D3D12_VIEWPORT viewport = {0, 0, static_cast<float>(desc.Width), static_cast<float>(desc.Height), 0, 1};
    const D3D12_RECT scissor = {0, 0, static_cast<LONG>(desc.Width), static_cast<LONG>(desc.Height)};
    cmd->RSSetViewports(1, &viewport);
    cmd->RSSetScissorRects(1, &scissor);
    cmd->DrawInstanced(3, 1, 0, 0);
    Move(cmd, target, D3D12_RESOURCE_STATE_DEPTH_WRITE, state);
    ++runs_;
    return true;
  }

  // Color targets (subrect CopyTextureRegion into render-size temp) and DENY_SHADER_RESOURCE depth fallback (plane 0
  // whole-subresource CopyTextureRegion, skipping stencil).
  Temp* const temp = depth ? TempFor(static_cast<uint32_t>(desc.Width), desc.Height, desc.Format, false, true, frame)
                           : TempFor(width, height, desc.Format, false, false, frame);
  if (temp == nullptr) return false;
  const SharedSrvRing::Allocation alloc = alloc_srv(1);
  if (alloc.heap == nullptr) return false;

  D3D12_SHADER_RESOURCE_VIEW_DESC sv = {};
  sv.Format = !depth ? desc.Format
              : HasStencil(desc.Format) ? DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS
                                        : DXGI_FORMAT_R32_FLOAT;
  sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
  sv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
  sv.Texture2D.MipLevels = 1;
  device_->CreateShaderResourceView(temp->res, &sv, alloc.cpu);

  const D3D12_RESOURCE_STATES write = depth ? D3D12_RESOURCE_STATE_DEPTH_WRITE : D3D12_RESOURCE_STATE_RENDER_TARGET;
  D3D12_RESOURCE_BARRIER barriers[2];
  UINT n = 0;
  if (state != D3D12_RESOURCE_STATE_COPY_SOURCE)
    barriers[n++] = Transition(target, state, D3D12_RESOURCE_STATE_COPY_SOURCE);
  barriers[n++] = Transition(temp->res, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST);
  cmd->ResourceBarrier(n, barriers);

  D3D12_TEXTURE_COPY_LOCATION dst = {temp->res, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
  dst.SubresourceIndex = 0;
  D3D12_TEXTURE_COPY_LOCATION src = {target, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
  src.SubresourceIndex = 0;
  if (depth) {
    cmd->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
  } else {
    const D3D12_BOX box = {0, 0, 0, width, height, 1};
    cmd->CopyTextureRegion(&dst, 0, 0, 0, &src, &box);
  }

  barriers[0] = Transition(temp->res, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
  barriers[1] = Transition(target, D3D12_RESOURCE_STATE_COPY_SOURCE, write);
  cmd->ResourceBarrier(2, barriers);

  if (set_heap) cmd->SetDescriptorHeaps(1, &alloc.heap);
  cmd->SetGraphicsRootSignature(rs_);
  cmd->SetPipelineState(pso);
  cmd->SetGraphicsRootDescriptorTable(0, alloc.gpu);
  float params[4];
  if (!depth && desc.Format == DXGI_FORMAT_R11G11B10_FLOAT) {
    // Bilinear UV mapping into temp[0..width, 0..height], clamped to active texel centers to prevent edge bleed.
    params[0] = static_cast<float>(width) / (static_cast<float>(desc.Width) * static_cast<float>(temp->width));
    params[1] = static_cast<float>(height) / (static_cast<float>(desc.Height) * static_cast<float>(temp->height));
    params[2] = (std::max)(0.0f, (static_cast<float>(width) - 0.5f) / static_cast<float>(temp->width));
    params[3] = (std::max)(0.0f, (static_cast<float>(height) - 0.5f) / static_cast<float>(temp->height));
  } else {
    params[0] = static_cast<float>(width) / static_cast<float>(desc.Width);
    params[1] = static_cast<float>(height) / static_cast<float>(desc.Height);
    params[2] = 0.0f;
    params[3] = 0.0f;
  }
  cmd->SetGraphicsRoot32BitConstants(1, 4, params, 0);
  cmd->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
  if (depth) {
    D3D12_CPU_DESCRIPTOR_HANDLE dsv = dsv_heap_->GetCPUDescriptorHandleForHeapStart();
    dsv.ptr += static_cast<SIZE_T>(view_slot) * dsv_increment_;
    D3D12_DEPTH_STENCIL_VIEW_DESC dv = {};
    dv.Format = HasStencil(desc.Format) ? DXGI_FORMAT_D32_FLOAT_S8X24_UINT : DXGI_FORMAT_D32_FLOAT;
    dv.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2D;
    device_->CreateDepthStencilView(target, &dv, dsv);
    cmd->OMSetRenderTargets(0, nullptr, FALSE, &dsv);
  } else {
    D3D12_CPU_DESCRIPTOR_HANDLE rtv = rtv_heap_->GetCPUDescriptorHandleForHeapStart();
    rtv.ptr += static_cast<SIZE_T>(view_slot) * rtv_increment_;
    D3D12_RENDER_TARGET_VIEW_DESC rv = {};
    rv.Format = desc.Format;
    rv.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2D;
    device_->CreateRenderTargetView(target, &rv, rtv);
    cmd->OMSetRenderTargets(1, &rtv, FALSE, nullptr);
  }
  const D3D12_VIEWPORT viewport = {0, 0, static_cast<float>(desc.Width), static_cast<float>(desc.Height), 0, 1};
  const D3D12_RECT scissor = {0, 0, static_cast<LONG>(desc.Width), static_cast<LONG>(desc.Height)};
  cmd->RSSetViewports(1, &viewport);
  cmd->RSSetScissorRects(1, &scissor);
  cmd->DrawInstanced(3, 1, 0, 0);
  Move(cmd, target, write, state);
  ++runs_;
  return true;
}

}  // namespace erdlss
