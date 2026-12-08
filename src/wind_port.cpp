// SPDX-License-Identifier: MIT

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "wind_port.hpp"

#include <algorithm>
#include <climits>

#include "d3d12_util.hpp"
#include "kWindMergePs.h"
#include "kWindMergeVs.h"
#include "kWindPortPs.h"
#include "kWindPortPsDiscard.h"
#include "kWindPortPsGrass2.h"
#include "kWindPortPsLod1.h"
#include "kWindPortPsVesitation.h"
#include "kWindPortVsGrass2.h"
#include "kWindPortVsGrass2Lod1.h"
#include "kWindPortVsGrass2Lod1Static.h"
#include "kWindPortVsGrass2Lod1Unfused.h"
#include "kWindPortVsGrass2Static.h"
#include "kWindPortVsGrass2Unfused.h"
#include "kWindPortVsVesitation.h"
#include "kWindPortVsVesitationStatic.h"
#include "kWindPortVsVesitationUnfused.h"
#include "kWindPrepassPsGrass2.h"
#include "kWindPrepassPsVesitation.h"

namespace erdlss {
namespace {

constexpr uint32_t kMergeSlots = 8;
constexpr D3D12_RESOURCE_STATES kShaderResource =
    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

}  // namespace

bool WindPort::Init(ID3D12Device* device, uint32_t width, uint32_t height, SharedSrvRing* shared_ring) {
  device_ = device;
  shared_ring_ = (shared_ring != nullptr && shared_ring->ready()) ? shared_ring : nullptr;
  width_ = width;
  height_ = height;
  velocity_ = CreateRenderTarget(device, width, height, DXGI_FORMAT_R16G16_FLOAT);
  depth_ = CreateRenderTarget(device, width, height, DXGI_FORMAT_R32_FLOAT);
  if (velocity_ == nullptr || depth_ == nullptr) {
    status_ = "side target creation failed";
    return false;
  }
  velocity_->SetName(L"EldenRingDLSS wind velocity");
  depth_->SetName(L"EldenRingDLSS wind depth");

  D3D12_DESCRIPTOR_HEAP_DESC heap = {D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 2 + kMergeSlots, D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                                     0};
  if (FAILED(device->CreateDescriptorHeap(&heap, IID_PPV_ARGS(&rtv_heap_)))) return false;
  if (shared_ring_ == nullptr) {
    heap = {D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 3 * kMergeSlots, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0};
    if (FAILED(device->CreateDescriptorHeap(&heap, IID_PPV_ARGS(&srv_heap_)))) return false;
  }
  rtv_increment_ = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
  srv_increment_ = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
  D3D12_CPU_DESCRIPTOR_HANDLE rtv = rtv_heap_->GetCPUDescriptorHandleForHeapStart();
  device->CreateRenderTargetView(velocity_, nullptr, rtv);
  rtv.ptr += rtv_increment_;
  device->CreateRenderTargetView(depth_, nullptr, rtv);

  const D3D12_DESCRIPTOR_RANGE srvs = Range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 3, 0, 0);
  D3D12_ROOT_PARAMETER params[2] = {};
  params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
  params[0].DescriptorTable = {1, &srvs};
  params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
  params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
  params[1].Constants = {0, 0, 2};
  params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
  const D3D12_ROOT_SIGNATURE_DESC rs = {2, params, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
  merge_rs_ = CreateRootSignature(device, rs);
  if (merge_rs_ == nullptr) {
    status_ = "merge root signature creation failed";
    return false;
  }
  D3D12_GRAPHICS_PIPELINE_STATE_DESC pso = {};
  pso.pRootSignature = merge_rs_;
  pso.VS = {kWindMergeVs, sizeof(kWindMergeVs)};
  pso.PS = {kWindMergePs, sizeof(kWindMergePs)};
  pso.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
  pso.SampleMask = UINT_MAX;
  pso.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
  pso.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
  pso.RasterizerState.DepthClipEnable = TRUE;
  pso.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
  pso.NumRenderTargets = 1;
  pso.RTVFormats[0] = DXGI_FORMAT_R16G16_FLOAT;
  pso.SampleDesc.Count = 1;
  if (FAILED(device->CreateGraphicsPipelineState(&pso, IID_PPV_ARGS(&merge_pso_)))) {
    status_ = "merge pipeline creation failed";
    return false;
  }
  status_ = "initialized";
  return true;
}

void WindPort::Shutdown() {
  ready_ = false;
  {
    std::unique_lock lock(pipelines_mutex_);
    for (auto& [game, psos] : pipelines_)
      for (ID3D12PipelineState*& pso : psos.pso) Release(pso);
    pipelines_.clear();
    for (auto& [game, replacement] : replacements_) Release(replacement.pso);
    replacements_.clear();
    for (auto& [layout, root] : roots_) Release(root);
    roots_.clear();
    for (ID3D12PipelineState*& pso : retired_) Release(pso);
    retired_.clear();
  }
  Release(merge_pso_);
  Release(merge_rs_);
  Release(srv_heap_);
  Release(rtv_heap_);
  Release(velocity_);
  Release(depth_);
  shared_ring_ = nullptr;
  frame_draws_.store(0, std::memory_order_relaxed);
  device_ = nullptr;
  status_ = "off";
}

void WindPort::RecordSetup(ID3D12GraphicsCommandList* cmd) {
  const float zero[4] = {0, 0, 0, 0};
  D3D12_CPU_DESCRIPTOR_HANDLE side = rtv_heap_->GetCPUDescriptorHandleForHeapStart();
  cmd->ClearRenderTargetView(side, zero, 0, nullptr);
  side.ptr += rtv_increment_;
  cmd->ClearRenderTargetView(side, zero, 0, nullptr);
}

bool WindPort::AddPipeline(uint64_t pipeline, const std::string& name, Variant variant,
                           ID3D12RootSignature* game_root, const D3D12_GRAPHICS_PIPELINE_STATE_DESC& desc) {
  if (device_ == nullptr || game_root == nullptr) return false;
  // Vertex shaders per variant: fused (the real one), unfused and static (cost measurements).
  static const D3D12_SHADER_BYTECODE kGrass2[3] = {{kWindPortVsGrass2, sizeof(kWindPortVsGrass2)},
                                                   {kWindPortVsGrass2Unfused, sizeof(kWindPortVsGrass2Unfused)},
                                                   {kWindPortVsGrass2Static, sizeof(kWindPortVsGrass2Static)}};
  static const D3D12_SHADER_BYTECODE kVesitation[3] = {
      {kWindPortVsVesitation, sizeof(kWindPortVsVesitation)},
      {kWindPortVsVesitationUnfused, sizeof(kWindPortVsVesitationUnfused)},
      {kWindPortVsVesitationStatic, sizeof(kWindPortVsVesitationStatic)}};
  static const D3D12_SHADER_BYTECODE kLod1[3] = {{kWindPortVsGrass2Lod1, sizeof(kWindPortVsGrass2Lod1)},
                                                 {kWindPortVsGrass2Lod1Unfused, sizeof(kWindPortVsGrass2Lod1Unfused)},
                                                 {kWindPortVsGrass2Lod1Static, sizeof(kWindPortVsGrass2Lod1Static)}};
  const D3D12_SHADER_BYTECODE* vs = kGrass2;
  D3D12_GRAPHICS_PIPELINE_STATE_DESC d = {};
  d.pRootSignature = game_root;
  switch (variant) {
    case Variant::kGrass2:
      d.PS = {kWindPortPsGrass2, sizeof(kWindPortPsGrass2)};
      break;
    case Variant::kVesitation:
      vs = kVesitation;
      d.PS = {kWindPortPsVesitation, sizeof(kWindPortPsVesitation)};
      break;
    case Variant::kGrass2Lod1:
      vs = kLod1;
      d.PS = {kWindPortPsLod1, sizeof(kWindPortPsLod1)};
      break;
  }
  d.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
  d.BlendState.RenderTarget[1].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
  d.SampleMask = UINT_MAX;
  d.RasterizerState = desc.RasterizerState;
  d.DepthStencilState.DepthEnable = TRUE;
  d.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
  d.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_GREATER_EQUAL;  // reverse-Z
  d.InputLayout = desc.InputLayout;
  d.IBStripCutValue = desc.IBStripCutValue;
  d.PrimitiveTopologyType = desc.PrimitiveTopologyType;
  d.NumRenderTargets = 2;
  d.RTVFormats[0] = DXGI_FORMAT_R16G16_FLOAT;
  d.RTVFormats[1] = DXGI_FORMAT_R32_FLOAT;
  d.DSVFormat = desc.DSVFormat;
  d.SampleDesc = desc.SampleDesc;
  // 0-2: fused, unfused and static vertex shader with the real pixel shader; 3-5 (cost measurements, fused vertex
  // shader): a pixel shader that only discards, no pixel shader, and the pixel shader without the alpha test.
  const D3D12_SHADER_BYTECODE alpha_ps = d.PS;
  const D3D12_SHADER_BYTECODE pixel[6] = {alpha_ps,     alpha_ps,
                                          alpha_ps,     {kWindPortPsDiscard, sizeof(kWindPortPsDiscard)},
                                          {nullptr, 0}, {kWindPortPs, sizeof(kWindPortPs)}};
  Pipelines psos;
  const int pso_count = cost_mode_.load(std::memory_order_relaxed) == 0 ? 1 : 6;
  for (int i = 0; i < pso_count; ++i) {
    d.VS = vs[i < 3 ? i : 0];
    d.PS = pixel[i];
    if (FAILED(device_->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&psos.pso[i])))) {
      for (ID3D12PipelineState*& made : psos.pso) Release(made);
      status_ = "velocity pipeline creation failed for " + name;
      return false;
    }
  }
  std::unique_lock lock(pipelines_mutex_);
  Pipelines& stored = pipelines_[pipeline];
  for (ID3D12PipelineState* old : stored.pso)
    if (old != nullptr) retired_.push_back(old);
  stored = psos;
  return true;
}

bool WindPort::AddReplacement(uint64_t pipeline, const std::string& name, Variant variant, uint64_t layout_key,
                              const std::vector<RootParam>& layout, const D3D12_GRAPHICS_PIPELINE_STATE_DESC& desc) {
  if (device_ == nullptr || variant == Variant::kGrass2Lod1) return false;
  ID3D12RootSignature* root = nullptr;
  {
    std::shared_lock lock(pipelines_mutex_);
    const auto it = roots_.find(layout_key);
    if (it != roots_.end()) root = it->second;
  }
  if (root == nullptr) {
    // The game's parameters unchanged, then cbPerFrame and g_forceParam for the pixel stage.
    std::vector<D3D12_ROOT_PARAMETER> params(layout.size());
    for (size_t i = 0; i < layout.size(); ++i) {
      const RootParam& p = layout[i];
      D3D12_ROOT_PARAMETER& out = params[i];
      out.ParameterType = p.type;
      out.ShaderVisibility = p.visibility;
      if (p.type == D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS)
        out.Constants = {p.reg, p.space, p.count};
      else if (p.type != D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE)
        out.Descriptor = {p.reg, p.space};
      else
        out.DescriptorTable = {static_cast<UINT>(p.ranges.size()), p.ranges.data()};
    }
    D3D12_ROOT_PARAMETER extra = {};
    extra.ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
    extra.Descriptor = {0, 1};
    extra.ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
    params.push_back(extra);
    extra.ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
    params.push_back(extra);
    const D3D12_ROOT_SIGNATURE_DESC rs = {static_cast<UINT>(params.size()), params.data(), 0, nullptr,
                                          D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT};
    ID3D12RootSignature* made = CreateRootSignature(device_, rs);
    if (made == nullptr) {
      status_ = "replacement root signature creation failed for " + name;
      return false;
    }
    std::unique_lock lock(pipelines_mutex_);
    ID3D12RootSignature*& stored = roots_[layout_key];
    if (stored == nullptr) stored = made;
    else Release(made);  // another thread was faster
    root = stored;
  }

  D3D12_GRAPHICS_PIPELINE_STATE_DESC d = desc;
  d.pRootSignature = root;
  d.PS = variant == Variant::kGrass2 ? D3D12_SHADER_BYTECODE{kWindPrepassPsGrass2, sizeof(kWindPrepassPsGrass2)}
                                     : D3D12_SHADER_BYTECODE{kWindPrepassPsVesitation, sizeof(kWindPrepassPsVesitation)};
  d.BlendState.AlphaToCoverageEnable = FALSE;
  for (int i = 0; i < 8; ++i)
    d.BlendState.RenderTarget[i] = {FALSE,
                                    FALSE,
                                    D3D12_BLEND_ONE,
                                    D3D12_BLEND_ZERO,
                                    D3D12_BLEND_OP_ADD,
                                    D3D12_BLEND_ONE,
                                    D3D12_BLEND_ZERO,
                                    D3D12_BLEND_OP_ADD,
                                    D3D12_LOGIC_OP_NOOP,
                                    D3D12_COLOR_WRITE_ENABLE_ALL};
  d.NumRenderTargets = 2;
  d.RTVFormats[0] = DXGI_FORMAT_R16G16_FLOAT;
  d.RTVFormats[1] = DXGI_FORMAT_R32_FLOAT;
  for (int i = 2; i < 8; ++i) d.RTVFormats[i] = DXGI_FORMAT_UNKNOWN;
  Replacement replacement;
  replacement.root = root;
  replacement.frame_param = static_cast<UINT>(layout.size());
  if (FAILED(device_->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&replacement.pso)))) {
    status_ = "replacement pipeline creation failed for " + name;
    return false;
  }
  std::unique_lock lock(pipelines_mutex_);
  Replacement& stored = replacements_[pipeline];
  if (stored.pso != nullptr) retired_.push_back(stored.pso);
  stored = replacement;
  return true;
}

bool WindPort::IsReplaceable(uint64_t pipeline) const {
  std::shared_lock lock(pipelines_mutex_);
  return replacements_.count(pipeline) != 0;
}

ID3D12RootSignature* WindPort::replacement_root(uint64_t pipeline) const {
  std::shared_lock lock(pipelines_mutex_);
  const auto it = replacements_.find(pipeline);
  return it != replacements_.end() ? it->second.root : nullptr;
}

size_t WindPort::replacement_count() const {
  std::shared_lock lock(pipelines_mutex_);
  return replacements_.size();
}

bool WindPort::RecordReplacedDraw(ID3D12GraphicsCommandList* cmd, uint64_t pipeline, D3D12_GPU_VIRTUAL_ADDRESS frame,
                                  D3D12_GPU_VIRTUAL_ADDRESS forces, D3D12_CPU_DESCRIPTOR_HANDLE dsv,
                                  uint32_t index_count, uint32_t instance_count, uint32_t first_index,
                                  int32_t vertex_offset, uint32_t first_instance) {
  Replacement replacement;
  {
    std::shared_lock lock(pipelines_mutex_);
    const auto it = replacements_.find(pipeline);
    if (it == replacements_.end()) return false;
    replacement = it->second;
  }
  cmd->SetGraphicsRootConstantBufferView(replacement.frame_param, frame);
  cmd->SetGraphicsRootShaderResourceView(replacement.frame_param + 1, forces);
  cmd->SetPipelineState(replacement.pso);
  const D3D12_CPU_DESCRIPTOR_HANDLE targets = rtv_heap_->GetCPUDescriptorHandleForHeapStart();
  cmd->OMSetRenderTargets(2, &targets, TRUE, &dsv);
  cmd->DrawIndexedInstanced(index_count, instance_count, first_index, vertex_offset, first_instance);
  ++replaced_;
  frame_draws_.fetch_add(1, std::memory_order_relaxed);
  return true;
}

void WindPort::RemovePipeline(uint64_t pipeline) {
  std::unique_lock lock(pipelines_mutex_);
  const auto it = pipelines_.find(pipeline);
  if (it != pipelines_.end()) {
    for (ID3D12PipelineState* pso : it->second.pso)
      retired_.push_back(pso);  // in-flight command lists may still use them; released at shutdown
    pipelines_.erase(it);
  }
  const auto replaced = replacements_.find(pipeline);
  if (replaced != replacements_.end()) {
    retired_.push_back(replaced->second.pso);
    replacements_.erase(replaced);
  }
}

bool WindPort::IsPortPipeline(uint64_t pipeline) const {
  std::shared_lock lock(pipelines_mutex_);
  return pipelines_.count(pipeline) != 0;
}

size_t WindPort::pipeline_count() const {
  std::shared_lock lock(pipelines_mutex_);
  return pipelines_.size();
}

WindPort::Drawn WindPort::RecordDraw(ID3D12GraphicsCommandList* cmd, uint64_t pipeline,
                                     D3D12_CPU_DESCRIPTOR_HANDLE dsv, uint32_t index_count, uint32_t instance_count,
                                     uint32_t first_index, int32_t vertex_offset, uint32_t first_instance) {
  Pipelines psos;
  {
    std::shared_lock lock(pipelines_mutex_);
    const auto it = pipelines_.find(pipeline);
    if (it == pipelines_.end()) return Drawn::kNo;
    psos = it->second;
  }
  cmd->DrawIndexedInstanced(index_count, instance_count, first_index, vertex_offset, first_instance);  // the game's
  const int mode = cost_mode_.load();
  if (mode == 4) return Drawn::kGameOnly;
  static const int kPso[8] = {0, 1, 2, 0, 0, 3, 4, 5};  // cost mode -> pipeline
  ID3D12PipelineState* target_pso = psos.pso[kPso[mode >= 0 && mode < 8 ? mode : 0]];
  if (target_pso == nullptr) target_pso = psos.pso[0];
  cmd->SetPipelineState(target_pso);
  const D3D12_CPU_DESCRIPTOR_HANDLE targets = rtv_heap_->GetCPUDescriptorHandleForHeapStart();
  cmd->OMSetRenderTargets(2, &targets, TRUE, &dsv);
  if (mode != 3) {
    cmd->DrawIndexedInstanced(index_count, instance_count, first_index, vertex_offset, first_instance);
    frame_draws_.fetch_add(1, std::memory_order_relaxed);
  }
  ++draws_;
  return Drawn::kWithVelocity;
}

bool WindPort::Merge(ID3D12GraphicsCommandList* cmd, ID3D12Resource* motion, ID3D12Resource* depth, uint32_t width,
                     uint32_t height, bool* ran) {
  if (ran != nullptr) *ran = false;
  const uint32_t debug = merge_debug_.load(std::memory_order_relaxed);
  if (frame_draws_.exchange(0, std::memory_order_relaxed) == 0 && debug == 0) return true;
  const D3D12_RESOURCE_DESC dd = depth->GetDesc();
  DXGI_FORMAT depth_format;
  if (dd.Format == DXGI_FORMAT_R32G8X24_TYPELESS || dd.Format == DXGI_FORMAT_D32_FLOAT_S8X24_UINT)
    depth_format = DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS;
  else if (dd.Format == DXGI_FORMAT_R32_TYPELESS || dd.Format == DXGI_FORMAT_D32_FLOAT)
    depth_format = DXGI_FORMAT_R32_FLOAT;
  else
    return false;
  const D3D12_RESOURCE_DESC md = motion->GetDesc();
  if (md.Width != width_ || md.Height != height_) return false;
  if (ran != nullptr) *ran = true;

  const uint32_t slot = merge_count_++ % kMergeSlots;
  SharedSrvRing::Allocation alloc;
  if (shared_ring_ != nullptr) {
    alloc = shared_ring_->Allocate(3);
  } else {
    alloc.heap = srv_heap_;
    alloc.increment = srv_increment_;
    alloc.cpu = srv_heap_->GetCPUDescriptorHandleForHeapStart();
    alloc.cpu.ptr += static_cast<SIZE_T>(slot) * 3 * srv_increment_;
    alloc.gpu = srv_heap_->GetGPUDescriptorHandleForHeapStart();
    alloc.gpu.ptr += static_cast<UINT64>(slot) * 3 * srv_increment_;
  }
  if (alloc.heap == nullptr) return false;
  D3D12_CPU_DESCRIPTOR_HANDLE srv = alloc.cpu;
  device_->CreateShaderResourceView(velocity_, nullptr, srv);
  srv.ptr += alloc.increment;
  device_->CreateShaderResourceView(depth_, nullptr, srv);
  srv.ptr += alloc.increment;
  D3D12_SHADER_RESOURCE_VIEW_DESC scene = {};
  scene.Format = depth_format;
  scene.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
  scene.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
  scene.Texture2D.MipLevels = 1;
  device_->CreateShaderResourceView(depth, &scene, srv);
  D3D12_CPU_DESCRIPTOR_HANDLE rtv = rtv_heap_->GetCPUDescriptorHandleForHeapStart();
  rtv.ptr += static_cast<SIZE_T>(2 + slot) * rtv_increment_;
  D3D12_RENDER_TARGET_VIEW_DESC motion_rtv = {};
  motion_rtv.Format = DXGI_FORMAT_R16G16_FLOAT;
  motion_rtv.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2D;
  device_->CreateRenderTargetView(motion, &motion_rtv, rtv);

  const uint32_t mw = width > 0 ? (std::min)(width_, width + 4u) : width_;
  const uint32_t mh = height > 0 ? (std::min)(height_, height + 4u) : height_;

  const D3D12_RESOURCE_BARRIER to[] = {
      Transition(velocity_, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE),
      Transition(depth_, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE),
      Transition(motion, kShaderResource, D3D12_RESOURCE_STATE_RENDER_TARGET),
  };
  cmd->ResourceBarrier(3, to);
  if (merge_.load(std::memory_order_relaxed)) {
    cmd->SetDescriptorHeaps(1, &alloc.heap);
    cmd->SetGraphicsRootSignature(merge_rs_);
    cmd->SetPipelineState(merge_pso_);
    cmd->SetGraphicsRootDescriptorTable(0, alloc.gpu);
    const float tolerance = depth_tolerance_.load(std::memory_order_relaxed);
    cmd->SetGraphicsRoot32BitConstants(1, 1, &tolerance, 0);
    cmd->SetGraphicsRoot32BitConstant(1, debug, 1);
    cmd->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    cmd->OMSetRenderTargets(1, &rtv, FALSE, nullptr);
    const D3D12_VIEWPORT viewport = {0, 0, static_cast<float>(mw), static_cast<float>(mh), 0, 1};
    const D3D12_RECT scissor = {0, 0, static_cast<LONG>(mw), static_cast<LONG>(mh)};
    cmd->RSSetViewports(1, &viewport);
    cmd->RSSetScissorRects(1, &scissor);
    cmd->DrawInstanced(3, 1, 0, 0);
  }
  const D3D12_RESOURCE_BARRIER back[] = {
      Transition(velocity_, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET),
      Transition(depth_, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET),
      Transition(motion, D3D12_RESOURCE_STATE_RENDER_TARGET, kShaderResource),
  };
  cmd->ResourceBarrier(3, back);
  // Only depth_ needs clearing (wind_merge discards pixels with depth == 0 before ever reading velocity_), and only
  // over the active render subrect.
  const float zero[4] = {0, 0, 0, 0};
  D3D12_CPU_DESCRIPTOR_HANDLE depth_rtv = rtv_heap_->GetCPUDescriptorHandleForHeapStart();
  depth_rtv.ptr += rtv_increment_;
  const D3D12_RECT clear_rect = {0, 0, static_cast<LONG>(mw), static_cast<LONG>(mh)};
  cmd->ClearRenderTargetView(depth_rtv, zero, 1, &clear_rect);
  ++merges_;
  return true;
}

}  // namespace erdlss
