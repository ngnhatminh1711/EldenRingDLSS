// Motion vectors for the game's force-driven vegetation through a port of its vertex shader (wind_port.hlsl). Right
// after each animated G-buffer draw, the same geometry is drawn again with the ported shader, which evaluates the
// wind for the current and the previous frame in one pass and writes the motion and its depth into two side targets.
// At the TAA, the motion is merged into the game's motion texture where that depth is still the visible one.
// Unlike the stream-output path (wind.hpp) this keeps the GPU's vertex reuse and needs no extra root signature.
//
// Development option (WindPrepass=1): the depth prepasses of Grass2 and Vesitation skip the extra draw. Their
// pipeline is replaced by one with the game's vertex shader and a pixel shader (wind_prepass.hlsl) that runs the
// game's alpha test and writes the motion, rebuilt per pixel from what the game's vertex shader passes on. It renders
// identically but costs more than the extra draw, since the wind math then runs per fragment, overdraw included.
// SPDX-License-Identifier: MIT

#pragma once

#include <d3d12.h>

#include <atomic>
#include <cstdint>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "d3d12_util.hpp"

namespace erdlss {

class WindPort {
 public:
  // Ported shader variants (cbMtdParam components for the wind phase and the bend).
  enum class Variant { kGrass2, kVesitation, kGrass2Lod1 };

  bool Init(ID3D12Device* device, uint32_t width, uint32_t height, SharedSrvRing* shared_ring = nullptr);
  void Shutdown();  // the GPU must be idle
  bool ready() const { return ready_; }
  const std::string& status() const { return status_; }
  uint32_t width() const { return width_; }
  uint32_t height() const { return height_; }
  void MarkReady() { ready_ = true; }
  // Clears the side targets once; the caller executes `cmd` and waits before drawing.
  void RecordSetup(ID3D12GraphicsCommandList* cmd);

  // Builds the velocity pipeline for a game pipeline: the ported vertex shader on the game's root signature, input
  // layout and rasterizer state (`desc`), drawing into the side targets with a read-only depth test.
  bool AddPipeline(uint64_t pipeline, const std::string& name, Variant variant, ID3D12RootSignature* game_root,
                   const D3D12_GRAPHICS_PIPELINE_STATE_DESC& desc);
  void RemovePipeline(uint64_t pipeline);
  bool IsPortPipeline(uint64_t pipeline) const;
  size_t pipeline_count() const;

  // Records the game's indexed draw (its pipeline, targets and bindings must be current) followed by the velocity
  // draw against the game's depth-stencil view `dsv`. kWithVelocity leaves the velocity pipeline and the side targets
  // bound (the caller restores the game's targets and pipeline); kGameOnly (cost mode 4) changed nothing.
  enum class Drawn { kNo, kGameOnly, kWithVelocity };
  Drawn RecordDraw(ID3D12GraphicsCommandList* cmd, uint64_t pipeline, D3D12_CPU_DESCRIPTOR_HANDLE dsv,
                   uint32_t index_count, uint32_t instance_count, uint32_t first_index, int32_t vertex_offset,
                   uint32_t first_instance);

  // Merges the side targets into `motion` (R16G16_FLOAT, all-shader-resource state) over the active `width` x `height`
  // subrect (or full size if 0) where their depth matches `depth`, then clears `depth_` for the next frame. Skips all
  // GPU work if 0 grass draws ran this frame (setting `*ran = false`).
  bool Merge(ID3D12GraphicsCommandList* cmd, ID3D12Resource* motion, ID3D12Resource* depth, uint32_t width = 0,
             uint32_t height = 0, bool* ran = nullptr);

  // Builds the replacement of a Grass2 or Vesitation depth prepass pipeline: the game's pipeline `desc` with the
  // replacement pixel shader and the two side targets, on the game's root layout `layout` (identified by `layout_key`)
  // plus a root CBV (cbPerFrame) and a root SRV (g_forceParam) for the pixel stage in register space 1.
  bool AddReplacement(uint64_t pipeline, const std::string& name, Variant variant, uint64_t layout_key,
                      const std::vector<RootParam>& layout, const D3D12_GRAPHICS_PIPELINE_STATE_DESC& desc);
  bool IsReplaceable(uint64_t pipeline) const;
  // The root signature of `pipeline`'s replacement: the game's parameters at their own indices, so the game's
  // descriptor tables can be bound to it as they are.
  ID3D12RootSignature* replacement_root(uint64_t pipeline) const;
  size_t replacement_count() const;
  // Records the game's prepass draw with its replacement into the side targets and the game's depth-stencil view
  // `dsv`; `frame` and `forces` are the GPU addresses of the draw's cbPerFrame and g_forceParam. The game's
  // descriptor tables must be bound to replacement_root(). Leaves the replacement pipeline and the side targets bound.
  bool RecordReplacedDraw(ID3D12GraphicsCommandList* cmd, uint64_t pipeline, D3D12_GPU_VIRTUAL_ADDRESS frame,
                          D3D12_GPU_VIRTUAL_ADDRESS forces, D3D12_CPU_DESCRIPTOR_HANDLE dsv, uint32_t index_count,
                          uint32_t instance_count, uint32_t first_index, int32_t vertex_offset,
                          uint32_t first_instance);

  void set_depth_tolerance(float tolerance) { depth_tolerance_ = tolerance; }
  void set_merge(bool merge) { merge_ = merge; }
  void set_merge_debug(uint32_t mode) { merge_debug_ = mode; }  // 1: mark merged pixels, 2: mark drawn pixels
  // Cost measurements: 0 normal (fused shader), 1 unfused shader, 2 static shader (no wind math), 3 pipeline and target
  // switches without the velocity draw, 4 only the game's draw, 5 a pixel shader that only discards, 6 no pixel
  // shader, 7 the pixel shader without the alpha test.
  void set_cost_mode(int mode) { cost_mode_ = mode; }
  uint64_t draws() const { return draws_.load(); }
  uint64_t merges() const { return merges_.load(); }
  uint64_t replaced_draws() const { return replaced_.load(); }
  uint64_t bytes() const {
    uint64_t total = 0;
    if (velocity_ != nullptr) total += static_cast<uint64_t>(width_) * height_ * 4ull;
    if (depth_ != nullptr) total += static_cast<uint64_t>(width_) * height_ * 4ull;
    return total;
  }

 private:
  ID3D12Device* device_ = nullptr;
  SharedSrvRing* shared_ring_ = nullptr;
  bool ready_ = false;
  std::string status_ = "off";
  uint32_t width_ = 0, height_ = 0;

  ID3D12Resource* velocity_ = nullptr;  // R16G16_FLOAT, the game's motion encoding
  ID3D12Resource* depth_ = nullptr;     // R32_FLOAT, 0 where nothing was drawn
  ID3D12DescriptorHeap* rtv_heap_ = nullptr;   // 0, 1: side targets; 2+: motion texture per merge slot
  ID3D12DescriptorHeap* srv_heap_ = nullptr;   // 3 per merge slot: velocity, depth, scene depth
  uint32_t rtv_increment_ = 0, srv_increment_ = 0;
  uint32_t merge_count_ = 0;
  ID3D12RootSignature* merge_rs_ = nullptr;
  ID3D12PipelineState* merge_pso_ = nullptr;
  std::atomic<float> depth_tolerance_{1e-3f};
  std::atomic<bool> merge_{true};
  std::atomic<uint32_t> merge_debug_{0};
  std::atomic<int> cost_mode_{0};

  mutable std::shared_mutex pipelines_mutex_;
  struct Pipelines {
    ID3D12PipelineState* pso[6] = {};  // see AddPipeline
  };
  std::unordered_map<uint64_t, Pipelines> pipelines_;
  struct Replacement {
    ID3D12PipelineState* pso = nullptr;
    ID3D12RootSignature* root = nullptr;  // owned by roots_
    UINT frame_param = 0;                 // root CBV of cbPerFrame; g_forceParam's root SRV follows
  };
  std::unordered_map<uint64_t, Replacement> replacements_;
  std::unordered_map<uint64_t, ID3D12RootSignature*> roots_;  // per game layout
  std::vector<ID3D12PipelineState*> retired_;

  std::atomic<uint64_t> draws_{0};
  std::atomic<uint32_t> frame_draws_{0};
  std::atomic<uint64_t> merges_{0};
  std::atomic<uint64_t> replaced_{0};
};

}  // namespace erdlss
