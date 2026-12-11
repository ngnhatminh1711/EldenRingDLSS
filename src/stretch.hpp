// Scales the top-left part of a game texture up to the whole texture, in place (stretch.hlsl). With upscaling, DLSS
// runs at the TAA and the passes after it are switched to the output size (post_resolution.hpp); the buffers they
// read that the scene rendered at the render size (depth, emissive, motion) are stretched first.
// SPDX-License-Identifier: MIT

#pragma once

#include <d3d12.h>

#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace erdlss {

class SharedSrvRing;

class Stretch {
 public:
  bool Init(ID3D12Device* device, SharedSrvRing* shared_ring = nullptr);
  void Shutdown();
  // Scales the top-left `width` x `height` texels of `target` up to all of it, in place. `target` is in `state`
  // before and after. Uses nearest sampling for motion (R16G16_FLOAT) and depth (D32 / D32S8, stencil untouched), and
  // bilinear sampling for emissive (R11G11B10_FLOAT). Leaves the command list's state changed; pass `set_heap = false`
  // after the first call in a back-to-back batch to skip redundant SetDescriptorHeaps calls.
  bool Run(ID3D12GraphicsCommandList* cmd, ID3D12Resource* target, D3D12_RESOURCE_STATES state, uint32_t width,
           uint32_t height, bool set_heap = true, uint64_t frame = 0);
  // Retires scratch textures when upscaling is off and frees deferred resources once past 8 frames.
  void Trim(uint64_t frame, bool keep);
  bool ready() const { return rs_ != nullptr; }
  uint64_t bytes() {
    std::lock_guard lock(temps_mutex_);
    uint64_t total = 0;
    for (const Temp& t : temps_) {
      if (t.res == nullptr) continue;
      const uint64_t bpp = (t.format == DXGI_FORMAT_R32G8X24_TYPELESS || t.format == DXGI_FORMAT_D32_FLOAT_S8X24_UINT)
                               ? 8ull
                               : 4ull;
      total += static_cast<uint64_t>(t.width) * t.height * bpp;
    }
    return total;
  }
  const std::string& status() const { return status_; }
  uint64_t runs() const { return runs_; }

 private:
  struct Temp {
    ID3D12Resource* res = nullptr;
    DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
    uint32_t width = 0, height = 0;
    bool rt = false;
    bool depth = false;
  };
  struct Retired {
    ID3D12Resource* res;
    uint64_t frame;
  };
  Temp* TempFor(uint32_t width, uint32_t height, DXGI_FORMAT format, bool rt, bool depth, uint64_t frame);
  ID3D12PipelineState* Pipeline(DXGI_FORMAT target_format, bool depth);
  ID3D12PipelineState* CopyDepthPipeline();

  static constexpr uint32_t kSlots = 128;  // descriptor ring entries (own fallback heap / RTV / DSV)
  ID3D12Device* device_ = nullptr;
  SharedSrvRing* shared_ring_ = nullptr;
  std::mutex temps_mutex_;
  ID3D12RootSignature* rs_ = nullptr;
  ID3D12PipelineState* r11g11b10_ = nullptr;
  ID3D12PipelineState* r16g16_ = nullptr;
  ID3D12PipelineState* d32s8_ = nullptr;
  ID3D12PipelineState* d32_ = nullptr;
  ID3D12PipelineState* copy_depth_ = nullptr;
  ID3D12DescriptorHeap* srv_heap_ = nullptr;
  ID3D12DescriptorHeap* rtv_heap_ = nullptr;
  ID3D12DescriptorHeap* dsv_heap_ = nullptr;
  uint32_t srv_increment_ = 0, rtv_increment_ = 0, dsv_increment_ = 0;
  uint32_t next_ = 0;
  std::vector<Temp> temps_;  // render-size copies, kept in PIXEL_SHADER_RESOURCE
  std::vector<Retired> retired_;
  uint64_t runs_ = 0;
  std::string status_ = "not initialized";
};

}  // namespace erdlss
