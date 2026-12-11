// HDR-safe Robust Contrast Adaptive Sharpening (RCAS) compute pass on DLSS's output texture.
// Runs directly from DLSS's UAV output into an internal UAV texture so the caller copies the sharpened texture straight
// to the game's render target with zero extra copies. Lazily allocates its output texture and frees it after 10 s off.
// SPDX-License-Identifier: MIT
#pragma once

#include <d3d12.h>

#include <cstdint>
#include <string>
#include <vector>

namespace erdlss {

class SharedSrvRing;

class Rcas {
 public:
  bool Init(ID3D12Device* device, SharedSrvRing* shared_ring = nullptr);
  void Shutdown();
  bool ready() const { return pso_ != nullptr; }
  bool last_was_direct() const { return last_direct_; }
  uint64_t bytes() const;
  const std::string& status() const { return status_; }

  // Runs RCAS from `input` (entered and left in UNORDERED_ACCESS state) into the internal output texture (returned in
  // UNORDERED_ACCESS state). `exposure > 0` runs in exposed perceptual gamma HDR; `<= 0` runs in SDR [0, 1].
  // Returns nullptr on failure so the caller can seamlessly fall back to `input`.
  ID3D12Resource* Run(ID3D12GraphicsCommandList* cmd, ID3D12Resource* input, uint32_t width, uint32_t height,
                      DXGI_FORMAT format, float sharpness, float exposure, uint64_t frame);

  // Zero-copy variant: when `external_target` supports UNORDERED_ACCESS with matching dimensions and UAV-compatible
  // format, writes RCAS output directly into `external_target` (entered and left in `target_state`) without allocating
  // an internal texture or running a CopyResource pass, setting `*wrote_direct = true` and returning `external_target`.
  // Otherwise falls back seamlessly to Run() with `*wrote_direct = false`.
  ID3D12Resource* RunDirect(ID3D12GraphicsCommandList* cmd, ID3D12Resource* input, ID3D12Resource* external_target,
                            D3D12_RESOURCE_STATES target_state, uint32_t width, uint32_t height, DXGI_FORMAT format,
                            float sharpness, float exposure, uint64_t frame, bool* wrote_direct = nullptr);

  // Reclaims the internal output texture when RCAS has been unused for >10 s, and frees retired resize buffers.
  void Trim(uint64_t frame, bool keep);

 private:
  bool EnsureOutput(uint32_t width, uint32_t height, DXGI_FORMAT format, uint64_t frame);
  void RetireOutput(uint64_t frame);

  ID3D12Device* device_ = nullptr;
  SharedSrvRing* shared_ring_ = nullptr;
  ID3D12RootSignature* rs_ = nullptr;
  ID3D12PipelineState* pso_ = nullptr;
  ID3D12DescriptorHeap* heap_ = nullptr;  // fallback ring only when shared_ring_ == nullptr
  uint32_t desc_inc_ = 0;
  uint32_t heap_slot_ = 0;

  ID3D12Resource* output_ = nullptr;
  uint32_t width_ = 0;
  uint32_t height_ = 0;
  DXGI_FORMAT format_ = DXGI_FORMAT_UNKNOWN;
  uint64_t last_used_frame_ = 0;
  bool last_direct_ = false;

  struct Retired {
    ID3D12Resource* res;
    uint64_t frame;
  };
  std::vector<Retired> retired_;
  std::string status_ = "off";
};

}  // namespace erdlss
