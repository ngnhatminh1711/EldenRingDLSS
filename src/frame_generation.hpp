// DLSS Frame Generation through NVIDIA Streamline (ini FrameGeneration). DLSS-G presents generated frames between the
// game's own, made from the game's depth, motion vectors and camera and from the frame without its UI. Streamline has
// to own the swap chain: its DXGI factory proxy creates the real one and returns a proxy whose Present runs DLSS-G.
// The add-on loads the signed sl.interposer.dll next to itself in Streamline's manual-hooking mode and sends ReShade's
// calls to ID3D12Device::CreateCommandQueue and IDXGIFactory::CreateSwapChain(ForHwnd) through Streamline's proxies,
// by patching those slots of the native vtables beneath ReShade's own proxies. DLSS-G requires Streamline's Reflex, so
// while Streamline is loaded it takes over from the add-on's NVAPI Reflex (reflex.hpp).
// SPDX-License-Identifier: MIT

#pragma once

#include <d3d12.h>

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace erdlss {

class SharedSrvRing;

// One frame's camera from the game's scene constants (cbSceneParam). Matrices as the game stores them: column-major,
// for row vectors (clip = (world - camera position) * view_proj), with the TAA jitter in them.
struct FgCamera {
  float proj[16] = {};            // FC_MatrixProj
  float view_proj[16] = {};       // VC_MatrixViewProj, relative to `position`
  float prev_view_proj[16] = {};  // VC_PrevMatrixViewProj, relative to `prev_position`, with this frame's jitter
  float position[3] = {}, prev_position[3] = {};
};

// The TAA's inputs, valid at this point of `cmd` (Streamline copies them there).
struct FgSceneInputs {
  ID3D12GraphicsCommandList* cmd = nullptr;
  ID3D12Resource* depth = nullptr;
  ID3D12Resource* motion = nullptr;
  D3D12_RESOURCE_STATES depth_state = D3D12_RESOURCE_STATE_COMMON;
  D3D12_RESOURCE_STATES motion_state = D3D12_RESOURCE_STATE_COMMON;
  uint32_t width = 0, height = 0;  // the top-left share of depth and motion the scene was rendered into
  float mv_scale[2] = {};          // motion vector -> previous minus current position in UV units
  float jitter[2] = {};            // the projection's offset in render pixels
  FgCamera camera;
};

class FrameGeneration {
 public:
  using LogFn = void (*)(int level, const char* text);  // level: 1 error, 2 warning, 3 info

  // At init_device, before the game creates its command queues and swap chain: loads Streamline from `dir`
  // (sl.interposer.dll and its plugins, checked for NVIDIA's signature), initializes DLSS-G, Reflex and PCL for
  // `device` and installs the hooks for the calls from `reshade` (ReShade's module). Streamline's log goes to
  // `log_dir`. False when unavailable (status() says why); nothing is hooked then.
  bool Init(ID3D12Device* device, const std::wstring& dir, const std::wstring& log_dir, HMODULE reshade, LogFn log,
            SharedSrvRing* shared_ring = nullptr);
  // At destroy_device, after the add-on's own NGX shut down: Streamline's shutdown ends NGX for the whole process.
  void Shutdown();
  // At process detach: puts the vtable slots back without calling Streamline.
  static void RemoveHooks();

  bool loaded() const { return loaded_.load(); }  // Streamline runs (its Reflex replaces the add-on's)
  bool attached() const;                          // the game's swap chain is Streamline's
  std::string status();

  // 0 off, 2 to 6 the frame multiplier (2: one generated frame per rendered frame), -1 dynamic (as many as the
  // display's refresh rate takes). Off keeps Streamline's swap chain.
  void SetMode(int mode) { mode_ = mode; }
  int mode() const { return mode_.load(); }
  int max_multiplier() const { return static_cast<int>(max_generated_.load()) + 1; }
  bool dynamic_supported() const { return dynamic_supported_.load(); }
  bool vsync_supported() const { return vsync_supported_.load(std::memory_order_relaxed); }
  bool generating() const { return generating_.load(std::memory_order_relaxed); }
  uint32_t presented_multiplier() const { return presented_multiplier_.load(std::memory_order_relaxed); }
  uint64_t estimated_vram_bytes() const { return estimated_vram_bytes_.load(std::memory_order_relaxed); }
  uint64_t ui_target_bytes() const { return ui_target_bytes_.load(std::memory_order_relaxed); }

  // Official Streamline DLSS-G tuning controls:
  void SetMenuDetection(bool on) { menu_detection_.store(on, std::memory_order_relaxed); }
  void SetDynamicResolution(bool on) { dynamic_res_.store(on, std::memory_order_relaxed); }
  void SetDynamicTargetFps(float fps) { dynamic_target_fps_.store(fps, std::memory_order_relaxed); }
  void SetShowOnlyInterpolated(bool on) { show_only_interpolated_.store(on, std::memory_order_relaxed); }
  void SetDepthSeparation(float sep) { depth_separation_.store(sep, std::memory_order_relaxed); }

  // Reflex low-latency mode: 0 off, 1 on, 2 on + boost (at least 1 while frame generation runs).
  void SetReflex(int mode) { reflex_.store(mode < 0 ? 0 : (mode > 2 ? 2 : mode), std::memory_order_relaxed); }
  // Optional Reflex base-FPS limiter (0 = unlimited, 30..240 = base rendered FPS cap via frameLimitUs).
  void SetFpsLimit(uint32_t fps) { fps_limit_.store(fps, std::memory_order_relaxed); }
  // Live median Reflex pipeline breakdown (ms) reported by Streamline's Reflex state (0.0f if unavailable).
  float pc_latency_ms() const { return pc_latency_ms_.load(std::memory_order_relaxed); }
  float gpu_busy_ms() const { return gpu_busy_ms_.load(std::memory_order_relaxed); }
  float cpu_sim_ms() const { return cpu_sim_ms_.load(std::memory_order_relaxed); }
  float os_queue_ms() const { return os_queue_ms_.load(std::memory_order_relaxed); }

  // At the TAA: the frame's camera and its depth and motion vectors.
  void TagScene(const FgSceneInputs& in);

  // At the game's final UI composite, which draws the UI layer (`ui`, in `ui_state`) over the finished scene into a
  // `width` x `height` target of view format `format`. When `use_backup` is false (default), BeginUi computes UI alpha
  // directly from `ui` without copying or clearing it — the caller substitutes DummyUi() (1x1 transparent {0,0,0,1})
  // in a cloned descriptor table for the HUD-less draw into `*hudless`, then calls EndUi. When `use_backup` is true,
  // BeginUi falls back to backing up and clearing `ui` in place and EndUi restores it. Both leave the command list's
  // compute pipeline state, compute root signature and descriptor heaps changed.
  ID3D12Resource* DummyUi();
  bool BeginUi(ID3D12GraphicsCommandList* cmd, ID3D12Resource* ui, D3D12_RESOURCE_STATES ui_state, DXGI_FORMAT format,
               uint32_t width, uint32_t height, D3D12_CPU_DESCRIPTOR_HANDLE* hudless, bool use_backup = false);
  void EndUi(ID3D12GraphicsCommandList* cmd, ID3D12Resource* ui, D3D12_RESOURCE_STATES ui_state);
  ID3D12DescriptorHeap* ui_srv_heap() const;

  // Around the swap chain's Present on the presenting thread, and at every ExecuteCommandLists.
  void BeforePresent();
  void AfterPresent();
  void OnSubmit();
  // A fullscreen change or resize is coming: frame generation stays off for a moment.
  void HoldOff() { hold_until_ = frame_.load() + kHoldFrames; }

 private:
  static constexpr uint32_t kHoldFrames = 30;
  bool CreateUiTargets(DXGI_FORMAT format, uint32_t width, uint32_t height, const D3D12_RESOURCE_DESC& ui_desc,
                       bool need_backup);
  void ReleaseUiTargets();
  bool CheckDeviceLost();
  void Marker(uint32_t marker, uint32_t frame);
  void* Token(uint32_t frame);

  ID3D12Device* device_ = nullptr;
  SharedSrvRing* shared_ring_ = nullptr;
  std::wstring dir_, log_dir_;  // Streamline keeps pointers to its paths
  std::atomic<bool> loaded_{false};
  std::atomic<int> mode_{0};
  std::atomic<int> reflex_{0};          // 0 off, 1 on, 2 on + boost
  std::atomic<uint32_t> fps_limit_{0};  // 0 unlimited, else base FPS cap
  std::atomic<float> pc_latency_ms_{0.0f};
  std::atomic<float> gpu_busy_ms_{0.0f};
  std::atomic<float> cpu_sim_ms_{0.0f};
  std::atomic<float> os_queue_ms_{0.0f};
  std::atomic<bool> menu_detection_{true};
  std::atomic<bool> dynamic_res_{false};
  std::atomic<float> dynamic_target_fps_{0.0f};
  std::atomic<bool> show_only_interpolated_{false};
  std::atomic<float> depth_separation_{40.0f};
  std::atomic<bool> vsync_supported_{false};
  std::atomic<uint64_t> estimated_vram_bytes_{0};
  std::atomic<uint64_t> ui_target_bytes_{0};
  std::atomic<uint32_t> frame_{1};          // Streamline's frame index: advances after every present
  std::atomic<uint32_t> scene_frame_{0};    // the frame whose camera and depth were tagged
  std::atomic<uint32_t> ui_frame_{0};       // the frame whose UI images were tagged
  std::atomic<uint32_t> last_scene_w_{0};   // latest scene width for dynamic resolution options
  std::atomic<uint32_t> last_scene_h_{0};   // latest scene height for dynamic resolution options
  std::atomic<uint32_t> hold_until_{0};
  std::atomic<bool> submit_marked_{false};
  std::atomic<uint32_t> max_generated_{1};  // DLSS-G's numFramesToGenerateMax
  std::atomic<bool> dynamic_supported_{false};
  std::atomic<bool> generating_{false};
  std::atomic<uint32_t> presented_multiplier_{1};

  std::mutex token_mutex_;
  uint32_t cached_token_frame_ = 0;
  void* cached_token_ = nullptr;

  // Present thread only.
  int applied_mode_ = -2;  // last options sent (-2: none yet)
  uint32_t applied_flags_ = ~0u;
  float applied_dynamic_fps_ = -1.0f;
  uint32_t applied_generated_ = 0;
  int applied_reflex_ = -1;
  uint32_t applied_limit_us_ = ~0u;
  uint32_t last_state_frame_ = 0;
  uint32_t window_frames_ = 0, window_scene_ = 0, window_ui_ = 0;  // presents since the last state, with each input
  bool inputs_logged_ = false;
  bool caps_known_ = false;
  uint32_t state_updates_ = 0;
  std::string state_text_;  // under state_mutex_, like status_ once Streamline runs
  std::mutex state_mutex_;

  // UI capture: the scene without the UI (in the composite's format), the UI's alpha, a 1x1 transparent dummy UI
  // texture, and an optional full-size backup used only if descriptor-table cloning falls back.
  std::mutex ui_mutex_;
  ID3D12RootSignature* rs_ = nullptr;
  ID3D12PipelineState* alpha_pso_ = nullptr;
  ID3D12DescriptorHeap* srv_heap_ = nullptr;
  ID3D12DescriptorHeap* rtv_heap_ = nullptr;
  uint32_t srv_increment_ = 0, rtv_increment_ = 0, srv_slot_ = 0;
  ID3D12Resource* hudless_ = nullptr;
  ID3D12Resource* alpha_ = nullptr;
  ID3D12Resource* backup_ = nullptr;
  ID3D12Resource* dummy_ui_ = nullptr;
  bool dummy_ui_cleared_ = false;
  DXGI_FORMAT hudless_format_ = DXGI_FORMAT_UNKNOWN;
  uint32_t ui_width_ = 0, ui_height_ = 0;
  struct Retired {
    ID3D12Resource* res;
    uint32_t frame;
  };
  std::vector<Retired> retired_;
  std::atomic<bool> has_retired_{false};
  bool ui_failed_ = false;
  bool ui_busy_ = false;  // between BeginUi and EndUi
  bool ui_used_backup_ = false;
  bool ui_transitioned_ = false;

  std::string status_ = "off";
};

}  // namespace erdlss
