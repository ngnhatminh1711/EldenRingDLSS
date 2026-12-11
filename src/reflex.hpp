// NVIDIA Reflex low-latency mode, injected at the present (ini Reflex=1). When the GPU is the bottleneck the game's
// CPU side runs ahead and queues finished frames, each adding a frame of input latency; Reflex's sleep holds the CPU
// back so every frame starts just in time. A game with built-in Reflex sleeps right before it samples input; the
// add-on only sees the graphics API, so it sleeps right after each present (ReShade's finish_present), which is the
// start of the next frame as far as the driver can tell, and marks the present for the driver's latency tracking.
// SPDX-License-Identifier: MIT

#pragma once

#include <d3d12.h>

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>

namespace erdlss {

class Reflex {
 public:
  // Loads NVAPI for `device` (an NVIDIA GPU with a Reflex-capable driver). False otherwise; the add-on then runs
  // without it.
  bool Init(ID3D12Device* device);
  bool ready() const { return device_ != nullptr; }
  const std::string& status() const { return status_; }

  // Low-latency mode (0 = off, 1 = on, 2 = on + boost) and optional Reflex frame rate cap in base FPS (0 = unlimited).
  bool SetMode(int mode, uint32_t fps_limit);
  bool SetEnabled(bool on) { return SetMode(on ? 1 : 0, fps_limit_.load(std::memory_order_relaxed)); }
  bool enabled() const { return mode_.load(std::memory_order_relaxed) != 0; }
  int mode() const { return mode_.load(std::memory_order_relaxed); }
  uint32_t fps_limit() const { return fps_limit_.load(std::memory_order_relaxed); }

  // Median end-to-end PC render latency (simStart -> gpuRenderEnd) in milliseconds from the driver's recent reports,
  // or 0.0f when unavailable. Also updates cached GPU busy, CPU simulation, and OS render-queue durations.
  float QueryPcLatencyMs();
  float gpu_busy_ms() const { return gpu_busy_ms_.load(std::memory_order_relaxed); }
  float cpu_sim_ms() const { return cpu_sim_ms_.load(std::memory_order_relaxed); }
  float os_queue_ms() const { return os_queue_ms_.load(std::memory_order_relaxed); }

  // Around the swap chain's Present, on the presenting thread: the present markers, then the sleep and the next
  // frame's simulation start.
  void BeforePresent();
  void AfterPresent();
  // At every ExecuteCommandLists: the frame's first submission is its render-submit start.
  void OnSubmit();

  // Development: markers (and the sleep call, which does nothing with low-latency mode off) also while Reflex is off,
  // so the timeline can be compared.
  void set_markers(bool on) { markers_ = on; }

  // The driver's view: low-latency mode, whether it sees our sleep, the last sleep interval, fullscreen VRR.
  std::string SleepStatus();
  // Medians over the driver's last 64 frame reports (NvAPI_D3D_GetLatency), and how long the sleeps blocked since
  // the last call.
  std::string Timeline();

 private:
  bool active() const {
    return device_.load(std::memory_order_relaxed) != nullptr &&
           (mode_.load(std::memory_order_relaxed) != 0 || fps_limit_.load(std::memory_order_relaxed) != 0 ||
            markers_.load(std::memory_order_relaxed));
  }
  void Marker(int type);

  std::atomic<ID3D12Device*> device_{nullptr};  // set by Init, on another thread than the presents
  int64_t qpc_freq_ = 1;
  std::string status_ = "off";
  std::atomic<int> mode_{0};           // 0 off, 1 on, 2 on + boost
  std::atomic<uint32_t> fps_limit_{0}; // 0 unlimited, else base FPS cap via minimumIntervalUs
  std::atomic<uint64_t> frame_{1};
  std::atomic<uint64_t> sleeps_{0};
  std::atomic<bool> markers_{false};
  std::atomic<bool> submit_marked_{false};
  std::atomic<uint64_t> sleep_us_{0}, sleep_max_us_{0}, sleep_count_{0};  // since the last Timeline()
  std::atomic<float> gpu_busy_ms_{0.0f};
  std::atomic<float> cpu_sim_ms_{0.0f};
  std::atomic<float> os_queue_ms_{0.0f};
  std::mutex mutex_;
};

}  // namespace erdlss
