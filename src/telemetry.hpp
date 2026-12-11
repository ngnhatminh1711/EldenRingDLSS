// Frame-time history, 1% low statistics, and VRAM Guard hysteresis state machine.
// Pure header with zero Win32/D3D12 dependencies so it can be verified directly by unit tests.
// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace erdlss {

// Fixed-capacity 120-frame frame-time history, 1% / 0.1% low FPS, and stutter spike counter (zero heap allocations).
struct FrameTimeTracker {
  static constexpr size_t kHistory = 120;

  std::array<float, kHistory> samples{};
  size_t write_index = 0;
  size_t count = 0;
  float avg_ms = 0.0f;
  float avg_fps = 0.0f;
  float low1_fps = 0.0f;
  float low01_fps = 0.0f;
  float min_ms = 0.0f;
  float max_ms = 0.0f;
  uint32_t stutter_count = 0;

  void Reset() {
    samples.fill(0.0f);
    write_index = 0;
    count = 0;
    avg_ms = avg_fps = low1_fps = low01_fps = min_ms = max_ms = 0.0f;
    stutter_count = 0;
  }

  // Records one frame duration in milliseconds (clamped to [0.1, 1000] to ignore alt-tab/loading stalls).
  void Push(float ms) {
    if (!(ms > 0.0f)) return;
    const bool gameplay_frame = ms < 500.0f;
    if (ms > 1000.0f) ms = 1000.0f;
    if (ms < 0.1f) ms = 0.1f;
    if (gameplay_frame && count >= 20 && avg_ms > 1.0f && ms > std::max(33.3f, avg_ms * 2.0f)) ++stutter_count;
    samples[write_index] = ms;
    write_index = (write_index + 1) % kHistory;
    if (count < kHistory) ++count;
  }

  // Recomputes summary metrics from the current ring window in O(N) using partial selection.
  void Recompute() {
    if (count == 0) {
      avg_ms = avg_fps = low1_fps = low01_fps = min_ms = max_ms = 0.0f;
      return;
    }
    std::array<float, kHistory> scratch{};
    double sum = 0.0;
    float lo = 1e9f;
    float hi = 0.0f;
    for (size_t i = 0; i < count; ++i) {
      const float v = samples[i];
      scratch[i] = v;
      sum += v;
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
    avg_ms = static_cast<float>(sum / static_cast<double>(count));
    avg_fps = avg_ms > 0.0f ? 1000.0f / avg_ms : 0.0f;
    min_ms = lo;
    max_ms = hi;
    low01_fps = hi > 0.0f ? 1000.0f / hi : 0.0f;

    // 1% low FPS = 1000 / mean of the slowest 1% frames (at least 1 frame).
    const size_t tail = std::max<size_t>(1, (count + 99) / 100);
    const auto mid = scratch.begin() + static_cast<ptrdiff_t>(count - tail);
    const auto end = scratch.begin() + static_cast<ptrdiff_t>(count);
    std::nth_element(scratch.begin(), mid, end);
    double slow_sum = 0.0;
    for (size_t i = count - tail; i < count; ++i) slow_sum += scratch[i];
    const float slow_ms = static_cast<float>(slow_sum / static_cast<double>(tail));
    low1_fps = slow_ms > 0.0f ? 1000.0f / slow_ms : 0.0f;
  }

  // Copies up to max_out samples in chronological order (oldest -> newest) for ImGui::PlotLines.
  size_t CopyOrdered(float* out, size_t max_out) const {
    const size_t n = std::min(count, max_out);
    if (n == 0) return 0;
    const size_t start = (count < kHistory) ? 0 : write_index;
    const size_t skip = count - n;
    for (size_t i = 0; i < n; ++i) out[i] = samples[(start + skip + i) % kHistory];
    return n;
  }
};

// Hysteresis state machine for VRAM Guard: temporarily suspends optional native-size water reflections when local
// VRAM stays above threshold_pct for >= 2 s, and resumes once it stays below (threshold_pct - 6%) for >= 3 s.
struct VramGuardState {
  static constexpr uint64_t kTripDelayMs = 2000;
  static constexpr uint64_t kResumeDelayMs = 3000;
  static constexpr float kHysteresisPct = 6.0f;

  bool paused = false;
  uint64_t high_since_ms = 0;
  uint64_t low_since_ms = 0;

  // Returns +1 when newly paused, -1 when newly resumed, 0 when unchanged.
  int Update(bool enabled, float vram_pct, int threshold_pct, uint64_t now_ms) {
    if (!enabled || vram_pct <= 0.0f) {
      high_since_ms = 0;
      low_since_ms = 0;
      if (paused) {
        paused = false;
        return -1;
      }
      return 0;
    }
    const float high_mark = static_cast<float>(std::clamp(threshold_pct, 80, 98));
    const float low_mark = high_mark - kHysteresisPct;
    if (!paused) {
      low_since_ms = 0;
      if (vram_pct >= high_mark) {
        if (high_since_ms == 0) high_since_ms = now_ms;
        if (now_ms >= high_since_ms + kTripDelayMs) {
          paused = true;
          high_since_ms = 0;
          return +1;
        }
      } else {
        high_since_ms = 0;
      }
    } else {
      high_since_ms = 0;
      if (vram_pct <= low_mark) {
        if (low_since_ms == 0) low_since_ms = now_ms;
        if (now_ms >= low_since_ms + kResumeDelayMs) {
          paused = false;
          low_since_ms = 0;
          return -1;
        }
      } else {
        low_since_ms = 0;
      }
    }
    return 0;
  }
};

// Snaps scale out of the (0.95, 1.0) NGX invalid upscale dead-zone that triggers 0xBAD00010.
inline float NormalizeRenderScale(float scale, float min_scale = 0.33f) {
  if (!(scale > 0.0f)) return 1.0f;
  if (scale >= 0.96f) return 1.0f;
  return std::clamp(scale, min_scale, 0.95f);
}

// Computes the G-Sync / VRR low-latency Reflex base FPS cap for a display refresh rate and FG multiplier.
// Formula matches NVIDIA Reflex VRR headroom: max_display = Hz - max(3, Hz^2 / 4096), divided by FG multiplier.
inline int ComputeVrrBaseFpsCap(int refresh_hz, int fg_mult) {
  if (refresh_hz < 30) refresh_hz = 60;
  const int mult = std::clamp(fg_mult, 1, 6);
  const int margin = std::max(3, (refresh_hz * refresh_hz) / 4096);
  const int max_display = std::max(30, refresh_hz - margin);
  return std::clamp(max_display / mult, 30, 240);
}

// Classifies current frame bottleneck from Reflex/Streamline GPU busy time vs total frame time:
// 0 = unknown, 1 = GPU-bound (>=85%), 2 = CPU-bound (<=72%), 3 = Balanced.
inline int ClassifyBottleneck(float avg_ms, float gpu_busy_ms) {
  if (!(avg_ms > 0.5f) || !(gpu_busy_ms > 0.1f)) return 0;
  const float ratio = gpu_busy_ms / avg_ms;
  if (ratio >= 0.85f) return 1;
  if (ratio <= 0.72f) return 2;
  return 3;
}

// Hysteresis controller for Auto Dynamic Resolution Scaling (Auto-DRS) targeting a base rendered FPS.
// Drops quickly on heavy GPU-bound scenes, avoids pointless drops when CPU-bound (gpu_busy_ms < 78% of frame time),
// and recovers gently with a deadband so render scale never oscillates.
struct AutoDrsController {
  static constexpr uint64_t kDropCooldownMs = 500;
  static constexpr uint64_t kRaiseCooldownMs = 1500;
  static constexpr float kDropStep = 0.04f;
  static constexpr float kRaiseStep = 0.02f;
  static constexpr float kDropDeadbandFps = 3.0f;
  static constexpr float kRaiseDeadbandFps = 5.0f;
  static constexpr float kMinGpuRatioForDrop = 0.78f;

  uint64_t last_change_ms = 0;
  int last_direction = 0;  // -1 dropped, +1 raised, 0 steady
  bool cpu_limited_skip = false;

  float Update(bool active, float avg_fps, float target_fps, float current_scale, float min_scale, float max_scale,
               uint64_t now_ms, float gpu_busy_ms = 0.0f) {
    min_scale = std::clamp(min_scale, 0.50f, 0.95f);
    max_scale = std::clamp(max_scale, min_scale, 0.95f);
    cpu_limited_skip = false;
    if (!active || !(avg_fps > 5.0f) || !(target_fps >= 30.0f)) return current_scale;

    const float clamped = std::clamp(current_scale, min_scale, max_scale);
    if (std::fabs(clamped - current_scale) > 0.005f) {
      last_change_ms = now_ms;
      last_direction = clamped > current_scale ? +1 : -1;
      return clamped;
    }

    if (avg_fps < target_fps - kDropDeadbandFps && clamped > min_scale + 0.001f) {
      // If Reflex telemetry reports the GPU is clearly idle (<78% of frame time), lowering render scale will not
      // improve CPU-bound FPS and would only soften the image.
      if (gpu_busy_ms > 0.1f) {
        const float frame_ms = 1000.0f / avg_fps;
        if (gpu_busy_ms / frame_ms < kMinGpuRatioForDrop) {
          cpu_limited_skip = true;
          return current_scale;
        }
      }
      if (last_change_ms == 0 || now_ms >= last_change_ms + kDropCooldownMs) {
        const float step = (target_fps - avg_fps > 12.0f) ? (kDropStep * 1.5f) : kDropStep;
        last_change_ms = now_ms;
        last_direction = -1;
        return std::max(min_scale, clamped - step);
      }
    } else if (avg_fps > target_fps + kRaiseDeadbandFps && clamped < max_scale - 0.001f) {
      if (last_change_ms == 0 || now_ms >= last_change_ms + kRaiseCooldownMs) {
        last_change_ms = now_ms;
        last_direction = +1;
        return std::min(max_scale, clamped + kRaiseStep);
      }
    }
    return current_scale;
  }

  void Reset() {
    last_change_ms = 0;
    last_direction = 0;
    cpu_limited_skip = false;
  }
};

}  // namespace erdlss
