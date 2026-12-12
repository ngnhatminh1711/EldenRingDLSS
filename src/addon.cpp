// Elden Ring DLSS
// ReShade add-on that replaces ELDEN RING's temporal anti-aliasing (TAA) pass with NVIDIA DLSS.
// At the TAA draw it feeds the game's own color, depth, motion vectors and camera jitter to DLSS, writes the
// result into the TAA's render target and skips the original draw. Optionally it also turns off the game's
// chromatic aberration.
// SPDX-License-Identifier: MIT

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <shellapi.h>
#include <winver.h>
#include <d3d12.h>
#include <dxgi1_4.h>

#define ImTextureID ImU64
#include <imgui.h>
#include <reshade.hpp>

#include <algorithm>
#include <bit>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <fstream>
#include <mutex>
#include <shared_mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "descriptors.hpp"
#include "dred.hpp"
#include "drs_probe.hpp"
#include "dlss.hpp"
#include "engine_resolution.hpp"
#include "frame_generation.hpp"
#include "hw_breakpoints.hpp"
#include "pre_lists.hpp"
#include "render_scale.hpp"
#include "rr_guides.hpp"
#include "rt_pipeline.hpp"
#include "skin_motion.hpp"
#include "ao_upscale.hpp"
#include "state_tracking.hpp"
#include "stretch.hpp"
#include "taa_jitter.hpp"
#include "telemetry.hpp"
#include "kVegetationMaskCs.h"
#include "gpu_profiler.hpp"
#include "object_blur.hpp"
#include "png_writer.hpp"
#include "rcas.hpp"
#include "reflex.hpp"
#include "tree_dump.hpp"
#include "water_ssr.hpp"
#include "wind.hpp"
#include "wind_port.hpp"

extern "C" __declspec(dllexport) const char* NAME = "Elden Ring DLSS";
extern "C" __declspec(dllexport) const char* DESCRIPTION =
    "Replaces ELDEN RING's temporal anti-aliasing with NVIDIA DLSS (DLAA or upscaling). Uses the NVIDIA DLSS SDK. "
    "https://github.com/masonpetrosky/EldenRingDLSS";

using namespace reshade::api;
using erdlss::RegisterKind;

namespace {

namespace fs = std::filesystem;

// Passes recognized by the shader debug names the game ships in its bytecode.
enum class Pass : uint8_t {
  kOther, kScene, kMotionPrep, kTaa, kSharpen, kToneMap, kBlendUi,
  kEmissiveGlow,  // the glow pass that reads the scene's emissive buffer
  kDofCoc,        // the depth of field pass that reads the half-size depth
  kLightDir,      // the sun light pass, which reads the complete G-buffer (Ray Reconstruction's guides)
  kAoReproj,      // the AO chain's temporal pass (half size)
  kAoUpscale,     // the AO chain's bilateral upscale to full size
  kCameraMotion,  // MotionBlurWriteCMBVelocity: the camera's motion from depth, under the velocity draws
  kMotionBlur,    // the motion blur's first pass after the TAA (runs only with the game's motion blur on)
  // The water's screen-space reflections (water_ssr.hpp): the half-size depth's 2x2 downscale, the linear depth, the
  // water's reflection draws (M[...]_FwdSsr), the reflection's mip downscale and blur, and the forward draws (the
  // water's lighting reads the reflection there).
  kDepthHalf, kSsrConvert, kSsrWater, kSsrDown, kSsrBlur, kForward,
};

// cbSceneParam, bound at vertex shader register b8 by the scene shaders. Offsets are in floats.
constexpr uint32_t kSceneParamRegister = 8;
constexpr uint32_t kSceneParamBytes = 1424;
constexpr size_t kScreenSize = 16 / 4;           // float4 FC_ScreenSize
constexpr size_t kCameraPos = 48 / 4;            // float4 SC_CameraPos (the map's coordinates)
constexpr size_t kMatrixProj = 256 / 4;          // float4x4 FC_MatrixProj, column-major
constexpr size_t kMatrixViewProj = 384 / 4;      // float4x4 VC_MatrixViewProj, relative to SC_CameraPos
constexpr size_t kPrevCameraPos = 448 / 4;       // float4 SC_PrevCameraPos
constexpr size_t kPrevMatrixViewProj = 464 / 4;  // float4x4 VC_PrevMatrixViewProj, relative to SC_PrevCameraPos
constexpr size_t kSceneExposure = 1152 / 4;      // float SC_SceneExposure
constexpr size_t kPreExposure = 1160 / 4;        // float SC_PreExposure
constexpr size_t kScreenPercentage = 1376 / 4;   // float4 SC_DynamicResolution_ScreenPercentage
constexpr size_t kVelocityEncode = 1120 / 4;     // float4 FC_VelocityEncodeParam (scale, bias)

struct SceneParams {
  float width = 0, height = 0;
  float jitter_ndc_x = 0, jitter_ndc_y = 0;
  float exposure = 1, pre_exposure = 1;
  float screen_percentage = 1;
  float percentages[8] = {1, 1, 1, 1, 1, 1, 1, 1};  // SC_DynamicResolution_ScreenPercentage and the secondary
  float velocity_scale = 1, velocity_bias = 0;
  float camera[3] = {0, 0, 0};
  // FC_MatrixProj's depth terms (reversed Z): device depth = depth_scale + depth_bias / view depth.
  float depth_scale = 0, depth_bias = 0;
  erdlss::FgCamera fg;  // the camera for frame generation
};

// A constant edit to apply when its command list is submitted after the TAA.
struct PendingEdit {
  resource buffer = {0};
  uint64_t offset = 0;
  uint32_t count = 0;
  float values[16] = {};
};

enum PipeFlag : uint16_t {
  kPipeNone = 0,
  kPipeAnim = 1u << 0,
  kPipeAnimSkin = 1u << 1,
  kPipeRtPost = 1u << 2,
  kPipeRtAtrous = 1u << 3,
  kPipeRtVarShadow = 1u << 4,
  kPipeWind = 1u << 5,
  kPipeSkin = 1u << 6,
  kPipePort = 1u << 7,
  kPipeReplaceable = 1u << 8,
};

struct PipelineMeta {
  Pass pass = Pass::kOther;
  uint16_t flags = kPipeNone;
};

struct __declspec(uuid("2b0f6a0e-6a47-4c2b-9d2a-5b3c6a1f9e11")) CmdData {
  pipeline current = {0};
  Pass pass = Pass::kOther;
  uint16_t pipe_flags = kPipeNone;
  int scene_attempts = 0;
  bool scene_valid = false;
  SceneParams scene;
  resource depth = {0};       // main depth, bound to the motion-vector prep pass as its stencil source
  resource depth_copy = {0};  // the depth copy the same pass samples
  bool dlss_applied = false;  // DLSS replaced the TAA in this command list
  bool taa_passthrough = false;  // the TAA only passed the image on (upscaling: DLSS runs at the UI composite)
  // Upscaling at the TAA: this command list's passes come after an upscaled TAA (its own draws after the TAA, or the
  // whole list when its kind was seen submitted after the TAA's), sized for the scene's share `post_scale` of the
  // `out_width` x `out_height` targets.
  bool post_fix = false;
  float post_scale[2] = {1, 1};
  uint32_t out_width = 0, out_height = 0;
  // The kind of list: the pipeline of its first draw or dispatch (one engine job records one list).
  uint64_t signature = 0;
  bool signed_ = false;
  bool has_taa = false;  // the TAA was recorded here
  uint64_t first_target = 0;  // the texture the first draw drew into (part of the signature)
  int kind_state = -1;        // the kind's state (KindState) when the list was signed, for the logs
  bool has_ui = false;        // the final UI composite was recorded here: the frame's last list
  // A list whose kind comes both before and after the TAA (the fire's distortion and sparks, the grace flame):
  // decided when it is submitted. Its corrected draws are recorded twice under a GPU predicate (slot `pred_slot`,
  // written at submission) and its constant edits wait for the submission (`edits`).
  bool dual = false;
  uint32_t pred_slot = 0;
  std::vector<struct PendingEdit> edits;
  // Wind: the game's cbSceneParam/cbPerFrame addresses last patched in this command list and the patched slot.
  uint64_t wind_scene = 0, wind_frame = 0, wind_prev = 0;
  bool wind_streams_bound = false;  // the wind stream buffers are bound as stream-output targets
  bool tree_wind_patched = false;   // a tree wind copy was written in this command list (inline patches)
  int tree_batch = -1;  // this list's tree patches: before it (1, or 2 also checked at the draws), inline (0)
  std::vector<erdlss::WindMotion::TreeJob> tree_jobs;  // tree wind patches, run right before this list is executed
  std::vector<erdlss::SkinMotion::Job> skin_jobs;  // NPC patches, likewise
  uint64_t skin_scope = 0;  // bone windows belong to this recording, not to another parallel list
  uint64_t index_va = 0;            // GPU address of the bound index buffer view (identifies NPC mesh parts)
  // GPU profiler (dev): the next draw or dispatch starts a segment; draws in the current one, its kind (1 draws,
  // 2 dispatches, 3 rays, 4 acceleration-structure builds) and compute pipeline.
  bool prof_dirty = true;
  uint32_t prof_draws = 0;
  int prof_kind = 0;
  uint64_t prof_pipeline = 0;
  uint32_t rt_group = 0;  // ray tracing: refits recorded so far in this list (the animation dispatches before one belong to it)
  bool rt_group_keep = false;  // the current group animates a skinned character: refit it every frame
  // The current group's animation dispatches ran or were skipped; its refit follows them (refitting vertices the
  // animation did not write this frame made leaf shadows pop).
  bool rt_group_animated = false, rt_group_anim_skipped = false;

  void Reset() {
    current = {0};
    pass = Pass::kOther;
    pipe_flags = kPipeNone;
    scene_attempts = 0;
    scene_valid = false;
    depth = depth_copy = {0};
    dlss_applied = taa_passthrough = post_fix = false;
    post_scale[0] = post_scale[1] = 1.0f;
    out_width = out_height = 0;
    signature = 0;
    signed_ = has_taa = has_ui = dual = false;
    first_target = 0;
    kind_state = -1;
    pred_slot = 0;
    edits.clear();
    wind_scene = wind_frame = wind_prev = 0;
    wind_streams_bound = tree_wind_patched = false;
    tree_batch = -1;
    tree_jobs.clear();
    skin_jobs.clear();
    skin_scope = 0;
    index_va = 0;
    prof_dirty = true;
    prof_draws = 0;
    prof_kind = 0;
    prof_pipeline = 0;
    rt_group = 0;
    rt_group_keep = rt_group_animated = rt_group_anim_skipped = false;
  }
};

struct Config {
  std::atomic<bool> enabled{false};
  int preset = 0;  // 0 = NGX default, which is preset K for DLAA
  // Share of the output size (per axis) the scene renders at while DLSS is on, through the engine's dynamic
  // resolution (render_scale.hpp); DLSS upscales the rest. 1 = DLAA.
  std::atomic<float> render_scale{1.0f};
  int toggle_key = VK_F9;
  bool game_sharpening = false;  // run the game's TAA sharpening filter on the DLSS output
  float sharpen_strength = 0.25f;  // its strength while DLSS is on (the game uses 0.25)
  bool game_exposure = true;     // give DLSS the tonemapper's exposure instead of letting it estimate one
  // Texture LOD bias for material samplers. NVIDIA's guidance is native bias + log2(render / display) - 1, i.e.
  // -1 for DLAA; the game's own samplers use 0. Samplers are created at startup, so changes need a restart.
  float mip_bias = -1.0f;
  // The game's lens effect that pulls red and blue apart toward the left and right screen edges.
  bool chromatic_aberration = true;
  // Wind sways the game's vegetation without motion vectors. This is the strength of DLSS's bias-current-color mask
  // on the TAA's object class 3 (vegetation and natural rocks): 0 = off, 1 = rely on the current frame there.
  // DLSS 310.x ignores the mask for DLAA with every preset (F, K, L, M tested), so it stays an ini/remote setting
  // for testing newer DLSS versions.
  float vegetation_mask = 0.0f;
  bool mask_everything = false;  // development test: mask the whole screen (not saved)
  // Motion vectors for wind-animated vegetation (wind.hpp). Experimental; costs GPU time and about 16 * 2 * capacity
  // bytes of video memory.
  bool wind_motion = false;
  // 1: ported vertex shader for the grass family (wind_port.hpp); 0: stream output of the game's own shaders for all
  // animated materials (wind.hpp). Read at startup.
  int wind_mode = 1;
  int wind_capacity = 8;  // stream output: millions of streamed vertices per frame
  // Ported path: SpeedTree trees and shrubs through the stream-output path, with last frame's tree wind rebuilt on the
  // GPU (tree_wind.hlsl); WindTreeCapacity is its millions of streamed vertices per frame.
  bool wind_trees = false;
  // DLSS Ray Reconstruction instead of super resolution (docs/raytracing.md): it denoises the game's ray traced
  // shadows and AO itself (the game's denoiser passes its input through while RR runs) and upscales.
  std::atomic<bool> ray_reconstruction{false};
  int wind_tree_capacity = 4;
  // Ported path, development option: replace the grass depth prepasses' pixel shader so they write the motion
  // themselves instead of drawing the batch a second time (wind_prepass.hlsl). Works, but costs more than the second
  // draw: the wind math runs for every prepass fragment, overdraw included (docs/recon.md).
  bool wind_prepass = false;
  // Motion vectors for enemies and animals (skin_motion.hpp), through the wind's stream-output path.
  bool npc_motion = false;
  // Object-only motion blur (object_blur.hpp): the game's motion blur without the camera's motion.
  bool object_blur = false;
  int reflex = 0;          // NVIDIA Reflex low-latency mode: 0 off, 1 on, 2 on + boost
  int reflex_fps_cap = 0;  // Optional Reflex hardware base-FPS limiter (0 = unlimited, 30..240)
  // DLSS Frame Generation (frame_generation.hpp): 0 off (Streamline is not loaded), 2 to 6 the frame multiplier, -1
  // dynamic. Loading Streamline is decided at startup; the multiplier can change while the game runs.
  int frame_generation = 0;
  // While upscaling, the water's screen-space reflections at the size the game uses at a 100% render scale
  // (water_ssr.hpp) instead of its share of it.
  bool water_reflections = true;
  bool rcas_sharpen = false;   // HDR-safe FidelityFX RCAS sharpening compute pass on DLSS output
  float rcas_strength = 0.45f; // [0.0..1.0]
  bool auto_drs = false;       // Automatic Dynamic Resolution Scaling targeting a base rendered FPS
  int auto_drs_target_fps = 70;
  float auto_drs_min = 0.58f;
  float auto_drs_max = 0.80f;
  bool dred = false;  // development: D3D12 crash breadcrumbs (dred.hpp), read at startup
  bool flip_jitter_x = false;
  bool flip_jitter_y = false;
  bool flip_motion = false;
  bool use_depth_copy = false;
  bool remote_control = false;  // dev remote.txt polling (off by default to avoid periodic filesystem syscalls)
  // UI / QoL: floating performance HUD, on-screen toasts, customizable hotkeys, and optional VRAM Guard.
  int hud_toggle_key = VK_F10;
  int fg_toggle_key = VK_F11;
  int scale_cycle_key = 0;    // 0 = disabled
  int rcas_toggle_key = 0;    // 0 = disabled
  int profile_cycle_key = 0;  // 0 = disabled
  int compare_hold_key = 0;   // 0 = disabled (hold to preview native TAA, release to restore DLSS)
  int screenshot_key = 0;     // 0 = disabled (clean PNG screenshot without mod HUD)
  bool show_hud = false;
  int hud_corner = 0;  // 0: top-left, 1: top-right, 2: bottom-left, 3: bottom-right
  bool hud_free_pos = false;
  float hud_pos_x = 14.0f;
  float hud_pos_y = 14.0f;
  int hud_offset_x = 14;
  int hud_offset_y = 14;
  float hud_scale = 1.0f;
  bool hud_show_low = true;
  bool hud_show_latency = true;
  bool hud_show_mode = true;
  bool hud_show_vram = true;
  bool hud_graph = true;
  bool hud_compact = false;    // single-line minimal HUD bar
  bool hud_auto_hide = false;  // hide HUD automatically during menus / loading screens
  float hud_opacity = 0.68f;
  bool show_toasts = true;
  bool vram_guard = false;
  bool vram_guard_tier2 = false;  // optional emergency tier: pauses Tree Wind & caps Auto-DRS at threshold+3%
  int vram_guard_pct = 92;
  // Suite 4: Official NVIDIA Streamline DLSS-G flags, RR vegetation responsivity, Multi-mode Compare, and Benchmark.
  bool fg_menu_detection = true;
  float fg_dynamic_target_fps = 0.0f;  // 0 = display refresh rate (Dynamic MFG on RTX 50)
  float fg_depth_separation = 40.0f;   // sl::Constants::minRelativeLinearDepthObjectSeparation (5..120)
  bool fg_show_only_interpolated = false;  // dev flag: eShowOnlyInterpolatedFrame
  float rr_veg_responsivity = 0.0f;    // [-1..0] negative favors stability on grass under RR Preset F
  int compare_mode = 0;                // 0 = Native TAA, 1 = RCAS OFF, 2 = Wind+NPC MV OFF
  int benchmark_key = 0;               // 0 = disabled
  int benchmark_duration_sec = 15;     // 10 / 15 / 30 / 60s
};

constexpr float kMinRenderScale = 0.33f;

Config g_config;
int g_last_fg_mode = 2;              // remembered non-zero Frame Generation mode for live F11 toggle
float g_manual_render_scale = 1.0f;  // user's saved manual scale (preserved while Auto-DRS varies render_scale)
bool g_profile_saved[3] = {};        // cached presence of [Profile1]..[Profile3] in EldenRingDLSS.ini
std::string g_profile_names[3] = {"Profile 1", "Profile 2", "Profile 3"};
std::string g_profile_summaries[3];
int g_active_profile_slot = 0;       // last loaded profile slot (1..3) for ProfileCycleKey
std::atomic<bool> g_compare_active{false};
int g_compare_active_mode = 0;
bool g_compare_prev_enabled = false;
bool g_compare_prev_rcas = false;
bool g_compare_prev_wind = false;
bool g_compare_prev_npc = false;
std::atomic<int> g_png_shot_pending{0};  // 2: skip HUD next overlay, 1: capture back buffer cleanly, 0: idle
int g_display_refresh_hz = 60;
std::string g_gpu_name = "Unknown GPU";
std::atomic<bool> g_window_focused{true};
std::atomic<uint64_t> g_dlss_vram_bytes{0};
std::atomic<uint64_t> g_output_bytes{0};

struct DllVersions {
  std::string dlss;
  std::string dlssd;
  std::string fg;
};
DllVersions g_dll_versions;

// HDR-safe RCAS sharpening pass (protected by g_dlss_mutex) and Auto-DRS state.
erdlss::Rcas g_rcas;
erdlss::AutoDrsController g_auto_drs;
std::atomic<float> g_dlss_min_scale{0.50f};
std::atomic<uint64_t> g_last_scene_frame{0};
std::atomic<float> g_pc_latency_ms{0.0f};
std::atomic<float> g_gpu_busy_ms{0.0f};
std::atomic<float> g_cpu_sim_ms{0.0f};
std::atomic<float> g_os_queue_ms{0.0f};
std::atomic<int> g_drs_direction{0};
std::atomic<uint64_t> g_drs_direction_ms{0};
std::atomic<bool> g_drs_cpu_skip{false};

// Telemetry, DXGI VRAM monitor, VRAM Guard, Benchmark Recorder, Toast notifications, and in-UI GPU profiler state.
std::mutex g_dxgi_mutex;
IDXGIAdapter3* g_dxgi_adapter = nullptr;

std::mutex g_telemetry_mutex;
erdlss::FrameTimeTracker g_ft_tracker;
uint64_t g_vram_usage_bytes = 0;
uint64_t g_vram_budget_bytes = 0;
float g_vram_pct = 0.0f;
erdlss::VramGuardState g_vram_guard;
std::atomic<bool> g_vram_guard_ssr_paused{false};
std::atomic<bool> g_vram_guard_tier2_paused{false};
std::atomic<uint64_t> g_overlay_last_ms{0};  // updated while the ReShade settings panel is open

std::mutex g_bench_mutex;
erdlss::BenchmarkRecorder g_bench;
erdlss::BenchmarkSummary g_bench_run_a;
erdlss::BenchmarkSummary g_bench_run_b;
std::atomic<bool> g_bench_running{false};

struct ToastState {
  std::mutex mutex;
  std::string message;
  uint64_t start_ms = 0;
  static constexpr uint64_t kDurationMs = 2200;
  static constexpr uint64_t kFadeMs = 450;
};
ToastState g_toast;
std::atomic<uint64_t> g_toast_until_ms{0};

std::atomic<bool> g_ui_profile_request{false};
std::atomic<bool> g_ui_profile_running{false};
std::mutex g_ui_profile_mutex;
std::string g_ui_profile_status;
std::vector<erdlss::GpuProfiler::PassSummary> g_ui_profile_passes;
fs::path g_addon_dir;
fs::path g_ini_path;

device* g_device = nullptr;
erdlss::Dlss g_dlss;

// NGX (DLSS) and NVAPI (Reflex) start on a thread of their own once the game's device exists (StartNvidia). ReShade
// reports the device from inside the game's D3D12CreateDevice, and under Proton NGX's start never returned there
// (GitHub issue #1). Until g_nvidia_ready, g_dlss and g_reflex belong to that thread and the game keeps its TAA.
std::thread g_nvidia_thread;
std::atomic<bool> g_nvidia_ready{false};
std::atomic<uint64_t> g_nvidia_start_ms{0};  // GetTickCount64() when the thread started

// Wind motion vectors. Animated materials' G-buffer pipelines are kept from pipeline creation (shaders and states),
// so the stream-output copies can be built whenever the feature is switched on.
struct WindSource {
  std::string name;
  pipeline_layout layout = {0};
  std::vector<uint8_t> vs, ps;
  std::vector<std::string> semantics;  // one per input element
  std::vector<input_element> elements;  // semantic pointers are refreshed from `semantics` before use
  blend_desc blend;
  rasterizer_desc rasterizer;
  depth_stencil_desc depth_stencil;
  std::vector<format> render_targets;
  format depth_format = format::unknown;
  uint32_t sample_mask = UINT32_MAX, sample_count = 1;
  primitive_topology topology = primitive_topology::triangle_list;
  bool other_stages = false;  // hull, domain or geometry shader: no full copy
};
std::mutex g_wind_mutex;
std::unordered_map<uint64_t, WindSource> g_wind_sources;
erdlss::WindMotion g_wind;
erdlss::WindPort g_wind_port;
std::atomic<bool> g_wind_ready{false};
std::atomic<bool> g_port_ready{false};
std::atomic<bool> g_wind_failed{false};
std::atomic<bool> g_trees_failed{false};
erdlss::SkinMotion g_skin;  // NPC motion vectors: previous-pose bones for the stream-output path
erdlss::PreLists g_pre;     // the tree wind and NPC patches, run right before the command list that planned them
// Development (remote "treebatch"): where tree wind patches run. 1 (default): before the command list that drew them;
// 0 ("off"): inline at their draws, as before 2026-10-21; 2 ("verify"): before the list and checked at each draw;
// 3 ("alternate"): before the list in odd frames and inline in even ones, for A/B dumps of neighboring frames.
std::atomic<int> g_tree_mode{1};
std::atomic<uint64_t> g_tree_jobs_before{0}, g_tree_jobs_inline{0};    // tree patches recorded, by placement
std::atomic<uint64_t> g_tree_frame_before{0}, g_tree_frame_inline{0};  // of those, the frame's (at its TAA)
std::atomic<bool> g_skin_failed{false};
std::atomic<int> g_npc_stage{3};  // development (ini NpcStage, remote "npcstage"): see StreamSkinDraw
// Development counts of skinned main-camera draws: seen, left to the game (velocity), and where the others stopped.
struct NpcCounts {
  std::atomic<uint64_t> seen{0}, velocity{0}, prepare{0}, inputs{0}, patch{0}, streamed{0}, replaced{0};
  std::atomic<uint64_t> not_player{0};  // of `streamed`, parts the game draws velocity for that are not the player's
  std::atomic<uint64_t> forward{0};     // of `streamed`, forward-pass draws (IsForwardSkinMaterial)
};
NpcCounts g_npc_counts;
// Mesh parts (PartKey) that the game draws velocity for, with the frame it last did: the player's always; with the
// game's motion blur on, also nearby creatures, which the game may stop drawing velocity for. The player's are left to
// the game while it does (StreamSkinDraw).
std::shared_mutex g_velocity_mutex;
std::unordered_map<uint32_t, uint64_t> g_velocity_parts;
// Skinned pipelines that write the stencil's object class (the top two bits, replaced by the reference value), with
// their material names; read at every skinned draw the game also draws velocity for.
std::shared_mutex g_stencil_writers_mutex;
std::unordered_map<uint64_t, std::string> g_stencil_writers;
erdlss::ObjectBlur g_object_blur;
std::atomic<bool> g_object_blur_failed{false};
erdlss::Reflex g_reflex;
// DLSS Frame Generation through Streamline (ini FrameGeneration); while Streamline runs, its Reflex replaces g_reflex.
erdlss::FrameGeneration g_fg;
erdlss::GpuProfiler g_profiler;  // dev remote "gpuprofile"
std::atomic<uint64_t> g_blur_frame{0};  // g_frame of the game's last motion blur (0: not seen)
std::atomic<uint64_t> g_wind_errors{0};
std::atomic<uint64_t> g_wind_resolves{0};
std::string g_wind_error;  // first error, under g_wind_mutex
std::mutex g_dlss_mutex;

std::shared_mutex g_pipeline_mutex;
std::unordered_map<uint64_t, PipelineMeta> g_pipelines;

void SetPipelineFlag(uint64_t pipeline, uint16_t flag) {
  std::unique_lock lock(g_pipeline_mutex);
  g_pipelines[pipeline].flags |= flag;
}

std::mutex g_scene_mutex;
SceneParams g_scene;  // most recent valid scene constants, for command lists without their own
std::atomic<uint64_t> g_scene_rejected{0};  // scene constants of the right size from other cameras (other depth)
std::atomic<uint64_t> g_scene_accept_frame{0};
std::atomic<uint64_t> g_depth{0};
std::atomic<uint64_t> g_depth_copy{0};
std::atomic<uint32_t> g_render_width{0};   // the TAA's target size (= output size)
std::atomic<uint32_t> g_render_height{0};
std::atomic<uint32_t> g_input_width{0};    // the scene's top-left share of it at the last TAA
std::atomic<uint32_t> g_input_height{0};

// The engine's dynamic-resolution scale, held at the render scale while DLSS is on, and the TAA's jitter cycle,
// lengthened while upscaling.
erdlss::RenderScale g_render_scale;
erdlss::TaaJitter g_taa_jitter;
bool g_render_scale_missing = false;  // the pattern was not found
bool g_render_scale_set = false;      // a scale below 1 was written
bool g_mv_full_basis = false;         // development: motion vectors in output instead of render heights

// Upscaling (render scale below 1). Everything after the TAA runs at the render size, as the engine intends, and on
// PC nothing scales the finished scene up: the final composite (GXSimple_BlendUI) reads HDRScene one to one. So the
// TAA only passes the jittered image on and records the frame's DLSS inputs, and DLSS upscales HDRScene (tonemapped,
// display-encoded) at the composite, before the UI goes on top at full size.
struct UpscaleInputs {
  resource depth = {0}, motion = {0};
  uint32_t width = 0, height = 0;  // render size: the scene's top-left share of the targets
  float jitter_x = 0, jitter_y = 0, mv_scale = 0;
  bool reset = false;
  uint64_t frame = 0;  // g_frame when recorded; used in that frame only
};
UpscaleInputs g_upscale;                     // under g_dlss_mutex
std::atomic<uint64_t> g_last_upscale{0};     // g_frame of the last upscaled frame (either path)
// g_frame when DLSS last asked for the render scale without upscaling: when the feature was created, and when the
// engine renders at full size with a feature for the scale (e.g. after a loading screen, where nothing upscaled and
// the scale went back to 1). The feature only takes the scaled size, so the engine switches first.
std::atomic<uint64_t> g_scale_requested{0};
bool g_upscale_at_composite = false;         // development (remote "upscaleat"): the composite path above
std::atomic<uint32_t> g_jitter_phases{0};   // development (remote "jitter <phases>"; 0 = from the scale)

// Upscaling at the TAA (the default, NVIDIA's placement): DLSS runs where DLAA does. The engine queues the passes
// after the TAA with render-size viewports and constants before the TAA even runs (docs/recon.md, round 4), so each
// one recorded after the TAA in its command list is corrected as it is recorded (CorrectPostPass), and the buffers
// they read that the scene rendered at the render size are stretched to full size first (stretch.hpp).
// Shared shader-visible CBV/SRV/UAV descriptor ring used by Stretch, ObjectBlur, WaterSsr, RrGuides, AoUpscale and
// FrameGeneration so consecutive add-on passes reuse one heap without redundant SetDescriptorHeaps switches.
erdlss::SharedSrvRing g_shared_srv_ring;
erdlss::Stretch g_stretch;
bool g_stretch_failed = false;
bool g_post_fix = true;                       // development (remote "postfix on|off")
bool g_stretch_inputs = true;                 // development (remote "stretch on|off")
// Ray Reconstruction (MakeRrGuides, ReplaceTaa): its guide buffers, drawn at the sun light pass, and whether the last
// TAA ran it (the game's ray tracing denoiser passes its input through meanwhile).
erdlss::RrGuides g_rr_guides;
bool g_rr_guides_failed = false;
erdlss::AoUpscale g_ao_upscale;
bool g_ao_upscale_failed = false;
std::atomic<uint64_t> g_ao_upscales{0};
std::atomic<uint64_t> g_guides_frame{0}, g_guides_runs{0};
std::atomic<bool> g_rr_active{false};
std::atomic<uint64_t> g_rr_last_frame{0};
std::atomic<float> g_rr_scale{1.0f};
std::atomic<int> g_rr_preset{0};  // remote "rrpreset 0|4|5|6": NVIDIA's default (F), D, E (transformer) or F
std::atomic<uint32_t> g_rt_refit_every{2};  // remote "rtrefit <N>": refit vegetation every Nth frame
std::atomic<float> g_rt_near{20.0f}, g_rt_far{50.0f};  // RT BLAS distance refit thresholds (meters)
// The frame of the last DispatchRays: Ray Reconstruction only runs while the game's ray tracing is on (without it
// there is nothing to denoise and DLSS super resolution is cheaper).
std::atomic<uint64_t> g_last_rays_frame{0};
std::string g_rr_dump_name;  // remote "rrdump <name>": the next RR frame's guides and noisy color (under g_dump_mutex)
// The scene color the TAA reads (its SourceTex), for the pass log. (Not a rule for corrections: the game draws into it
// again after the TAA.)
std::atomic<uint64_t> g_taa_source{0};
// Command list kinds: the pipeline name of each signature, for logs.
std::mutex g_kind_names_mutex;
std::unordered_map<uint64_t, std::string> g_kind_names;
// The main camera's position (SC_CameraPos) from the last accepted scene constants, for the ray tracing refit schedule.
std::mutex g_camera_mutex;
float g_camera_pos[3] = {0, 0, 0};
bool g_camera_valid = false;
std::atomic<uint64_t> g_post_fixes{0};        // corrected passes, for the overlay and logs
// The engine records its jobs' command lists in parallel, so the passes after the TAA are mostly in other lists,
// recorded at the same time. Their order shows when they are submitted: every list submitted after the TAA's in a
// frame is post-processing. Lists are recognized by their first pipeline; kinds seen only after the TAA are corrected
// when they are recorded in later frames. Kinds not seen yet, and those that may change sides (g_dual_rule), are
// decided at submission.
std::mutex g_kinds_mutex;
// Signature -> where it was submitted in its last 64 frames with a TAA (bit set = after the TAA). The game does not
// keep every list on one side: the list with the fire's heat distortion and sparks comes after the TAA almost always
// but before it every 10-20 seconds (without upscaling both orders give the same image), and the title screen orders
// some lists differently. The majority decides; a kind marked as both for good stayed uncorrected in the world.
struct ListKind {
  uint64_t history = 0;
  uint32_t count = 0;
  uint64_t last_log = 0;
  bool mixed = false;  // seen on both sides at some point: decided at submission from then on
};
std::unordered_map<uint64_t, ListKind> g_list_kinds;  // under g_kinds_mutex

// This frame's submitted lists (signature, after the TAA), learned at present only if the frame had a TAA: menus and
// loading screens have none.
std::vector<std::pair<uint64_t, bool>> g_frame_lists;  // under g_kinds_mutex
bool g_frame_taa_submitted = false;  // under g_kinds_mutex; reset at the frame's end
bool g_frame_closed_by_ui = false;   // the frame's UI composite list was submitted (under g_kinds_mutex)
uint64_t g_early_list_frames = 0;    // frames whose next-frame lists came before present
std::atomic<float> g_last_post_scale_x{1.0f}, g_last_post_scale_y{1.0f};  // the last upscaled TAA's share
std::atomic<uint32_t> g_last_out_width{0}, g_last_out_height{0};
std::atomic<uint64_t> g_motion_src{0};       // the scene's motion: the motion prep pass's g_MoveTex
std::atomic<uint64_t> g_emissive{0};         // the emissive buffer: EmissiveToGlowPS's source
std::atomic<uint64_t> g_half_depth{0};       // the half-size depth: LensSimu2_ComputeCoCF's

// Water reflections at the native size while upscaling (water_ssr.hpp; docs/recon.md). The engine's chain is recorded
// in one command list: the half-size depth's 2x2 downscale (whose source, a copy of the full-size depth, the add-on's
// depth pass reads), GXSsrConvertDepth (where the add-on decides for the chain and runs that pass), the water's
// reflection draws, then a downscale and two blurs per mip. The water's lighting reads the result in the forward pass,
// recorded in another list.
erdlss::WaterSsr g_water_ssr;  // under g_ssr_mutex
std::mutex g_ssr_mutex;
bool g_ssr_failed = false;                   // its pipeline could not be made (under g_ssr_mutex)
std::atomic<bool> g_ssr_chain{false};        // the latest chain was drawn into the add-on's textures
std::atomic<uint64_t> g_ssr_chain_frame{0};  // g_frame of the latest such chain
std::atomic<uint64_t> g_ssr_prev_full{0};    // g_frame of the latest SampleColor1 that filled its whole target
// The engine's textures: the reflection (g_RLRTexture), the blur's intermediate and the linear depth.
std::atomic<uint64_t> g_ssr_reflection{0}, g_ssr_blur{0}, g_ssr_linear{0};
std::mutex g_ssr_sources_mutex;
std::unordered_map<uint64_t, uint64_t> g_ssr_depth_sources;  // half-size depth -> the full-size depth it came from
std::atomic<uint64_t> g_ssr_chains{0}, g_ssr_water{0}, g_ssr_steps{0}, g_ssr_lit{0}, g_ssr_misses{0};
std::atomic<uint64_t> g_ssr_lit_dual{0};  // of g_ssr_lit, those in lists decided at submission

// Development pass log (remote "passlog"): every draw after the TAA in one frame, with its viewport and targets.
std::mutex g_passlog_mutex;
std::atomic<uint64_t> g_passlog_frame{0};  // the frame to log, 0 = off
std::vector<std::string> g_passlog;
std::shared_mutex g_name_mutex;
std::unordered_map<uint64_t, std::string> g_pipeline_names;  // pixel shader names of non-material pipelines

// States the game leaves a few textures in, from its barriers, for the add-on's own transitions of them.
struct Watched {
  std::atomic<uint64_t> res{0};
  std::atomic<uint32_t> usage{0};  // resource_usage, 0 = no barrier seen yet
};
Watched g_watched[12];
std::mutex g_watched_mutex;
// ReShade calls destroy_resource before Release. Serialize cache use with invalidation; recursive because native
// passes can create/destroy their own resources and reenter the callbacks on the same thread.
std::recursive_mutex g_resource_cache_mutex;
std::atomic<bool> g_track_resource_states{false};

void Watch(uint64_t res) {
  if (res == 0) return;
  std::lock_guard lock(g_watched_mutex);
  for (Watched& w : g_watched)
    if (w.res.load(std::memory_order_relaxed) == res) return;
  for (int round = 0; round < 2; ++round) {
    for (Watched& w : g_watched) {
      uint64_t expected = 0;
      if (w.res.compare_exchange_strong(expected, res)) {
        w.usage.store(0, std::memory_order_relaxed);
        return;
      }
    }
    for (Watched& w : g_watched) w.res.store(0, std::memory_order_relaxed);  // full: the game recreated its targets; start over
  }
}

resource_usage WatchedUsage(uint64_t res) {
  std::lock_guard lock(g_watched_mutex);
  for (const Watched& w : g_watched)
    if (w.res.load(std::memory_order_relaxed) == res)
      return static_cast<resource_usage>(w.usage.load(std::memory_order_relaxed));
  return resource_usage::undefined;
}

// resource_usage and D3D12 states share their bits for textures; "general" is COMMON.
D3D12_RESOURCE_STATES ToD3D12(resource_usage usage) {
  const auto v = static_cast<uint32_t>(usage);
  if (v & 0x80000000u) return D3D12_RESOURCE_STATE_COMMON;
  return static_cast<D3D12_RESOURCE_STATES>((v & 0x7FFFu) | ((v & 0x8000u) ? 0x1u : 0u));
}

std::atomic<uint64_t> g_frame{0};
bool RayTracingActive() {
  const uint64_t last = g_last_rays_frame.load();
  return last != 0 && g_frame.load() - last < 30;
}

// 0 unknown, 1 only before the TAA, 2 only after it, 3 both but mostly before, 4 both but mostly after. Kinds 2 and 4
// are corrected. Caller holds g_kinds_mutex.
int KindState(uint64_t signature) {
  const auto it = g_list_kinds.find(signature);
  if (it == g_list_kinds.end() || it->second.count == 0) return 0;
  const uint32_t n = it->second.count;
  const uint64_t mask = n >= 64 ? ~0ull : (1ull << n) - 1;
  const uint32_t after = static_cast<uint32_t>(std::popcount(it->second.history & mask));
  // A kind once seen on both sides keeps being decided at submission (correct on either side): with a plain window
  // the grace flame's list fell back to "before" after 64 frames and flashed in the wrong place when it next came
  // after the TAA.
  if (after == 0) return it->second.mixed ? 3 : 1;
  if (after == n) return it->second.mixed ? 4 : 2;
  return after * 2 > n ? 4 : 3;
}
std::atomic<float> g_frame_time_ms{16.7f};
std::atomic<bool> g_reset{true};
std::atomic<bool> g_recreate{false};

// DLSS writes here (it needs a UAV); the result is then copied into the game's TAA render target.
resource g_output = {0};
uint32_t g_output_width = 0, g_output_height = 0;
format g_output_format = format::unknown;
struct Retired {
  resource res;
  uint64_t frame;
};
std::vector<Retired> g_retired;
std::atomic<bool> g_has_retired{false};

// The tonemapper's exposure (cbSceneParam.SC_SceneExposure, equal to cbToneMap.g_ToneMapSceneLumScale) for DLSS,
// uploaded every frame through a small ring in an upload heap.
constexpr uint32_t kExposureSlots = 8;
constexpr uint32_t kExposureSlotBytes = 512;  // D3D12 texture copies need 512-byte aligned buffer offsets
resource g_exposure = {0};
resource g_exposure_upload = {0};
uint8_t* g_exposure_mapped = nullptr;

// Bias-current-color mask for DLSS, computed from the TAA's stencil copy by vegetation_mask.hlsl.
constexpr uint32_t kVegetationClass = 3;
pipeline_layout g_mask_layout = {0};
pipeline g_mask_pipeline = {0};
bool g_mask_failed = false;
resource g_mask = {0};
resource_view g_mask_uav = {0};
std::mutex g_stencil_views_mutex;
std::unordered_map<uint64_t, resource_view> g_stencil_views;  // stencil copy -> its R8_UINT view

float g_applied_mip_bias = 0.0f;  // bias in effect for this session (fixed at startup)
std::atomic<uint64_t> g_biased_samplers{0};

// Development dump of the TAA's inputs (remote command "mv <frames> [name]"): g_MoveTex, SourceTex and
// g_StencilTex of consecutive frames, copied into readback buffers at the TAA draw and saved to shots/ a few
// frames later.
struct Readback {
  resource buffer;
  uint32_t width, height, row_pitch, bytes_per_pixel;
  format fmt;
  uint64_t frame;
  std::string name;
  std::string note;  // appended to the .txt line
};
std::mutex g_dump_mutex;
std::atomic<int> g_dump_remaining{0};
std::string g_dump_name;
uint64_t g_dump_start = 0, g_dump_last = 0;
std::vector<Readback> g_dumps;

// Development statistics of the game's material draws (remote command "vegstats <frames>"). Material vertex shaders
// keep their debug names (...\rasterize\M[...]\Shader\<name>@[cl].vpo.pdb); wind-animated ones read
// cbPerFrame.FC_GlobalTime.
struct MaterialVs {
  std::string name;
  pipeline_layout layout = {0};
  bool reads_time = false;
  bool reads_forces = false;
  bool is_tree = false;
  uint32_t name_hash = 0;
};
std::shared_mutex g_material_mutex;
std::unordered_map<uint64_t, MaterialVs> g_material_vs;  // pipeline -> its material vertex shader

// Stage 3 experiments (remote "drs", "drsforce"): the engine's dynamic-resolution screen percentages.
erdlss::EngineResolution g_engine_res;
std::mutex g_drs_mutex;
bool g_drs_forcing = false;
uint32_t g_drs_offset = erdlss::EngineResolution::kPrimaryPercentage;
float g_drs_values[4] = {1, 1, 1, 1};

// Stage 3 probe (remote "drsprobe"): the frame's resolution constants as last observed.
erdlss::DrsProbe g_drs_probe;
std::mutex g_drs_obs_mutex;
erdlss::DrsObservation g_drs_obs;

// Development dump of SpeedTree wind (remote "treedump <frames>"): the frames [first, end) are recorded.
erdlss::TreeDump g_tree_dump;
std::atomic<uint64_t> g_tree_first{0}, g_tree_end{0};
struct MaterialStat {
  uint64_t draws = 0, vertices = 0;
  bool reads_time = false, reads_forces = false;
  pipeline_layout layout = {0};
};
struct TimeSample {
  uint64_t frame;
  float time, dt;
};
std::mutex g_stats_mutex;
std::atomic<int> g_stats_remaining{0};          // frames left to count
std::map<std::string, MaterialStat> g_stats;  // "<pass> <shader>"
std::vector<TimeSample> g_time_samples;

std::atomic<uint64_t> g_taa_draws{0};
std::atomic<uint64_t> g_dlss_frames{0};
std::atomic<uint64_t> g_failures{0};
std::mutex g_info_mutex;
std::string g_taa_info = "TAA pass not seen yet.";
std::string g_logged_info;

void Log(reshade::log::level level, const std::string& message) {
  reshade::log::message(level, ("[ERDLSS] " + message).c_str());
}

// Which ray generation shader the sun shadow dispatch runs (rt_pipeline.hpp): 0 the game's, 1 our port, 2 our port
// plus the AO at the render size (PCG noise), 3 the same with blue noise, 4 (default) with blue noise animated over
// frames. Ini RtShadowRayGen (read only), remote "rtgen".
std::atomic<int> g_rt_shadow_raygen{4};

// Modes 2-4 (1 AO and 1 sun shadow ray per pixel at the render size, unless rtsamples says otherwise) replace the
// game's ray generation only while Ray Reconstruction runs, which denoises them; otherwise the game's own shaders run.
bool RrProcessingActive() {
  return g_config.enabled && g_config.ray_reconstruction && !g_upscale_at_composite && !g_recreate.load() &&
         g_rr_active.load() && g_rr_scale.load() == g_config.render_scale &&
         g_frame.load() <= g_rr_last_frame.load() + 1;
}
bool OurAoActive() { return g_rt_shadow_raygen.load() >= 2 && RrProcessingActive(); }

// Every early return restores denoising for subsequent frames. Only a successful RR evaluation enables raw
// processing; its settings and frame also have to match at the earlier lighting passes.
struct RrEvaluation {
  bool applied = false;
  ~RrEvaluation() {
    if (!applied) g_rr_active = false;
  }
  void Complete(bool rr) {
    applied = true;
    g_rr_scale = g_config.render_scale.load();
    g_rr_last_frame = g_frame.load();
    g_rr_active = rr;
  }
};

void SetDlssEnabled(bool enabled) {
  g_rr_active = false;
  g_config.enabled = enabled;
  g_reset = true;
}

void SetRayReconstruction(bool enabled) {
  g_rr_active = false;
  g_config.ray_reconstruction = enabled;
  g_recreate = true;
}

void SetObjectBlur(bool enabled) {
  if (enabled) g_track_resource_states = true;
  g_config.object_blur = enabled;
}

void ApplyFgOptions() {
  if (!g_fg.loaded()) return;
  g_fg.SetMenuDetection(g_config.fg_menu_detection);
  g_fg.SetDynamicResolution(g_config.auto_drs);
  g_fg.SetDynamicTargetFps(g_config.fg_dynamic_target_fps);
  g_fg.SetDepthSeparation(g_config.fg_depth_separation);
  g_fg.SetShowOnlyInterpolated(g_config.fg_show_only_interpolated);
}

void SetRenderScale(float scale) {
  g_rr_active = false;
  g_config.render_scale = erdlss::NormalizeRenderScale(scale, kMinRenderScale);
  if (g_config.render_scale < 1.0f) g_track_resource_states = true;
  ApplyFgOptions();
}

int QueryDisplayRefreshHz() {
  DEVMODEW dm = {};
  dm.dmSize = sizeof(dm);
  if (EnumDisplaySettingsW(nullptr, ENUM_CURRENT_SETTINGS, &dm) && dm.dmDisplayFrequency >= 30 &&
      dm.dmDisplayFrequency <= 1000) {
    return static_cast<int>(dm.dmDisplayFrequency);
  }
  return 60;
}

bool CopyTextToClipboard(const std::string& text) {
  if (text.empty() || !OpenClipboard(nullptr)) return false;
  EmptyClipboard();
  HGLOBAL hmem = GlobalAlloc(GMEM_MOVEABLE, text.size() + 1);
  if (hmem == nullptr) {
    CloseClipboard();
    return false;
  }
  void* const dst = GlobalLock(hmem);
  if (dst != nullptr) {
    std::memcpy(dst, text.data(), text.size() + 1);
    GlobalUnlock(hmem);
    if (SetClipboardData(CF_TEXT, hmem) == nullptr) GlobalFree(hmem);
  } else {
    GlobalFree(hmem);
  }
  CloseClipboard();
  return true;
}

void ApplyReflexSettings() {
  const int mode = std::clamp(g_config.reflex, 0, 2);
  const uint32_t cap =
      g_config.reflex_fps_cap > 0 ? static_cast<uint32_t>(std::clamp(g_config.reflex_fps_cap, 30, 240)) : 0u;
  if (g_fg.loaded()) {
    g_fg.SetReflex(mode);
    g_fg.SetFpsLimit(cap);
  } else if (g_nvidia_ready) {
    g_reflex.SetMode(mode, cap);
  }
}

std::string QueryDllVersion(const fs::path& path) {
  DWORD dummy = 0;
  const DWORD size = GetFileVersionInfoSizeW(path.c_str(), &dummy);
  if (size == 0) return "not found";
  std::vector<BYTE> data(size);
  if (!GetFileVersionInfoW(path.c_str(), 0, size, data.data())) return "unknown";
  VS_FIXEDFILEINFO* info = nullptr;
  UINT len = 0;
  if (!VerQueryValueW(data.data(), L"\\", reinterpret_cast<void**>(&info), &len) || info == nullptr) return "unknown";
  char buf[48];
  std::snprintf(buf, sizeof(buf), "%u.%u.%u.%u", HIWORD(info->dwFileVersionMS), LOWORD(info->dwFileVersionMS),
                HIWORD(info->dwFileVersionLS), LOWORD(info->dwFileVersionLS));
  return buf;
}

void ShowToast(std::string message) {
  if (!g_config.show_toasts || message.empty()) return;
  const uint64_t now = GetTickCount64();
  {
    std::lock_guard lock(g_toast.mutex);
    g_toast.message = std::move(message);
    g_toast.start_ms = now;
  }
  g_toast_until_ms.store(now + ToastState::kDurationMs, std::memory_order_relaxed);
}
std::mutex g_rt_ao_mutex;
resource g_rt_ao_copy = {0};                  // the shadow output copied after our dispatch, under g_rt_ao_mutex
std::atomic<uint64_t> g_rt_ao_copy_frame{0};  // frame of the last copy + 1 (0: none)

// --- Configuration -----------------------------------------------------------------------------------------

int ReadInt(const wchar_t* key, int fallback) {
  return static_cast<int>(GetPrivateProfileIntW(L"EldenRingDLSS", key, fallback, g_ini_path.c_str()));
}

void WriteInt(const wchar_t* key, int value) {
  WritePrivateProfileStringW(L"EldenRingDLSS", key, std::to_wstring(value).c_str(), g_ini_path.c_str());
}

float ReadFloat(const wchar_t* key, float fallback) {
  wchar_t text[32] = {};
  GetPrivateProfileStringW(L"EldenRingDLSS", key, L"", text, 32, g_ini_path.c_str());
  wchar_t* end = nullptr;
  const float value = std::wcstof(text, &end);
  return end != text ? value : fallback;
}

void WriteFloat(const wchar_t* key, float value) {
  wchar_t text[32];
  std::swprintf(text, 32, L"%.2f", value);
  WritePrivateProfileStringW(L"EldenRingDLSS", key, text, g_ini_path.c_str());
}

void RefreshProfileMetadata(int slot) {
  if (slot < 1 || slot > 3) return;
  wchar_t sec[16];
  std::swprintf(sec, 16, L"Profile%d", slot);
  const bool saved = GetPrivateProfileIntW(sec, L"Saved", 0, g_ini_path.c_str()) != 0;
  g_profile_saved[slot - 1] = saved;

  wchar_t wname[64] = {};
  GetPrivateProfileStringW(sec, L"Name", L"", wname, 64, g_ini_path.c_str());
  std::string name;
  for (wchar_t c : wname) {
    if (c == L'\0') break;
    if (c >= 32 && c < 127) name.push_back(static_cast<char>(c));
  }
  g_profile_names[slot - 1] = name.empty() ? ("Profile " + std::to_string(slot)) : name;
  if (!saved) {
    g_profile_summaries[slot - 1].clear();
    return;
  }

  auto ri = [&](const wchar_t* k, int fb) {
    return static_cast<int>(GetPrivateProfileIntW(sec, k, fb, g_ini_path.c_str()));
  };
  auto rf = [&](const wchar_t* k, float fb) {
    wchar_t t[32] = {};
    GetPrivateProfileStringW(sec, k, L"", t, 32, g_ini_path.c_str());
    wchar_t* end = nullptr;
    const float v = std::wcstof(t, &end);
    return end != t ? v : fb;
  };
  const bool en = ri(L"Enabled", 1) != 0;
  const bool rr = ri(L"RayReconstruction", 0) != 0;
  const bool drs = ri(L"AutoDrs", 0) != 0;
  const float sc = erdlss::NormalizeRenderScale(rf(L"RenderScale", 1.0f), kMinRenderScale);
  const bool rcas = ri(L"RcasSharpen", 0) != 0;
  const float rcas_str = std::clamp(rf(L"RcasStrength", 0.45f), 0.0f, 1.0f);
  const int reflex = std::clamp(ri(L"Reflex", -1), -1, 2);
  const int cap = ri(L"ReflexFpsCap", -1);
  char buf[192];
  std::snprintf(buf, sizeof(buf), "%s %d%%%s%s%s",
                !en ? "TAA" : rr ? "DLSS RR" : drs ? "Auto-DRS" : (sc >= 0.99f ? "DLAA" : "DLSS"),
                static_cast<int>(std::lround(sc * 100.0f)),
                rcas ? " | RCAS" : "",
                reflex == 2 ? " | Reflex+B" : (reflex == 1 ? " | Reflex" : ""),
                cap > 0 ? " | Capped" : "");
  std::string summary = buf;
  if (rcas) {
    char rb[24];
    std::snprintf(rb, sizeof(rb), " %.2f", rcas_str);
    summary += rb;
  }
  if (cap > 0) summary += " (" + std::to_string(cap) + " FPS)";
  g_profile_summaries[slot - 1] = std::move(summary);
}

void LoadConfig() {
  g_config.enabled = ReadInt(L"Enabled", 0) != 0;
  g_config.preset = ReadInt(L"Preset", 0);
  g_config.render_scale = erdlss::NormalizeRenderScale(ReadFloat(L"RenderScale", 1.0f), kMinRenderScale);
  g_config.toggle_key = ReadInt(L"ToggleKey", VK_F9);
  g_config.game_sharpening = ReadInt(L"GameSharpening", 0) != 0;
  g_config.sharpen_strength = ReadFloat(L"SharpenStrength", 0.25f);
  g_config.game_exposure = ReadInt(L"GameExposure", 1) != 0;
  g_config.mip_bias = ReadFloat(L"MipBias", -1.0f);
  g_config.chromatic_aberration = ReadInt(L"ChromaticAberration", 1) != 0;
  g_config.vegetation_mask = ReadFloat(L"VegetationMask", 0.0f);
  g_config.wind_motion = ReadInt(L"WindMotion", 0) != 0;
  g_config.wind_capacity = std::max(1, std::min(ReadInt(L"WindCapacity", 8), 24));
  g_config.wind_mode = ReadInt(L"WindMode", 1) == 0 ? 0 : 1;
  g_config.wind_prepass = ReadInt(L"WindPrepass", 0) != 0;
  g_config.wind_trees = ReadInt(L"WindTrees", 1) != 0;
  g_config.npc_motion = ReadInt(L"NpcMotion", 0) != 0;
  g_config.object_blur = ReadInt(L"ObjectBlur", 0) != 0;
  g_config.reflex = std::clamp(ReadInt(L"Reflex", 0), 0, 2);
  const int fps_cap = ReadInt(L"ReflexFpsCap", 0);
  g_config.reflex_fps_cap = fps_cap <= 0 ? 0 : std::clamp(fps_cap, 30, 240);
  const int frame_generation = ReadInt(L"FrameGeneration", 0);
  g_config.frame_generation = frame_generation < 0 ? -1 : frame_generation < 2 ? 0 : std::min(frame_generation, 6);
  g_config.water_reflections = ReadInt(L"WaterReflections", 1) != 0;
  g_config.rcas_sharpen = ReadInt(L"RcasSharpen", 0) != 0;
  g_config.rcas_strength = std::clamp(ReadFloat(L"RcasStrength", 0.45f), 0.0f, 1.0f);
  g_config.auto_drs = ReadInt(L"AutoDrs", 0) != 0;
  g_config.auto_drs_target_fps = std::clamp(ReadInt(L"AutoDrsTargetFps", 70), 30, 180);
  g_config.auto_drs_min = std::clamp(ReadFloat(L"AutoDrsMin", 0.58f), 0.50f, 0.90f);
  g_config.auto_drs_max = std::clamp(ReadFloat(L"AutoDrsMax", 0.80f), g_config.auto_drs_min, 0.95f);
  g_manual_render_scale = g_config.render_scale.load();
  if (g_config.auto_drs)
    g_config.render_scale = std::clamp(g_manual_render_scale, g_config.auto_drs_min, g_config.auto_drs_max);
  g_npc_stage = std::clamp(ReadInt(L"NpcStage", 3), 1, 3);
  g_config.dred = ReadInt(L"Dred", 0) != 0;
  g_config.ray_reconstruction = ReadInt(L"RayReconstruction", 0) != 0;
  g_rr_preset = std::clamp(ReadInt(L"RrPreset", 0), 0, 6);
  g_rt_shadow_raygen = std::clamp(ReadInt(L"RtShadowRayGen", 4), 0, 4);
  g_rt_near = std::clamp(ReadFloat(L"RtRefitNear", 20.0f), 0.0f, 100.0f);
  g_rt_far = std::clamp(ReadFloat(L"RtRefitFar", 50.0f), g_rt_near.load(), 200.0f);
  g_rt_refit_every = static_cast<uint32_t>(std::clamp(ReadInt(L"RtRefitEvery", 2), 1, 8));
  g_config.wind_tree_capacity = std::max(1, std::min(ReadInt(L"WindTreeCapacity", 4), 16));
  g_config.flip_jitter_x = ReadInt(L"FlipJitterX", 0) != 0;
  g_config.flip_jitter_y = ReadInt(L"FlipJitterY", 0) != 0;
  g_config.flip_motion = ReadInt(L"FlipMotion", 0) != 0;
  g_config.use_depth_copy = ReadInt(L"UseDepthCopy", 0) != 0;
  g_config.remote_control = ReadInt(L"RemoteControl", 0) != 0;
  g_config.hud_toggle_key = ReadInt(L"HudToggleKey", VK_F10);
  g_config.fg_toggle_key = ReadInt(L"FgToggleKey", VK_F11);
  g_config.scale_cycle_key = ReadInt(L"ScaleCycleKey", 0);
  g_config.rcas_toggle_key = ReadInt(L"RcasToggleKey", 0);
  g_config.profile_cycle_key = ReadInt(L"ProfileCycleKey", 0);
  g_config.compare_hold_key = ReadInt(L"CompareHoldKey", 0);
  g_config.screenshot_key = ReadInt(L"ScreenshotKey", 0);
  g_config.show_hud = ReadInt(L"ShowHud", 0) != 0;
  g_config.hud_corner = std::clamp(ReadInt(L"HudCorner", 0), 0, 3);
  g_config.hud_free_pos = ReadInt(L"HudFreePos", 0) != 0;
  g_config.hud_pos_x = std::clamp(ReadFloat(L"HudPosX", 14.0f), 0.0f, 7680.0f);
  g_config.hud_pos_y = std::clamp(ReadFloat(L"HudPosY", 14.0f), 0.0f, 4320.0f);
  g_config.hud_offset_x = std::clamp(ReadInt(L"HudOffsetX", 14), 0, 240);
  g_config.hud_offset_y = std::clamp(ReadInt(L"HudOffsetY", 14), 0, 240);
  g_config.hud_scale = std::clamp(ReadFloat(L"HudScale", 1.0f), 0.80f, 1.40f);
  g_config.hud_show_low = ReadInt(L"HudShowLow", 1) != 0;
  g_config.hud_show_latency = ReadInt(L"HudShowLatency", 1) != 0;
  g_config.hud_show_mode = ReadInt(L"HudShowMode", 1) != 0;
  g_config.hud_show_vram = ReadInt(L"HudShowVram", 1) != 0;
  g_config.hud_graph = ReadInt(L"HudGraph", 1) != 0;
  g_config.hud_compact = ReadInt(L"HudCompact", 0) != 0;
  g_config.hud_auto_hide = ReadInt(L"HudAutoHide", 0) != 0;
  g_config.hud_opacity = std::clamp(ReadFloat(L"HudOpacity", 0.68f), 0.15f, 0.95f);
  g_config.show_toasts = ReadInt(L"ShowToasts", 1) != 0;
  g_config.vram_guard = ReadInt(L"VramGuard", 0) != 0;
  g_config.vram_guard_tier2 = ReadInt(L"VramGuardTier2", 0) != 0;
  g_config.vram_guard_pct = std::clamp(ReadInt(L"VramGuardPercent", 92), 80, 98);
  g_config.fg_menu_detection = ReadInt(L"FgMenuDetection", 1) != 0;
  g_config.fg_dynamic_target_fps = std::clamp(ReadFloat(L"FgDynamicTargetFps", 0.0f), 0.0f, 360.0f);
  g_config.fg_depth_separation = std::clamp(ReadFloat(L"FgDepthSeparation", 40.0f), 5.0f, 120.0f);
  g_config.rr_veg_responsivity = std::clamp(ReadFloat(L"RrVegResponsivity", 0.0f), -1.0f, 0.0f);
  g_config.compare_mode = std::clamp(ReadInt(L"CompareMode", 0), 0, 2);
  g_config.benchmark_key = ReadInt(L"BenchmarkKey", 0);
  g_config.benchmark_duration_sec = std::clamp(ReadInt(L"BenchmarkDuration", 15), 5, 120);
  if (g_config.frame_generation != 0) g_last_fg_mode = g_config.frame_generation;
  for (int slot = 1; slot <= 3; ++slot) RefreshProfileMetadata(slot);
  g_track_resource_states = g_config.render_scale < 1.0f || g_config.auto_drs || g_config.object_blur ||
                            g_config.frame_generation != 0;
}

void SaveConfig() {
  WriteInt(L"Enabled", g_config.enabled);
  WriteInt(L"Preset", g_config.preset);
  WriteFloat(L"RenderScale", g_config.auto_drs ? g_manual_render_scale : g_config.render_scale.load());
  WriteInt(L"ToggleKey", g_config.toggle_key);
  WriteInt(L"GameSharpening", g_config.game_sharpening);
  WriteFloat(L"SharpenStrength", g_config.sharpen_strength);
  WriteInt(L"GameExposure", g_config.game_exposure);
  WriteFloat(L"MipBias", g_config.mip_bias);
  WriteInt(L"ChromaticAberration", g_config.chromatic_aberration);
  WriteFloat(L"VegetationMask", g_config.vegetation_mask);
  WriteInt(L"WindMotion", g_config.wind_motion);
  WriteInt(L"WindCapacity", g_config.wind_capacity);
  WriteInt(L"WindMode", g_config.wind_mode);
  WriteInt(L"WindPrepass", g_config.wind_prepass);
  WriteInt(L"WindTrees", g_config.wind_trees);
  WriteInt(L"NpcMotion", g_config.npc_motion);
  WriteInt(L"ObjectBlur", g_config.object_blur);
  WriteInt(L"Reflex", g_config.reflex);
  WriteInt(L"ReflexFpsCap", g_config.reflex_fps_cap);
  WriteInt(L"FrameGeneration", g_config.frame_generation);
  WriteInt(L"WaterReflections", g_config.water_reflections);
  WriteInt(L"RcasSharpen", g_config.rcas_sharpen);
  WriteFloat(L"RcasStrength", g_config.rcas_strength);
  WriteInt(L"AutoDrs", g_config.auto_drs);
  WriteInt(L"AutoDrsTargetFps", g_config.auto_drs_target_fps);
  WriteFloat(L"AutoDrsMin", g_config.auto_drs_min);
  WriteFloat(L"AutoDrsMax", g_config.auto_drs_max);
  WriteInt(L"RayReconstruction", g_config.ray_reconstruction);
  WriteInt(L"RrPreset", g_rr_preset.load());
  WriteInt(L"RtShadowRayGen", g_rt_shadow_raygen.load());
  WriteFloat(L"RtRefitNear", g_rt_near.load());
  WriteFloat(L"RtRefitFar", g_rt_far.load());
  WriteInt(L"RtRefitEvery", static_cast<int>(g_rt_refit_every.load()));
  WriteInt(L"WindTreeCapacity", g_config.wind_tree_capacity);
  WriteInt(L"FlipJitterX", g_config.flip_jitter_x);
  WriteInt(L"FlipJitterY", g_config.flip_jitter_y);
  WriteInt(L"FlipMotion", g_config.flip_motion);
  WriteInt(L"UseDepthCopy", g_config.use_depth_copy);
  WriteInt(L"RemoteControl", g_config.remote_control);
  WriteInt(L"HudToggleKey", g_config.hud_toggle_key);
  WriteInt(L"FgToggleKey", g_config.fg_toggle_key);
  WriteInt(L"ScaleCycleKey", g_config.scale_cycle_key);
  WriteInt(L"RcasToggleKey", g_config.rcas_toggle_key);
  WriteInt(L"ProfileCycleKey", g_config.profile_cycle_key);
  WriteInt(L"CompareHoldKey", g_config.compare_hold_key);
  WriteInt(L"ScreenshotKey", g_config.screenshot_key);
  WriteInt(L"ShowHud", g_config.show_hud);
  WriteInt(L"HudCorner", g_config.hud_corner);
  WriteInt(L"HudFreePos", g_config.hud_free_pos);
  WriteFloat(L"HudPosX", g_config.hud_pos_x);
  WriteFloat(L"HudPosY", g_config.hud_pos_y);
  WriteInt(L"HudOffsetX", g_config.hud_offset_x);
  WriteInt(L"HudOffsetY", g_config.hud_offset_y);
  WriteFloat(L"HudScale", g_config.hud_scale);
  WriteInt(L"HudShowLow", g_config.hud_show_low);
  WriteInt(L"HudShowLatency", g_config.hud_show_latency);
  WriteInt(L"HudShowMode", g_config.hud_show_mode);
  WriteInt(L"HudShowVram", g_config.hud_show_vram);
  WriteInt(L"HudGraph", g_config.hud_graph);
  WriteInt(L"HudCompact", g_config.hud_compact);
  WriteInt(L"HudAutoHide", g_config.hud_auto_hide);
  WriteFloat(L"HudOpacity", g_config.hud_opacity);
  WriteInt(L"ShowToasts", g_config.show_toasts);
  WriteInt(L"VramGuard", g_config.vram_guard);
  WriteInt(L"VramGuardTier2", g_config.vram_guard_tier2);
  WriteInt(L"VramGuardPercent", g_config.vram_guard_pct);
  WriteInt(L"FgMenuDetection", g_config.fg_menu_detection);
  WriteFloat(L"FgDynamicTargetFps", g_config.fg_dynamic_target_fps);
  WriteFloat(L"FgDepthSeparation", g_config.fg_depth_separation);
  WriteFloat(L"RrVegResponsivity", g_config.rr_veg_responsivity);
  WriteInt(L"CompareMode", g_config.compare_mode);
  WriteInt(L"BenchmarkKey", g_config.benchmark_key);
  WriteInt(L"BenchmarkDuration", g_config.benchmark_duration_sec);
  WriteInt(L"Dred", g_config.dred);
}

void SaveUserProfileName(int slot, const std::string& name) {
  if (slot < 1 || slot > 3) return;
  wchar_t sec[16];
  std::swprintf(sec, 16, L"Profile%d", slot);
  std::wstring wname;
  for (char c : name)
    if (c >= 32 && c < 127 && wname.size() < 28) wname.push_back(static_cast<wchar_t>(c));
  WritePrivateProfileStringW(sec, L"Name", wname.c_str(), g_ini_path.c_str());
  g_profile_names[slot - 1] = wname.empty() ? ("Profile " + std::to_string(slot)) : std::string(name.begin(), name.end());
}

void SaveUserProfile(int slot) {
  if (slot < 1 || slot > 3) return;
  wchar_t sec[16];
  std::swprintf(sec, 16, L"Profile%d", slot);
  auto wi = [&](const wchar_t* k, int v) {
    WritePrivateProfileStringW(sec, k, std::to_wstring(v).c_str(), g_ini_path.c_str());
  };
  auto wf = [&](const wchar_t* k, float v) {
    wchar_t t[32];
    std::swprintf(t, 32, L"%.2f", v);
    WritePrivateProfileStringW(sec, k, t, g_ini_path.c_str());
  };
  wi(L"Saved", 1);
  SaveUserProfileName(slot, g_profile_names[slot - 1]);
  wi(L"Enabled", g_config.enabled ? 1 : 0);
  wi(L"RayReconstruction", g_config.ray_reconstruction ? 1 : 0);
  wf(L"RenderScale", g_config.auto_drs ? g_manual_render_scale : g_config.render_scale.load());
  wi(L"Preset", g_config.preset);
  wi(L"WaterReflections", g_config.water_reflections ? 1 : 0);
  wi(L"RcasSharpen", g_config.rcas_sharpen ? 1 : 0);
  wf(L"RcasStrength", g_config.rcas_strength);
  wi(L"GameSharpening", g_config.game_sharpening ? 1 : 0);
  wf(L"SharpenStrength", g_config.sharpen_strength);
  wi(L"ChromaticAberration", g_config.chromatic_aberration ? 1 : 0);
  wi(L"WindMotion", g_config.wind_motion ? 1 : 0);
  wi(L"WindTrees", g_config.wind_trees ? 1 : 0);
  wi(L"NpcMotion", g_config.npc_motion ? 1 : 0);
  wi(L"ObjectBlur", g_config.object_blur ? 1 : 0);
  wi(L"Reflex", g_config.reflex);
  wi(L"ReflexFpsCap", g_config.reflex_fps_cap);
  wi(L"AutoDrs", g_config.auto_drs ? 1 : 0);
  wi(L"AutoDrsTargetFps", g_config.auto_drs_target_fps);
  wf(L"AutoDrsMin", g_config.auto_drs_min);
  wf(L"AutoDrsMax", g_config.auto_drs_max);
  RefreshProfileMetadata(slot);
  g_active_profile_slot = slot;
  ShowToast("Saved " + g_profile_names[slot - 1]);
}

void LoadUserProfile(int slot) {
  if (slot < 1 || slot > 3 || !g_profile_saved[slot - 1]) {
    ShowToast(g_profile_names[slot - 1] + " is empty");
    return;
  }
  wchar_t sec[16];
  std::swprintf(sec, 16, L"Profile%d", slot);
  auto ri = [&](const wchar_t* k, int fb) {
    return static_cast<int>(GetPrivateProfileIntW(sec, k, fb, g_ini_path.c_str()));
  };
  auto rf = [&](const wchar_t* k, float fb) {
    wchar_t t[32] = {};
    GetPrivateProfileStringW(sec, k, L"", t, 32, g_ini_path.c_str());
    wchar_t* end = nullptr;
    const float v = std::wcstof(t, &end);
    return end != t ? v : fb;
  };
  SetDlssEnabled(ri(L"Enabled", 1) != 0);
  const bool rr = ri(L"RayReconstruction", 0) != 0;
  if (g_config.ray_reconstruction.load() != rr) SetRayReconstruction(rr);
  const float scale = erdlss::NormalizeRenderScale(rf(L"RenderScale", 1.0f), kMinRenderScale);
  g_manual_render_scale = scale;
  const int preset = ri(L"Preset", 0);
  if (g_config.preset != preset) {
    g_config.preset = preset;
    g_recreate = true;
  }
  g_config.water_reflections = ri(L"WaterReflections", 1) != 0;
  g_config.rcas_sharpen = ri(L"RcasSharpen", 0) != 0;
  g_config.rcas_strength = std::clamp(rf(L"RcasStrength", 0.45f), 0.0f, 1.0f);
  g_config.game_sharpening = ri(L"GameSharpening", 0) != 0;
  g_config.sharpen_strength = std::clamp(rf(L"SharpenStrength", 0.25f), 0.0f, 0.5f);
  g_config.chromatic_aberration = ri(L"ChromaticAberration", 1) != 0;
  g_config.wind_motion = ri(L"WindMotion", 0) != 0;
  g_config.wind_trees = ri(L"WindTrees", 1) != 0;
  g_config.npc_motion = ri(L"NpcMotion", 0) != 0;
  SetObjectBlur(ri(L"ObjectBlur", 0) != 0);
  const int saved_reflex = ri(L"Reflex", -1);
  if (saved_reflex >= 0) g_config.reflex = std::clamp(saved_reflex, 0, 2);
  const int saved_cap = ri(L"ReflexFpsCap", -1);
  if (saved_cap >= 0) g_config.reflex_fps_cap = saved_cap == 0 ? 0 : std::clamp(saved_cap, 30, 240);
  if (saved_reflex >= 0 || saved_cap >= 0) ApplyReflexSettings();
  g_config.auto_drs_target_fps = std::clamp(ri(L"AutoDrsTargetFps", 70), 30, 180);
  g_config.auto_drs_min = std::clamp(rf(L"AutoDrsMin", 0.58f), 0.50f, 0.90f);
  g_config.auto_drs_max = std::clamp(rf(L"AutoDrsMax", 0.80f), g_config.auto_drs_min, 0.95f);
  g_config.auto_drs = ri(L"AutoDrs", 0) != 0;
  g_auto_drs.Reset();
  SetRenderScale(g_config.auto_drs ? std::clamp(scale, g_config.auto_drs_min, g_config.auto_drs_max) : scale);
  SaveConfig();
  g_active_profile_slot = slot;
  ShowToast("Loaded " + g_profile_names[slot - 1]);
}

// --- Pass detection ----------------------------------------------------------------------------------------

bool Contains(const shader_desc* shader, std::string_view needle) {
  if (shader == nullptr || shader->code == nullptr || shader->code_size < needle.size()) return false;
  const std::string_view code(static_cast<const char*>(shader->code), shader->code_size);
  return code.find(needle) != std::string_view::npos;
}

// Extracts a small slice ending at the embedded .pdb path (typically ~100 bytes) so Classify scans ~256 bytes
// instead of the full 20-50 KB shader blob 19 times; falls back to the full blob when no .pdb path is present.
std::string_view ShaderDebugSlice(const shader_desc* shader, std::string_view ext) {
  if (shader == nullptr || shader->code == nullptr || shader->code_size == 0) return {};
  const std::string_view code(static_cast<const char*>(shader->code), shader->code_size);
  const size_t end = code.find(ext);
  if (end == std::string_view::npos) return code;
  const size_t begin = end > 256 ? end - 256 : 0;
  return code.substr(begin, end - begin + ext.size());
}

bool ContainsText(std::string_view text, std::string_view needle) {
  return !text.empty() && text.find(needle) != std::string_view::npos;
}

Pass Classify(uint32_t count, const pipeline_subobject* subobjects) {
  const shader_desc* vs = nullptr;
  const shader_desc* ps = nullptr;
  for (uint32_t i = 0; i < count; ++i) {
    if (subobjects[i].type == pipeline_subobject_type::vertex_shader)
      vs = static_cast<const shader_desc*>(subobjects[i].data);
    else if (subobjects[i].type == pipeline_subobject_type::pixel_shader)
      ps = static_cast<const shader_desc*>(subobjects[i].data);
  }
  const std::string_view ps_text = ShaderDebugSlice(ps, ".ppo.pdb");
  if (!ps_text.empty()) {
    if (ContainsText(ps_text, "\\PostProcess\\")) {
      if (ContainsText(ps_text, "\\PostProcess\\TempAA")) return Pass::kTaa;
      if (ContainsText(ps_text, "\\PostProcess\\StencilAndMotionVectorPreprocess")) return Pass::kMotionPrep;
      if (ContainsText(ps_text, "\\PostProcess\\SharpenFilter")) return Pass::kSharpen;
      if (ContainsText(ps_text, "\\PostProcess\\ToneMap_")) return Pass::kToneMap;
    }
    if (ContainsText(ps_text, "GXSimple_BlendUI")) return Pass::kBlendUi;  // final composite: the UI over the finished scene
    if (ContainsText(ps_text, "EmissiveToGlowPS")) return Pass::kEmissiveGlow;
    if (ContainsText(ps_text, "LensSimu2_ComputeCoC")) return Pass::kDofCoc;
    if (ContainsText(ps_text, "GXLightAcc_DDirLightShadowed")) return Pass::kLightDir;
    if (ContainsText(ps_text, "ScreenSpaceAO2_")) {
      if (ContainsText(ps_text, "ScreenSpaceAO2_SeparatedReProj")) return Pass::kAoReproj;
      if (ContainsText(ps_text, "ScreenSpaceAO2_BilateralUpScale")) return Pass::kAoUpscale;
    }
    if (ContainsText(ps_text, "MotionBlur")) {
      if (ContainsText(ps_text, "MotionBlurWriteCMBVelocity")) return Pass::kCameraMotion;
      if (ContainsText(ps_text, "MotionBlur_WriteVelocityAndDepthPack_DownScale")) return Pass::kMotionBlur;
    }
    if (ContainsText(ps_text, "DepthScale2x2OutputDepth")) return Pass::kDepthHalf;
    if (ContainsText(ps_text, "GXSsr")) {
      if (ContainsText(ps_text, "GXSsrConvertDepth")) return Pass::kSsrConvert;
      if (ContainsText(ps_text, "GXSsrTexDownScale")) return Pass::kSsrDown;
      if (ContainsText(ps_text, "GXSsrTexBlur2")) return Pass::kSsrBlur;
    }
    if (ContainsText(ps_text, "_FwdSsr")) return Pass::kSsrWater;
  }
  const std::string_view vs_text = ShaderDebugSlice(vs, ".vpo.pdb");
  if (ContainsText(vs_text, "_Velo")) return Pass::kScene;
  if (ContainsText(ps_text, "_Fwd")) return Pass::kForward;
  return Pass::kOther;
}

// --- Binding lookups ---------------------------------------------------------------------------------------

resource BoundResource(command_list* cmd_list, shader_stage stage, uint32_t reg) {
  device* const dev = cmd_list->get_device();
  auto* const state = cmd_list->get_private_data<state_tracking>();
  auto* const descriptors = dev->get_private_data<erdlss::Descriptors>();
  if (state == nullptr || descriptors == nullptr) return {0};
  const auto it = state->descriptor_tables.find(shader_stage::all_graphics);
  if (it == state->descriptor_tables.end()) return {0};
  descriptor_heap heap = {0};
  uint32_t offset = 0;
  if (!descriptors->Find(dev, it->second.first, it->second.second, stage, RegisterKind::kShaderResource, reg, 0,
                         &heap, &offset))
    return {0};
  const resource_view view = descriptors->View(heap, offset);
  return view == 0 ? resource{0} : dev->get_resource_from_view(view);
}

bool ReadSceneParams(command_list* cmd_list, SceneParams* out) {
  device* const dev = cmd_list->get_device();
  auto* const state = cmd_list->get_private_data<state_tracking>();
  auto* const descriptors = dev->get_private_data<erdlss::Descriptors>();
  if (state == nullptr || descriptors == nullptr) return false;
  const auto it = state->descriptor_tables.find(shader_stage::all_graphics);
  if (it == state->descriptor_tables.end()) return false;
  descriptor_heap heap = {0};
  uint32_t offset = 0;
  if (!descriptors->Find(dev, it->second.first, it->second.second, shader_stage::vertex,
                         RegisterKind::kConstantBuffer, kSceneParamRegister, 0, &heap, &offset))
    return false;
  const buffer_range range = descriptors->Buffer(heap, offset);
  if (range.buffer == 0 || range.size < kSceneParamBytes) return false;

  void* mapped = nullptr;
  if (!dev->map_buffer_region(range.buffer, range.offset, kSceneParamBytes, map_access::read_only, &mapped))
    return false;
  float f[kSceneParamBytes / 4];
  std::memcpy(f, mapped, sizeof(f));
  dev->unmap_buffer_region(range.buffer);

  // A perspective projection stored column-major ends in the column (0, 0, 1, 0); the jitter lives in the
  // z row of the first two columns and is a fraction of a pixel.
  const float* proj = f + kMatrixProj;
  if (!(proj[0] > 0 && proj[5] > 0 && proj[12] == 0 && proj[13] == 0 && proj[14] == 1 && proj[15] == 0 &&
        std::fabs(proj[2]) < 0.01f && std::fabs(proj[6]) < 0.01f && f[kScreenSize] >= 64 &&
        f[kScreenSize + 1] >= 64))
    return false;
  out->width = f[kScreenSize];
  out->height = f[kScreenSize + 1];
  out->jitter_ndc_x = proj[2];
  out->jitter_ndc_y = proj[6];
  out->exposure = f[kSceneExposure];
  out->pre_exposure = f[kPreExposure];
  out->screen_percentage = f[kScreenPercentage];
  std::memcpy(out->percentages, f + kScreenPercentage, sizeof(out->percentages));
  out->velocity_scale = f[kVelocityEncode];
  out->velocity_bias = f[kVelocityEncode + 1];
  std::memcpy(out->camera, f + kCameraPos, sizeof(out->camera));
  out->depth_scale = proj[10];
  out->depth_bias = proj[11];
  std::memcpy(out->fg.proj, proj, sizeof(out->fg.proj));
  std::memcpy(out->fg.view_proj, f + kMatrixViewProj, sizeof(out->fg.view_proj));
  std::memcpy(out->fg.prev_view_proj, f + kPrevMatrixViewProj, sizeof(out->fg.prev_view_proj));
  std::memcpy(out->fg.position, f + kCameraPos, sizeof(out->fg.position));
  std::memcpy(out->fg.prev_position, f + kPrevCameraPos, sizeof(out->fg.prev_position));
  return true;
}

const char* FormatName(format f) {
  switch (f) {
    case format::r11g11b10_float: return "R11G11B10_FLOAT";
    case format::r16g16_float: return "R16G16_FLOAT";
    case format::r16g16b16a16_float: return "R16G16B16A16_FLOAT";
    case format::r32_g8_typeless: return "R32G8X24_TYPELESS";
    case format::d32_float_s8_uint: return "D32_FLOAT_S8X24_UINT";
    case format::r32_typeless: return "R32_TYPELESS";
    case format::r8g8b8a8_unorm: return "R8G8B8A8_UNORM";
    case format::r10g10b10a2_unorm: return "R10G10B10A2_UNORM";
    default: return "other";
  }
}

std::string Describe(device* dev, resource res) {
  if (res == 0) return "none";
  const resource_desc d = dev->get_resource_desc(res);
  char text[96];
  std::snprintf(text, sizeof(text), "%ux%u %s (%d)", d.texture.width, d.texture.height,
                FormatName(d.texture.format), static_cast<int>(d.texture.format));
  return text;
}

// --- DLSS --------------------------------------------------------------------------------------------------

void RetireOutput() {
  if (g_output != 0) {
    g_retired.push_back({g_output, g_frame.load()});
    g_has_retired.store(true, std::memory_order_relaxed);
  }
  g_output = {0};
  g_output_width = g_output_height = 0;
}

bool EnsureOutput(device* dev, uint32_t width, uint32_t height, format fmt) {
  if (g_output != 0 && g_output_width == width && g_output_height == height && g_output_format == fmt) return true;
  RetireOutput();
  const resource_desc desc(width, height, 1, 1, fmt, 1, memory_heap::default_,
                           resource_usage::unordered_access | resource_usage::copy_source |
                               resource_usage::shader_resource);
  if (!dev->create_resource(desc, nullptr, resource_usage::unordered_access, &g_output)) {
    g_output = {0};
    Log(reshade::log::level::error, "Could not create the DLSS output texture.");
    return false;
  }
  dev->set_resource_name(g_output, "EldenRingDLSS output");
  g_output_width = width;
  g_output_height = height;
  g_output_format = fmt;
  const uint64_t bpp = (fmt == format::r16g16b16a16_float) ? 8ull : 4ull;
  g_output_bytes.store(static_cast<uint64_t>(width) * height * bpp, std::memory_order_relaxed);
  return true;
}

bool EnsureExposure(device* dev) {
  if (g_exposure != 0) return true;
  const resource_desc tex(1, 1, 1, 1, format::r32_float, 1, memory_heap::default_,
                          resource_usage::shader_resource | resource_usage::copy_dest);
  const resource_desc upload(kExposureSlots * kExposureSlotBytes, memory_heap::upload, resource_usage::copy_source);
  void* mapped = nullptr;
  if (!dev->create_resource(tex, nullptr, resource_usage::shader_resource, &g_exposure) ||
      !dev->create_resource(upload, nullptr, resource_usage::cpu_access, &g_exposure_upload) ||
      !dev->map_buffer_region(g_exposure_upload, 0, UINT64_MAX, map_access::write_only, &mapped)) {
    Log(reshade::log::level::error, "Could not create the DLSS exposure texture; using auto-exposure.");
    if (g_exposure_upload != 0) dev->destroy_resource(g_exposure_upload);
    if (g_exposure != 0) dev->destroy_resource(g_exposure);
    g_exposure = g_exposure_upload = {0};
    g_config.game_exposure = false;
    return false;
  }
  dev->set_resource_name(g_exposure, "EldenRingDLSS exposure");
  g_exposure_mapped = static_cast<uint8_t*>(mapped);
  return true;
}

// Records the copy of this frame's exposure into the 1x1 texture DLSS reads.
void UploadExposure(command_list* cmd_list, float exposure) {
  const uint64_t offset = (g_frame.load() % kExposureSlots) * kExposureSlotBytes;
  std::memcpy(g_exposure_mapped + offset, &exposure, sizeof(exposure));
  cmd_list->barrier(g_exposure, resource_usage::shader_resource, resource_usage::copy_dest);
  cmd_list->copy_buffer_to_texture(g_exposure_upload, offset, 1, 1, g_exposure, 0);
  cmd_list->barrier(g_exposure, resource_usage::copy_dest, resource_usage::shader_resource);
}

// Binds contiguous non-zero descriptor tables via ReShade's API so opaque D3D12 handles are translated accurately
// and ReShade's cached root signature stays in sync without per-table call overhead.
void BindDescriptorTablesBatched(command_list* cmd_list, shader_stage stages, pipeline_layout layout,
                                 const descriptor_table* tables, size_t count) {
  size_t i = 0;
  while (i < count) {
    while (i < count && tables[i] == 0) ++i;
    const size_t start = i;
    while (i < count && tables[i] != 0) ++i;
    if (i > start)
      cmd_list->bind_descriptor_tables(stages, layout, static_cast<uint32_t>(start), static_cast<uint32_t>(i - start),
                                       tables + start);
  }
}

// NGX records its own descriptor heaps, compute root signature and pipeline state into the game's command
// list. Put the game's back: descriptor heaps and compute root signature directly (ReShade still believes the
// game's are bound), then every descriptor table the game has set and its current pipeline.
void RestoreState(command_list* cmd_list, const CmdData& data) {
  auto* const state = cmd_list->get_private_data<state_tracking>();
  device* const dev = cmd_list->get_device();
  auto* const native = reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native());
  if (state == nullptr) return;

  ID3D12DescriptorHeap* heaps[2] = {};  // CBV/SRV/UAV, sampler
  for (const auto& [stages, tables] : state->descriptor_tables) {
    for (const descriptor_table table : tables.second) {
      if (table == 0) continue;
      descriptor_heap heap = {0};
      dev->get_descriptor_heap_offset(table, 0, 0, &heap, nullptr);
      auto* const h = reinterpret_cast<ID3D12DescriptorHeap*>(heap.handle);
      if (h == nullptr) continue;
      const int slot = h->GetDesc().Type == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER ? 1 : 0;
      if (heaps[slot] == nullptr) heaps[slot] = h;
      if (heaps[0] != nullptr && heaps[1] != nullptr) break;
    }
    if (heaps[0] != nullptr && heaps[1] != nullptr) break;
  }
  ID3D12DescriptorHeap* bound[2];
  UINT count = 0;
  for (ID3D12DescriptorHeap* h : heaps)
    if (h != nullptr) bound[count++] = h;
  if (count != 0) native->SetDescriptorHeaps(count, bound);

  for (const auto& [stages, tables] : state->descriptor_tables) {
    if (tables.first == 0) continue;
    if ((stages & shader_stage::all_compute) != 0)
      native->SetComputeRootSignature(reinterpret_cast<ID3D12RootSignature*>(tables.first.handle));
    BindDescriptorTablesBatched(cmd_list, stages, tables.first, tables.second.data(), tables.second.size());
  }
  if (data.current != 0) cmd_list->bind_pipeline(pipeline_stage::all, data.current);
}

void SetInfo(const std::string& info) {
  std::lock_guard lock(g_info_mutex);
  g_taa_info = info;
  if (info != g_logged_info) {
    g_logged_info = info;
    Log(reshade::log::level::info, info);
  }
}

bool CopyToReadback(command_list* cmd_list, resource res, uint64_t frame, const std::string& name,
                    resource_usage state = resource_usage::shader_resource) {
  device* const dev = cmd_list->get_device();
  const resource_desc d = dev->get_resource_desc(res);
  const uint32_t bpp = format_row_pitch(d.texture.format, 1);
  const uint32_t row_pitch = (d.texture.width * bpp + 255) & ~255u;
  resource buffer = {0};
  if (!dev->create_resource(resource_desc(static_cast<uint64_t>(row_pitch) * d.texture.height, memory_heap::readback,
                                          resource_usage::copy_dest),
                            nullptr, resource_usage::copy_dest, &buffer))
    return false;
  cmd_list->barrier(res, state, resource_usage::copy_source);
  cmd_list->copy_texture_to_buffer(res, 0, nullptr, buffer, 0, row_pitch / bpp, d.texture.height);
  cmd_list->barrier(res, resource_usage::copy_source, state);
  g_dumps.push_back({buffer, d.texture.width, d.texture.height, row_pitch, bpp, d.texture.format, frame, name});
  return true;
}

// Called at the TAA draw while a dump is pending; copies once per frame.
void DumpTaaInputs(command_list* cmd_list) {
  std::lock_guard lock(g_dump_mutex);
  const uint64_t frame = g_frame.load();
  if (g_dump_remaining.load() <= 0 || frame == g_dump_last) return;
  device* const dev = cmd_list->get_device();
  const resource color = BoundResource(cmd_list, shader_stage::pixel, 0);   // SourceTex
  if (color != 0) g_taa_source = color.handle;
  const resource motion = BoundResource(cmd_list, shader_stage::pixel, 3);  // g_MoveTex
  const resource stencil = BoundResource(cmd_list, shader_stage::pixel, 5);  // g_StencilTex
  if (color == 0 || motion == 0) return;
  const resource_desc md = dev->get_resource_desc(motion);
  const resource_desc cd = dev->get_resource_desc(color);
  if (md.texture.format != format::r16g16_float || cd.texture.format != format::r11g11b10_float ||
      md.texture.width != cd.texture.width || md.texture.height != cd.texture.height)
    return;
  if (g_dump_last == 0) g_dump_start = frame;  // the request may arrive while this frame's draw is already recorded
  const int index = static_cast<int>(frame - g_dump_start);
  const size_t first = g_dumps.size();
  char suffix[16];
  std::snprintf(suffix, sizeof(suffix), "_%02d", index);
  if (!CopyToReadback(cmd_list, motion, frame, g_dump_name + "_mv" + suffix) ||
      !CopyToReadback(cmd_list, color, frame, g_dump_name + "_color" + suffix) ||
      (stencil != 0 && format_to_typeless(dev->get_resource_desc(stencil).texture.format) == format::r8_typeless &&
       !CopyToReadback(cmd_list, stencil, frame, g_dump_name + "_stencil" + suffix))) {
    Log(reshade::log::level::error, "Could not create a readback buffer for the TAA dump.");
    g_dump_remaining = 0;
    return;
  }
  {
    // The vegetation mask as DLSS saw it in the previous frame (it stays in the unordered-access state between frames).
    std::lock_guard dlss_lock(g_dlss_mutex);
    if (g_mask != 0 && g_config.vegetation_mask > 0.0f)
      CopyToReadback(cmd_list, g_mask, frame, g_dump_name + "_mask" + suffix, resource_usage::unordered_access);
  }
  // The frame's tree wind patches by placement (before their lists, inline), for "treebatch alternate" dumps.
  const std::string note = std::to_string(g_tree_frame_before.load()) + " " + std::to_string(g_tree_frame_inline.load());
  for (size_t i = first; i < g_dumps.size(); ++i) g_dumps[i].note = note;
  g_dump_last = frame;
  --g_dump_remaining;
}

// Saves the dumped frames once the GPU has finished them: raw rows without padding plus a .txt with
// width, height, format, frame index, the scene exposure and the frame's tree wind patches recorded before their lists
// and inline. Returns the result line for remote.done.
std::string WriteDumps(command_queue* queue) {
  queue->wait_idle();
  std::lock_guard lock(g_dump_mutex);
  const fs::path dir = g_addon_dir / L"shots";
  std::error_code ec;
  fs::create_directories(dir, ec);
  float exposure;
  {
    std::lock_guard scene_lock(g_scene_mutex);
    exposure = g_scene.exposure;
  }
  size_t frames = 0, stencils = 0, masks = 0;
  for (const Readback& r : g_dumps) {
    void* mapped = nullptr;
    if (g_device->map_buffer_region(r.buffer, 0, UINT64_MAX, map_access::read_only, &mapped)) {
      std::ofstream out(dir / (r.name + ".bin"), std::ios::binary);
      for (uint32_t y = 0; y < r.height; ++y)
        out.write(static_cast<const char*>(mapped) + static_cast<size_t>(y) * r.row_pitch,
                  static_cast<std::streamsize>(r.width) * r.bytes_per_pixel);
      g_device->unmap_buffer_region(r.buffer);
      std::ofstream(dir / (r.name + ".txt")) << r.width << " " << r.height << " " << static_cast<int>(r.fmt) << " "
                                             << (r.frame - g_dump_start) << " " << exposure
                                             << (r.note.empty() ? "" : " ") << r.note << "\n";
      frames += r.fmt == format::r16g16_float;
      stencils += r.bytes_per_pixel == 1 && r.fmt != format::r8_unorm;
      masks += r.fmt == format::r8_unorm;
    }
    g_device->destroy_resource(r.buffer);
  }
  g_dumps.clear();
  return "saved " + std::to_string(frames) + " frames (" + std::to_string(stencils) + " with stencil, " +
         std::to_string(masks) + " with mask) as shots/" +
         g_dump_name + "_mv_NN.bin";
}

// A burst saved from the first draw of a pipeline whose name contains a pattern (remote "burst <frames> <pattern>"),
// e.g. a pot's shards the moment it breaks: the TAA's inputs as in "mv" and the final image of each frame
// (burst_final_NN, the back buffer before present).
std::mutex g_burst_mutex;
std::string g_burst_pattern;  // under g_burst_mutex
std::atomic<bool> g_burst_armed{false}, g_burst_fired{false};
std::atomic<int> g_burst_frames{0}, g_burst_finals{0};  // frames asked for, final images still to copy

void CheckBurst(const std::string& name) {
  {
    std::lock_guard lock(g_burst_mutex);
    if (g_burst_pattern.empty() || name.find(g_burst_pattern) == std::string::npos) return;
  }
  if (!g_burst_armed.exchange(false)) return;
  {
    std::lock_guard lock(g_dump_mutex);
    g_dump_name = "burst";
    g_dump_start = g_frame.load();
    g_dump_last = 0;
    g_dump_remaining = g_burst_frames.load();
  }
  g_burst_finals = g_burst_frames.load();
  g_burst_fired = true;
  g_passlog_frame = g_frame.load() + 1;  // and every named draw of the next frame (shots/passlog.txt)
  Log(reshade::log::level::info, "Burst: " + name + " drew in frame " + std::to_string(g_frame.load()) + "; saving " +
                                     std::to_string(g_burst_frames.load()) + " frames");
}

// At present, while a burst runs: copies the final image through ReShade's immediate command list.
void CopyFinalImage(effect_runtime* runtime) {
  command_queue* const queue = runtime->get_command_queue();
  const resource back_buffer = runtime->get_current_back_buffer();
  {
    std::lock_guard lock(g_dump_mutex);
    char suffix[16];
    std::snprintf(suffix, sizeof(suffix), "_%02d", g_burst_frames.load() - g_burst_finals.load());
    if (!CopyToReadback(queue->get_immediate_command_list(), back_buffer, g_frame.load(),
                        g_dump_name + "_final" + suffix, resource_usage::present)) {
      Log(reshade::log::level::error, "Could not create a readback buffer for the burst's final image.");
      g_burst_finals = 0;
      return;
    }
  }
  queue->flush_immediate_command_list();
  --g_burst_finals;
}

void DestroyMask(device* dev) {
  {
    std::lock_guard lock(g_stencil_views_mutex);
    for (const auto& [res, view] : g_stencil_views) dev->destroy_resource_view(view);
    g_stencil_views.clear();
  }
  if (g_mask_uav != 0) dev->destroy_resource_view(g_mask_uav);
  if (g_mask != 0) dev->destroy_resource(g_mask);
  g_mask_uav = {0};
  g_mask = {0};
}

bool EnsureMask(device* dev, uint32_t width, uint32_t height, bool signed_fmt = false) {
  if (g_mask_failed) return false;
  if (g_mask_pipeline == 0) {
    const pipeline_layout_param params[] = {
        constant_range{0, 0, 0, 4, shader_stage::compute},
        descriptor_range{0, 0, 0, 1, shader_stage::compute, 1, descriptor_type::texture_shader_resource_view},
        descriptor_range{0, 0, 0, 1, shader_stage::compute, 1, descriptor_type::texture_unordered_access_view},
    };
    shader_desc cs = {};
    cs.code = kVegetationMaskCs;
    cs.code_size = sizeof(kVegetationMaskCs);
    const pipeline_subobject subobject = {pipeline_subobject_type::compute_shader, 1, &cs};
    if (!dev->create_pipeline_layout(3, params, &g_mask_layout) ||
        !dev->create_pipeline(g_mask_layout, 1, &subobject, &g_mask_pipeline)) {
      Log(reshade::log::level::error, "Could not create the vegetation mask shader; mask disabled.");
      g_mask_failed = true;
      return false;
    }
  }
  const format want_fmt = signed_fmt ? format::r8_snorm : format::r8_unorm;
  if (g_mask != 0) {
    const resource_desc d = dev->get_resource_desc(g_mask);
    if (d.texture.width == width && d.texture.height == height && d.texture.format == want_fmt) return true;
    DestroyMask(dev);  // new size or format: recreate mask texture and UAV
  }
  const resource_desc desc(width, height, 1, 1, want_fmt, 1, memory_heap::default_,
                           resource_usage::unordered_access | resource_usage::shader_resource);
  if (!dev->create_resource(desc, nullptr, resource_usage::unordered_access, &g_mask) ||
      !dev->create_resource_view(g_mask, resource_usage::unordered_access, resource_view_desc(want_fmt), &g_mask_uav)) {
    Log(reshade::log::level::error, "Could not create the vegetation mask texture; mask disabled.");
    DestroyMask(dev);
    g_mask_failed = true;
    return false;
  }
  dev->set_resource_name(g_mask, signed_fmt ? "EldenRingDLSS RR responsivity mask" : "EldenRingDLSS vegetation mask");
  return true;
}

// Records the mask computation and leaves the mask readable for DLSS. Returns false without a usable stencil.
bool BuildMask(command_list* cmd_list, resource stencil, uint32_t width, uint32_t height, float strength,
               bool signed_fmt = false) {
  device* const dev = cmd_list->get_device();
  if (stencil == 0) return false;
  const resource_desc sd = dev->get_resource_desc(stencil);
  if (format_to_typeless(sd.texture.format) != format::r8_typeless || sd.texture.width != width ||
      sd.texture.height != height || !EnsureMask(dev, width, height, signed_fmt))
    return false;
  resource_view view = {0};
  {
    std::lock_guard lock(g_stencil_views_mutex);
    resource_view& slot = g_stencil_views[stencil.handle];
    if (slot == 0 && !dev->create_resource_view(stencil, resource_usage::shader_resource,
                                                resource_view_desc(format::r8_uint), &slot)) {
      g_stencil_views.erase(stencil.handle);
      return false;
    }
    view = slot;
  }
  const struct {
    float strength;
    uint32_t object_class, everything, packed_size;
  } constants = {strength, kVegetationClass, g_config.mask_everything ? 1u : 0u,
                 (width & 0xFFFFu) | ((height & 0xFFFFu) << 16)};
  cmd_list->bind_pipeline(pipeline_stage::all_compute, g_mask_pipeline);
  cmd_list->push_constants(shader_stage::compute, g_mask_layout, 0, 0, 4, &constants);
  cmd_list->push_descriptors(shader_stage::compute, g_mask_layout, 1,
                             descriptor_table_update{{}, 0, 0, 1, descriptor_type::texture_shader_resource_view,
                                                     &view});
  cmd_list->push_descriptors(shader_stage::compute, g_mask_layout, 2,
                             descriptor_table_update{{}, 0, 0, 1, descriptor_type::texture_unordered_access_view,
                                                     &g_mask_uav});
  cmd_list->dispatch((width + 7) / 8, (height + 7) / 8, 1);
  cmd_list->barrier(g_mask, resource_usage::unordered_access, resource_usage::shader_resource);
  static std::atomic<bool> logged{false};
  if (!logged.exchange(true))
    Log(reshade::log::level::info, "Vegetation mask active (strength " + std::to_string(g_config.vegetation_mask) +
                                       (g_config.mask_everything ? ", whole screen)." : ")."));
  return true;
}

// The engine's render size for a scale, before it renders at it: its dynamic resolution rounds to multiples of 4
// pixels, the width to 8 under a condition (0x141A54AA0; with ray tracing on, 58% gave 2224 wide, not 2228). An
// estimate: the feature is recreated only when the real size differs by more than kRenderSizeSlack.
constexpr uint32_t kRenderSizeSlack = 16;
uint32_t EngineRenderSize(uint32_t size, float scale) {
  return std::min(size, 4 * static_cast<uint32_t>(std::floor(size * scale / 4.0f + 0.5f)));
}

bool AtRequestedRenderSize(uint32_t size, uint32_t input, float scale) {
  const uint32_t want = EngineRenderSize(size, scale);
  return input <= want + kRenderSizeSlack && want <= input + kRenderSizeSlack;
}

uint32_t FeatureRenderSize(uint32_t size, uint32_t input, float scale) {
  const uint32_t want = EngineRenderSize(size, scale);
  // Honor the game's rounding near the requested size. A transitional frame at the old scale must not cap the
  // new feature there, or ApplyRenderScale can never reach a larger requested scale.
  return AtRequestedRenderSize(size, input, scale) ? std::max(want, input) : want;
}

// The jitter in the scene constants comes from the latest scene draw, recorded in another command list, and was the
// previous frame's in 2-3% of frames at a busy spot (a site of grace): presets M and L showed it as the whole world
// jumping, K smoothed over it. The game computes the jitter from the TAA filter's counter, Halton(counter + 1, 2 and
// 3) - 0.5 render pixels (0x141AD7470), and the counter has already advanced when the TAA draw is recorded, so this
// frame's jitter is the "previous" position. CheckJitter compares the two every frame and gives DLSS the counter's
// value (the combination that matched most often, once it matched 60 times; remote "jittersrc scene" switches back).
float Halton(uint32_t index, uint32_t base) {
  float f = 1.0f, r = 0.0f;
  while (index > 0) {
    f /= static_cast<float>(base);
    r += f * static_cast<float>(index % base);
    index /= base;
  }
  return r;
}

std::atomic<int> g_jitter_source{1};  // remote "jittersrc scene|counter"
std::mutex g_jitter_stats_mutex;
uint64_t g_jitter_matches[12] = {};   // (counter offset next/current/previous, flip x, flip y) that matched
uint64_t g_jitter_mismatches = 0, g_jitter_unread = 0;
std::vector<std::string> g_jitter_samples;  // the first mismatches

void CheckJitter(float scene_x, float scene_y, float* out_x, float* out_y) {
  uint32_t counter = 0, phases = 0;
  bool doubled = false;
  if (!g_taa_jitter.ReadCounter(&counter, &phases, &doubled) || phases == 0 || phases > 256) {
    std::lock_guard lock(g_jitter_stats_mutex);
    ++g_jitter_unread;
    return;
  }
  const uint32_t wrap = doubled ? phases * 2 : phases;
  float cand[12][2];
  for (int k = 0; k < 3; ++k) {  // 0 next (counter + 1), 1 current, 2 previous (counter - 1)
    const uint32_t c = (counter % wrap + wrap + 1 - static_cast<uint32_t>(k)) % wrap;
    const uint32_t index = (doubled ? c >> 1 : c) + 1;
    const float hx = Halton(index, 2) - 0.5f, hy = Halton(index, 3) - 0.5f;
    for (int fx = 0; fx < 2; ++fx)
      for (int fy = 0; fy < 2; ++fy) {
        const int i = k * 4 + fx * 2 + fy;
        cand[i][0] = fx ? -hx : hx;
        cand[i][1] = fy ? -hy : hy;
      }
  }
  std::lock_guard lock(g_jitter_stats_mutex);
  int matched = -1;
  for (int i = 0; i < 12 && matched < 0; ++i)
    if (std::fabs(cand[i][0] - scene_x) < 0.002f && std::fabs(cand[i][1] - scene_y) < 0.002f) matched = i;
  if (matched >= 0) {
    ++g_jitter_matches[matched];
  } else {
    ++g_jitter_mismatches;
    if (g_jitter_samples.size() < 8) {
      char text[200];
      std::snprintf(text, sizeof(text), "frame %llu: scene %+.4f %+.4f, counter %u of %u%s: current %+.4f %+.4f, "
                    "previous %+.4f %+.4f", static_cast<unsigned long long>(g_frame.load()), scene_x, scene_y,
                    counter, phases, doubled ? " (doubled)" : "", cand[4][0], cand[4][1], cand[8][0], cand[8][1]);
      g_jitter_samples.push_back(text);
    }
  }
  if (g_jitter_source.load() != 1) return;
  // The counter's value with the combination that matched most often.
  int best = 0;
  for (int i = 1; i < 12; ++i)
    if (g_jitter_matches[i] > g_jitter_matches[best]) best = i;
  if (g_jitter_matches[best] < 60) return;
  *out_x = (g_config.flip_jitter_x ? -1.0f : 1.0f) * cand[best][0];
  *out_y = (g_config.flip_jitter_y ? -1.0f : 1.0f) * cand[best][1];
}

// Copies `src` (in `src_state`) into `dst` (in `dst_state`) with batched pre- and post-copy barriers.
inline void CopyResourceBatched(command_list* cmd_list, resource src, resource_usage src_state, resource dst,
                                resource_usage dst_state) {
  const resource res[2] = {src, dst};
  const resource_usage pre_old[2] = {src_state, dst_state};
  const resource_usage pre_new[2] = {resource_usage::copy_source, resource_usage::copy_dest};
  cmd_list->barrier(2, res, pre_old, pre_new);
  cmd_list->copy_resource(src, dst);
  const resource_usage post_old[2] = {resource_usage::copy_source, resource_usage::copy_dest};
  const resource_usage post_new[2] = {src_state, dst_state};
  cmd_list->barrier(2, res, post_old, post_new);
}

// Upscaling: replaces the TAA draw by a copy of its input into its target (the next frame's history, and whatever
// else reads it, gets the current image) and records the DLSS inputs for FinishUpscale. Under g_dlss_mutex.
bool PassThroughTaa(command_list* cmd_list, CmdData& data, resource color, resource target, resource motion,
                    const SceneParams& scene, uint32_t width, uint32_t height, uint32_t in_width, uint32_t in_height) {
  device* const dev = cmd_list->get_device();
  // The depth copy the post-processing samples; the depth buffer itself is bound again while the UI is drawn.
  const resource depth = data.depth_copy != 0 ? data.depth_copy : resource{g_depth_copy.load()};
  if (depth == 0) return false;
  const resource_desc dd = dev->get_resource_desc(depth);
  if (dd.texture.width != width || dd.texture.height != height) return false;

  CopyResourceBatched(cmd_list, color, resource_usage::shader_resource, target, resource_usage::render_target);

  g_upscale.depth = depth;
  g_upscale.motion = motion;
  g_upscale.width = in_width;
  g_upscale.height = in_height;
  g_upscale.jitter_x = (g_config.flip_jitter_x ? -1.0f : 1.0f) * scene.jitter_ndc_x * 0.5f * in_width;
  g_upscale.jitter_y = (g_config.flip_jitter_y ? -1.0f : 1.0f) * -scene.jitter_ndc_y * 0.5f * in_height;
  g_upscale.mv_scale =
      (g_config.flip_motion ? 1.0f : -1.0f) * static_cast<float>(g_mv_full_basis ? height : in_height);
  g_upscale.reset = g_reset.exchange(false);
  g_upscale.frame = g_frame.load();
  data.taa_passthrough = true;
  return true;
}

void RestoreTaaState(command_list* cmd_list, const CmdData& data);

// Upscaling at the TAA, after DLSS wrote the full image: stretches the buffers the passes after the TAA read that the
// scene rendered at the render size (depth buffer and its copy for the particles and light shafts, the scene's motion
// for the bloom, the emissive buffer for the glow, the half-size depth for the depth of field).
void StretchPostInputs(command_list* cmd_list, CmdData& data, uint32_t width, uint32_t height, uint32_t in_width,
                       uint32_t in_height) {
  std::lock_guard resource_lock(g_resource_cache_mutex);
  device* const dev = cmd_list->get_device();
  auto* const native = reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native());
  if (!g_stretch.ready() && !g_stretch_failed &&
      !g_stretch.Init(reinterpret_cast<ID3D12Device*>(dev->get_native()), &g_shared_srv_ring)) {
    g_stretch_failed = true;
    Log(reshade::log::level::error, "Stretch passes unavailable: " + g_stretch.status());
  }
  erdlss::Marker(native, L"ERDLSS stretch");
  const resource depth = data.depth != 0 ? data.depth : resource{g_depth.load()};
  const resource depth_copy = data.depth_copy != 0 ? data.depth_copy : resource{g_depth_copy.load()};
  const uint64_t inputs[] = {depth.handle, depth_copy.handle, g_motion_src.load(), g_emissive.load(),
                             g_half_depth.load()};
  uint32_t stretched = 0, skipped = 0;
  bool heap_bound = false;
  for (const uint64_t res : inputs) {
    if (res == 0) continue;
    Watch(res);
    const resource_usage usage = WatchedUsage(res);
    const resource_desc d = dev->get_resource_desc(resource{res});
    // The share of this texture the scene used (the half-size depth is half the output size).
    const auto w = static_cast<uint32_t>(std::lround(double(d.texture.width) * in_width / width));
    const auto h = static_cast<uint32_t>(std::lround(double(d.texture.height) * in_height / height));
    const uint64_t before_runs = g_stretch.runs();
    if (g_stretch_failed || usage == resource_usage::undefined ||
        !g_stretch.Run(native, reinterpret_cast<ID3D12Resource*>(res), ToD3D12(usage), w, h, !heap_bound,
                       g_frame.load(std::memory_order_relaxed))) {
      ++skipped;
    } else {
      ++stretched;
      if (g_stretch.runs() != before_runs) heap_bound = true;
    }
  }
  RestoreTaaState(cmd_list, data);
  static uint32_t last_stretched = ~0u;
  if (stretched != last_stretched) {
    last_stretched = stretched;
    Log(reshade::log::level::info, "Upscaling: " + std::to_string(stretched) + " buffers stretched to full size, " +
                                       std::to_string(skipped) + " skipped (unknown yet).");
  }
}

std::string PipelineName(uint64_t pipeline) {
  std::shared_lock lock(g_name_mutex);
  const auto it = g_pipeline_names.find(pipeline);
  return it == g_pipeline_names.end() ? std::string() : it->second;
}

// While set (CorrectPostPass for a list decided at submission), EditBoundConstants computes its edits into this list
// instead of writing them.
thread_local std::vector<PendingEdit>* t_defer = nullptr;

// The buffer range behind the constant buffer bound to `reg` of `stage`. `at` tells where it stopped: 1 no tracking,
// 2 no bound tables, 3 register not found in the bound tables, 4 no buffer behind the descriptor.
bool BoundConstantRange(command_list* cmd_list, shader_stage stage, uint32_t reg, buffer_range* range, int& at) {
  device* const dev = cmd_list->get_device();
  auto* const state = cmd_list->get_private_data<state_tracking>();
  auto* const descriptors = dev->get_private_data<erdlss::Descriptors>();
  at = 1;
  if (state == nullptr || descriptors == nullptr) return false;
  auto it = state->descriptor_tables.find(stage == shader_stage::compute ? shader_stage::all_compute
                                                                          : shader_stage::all_graphics);
  // Compute tables are not always tracked under all_compute (the ray tracing denoiser's were not): take any key with
  // the compute stage.
  if (it == state->descriptor_tables.end() && stage == shader_stage::compute)
    it = std::find_if(state->descriptor_tables.begin(), state->descriptor_tables.end(),
                      [](const auto& entry) { return (entry.first & shader_stage::compute) != 0; });
  at = 2;
  if (it == state->descriptor_tables.end()) return false;
  descriptor_heap heap = {0};
  uint32_t slot = 0;
  at = 3;
  if (!descriptors->Find(dev, it->second.first, it->second.second, stage, RegisterKind::kConstantBuffer, reg, 0, &heap,
                         &slot))
    return false;
  *range = descriptors->Buffer(heap, slot);
  at = 4;
  return range->buffer != 0;
}

// Edits `count` floats at byte `offset` of the constant buffer bound to `reg` of `stage`, in the upload heap before
// the GPU reads them (every pass after the TAA has its own allocations: tools/rdc_cbbinds.py). `edit` gets the
// values and returns whether it changed them. `step` (optional) tells where it stopped: 1-4 as in BoundConstantRange
// (4 also when the buffer is too small), 5 mapping failed, 6 the edit kept the values.
template <typename Edit>
bool EditBoundConstants(command_list* cmd_list, shader_stage stage, uint32_t reg, uint32_t offset, uint32_t count,
                        Edit edit, int* step = nullptr) {
  int unused = 0;
  int& at = step != nullptr ? *step : unused;
  device* const dev = cmd_list->get_device();
  at = 1;
  if (count > 16) return false;
  buffer_range range = {};
  if (!BoundConstantRange(cmd_list, stage, reg, &range, at) || range.size < offset + count * 4) return false;
  void* mapped = nullptr;
  at = 5;
  if (!dev->map_buffer_region(range.buffer, range.offset + offset, count * 4, map_access::read_write, &mapped))
    return false;
  float values[16];
  std::memcpy(values, mapped, count * 4);
  const bool changed = edit(values);
  at = changed ? 0 : 6;
  if (changed && t_defer != nullptr) {
    PendingEdit pending;
    pending.buffer = range.buffer;
    pending.offset = range.offset + offset;
    pending.count = count;
    std::memcpy(pending.values, values, count * 4);
    t_defer->push_back(pending);
  } else if (changed) {
    std::memcpy(mapped, values, count * 4);
  }
  dev->unmap_buffer_region(range.buffer);
  return changed;
}

bool IsShare(float v) { return v > 0.2f && v < 0.999f; }

// Reads the constant buffer bound to `reg` of `stage` (its first 4 KB at most).
bool ReadBoundConstants(command_list* cmd_list, shader_stage stage, uint32_t reg, std::vector<float>* values) {
  buffer_range range = {};
  int at = 0;
  if (!BoundConstantRange(cmd_list, stage, reg, &range, at)) return false;
  const uint64_t size = (std::min<uint64_t>)(range.size, 4096) & ~uint64_t{3};
  if (size < 8) return false;
  device* const dev = cmd_list->get_device();
  void* mapped = nullptr;
  if (!dev->map_buffer_region(range.buffer, range.offset, size, map_access::read_only, &mapped)) return false;
  values->resize(static_cast<size_t>(size / 4));
  std::memcpy(values->data(), mapped, static_cast<size_t>(size));
  dev->unmap_buffer_region(range.buffer);
  return true;
}

// Particle pipelines after the TAA hold the render size in constants the named corrections don't know: on 2026-10-23
// a scan found 128 places in 47 pipelines, among them the tile lighting's screenSize (VS b0 608) of every tessellated
// effect, not only the point sprites'. The first draws of each particle pipeline scan its constant buffers b0-b3 for
// the render size (width, height) or its reciprocal; the places found are set to the output size at that pipeline's
// later draws, after the values are checked again (the first 40 are logged; half the render size is only logged).
// Development switch: remote "psizes on|off".
struct SizeSlot {
  shader_stage stage = shader_stage::vertex;
  uint32_t reg = 0, offset = 0;
  bool reciprocal = false;
};
struct ParticleSlots {
  int scans = 0;
  std::vector<SizeSlot> slots;
};
std::shared_mutex g_particle_slots_mutex;
std::unordered_map<uint64_t, ParticleSlots> g_particle_slots;  // by pipeline
std::atomic<bool> g_particle_sizes{true};
std::atomic<uint64_t> g_particle_size_fixes{0};
std::atomic<uint32_t> g_particle_size_lines{0};

// The screen copy's rectangle of particle effects after the TAA (development switch: remote "prect on|off").
std::atomic<bool> g_screen_rect_fix{true};

// Logs each particle pipeline name the first time its screen-copy rectangle is scaled (40 names at most).
void NoteScreenRect(const std::string& name, const float* before, float sx, float sy) {
  static std::mutex mutex;
  static std::unordered_set<std::string> seen;
  {
    std::lock_guard lock(mutex);
    if (seen.size() >= 40 || !seen.insert(name).second) return;
  }
  char text[256];
  std::snprintf(text, sizeof(text), "Screen copy rectangle: %s (%g, %g)-(%g, %g) -> (%g, %g)-(%g, %g)", name.c_str(),
                before[0], before[1], before[2], before[3], before[0] / sx, before[1] / sy, before[2] / sx,
                before[3] / sy);
  Log(reshade::log::level::info, text);
}

bool FixParticleSizes(command_list* cmd_list, uint64_t pipeline, const std::string& name, bool compute, float rw,
                      float rh, float ow, float oh) {
  if (!g_particle_sizes.load()) return false;
  const auto near_pair = [](const float* v, float w, float h) {
    return std::fabs(v[0] - w) <= 1.0f && std::fabs(v[1] - h) <= 1.0f;
  };
  const auto reciprocal_pair = [](const float* v, float w, float h) {
    return v[0] > 0.0f && v[1] > 0.0f && std::fabs(v[0] * w - 1.0f) < 2e-3f && std::fabs(v[1] * h - 1.0f) < 2e-3f;
  };
  SizeSlot inline_slots[16];
  size_t inline_count = 0;
  std::vector<SizeSlot> overflow_slots;
  bool scan = false;
  {
    std::shared_lock rlock(g_particle_slots_mutex);
    const auto it = g_particle_slots.find(pipeline);
    if (it != g_particle_slots.end() && it->second.scans >= 4) {
      const auto& src = it->second.slots;
      if (src.size() <= 16) {
        inline_count = src.size();
        for (size_t i = 0; i < inline_count; ++i) inline_slots[i] = src[i];
      } else {
        overflow_slots = src;
      }
    } else {
      rlock.unlock();
      std::unique_lock wlock(g_particle_slots_mutex);
      ParticleSlots& p = g_particle_slots[pipeline];
      scan = p.scans < 4;
      if (scan) ++p.scans;
      overflow_slots = p.slots;
    }
  }
  if (scan) {
    const shader_stage stages_arr[2] = {compute ? shader_stage::compute : shader_stage::vertex, shader_stage::pixel};
    const size_t stage_count = compute ? 1 : 2;
    std::vector<float> v;
    for (size_t si = 0; si < stage_count; ++si) {
      const shader_stage stage = stages_arr[si];
      for (uint32_t reg = 0; reg < 4; ++reg) {
        if (!ReadBoundConstants(cmd_list, stage, reg, &v)) continue;
        for (size_t i = 0; i + 1 < v.size(); ++i) {
          if (i % 4 == 3) continue;  // a pair within one float4
          const bool size = near_pair(&v[i], rw, rh), reciprocal = !size && reciprocal_pair(&v[i], rw, rh);
          const bool half = !size && !reciprocal && near_pair(&v[i], rw * 0.5f, rh * 0.5f);
          if (!size && !reciprocal && !half) continue;
          const SizeSlot s = {stage, reg, static_cast<uint32_t>(i * 4), reciprocal};
          const auto same = [&s](const SizeSlot& o) {
            return o.stage == s.stage && o.reg == s.reg && o.offset == s.offset;
          };
          bool known = std::any_of(overflow_slots.begin(), overflow_slots.end(), same);
          if (!known && !half) {
            overflow_slots.push_back(s);
            std::unique_lock wlock(g_particle_slots_mutex);
            std::vector<SizeSlot>& kept = g_particle_slots[pipeline].slots;
            if (std::none_of(kept.begin(), kept.end(), same)) kept.push_back(s);
          }
          if (!known && g_particle_size_lines.fetch_add(1) < 40) {
            char text[256];
            std::snprintf(text, sizeof(text), "Particle constants: %s %s b%u +%u holds %s (%g, %g)%s", name.c_str(),
                          stage == shader_stage::vertex ? "VS" : stage == shader_stage::pixel ? "PS" : "CS", reg,
                          static_cast<unsigned>(i * 4),
                          size ? "the render size" : reciprocal ? "the render size's reciprocal" : "half the render size",
                          v[i], v[i + 1], half ? "; left as it is" : "; set to the output size");
            Log(reshade::log::level::info, text);
          }
          ++i;  // the pair's second float
        }
      }
    }
  }
  const SizeSlot* const slot_ptr = overflow_slots.empty() ? inline_slots : overflow_slots.data();
  const size_t slot_count = overflow_slots.empty() ? inline_count : overflow_slots.size();
  bool fixed = false;
  for (size_t i = 0; i < slot_count; ++i) {
    const SizeSlot& s = slot_ptr[i];
    fixed |= EditBoundConstants(cmd_list, s.stage, s.reg, s.offset, 2, [&](float* v) {
      if (s.reciprocal ? !reciprocal_pair(v, rw, rh) : !near_pair(v, rw, rh)) return false;
      v[0] = s.reciprocal ? 1.0f / ow : ow;
      v[1] = s.reciprocal ? 1.0f / oh : oh;
      return true;
    });
  }
  if (fixed) ++g_particle_size_fixes;
  return fixed;
}

// GPU predicates for the lists decided at submission: one 64-bit slot per list, 1 = after the TAA. An upload buffer
// (GENERIC_READ includes the PREDICATION state), mapped for good.
struct Predicates {
  static constexpr uint32_t kSlots = 4096;  // about 40 frames of such lists
  std::mutex mutex;
  ID3D12Resource* buffer = nullptr;
  uint64_t* mapped = nullptr;
  std::atomic<uint32_t> next{0};
  bool failed = false;

  bool Ready(ID3D12Device* device) {
    std::lock_guard lock(mutex);
    if (buffer != nullptr) return true;
    if (failed || device == nullptr) return false;
    D3D12_HEAP_PROPERTIES heap = {D3D12_HEAP_TYPE_UPLOAD};
    D3D12_RESOURCE_DESC desc = {};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = kSlots * sizeof(uint64_t);
    desc.Height = desc.DepthOrArraySize = desc.MipLevels = 1;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    void* data = nullptr;
    const D3D12_RANGE none = {0, 0};
    if (FAILED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_GENERIC_READ,
                                               nullptr, IID_PPV_ARGS(&buffer))) ||
        FAILED(buffer->Map(0, &none, &data))) {
      if (buffer != nullptr) buffer->Release();
      buffer = nullptr;
      failed = true;
      return false;
    }
    buffer->SetName(L"EldenRingDLSS predicates");
    mapped = static_cast<uint64_t*>(data);
    std::memset(mapped, 0, kSlots * sizeof(uint64_t));
    return true;
  }

  void Shutdown() {
    std::lock_guard lock(mutex);
    if (buffer != nullptr) {
      buffer->Unmap(0, nullptr);
      buffer->Release();
      buffer = nullptr;
    }
    mapped = nullptr;
    failed = false;
  }
};
Predicates g_predicates;
std::atomic<uint64_t> g_dual_lists{0}, g_dual_after{0}, g_dual_draws{0};
// Lists that landed on the side their (single) correction did not expect: uncorrected after the TAA, or corrected
// before it. The first time a kind changes sides it is one of these; after that it is decided at submission.
std::atomic<uint64_t> g_unhandled_after{0}, g_unhandled_before{0};
std::atomic<bool> g_dual_enabled{true};  // development (remote "dual on|off"): off = the majority rule alone
// Which lists are decided at submission besides the kinds seen on both sides (remote "dualrule 0-3"): 1 adds the
// kinds not seen yet, 2 also the kinds seen only after the TAA, 3 also the particle lists seen only before it. Before,
// a kind's first frames on a side it had not been seen on drew uncorrected after the TAA or corrected before it: its
// particle effect at the wrong size and place for a frame or two (the Nexus report of particles that move the wrong
// way and snap back; 622 such lists in the first 11 minutes of a session on 2026-10-23).
std::atomic<int> g_dual_rule{3};
// Lists drawn on the unexpected side, per kind, for the log and the remote "surprises" (under g_kinds_mutex).
struct Surprise {
  uint64_t after = 0, before = 0;  // drawn uncorrected after the TAA, corrected before it
  int state = -1;                  // the kind's state when the last one was signed
  uint64_t last_log = 0;
};
std::unordered_map<uint64_t, Surprise> g_surprises;
uint32_t g_surprise_lines = 0;  // log lines written so far (capped)

// The viewport and scissor a corrected draw needs, when it is recorded twice instead of corrected in place.
struct DrawFix {
  bool viewport = false, scissor = false;
  reshade::api::viewport vp = {};
  rect sc = {};
};

// Upscaling at the TAA: corrects a pass recorded after the TAA in the same command list. The engine sized it for the
// scene's share of the targets; DLSS made the frame full size. Every correction checks the values it replaces, so a
// pass that is already full size stays as it is. The values (docs/recon.md, round 4; tools/rdc_cbdump.py on the 67%
// and 100% captures): full-size viewports, cbPostProcessCommon's four screen-percentage pairs, the particles'
// g_dynamicResolution_UVScale and screen sizes, the particle simulation's dynamicResolutionX/Y, and the glow blur's
// viewport-derived scales.
void CorrectPostPassImpl(command_list* cmd_list, CmdData& data, bool compute, DrawFix* fix);

// For a list decided at submission (`data.dual`), the constant edits wait for the submission and the viewport and
// scissor go to `fix` for a draw recorded twice; otherwise everything is applied now.
void CorrectPostPass(command_list* cmd_list, CmdData& data, bool compute, DrawFix* fix = nullptr) {
  if (!data.dual) return CorrectPostPassImpl(cmd_list, data, compute, nullptr);
  t_defer = &data.edits;
  CorrectPostPassImpl(cmd_list, data, compute, fix);
  t_defer = nullptr;
}

void CorrectPostPassImpl(command_list* cmd_list, CmdData& data, bool compute, DrawFix* fix) {
  auto* const state = cmd_list->get_private_data<state_tracking>();
  if (state == nullptr) return;
  const std::string name = PipelineName(data.current.handle);
  bool fixed = false;
  const float sx = data.post_scale[0], sy = data.post_scale[1];
  const float out_w = static_cast<float>(data.out_width), out_h = static_cast<float>(data.out_height);
  if (compute) {
    if (name == "CS_VFX_StandardParticleForce")  // ccbSceneParam (b0): dynamicResolutionX/Y at byte 568
      fixed = EditBoundConstants(cmd_list, shader_stage::compute, 0, 568, 2, [](float* v) {
        if (!IsShare(v[0]) || !IsShare(v[1])) return false;
        v[0] = v[1] = 1.0f;
        return true;
      });
    if (name.find("_VFX_") != std::string::npos)
      fixed |= FixParticleSizes(cmd_list, data.current.handle, name, true, std::round(out_w * sx),
                                std::round(out_h * sy), out_w, out_h);
    if (fixed) ++g_post_fixes;
    return;
  }
  device* const dev = cmd_list->get_device();

  // The viewport: the scene's share of the target becomes the whole target. Except for the water's screen-space
  // reflection source (SampleColor1 after the depth of field: a half-size copy of the frame that the next frame's
  // M[Water]*_FwdSsr draws read as g_PrevFrameTexture before the TAA, in the scene's share like everything there):
  // it keeps the share and only reads the whole full-size frame (cbPostProcessCommon below). Filled whole, the water
  // reflected the top-left part of the screen (a lit pillar, the stars) at render scales below 1, unless the water
  // draws are told to read all of it too: with the native-size water reflections (SsrWaterDraw), which want a
  // native-size image to reflect.
  float old_vp[2] = {0, 0}, new_vp[2] = {0, 0};
  const bool reflection_source = name == "SampleColor1";
  if (!state->viewports.empty() && (!reflection_source || g_config.water_reflections)) {
    const viewport vp = state->viewports[0];
    resource target = {0};
    if (!state->render_targets.empty() && state->render_targets[0] != 0)
      target = dev->get_resource_from_view(state->render_targets[0]);
    else if (state->depth_stencil != 0)
      target = dev->get_resource_from_view(state->depth_stencil);
    if (target != 0 && vp.x == 0 && vp.y == 0) {
      const resource_desc td = dev->get_resource_desc(target);
      const auto tw = static_cast<float>(td.texture.width), th = static_cast<float>(td.texture.height);
      if (vp.width < tw && std::fabs(vp.width - std::round(tw * sx)) <= 1.0f &&
          std::fabs(vp.height - std::round(th * sy)) <= 1.0f) {
        viewport full = vp;
        full.width = tw;
        full.height = th;
        const rect scissor = {0, 0, static_cast<int32_t>(tw), static_cast<int32_t>(th)};
        if (fix != nullptr) {
          fix->viewport = fix->scissor = true;
          fix->vp = full;
          fix->sc = scissor;
        } else {
          cmd_list->bind_viewports(0, 1, &full);
          cmd_list->bind_scissor_rects(0, 1, &scissor);
        }
        old_vp[0] = vp.width, old_vp[1] = vp.height, new_vp[0] = tw, new_vp[1] = th;
        fixed = true;
        if (reflection_source) g_ssr_prev_full = g_frame.load();
      }
    }
  }
  const bool particles = name.rfind("GXFfx", 0) == 0 || name.rfind("PS_VFX_", 0) == 0;
  // cbPostProcessCommon (b4, vertex or pixel shader): g_dynamicScreenPercentage, _Primary, _Prev, _PrevPrimary
  // (bytes 0, 16, 32, 48), each followed by a texel size. Particles (often hundreds of draws) have none.
  if (!particles)
    for (const shader_stage stage : {shader_stage::vertex, shader_stage::pixel})
      fixed |= EditBoundConstants(cmd_list, stage, 4, 0, 14, [](float* v) {
        if (!IsShare(v[0]) || !IsShare(v[1]) || std::fabs(v[0] - v[4]) > 0.01f) return false;
        for (const int i : {0, 1, 4, 5, 8, 9, 12, 13})
          if (IsShare(v[i])) v[i] = 1.0f;
        return true;
      });
  if (particles) {
    // Combine the 3 pixel b0 maps (read byte 816, optional edit byte 16 g_resolveRectUV, edit byte 816
    // g_dynamicResolution_UVScale) into a single map_buffer_region call per particle draw.
    buffer_range ps_b0 = {};
    int ps_at = 0;
    if (BoundConstantRange(cmd_list, shader_stage::pixel, 0, &ps_b0, ps_at) && ps_b0.size >= 832) {
      void* mapped = nullptr;
      if (dev->map_buffer_region(ps_b0.buffer, ps_b0.offset, 832, map_access::read_write, &mapped)) {
        auto* const bytes = static_cast<uint8_t*>(mapped);
        float uv_scale[4];
        std::memcpy(uv_scale, bytes + 816, sizeof(uv_scale));
        const bool share = IsShare(uv_scale[0]) && IsShare(uv_scale[1]);
        if (share && g_screen_rect_fix.load(std::memory_order_relaxed)) {
          float rect_uv[4];
          std::memcpy(rect_uv, bytes + 16, sizeof(rect_uv));
          if (!(rect_uv[0] < 0.0f || rect_uv[1] < 0.0f || rect_uv[0] > rect_uv[2] || rect_uv[1] > rect_uv[3] ||
                rect_uv[2] > sx + 1e-3f || rect_uv[3] > sy + 1e-3f || (rect_uv[2] == 0.0f && rect_uv[3] == 0.0f))) {
            const float before[4] = {rect_uv[0], rect_uv[1], rect_uv[2], rect_uv[3]};
            rect_uv[0] /= sx, rect_uv[1] /= sy, rect_uv[2] /= sx, rect_uv[3] /= sy;
            if (t_defer != nullptr) {
              PendingEdit pending;
              pending.buffer = ps_b0.buffer;
              pending.offset = ps_b0.offset + 16;
              pending.count = 4;
              std::memcpy(pending.values, rect_uv, sizeof(rect_uv));
              t_defer->push_back(pending);
            } else {
              std::memcpy(bytes + 16, rect_uv, sizeof(rect_uv));
            }
            fixed = true;
            NoteScreenRect(name, before, sx, sy);
          }
        }
        if (share && uv_scale[2] == 1.0f && uv_scale[3] == 1.0f) {
          uv_scale[0] = uv_scale[1] = 1.0f;
          if (t_defer != nullptr) {
            PendingEdit pending;
            pending.buffer = ps_b0.buffer;
            pending.offset = ps_b0.offset + 816;
            pending.count = 4;
            std::memcpy(pending.values, uv_scale, sizeof(uv_scale));
            t_defer->push_back(pending);
          } else {
            std::memcpy(bytes + 816, uv_scale, sizeof(uv_scale));
          }
          fixed = true;
        }
        dev->unmap_buffer_region(ps_b0.buffer);
      }
    }
    // VSCommonBuffer (vertex b0) of the point sprites: g_screenSize and g_recScreenSize (bytes 208, 216) and the
    // tile lighting's screenSize (608: size and its reciprocal).
    const float rw = std::round(out_w * sx), rh = std::round(out_h * sy);
    const auto render_size = [&](const float* v) {
      return std::fabs(v[0] - rw) <= 1.0f && std::fabs(v[1] - rh) <= 1.0f;
    };
    const bool is_point_sprite = name.find("PointSprite") != std::string::npos;
    if (is_point_sprite || name.find("distortion") != std::string::npos) {
      const uint32_t offsets[2] = {208u, 608u};
      const size_t first_idx = is_point_sprite ? 0 : 1;
      for (size_t oi = first_idx; oi < 2; ++oi)
        fixed |= EditBoundConstants(cmd_list, shader_stage::vertex, 0, offsets[oi], 4, [&](float* v) {
          if (!render_size(v)) return false;
          v[0] = out_w, v[1] = out_h, v[2] = 1.0f / out_w, v[3] = 1.0f / out_h;
          return true;
        });
    }
    // The render size anywhere else in their constants.
    fixed |= FixParticleSizes(cmd_list, data.current.handle, name, false, rw, rh, out_w, out_h);
  }
  // The heat distortion's screen copy (PointSampleColor1 before each GXFfxdistortion* draw) copies one particle's
  // rectangle: a full-size viewport with a scissor in the scene's share. Scaled with g_resolveRectUV.
  if (name == "PointSampleColor1" && new_vp[0] == 0 && !state->scissor_rects.empty() && !state->viewports.empty() &&
      !state->render_targets.empty() && state->render_targets[0] != 0) {
    const rect r = state->scissor_rects[0];
    const resource_desc td = dev->get_resource_desc(dev->get_resource_from_view(state->render_targets[0]));
    const auto tw = static_cast<int32_t>(td.texture.width), th = static_cast<int32_t>(td.texture.height);
    const auto share_w = static_cast<int32_t>(std::lround(tw * sx)), share_h = static_cast<int32_t>(std::lround(th * sy));
    if (state->viewports[0].width >= static_cast<float>(tw) && r.right <= share_w + 1 && r.bottom <= share_h + 1 &&
        (r.right - r.left < tw || r.bottom - r.top < th)) {
      const rect scaled = {static_cast<int32_t>(std::floor(r.left / sx)), static_cast<int32_t>(std::floor(r.top / sy)),
                           (std::min)(tw, static_cast<int32_t>(std::ceil(r.right / sx))),
                           (std::min)(th, static_cast<int32_t>(std::ceil(r.bottom / sy)))};
      if (fix != nullptr) {
        fix->scissor = true;
        fix->sc = scaled;
      } else {
        cmd_list->bind_scissor_rects(0, 1, &scaled);
      }
      fixed = true;
      static std::atomic<uint32_t> logged{0};
      if (logged++ < 2)
        Log(reshade::log::level::info, "Distortion copy scissor " + std::to_string(r.left) + "," +
                                           std::to_string(r.top) + "-" + std::to_string(r.right) + "," +
                                           std::to_string(r.bottom) + " -> " + std::to_string(scaled.left) + "," +
                                           std::to_string(scaled.top) + "-" + std::to_string(scaled.right) + "," +
                                           std::to_string(scaled.bottom) + " (target " + std::to_string(tw) + "x" +
                                           std::to_string(th) + ")");
    } else {
      static std::atomic<uint32_t> logged{0};
      if (logged++ < 2)
        Log(reshade::log::level::info, "PointSampleColor1 in a corrected list left as it is: scissor " +
                                           std::to_string(r.left) + "," + std::to_string(r.top) + "-" +
                                           std::to_string(r.right) + "," + std::to_string(r.bottom) + ", viewport " +
                                           std::to_string(static_cast<int>(state->viewports[0].width)) + ", target " +
                                           std::to_string(tw) + "x" + std::to_string(th));
    }
  }
  if (name == "Sample13Weight" && new_vp[0] != 0) {
    // cbFilterParam (pixel b0): g_vRandomRatationTexScale (byte 0) is the viewport over the 64-texel noise texture,
    // g_vScreenSpaceTexCoordScale (16) one over the viewport.
    fixed |= EditBoundConstants(cmd_list, shader_stage::pixel, 0, 0, 6, [&](float* v) {
      v[0] *= new_vp[0] / old_vp[0], v[1] *= new_vp[1] / old_vp[1];
      v[4] = 1.0f / new_vp[0], v[5] = 1.0f / new_vp[1];
      return true;
    });
  }
  if (fixed) ++g_post_fixes;
}

// DLSS Frame Generation's inputs at the TAA: the frame's camera, depth and motion vectors (the same as DLSS's), in
// the states the game left them in; skipped until those are known.
void TagFrameGeneration(command_list* cmd_list, resource depth, resource motion, const SceneParams& scene,
                        uint32_t height, uint32_t in_width, uint32_t in_height) {
  Watch(depth.handle);
  Watch(motion.handle);
  const resource_usage depth_usage = WatchedUsage(depth.handle), motion_usage = WatchedUsage(motion.handle);
  if (depth_usage == resource_usage::undefined || motion_usage == resource_usage::undefined) return;
  erdlss::FgSceneInputs in;
  in.cmd = reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native());
  in.depth = reinterpret_cast<ID3D12Resource*>(depth.handle);
  in.motion = reinterpret_cast<ID3D12Resource*>(motion.handle);
  in.depth_state = ToD3D12(depth_usage);
  in.motion_state = ToD3D12(motion_usage);
  in.width = in_width;
  in.height = in_height;
  // As for DLSS (ReplaceTaa), in UV units instead of render pixels.
  const float mv_scale =
      (g_config.flip_motion ? 1.0f : -1.0f) * static_cast<float>(g_mv_full_basis ? height : in_height);
  in.mv_scale[0] = mv_scale / static_cast<float>(in_width);
  in.mv_scale[1] = mv_scale / static_cast<float>(in_height);
  in.jitter[0] = (g_config.flip_jitter_x ? -1.0f : 1.0f) * scene.jitter_ndc_x * 0.5f * in_width;
  in.jitter[1] = (g_config.flip_jitter_y ? -1.0f : 1.0f) * -scene.jitter_ndc_y * 0.5f * in_height;
  in.camera = scene.fg;
  g_fg.TagScene(in);
}

void CheckDeviceRemoved();

// Returns true when DLSS replaced the draw. `screen` is CB_AA's g_vScreenPercentage: the share of the targets the
// scene was rendered into (top-left), below 1 with the engine's dynamic resolution. When `taa_dirty` is true, earlier
// pre-TAA passes (ResolveWind / MergeWind / ObjectBlurTransform) modified GPU state and it will be restored once.
// Computes unjittered row-major world-to-view (camera-relative rotation) and view-to-clip matrices for DLSS RR
// from Elden Ring's column-major cbSceneParam matrices using the closed-form inverse of its perspective projection.
bool ComputeRrCameraMatrices(const erdlss::FgCamera& cam, float w2v[16], float v2c[16]) {
  // Game stores column-major for row vectors: row r, col c is cam.proj[c * 4 + r].
  double p[4][4] = {};
  double vp[4][4] = {};
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 4; ++c) {
      p[r][c] = cam.proj[c * 4 + r];
      vp[r][c] = cam.view_proj[c * 4 + r];
    }
  }
  const double jx = p[2][0], jy = p[2][1];
  p[2][0] = p[2][1] = 0.0;
  if (!(std::fabs(p[0][0]) > 1e-6 && std::fabs(p[1][1]) > 1e-6 && std::fabs(p[3][2]) > 1e-6 &&
        std::fabs(p[2][3] - 1.0) < 1e-3))
    return false;
  // Unjitter view_proj: col0 -= jx * col3, col1 -= jy * col3.
  for (int r = 0; r < 4; ++r) {
    vp[r][0] -= jx * vp[r][3];
    vp[r][1] -= jy * vp[r][3];
  }
  // Analytic inverse of perspective matrix with p[0][0]=sx, p[1][1]=sy, p[2][2]=a, p[2][3]=1, p[3][2]=b:
  const double inv_sx = 1.0 / p[0][0], inv_sy = 1.0 / p[1][1], inv_b = 1.0 / p[3][2], a = p[2][2];
  double ip[4][4] = {};
  ip[0][0] = inv_sx;
  ip[1][1] = inv_sy;
  ip[2][3] = inv_b;
  ip[3][2] = 1.0;
  ip[3][3] = -a * inv_b;
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 4; ++c) {
      double s = 0.0;
      for (int k = 0; k < 4; ++k) s += vp[r][k] * ip[k][c];
      w2v[r * 4 + c] = static_cast<float>(s);
      v2c[r * 4 + c] = static_cast<float>(p[r][c]);
    }
  }
  return true;
}

bool ReplaceTaa(command_list* cmd_list, CmdData& data, const float screen[2], bool taa_dirty) {
  const auto finish = [&](bool replaced) -> bool {
    if (taa_dirty) RestoreTaaState(cmd_list, data);
    return replaced;
  };
  RrEvaluation rr_evaluation;
  const uint64_t draw = ++g_taa_draws;
  g_last_scene_frame.store(g_frame.load(std::memory_order_relaxed), std::memory_order_relaxed);
  device* const dev = cmd_list->get_device();
  auto* const state = cmd_list->get_private_data<state_tracking>();
  if (state == nullptr || state->render_targets.empty()) return finish(false);

  std::unique_lock resource_lock(g_resource_cache_mutex);
  const resource color = BoundResource(cmd_list, shader_stage::pixel, 0);   // SourceTex
  if (color != 0) g_taa_source = color.handle;
  const resource motion = BoundResource(cmd_list, shader_stage::pixel, 3);  // g_MoveTex
  const resource target = dev->get_resource_from_view(state->render_targets[0]);
  resource depth = g_config.use_depth_copy ? data.depth_copy : data.depth;
  if (depth == 0) depth = {g_config.use_depth_copy ? g_depth_copy.load() : g_depth.load()};

  SceneParams scene;
  bool have_scene = data.scene_valid;
  if (have_scene) {
    scene = data.scene;
  } else {
    std::lock_guard lock(g_scene_mutex);
    scene = g_scene;
    have_scene = scene.width > 0;
  }

  const resource_desc td = target != 0 ? dev->get_resource_desc(target) : resource_desc();
  const uint32_t width = td.texture.width, height = td.texture.height;
  const auto share = [](uint32_t size, float percentage) {
    if (!(percentage > 0.2f && percentage < 1.0f)) return size;
    return std::min(size, std::max(1u, static_cast<uint32_t>(std::lround(size * percentage))));
  };
  const uint32_t in_width = share(width, screen[0]), in_height = share(height, screen[1]);
  g_render_width = width;
  g_render_height = height;
  g_input_width = in_width;
  g_input_height = in_height;
  bool valid = color != 0 && motion != 0 && target != 0 && depth != 0;
  if (valid) {
    const resource_desc cd = dev->get_resource_desc(color);
    const resource_desc md = dev->get_resource_desc(motion);
    const resource_desc dd = dev->get_resource_desc(depth);
    valid = cd.texture.width == width && cd.texture.height == height && cd.texture.format == td.texture.format &&
            md.texture.width == width && md.texture.height == height && md.texture.format == format::r16g16_float &&
            dd.texture.width == width && dd.texture.height == height;
  }
  resource_lock.unlock();
  // The scene constants' screen size is the full one or, with dynamic resolution, possibly the render size.
  const bool scene_ok =
      have_scene && ((scene.width == static_cast<float>(width) && scene.height == static_cast<float>(height)) ||
                     (scene.width == static_cast<float>(in_width) && scene.height == static_cast<float>(in_height)));

  static uint32_t last_in_width = 0, last_in_height = 0;
  if (draw == 1 || !valid || !scene_ok || in_width != last_in_width || in_height != last_in_height) {
    last_in_width = in_width;
    last_in_height = in_height;
    char text[512];
    std::snprintf(text, sizeof(text),
                  "TAA pass: color %s, motion %s, depth %s, target %s, scene rendered at %ux%u; scene constants %s "
                  "(%.0fx%.0f, exposure %.3g, pre-exposure %.3g, screen %% %.3g)%s",
                  Describe(dev, color).c_str(), Describe(dev, motion).c_str(), Describe(dev, depth).c_str(),
                  Describe(dev, target).c_str(), in_width, in_height,
                  have_scene ? (scene_ok ? "ok" : "size mismatch") : "missing", scene.width, scene.height,
                  scene.exposure, scene.pre_exposure, scene.screen_percentage,
                  valid ? "" : " - inputs incomplete, keeping the game's TAA");
    SetInfo(text);
  }
  if (valid && scene_ok && g_fg.attached()) {
    TagFrameGeneration(cmd_list, depth, motion, scene, height, in_width, in_height);
    if (g_config.dred) CheckDeviceRemoved();
  }
  if (!g_config.enabled || !valid || !scene_ok || !g_nvidia_ready) return finish(false);

  std::lock_guard lock(g_dlss_mutex);
  if (!g_dlss.available()) return finish(false);
  if (g_config.render_scale < 1.0f && g_upscale_at_composite)
    return finish(PassThroughTaa(cmd_list, data, color, target, motion, scene, width, height, in_width, in_height));
  auto* const native = reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native());
  if (!EnsureOutput(dev, width, height, td.texture.format)) return finish(false);
  const bool game_exposure = g_config.game_exposure && EnsureExposure(dev);
  // When Auto-DRS is active, build the DLSS feature once at auto_drs_max (<= 0.95) so live scale changes inside
  // [auto_drs_min, auto_drs_max] never recreate the feature or stall the GPU.
  const float feature_scale =
      g_config.auto_drs ? std::clamp(g_config.auto_drs_max, 0.50f, 0.95f) : g_config.render_scale.load();
  const uint32_t create_w = FeatureRenderSize(width, in_width, feature_scale);
  const uint32_t create_h = FeatureRenderSize(height, in_height, feature_scale);
  const bool render_settled = AtRequestedRenderSize(width, in_width, g_config.render_scale) &&
                              AtRequestedRenderSize(height, in_height, g_config.render_scale);
  // Ray Reconstruction once its guides exist (drawn at the light pass earlier in the frame).
  // and the game's ray tracing is on.
  const bool want_rr = g_config.ray_reconstruction && g_dlss.rr_available() && g_guides_frame.load() != 0 &&
                       g_guides_frame.load() + 1 >= g_frame.load() && !g_rr_guides_failed &&
                       g_rr_guides.normal_roughness() != nullptr && g_rr_guides.diffuse_albedo() != nullptr &&
                       g_rr_guides.specular_albedo() != nullptr && RayTracingActive();
  if (g_dlss.has_feature() && (g_dlss.feature_rr() != want_rr || g_dlss.feature_width() != width ||
                               g_dlss.feature_height() != height ||
                               std::fabs(g_dlss.feature_scale() - feature_scale) > 0.001f || !g_dlss.feature_hdr() ||
                               g_dlss.feature_auto_exposure() == game_exposure ||
                               (!g_config.auto_drs && render_settled && (in_width < width || in_height < height) &&
                                (!g_dlss.accepts(in_width, in_height) ||
                                 g_dlss.feature_render_width() > in_width + kRenderSizeSlack ||
                                 g_dlss.feature_render_height() > in_height + kRenderSizeSlack)))) {
    g_recreate = true;  // the old feature may still be in flight; it is released at present once the GPU is idle
    return finish(false);
  }
  if (!g_dlss.has_feature()) {
    const bool created =
        g_dlss.Create(native, width, height, create_w, create_h, feature_scale,
                      want_rr ? g_rr_preset.load() : g_config.preset, true, !game_exposure, want_rr);
    if (taa_dirty) RestoreTaaState(cmd_list, data);
    else RestoreState(cmd_list, data);
    if (!created) {
      g_dlss_vram_bytes.store(0, std::memory_order_relaxed);
      g_config.enabled = false;
      Log(reshade::log::level::error, g_dlss.status() + "; DLSS disabled.");
    } else {
      g_dlss_vram_bytes.store(g_dlss.vram_bytes(), std::memory_order_relaxed);
      g_dlss_min_scale.store(g_dlss.min_scale(), std::memory_order_relaxed);
      g_scale_requested = g_frame.load();
      Log(reshade::log::level::info, "Created DLSS feature for render scale " +
                                         std::to_string(feature_scale) + ", preset " +
                                         std::to_string(g_config.preset) + ": " + g_dlss.status());
    }
    g_reset = true;
    return false;  // DLSS takes over from the next frame
  }
  // E.g. the frame after the feature was created, before the engine follows the render scale, or the first frames
  // after a loading screen.
  if (!g_dlss.accepts(in_width, in_height)) {
    g_scale_requested = g_frame.load();
    return finish(false);
  }
  if (game_exposure) UploadExposure(cmd_list, scene.exposure);
  const bool want_rr_resp = g_dlss.feature_rr() && g_config.rr_veg_responsivity < -0.01f;
  const bool want_sr_mask = !g_dlss.feature_rr() && g_config.vegetation_mask > 0.0f;
  const bool masked =
      (want_rr_resp || want_sr_mask) &&
      BuildMask(cmd_list, BoundResource(cmd_list, shader_stage::pixel, 5) /* g_StencilTex */, width, height,
                want_rr_resp ? g_config.rr_veg_responsivity : g_config.vegetation_mask, want_rr_resp);

  erdlss::DlssInputs in;
  in.color = reinterpret_cast<ID3D12Resource*>(color.handle);
  in.depth = reinterpret_cast<ID3D12Resource*>(depth.handle);
  in.motion = reinterpret_cast<ID3D12Resource*>(motion.handle);
  in.output = reinterpret_cast<ID3D12Resource*>(g_output.handle);
  in.exposure = game_exposure ? reinterpret_cast<ID3D12Resource*>(g_exposure.handle) : nullptr;
  float rr_w2v[16] = {}, rr_v2c[16] = {};
  if (g_dlss.feature_rr()) {
    in.normal_roughness = g_rr_guides.normal_roughness();
    in.diffuse_albedo = g_rr_guides.diffuse_albedo();
    in.specular_albedo = g_rr_guides.specular_albedo();
    if (want_rr_resp && masked) in.responsivity_mask = reinterpret_cast<ID3D12Resource*>(g_mask.handle);
    if (ComputeRrCameraMatrices(scene.fg, rr_w2v, rr_v2c)) {
      in.world_to_view = rr_w2v;
      in.view_to_clip = rr_v2c;
    }
  }
  if (g_dlss.feature_rr()) {
    std::lock_guard dump_lock(g_dump_mutex);
    if (!g_rr_dump_name.empty()) {
      const uint64_t frame = g_frame.load();
      const std::string& n = g_rr_dump_name;
      CopyToReadback(cmd_list, resource{reinterpret_cast<uint64_t>(in.normal_roughness)}, frame, n + "_normal",
                     resource_usage::shader_resource_non_pixel);
      CopyToReadback(cmd_list, resource{reinterpret_cast<uint64_t>(in.diffuse_albedo)}, frame, n + "_diffuse",
                     resource_usage::shader_resource_non_pixel);
      CopyToReadback(cmd_list, resource{reinterpret_cast<uint64_t>(in.specular_albedo)}, frame, n + "_specular",
                     resource_usage::shader_resource_non_pixel);
      CopyToReadback(cmd_list, color, frame, n + "_color");
      g_rr_dump_name.clear();
    }
  }
  in.bias_mask = (want_sr_mask && masked) ? reinterpret_cast<ID3D12Resource*>(g_mask.handle) : nullptr;
  in.width = in_width;
  in.height = in_height;
  // Projection offset in render pixels with x right and y down (the viewport maps NDC onto the render size).
  in.jitter_x = (g_config.flip_jitter_x ? -1.0f : 1.0f) * scene.jitter_ndc_x * 0.5f * in_width;
  in.jitter_y = (g_config.flip_jitter_y ? -1.0f : 1.0f) * -scene.jitter_ndc_y * 0.5f * in_height;
  CheckJitter(scene.jitter_ndc_x * 0.5f * in_width, -scene.jitter_ndc_y * 0.5f * in_height, &in.jitter_x,
              &in.jitter_y);
  // The game stores (current - previous) UV with x scaled by the aspect ratio, i.e. both axes in screen
  // heights; DLSS wants previous - current in render pixels.
  const float mv_scale =
      (g_config.flip_motion ? 1.0f : -1.0f) * static_cast<float>(g_mv_full_basis ? height : in_height);
  in.mv_scale_x = mv_scale;
  in.mv_scale_y = mv_scale;
  in.reset = g_reset.exchange(false);
  in.frame_time_ms = g_frame_time_ms.load();
  erdlss::Marker(native, L"ERDLSS DLSS");
  const bool ok = g_dlss.Evaluate(native, in);
  if (masked) cmd_list->barrier(g_mask, resource_usage::shader_resource, resource_usage::unordered_access);
  if (!ok) {
    if (taa_dirty) RestoreTaaState(cmd_list, data);
    else RestoreState(cmd_list, data);
    g_reset = true;
    g_recreate = true;
    if (++g_failures == 1) Log(reshade::log::level::error, g_dlss.status());
    return false;
  }
  rr_evaluation.Complete(g_dlss.feature_rr());

  resource copy_src = g_output;
  bool rcas_wrote_direct = false;
  if (g_config.rcas_sharpen && g_config.rcas_strength > 0.005f) {
    auto* const native_dev = reinterpret_cast<ID3D12Device*>(dev->get_native());
    if (g_rcas.ready() || g_rcas.Init(native_dev, &g_shared_srv_ring)) {
      auto* const out_res = reinterpret_cast<ID3D12Resource*>(g_output.handle);
      auto* const tgt_res = reinterpret_cast<ID3D12Resource*>(target.handle);
      const float exp_val = (scene.exposure > 0.01f && scene.exposure < 1000.0f) ? scene.exposure : 1.0f;
      if (ID3D12Resource* const sharp =
              g_rcas.RunDirect(native, out_res, tgt_res, D3D12_RESOURCE_STATE_RENDER_TARGET, width, height,
                               out_res->GetDesc().Format, g_config.rcas_strength, exp_val, g_frame.load(),
                               &rcas_wrote_direct)) {
        copy_src = resource{reinterpret_cast<uint64_t>(sharp)};
      }
    }
  }
  if (!rcas_wrote_direct)
    CopyResourceBatched(cmd_list, copy_src, resource_usage::unordered_access, target, resource_usage::render_target);
  data.dlss_applied = true;
  // Upscaled: the passes after the TAA have to follow to full size (before the engine applies the scale, the frame is
  // already full size). The render scale is only held while DLSS keeps upscaling.
  bool stretched_state = false;
  if (g_config.render_scale < 1.0f) {
    g_last_upscale = g_frame.load();
    if (in_width < width || in_height < height) {
      if (g_stretch_inputs) {
        StretchPostInputs(cmd_list, data, width, height, in_width, in_height);
        stretched_state = true;
      }
      data.post_fix = g_post_fix;
      data.post_scale[0] = static_cast<float>(in_width) / static_cast<float>(width);
      data.post_scale[1] = static_cast<float>(in_height) / static_cast<float>(height);
      data.out_width = width;
      data.out_height = height;
      g_last_post_scale_x = data.post_scale[0];
      g_last_post_scale_y = data.post_scale[1];
      g_last_out_width = width;
      g_last_out_height = height;
    }
  }
  if (!stretched_state) {
    if (taa_dirty) RestoreTaaState(cmd_list, data);
    else RestoreState(cmd_list, data);
  }
  const uint64_t frames = ++g_dlss_frames;
  if (frames == 1 || frames % 3000 == 0) {
    char text[384];
    std::snprintf(text, sizeof(text),
                  "DLSS frame %llu: render %ux%u of %ux%u, jitter %+.3f %+.3f px, exposure %.3g (%s), failures %llu, "
                  "game sharpening %s, mip bias %+.2f on %llu samplers",
                  static_cast<unsigned long long>(frames), in_width, in_height, width, height, in.jitter_x,
                  in.jitter_y, scene.exposure,
                  game_exposure ? "game" : "auto", static_cast<unsigned long long>(g_failures.load()),
                  g_config.game_sharpening ? "on" : "off", g_applied_mip_bias,
                  static_cast<unsigned long long>(g_biased_samplers.load()));
    Log(reshade::log::level::info, std::string(text) + "; " + g_taa_jitter.status());
  }
  return true;
}

// Upscaling, at the final composite: DLSS turns HDRScene's top-left share into the full image (written back into
// HDRScene), with the inputs PassThroughTaa recorded in this frame. The composite then adds the UI as usual.
void FinishUpscale(command_list* cmd_list, CmdData& data) {
  device* const dev = cmd_list->get_device();
  const resource scene = BoundResource(cmd_list, shader_stage::pixel, 0);  // HDRScene
  if (scene == 0) return;
  Watch(scene.handle);  // a new texture's state is known once the game transitions it again
  const resource_usage scene_usage = WatchedUsage(scene.handle);
  if (!g_nvidia_ready) return;
  std::lock_guard lock(g_dlss_mutex);
  if (g_upscale.frame != g_frame.load() || scene_usage == resource_usage::undefined || !g_dlss.available()) return;
  const UpscaleInputs in = g_upscale;
  g_upscale.frame = 0;
  const resource_desc sd = dev->get_resource_desc(scene);
  const uint32_t width = sd.texture.width, height = sd.texture.height;
  if (width != g_render_width.load() || height != g_render_height.load()) return;
  auto* const native = reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native());
  if (!EnsureOutput(dev, width, height, sd.texture.format)) return;
  if (g_dlss.has_feature() && (g_dlss.feature_width() != width || g_dlss.feature_height() != height ||
                               g_dlss.feature_scale() != g_config.render_scale || g_dlss.feature_hdr())) {
    g_recreate = true;
    return;
  }
  if (!g_dlss.has_feature()) {
    const bool created =
        g_dlss.Create(native, width, height,
                      FeatureRenderSize(width, in.width, g_config.render_scale),
                      FeatureRenderSize(height, in.height, g_config.render_scale),
                      g_config.render_scale, g_config.preset, false, false);
    RestoreState(cmd_list, data);
    if (!created) {
      g_config.enabled = false;
      Log(reshade::log::level::error, g_dlss.status() + "; DLSS disabled.");
    } else {
      g_scale_requested = g_frame.load();
      Log(reshade::log::level::info, "Created DLSS feature for render scale " +
                                         std::to_string(g_config.render_scale) + ", preset " +
                                         std::to_string(g_config.preset) + ": " + g_dlss.status());
    }
    g_reset = true;
    return;
  }
  if (!g_dlss.accepts(in.width, in.height)) {
    g_scale_requested = g_frame.load();
    return;
  }

  erdlss::DlssInputs dl;
  dl.color = reinterpret_cast<ID3D12Resource*>(scene.handle);
  dl.depth = reinterpret_cast<ID3D12Resource*>(in.depth.handle);
  dl.motion = reinterpret_cast<ID3D12Resource*>(in.motion.handle);
  dl.output = reinterpret_cast<ID3D12Resource*>(g_output.handle);
  dl.width = in.width;
  dl.height = in.height;
  dl.jitter_x = in.jitter_x;
  dl.jitter_y = in.jitter_y;
  dl.mv_scale_x = in.mv_scale;
  dl.mv_scale_y = in.mv_scale;
  dl.reset = in.reset;
  dl.frame_time_ms = g_frame_time_ms.load();
  erdlss::Marker(native, L"ERDLSS DLSS");
  const bool ok = g_dlss.Evaluate(native, dl);
  resource copy_src = g_output;
  if (ok && g_config.rcas_sharpen && g_config.rcas_strength > 0.005f) {
    auto* const native_dev = reinterpret_cast<ID3D12Device*>(dev->get_native());
    if (g_rcas.ready() || g_rcas.Init(native_dev, &g_shared_srv_ring)) {
      auto* const out_res = reinterpret_cast<ID3D12Resource*>(g_output.handle);
      if (ID3D12Resource* const sharp = g_rcas.Run(native, out_res, width, height, out_res->GetDesc().Format,
                                                   g_config.rcas_strength, 0.0f, g_frame.load())) {
        copy_src = resource{reinterpret_cast<uint64_t>(sharp)};
      }
    }
  }
  RestoreState(cmd_list, data);
  if (!ok) {
    if (++g_failures == 1) Log(reshade::log::level::error, g_dlss.status());
    return;
  }
  CopyResourceBatched(cmd_list, copy_src, resource_usage::unordered_access, scene, scene_usage);
  g_last_upscale = g_frame.load();
  const uint64_t frames = ++g_dlss_frames;
  if (frames == 1 || frames % 3000 == 0) {
    char text[256];
    std::snprintf(text, sizeof(text),
                  "DLSS frame %llu (upscaling at the composite): render %ux%u of %ux%u %s, jitter %+.3f %+.3f px, "
                  "failures %llu, mip bias %+.2f",
                  static_cast<unsigned long long>(frames), in.width, in.height, width, height,
                  FormatName(sd.texture.format), in.jitter_x, in.jitter_y,
                  static_cast<unsigned long long>(g_failures.load()), g_applied_mip_bias);
    Log(reshade::log::level::info, text);
  }
}

// Remembers the states the game leaves the watched textures in.
void OnBarrier(command_list*, uint32_t count, const resource* resources, const resource_usage*,
               const resource_usage* new_states) {
  if (!g_track_resource_states.load(std::memory_order_relaxed)) return;
  for (uint32_t i = 0; i < count; ++i) {
    const uint64_t handle = resources[i].handle;
    if (handle == 0) continue;
    for (Watched& w : g_watched) {
      if (w.res.load(std::memory_order_relaxed) == handle) {
        std::lock_guard lock(g_watched_mutex);
        if (w.res.load(std::memory_order_relaxed) == handle)
          w.usage.store(static_cast<uint32_t>(new_states[i]), std::memory_order_relaxed);
        break;
      }
    }
  }
}

// The sharpen pass reads g_SharpenIntensity from CB_AA (pixel shader b0, byte 152; the game uses 0.25). The
// constants for this frame are already in the upload heap but not yet read by the GPU, so they can be edited.
void SetSharpenStrength(command_list* cmd_list, float strength) {
  device* const dev = cmd_list->get_device();
  auto* const state = cmd_list->get_private_data<state_tracking>();
  auto* const descriptors = dev->get_private_data<erdlss::Descriptors>();
  if (state == nullptr || descriptors == nullptr) return;
  const auto it = state->descriptor_tables.find(shader_stage::all_graphics);
  if (it == state->descriptor_tables.end()) return;
  descriptor_heap heap = {0};
  uint32_t offset = 0;
  if (!descriptors->Find(dev, it->second.first, it->second.second, shader_stage::pixel, RegisterKind::kConstantBuffer,
                         0, 0, &heap, &offset))
    return;
  const buffer_range range = descriptors->Buffer(heap, offset);
  constexpr uint64_t kSharpenIntensity = 152;
  if (range.buffer == 0 || range.size < kSharpenIntensity + 4) return;
  void* mapped = nullptr;
  if (!dev->map_buffer_region(range.buffer, range.offset + kSharpenIntensity, 4, map_access::write_only, &mapped))
    return;
  std::memcpy(mapped, &strength, sizeof(strength));
  dev->unmap_buffer_region(range.buffer);
}

// Without the game's sharpening, the sharpen pass becomes a plain copy of the DLSS result into the scene color.
bool SkipSharpen(command_list* cmd_list) {
  device* const dev = cmd_list->get_device();
  auto* const state = cmd_list->get_private_data<state_tracking>();
  if (state == nullptr || state->render_targets.size() != 1) return false;
  const resource source = BoundResource(cmd_list, shader_stage::pixel, 0);  // SourceTex: the TAA/DLSS result
  const resource target = dev->get_resource_from_view(state->render_targets[0]);
  if (source == 0 || target == 0 || source == target) return false;
  const resource_desc sd = dev->get_resource_desc(source);
  const resource_desc td = dev->get_resource_desc(target);
  if (sd.texture.width != td.texture.width || sd.texture.height != td.texture.height ||
      sd.texture.format != td.texture.format)
    return false;
  CopyResourceBatched(cmd_list, source, resource_usage::shader_resource, target, resource_usage::render_target);
  return true;
}

// The chromatic aberration offsets live in cbToneMap (g_vChromaticAberrationRG at byte 224, g_vChromaticAberrationB
// at byte 240). The tonemapping passes bind that buffer at different registers, so it is recognized by
// g_vScreenSize (byte 336: width, height, 1/width, 1/height). Zero offsets sample all three channels at the same
// spot. Like the sharpen strength, this frame's constants can still be edited before the GPU reads them.
void RemoveChromaticAberration(command_list* cmd_list) {
  device* const dev = cmd_list->get_device();
  auto* const state = cmd_list->get_private_data<state_tracking>();
  auto* const descriptors = dev->get_private_data<erdlss::Descriptors>();
  if (state == nullptr || descriptors == nullptr) return;
  const auto it = state->descriptor_tables.find(shader_stage::all_graphics);
  if (it == state->descriptor_tables.end()) return;
  constexpr uint64_t kAberration = 224, kToneMapScreenSize = 336, kBytes = kToneMapScreenSize + 16 - kAberration;
  for (uint32_t reg = 0; reg < 8; ++reg) {
    descriptor_heap heap = {0};
    uint32_t offset = 0;
    if (!descriptors->Find(dev, it->second.first, it->second.second, shader_stage::pixel,
                           RegisterKind::kConstantBuffer, reg, 0, &heap, &offset))
      continue;
    const buffer_range range = descriptors->Buffer(heap, offset);
    if (range.buffer == 0 || range.size < kToneMapScreenSize + 16) continue;
    void* mapped = nullptr;
    if (!dev->map_buffer_region(range.buffer, range.offset + kAberration, kBytes, map_access::read_write, &mapped))
      continue;
    float* const f = static_cast<float*>(mapped);
    const float* const size = f + (kToneMapScreenSize - kAberration) / 4;
    const bool tonemap = size[0] >= 16 && size[1] >= 16 && std::fabs(size[0] * size[2] - 1) < 1e-3f &&
                         std::fabs(size[1] * size[3] - 1) < 1e-3f;
    static std::atomic<bool> logged{false};
    if (tonemap && !logged.exchange(true)) {
      char text[200];
      std::snprintf(text, sizeof(text),
                    "Removing chromatic aberration (cbToneMap at b%u; game offsets RG %+.5f %+.5f %+.5f %+.5f, "
                    "B %+.5f %+.5f).", reg, f[0], f[1], f[2], f[3], f[4], f[5]);
      Log(reshade::log::level::info, text);
    }
    if (tonemap) std::memset(f, 0, 32);
    dev->unmap_buffer_region(range.buffer);
    if (tonemap) return;
  }
}

// --- Events ------------------------------------------------------------------------------------------------

// The thread that starts NGX and NVAPI (see g_nvidia_ready). It touches g_dlss and g_reflex without their locks:
// nothing else does until it has finished.
void StartNvidia(ID3D12Device* device) {
  const fs::path log_dir = g_addon_dir / L"ngx";
  std::error_code ec;
  fs::create_directories(log_dir, ec);
  Log(reshade::log::level::info, "Starting NGX ...");
  if (g_dlss.Init(device, g_addon_dir.wstring(), log_dir.wstring()))
    Log(reshade::log::level::info, "DLSS is available.");
  else
    Log(reshade::log::level::warning, "DLSS unavailable: " + g_dlss.status());
  if (g_fg.loaded()) {
    Log(reshade::log::level::info, "Reflex runs through Streamline (frame generation).");
  } else if (g_reflex.Init(device)) {
    if (g_config.reflex != 0 || g_config.reflex_fps_cap != 0)
      g_reflex.SetMode(g_config.reflex, static_cast<uint32_t>(std::max(0, g_config.reflex_fps_cap)));
    Log(reshade::log::level::info, "Reflex available; low-latency mode " + g_reflex.status() + ".");
  } else {
    Log(reshade::log::level::warning, "Reflex unavailable: " + g_reflex.status());
  }
  g_nvidia_ready = true;
}

// Streamline has to wrap the command queues and the swap chain the game creates right after its device, so it starts
// here rather than on the NVIDIA thread; its NGX for DLSS-G starts before the add-on's. NGX keeps the DLL folder of
// the first start for both (tools/fg_smoke: with separate folders the second one's feature is "not available"), so
// nvngx_dlssg.dll lies next to nvngx_dlss.dll in the add-on's folder.
void StartFrameGeneration(ID3D12Device* device) {
  if (g_config.frame_generation == 0) return;
  if (GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "wine_get_version") != nullptr) {
    Log(reshade::log::level::warning, "Frame generation is not available under Wine or Proton.");
    return;
  }
  const fs::path log_dir = g_addon_dir / L"streamline";
  std::error_code ec;
  fs::create_directories(log_dir, ec);
  const auto log = [](int level, const char* text) {
    Log(level == 1   ? reshade::log::level::error
        : level == 2 ? reshade::log::level::warning
                     : reshade::log::level::info,
        text);
  };
  if (!g_fg.Init(device, g_addon_dir.wstring(), log_dir.wstring(), reshade::internal::get_reshade_module_handle(),
                 log, &g_shared_srv_ring)) {
    Log(reshade::log::level::warning, "Frame generation unavailable: " + g_fg.status());
    return;
  }
  g_fg.SetMode(g_config.frame_generation);
  g_fg.SetReflex(g_config.reflex);
  g_fg.SetFpsLimit(static_cast<uint32_t>(std::max(0, g_config.reflex_fps_cap)));
  ApplyFgOptions();
}

void OnInitDevice(device* dev) {
  if (dev->get_api() != device_api::d3d12 || g_device != nullptr) return;
  g_device = dev;
  auto* const native = reinterpret_cast<ID3D12Device*>(dev->get_native());
  g_shared_srv_ring.Init(native);
  {
    IDXGIFactory4* factory = nullptr;
    if (SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) {
      IDXGIAdapter3* adapter = nullptr;
      if (SUCCEEDED(factory->EnumAdapterByLuid(native->GetAdapterLuid(), IID_PPV_ARGS(&adapter)))) {
        DXGI_ADAPTER_DESC1 desc = {};
        if (SUCCEEDED(adapter->GetDesc1(&desc))) {
          std::string narrow;
          for (wchar_t c : desc.Description) {
            if (c == L'\0') break;
            narrow.push_back(c < 128 ? static_cast<char>(c) : '?');
          }
          if (!narrow.empty()) g_gpu_name = std::move(narrow);
        }
        std::lock_guard dxgi_lock(g_dxgi_mutex);
        g_dxgi_adapter = adapter;
      }
      factory->Release();
    }
  }
  if (g_rt_shadow_raygen.load(std::memory_order_relaxed) > 0 && !erdlss::rt_pipeline::InstallHook(native))
    Log(reshade::log::level::warning, "Could not hook CreateStateObject; the shadow ray generation shaders are off.");
  StartFrameGeneration(native);
  g_nvidia_start_ms = GetTickCount64();
  g_nvidia_thread = std::thread(StartNvidia, native);
}

// DLSS's state for the overlay and the remote control.
std::string DlssStatus() {
  if (!g_nvidia_ready) return "starting NVIDIA's libraries";
  std::lock_guard lock(g_dlss_mutex);
  return g_dlss.status();
}

void DestroyRayGenRing(device* dev);

void OnDestroyDevice(device* dev) {
  if (dev != g_device) return;
  g_rr_active = false;
  // A start that never finished keeps its thread (and NGX) to itself.
  const bool nvidia = g_nvidia_ready.load();
  if (g_nvidia_thread.joinable()) {
    if (nvidia) {
      g_nvidia_thread.join();
    } else {
      Log(reshade::log::level::warning, "NGX and NVAPI never finished starting.");
      g_nvidia_thread.detach();
    }
  }
  std::lock_guard lock(g_dlss_mutex);
  RetireOutput();
  for (const Retired& r : g_retired) dev->destroy_resource(r.res);
  g_retired.clear();
  g_has_retired.store(false, std::memory_order_relaxed);
  {
    std::lock_guard dump_lock(g_dump_mutex);
    for (const Readback& r : g_dumps) dev->destroy_resource(r.buffer);
    g_dumps.clear();
    g_dump_remaining = 0;
  }
  if (g_exposure_upload != 0) {
    dev->unmap_buffer_region(g_exposure_upload);
    dev->destroy_resource(g_exposure_upload);
  }
  if (g_exposure != 0) dev->destroy_resource(g_exposure);
  g_exposure = g_exposure_upload = {0};
  g_exposure_mapped = nullptr;
  DestroyRayGenRing(dev);
  {
    std::lock_guard ao_lock(g_rt_ao_mutex);
    if (g_rt_ao_copy != 0) dev->destroy_resource(g_rt_ao_copy);
    g_rt_ao_copy = {0};
  }
  DestroyMask(dev);
  if (g_mask_pipeline != 0) dev->destroy_pipeline(g_mask_pipeline);
  if (g_mask_layout != 0) dev->destroy_pipeline_layout(g_mask_layout);
  g_mask_pipeline = {0};
  g_mask_layout = {0};
  {
    std::lock_guard wind_lock(g_wind_mutex);
    g_wind_ready = false;
    g_wind.Shutdown();
    g_port_ready = false;
    g_wind_port.Shutdown();
    g_skin.Shutdown();
    g_pre.Shutdown();
  }
  g_object_blur.Shutdown();
  g_rcas.Shutdown();
  g_rr_guides.Shutdown();
  g_stretch.Shutdown();
  g_ao_upscale.Shutdown();
  g_profiler.Shutdown();
  erdlss::g_marker_hook = nullptr;
  g_ui_profile_running = false;
  g_ui_profile_request = false;
  g_predicates.Shutdown();
  {
    std::lock_guard dxgi_lock(g_dxgi_mutex);
    if (g_dxgi_adapter != nullptr) {
      g_dxgi_adapter->Release();
      g_dxgi_adapter = nullptr;
    }
  }
  {
    std::lock_guard ssr_lock(g_ssr_mutex);
    g_ssr_chain = false;
    g_water_ssr.Shutdown();
  }
  g_tree_end = 0;
  g_tree_dump.Shutdown();
  if (nvidia) g_dlss.Shutdown();
  g_fg.Shutdown();  // after DLSS: Streamline's shutdown ends NGX
  g_shared_srv_ring.Shutdown();
  g_device = nullptr;
}

// Material textures use anisotropic or wrapping samplers with a mip chain; post-processing, UI and shadow
// lookups use clamped or comparison samplers, which keep the game's bias.
bool OnCreateSampler(device*, sampler_desc& desc) {
  if (g_applied_mip_bias == 0.0f || desc.max_lod <= 0.0f) return false;
  const auto filter = static_cast<uint32_t>(desc.filter);
  if ((filter & 0x80) != 0) return false;  // comparison filter
  const bool anisotropic = desc.filter == filter_mode::anisotropic ||
                           desc.filter == filter_mode::min_mag_anisotropic_mip_point;
  const bool wraps = desc.address_u == texture_address_mode::wrap || desc.address_v == texture_address_mode::wrap;
  if (!anisotropic && !wraps) return false;
  desc.mip_lod_bias += g_applied_mip_bias;
  ++g_biased_samplers;
  return true;
}

void OnInitCommandList(command_list* cmd_list) { cmd_list->create_private_data<CmdData>(); }

void OnDestroyCommandList(command_list* cmd_list) { cmd_list->destroy_private_data<CmdData>(); }

void OnResetCommandList(command_list* cmd_list) {
  if (auto* data = cmd_list->get_private_data<CmdData>()) data->Reset();
  if (g_profiler.armed()) g_profiler.ListStart(reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native()));
}

void OnCloseCommandList(command_list* cmd_list) {
  if (!g_profiler.armed()) return;
  auto* const data = cmd_list->get_private_data<CmdData>();
  g_profiler.ListEnd(reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native()), g_frame.load(),
                     data != nullptr ? data->prof_draws : 0);
}

void OnBindRenderTargets(command_list* cmd_list, uint32_t, const resource_view*, resource_view) {
  if (auto* data = cmd_list->get_private_data<CmdData>()) data->prof_dirty = true;
}

// GPU profiler: the label of a segment: its first shader and, for draws, its render targets and depth.
std::string ProfileLabel(command_list* cmd_list, const CmdData& data, int kind) {
  if (kind == 3) return "DispatchRays";
  if (kind == 4) return "AccelerationStructureBuild";
  std::string name;
  {
    std::shared_lock lock(g_material_mutex);
    const auto it = g_material_vs.find(data.current.handle);
    if (it != g_material_vs.end()) name = it->second.name;
  }
  if (name.empty()) name = PipelineName(data.current.handle);
  if (name.empty()) name = "?";
  if (kind == 2) return "CS " + name;
  auto* const state = cmd_list->get_private_data<state_tracking>();
  device* const dev = cmd_list->get_device();
  char targets[128] = "no targets";
  if (state != nullptr) {
    uint32_t w = 0, h = 0, f = 0, dw = 0, dh = 0;
    if (!state->render_targets.empty() && state->render_targets[0] != 0) {
      const resource r = dev->get_resource_from_view(state->render_targets[0]);
      if (r != 0) {
        const resource_desc d = dev->get_resource_desc(r);
        w = d.texture.width;
        h = d.texture.height;
        f = static_cast<uint32_t>(d.texture.format);
      }
    }
    if (state->depth_stencil != 0) {
      const resource r = dev->get_resource_from_view(state->depth_stencil);
      if (r != 0) {
        const resource_desc d = dev->get_resource_desc(r);
        dw = d.texture.width;
        dh = d.texture.height;
      }
    }
    std::snprintf(targets, sizeof(targets), "%zurt %ux%u f%u ds %ux%u", state->render_targets.size(), w, h, f, dw, dh);
  }
  return name + " | " + targets;
}

// GPU profiler: a timestamp where the game's work changes target or kind (and at every new compute shader and ray
// dispatch), then the work is counted into the current segment.
void ProfileWork(command_list* cmd_list, CmdData& data, int kind) {
  const uint64_t frame = g_frame.load();
  if (!g_profiler.capturing(frame)) return;
  auto* const native = reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native());
  bool fresh = data.prof_dirty || kind != data.prof_kind || kind == 3 || g_profiler.TakeForced(native);
  if (kind == 2 && data.current.handle != data.prof_pipeline) fresh = true;
  if (fresh) {
    g_profiler.Boundary(native, frame, ProfileLabel(cmd_list, data, kind), data.prof_draws);
    data.prof_dirty = false;
    data.prof_kind = kind;
    data.prof_pipeline = data.current.handle;
    data.prof_draws = 0;
  }
  ++data.prof_draws;
}

// GPU profiler: the add-on's own passes (from their markers) as segments of their own; the game's next draw starts
// another.
void ProfileMarker(ID3D12GraphicsCommandList* cmd, const wchar_t* text) {
  const std::wstring_view t(text);
  static const wchar_t* const kPasses[] = {L"ERDLSS stream resolve", L"ERDLSS npc frame end", L"ERDLSS tree frame end",
                                           L"ERDLSS object blur motion", L"ERDLSS camera motion copy",
                                           L"ERDLSS tree wind", L"ERDLSS npc patches", L"ERDLSS DLSS",
                                           L"ERDLSS stretch", L"ERDLSS water reflections", L"ERDLSS <end>"};
  if (std::none_of(std::begin(kPasses), std::end(kPasses), [&](const wchar_t* p) { return t == p; })) return;
  std::string label;
  for (const wchar_t c : t) label.push_back(static_cast<char>(c));  // the markers are ASCII
  if (t == L"ERDLSS <end>")
    g_profiler.ListEnd(cmd, g_frame.load(), 0);
  else
    g_profiler.Boundary(cmd, g_frame.load(), label, UINT32_MAX);
  g_profiler.Force(cmd);
}

// The material name from a vertex shader's debug path, or empty for shaders outside the material library.
std::string MaterialName(const shader_desc* vs) {
  if (vs == nullptr || vs->code == nullptr) return {};
  const std::string_view code(static_cast<const char*>(vs->code), vs->code_size);
  const size_t end = code.find(".vpo.pdb");
  if (end == std::string_view::npos || code.rfind("\\rasterize\\", end) == std::string_view::npos) return {};
  const size_t start = code.rfind('\\', end);
  return std::string(code.substr(start + 1, end - start - 1));
}

// G-buffer shaders of the materials the game sways in the wind (grass, bushes, SpeedTree trees, Erdtree leaves).
bool IsWindMaterial(const std::string& name) {
  if (name.find("_Gbuf@") == std::string::npos) return false;
  for (const char* key : {"Grass", "Vesitation", "SpeedTree", "WorldTree_Leaves", "[Sway]"})
    if (name.find(key) != std::string::npos) return true;
  return false;
}

// Skinned characters drawn in the forward pass, after the lighting: see-through ones such as ghosts, hair, fur fringes
// and glowing parts. Each material comes as an alpha-tested prepass that writes depth and the stencil class, and a
// shading pass that blends over it where the depth is equal.
bool IsForwardSkinMaterial(const std::string& name) { return name.find("_Fwd_Skin@") != std::string::npos; }

// Skinned shaders of the G-buffer (characters, and skinned map objects such as banners) and of the forward pass. The
// game draws velocity only for the player's; the others get theirs from the stream-output path with last frame's
// bones (skin_motion.hpp).
bool IsSkinMaterial(const std::string& name) {
  return name.find("_Gbuf_Skin@") != std::string::npos || name.find("_Skin_Gbuf@") != std::string::npos ||
         IsForwardSkinMaterial(name);
}

// A mesh part across frames: its index buffer view's address, first index and index count.
uint32_t PartKey(uint64_t index_va, uint32_t first_index, uint32_t index_count) {
  uint64_t h = index_va * 0x9E3779B97F4A7C15ull;
  h ^= ((static_cast<uint64_t>(first_index) << 32) | index_count) * 0xC2B2AE3D27D4EB4Full;
  h ^= h >> 31;
  return static_cast<uint32_t>(h ^ (h >> 32)) | 1;
}

// SpeedTree G-buffer shaders whose trees sway (billboards are flat far-away stand-ins without wind).
bool IsTreeMaterial(const std::string& name) {
  return name.rfind("SpeedTree_", 0) == 0 && name.find("_Gbuf@") != std::string::npos &&
         name.find("billboard") == std::string::npos;
}

// Whether a remembered pipeline gets stream-output copies once that path runs: all animated vegetation with the
// stream-output path for everything (wind mode 0), SpeedTree only when WindTrees is enabled, and characters when NPC
// motion is enabled.
bool WantsStreamCopies(const std::string& name) {
  if (IsSkinMaterial(name)) return g_config.npc_motion;
  if (!g_config.wind_motion) return false;
  return g_config.wind_mode == 0 || (g_config.wind_trees && IsTreeMaterial(name));
}

void SetWindError(const std::string& error) {
  ++g_wind_errors;
  if (g_wind_error.empty()) {
    g_wind_error = error;
    Log(reshade::log::level::warning, "Wind motion: " + error);
  }
}

D3D12_SHADER_VISIBILITY ToVisibility(shader_stage stage) {
  switch (stage) {
    case shader_stage::vertex: return D3D12_SHADER_VISIBILITY_VERTEX;
    case shader_stage::hull: return D3D12_SHADER_VISIBILITY_HULL;
    case shader_stage::domain: return D3D12_SHADER_VISIBILITY_DOMAIN;
    case shader_stage::geometry: return D3D12_SHADER_VISIBILITY_GEOMETRY;
    case shader_stage::pixel: return D3D12_SHADER_VISIBILITY_PIXEL;
    default: return D3D12_SHADER_VISIBILITY_ALL;
  }
}

// The game's root layout in D3D12 terms. Only descriptor tables are supported: the state tracking can restore them
// after the stream passes switch root signatures, but not root constants or root descriptors.
bool ToRootParams(const std::vector<erdlss::Descriptors::ParamInfo>& params,
                  std::vector<erdlss::WindMotion::RootParam>* out) {
  for (const erdlss::Descriptors::ParamInfo& param : params) {
    if ((param.type != pipeline_layout_param_type::descriptor_table &&
         param.type != pipeline_layout_param_type::descriptor_table_with_flags) ||
        param.ranges.empty())
      return false;
    erdlss::WindMotion::RootParam root;
    root.visibility = ToVisibility(param.ranges[0].visibility);
    for (const descriptor_range& r : param.ranges) {
      D3D12_DESCRIPTOR_RANGE_TYPE type;
      switch (r.type) {
        case descriptor_type::sampler: type = D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER; break;
        case descriptor_type::constant_buffer: type = D3D12_DESCRIPTOR_RANGE_TYPE_CBV; break;
        case descriptor_type::shader_resource_view:
        case descriptor_type::buffer_shader_resource_view:
        case descriptor_type::acceleration_structure: type = D3D12_DESCRIPTOR_RANGE_TYPE_SRV; break;
        case descriptor_type::unordered_access_view:
        case descriptor_type::buffer_unordered_access_view: type = D3D12_DESCRIPTOR_RANGE_TYPE_UAV; break;
        default: return false;
      }
      root.ranges.push_back({type, r.count, r.dx_register_index, r.dx_register_space, r.binding});
    }
    out->push_back(std::move(root));
  }
  return true;
}

// The game's pipeline in D3D12 terms (ReShade's enums are Vulkan-ordered). `input_layout` receives the elements the
// description points to.
D3D12_GRAPHICS_PIPELINE_STATE_DESC ToPipelineDesc(const WindSource& source,
                                                  std::vector<D3D12_INPUT_ELEMENT_DESC>* input_layout) {
  static const D3D12_BLEND kBlend[] = {
      D3D12_BLEND_ZERO,           D3D12_BLEND_ONE,           D3D12_BLEND_SRC_COLOR,      D3D12_BLEND_INV_SRC_COLOR,
      D3D12_BLEND_DEST_COLOR,     D3D12_BLEND_INV_DEST_COLOR, D3D12_BLEND_SRC_ALPHA,     D3D12_BLEND_INV_SRC_ALPHA,
      D3D12_BLEND_DEST_ALPHA,     D3D12_BLEND_INV_DEST_ALPHA, D3D12_BLEND_BLEND_FACTOR,  D3D12_BLEND_INV_BLEND_FACTOR,
      D3D12_BLEND_BLEND_FACTOR,   D3D12_BLEND_INV_BLEND_FACTOR, D3D12_BLEND_SRC_ALPHA_SAT, D3D12_BLEND_SRC1_COLOR,
      D3D12_BLEND_INV_SRC1_COLOR, D3D12_BLEND_SRC1_ALPHA,    D3D12_BLEND_INV_SRC1_ALPHA,
  };
  static const D3D12_LOGIC_OP kLogic[] = {
      D3D12_LOGIC_OP_CLEAR,  D3D12_LOGIC_OP_AND,   D3D12_LOGIC_OP_AND_REVERSE,   D3D12_LOGIC_OP_COPY,
      D3D12_LOGIC_OP_AND_INVERTED, D3D12_LOGIC_OP_NOOP, D3D12_LOGIC_OP_XOR,     D3D12_LOGIC_OP_OR,
      D3D12_LOGIC_OP_NOR,    D3D12_LOGIC_OP_EQUIV, D3D12_LOGIC_OP_INVERT,        D3D12_LOGIC_OP_OR_REVERSE,
      D3D12_LOGIC_OP_COPY_INVERTED, D3D12_LOGIC_OP_OR_INVERTED, D3D12_LOGIC_OP_NAND, D3D12_LOGIC_OP_SET,
  };
  auto blend = [](blend_factor f) { return kBlend[std::min<uint32_t>(static_cast<uint32_t>(f), 18)]; };
  auto op = [](auto value) { return static_cast<uint32_t>(value) + 1; };  // blend, compare and stencil ops

  input_layout->resize(source.elements.size());
  for (size_t i = 0; i < source.elements.size(); ++i) {
    const input_element& e = source.elements[i];
    (*input_layout)[i] = {source.semantics[i].c_str(), e.semantic_index, static_cast<DXGI_FORMAT>(e.format),
                          e.buffer_binding, e.offset,
                          e.instance_step_rate != 0 ? D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA
                                                    : D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
                          e.instance_step_rate};
  }
  D3D12_GRAPHICS_PIPELINE_STATE_DESC d = {};
  d.VS = {source.vs.data(), source.vs.size()};
  if (!source.ps.empty() && !source.other_stages && source.topology == primitive_topology::triangle_list)
    d.PS = {source.ps.data(), source.ps.size()};
  const blend_desc& b = source.blend;
  d.BlendState.AlphaToCoverageEnable = b.alpha_to_coverage_enable;
  d.BlendState.IndependentBlendEnable = TRUE;
  for (int i = 0; i < 8; ++i) {
    D3D12_RENDER_TARGET_BLEND_DESC& rt = d.BlendState.RenderTarget[i];
    rt.BlendEnable = b.blend_enable[i];
    rt.LogicOpEnable = b.logic_op_enable[i];
    rt.SrcBlend = blend(b.source_color_blend_factor[i]);
    rt.DestBlend = blend(b.dest_color_blend_factor[i]);
    rt.BlendOp = static_cast<D3D12_BLEND_OP>(op(b.color_blend_op[i]));
    rt.SrcBlendAlpha = blend(b.source_alpha_blend_factor[i]);
    rt.DestBlendAlpha = blend(b.dest_alpha_blend_factor[i]);
    rt.BlendOpAlpha = static_cast<D3D12_BLEND_OP>(op(b.alpha_blend_op[i]));
    rt.LogicOp = kLogic[std::min<uint32_t>(static_cast<uint32_t>(b.logic_op[i]), 15)];
    rt.RenderTargetWriteMask = b.render_target_write_mask[i];
  }
  d.SampleMask = source.sample_mask;
  const rasterizer_desc& r = source.rasterizer;
  d.RasterizerState.FillMode = r.fill_mode == fill_mode::wireframe ? D3D12_FILL_MODE_WIREFRAME : D3D12_FILL_MODE_SOLID;
  d.RasterizerState.CullMode = r.cull_mode == cull_mode::front  ? D3D12_CULL_MODE_FRONT
                               : r.cull_mode == cull_mode::back ? D3D12_CULL_MODE_BACK
                                                                : D3D12_CULL_MODE_NONE;
  d.RasterizerState.FrontCounterClockwise = r.front_counter_clockwise;
  d.RasterizerState.DepthBias = static_cast<INT>(r.depth_bias);
  d.RasterizerState.DepthBiasClamp = r.depth_bias_clamp;
  d.RasterizerState.SlopeScaledDepthBias = r.slope_scaled_depth_bias;
  d.RasterizerState.DepthClipEnable = r.depth_clip_enable;
  d.RasterizerState.MultisampleEnable = r.multisample_enable;
  d.RasterizerState.AntialiasedLineEnable = r.antialiased_line_enable;
  d.RasterizerState.ConservativeRaster = r.conservative_rasterization != 0 ? D3D12_CONSERVATIVE_RASTERIZATION_MODE_ON
                                                                           : D3D12_CONSERVATIVE_RASTERIZATION_MODE_OFF;
  const depth_stencil_desc& ds = source.depth_stencil;
  d.DepthStencilState.DepthEnable = ds.depth_enable;
  d.DepthStencilState.DepthWriteMask = ds.depth_write_mask ? D3D12_DEPTH_WRITE_MASK_ALL : D3D12_DEPTH_WRITE_MASK_ZERO;
  d.DepthStencilState.DepthFunc = static_cast<D3D12_COMPARISON_FUNC>(op(ds.depth_func));
  d.DepthStencilState.StencilEnable = ds.stencil_enable;
  d.DepthStencilState.StencilReadMask = ds.front_stencil_read_mask;
  d.DepthStencilState.StencilWriteMask = ds.front_stencil_write_mask;
  d.DepthStencilState.FrontFace = {static_cast<D3D12_STENCIL_OP>(op(ds.front_stencil_fail_op)),
                                   static_cast<D3D12_STENCIL_OP>(op(ds.front_stencil_depth_fail_op)),
                                   static_cast<D3D12_STENCIL_OP>(op(ds.front_stencil_pass_op)),
                                   static_cast<D3D12_COMPARISON_FUNC>(op(ds.front_stencil_func))};
  d.DepthStencilState.BackFace = {static_cast<D3D12_STENCIL_OP>(op(ds.back_stencil_fail_op)),
                                  static_cast<D3D12_STENCIL_OP>(op(ds.back_stencil_depth_fail_op)),
                                  static_cast<D3D12_STENCIL_OP>(op(ds.back_stencil_pass_op)),
                                  static_cast<D3D12_COMPARISON_FUNC>(op(ds.back_stencil_func))};
  d.InputLayout = {input_layout->data(), static_cast<UINT>(input_layout->size())};
  d.IBStripCutValue = D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED;
  d.PrimitiveTopologyType = source.topology == primitive_topology::point_list ? D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT
                            : source.topology == primitive_topology::line_list ||
                                    source.topology == primitive_topology::line_strip
                                ? D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE
                                : D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
  d.NumRenderTargets = static_cast<UINT>(std::min<size_t>(source.render_targets.size(), 8));
  for (UINT i = 0; i < d.NumRenderTargets; ++i) d.RTVFormats[i] = static_cast<DXGI_FORMAT>(source.render_targets[i]);
  d.DSVFormat = static_cast<DXGI_FORMAT>(source.depth_format);
  d.SampleDesc.Count = std::max<uint32_t>(1, source.sample_count);
  return d;
}

// The ported shader variant for a material's pipeline, if it gets one. Every grass-family G-buffer draw that writes
// depth gets the velocity pass: the depth prepasses of Grass2 and Vesitation and the standalone draws (Vesitation's
// usual draw, LOD1). Their shading draws after a prepass test depth for equality without writing it and are skipped
// (the batch was handled at its prepass). The alpha tests of all of these are ported.
bool PortVariant(const WindSource& source, erdlss::WindPort::Variant* variant) {
  if (!source.depth_stencil.depth_enable || !source.depth_stencil.depth_write_mask) return false;
  if (source.name.rfind("M[AMSN_V]_Grass2_Gbuf@", 0) == 0) {
    *variant = erdlss::WindPort::Variant::kGrass2;
    return true;
  }
  if (source.name.rfind("M[AMSN_V]_Vesitation_Gbuf@", 0) == 0) {
    *variant = erdlss::WindPort::Variant::kVesitation;
    return true;
  }
  if (source.name.rfind("M[AMSN_V]_Grass2_LOD1_Gbuf@", 0) == 0) {
    *variant = erdlss::WindPort::Variant::kGrass2Lod1;
    return true;
  }
  return false;
}

// True for the depth prepass of a Grass2 or Vesitation batch (pixel shader M[AMSN_V]_*_GBufDpt): the pipelines whose
// pixel shader the prepass replacement swaps.
bool IsPrepass(const WindSource& source, erdlss::WindPort::Variant variant) {
  if (variant == erdlss::WindPort::Variant::kGrass2Lod1 || source.ps.empty()) return false;
  const std::string_view code(reinterpret_cast<const char*>(source.ps.data()), source.ps.size());
  return code.find("_GBufDpt") != std::string_view::npos;
}

// Builds the ported velocity pipeline of a remembered pipeline, and for a depth prepass its replacement. Called with
// g_wind_mutex held.
void AddPortPipeline(uint64_t pipeline, WindSource& source) {
  erdlss::WindPort::Variant variant;
  if (!PortVariant(source, &variant)) return;
  std::vector<D3D12_INPUT_ELEMENT_DESC> input_layout;
  const D3D12_GRAPHICS_PIPELINE_STATE_DESC desc = ToPipelineDesc(source, &input_layout);
  if (!g_wind_port.AddPipeline(pipeline, source.name, variant,
                               reinterpret_cast<ID3D12RootSignature*>(source.layout.handle), desc))
    SetWindError(g_wind_port.status());
  else
    SetPipelineFlag(pipeline, kPipePort);
  if (!IsPrepass(source, variant)) return;
  auto* const descriptors = g_device != nullptr ? g_device->get_private_data<erdlss::Descriptors>() : nullptr;
  std::vector<erdlss::RootParam> layout;
  if (descriptors == nullptr || !ToRootParams(descriptors->Params(source.layout), &layout)) {
    SetWindError("unsupported root layout for the prepass of " + source.name);
    return;
  }
  if (!g_wind_port.AddReplacement(pipeline, source.name, variant, source.layout.handle, layout, desc))
    SetWindError(g_wind_port.status());
  else
    SetPipelineFlag(pipeline, kPipeReplaceable);
}

// A pipeline of the forward pass that writes no depth: a shading pass over its prepass, or an effect mesh drawn
// see-through without one (S[AMSN]_di_*). Neither gets stream copies: the prepass already streams the shading pass's
// triangles, and an effect's motion would move the background seen through it with the character.
bool ForwardWithoutDepth(const WindSource& source) {
  return IsForwardSkinMaterial(source.name) &&
         !(source.depth_stencil.depth_enable && source.depth_stencil.depth_write_mask);
}

// Builds the stream-output copies of a remembered pipeline. Called with g_wind_mutex held.
void AddWindPipeline(uint64_t pipeline, WindSource& source) {
  // The vertex-only copies drop hull, domain and geometry stages and assume triangle lists, which the game's draw
  // must match; characters drawn otherwise keep the game's draw (vegetation never is).
  if (IsSkinMaterial(source.name) &&
      (source.other_stages || source.topology != primitive_topology::triangle_list))
    return;
  if (ForwardWithoutDepth(source)) return;
  auto* const descriptors = g_device != nullptr ? g_device->get_private_data<erdlss::Descriptors>() : nullptr;
  std::vector<erdlss::WindMotion::RootParam> layout;
  if (descriptors == nullptr || !ToRootParams(descriptors->Params(source.layout), &layout)) {
    SetWindError("unsupported root layout for " + source.name);
    return;
  }
  std::vector<D3D12_INPUT_ELEMENT_DESC> input_layout;
  D3D12_GRAPHICS_PIPELINE_STATE_DESC desc = ToPipelineDesc(source, &input_layout);
  // A forward prepass is the visible surface where its depth is the scene's, as in the G-buffer, and keeps the game's
  // draw: vertex-only copies.
  if (IsForwardSkinMaterial(source.name)) desc.PS = {};
  const bool skin = IsSkinMaterial(source.name);
  if (!g_wind.AddPipeline(pipeline, source.name, source.layout.handle, layout, desc, skin))
    SetWindError(g_wind.status());
  else
    SetPipelineFlag(pipeline, skin ? static_cast<uint16_t>(kPipeWind | kPipeSkin) : kPipeWind);
}

void RememberWindPipeline(device* dev, pipeline_layout layout, uint32_t count, const pipeline_subobject* subobjects,
                          pipeline p, const shader_desc* vs, const std::string& name) {
  auto* const descriptors = dev->get_private_data<erdlss::Descriptors>();
  if (descriptors == nullptr || !descriptors->HasMaterialVertexTables(layout)) {
    std::lock_guard lock(g_wind_mutex);
    SetWindError("unexpected root layout for " + name);
    return;
  }
  WindSource source;
  source.name = name;
  source.layout = layout;
  source.vs.assign(static_cast<const uint8_t*>(vs->code), static_cast<const uint8_t*>(vs->code) + vs->code_size);
  for (uint32_t i = 0; i < count; ++i) {
    const pipeline_subobject& sub = subobjects[i];
    if (sub.count == 0 || sub.data == nullptr) continue;
    switch (sub.type) {
      case pipeline_subobject_type::pixel_shader: {
        const auto* ps = static_cast<const shader_desc*>(sub.data);
        const auto* code = static_cast<const uint8_t*>(ps->code);
        if (code != nullptr) source.ps.assign(code, code + ps->code_size);
        break;
      }
      case pipeline_subobject_type::hull_shader:
      case pipeline_subobject_type::domain_shader:
      case pipeline_subobject_type::geometry_shader:
        if (static_cast<const shader_desc*>(sub.data)->code != nullptr) source.other_stages = true;
        break;
      case pipeline_subobject_type::input_layout: {
        const auto* elements = static_cast<const input_element*>(sub.data);
        for (uint32_t k = 0; k < sub.count; ++k) {
          source.semantics.emplace_back(elements[k].semantic != nullptr ? elements[k].semantic : "");
          source.elements.push_back(elements[k]);
        }
        break;
      }
      case pipeline_subobject_type::blend_state: source.blend = *static_cast<const blend_desc*>(sub.data); break;
      case pipeline_subobject_type::rasterizer_state:
        source.rasterizer = *static_cast<const rasterizer_desc*>(sub.data);
        break;
      case pipeline_subobject_type::depth_stencil_state:
        source.depth_stencil = *static_cast<const depth_stencil_desc*>(sub.data);
        break;
      case pipeline_subobject_type::primitive_topology:
        source.topology = *static_cast<const primitive_topology*>(sub.data);
        break;
      case pipeline_subobject_type::render_target_formats: {
        const auto* formats = static_cast<const format*>(sub.data);
        source.render_targets.assign(formats, formats + sub.count);
        break;
      }
      case pipeline_subobject_type::depth_stencil_format:
        source.depth_format = *static_cast<const format*>(sub.data);
        break;
      case pipeline_subobject_type::sample_mask: source.sample_mask = *static_cast<const uint32_t*>(sub.data); break;
      case pipeline_subobject_type::sample_count: source.sample_count = *static_cast<const uint32_t*>(sub.data); break;
      default: break;
    }
  }
  std::lock_guard lock(g_wind_mutex);
  // One log line per material: how its G-buffer pass tests depth (a depth prepass shows as no depth writes); for the
  // forward pass's, one for the prepass and one for the shading pass.
  static std::vector<std::string> logged;
  const std::string material = name.substr(0, name.find('@'));
  const std::string log_key = material + (ForwardWithoutDepth(source) ? " without depth writes" : "");
  if (std::find(logged.begin(), logged.end(), log_key) == logged.end()) {
    logged.push_back(log_key);
    char text[256];
    std::snprintf(text, sizeof(text),
                  "%s material %s: depth test %d, write %d, func %u, stencil %d, cull %u, PS %zu B, topology %u%s",
                  IsSkinMaterial(name) ? "Skinned" : "Wind", material.c_str(), source.depth_stencil.depth_enable, source.depth_stencil.depth_write_mask,
                  static_cast<uint32_t>(source.depth_stencil.depth_func), source.depth_stencil.stencil_enable,
                  static_cast<uint32_t>(source.rasterizer.cull_mode), source.ps.size(),
                  static_cast<uint32_t>(source.topology), source.other_stages ? ", other stages" : "");
    Log(reshade::log::level::info, text);
  }
  const depth_stencil_desc& ds = source.depth_stencil;
  if (IsSkinMaterial(name) && ds.stencil_enable && (ds.front_stencil_write_mask & 0xC0) == 0xC0 &&
      ds.front_stencil_pass_op == stencil_op::replace) {
    std::unique_lock writers_lock(g_stencil_writers_mutex);
    g_stencil_writers[p.handle] = material;
  }
  WindSource& stored = g_wind_sources[p.handle];
  stored = std::move(source);
  if (g_wind_ready.load() && WantsStreamCopies(stored.name)) AddWindPipeline(p.handle, stored);
  if (g_port_ready.load()) AddPortPipeline(p.handle, stored);
}

void OnInitPipeline(device* dev, pipeline_layout layout, uint32_t count, const pipeline_subobject* subobjects,
                    pipeline p) {
  bool material = false;
  uint16_t extra_flags = kPipeNone;
  for (uint32_t i = 0; i < count; ++i) {
    if (subobjects[i].type != pipeline_subobject_type::vertex_shader) continue;
    const auto* vs = static_cast<const shader_desc*>(subobjects[i].data);
    std::string name = MaterialName(vs);
    if (name.empty()) break;
    material = true;
    const bool is_tree = IsTreeMaterial(name);
    const uint32_t name_hash = static_cast<uint32_t>(std::hash<std::string>()(name));
    if (IsWindMaterial(name) || IsSkinMaterial(name)) RememberWindPipeline(dev, layout, count, subobjects, p, vs, name);
    std::unique_lock lock(g_material_mutex);
    g_material_vs[p.handle] = {std::move(name), layout, false, false, is_tree, name_hash};
    break;
  }
  if (!material) {
    // The pixel (or compute) shader's name from its debug path (...\<name>.ppo.pdb, .cpo.pdb), for the corrections
    // after the TAA and the pass log.
    for (uint32_t i = 0; i < count; ++i) {
      const bool compute = subobjects[i].type == pipeline_subobject_type::compute_shader;
      if (subobjects[i].type != pipeline_subobject_type::pixel_shader && !compute) continue;
      const auto* ps = static_cast<const shader_desc*>(subobjects[i].data);
      if (ps == nullptr || ps->code == nullptr) break;
      const std::string_view code(static_cast<const char*>(ps->code), ps->code_size);
      const size_t end = code.find(compute ? ".cpo.pdb" : ".ppo.pdb");
      if (end == std::string_view::npos) break;
      const size_t start = code.find_last_of("\\/", end);
      if (start == std::string_view::npos) break;
      const std::string_view shader_name = code.substr(start + 1, end - start - 1);
      if (compute) {
        if (shader_name.find("_Animation") != std::string_view::npos) {
          extra_flags |= kPipeAnim;
          if (shader_name.find("_Skin") != std::string_view::npos) extra_flags |= kPipeAnimSkin;
        } else if (shader_name.rfind("GXRtPost_", 0) == 0) {
          extra_flags |= kPipeRtPost;
          if (shader_name == "GXRtPost_DenoiseATrousFilter") extra_flags |= kPipeRtAtrous;
          else if (shader_name == "GXRtPost_VarianceGuidedShadow") extra_flags |= kPipeRtVarShadow;
        }
      }
      std::unique_lock lock(g_name_mutex);
      g_pipeline_names[p.handle] = std::string(shader_name);
      break;
    }
  }
  const Pass pass = Classify(count, subobjects);
  if (pass == Pass::kOther && extra_flags == kPipeNone) return;
  std::unique_lock lock(g_pipeline_mutex);
  PipelineMeta& meta = g_pipelines[p.handle];
  meta.pass = pass;
  meta.flags |= extra_flags;
}

void OnDestroyPipeline(device*, pipeline p) {
  {
    std::unique_lock lock(g_material_mutex);
    g_material_vs.erase(p.handle);
  }
  {
    std::unique_lock lock(g_name_mutex);
    g_pipeline_names.erase(p.handle);
  }
  {
    std::lock_guard lock(g_wind_mutex);
    if (g_wind_sources.erase(p.handle) != 0) {
      g_wind.RemovePipeline(p.handle);
      g_wind_port.RemovePipeline(p.handle);
    }
  }
  {
    std::unique_lock lock(g_stencil_writers_mutex);
    g_stencil_writers.erase(p.handle);
  }
  {
    std::unique_lock lock(g_particle_slots_mutex);
    g_particle_slots.erase(p.handle);
  }
  std::unique_lock lock(g_pipeline_mutex);
  g_pipelines.erase(p.handle);
}

void OnBindIndexBuffer(command_list* cmd_list, resource buffer, uint64_t offset, uint32_t) {
  if (!g_config.npc_motion) return;
  auto* const data = cmd_list->get_private_data<CmdData>();
  if (data == nullptr) return;
  data->index_va =
      buffer != 0 ? reinterpret_cast<ID3D12Resource*>(buffer.handle)->GetGPUVirtualAddress() + offset : 0;
}

void OnBindPipeline(command_list* cmd_list, pipeline_stage, pipeline p) {
  auto* const data = cmd_list->get_private_data<CmdData>();
  if (data == nullptr || data->current == p) return;
  data->current = p;
  std::shared_lock lock(g_pipeline_mutex);
  const auto it = g_pipelines.find(p.handle);
  if (it == g_pipelines.end()) {
    data->pass = Pass::kOther;
    data->pipe_flags = kPipeNone;
  } else {
    data->pass = it->second.pass;
    data->pipe_flags = it->second.flags;
    if (data->pass == Pass::kBlendUi) data->has_ui = true;
  }
}

// Logs the scene's render size whenever it changes (dynamic resolution experiments).
void LogSceneResolution(command_list* cmd_list, const SceneParams& scene) {
  static float last_percentage = -1;
  static float last_width = -1, last_height = -1;
  auto* const state = cmd_list->get_private_data<state_tracking>();
  const float vp_w = state != nullptr && !state->viewports.empty() ? state->viewports[0].width : 0;
  const float vp_h = state != nullptr && !state->viewports.empty() ? state->viewports[0].height : 0;
  if (scene.screen_percentage == last_percentage && vp_w == last_width && vp_h == last_height) return;
  last_percentage = scene.screen_percentage;
  last_width = vp_w;
  last_height = vp_h;
  char text[160];
  std::snprintf(text, sizeof(text), "Scene: screen percentage %.3f, geometry viewport %.0fx%.0f, screen size %.0fx%.0f",
                scene.screen_percentage, vp_w, vp_h, scene.width, scene.height);
  Log(reshade::log::level::info, text);
}

// cbPerFrame (vertex shader b9): FC_GlobalTime at byte 432, FC_GlobalDt at byte 440.
bool ReadFrameTime(command_list* cmd_list, float* time, float* dt) {
  device* const dev = cmd_list->get_device();
  auto* const state = cmd_list->get_private_data<state_tracking>();
  auto* const descriptors = dev->get_private_data<erdlss::Descriptors>();
  if (state == nullptr || descriptors == nullptr) return false;
  const auto it = state->descriptor_tables.find(shader_stage::all_graphics);
  if (it == state->descriptor_tables.end()) return false;
  descriptor_heap heap = {0};
  uint32_t offset = 0;
  if (!descriptors->Find(dev, it->second.first, it->second.second, shader_stage::vertex, RegisterKind::kConstantBuffer,
                         9, 0, &heap, &offset))
    return false;
  const buffer_range range = descriptors->Buffer(heap, offset);
  if (range.buffer == 0 || range.size < 448) return false;
  void* mapped = nullptr;
  if (!dev->map_buffer_region(range.buffer, range.offset + 432, 12, map_access::read_only, &mapped)) return false;
  const float* const f = static_cast<const float*>(mapped);
  *time = f[0];
  *dt = f[2];
  dev->unmap_buffer_region(range.buffer);
  return true;
}

void CountMaterialDraw(command_list* cmd_list, const CmdData& data, uint32_t index_count, uint32_t instance_count) {
  MaterialVs vs;
  {
    std::shared_lock lock(g_material_mutex);
    const auto it = g_material_vs.find(data.current.handle);
    if (it == g_material_vs.end()) return;
    vs = it->second;
  }
  auto* const state = cmd_list->get_private_data<state_tracking>();
  const size_t targets = state != nullptr ? state->render_targets.size() : 0;
  const bool gbuffer = targets == 5;
  const char* const pass = gbuffer ? "gbuf " : targets == 0 ? "depth" : "other";
  const uint64_t frame = g_frame.load();
  bool want_time;
  {
    std::lock_guard lock(g_stats_mutex);
    if (g_stats_remaining.load() <= 0) return;
    MaterialStat& stat = g_stats[std::string(pass) + " " + vs.name];
    ++stat.draws;
    stat.vertices += static_cast<uint64_t>(index_count) * instance_count;
    stat.reads_time = vs.reads_time;
    stat.reads_forces = vs.reads_forces;
    stat.layout = vs.layout;
    want_time = gbuffer && vs.reads_time && (g_time_samples.empty() || g_time_samples.back().frame != frame);
  }
  float time = 0, dt = 0;
  if (!want_time || !ReadFrameTime(cmd_list, &time, &dt)) return;
  std::lock_guard lock(g_stats_mutex);
  if (g_time_samples.empty() || g_time_samples.back().frame != frame) g_time_samples.push_back({frame, time, dt});
}

// Writes shots/vegstats.txt: per pass and material shader the draws and vertices per frame, the root parameters of
// the wind-animated G-buffer shaders, and FC_GlobalTime/FC_GlobalDt per frame.
std::string WriteMaterialStats(int frames) {
  std::lock_guard lock(g_stats_mutex);
  const fs::path dir = g_addon_dir / L"shots";
  std::error_code ec;
  fs::create_directories(dir, ec);
  std::ofstream out(dir / L"vegstats.txt");
  out << "frames " << frames << "\n\npass  draws/frame  vertices/frame  time forces  shader\n";
  std::vector<std::pair<uint64_t, std::string>> order;
  for (const auto& [key, stat] : g_stats) order.push_back({stat.vertices, key});
  std::sort(order.rbegin(), order.rend());
  char line[256];
  for (const auto& [vertices, key] : order) {
    const MaterialStat& stat = g_stats[key];
    std::snprintf(line, sizeof(line), "%s %9.1f %14.0f  %-4s %-6s %s\n", key.substr(0, 5).c_str(),
                  static_cast<double>(stat.draws) / frames, static_cast<double>(stat.vertices) / frames,
                  stat.reads_time ? "yes" : "-", stat.reads_forces ? "yes" : "-", key.substr(6).c_str());
    out << line;
  }
  auto* const descriptors = g_device != nullptr ? g_device->get_private_data<erdlss::Descriptors>() : nullptr;
  std::vector<uint64_t> described;
  for (const auto& [key, stat] : g_stats) {
    if (key.rfind("gbuf", 0) != 0 || !stat.reads_time || descriptors == nullptr) continue;
    if (std::find(described.begin(), described.end(), stat.layout.handle) != described.end()) continue;
    described.push_back(stat.layout.handle);
    out << "\nroot parameters of " << key.substr(6) << ":\n" << descriptors->Describe(stat.layout);
  }
  out << "\nframe  FC_GlobalTime  FC_GlobalDt  time step\n";
  for (size_t i = 0; i < g_time_samples.size(); ++i) {
    const TimeSample& t = g_time_samples[i];
    std::snprintf(line, sizeof(line), "%llu %12.5f %10.6f %10.6f\n", static_cast<unsigned long long>(t.frame), t.time,
                  t.dt, i == 0 ? 0.0 : static_cast<double>(t.time - g_time_samples[i - 1].time));
    out << line;
  }
  g_stats.clear();
  g_time_samples.clear();
  return "wrote shots/vegstats.txt (" + std::to_string(order.size()) + " shader/pass entries)";
}

// Streams the previous and current positions of an animated vegetation draw in the main camera's G-buffer pass.
// Puts back the compute root signature and descriptor tables the game had bound, after an add-on compute pass.
void RestoreCompute(command_list* cmd_list) {
  auto* const state = cmd_list->get_private_data<state_tracking>();
  auto* const native = reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native());
  if (state == nullptr) return;
  for (const auto& [stages, entry] : state->descriptor_tables) {
    if ((stages & shader_stage::all_compute) == 0 || entry.first == 0) continue;
    native->SetComputeRootSignature(reinterpret_cast<ID3D12RootSignature*>(entry.first.handle));
    for (uint32_t i = 0; i < entry.second.size(); ++i)
      if (entry.second[i] != 0) cmd_list->bind_descriptor_tables(stages, entry.first, i, 1, &entry.second[i]);
  }
}

// GPU addresses and sizes (bytes) of the views bound to four registers at the current draw (constant buffers and
// buffer SRVs; constant buffers at most 64 KB).
struct InputSource {
  shader_stage stage;
  RegisterKind kind;
  uint32_t reg;
};
bool FindInputs(device* dev, pipeline_layout layout, const std::vector<descriptor_table>& tables,
                const InputSource (&sources)[4], D3D12_GPU_VIRTUAL_ADDRESS (&va)[4], uint64_t (&sizes)[4]) {
  auto* const descriptors = dev->get_private_data<erdlss::Descriptors>();
  if (descriptors == nullptr) return false;
  for (int i = 0; i < 4; ++i) {
    descriptor_heap heap = {0};
    uint32_t offset = 0;
    if (!descriptors->Find(dev, layout, tables, sources[i].stage, sources[i].kind, sources[i].reg, 0, &heap, &offset))
      return false;
    if (sources[i].kind == RegisterKind::kConstantBuffer) {
      const buffer_range range = descriptors->Buffer(heap, offset);
      if (range.buffer == 0) return false;
      va[i] = reinterpret_cast<ID3D12Resource*>(range.buffer.handle)->GetGPUVirtualAddress() + range.offset;
      sizes[i] = std::min<uint64_t>(range.size, 65536);
    } else {
      const resource_view view = descriptors->View(heap, offset);
      const resource buffer = view != 0 ? dev->get_resource_from_view(view) : resource{0};
      // A texture left in the slot has no GPU address to read through a root view.
      if (buffer == 0 || dev->get_resource_desc(buffer).type != resource_type::buffer) return false;
      const resource_view_desc desc = dev->get_resource_view_desc(view);
      const uint64_t total = dev->get_resource_desc(buffer).buffer.size;
      if (desc.buffer.offset >= total) return false;
      va[i] = reinterpret_cast<ID3D12Resource*>(buffer.handle)->GetGPUVirtualAddress() + desc.buffer.offset;
      sizes[i] = std::min(desc.buffer.size, total - desc.buffer.offset);
    }
  }
  return true;
}

// GPU addresses of a SpeedTree draw's wind inputs: cbSpeedTreeWind (vertex b13), cbInstanceData (pixel b4),
// cbInstanceIdxParam (vertex b10) and g_InstanceIndexBuffer (vertex t25), with the sizes of their views.
struct TreeInputs {
  D3D12_GPU_VIRTUAL_ADDRESS wind = 0, instances = 0, idx_param = 0, index_buffer = 0;
  uint32_t wind_size = 0, instances_size = 0;
  uint64_t index_size = 0;
};
bool FindTreeInputs(device* dev, pipeline_layout layout, const std::vector<descriptor_table>& tables,
                    TreeInputs* out) {
  static const InputSource kSources[4] = {{shader_stage::vertex, RegisterKind::kConstantBuffer, 13},
                                          {shader_stage::pixel, RegisterKind::kConstantBuffer, 4},
                                          {shader_stage::vertex, RegisterKind::kConstantBuffer, 10},
                                          {shader_stage::vertex, RegisterKind::kShaderResource, 25}};
  D3D12_GPU_VIRTUAL_ADDRESS va[4] = {};
  uint64_t sizes[4] = {};
  if (!FindInputs(dev, layout, tables, kSources, va, sizes)) return false;
  out->wind_size = static_cast<uint32_t>(sizes[0]);
  out->instances_size = static_cast<uint32_t>(sizes[1]);
  out->index_size = sizes[3];
  out->wind = va[0];
  out->instances = va[1];
  out->idx_param = va[2];
  out->index_buffer = va[3];
  return true;
}

// GPU addresses of a skinned draw's bone inputs: cbObjMatrix (vertex b5, and its size), cbInstanceData (vertex b4),
// cbInstanceIdxParam (vertex b10) and g_InstanceIndexBuffer (vertex t25).
struct SkinInputs {
  D3D12_GPU_VIRTUAL_ADDRESS bones = 0, instances = 0, idx_param = 0, index_buffer = 0;
  uint32_t bones_size = 0, instances_size = 0;
  uint64_t index_size = 0;
};
bool FindSkinInputs(device* dev, pipeline_layout layout, const std::vector<descriptor_table>& tables,
                    SkinInputs* out) {
  static const InputSource kSources[4] = {{shader_stage::vertex, RegisterKind::kConstantBuffer, 5},
                                          {shader_stage::vertex, RegisterKind::kConstantBuffer, 4},
                                          {shader_stage::vertex, RegisterKind::kConstantBuffer, 10},
                                          {shader_stage::vertex, RegisterKind::kShaderResource, 25}};
  D3D12_GPU_VIRTUAL_ADDRESS va[4] = {};
  uint64_t sizes[4] = {};
  if (!FindInputs(dev, layout, tables, kSources, va, sizes)) return false;
  out->bones_size = static_cast<uint32_t>(sizes[0]);
  out->instances_size = static_cast<uint32_t>(sizes[1]);
  out->index_size = sizes[3];
  out->bones = va[0];
  out->instances = va[1];
  out->idx_param = va[2];
  out->index_buffer = va[3];
  return true;
}

// The vertex stage's cbSpeedTreeWind (b13) of the current draw, if it has one.
D3D12_GPU_VIRTUAL_ADDRESS FindWind(device* dev, pipeline_layout layout, const std::vector<descriptor_table>& tables) {
  auto* const descriptors = dev->get_private_data<erdlss::Descriptors>();
  descriptor_heap heap = {0};
  uint32_t offset = 0;
  buffer_range range = {};
  if (descriptors == nullptr ||
      !descriptors->Find(dev, layout, tables, shader_stage::vertex, RegisterKind::kConstantBuffer, 13, 0, &heap,
                         &offset) ||
      (range = descriptors->Buffer(heap, offset)).buffer == 0)
    return 0;
  return reinterpret_cast<ID3D12Resource*>(range.buffer.handle)->GetGPUVirtualAddress() + range.offset;
}

// What both stream-output paths (vegetation and characters) need at a main-camera G-buffer draw (or a characters'
// forward prepass): its root layout and tables, the root signature of its pipeline's copies, and its cbSceneParam and
// cbPerFrame with the previous frame's copies (patched once per command list and pair of buffers).
struct StreamDraw {
  pipeline_layout layout = {0};
  const std::vector<descriptor_table>* tables = nullptr;
  ID3D12RootSignature* stream_rs = nullptr;
  D3D12_GPU_VIRTUAL_ADDRESS scene = 0, frame = 0, prev_scene = 0, prev_frame = 0;
  bool forward = false;  // a draw of the forward pass
};
bool PrepareStreamDraw(command_list* cmd_list, CmdData& data, const char* what, StreamDraw* out) {
  device* const dev = cmd_list->get_device();
  auto* const state = cmd_list->get_private_data<state_tracking>();
  auto* const descriptors = dev->get_private_data<erdlss::Descriptors>();
  if (state == nullptr || descriptors == nullptr) return false;
  // The main camera's G-buffer pass draws into five targets of the render width. Its forward pass draws into the lit
  // image (two targets, none for a depth-only prepass) with the main depth buffer, which other cameras do not use.
  out->forward = state->render_targets.size() != 5;
  if (out->forward) {
    const uint64_t main_depth = g_depth.load();
    if (main_depth == 0 || state->depth_stencil == 0 ||
        dev->get_resource_from_view(state->depth_stencil).handle != main_depth)
      return false;
  } else {
    const resource rt0 = dev->get_resource_from_view(state->render_targets[0]);
    const uint32_t width = g_render_width.load();
    if (rt0 == 0 || (width != 0 && dev->get_resource_desc(rt0).texture.width != width)) return false;
  }
  const auto it = state->descriptor_tables.find(shader_stage::all_graphics);
  if (it == state->descriptor_tables.end() || it->second.second.size() < 7) return false;
  out->stream_rs = g_wind.root_signature(data.current.handle);
  if (out->stream_rs == nullptr) return false;
  out->layout = it->second.first;
  out->tables = &it->second.second;

  // cbSceneParam (b8) and cbPerFrame (b9) of this draw.
  D3D12_GPU_VIRTUAL_ADDRESS va[2];
  for (uint32_t i = 0; i < 2; ++i) {
    descriptor_heap heap = {0};
    uint32_t offset = 0;
    buffer_range range = {};
    if (!descriptors->Find(dev, out->layout, *out->tables, shader_stage::vertex, RegisterKind::kConstantBuffer, 8 + i,
                           0, &heap, &offset) ||
        (range = descriptors->Buffer(heap, offset)).buffer == 0 || range.size < (i == 0 ? 2016u : 448u)) {
      std::lock_guard lock(g_wind_mutex);
      SetWindError(std::string("no usable ") + (i == 0 ? "cbSceneParam" : "cbPerFrame") + " at a " + what + " draw");
      return false;
    }
    va[i] = reinterpret_cast<ID3D12Resource*>(range.buffer.handle)->GetGPUVirtualAddress() + range.offset;
  }
  if (data.wind_scene != va[0] || data.wind_frame != va[1] || data.wind_prev == 0) {
    data.wind_prev = g_wind.RecordPrevious(reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native()),
                                           va[0], va[1]);
    data.wind_scene = va[0];
    data.wind_frame = va[1];
    RestoreCompute(cmd_list);  // the patch replaced the compute root signature and its arguments
    cmd_list->bind_pipeline(pipeline_stage::all, data.current);  // restore graphics PSO in case caller aborts
  }
  out->scene = va[0];
  out->frame = va[1];
  out->prev_scene = data.wind_prev;
  out->prev_frame = data.wind_prev + erdlss::WindMotion::kPrevFrameOffset;
  return true;
}

// Records the previous-pose pass and the draw with its stream-output copies. Returns true when the game's draw was
// recorded here, so the caller skips the original.
bool RecordStreamDraw(command_list* cmd_list, CmdData& data, const StreamDraw& draw, D3D12_GPU_VIRTUAL_ADDRESS wind,
                      D3D12_GPU_VIRTUAL_ADDRESS prev_wind, D3D12_GPU_VIRTUAL_ADDRESS bones,
                      D3D12_GPU_VIRTUAL_ADDRESS prev_bones, uint32_t index_count, uint32_t instance_count,
                      uint32_t first_index, int32_t vertex_offset, uint32_t first_instance) {
  auto* const native = reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native());
  // The copies' root signature has the game's parameters at the same indices (b8/b9/b13, for characters b5, come as
  // root CBVs on top). Snapshot tables into a small stack buffer because bind_descriptor_tables updates ReShade's
  // root signature state and translates opaque D3D12 handles.
  descriptor_table inline_tables[16];
  std::vector<descriptor_table> overflow_tables;
  const descriptor_table* tables = inline_tables;
  const size_t table_count = draw.tables->size();
  if (table_count <= 16) {
    std::memcpy(inline_tables, draw.tables->data(), table_count * sizeof(descriptor_table));
  } else {
    overflow_tables = *draw.tables;
    tables = overflow_tables.data();
  }
  const pipeline_layout stream_layout = {reinterpret_cast<uint64_t>(draw.stream_rs)};
  BindDescriptorTablesBatched(cmd_list, shader_stage::all_graphics, stream_layout, tables, table_count);
  if (!data.wind_streams_bound) {
    g_wind.BindStreams(native);
    data.wind_streams_bound = true;
  }
  const bool replaced = g_wind.RecordStreams(native, data.current.handle, draw.scene, draw.frame, draw.prev_scene,
                                             draw.prev_frame, wind, prev_wind, index_count, instance_count,
                                             first_index, vertex_offset, first_instance, bones, prev_bones);
  // Changing the root signature dropped every root argument; put the game's back, then its pipeline.
  BindDescriptorTablesBatched(cmd_list, shader_stage::all_graphics, draw.layout, tables, table_count);
  cmd_list->bind_pipeline(pipeline_stage::all, data.current);
  return replaced;
}

// Returns true when the game's draw was recorded here (with the stream-output copy of its pipeline), so the caller
// skips the original.
bool StreamWindDraw(command_list* cmd_list, CmdData& data, uint32_t index_count, uint32_t instance_count,
                    uint32_t first_index, int32_t vertex_offset, uint32_t first_instance) {
  StreamDraw draw;
  if (!PrepareStreamDraw(cmd_list, data, "vegetation", &draw)) return false;
  device* const dev = cmd_list->get_device();
  auto* const native = reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native());

  // SpeedTree: a copy of the draw's wind with every tree's wind from the previous frame, for the previous pose.
  bool is_tree = false;
  uint32_t name_hash = 0;
  {
    std::shared_lock lock(g_material_mutex);
    const auto material = g_material_vs.find(data.current.handle);
    if (material != g_material_vs.end()) {
      is_tree = material->second.is_tree;
      name_hash = material->second.name_hash;
    }
  }
  D3D12_GPU_VIRTUAL_ADDRESS wind = 0, prev_wind = 0;
  TreeInputs tree;
  if (is_tree && FindTreeInputs(dev, draw.layout, *draw.tables, &tree)) {
    wind = tree.wind;
    prev_wind = tree.wind;  // without a patch: no wind motion, but the camera's
    erdlss::WindMotion::TreeJob job;
    if (g_wind.PrepareTreeJob(tree.wind, tree.wind_size, tree.instances, tree.instances_size, tree.idx_param,
                              tree.index_buffer, tree.index_size, instance_count, name_hash, &job)) {
      prev_wind = job.copy;
      if (data.tree_batch < 0) {
        const int mode = g_tree_mode.load();
        data.tree_batch = mode == 3 ? static_cast<int>(g_frame.load() & 1) : mode;
      }
      if (data.tree_batch != 0) {
        data.tree_jobs.push_back(job);  // runs when the list is executed (OnExecuteCommandList)
        ++g_tree_jobs_before;
        if (data.tree_batch == 2) {  // development: whether the copy is still right at the draw
          g_wind.RecordTreeWind(native, job, !data.tree_wind_patched, true);
          data.tree_wind_patched = true;
          RestoreCompute(cmd_list);
        }
      } else {
        g_wind.RecordTreeWind(native, job, !data.tree_wind_patched);
        data.tree_wind_patched = true;
        RestoreCompute(cmd_list);
        ++g_tree_jobs_inline;
      }
    }
  } else {
    // Other shaders may still read b13, which the copies take out of the table.
    wind = FindWind(dev, draw.layout, *draw.tables);
  }
  return RecordStreamDraw(cmd_list, data, draw, wind, prev_wind, 0, 0, index_count, instance_count, first_index,
                          vertex_offset, first_instance);
}

// The game draws velocity for these mesh parts itself (the player's), seen at its velocity pass.
void NoteVelocityPart(uint32_t part) {
  const uint64_t frame = g_frame.load();
  {
    std::shared_lock lock(g_velocity_mutex);
    const auto it = g_velocity_parts.find(part);
    if (it != g_velocity_parts.end() && it->second == frame) return;
  }
  std::unique_lock lock(g_velocity_mutex);
  if (g_velocity_parts.size() > 4096)
    std::erase_if(g_velocity_parts, [frame](const auto& entry) { return entry.second + 120 < frame; });
  g_velocity_parts[part] = frame;
}

// True when the game drew velocity for `part` in one of the last frames (its velocity pass comes after the G-buffer,
// so this frame's is not known yet).
bool GameDrawsVelocity(uint32_t part) {
  std::shared_lock lock(g_velocity_mutex);
  const auto it = g_velocity_parts.find(part);
  return it != g_velocity_parts.end() && it->second + 2 >= g_frame.load();
}

// The object class a skinned draw writes into the stencil's top two bits, which the TAA's stencil copy turns into its
// classes ("Stencil classes" in docs/recon.md). G-buffer references: 0x50 for the player (0x58 for skin), 0x90 for the
// other characters (0xB8 for fur), 0x10 for skinned map objects (tools/rdc_stencilref.py); the player's forward
// prepasses write 0x44 (hair) and 0x28 (body hair, class 0). -1 when the pipeline writes no class (the reference value
// is then left over from another draw).
int StencilClass(command_list* cmd_list, pipeline pipe, std::string* material) {
  auto* const state = cmd_list->get_private_data<state_tracking>();
  if (state == nullptr) return -1;
  std::shared_lock lock(g_stencil_writers_mutex);
  const auto it = g_stencil_writers.find(pipe.handle);
  if (it == g_stencil_writers.end()) return -1;
  *material = it->second;
  return static_cast<int>((state->front_stencil_reference_value >> 6) & 3);
}

// An enemy's or animal's G-buffer or forward-pass draw: its previous pose from last frame's bones (skin_motion.hpp)
// and camera. Returns true when the game's draw was recorded here, so the caller skips the original (never for the
// forward pass, whose draws only stream their positions).
bool StreamSkinDraw(command_list* cmd_list, CmdData& data, uint32_t index_count, uint32_t instance_count,
                    uint32_t first_index, int32_t vertex_offset, uint32_t first_instance) {
  ++g_npc_counts.seen;
  if (data.index_va == 0) {
    ++g_npc_counts.inputs;
    return false;
  }
  const uint32_t part = PartKey(data.index_va, first_index, index_count);
  // Only the player's parts keep the game's velocity. A part can have the game's velocity draws without being the
  // player's: a creature's while the game's motion blur is on, and a human NPC's mesh shared with the player's
  // equipment or body (the same index buffer). Those drawn with the other characters' class in the stencil are drawn
  // here.
  bool not_player = false;
  if (GameDrawsVelocity(part)) {
    std::string material;
    if (StencilClass(cmd_list, data.current, &material) != 2) {
      ++g_npc_counts.velocity;
      return false;
    }
    not_player = true;
    static std::mutex logged_mutex;
    static std::vector<std::string> logged;
    std::lock_guard lock(logged_mutex);
    if (logged.size() < 32 && std::find(logged.begin(), logged.end(), material) == logged.end()) {
      logged.push_back(material);
      Log(reshade::log::level::info, "NPC motion: " + material +
                                         " has velocity draws of the game's but another character's stencil class: "
                                         "drawn here");
    }
  }
  StreamDraw draw;
  if (!PrepareStreamDraw(cmd_list, data, "character", &draw)) {
    ++g_npc_counts.prepare;  // includes draws of other cameras (shadows, reflections)
    return false;
  }
  device* const dev = cmd_list->get_device();
  SkinInputs skin;
  if (!FindSkinInputs(dev, draw.layout, *draw.tables, &skin)) {
    ++g_npc_counts.inputs;
    return false;
  }
  // Development stages (remote "npcstage"): 1 streams both poses with the current bones (no patch), 2 also runs
  // the patch but still streams the current bones, 3 uses the patched bones.
  const int stage = g_npc_stage.load();
  D3D12_GPU_VIRTUAL_ADDRESS prev_bones = skin.bones;
  if (stage >= 2) {
    erdlss::SkinMotion::Job job;
    if (data.skin_scope == 0) data.skin_scope = g_skin.BeginList();
    if (!g_skin.PrepareJob(skin.bones, skin.bones_size, skin.instances, skin.instances_size, skin.idx_param,
                           skin.index_buffer, skin.index_size, instance_count, part, g_frame.load(), data.skin_scope,
                           &job)) {
      ++g_npc_counts.patch;
      return false;
    }
    data.skin_jobs.push_back(job);  // runs when the list is executed (OnExecuteCommandList)
    if (stage >= 3) prev_bones = job.prev;
  }
  ++g_npc_counts.streamed;
  if (not_player) ++g_npc_counts.not_player;
  if (draw.forward) ++g_npc_counts.forward;
  const bool replaced = RecordStreamDraw(cmd_list, data, draw, FindWind(dev, draw.layout, *draw.tables), 0, skin.bones,
                                         prev_bones, index_count, instance_count, first_index, vertex_offset,
                                         first_instance);
  if (replaced) ++g_npc_counts.replaced;
  return replaced;
}

// Development: the draw counts per frame since the last call, and the skinned pipelines without stream copies.
std::string NpcDrawStats() {
  static uint64_t last_frame = 0, last[9] = {};
  const uint64_t frame = g_frame.load();
  const uint64_t now[9] = {g_npc_counts.seen.load(),  g_npc_counts.velocity.load(), g_npc_counts.prepare.load(),
                           g_npc_counts.inputs.load(), g_npc_counts.patch.load(),  g_npc_counts.streamed.load(),
                           g_npc_counts.replaced.load(), g_npc_counts.not_player.load(), g_npc_counts.forward.load()};
  const double frames = static_cast<double>(std::max<uint64_t>(1, frame - last_frame));
  double d[9];
  for (int i = 0; i < 9; ++i) d[i] = (now[i] - last[i]) / frames;
  size_t without = 0;
  {
    std::lock_guard lock(g_wind_mutex);
    for (const auto& [pipeline, source] : g_wind_sources)
      if (IsSkinMaterial(source.name) && !ForwardWithoutDepth(source) && !g_wind.IsWindPipeline(pipeline)) ++without;
  }
  char text[448];
  std::snprintf(text, sizeof(text),
                "skinned draws per frame: %.1f seen, %.1f the game's (velocity), %.1f other cameras or no copy, %.1f "
                "without inputs, %.1f patch refused, %.1f streamed (%.1f replaced; %.1f with velocity draws of the "
                "game's but not the player's; %.1f of the forward pass); %zu skinned pipelines without copies",
                d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7], d[8], without);
  last_frame = frame;
  std::copy(now, now + 9, last);
  return text;
}

// Draws an animated grass-family draw of the main camera's G-buffer pass and then its motion with the ported shader.
// Returns true when it did (the caller skips the original draw).
bool PortWindDraw(command_list* cmd_list, const CmdData& data, uint32_t index_count, uint32_t instance_count,
                  uint32_t first_index, int32_t vertex_offset, uint32_t first_instance) {
  device* const dev = cmd_list->get_device();
  auto* const state = cmd_list->get_private_data<state_tracking>();
  if (state == nullptr || state->render_targets.size() != 5 || state->depth_stencil == 0) return false;
  const resource rt0 = dev->get_resource_from_view(state->render_targets[0]);
  if (rt0 == 0) return false;
  const resource_desc rd = dev->get_resource_desc(rt0);
  if (rd.texture.width != g_wind_port.width() || rd.texture.height != g_wind_port.height()) return false;
  const D3D12_CPU_DESCRIPTOR_HANDLE dsv = {static_cast<SIZE_T>(state->depth_stencil.handle)};
  const auto drawn = g_wind_port.RecordDraw(reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native()),
                                            data.current.handle, dsv, index_count, instance_count, first_index,
                                            vertex_offset, first_instance);
  if (drawn == erdlss::WindPort::Drawn::kNo) return false;
  if (drawn == erdlss::WindPort::Drawn::kGameOnly) return true;
  cmd_list->bind_render_targets_and_depth_stencil(static_cast<uint32_t>(state->render_targets.size()),
                                                  state->render_targets.data(), state->depth_stencil);
  cmd_list->bind_pipeline(pipeline_stage::all, data.current);
  return true;
}

// Draws a Grass2 or Vesitation depth prepass with its replacement pipeline, which also writes the batch's motion.
// Returns true when it did (the caller skips the original draw).
bool ReplaceWindDraw(command_list* cmd_list, const CmdData& data, uint32_t index_count, uint32_t instance_count,
                     uint32_t first_index, int32_t vertex_offset, uint32_t first_instance) {
  device* const dev = cmd_list->get_device();
  auto* const state = cmd_list->get_private_data<state_tracking>();
  auto* const descriptors = dev->get_private_data<erdlss::Descriptors>();
  if (state == nullptr || descriptors == nullptr || state->render_targets.size() != 5 || state->depth_stencil == 0)
    return false;
  const resource rt0 = dev->get_resource_from_view(state->render_targets[0]);
  if (rt0 == 0) return false;
  const resource_desc rd = dev->get_resource_desc(rt0);
  if (rd.texture.width != g_wind_port.width() || rd.texture.height != g_wind_port.height()) return false;
  const auto it = state->descriptor_tables.find(shader_stage::all_graphics);
  if (it == state->descriptor_tables.end() || it->second.first == 0) return false;
  ID3D12RootSignature* const root = g_wind_port.replacement_root(data.current.handle);
  if (root == nullptr) return false;
  const pipeline_layout layout = it->second.first;
  const std::vector<descriptor_table>& tables = it->second.second;

  // The vertex stage's cbPerFrame (b9) and g_forceParam (t26), which the replacement gets as root descriptors.
  descriptor_heap heap = {0};
  uint32_t offset = 0;
  buffer_range frame = {};
  if (!descriptors->Find(dev, layout, tables, shader_stage::vertex, RegisterKind::kConstantBuffer, 9, 0, &heap,
                         &offset) ||
      (frame = descriptors->Buffer(heap, offset)).buffer == 0 || frame.size < 448) {
    std::lock_guard lock(g_wind_mutex);
    SetWindError("no usable cbPerFrame at a grass prepass");
    return false;
  }
  resource_view forces = {0};
  if (!descriptors->Find(dev, layout, tables, shader_stage::vertex, RegisterKind::kShaderResource, 26, 0, &heap,
                         &offset) ||
      (forces = descriptors->View(heap, offset)) == 0) {
    std::lock_guard lock(g_wind_mutex);
    SetWindError("no usable g_forceParam at a grass prepass");
    return false;
  }
  const resource forces_buffer = dev->get_resource_from_view(forces);
  const resource_view_desc forces_view = dev->get_resource_view_desc(forces);
  if (forces_buffer == 0 || forces_view.type != resource_view_type::buffer) {
    std::lock_guard lock(g_wind_mutex);
    SetWindError("g_forceParam at a grass prepass is not a buffer view");
    return false;
  }
  const D3D12_GPU_VIRTUAL_ADDRESS frame_va =
      reinterpret_cast<ID3D12Resource*>(frame.buffer.handle)->GetGPUVirtualAddress() + frame.offset;
  const D3D12_GPU_VIRTUAL_ADDRESS forces_va =
      reinterpret_cast<ID3D12Resource*>(forces_buffer.handle)->GetGPUVirtualAddress() + forces_view.buffer.offset;

  // The replacement's root signature has the game's parameters at the same indices.
  descriptor_table inline_tables[16];
  std::vector<descriptor_table> overflow_tables;
  const descriptor_table* table_ptr = inline_tables;
  const size_t table_count = tables.size();
  if (table_count <= 16) {
    std::memcpy(inline_tables, tables.data(), table_count * sizeof(descriptor_table));
  } else {
    overflow_tables = tables;
    table_ptr = overflow_tables.data();
  }
  auto* const native = reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native());
  const pipeline_layout replacement_layout = {reinterpret_cast<uint64_t>(root)};
  BindDescriptorTablesBatched(cmd_list, shader_stage::all_graphics, replacement_layout, table_ptr, table_count);
  const D3D12_CPU_DESCRIPTOR_HANDLE dsv = {static_cast<SIZE_T>(state->depth_stencil.handle)};
  const bool drawn = g_wind_port.RecordReplacedDraw(native, data.current.handle, frame_va, forces_va, dsv, index_count,
                                                    instance_count, first_index, vertex_offset, first_instance);
  // Changing the root signature dropped every root argument; put the game's back, then its targets and pipeline.
  BindDescriptorTablesBatched(cmd_list, shader_stage::all_graphics, layout, table_ptr, table_count);
  cmd_list->bind_render_targets_and_depth_stencil(static_cast<uint32_t>(state->render_targets.size()),
                                                  state->render_targets.data(), state->depth_stencil);
  cmd_list->bind_pipeline(pipeline_stage::all, data.current);
  return drawn;
}

// Puts the TAA draw's state back after the wind resolve or merge bound their own.
void RestoreTaaState(command_list* cmd_list, const CmdData& data) {
  auto* const state = cmd_list->get_private_data<state_tracking>();
  auto* const native = reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native());
  const auto it = state->descriptor_tables.find(shader_stage::all_graphics);
  if (it != state->descriptor_tables.end() && it->second.first != 0)
    native->SetGraphicsRootSignature(reinterpret_cast<ID3D12RootSignature*>(it->second.first.handle));
  RestoreState(cmd_list, data);
  cmd_list->bind_render_targets_and_depth_stencil(static_cast<uint32_t>(state->render_targets.size()),
                                                  state->render_targets.data(), state->depth_stencil);
  if (!state->viewports.empty())
    cmd_list->bind_viewports(0, static_cast<uint32_t>(state->viewports.size()), state->viewports.data());
  if (!state->scissor_rects.empty())
    cmd_list->bind_scissor_rects(0, static_cast<uint32_t>(state->scissor_rects.size()), state->scissor_rects.data());
  if (state->primitive_topology != primitive_topology::undefined) {
    const dynamic_state topology_state = dynamic_state::primitive_topology;
    const auto topology = static_cast<uint32_t>(state->primitive_topology);
    cmd_list->bind_pipeline_states(1, &topology_state, &topology);
  }
}

// Merges the ported pass's motion into the TAA's motion texture. Returns true if GPU state was modified.
bool MergeWind(command_list* cmd_list, const CmdData& data) {
  std::unique_lock resource_lock(g_resource_cache_mutex);
  device* const dev = cmd_list->get_device();
  if (cmd_list->get_private_data<state_tracking>() == nullptr) return false;
  const resource motion = BoundResource(cmd_list, shader_stage::pixel, 3);  // g_MoveTex
  const resource depth = data.depth != 0 ? data.depth : resource{g_depth.load()};
  if (motion == 0 || depth == 0) return false;
  const resource_desc md = dev->get_resource_desc(motion);
  if (md.texture.format != format::r16g16_float) return false;
  uint32_t width = md.texture.width, height = md.texture.height;
  if (data.scene_valid && data.scene.width >= 1.0f && data.scene.height >= 1.0f) {
    width = std::min(width, static_cast<uint32_t>(data.scene.width));
    height = std::min(height, static_cast<uint32_t>(data.scene.height));
  } else {
    std::lock_guard lock(g_scene_mutex);
    if (g_scene.width >= 1.0f && g_scene.height >= 1.0f) {
      width = std::min(width, static_cast<uint32_t>(g_scene.width));
      height = std::min(height, static_cast<uint32_t>(g_scene.height));
    }
  }
  bool ran = false;
  if (!g_wind_port.Merge(reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native()),
                         reinterpret_cast<ID3D12Resource*>(motion.handle),
                         reinterpret_cast<ID3D12Resource*>(depth.handle), width, height, &ran)) {
    resource_lock.unlock();
    std::lock_guard lock(g_wind_mutex);
    SetWindError("could not merge (depth format or size)");
    return false;
  }
  return ran;
}

// Writes the streamed vegetation's motion into the TAA's motion texture. Returns true if GPU state was modified.
bool ResolveWind(command_list* cmd_list, const CmdData& data) {
  std::unique_lock resource_lock(g_resource_cache_mutex);
  device* const dev = cmd_list->get_device();
  auto* const state = cmd_list->get_private_data<state_tracking>();
  if (state == nullptr) return false;
  const resource motion = BoundResource(cmd_list, shader_stage::pixel, 3);  // g_MoveTex
  const resource depth = data.depth != 0 ? data.depth : resource{g_depth.load()};
  if (motion == 0 || depth == 0) return false;
  const resource_desc md = dev->get_resource_desc(motion);
  if (md.texture.format != format::r16g16_float) return false;
  SceneParams scene;
  if (data.scene_valid) {
    scene = data.scene;
  } else {
    std::lock_guard lock(g_scene_mutex);
    scene = g_scene;
  }
  auto* const native = reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native());
  {  // the frame's tree patches by placement, for the TAA dump
    static uint64_t last_before = 0, last_inline = 0;
    const uint64_t before = g_tree_jobs_before.load(), inlined = g_tree_jobs_inline.load();
    g_tree_frame_before = before - last_before;
    g_tree_frame_inline = inlined - last_inline;
    last_before = before;
    last_inline = inlined;
  }
  bool dirty = g_wind.RecordFrameEnd(native);  // only runs when trees are active
  if (g_skin.ready()) {
    g_skin.RecordFrameEnd(native);
    dirty = true;
  }
  // Below full size the scene fills the top-left render-size part of the full-size motion and depth textures; the
  // streamed clip positions map onto that part, not the whole texture.
  uint32_t width = md.texture.width, height = md.texture.height;
  if (scene.width >= 1.0f && scene.height >= 1.0f) {
    width = std::min(width, static_cast<uint32_t>(scene.width));
    height = std::min(height, static_cast<uint32_t>(scene.height));
  }
  if ((g_config.wind_motion && (g_config.wind_mode == 0 || g_config.wind_trees)) || g_config.npc_motion) {
    bool ran = false;
    if (g_wind.Resolve(native, reinterpret_cast<ID3D12Resource*>(motion.handle),
                       reinterpret_cast<ID3D12Resource*>(depth.handle), width, height, scene.velocity_scale,
                       scene.velocity_bias, &ran)) {
      if (ran) {
        ++g_wind_resolves;
        dirty = true;
      }
    } else {
      resource_lock.unlock();
      std::lock_guard lock(g_wind_mutex);
      SetWindError("unexpected depth format at the TAA");
    }
  }
  return dirty;
}

std::atomic<bool> g_trees_pipelines_added{false};

// Creates the wind resources on first use (they take video memory) and builds the stream-output pipelines.
void StartWind(effect_runtime* runtime) {
  std::lock_guard lock(g_wind_mutex);
  if (g_device == nullptr) return;
  if (g_config.wind_mode == 1) {
    const uint32_t width = g_render_width.load(), height = g_render_height.load();
    if (width == 0 || height == 0) return;  // the TAA size is not known yet; try again next frame
    if (!g_wind_port.Init(reinterpret_cast<ID3D12Device*>(g_device->get_native()), width, height,
                          &g_shared_srv_ring)) {
      Log(reshade::log::level::error, "Wind motion vectors unavailable: " + g_wind_port.status());
      g_wind_port.Shutdown();
      g_wind_failed = true;
      return;
    }
    command_queue* const queue = runtime->get_command_queue();
    g_wind_port.RecordSetup(
        reinterpret_cast<ID3D12GraphicsCommandList*>(queue->get_immediate_command_list()->get_native()));
    queue->flush_immediate_command_list();
    queue->wait_idle();
    for (auto& [pipeline, source] : g_wind_sources) AddPortPipeline(pipeline, source);
    g_wind_port.MarkReady();
    g_port_ready = true;
    Log(reshade::log::level::info, "Wind motion vectors on (ported shader): " +
                                       std::to_string(g_wind_port.pipeline_count()) + " grass-family pipelines, " +
                                       std::to_string(g_wind_port.replacement_count()) + " prepass replacements.");
    return;
  }
  const uint32_t capacity = static_cast<uint32_t>(g_config.wind_capacity) * 1000000u;
  if (!g_wind.Init(reinterpret_cast<ID3D12Device*>(g_device->get_native()), capacity, true, &g_shared_srv_ring)) {
    Log(reshade::log::level::error, "Wind motion vectors unavailable: " + g_wind.status());
    g_wind.Shutdown();
    g_wind_failed = true;
    return;
  }
  command_queue* const queue = runtime->get_command_queue();
  g_wind.RecordSetup(reinterpret_cast<ID3D12GraphicsCommandList*>(queue->get_immediate_command_list()->get_native()));
  queue->flush_immediate_command_list();
  queue->wait_idle();
  for (auto& [pipeline, source] : g_wind_sources)
    if (WantsStreamCopies(source.name)) AddWindPipeline(pipeline, source);
  g_trees_pipelines_added = true;
  g_wind.MarkReady();
  g_wind_ready = true;
  Log(reshade::log::level::info, "Wind motion vectors on: " + std::to_string(g_wind.pipeline_count()) + " of " +
                                     std::to_string(g_wind_sources.size()) + " vegetation pipelines, room for " +
                                     std::to_string(capacity) + " vertices per frame.");
}

// Trees next to the ported grass path, and enemies and animals: the stream-output path for SpeedTree and skinned
// characters only, started the first time trees or NPC motion are on (so it takes no video memory while they are off).
void StartTrees(effect_runtime* runtime) {
  std::lock_guard lock(g_wind_mutex);
  if (g_device == nullptr) return;
  const uint32_t capacity = static_cast<uint32_t>(g_config.wind_tree_capacity) * 1000000u;
  const bool want_trees = g_config.wind_motion && g_config.wind_trees;
  if (!g_wind.Init(reinterpret_cast<ID3D12Device*>(g_device->get_native()), capacity, want_trees,
                   &g_shared_srv_ring)) {
    Log(reshade::log::level::error, "Tree motion vectors unavailable: " + g_wind.status());
    g_wind.Shutdown();
    g_trees_failed = true;
    return;
  }
  command_queue* const queue = runtime->get_command_queue();
  g_wind.RecordSetup(reinterpret_cast<ID3D12GraphicsCommandList*>(queue->get_immediate_command_list()->get_native()));
  queue->flush_immediate_command_list();
  queue->wait_idle();
  for (auto& [pipeline, source] : g_wind_sources)
    if (WantsStreamCopies(source.name)) AddWindPipeline(pipeline, source);
  if (want_trees) g_trees_pipelines_added = true;
  g_wind.MarkReady();
  g_wind_ready = true;
  Log(reshade::log::level::info, "Stream-output motion vectors on: " +
                                     std::to_string(g_wind.pipeline_count() - g_wind.skin_pipeline_count()) +
                                     " SpeedTree and " + std::to_string(g_wind.skin_pipeline_count()) +
                                     " character pipelines, room for " + std::to_string(capacity) +
                                     " vertices per frame.");
}

// NPC motion vectors on top of the stream-output path: the previous-pose tables and rings (about 64 MB).
void StartSkin() {
  std::lock_guard lock(g_wind_mutex);
  if (g_device == nullptr) return;
  if (!g_skin.Init(reinterpret_cast<ID3D12Device*>(g_device->get_native()))) {
    Log(reshade::log::level::error, "NPC motion vectors unavailable: " + g_skin.status());
    g_skin_failed = true;
    return;
  }
  // Characters' pipelines get their stream-output copies only while NPC motion is on.
  for (auto& [pipeline, source] : g_wind_sources)
    if (IsSkinMaterial(source.name) && !g_wind.IsWindPipeline(pipeline)) AddWindPipeline(pipeline, source);
  Log(reshade::log::level::info, "NPC motion vectors on: " + std::to_string(g_wind.skin_pipeline_count()) +
                                     " character pipelines.");
}

std::string PortStats() {
  static uint64_t last_frame = 0, last_draws = 0, last_merges = 0, last_replaced = 0;
  const uint64_t frame = g_frame.load(), draws = g_wind_port.draws(), merges = g_wind_port.merges();
  const uint64_t replaced = g_wind_port.replaced_draws();
  const double frames = static_cast<double>(std::max<uint64_t>(1, frame - last_frame));
  char text[256];
  std::snprintf(text, sizeof(text),
                "wind (ported): %zu pipelines (%zu prepass replacements, %s), %.0f velocity draws, %.0f replaced "
                "prepasses and %.2f merges per frame, %llu errors",
                g_wind_port.pipeline_count(), g_wind_port.replacement_count(), g_config.wind_prepass ? "on" : "off",
                (draws - last_draws) / frames, (replaced - last_replaced) / frames, (merges - last_merges) / frames,
                static_cast<unsigned long long>(g_wind_errors.load()));
  last_frame = frame;
  last_draws = draws;
  last_merges = merges;
  last_replaced = replaced;
  return text;
}

std::string TreeStats() {
  static uint64_t last_frame = 0, last_draws = 0, last_patches = 0, last_vertices = 0, last_ring = 0;
  static uint32_t last_counts[7] = {};
  static const char* const kModes[] = {"inline", "before their lists", "before their lists, checked", "alternating"};
  const uint64_t frame = g_frame.load(), draws = g_wind.streamed_draws(), patches = g_wind.tree_patches();
  const uint64_t vertices = g_wind.streamed_vertices(), ring = g_wind.tree_ring_bytes();
  const double frames = static_cast<double>(std::max<uint64_t>(1, frame - last_frame));
  char text[320];
  std::snprintf(text, sizeof(text), "; trees (%s): %zu pipelines, %.0f draws, %.0f wind patches (%s, %.2f MB of "
                "copies) and %.2f M vertices streamed per frame", g_config.wind_trees ? "on" : "off",
                g_wind.pipeline_count(), (draws - last_draws) / frames, (patches - last_patches) / frames,
                kModes[std::clamp(g_tree_mode.load(), 0, 3)], (ring - last_ring) / frames / 1048576.0,
                (vertices - last_vertices) / frames / 1e6);
  std::string out = text;
  uint32_t counts[7];
  if (g_wind.tree_verify() && g_wind.TreeVerifyCounts(counts)) {
    const auto delta = [&](int i) { return counts[i] - last_counts[i]; };
    std::snprintf(text, sizeof(text), "; check over %u frames: %u trees, %u with last frame's entry, %u copies "
                  "differ (%u with an entry), %u entries differ from the draw's wind, %u trees not in the table",
                  delta(0), delta(1), delta(2), delta(3), delta(4), delta(5), delta(6));
    out += text;
    std::copy(counts, counts + 7, last_counts);
  }
  last_frame = frame;
  last_draws = draws;
  last_patches = patches;
  last_vertices = vertices;
  last_ring = ring;
  return out;
}

std::string WindStats() {
  if (g_port_ready.load()) return PortStats() + (g_wind_ready.load() ? TreeStats() : std::string());
  static uint64_t last_frame = 0, last_draws = 0, last_vertices = 0, last_resolves = 0, last_patches = 0,
                  last_replaced = 0;
  const uint64_t frame = g_frame.load(), draws = g_wind.streamed_draws(), vertices = g_wind.streamed_vertices();
  const uint64_t resolves = g_wind_resolves.load();
  const double frames = static_cast<double>(std::max<uint64_t>(1, frame - last_frame));
  char text[256];
  std::snprintf(text, sizeof(text),
                "wind: %zu pipelines (%zu full copies), %.0f draws (%.0f replaced) and %.2f M vertices streamed per "
                "frame, %.1f constant patches and %.2f resolves per frame, %llu errors",
                g_wind.pipeline_count(), g_wind.full_pipeline_count(), (draws - last_draws) / frames,
                (g_wind.replaced_draws() - last_replaced) / frames, (vertices - last_vertices) / frames / 1e6,
                (g_wind.patches() - last_patches) / frames, (resolves - last_resolves) / frames,
                static_cast<unsigned long long>(g_wind_errors.load()));
  last_patches = g_wind.patches();
  last_replaced = g_wind.replaced_draws();
  last_frame = frame;
  last_draws = draws;
  last_vertices = vertices;
  last_resolves = resolves;
  return text;
}

// Dev remote "treedump": gathers the trees and their wind entries of a SpeedTree G-buffer draw of the main camera.
void TreeDumpDraw(command_list* cmd_list, const CmdData& data, uint32_t instance_count) {
  const uint64_t frame = g_frame.load();
  if (frame < g_tree_first.load() || frame >= g_tree_end.load()) return;
  std::string name;
  {
    std::shared_lock lock(g_material_mutex);
    const auto it = g_material_vs.find(data.current.handle);
    if (it == g_material_vs.end()) return;
    name = it->second.name;
  }
  if (!IsTreeMaterial(name)) return;
  device* const dev = cmd_list->get_device();
  auto* const state = cmd_list->get_private_data<state_tracking>();
  if (state == nullptr || state->render_targets.size() != 5) return;
  const resource rt0 = dev->get_resource_from_view(state->render_targets[0]);
  if (rt0 == 0 || dev->get_resource_desc(rt0).texture.width != g_render_width.load()) return;
  const auto it = state->descriptor_tables.find(shader_stage::all_graphics);
  if (it == state->descriptor_tables.end() || it->second.first == 0) return;
  TreeInputs tree;
  if (!FindTreeInputs(dev, it->second.first, it->second.second, &tree)) return;
  auto* const native = reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native());
  if (!g_tree_dump.Record(native, frame, name, tree.wind, tree.instances, tree.idx_param, tree.index_buffer,
                          instance_count))
    return;
  RestoreCompute(cmd_list);  // the gather replaced the compute root signature and the pipeline
  cmd_list->bind_pipeline(pipeline_stage::all, data.current);
}

// Records a corrected draw of a list decided at submission twice: corrected (runs if the list lands after the TAA)
// and as the game made it (runs otherwise), chosen by the list's predicate slot. Returns false if it cannot.
template <typename Draw>
bool DualDraw(command_list* cmd_list, const CmdData& data, const DrawFix& fix, Draw draw) {
  auto* const state = cmd_list->get_private_data<state_tracking>();
  if (state == nullptr || g_predicates.buffer == nullptr) return false;
  auto* const native = reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native());
  const UINT64 slot = UINT64{data.pred_slot} * sizeof(uint64_t);
  D3D12_VIEWPORT viewports[8];
  const UINT vp_count = static_cast<UINT>((std::min<size_t>)(state->viewports.size(), 8));
  for (UINT i = 0; i < vp_count; ++i) {
    const viewport& v = state->viewports[i];
    viewports[i] = {v.x, v.y, v.width, v.height, v.min_depth, v.max_depth};
  }
  D3D12_RECT scissors[8];
  const UINT sc_count = static_cast<UINT>((std::min<size_t>)(state->scissor_rects.size(), 8));
  for (UINT i = 0; i < sc_count; ++i) {
    const rect& r = state->scissor_rects[i];
    scissors[i] = {r.left, r.top, r.right, r.bottom};
  }
  if (vp_count == 0 || sc_count == 0) return false;
  // Predication skips the draws while the condition holds: EQUAL_ZERO skips them before the TAA (slot 0).
  native->SetPredication(g_predicates.buffer, slot, D3D12_PREDICATION_OP_EQUAL_ZERO);
  if (fix.viewport) {
    const D3D12_VIEWPORT v = {fix.vp.x, fix.vp.y, fix.vp.width, fix.vp.height, fix.vp.min_depth, fix.vp.max_depth};
    native->RSSetViewports(1, &v);
  }
  if (fix.scissor) {
    const D3D12_RECT r = {fix.sc.left, fix.sc.top, fix.sc.right, fix.sc.bottom};
    native->RSSetScissorRects(1, &r);
  }
  draw(native);
  native->SetPredication(g_predicates.buffer, slot, D3D12_PREDICATION_OP_NOT_EQUAL_ZERO);
  native->RSSetViewports(vp_count, viewports);
  native->RSSetScissorRects(sc_count, scissors);
  draw(native);
  native->SetPredication(nullptr, 0, D3D12_PREDICATION_OP_EQUAL_ZERO);
  ++g_dual_draws;
  return true;
}

// The first draw or dispatch names the command list's kind: its pipeline and, for a draw, the texture it draws into.
// A kind only ever submitted after the TAA (learned in OnExecuteCommandList) is corrected throughout. The target is
// part of the kind because the particle lists start with the same few pipelines before and after the TAA, depending
// on which effects are on screen (scene particles before the TAA drew as flat squares when their list was mistaken
// for a post-processing one).
void SignList(command_list* cmd_list, CmdData& data, bool draw) {
  if (data.signed_) return;
  data.signed_ = true;
  uint64_t target = 0;
  if (draw) {
    if (auto* const state = cmd_list->get_private_data<state_tracking>()) {
      device* const dev = cmd_list->get_device();
      if (!state->render_targets.empty() && state->render_targets[0] != 0)
        target = dev->get_resource_from_view(state->render_targets[0]).handle;
      else if (state->depth_stencil != 0)
        target = dev->get_resource_from_view(state->depth_stencil).handle;
    }
  }
  data.signature = data.current.handle ^ (target * 0x9E3779B97F4A7C15ull);
  data.first_target = target;
  const bool need_post =
      g_post_fix && g_config.enabled && g_config.render_scale < 1.0f && g_last_out_width.load(std::memory_order_relaxed) != 0;
  if (!need_post && g_passlog_frame.load(std::memory_order_relaxed) == 0) return;
  const std::string first = PipelineName(data.current.handle);
  {
    std::lock_guard names_lock(g_kind_names_mutex);
    if (g_kind_names.size() < 4096) g_kind_names.try_emplace(data.signature, first);
  }
  if (!need_post) return;
  // Particle lists start with an effect's pipeline (GXFfx*, *_VFX_*), before the TAA as well as after it.
  const bool particles = first.rfind("GXFfx", 0) == 0 || first.find("_VFX_") != std::string::npos;
  {
    std::lock_guard lock(g_kinds_mutex);
    const int state = KindState(data.signature);
    data.kind_state = state;
    const int rule = g_dual_rule.load();
    const bool decide = state == 3 || state == 4 || (rule >= 1 && state == 0) || (rule >= 2 && state == 2) ||
                        (rule >= 3 && state == 1 && particles);
    if (decide && g_dual_enabled.load() &&
        g_predicates.Ready(reinterpret_cast<ID3D12Device*>(cmd_list->get_device()->get_native()))) {
      data.dual = true;
      data.pred_slot = g_predicates.next++ % Predicates::kSlots;
      ++g_dual_lists;
    } else if (state != 2 && state != 4) {
      return;  // before the TAA, or without predicates the old majority rule: corrected only if mostly after
    }
  }
  data.post_fix = true;
  data.post_scale[0] = g_last_post_scale_x.load();
  data.post_scale[1] = g_last_post_scale_y.load();
  data.out_width = g_last_out_width.load();
  data.out_height = g_last_out_height.load();
}

void LearnListKindsLocked();
void NoteSurpriseLocked(const CmdData& data, bool after);

// Command lists in GPU order: every list submitted after the one holding the TAA, until the UI composite, is
// post-processing.
void OnExecuteCommandList(command_queue* queue, command_list* cmd_list) {
  if (g_config.dred) CheckDeviceRemoved();
  if (g_fg.loaded())
    g_fg.OnSubmit();
  else
    g_reflex.OnSubmit();
  auto* const data = cmd_list->get_private_data<CmdData>();
  // The trees' previous wind and the NPCs' previous poses its draws read, written just before them on the same queue.
  if (data != nullptr && (!data->tree_jobs.empty() || !data->skin_jobs.empty())) {
    const bool skin = !data->skin_jobs.empty() && g_skin.ready();
    const bool ran = g_pre.Run(reinterpret_cast<ID3D12CommandQueue*>(queue->get_native()),
                               [&](ID3D12GraphicsCommandList* cmd, int slot) {
                                 bool any = !data->tree_jobs.empty() && g_wind.RecordTreeJobs(cmd, data->tree_jobs);
                                 if (skin) any = g_skin.RecordJobs(cmd, slot, data->skin_jobs) || any;
                                 return any;
                               });
    if (!ran) {
      if (skin) ++g_npc_counts.patch;
      static std::atomic<bool> warned{false};
      if (!warned.exchange(true))
        Log(reshade::log::level::warning, "The tree wind and NPC patches could not run before a command list: the "
                                          "motion vectors of its trees and characters can be wrong.");
    }
  }
  if (g_config.render_scale >= 1.0f) return;
  if (data == nullptr || !data->signed_) return;
  bool apply_deferred_edits = false;
  {
    std::lock_guard lock(g_kinds_mutex);
    // Counted only while the passes after the TAA are corrected: with DLSS off (F9) none are, on purpose.
    if (!data->dual && data->post_fix != g_frame_taa_submitted && !data->has_taa && !data->has_ui && g_post_fix &&
        g_config.enabled && g_last_out_width.load() != 0) {
      ++(g_frame_taa_submitted ? g_unhandled_after : g_unhandled_before);
      NoteSurpriseLocked(*data, g_frame_taa_submitted);
    }
    if (data->dual && g_predicates.mapped != nullptr) {
      const bool after = g_frame_taa_submitted;
      g_predicates.mapped[data->pred_slot] = after ? 1 : 0;
      if (after) {
        ++g_dual_after;
        apply_deferred_edits = !data->edits.empty();
      }
    }
    g_frame_lists.emplace_back(data->signature, g_frame_taa_submitted);
    if (g_passlog_frame.load() != 0 && g_passlog_frame.load() == g_frame.load()) {
      const int state = KindState(data->signature);
      char text[160];
      std::snprintf(text, sizeof(text), "submit list %04llx sig %04llx kind %d %s%s first target %04llx",
                    static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(cmd_list) & 0xFFFF),
                    static_cast<unsigned long long>(data->signature & 0xFFFF), state,
                    g_frame_taa_submitted ? "after the TAA" : "before the TAA", data->has_taa ? " (has the TAA)" : "",
                    static_cast<unsigned long long>((data->first_target >> 4) & 0xFFFF));
      std::lock_guard passlog_lock(g_passlog_mutex);
      g_passlog.push_back(text);
    }
    if (data->has_taa) g_frame_taa_submitted = true;
    // The UI composite ends the frame. The game submits some of the next frame's lists (scene particles among them)
    // before it presents, so ending the frame at present counted those as post-processing.
    if (data->has_ui) {
      LearnListKindsLocked();
      g_frame_closed_by_ui = true;
    }
  }
  if (apply_deferred_edits) {
    device* const dev = cmd_list->get_device();
    for (const PendingEdit& e : data->edits) {
      void* mapped = nullptr;
      if (!dev->map_buffer_region(e.buffer, e.offset, e.count * 4, map_access::write_only, &mapped)) continue;
      std::memcpy(mapped, e.values, e.count * 4);
      dev->unmap_buffer_region(e.buffer);
    }
  }
}

std::string KindName(uint64_t signature) {
  std::lock_guard lock(g_kind_names_mutex);
  const auto it = g_kind_names.find(signature);
  char id[24];
  std::snprintf(id, sizeof(id), " %04llx", static_cast<unsigned long long>(signature & 0xFFFF));
  return (it == g_kind_names.end() ? std::string("?") : it->second) + id;
}

// A list drawn on the unexpected side of the TAA (not decided at submission): logged per kind the first time and
// then at most every 600 frames, 400 lines in all.
void NoteSurpriseLocked(const CmdData& data, bool after) {
  Surprise& s = g_surprises[data.signature];
  ++(after ? s.after : s.before);
  s.state = data.kind_state;
  const uint64_t frame = g_frame.load();
  if (g_surprise_lines >= 400 || (s.last_log != 0 && frame - s.last_log < 600)) return;
  s.last_log = frame;
  ++g_surprise_lines;
  Log(reshade::log::level::info, "Unexpected side: " + KindName(data.signature) + " (state " +
                                     std::to_string(data.kind_state) + " when recorded) drawn " +
                                     (after ? "uncorrected after the TAA" : "corrected before the TAA") + ", frame " +
                                     std::to_string(frame) + " (" + std::to_string(s.after) + " after, " +
                                     std::to_string(s.before) + " before so far)");
}

// Learns the list kinds collected since the last frame end if they had a TAA; the caller holds g_kinds_mutex.
void LearnListKindsLocked() {
  if (g_frame_taa_submitted) {
    for (const auto& [signature, after] : g_frame_lists) {
      ListKind& kind = g_list_kinds[signature];
      kind.history = (kind.history << 1) | (after ? 1u : 0u);
      kind.count = (std::min)(kind.count + 1, 64u);
      const int state = KindState(signature);
      if (state == 3 || state == 4) kind.mixed = true;
      if ((state == 3 || state == 4) && g_frame.load() - kind.last_log > 3600) {
        kind.last_log = g_frame.load();
        Log(reshade::log::level::info, "A command list kind (" + KindName(signature) + ") came both before and after "
                                       "the TAA; " + (state == 4 ? "mostly after: corrected." : "mostly before: not "
                                       "corrected."));
      }
    }
  }
  g_frame_lists.clear();
  g_frame_taa_submitted = false;
}

// At present: frames that ended at their UI composite were learned there, and the lists collected since belong to the
// next frame; other frames (menus, no UI composite) are learned here.
void LearnListKinds() {
  std::lock_guard lock(g_kinds_mutex);
  if (!g_frame_closed_by_ui) {
    LearnListKindsLocked();
    return;
  }
  g_frame_closed_by_ui = false;
  if (!g_frame_lists.empty() && g_early_list_frames++ == 0)
    Log(reshade::log::level::info, std::to_string(g_frame_lists.size()) +
                                       " command lists of the next frame came before present; they count as before "
                                       "the TAA.");
}

// Every named draw (no materials) of the frame, with its command list and thread, whether it follows an upscaled TAA
// in its command list (corrected), and its viewport and targets as the game set them.
void LogPass(command_list* cmd_list, const CmdData& data) {
  if (g_passlog_frame.load() != g_frame.load()) return;
  const std::string name = data.pass == Pass::kTaa ? "TempAA" : PipelineName(data.current.handle);
  if (name.empty()) return;
  std::lock_guard lock(g_passlog_mutex);
  device* const dev = cmd_list->get_device();
  auto* const state = cmd_list->get_private_data<state_tracking>();
  char text[448];
  float vw = 0, vh = 0;
  uint32_t rw = 0, rh = 0, dw = 0, dh = 0;
  if (state != nullptr) {
    if (!state->viewports.empty()) vw = state->viewports[0].width, vh = state->viewports[0].height;
    if (!state->render_targets.empty() && state->render_targets[0] != 0) {
      const resource_desc d = dev->get_resource_desc(dev->get_resource_from_view(state->render_targets[0]));
      rw = d.texture.width, rh = d.texture.height;
    }
    if (state->depth_stencil != 0) {
      const resource_desc d = dev->get_resource_desc(dev->get_resource_from_view(state->depth_stencil));
      dw = d.texture.width, dh = d.texture.height;
    }
  }
  uint64_t target = 0, depth = 0;
  if (state != nullptr) {
    if (!state->render_targets.empty() && state->render_targets[0] != 0)
      target = dev->get_resource_from_view(state->render_targets[0]).handle;
    if (state->depth_stencil != 0) depth = dev->get_resource_from_view(state->depth_stencil).handle;
  }
  int kind = 0;
  {
    std::lock_guard kinds_lock(g_kinds_mutex);
    kind = KindState(data.signature);
  }
  char ids[96];
  std::snprintf(ids, sizeof(ids), "  sig %04llx kind %d tgt %04llx%s dsv %04llx",
                static_cast<unsigned long long>(data.signature & 0xFFFF), kind,
                static_cast<unsigned long long>((target >> 4) & 0xFFFF), target == g_taa_source.load() ? "*" : " ",
                static_cast<unsigned long long>((depth >> 4) & 0xFFFF));
  std::snprintf(text, sizeof(text), "list %04llx thread %5lu %s %-44s viewport %.0fx%.0f  target %ux%u  depth %ux%u%s",
                static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(cmd_list) & 0xFFFF), GetCurrentThreadId(),
                data.post_fix ? "fix" : "   ", name.c_str(), vw, vh, rw, rh, dw, dh, ids);
  g_passlog.push_back(text);
}

// --- Water reflections (water_ssr.hpp) ---------------------------------------------------------------------

bool ReadBoundConstants(command_list* cmd_list, shader_stage stage, uint32_t reg, uint32_t offset, void* out,
                        uint32_t size);

bool SsrWanted() {
  return g_config.water_reflections && !g_vram_guard_ssr_paused.load(std::memory_order_relaxed) && g_config.enabled &&
         g_config.render_scale < 0.99f;
}

// The water's reflection passes and lit draws come before the TAA: they run in lists before it and in lists decided
// at submission (`dual`), which nearly always land before it. The water's lit draws sometimes record in a list whose
// kind (its first draw, often a particle effect) also comes after the TAA; skipped there, that frame's water showed
// the engine's coarse reflection, and the water flickered between the two (most while running through it).
bool BeforeTaaList(const CmdData& data) { return !data.post_fix || data.dual; }

void SsrMiss(const std::string& what) {
  if (g_ssr_misses++ < 4) Log(reshade::log::level::warning, "Water reflections: " + what);
}

bool IsReflectionTexture(device* dev, resource res) {
  if (res == 0) return false;
  const resource_desc d = dev->get_resource_desc(res);
  return d.texture.format == format::r16g16b16a16_float && d.texture.levels == erdlss::WaterSsr::kMips;
}

// Points shader register `reg` of `stage` at `srv` (a descriptor in a non-shader-visible heap) for the coming draw.
// The game gives every draw its own copies of the descriptor tables it sets, from a ring that wraps within a frame
// (tools/rdc_descslots.py on er117_scale67_f2898.rdc: no other event reads the SSR draws' slots), so the write
// reaches this draw only, and the game writes the slot anew when the ring comes round.
bool RedirectShaderResource(command_list* cmd_list, shader_stage stage, uint32_t reg,
                            D3D12_CPU_DESCRIPTOR_HANDLE srv) {
  device* const dev = cmd_list->get_device();
  auto* const state = cmd_list->get_private_data<state_tracking>();
  auto* const descriptors = dev->get_private_data<erdlss::Descriptors>();
  if (state == nullptr || descriptors == nullptr) return false;
  const auto it = state->descriptor_tables.find(shader_stage::all_graphics);
  if (it == state->descriptor_tables.end()) return false;
  descriptor_heap heap = {0};
  uint32_t offset = 0;
  if (!descriptors->Find(dev, it->second.first, it->second.second, stage, RegisterKind::kShaderResource, reg, 0,
                         &heap, &offset))
    return false;
  // ReShade reports the game's own heap object, whose CPU handles are the real ones.
  auto* const h = reinterpret_cast<ID3D12DescriptorHeap*>(heap.handle);
  if (h == nullptr) return false;
  const D3D12_DESCRIPTOR_HEAP_DESC hd = h->GetDesc();
  if (hd.Type != D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV || offset >= hd.NumDescriptors) return false;
  auto* const native = reinterpret_cast<ID3D12Device*>(dev->get_native());
  D3D12_CPU_DESCRIPTOR_HANDLE dst = h->GetCPUDescriptorHandleForHeapStart();
  dst.ptr += static_cast<SIZE_T>(offset) *
             native->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
  native->CopyDescriptorsSimple(1, dst, srv, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
  return true;
}

// Puts the game's render targets, viewports and scissors back after the add-on drew into its own targets natively.
void RestoreTargets(command_list* cmd_list) {
  auto* const state = cmd_list->get_private_data<state_tracking>();
  cmd_list->bind_render_targets_and_depth_stencil(static_cast<uint32_t>(state->render_targets.size()),
                                                  state->render_targets.data(), state->depth_stencil);
  if (!state->viewports.empty())
    cmd_list->bind_viewports(0, static_cast<uint32_t>(state->viewports.size()), state->viewports.data());
  if (!state->scissor_rects.empty())
    cmd_list->bind_scissor_rects(0, static_cast<uint32_t>(state->scissor_rects.size()), state->scissor_rects.data());
}

// DepthScale2x2OutputDepth: remembers which full-size depth each half-size depth is made from. The SSR's comes from a
// copy of the main depth, which the add-on's depth pass reads instead.
void NoteHalfDepth(command_list* cmd_list) {
  auto* const state = cmd_list->get_private_data<state_tracking>();
  if (state == nullptr || state->depth_stencil == 0) return;
  device* const dev = cmd_list->get_device();
  std::lock_guard resource_lock(g_resource_cache_mutex);
  const resource source = BoundResource(cmd_list, shader_stage::pixel, 1);  // g_DepthTex
  const resource half = dev->get_resource_from_view(state->depth_stencil);
  if (source == 0 || half == 0) return;
  std::lock_guard lock(g_ssr_sources_mutex);
  g_ssr_depth_sources[half.handle] = source.handle;
}

// GXSsrConvertDepth, the chain's first draw: decides whether the chain runs in the add-on's textures and if so writes
// their depth inputs. The engine's own draw runs as well (nothing reads its result then).
void StartSsrChain(command_list* cmd_list, CmdData& data) {
  auto* const state = cmd_list->get_private_data<state_tracking>();
  if (!SsrWanted() || state == nullptr || state->render_targets.empty() || state->render_targets[0] == 0 ||
      state->viewports.empty()) {
    g_ssr_chain = false;
    return;
  }
  device* const dev = cmd_list->get_device();
  auto* const native = reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native());
  std::lock_guard resource_lock(g_resource_cache_mutex);
  bool chain = false;
  const resource linear = dev->get_resource_from_view(state->render_targets[0]);
  const resource half = BoundResource(cmd_list, shader_stage::pixel, 1);  // g_DepthTexture, the half-size depth
  uint64_t full = 0;
  {
    std::lock_guard lock(g_ssr_sources_mutex);
    const auto it = g_ssr_depth_sources.find(half.handle);
    if (it != g_ssr_depth_sources.end()) full = it->second;
  }
  // The screen percentage the water draws use (SC_DynamicResolution_ScreenPercentage), if this draw's viewport (the
  // share of the half-size target) agrees.
  const resource_desc ld = dev->get_resource_desc(linear);
  const auto ew = static_cast<float>(ld.texture.width), eh = static_cast<float>(ld.texture.height);
  // The engine's depth conversion uses cbPerScene.g_vDepthComputeParam (pixel b0, byte 272), the projection's depth
  // terms (scale, bias, 1 / bias, 0): -5.00679e-06, 0.0500673, 19.9731, 0 in er117_scale67_f2898.rdc, where
  // FC_MatrixProj holds the same. That buffer lives in GPU-only memory (a placed resource in a default heap), so the
  // terms come from the cbSceneParam the scene draws gave this frame (or the last).
  float px, py, depth_scale, depth_bias;
  {
    std::lock_guard lock(g_scene_mutex);
    px = g_scene.percentages[0];
    py = g_scene.percentages[1];
    depth_scale = g_scene.depth_scale;
    depth_bias = g_scene.depth_bias;
  }
  const viewport vp = state->viewports[0];
  if (!(std::fabs(ew * px - vp.width) <= 1.5f && std::fabs(eh * py - vp.height) <= 1.5f)) {
    px = vp.width / ew;
    py = vp.height / eh;
  }
  if (linear == 0 || full == 0) {
    SsrMiss("the depth inputs were not found");
  } else if (!(depth_bias > 0.0f) || !std::isfinite(depth_scale)) {
    SsrMiss("the scene's projection is not known yet");
  } else {
    const float depth_param[2] = {depth_scale, 1.0f / depth_bias};
    std::lock_guard lock(g_ssr_mutex);
    if (!g_water_ssr.ready() && !g_ssr_failed &&
        !g_water_ssr.Init(reinterpret_cast<ID3D12Device*>(dev->get_native()), &g_shared_srv_ring)) {
      g_ssr_failed = true;
      Log(reshade::log::level::error, "Water reflections unavailable: " + g_water_ssr.status());
    }
    const uint32_t old_width = g_water_ssr.width(), old_height = g_water_ssr.height();
    if (g_water_ssr.ready() && g_water_ssr.Prepare(ld.texture.width, ld.texture.height, px, py, g_frame.load())) {
      if (g_water_ssr.width() != old_width || g_water_ssr.height() != old_height) {
        char text[200];
        std::snprintf(text, sizeof(text),
                      "Water reflections: %ux%u in %ux%u textures (%.0f MB) instead of the engine's %ux%u at %.0f%%",
                      static_cast<unsigned>(std::lround(g_water_ssr.share_width())),
                      static_cast<unsigned>(std::lround(g_water_ssr.share_height())), g_water_ssr.width(),
                      g_water_ssr.height(), static_cast<double>(g_water_ssr.bytes()) / 1048576.0,
                      static_cast<unsigned>(vp.width), static_cast<unsigned>(vp.height), px * 100.0f);
        Log(reshade::log::level::info, text);
      }
      erdlss::Marker(native, L"ERDLSS water reflections");
      chain = g_water_ssr.ConvertDepth(native, reinterpret_cast<ID3D12Resource*>(full), depth_param);
      if (!chain) SsrMiss("the depth pass could not run");
    } else if (g_water_ssr.ready() && !g_water_ssr.sized()) {
      SsrMiss(g_water_ssr.status());
    }
  }
  if (chain) {
    RestoreTaaState(cmd_list, data);
    g_ssr_linear = linear.handle;
    g_ssr_chain_frame = g_frame.load();
    ++g_ssr_chains;
  }
  g_ssr_chain = chain;
}

// The water's reflection draws (M[...]_FwdSsr), drawn again into the add-on's textures. The engine's draw runs as well:
// it also writes the water's surface into the half-size depth, which later passes test against.
template <typename Draw>
void SsrWaterDraw(command_list* cmd_list, Draw draw) {
  // The previous frame's image the rays sample (g_PrevFrameTexture): all of it after SampleColor1 filled it whole
  // (CorrectPostPassImpl). SC_DynamicResolution_SecondaryScreenPercentage.zw (cbSceneParam, pixel b8, byte 1400)
  // scales its UV; the allocation belongs to the water draws alone (tools/rdc_cbbinds.py).
  const uint64_t full = g_ssr_prev_full.load(), frame = g_frame.load();
  if (full != 0 && full + 2 >= frame)
    EditBoundConstants(cmd_list, shader_stage::pixel, 8, 1392, 4, [](float* v) {
      if (!IsShare(v[2]) || !IsShare(v[3])) return false;
      v[2] = v[3] = 1.0f;
      return true;
    });
  if (!g_ssr_chain.load()) return;
  auto* const state = cmd_list->get_private_data<state_tracking>();
  device* const dev = cmd_list->get_device();
  if (state == nullptr || state->render_targets.empty() || state->render_targets[0] == 0) return;
  std::lock_guard resource_lock(g_resource_cache_mutex);
  const resource target = dev->get_resource_from_view(state->render_targets[0]);
  if (g_ssr_reflection.load() == 0 && IsReflectionTexture(dev, target)) g_ssr_reflection = target.handle;
  if (target.handle != g_ssr_reflection.load() ||
      BoundResource(cmd_list, shader_stage::pixel, 27).handle != g_ssr_linear.load()) {  // g_ConvertedDepthTexture
    SsrMiss("a water reflection draw with other targets or depth");
    return;
  }
  auto* const native = reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native());
  {
    std::lock_guard lock(g_ssr_mutex);
    if (!g_water_ssr.sized() ||
        !RedirectShaderResource(cmd_list, shader_stage::pixel, 27, g_water_ssr.LinearDepthSrv())) {
      SsrMiss("could not point a water reflection draw at the linear depth");
      return;
    }
    const viewport vp = state->viewports.empty() ? viewport{0, 0, 0, 0, 0, 1} : state->viewports[0];
    g_water_ssr.BeginWater(native, vp.min_depth, vp.max_depth);
    draw(native);
    g_water_ssr.EndWater(native);
  }
  RestoreTargets(cmd_list);
  ++g_ssr_water;
}

// The reflection's mips: GXSsrTexDownScale (mip k of the reflection from k - 1), then GXSsrTexBlur2 from the reflection
// into the blur texture and back, at mip k. Drawn into the add-on's textures instead of the engine's; true if so.
template <typename Draw>
bool SsrMipDraw(command_list* cmd_list, const CmdData& data, Draw draw) {
  using Target = erdlss::WaterSsr::Target;
  auto* const state = cmd_list->get_private_data<state_tracking>();
  if (!g_ssr_chain.load() || state == nullptr || state->render_targets.empty() || state->render_targets[0] == 0)
    return false;
  device* const dev = cmd_list->get_device();
  std::lock_guard resource_lock(g_resource_cache_mutex);
  const uint32_t mip = dev->get_resource_view_desc(state->render_targets[0]).texture.first_level;
  const resource target = dev->get_resource_from_view(state->render_targets[0]);
  const resource source = BoundResource(cmd_list, shader_stage::pixel, 11);  // g_PrevFrameTexture
  const bool blur_pass = data.pass == Pass::kSsrBlur;
  if (!blur_pass && g_ssr_reflection.load() == 0 && target == source && IsReflectionTexture(dev, target))
    g_ssr_reflection = target.handle;
  const uint64_t reflection = g_ssr_reflection.load();
  if (blur_pass && reflection != 0 && source.handle == reflection && target.handle != reflection &&
      IsReflectionTexture(dev, target))
    g_ssr_blur = target.handle;
  const uint64_t blur = g_ssr_blur.load();
  const auto which = [&](resource res, Target* out) {
    if (res.handle == reflection && reflection != 0) *out = Target::kReflection;
    else if (res.handle == blur && blur != 0) *out = Target::kBlur;
    else return false;
    return true;
  };
  Target to, from;
  if (!which(target, &to) || !which(source, &from) || mip == 0 || mip >= erdlss::WaterSsr::kMips) {
    SsrMiss("a reflection mip draw with unknown textures");
    return false;
  }
  auto* const native = reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native());
  {
    std::lock_guard lock(g_ssr_mutex);
    if (!g_water_ssr.sized()) return false;
    // cbMipGenerate (pixel b0): textureSize (byte 0), the engine's mip size; mipLvF (byte 20), the level read;
    // blurOffsetAndWeights[5] (byte 96: UV offset .xy, weight .z) in UV of the engine's mip. The add-on's mips are
    // larger: the same offsets in texels keep the blur as wide on the screen as at native, where the engine's mip is
    // the whole screen.
    if (blur_pass || from == Target::kBlur) {
      buffer_range b0 = {};
      int at = 0;
      const uint64_t need_bytes = blur_pass ? 176u : 24u;
      if (!BoundConstantRange(cmd_list, shader_stage::pixel, 0, &b0, at) || b0.size < need_bytes) {
        if (blur_pass) {
          SsrMiss("the blur constants were not readable");
          return false;
        }
      } else {
        void* mapped = nullptr;
        if (!dev->map_buffer_region(b0.buffer, b0.offset, need_bytes, map_access::read_write, &mapped)) {
          if (blur_pass) {
            SsrMiss("the blur constants were not readable");
            return false;
          }
        } else {
          auto* const bytes = static_cast<uint8_t*>(mapped);
          bool ok = true;
          if (blur_pass) {
            float size[2];
            std::memcpy(size, bytes, sizeof(size));
            if (size[0] < 1.0f || size[1] < 1.0f) {
              ok = false;
            } else {
              const float sx = size[0] / static_cast<float>(g_water_ssr.MipWidth(mip));
              const float sy = size[1] / static_cast<float>(g_water_ssr.MipHeight(mip));
              float weights[20];
              std::memcpy(weights, bytes + 96, sizeof(weights));
              for (int i = 0; i < 5; ++i) weights[4 * i] *= sx, weights[4 * i + 1] *= sy;
              std::memcpy(bytes + 96, weights, sizeof(weights));
            }
          }
          if (ok && from == Target::kBlur) {
            float level = 0.0f;
            std::memcpy(&level, bytes + 20, sizeof(level));
            level -= 1.0f;
            std::memcpy(bytes + 20, &level, sizeof(level));
          }
          dev->unmap_buffer_region(b0.buffer);
          if (!ok) {
            SsrMiss("the blur constants were not readable");
            return false;
          }
        }
      }
    }
    if (!RedirectShaderResource(cmd_list, shader_stage::pixel, 11, g_water_ssr.Srv(from)) ||
        !g_water_ssr.BeginChain(native, to, mip)) {
      SsrMiss("could not draw a reflection mip into the add-on's textures");
      return false;
    }
    draw(native);
    g_water_ssr.EndChain(native, to, mip);
  }
  RestoreTargets(cmd_list);
  ++g_ssr_steps;
  return true;
}

// The forward pass: the water's lighting reads the reflection (g_RLRTexture, t44) at the scene's share; from the
// add-on's textures while their chain runs.
void SsrLitDraw(command_list* cmd_list, const CmdData& data) {
  const uint64_t reflection = g_ssr_reflection.load(), frame = g_frame.load(), chain = g_ssr_chain_frame.load();
  if (reflection == 0 || !g_ssr_chain.load() || chain == 0 || chain + 2 < frame) return;
  std::lock_guard resource_lock(g_resource_cache_mutex);
  if (BoundResource(cmd_list, shader_stage::pixel, 44).handle != reflection) return;
  std::lock_guard lock(g_ssr_mutex);
  if (g_water_ssr.sized()) {
    g_water_ssr.FlushWater(reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native()));
    if (RedirectShaderResource(cmd_list, shader_stage::pixel, 44,
                               g_water_ssr.Srv(erdlss::WaterSsr::Target::kReflection))) {
      ++g_ssr_lit;
      if (data.dual) ++g_ssr_lit_dual;
    }
  }
}

// Work at the draws after the TAA: learning the buffers the stretch needs, the pass log, and the composite.
void OnPostPass(command_list* cmd_list, CmdData& data) {
  if (g_passlog_frame.load() != 0) LogPass(cmd_list, data);
  if (g_config.render_scale >= 1.0f || !g_config.enabled) return;
  if (data.pass == Pass::kEmissiveGlow || data.pass == Pass::kDofCoc) {
    std::lock_guard resource_lock(g_resource_cache_mutex);
    device* const dev = cmd_list->get_device();
    for (uint32_t reg = 0; reg < 4; ++reg) {
      const resource r = BoundResource(cmd_list, shader_stage::pixel, reg);
      if (r == 0) continue;
      const resource_desc d = dev->get_resource_desc(r);
      const format typeless = format_to_typeless(d.texture.format);
      if (data.pass == Pass::kEmissiveGlow && d.texture.format == format::r11g11b10_float &&
          d.texture.width == g_render_width.load()) {
        g_emissive = r.handle;
        Watch(r.handle);
        break;
      }
      if (data.pass == Pass::kDofCoc && (typeless == format::r32_g8_typeless || typeless == format::r32_typeless)) {
        g_half_depth = r.handle;
        Watch(r.handle);
        break;
      }
    }
  }
  if (data.pass == Pass::kBlendUi && g_upscale_at_composite) FinishUpscale(cmd_list, data);
}

bool OnDrawIndexed(command_list* cmd_list, uint32_t index_count, uint32_t instance_count, uint32_t first_index,
                   int32_t vertex_offset, uint32_t first_instance) {
  auto* const data = cmd_list->get_private_data<CmdData>();
  if (data == nullptr) return false;
  SignList(cmd_list, *data, true);
  ProfileWork(cmd_list, *data, 1);
  if (g_burst_armed.load()) CheckBurst(PipelineName(data->current.handle));
  if (data->pass == Pass::kSsrWater && BeforeTaaList(*data))
    SsrWaterDraw(cmd_list, [&](ID3D12GraphicsCommandList* native) {
      native->DrawIndexedInstanced(index_count, instance_count, first_index, vertex_offset, first_instance);
    });
  if (data->pass == Pass::kForward && BeforeTaaList(*data)) SsrLitDraw(cmd_list, *data);
  DrawFix fix;
  if (data->post_fix) CorrectPostPass(cmd_list, *data, false, &fix);
  OnPostPass(cmd_list, *data);
  if ((fix.viewport || fix.scissor) &&
      DualDraw(cmd_list, *data, fix, [&](ID3D12GraphicsCommandList* native) {
        native->DrawIndexedInstanced(index_count, instance_count, first_index, vertex_offset, first_instance);
      }))
    return true;
  if (data->pass == Pass::kBlendUi) return false;
  if (g_tree_end.load() != 0) TreeDumpDraw(cmd_list, *data, instance_count);
  if ((data->pipe_flags & kPipeWind) != 0 && (g_config.wind_motion || g_config.npc_motion) &&
      g_wind_ready.load(std::memory_order_relaxed)) {
    if ((data->pipe_flags & kPipeSkin) != 0) {
      if (g_config.npc_motion && g_skin.ready() &&
          StreamSkinDraw(cmd_list, *data, index_count, instance_count, first_index, vertex_offset, first_instance))
        return true;  // drawn by the stream-output copy of the game's pipeline, after the previous pose
    } else if (g_config.wind_motion &&
               (g_config.wind_mode == 0 ||
                (g_config.wind_trees && !g_vram_guard_tier2_paused.load(std::memory_order_relaxed))) &&
               StreamWindDraw(cmd_list, *data, index_count, instance_count, first_index, vertex_offset,
                              first_instance)) {
      return true;  // drawn by the stream-output copy of the game's pipeline
    }
  }
  if ((data->pipe_flags & kPipeReplaceable) != 0 && g_config.wind_motion && g_config.wind_prepass &&
      g_port_ready.load(std::memory_order_relaxed) &&
      ReplaceWindDraw(cmd_list, *data, index_count, instance_count, first_index, vertex_offset, first_instance))
    return true;  // the grass prepass, drawn here with a pixel shader that also writes its motion
  if ((data->pipe_flags & kPipePort) != 0 && g_config.wind_motion && g_port_ready.load(std::memory_order_relaxed) &&
      PortWindDraw(cmd_list, *data, index_count, instance_count, first_index, vertex_offset, first_instance))
    return true;  // drawn here, followed by its motion
  if (g_stats_remaining.load(std::memory_order_relaxed) > 0)
    CountMaterialDraw(cmd_list, *data, index_count, instance_count);
  if (data->pass == Pass::kToneMap) {
    if (!g_config.chromatic_aberration) RemoveChromaticAberration(cmd_list);
    return false;
  }
  // The velocity pass (the player's parts): their G-buffer draws keep the game's motion.
  if (data->pass == Pass::kScene && g_config.npc_motion && data->index_va != 0)
    NoteVelocityPart(PartKey(data->index_va, first_index, index_count));
  if (data->pass != Pass::kScene || data->scene_valid || data->scene_attempts >= 8 ||
      (!g_config.enabled && !g_fg.loaded()))
    return false;
  ++data->scene_attempts;
  SceneParams scene;
  if (!ReadSceneParams(cmd_list, &scene)) return false;
  // Other cameras (shadows, probes) use other sizes; once the TAA size is known, only accept matching ones (the full
  // size or, with dynamic resolution, possibly the render size).
  const uint32_t w = g_render_width.load(), h = g_render_height.load();
  const uint32_t iw = g_input_width.load(), ih = g_input_height.load();
  if (w != 0 && !(scene.width == static_cast<float>(w) && scene.height == static_cast<float>(h)) &&
      !(scene.width == static_cast<float>(iw) && scene.height == static_cast<float>(ih)))
    return false;
  // The size alone is not enough: at 50% the main camera renders at 1920x1080, the size of a half-resolution
  // camera at 4K, and its jitter in DLSS made the image jump a few times a second in some places. The main camera
  // draws into the main depth buffer (the one the motion prep pass reads), other cameras into their own.
  if (const uint64_t main_depth = g_depth.load(); main_depth != 0) {
    auto* const state = cmd_list->get_private_data<state_tracking>();
    const uint64_t bound = state != nullptr && state->depth_stencil != 0
                               ? cmd_list->get_device()->get_resource_from_view(state->depth_stencil).handle
                               : 0;
    // Safety net: if nothing passed for 30 frames, the main camera draws elsewhere after all; accept and say so.
    if (bound != main_depth) {
      if (g_frame.load() - g_scene_accept_frame.load() < 30) {
        ++g_scene_rejected;
        return false;
      }
      static std::atomic<bool> logged{false};
      if (!logged.exchange(true))
        Log(reshade::log::level::warning, "No scene constants from draws into the main depth buffer for 30 frames; "
                                          "accepting them by size alone.");
    }
  }
  g_scene_accept_frame = g_frame.load();
  data->scene = scene;
  data->scene_valid = true;
  {
    std::lock_guard camera_lock(g_camera_mutex);
    std::memcpy(g_camera_pos, scene.camera, sizeof(g_camera_pos));
    g_camera_valid = true;
  }
  {
    auto* const state = cmd_list->get_private_data<state_tracking>();
    std::lock_guard obs_lock(g_drs_obs_mutex);
    g_drs_obs.scene = true;
    std::memcpy(g_drs_obs.percentages, scene.percentages, sizeof(scene.percentages));
    if (state != nullptr && !state->viewports.empty()) {
      g_drs_obs.viewport[0] = state->viewports[0].width;
      g_drs_obs.viewport[1] = state->viewports[0].height;
    }
  }
  std::lock_guard lock(g_scene_mutex);
  g_scene = scene;
  LogSceneResolution(cmd_list, scene);
  return false;
}

// Reads `size` bytes at `offset` of the constant buffer bound to `reg` of `stage` (constant buffers live in upload
// memory the CPU can read).
bool ReadBoundConstants(command_list* cmd_list, shader_stage stage, uint32_t reg, uint32_t offset, void* out,
                        uint32_t size) {
  device* const dev = cmd_list->get_device();
  auto* const state = cmd_list->get_private_data<state_tracking>();
  auto* const descriptors = dev->get_private_data<erdlss::Descriptors>();
  if (state == nullptr || descriptors == nullptr) return false;
  const auto it = state->descriptor_tables.find(shader_stage::all_graphics);
  if (it == state->descriptor_tables.end()) return false;
  descriptor_heap heap = {0};
  uint32_t slot = 0;
  if (!descriptors->Find(dev, it->second.first, it->second.second, stage, RegisterKind::kConstantBuffer, reg, 0,
                         &heap, &slot))
    return false;
  const buffer_range range = descriptors->Buffer(heap, slot);
  if (range.buffer == 0 || range.size < offset + size) return false;
  void* mapped = nullptr;
  if (!dev->map_buffer_region(range.buffer, range.offset + offset, size, map_access::read_only, &mapped)) return false;
  std::memcpy(out, mapped, size);
  dev->unmap_buffer_region(range.buffer);
  return true;
}

// CB_AA's screen percentages (pixel b0, byte 240) and cbPostProcessCommon's (pixel b4, byte 0). `screen` receives
// g_vScreenPercentage, the share of the targets the scene was rendered into; it stays 1 when unreadable.
void ObserveTaaResolution(command_list* cmd_list, float screen[2]) {
  float aa[8], post[4];
  if (!ReadBoundConstants(cmd_list, shader_stage::pixel, 0, 240, aa, sizeof(aa)) ||
      !ReadBoundConstants(cmd_list, shader_stage::pixel, 4, 0, post, sizeof(post)))
    return;
  screen[0] = aa[0];
  screen[1] = aa[1];
  std::lock_guard lock(g_drs_obs_mutex);
  g_drs_obs.taa = true;
  g_drs_obs.frame = g_frame.load();
  std::memcpy(g_drs_obs.aa, aa, sizeof(aa));
  std::memcpy(g_drs_obs.post, post, sizeof(post));
}

// Ray Reconstruction's guides, drawn at the sun light pass from the G-buffer it reads: GBuffer0 at t0, the depth at
// t1, GBuffer1 at t3, GBuffer2 at t4, and cbLightAccParam at b0 (g_InvProjMatrix at byte 0, g_CameraMatrix at 128).
// Only the main camera's pass: its target is the output size.
void MakeRrGuides(command_list* cmd_list, CmdData& data) {
  auto* const state = cmd_list->get_private_data<state_tracking>();
  device* const dev = cmd_list->get_device();
  if (state == nullptr || state->viewports.empty() || state->render_targets.empty() || state->render_targets[0] == 0)
    return;
  const resource_desc td = dev->get_resource_desc(dev->get_resource_from_view(state->render_targets[0]));
  if (td.texture.width != g_render_width.load() || td.texture.height != g_render_height.load()) return;
  if (!g_rr_guides.ready() && !g_rr_guides_failed &&
      !g_rr_guides.Init(reinterpret_cast<ID3D12Device*>(dev->get_native()), &g_shared_srv_ring)) {
    g_rr_guides_failed = true;
    Log(reshade::log::level::error, "Ray Reconstruction guides unavailable: " + g_rr_guides.status());
  }
  if (g_rr_guides_failed) return;
  erdlss::GuideInputs in;
  in.gbuffer0 = reinterpret_cast<ID3D12Resource*>(BoundResource(cmd_list, shader_stage::pixel, 0).handle);
  in.depth = reinterpret_cast<ID3D12Resource*>(BoundResource(cmd_list, shader_stage::pixel, 1).handle);
  in.gbuffer1 = reinterpret_cast<ID3D12Resource*>(BoundResource(cmd_list, shader_stage::pixel, 3).handle);
  in.gbuffer2 = reinterpret_cast<ID3D12Resource*>(BoundResource(cmd_list, shader_stage::pixel, 4).handle);
  bool have_constants = false;
  buffer_range b0 = {};
  int at = 0;
  if (BoundConstantRange(cmd_list, shader_stage::pixel, 0, &b0, at) && b0.size >= 176) {
    void* mapped = nullptr;
    if (dev->map_buffer_region(b0.buffer, b0.offset, 176, map_access::read_only, &mapped)) {
      const auto* const bytes = static_cast<const uint8_t*>(mapped);
      std::memcpy(in.inv_proj, bytes, sizeof(in.inv_proj));
      std::memcpy(in.camera, bytes + 128, sizeof(in.camera));
      dev->unmap_buffer_region(b0.buffer);
      have_constants = true;
    }
  }
  in.width = static_cast<uint32_t>(state->viewports[0].width);
  in.height = static_cast<uint32_t>(state->viewports[0].height);
  if (!have_constants) return;
  if (!g_rr_guides.Run(reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native()), in, td.texture.width,
                       td.texture.height, g_frame.load(std::memory_order_relaxed)))
    return;
  g_guides_frame = g_frame.load();
  ++g_guides_runs;
  RestoreTaaState(cmd_list, data);
}

// The AO chain's upscale, replaced while RR gets raw AO: the game binds the full-size depth at t0 and the half-size AO
// at t1 (x = AO, yzw = packed depth), cbSSAOParam at b0, cbSSAOParam2 at b2 and cbPostProcessCommon at b4.
int RawMode();  // with the ray tracing switches further down

bool StochasticAoUpscale(command_list* cmd_list, CmdData& data) {
  auto* const state = cmd_list->get_private_data<state_tracking>();
  device* const dev = cmd_list->get_device();
  if (state == nullptr || state->viewports.empty() || state->render_targets.empty() || state->render_targets[0] == 0)
    return false;
  if (!g_ao_upscale.ready() && !g_ao_upscale_failed &&
      !g_ao_upscale.Init(reinterpret_cast<ID3D12Device*>(dev->get_native()), &g_shared_srv_ring)) {
    g_ao_upscale_failed = true;
    Log(reshade::log::level::error, "Stochastic AO upscale unavailable: " + g_ao_upscale.status());
  }
  if (g_ao_upscale_failed) return false;
  erdlss::AoUpscaleInputs in;
  in.depth = reinterpret_cast<ID3D12Resource*>(BoundResource(cmd_list, shader_stage::pixel, 0).handle);
  in.src = reinterpret_cast<ID3D12Resource*>(BoundResource(cmd_list, shader_stage::pixel, 1).handle);
  in.target.ptr = static_cast<SIZE_T>(state->render_targets[0].handle);
  const viewport& vp = state->viewports[0];
  in.viewport = {vp.x, vp.y, vp.width, vp.height, vp.min_depth, vp.max_depth};
  bool ok = true;
  ok &= EditBoundConstants(cmd_list, shader_stage::pixel, 0, 0, 4, [&](float* v) {
    std::memcpy(in.depth_param, v, sizeof(in.depth_param));
    return false;
  }, nullptr) || in.depth_param[1] != 0.0f;
  EditBoundConstants(cmd_list, shader_stage::pixel, 2, 64, 4, [&](float* v) {
    std::memcpy(in.screen, v, sizeof(in.screen));
    return false;
  });
  EditBoundConstants(cmd_list, shader_stage::pixel, 4, 0, 2, [&](float* v) {
    std::memcpy(in.percentage, v, sizeof(in.percentage));
    return false;
  });
  in.frame = static_cast<uint32_t>(g_frame.load());
  if (OurAoActive()) {
    std::lock_guard lock(g_rt_ao_mutex);
    if (g_rt_ao_copy == 0 || g_rt_ao_copy_frame.load() != g_frame.load() + 1) return false;
    in.full = reinterpret_cast<ID3D12Resource*>(g_rt_ao_copy.handle);
    in.full_format =
        static_cast<DXGI_FORMAT>(format_to_default_typed(dev->get_resource_desc(g_rt_ao_copy).texture.format));
  }
  if (!ok || in.screen[2] == 0.0f || dev->get_resource_desc(dev->get_resource_from_view(state->render_targets[0]))
                                          .texture.format != format::r8_unorm)
    return false;
  if (!g_ao_upscale.Run(reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native()), in)) return false;
  ++g_ao_upscales;
  RestoreTaaState(cmd_list, data);
  return true;
}

// The game's motion blur ran in the last second (the first frame after it is turned on keeps the camera's motion).
bool BlurRunning() {
  const uint64_t last = g_blur_frame.load();
  return last != 0 && g_frame.load() - last < 60;
}

// Object-only motion blur: the camera pass's output, copied right after it draws (it draws here, then the copy).
bool CameraMotionDraw(command_list* cmd_list, uint32_t vertex_count, uint32_t instance_count, uint32_t first_vertex,
                      uint32_t first_instance) {
  auto* const state = cmd_list->get_private_data<state_tracking>();
  device* const dev = cmd_list->get_device();
  if (state == nullptr || state->render_targets.empty()) return false;
  const resource target = dev->get_resource_from_view(state->render_targets[0]);
  if (target == 0 || dev->get_resource_desc(target).texture.format != format::r16g16_float) return false;
  if (!g_object_blur.ready()) {
    if (g_object_blur_failed.load()) return false;
    if (!g_object_blur.Init(reinterpret_cast<ID3D12Device*>(dev->get_native()), &g_shared_srv_ring)) {
      g_object_blur_failed = true;
      Log(reshade::log::level::error, "Object motion blur unavailable: " + g_object_blur.status());
      return false;
    }
    Log(reshade::log::level::info, "Object motion blur on.");
  }
  auto* const native = reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native());
  native->DrawInstanced(vertex_count, instance_count, first_vertex, first_instance);
  uint32_t copy_w = 0, copy_h = 0;
  if (!state->viewports.empty() && state->viewports[0].width >= 1.0f && state->viewports[0].height >= 1.0f) {
    copy_w = static_cast<uint32_t>(std::ceil(state->viewports[0].x + state->viewports[0].width));
    copy_h = static_cast<uint32_t>(std::ceil(state->viewports[0].y + state->viewports[0].height));
  }
  g_object_blur.RecordCameraCopy(native, reinterpret_cast<ID3D12Resource*>(target.handle), copy_w, copy_h,
                                 g_frame.load(std::memory_order_relaxed));
  return true;
}

// Object-only motion blur: at the TAA, the blur's motion texture (the motion prep's source) without the camera.
// Returns true if GPU state was modified.
bool ObjectBlurTransform(command_list* cmd_list, const CmdData& data) {
  std::lock_guard resource_lock(g_resource_cache_mutex);
  device* const dev = cmd_list->get_device();
  const resource full = BoundResource(cmd_list, shader_stage::pixel, 3);  // g_MoveTex
  const uint64_t blur_motion = g_motion_src.load();
  if (!g_object_blur.ready() || full == 0 || blur_motion == 0 || blur_motion == full.handle) return false;
  const resource_usage usage = WatchedUsage(blur_motion);
  if (usage == resource_usage::undefined) return false;
  SceneParams scene;
  if (data.scene_valid) {
    scene = data.scene;
  } else {
    std::lock_guard lock(g_scene_mutex);
    scene = g_scene;
  }
  const resource_desc fd = dev->get_resource_desc(full);
  uint32_t width = fd.texture.width, height = fd.texture.height;
  if (scene.width >= 1.0f && scene.height >= 1.0f) {
    width = std::min(width, static_cast<uint32_t>(scene.width));
    height = std::min(height, static_cast<uint32_t>(scene.height));
  }
  return g_object_blur.RecordTransform(reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native()),
                                       reinterpret_cast<ID3D12Resource*>(full.handle),
                                       reinterpret_cast<ID3D12Resource*>(blur_motion), ToD3D12(usage), width, height);
}

struct ClonedUiTables {
  bool ok = false;
  ID3D12RootSignature* root_signature = nullptr;
  ID3D12DescriptorHeap* srv_heap = nullptr;
  ID3D12DescriptorHeap* sampler_heap = nullptr;
  uint32_t table_count = 0;
  D3D12_GPU_DESCRIPTOR_HANDLE tables[16] = {};
  bool bound[16] = {};
};

// Clones GXSimple_BlendUI's CBV/SRV descriptor tables into g_shared_srv_ring with pixel t1 (UIScene) replaced by
// `dummy_ui` (1x1 transparent {0, 0, 0, 1}), so the HUD-less composite draws directly without copying or clearing UI.
bool CloneBlendUiTables(command_list* cmd_list, ID3D12Resource* dummy_ui, ClonedUiTables* out) {
  if (!g_shared_srv_ring.ready() || dummy_ui == nullptr || out == nullptr) return false;
  device* const dev = cmd_list->get_device();
  auto* const state = cmd_list->get_private_data<state_tracking>();
  auto* const descriptors = dev->get_private_data<erdlss::Descriptors>();
  if (state == nullptr || descriptors == nullptr) return false;
  const auto it = state->descriptor_tables.find(shader_stage::all_graphics);
  if (it == state->descriptor_tables.end() || it->second.first == 0) return false;
  const std::vector<erdlss::Descriptors::ParamInfo> params = descriptors->Params(it->second.first);
  const size_t limit = std::min(params.size(), it->second.second.size());
  if (limit == 0 || limit > 16) return false;
  auto* const native_dev = reinterpret_cast<ID3D12Device*>(dev->get_native());
  const UINT sampler_inc = native_dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);

  uint32_t table_sizes[16] = {};
  bool is_srv_table[16] = {};
  uint32_t total_descs = 0;
  bool found_ui_slot = false;
  for (size_t p = 0; p < limit; ++p) {
    const descriptor_table dt = it->second.second[p];
    if (dt == 0) continue;
    if (params[p].type != pipeline_layout_param_type::descriptor_table &&
        params[p].type != pipeline_layout_param_type::descriptor_table_with_flags)
      continue;
    if (params[p].ranges.empty()) continue;
    if (params[p].ranges[0].type == descriptor_type::sampler ||
        params[p].ranges[0].type == descriptor_type::sampler_with_resource_view) {
      descriptor_heap heap = {0};
      uint32_t sampler_offset = 0;
      dev->get_descriptor_heap_offset(dt, 0, 0, &heap, &sampler_offset);
      if (heap == 0) return false;
      auto* const sh = reinterpret_cast<ID3D12DescriptorHeap*>(heap.handle);
      if (out->sampler_heap == nullptr)
        out->sampler_heap = sh;
      else if (out->sampler_heap != sh)
        return false;
      out->tables[p].ptr = sh->GetGPUDescriptorHandleForHeapStart().ptr + static_cast<UINT64>(sampler_offset) * sampler_inc;
      out->bound[p] = true;
      continue;
    }
    uint32_t max_end = 0;
    for (const descriptor_range& r : params[p].ranges) {
      if (r.count == UINT32_MAX || r.count > 64) return false;
      if (r.type != descriptor_type::constant_buffer && r.type != descriptor_type::shader_resource_view) return false;
      max_end = std::max(max_end, r.binding + r.count);
      if ((r.visibility & shader_stage::pixel) != 0 && r.type == descriptor_type::shader_resource_view &&
          r.dx_register_space == 0 && r.dx_register_index <= 1 && r.dx_register_index + r.count > 1)
        found_ui_slot = true;
    }
    if (max_end == 0 || total_descs + max_end > 128) return false;
    table_sizes[p] = max_end;
    is_srv_table[p] = true;
    total_descs += max_end;
  }
  if (!found_ui_slot || total_descs == 0) return false;

  const erdlss::SharedSrvRing::Allocation alloc = g_shared_srv_ring.Allocate(total_descs);
  if (alloc.heap == nullptr) return false;
  uint32_t cursor = 0;
  for (size_t p = 0; p < limit; ++p) {
    if (!is_srv_table[p]) continue;
    descriptor_heap game_heap = {0};
    uint32_t game_base = 0;
    dev->get_descriptor_heap_offset(it->second.second[p], 0, 0, &game_heap, &game_base);
    if (game_heap == 0) return false;
    out->tables[p].ptr = alloc.gpu.ptr + static_cast<UINT64>(cursor) * alloc.increment;
    out->bound[p] = true;
    for (const descriptor_range& r : params[p].ranges) {
      for (uint32_t k = 0; k < r.count; ++k) {
        const D3D12_CPU_DESCRIPTOR_HANDLE dst_cpu = {
            alloc.cpu.ptr + static_cast<SIZE_T>(cursor + r.binding + k) * alloc.increment};
        if ((r.visibility & shader_stage::pixel) != 0 && r.type == descriptor_type::shader_resource_view &&
            r.dx_register_space == 0 && r.dx_register_index + k == 1) {
          D3D12_SHADER_RESOURCE_VIEW_DESC sv = {};
          sv.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
          sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
          sv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
          sv.Texture2D.MipLevels = 1;
          native_dev->CreateShaderResourceView(dummy_ui, &sv, dst_cpu);
          continue;
        }
        const uint32_t src_slot = game_base + r.binding + k;
        if (r.type == descriptor_type::constant_buffer) {
          const buffer_range br = descriptors->Buffer(game_heap, src_slot);
          if (br.buffer != 0 && br.size > 0) {
            D3D12_CONSTANT_BUFFER_VIEW_DESC cbv = {};
            cbv.BufferLocation =
                reinterpret_cast<ID3D12Resource*>(br.buffer.handle)->GetGPUVirtualAddress() + br.offset;
            cbv.SizeInBytes = static_cast<UINT>((br.size + 255u) & ~255u);
            native_dev->CreateConstantBufferView(&cbv, dst_cpu);
          } else {
            native_dev->CreateConstantBufferView(nullptr, dst_cpu);
          }
        } else {
          const resource_view rv = descriptors->View(game_heap, src_slot);
          const resource res = rv != 0 ? dev->get_resource_from_view(rv) : resource{0};
          D3D12_SHADER_RESOURCE_VIEW_DESC sv = {};
          sv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
          if (res == 0) {
            sv.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
            sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
            sv.Texture2D.MipLevels = 1;
            native_dev->CreateShaderResourceView(nullptr, &sv, dst_cpu);
          } else {
            const resource_view_desc vd = dev->get_resource_view_desc(rv);
            if (vd.format == format::unknown) return false;
            sv.Format = static_cast<DXGI_FORMAT>(vd.format);
            switch (vd.type) {
              case resource_view_type::texture_2d:
                if (vd.texture.levels == 0) return false;
                sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
                sv.Texture2D.MostDetailedMip = vd.texture.first_level;
                sv.Texture2D.MipLevels = vd.texture.levels;
                break;
              case resource_view_type::texture_2d_array:
                if (vd.texture.levels == 0 || vd.texture.layers == 0) return false;
                sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
                sv.Texture2DArray.MostDetailedMip = vd.texture.first_level;
                sv.Texture2DArray.MipLevels = vd.texture.levels;
                sv.Texture2DArray.FirstArraySlice = vd.texture.first_layer;
                sv.Texture2DArray.ArraySize = vd.texture.layers;
                break;
              case resource_view_type::texture_3d:
                if (vd.texture.levels == 0) return false;
                sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE3D;
                sv.Texture3D.MostDetailedMip = vd.texture.first_level;
                sv.Texture3D.MipLevels = vd.texture.levels;
                break;
              case resource_view_type::texture_cube:
                if (vd.texture.levels == 0) return false;
                sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBE;
                sv.TextureCube.MostDetailedMip = vd.texture.first_level;
                sv.TextureCube.MipLevels = vd.texture.levels;
                break;
              case resource_view_type::texture_1d:
                if (vd.texture.levels == 0) return false;
                sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE1D;
                sv.Texture1D.MostDetailedMip = vd.texture.first_level;
                sv.Texture1D.MipLevels = vd.texture.levels;
                break;
              case resource_view_type::texture_2d_multisample:
                sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DMS;
                break;
              default:
                return false;
            }
            native_dev->CreateShaderResourceView(reinterpret_cast<ID3D12Resource*>(res.handle), &sv, dst_cpu);
          }
        }
      }
    }
    cursor += table_sizes[p];
  }
  out->root_signature = reinterpret_cast<ID3D12RootSignature*>(it->second.first.handle);
  out->srv_heap = alloc.heap;
  out->table_count = static_cast<uint32_t>(limit);
  out->ok = true;
  return true;
}

// DLSS Frame Generation's UI inputs at the game's final composite (GXSimple_BlendUI: the UI layer UIScene over the
// finished scene, into the back buffer): the composite drawn once more without the UI into frame generation's own
// target, and the UI's alpha. The game's draw then follows as usual.
void CaptureUi(command_list* cmd_list, const CmdData& data, uint32_t vertex_count, uint32_t instance_count,
               uint32_t first_vertex, uint32_t first_instance) {
  auto* const state = cmd_list->get_private_data<state_tracking>();
  if (state == nullptr || state->render_targets.size() != 1 || state->render_targets[0] == 0) return;
  device* const dev = cmd_list->get_device();
  resource ui = {0};
  resource_usage usage = resource_usage::undefined;
  {
    std::lock_guard resource_lock(g_resource_cache_mutex);
    ui = BoundResource(cmd_list, shader_stage::pixel, 1);  // UIScene
    if (ui == 0) return;
    Watch(ui.handle);  // its state is known from the game's next barrier on
    usage = WatchedUsage(ui.handle);
  }
  const resource target = dev->get_resource_from_view(state->render_targets[0]);
  if (usage == resource_usage::undefined || target == 0) return;
  const resource_desc td = dev->get_resource_desc(target);
  const format view_format = dev->get_resource_view_desc(state->render_targets[0]).format;
  auto* const native = reinterpret_cast<ID3D12GraphicsCommandList*>(cmd_list->get_native());
  auto* const ui_texture = reinterpret_cast<ID3D12Resource*>(ui.handle);
  const D3D12_RESOURCE_STATES ui_state = ToD3D12(usage);

  // Try the zero-copy path first (clone GXSimple_BlendUI's tables with a 1x1 transparent dummy at t1); fall back to
  // backing up and clearing UIScene if the composite layout has unexpected descriptors.
  ID3D12Resource* const dummy_ui = g_fg.DummyUi();
  if (dummy_ui == nullptr) return;
  ClonedUiTables cloned;
  const bool use_backup = !CloneBlendUiTables(cmd_list, dummy_ui, &cloned);

  D3D12_CPU_DESCRIPTOR_HANDLE hudless = {};
  if (!g_fg.BeginUi(native, ui_texture, ui_state, static_cast<DXGI_FORMAT>(view_format), td.texture.width,
                    td.texture.height, &hudless, use_backup))
    return;
  const D3D12_CPU_DESCRIPTOR_HANDLE dsv = {static_cast<SIZE_T>(state->depth_stencil.handle)};
  if (!use_backup) {
    if (cloned.sampler_heap != nullptr) {
      ID3D12DescriptorHeap* heaps[2] = {cloned.srv_heap, cloned.sampler_heap};
      native->SetDescriptorHeaps(2, heaps);
    } else if (cloned.srv_heap != g_fg.ui_srv_heap()) {
      native->SetDescriptorHeaps(1, &cloned.srv_heap);
    }
    if (cloned.root_signature != nullptr) native->SetGraphicsRootSignature(cloned.root_signature);
    for (uint32_t p = 0; p < cloned.table_count; ++p)
      if (cloned.bound[p]) native->SetGraphicsRootDescriptorTable(p, cloned.tables[p]);
    if (data.current != 0) native->SetPipelineState(reinterpret_cast<ID3D12PipelineState*>(data.current.handle));
    native->OMSetRenderTargets(1, &hudless, FALSE, state->depth_stencil != 0 ? &dsv : nullptr);
    native->DrawInstanced(vertex_count, instance_count, first_vertex, first_instance);
    g_fg.EndUi(native, ui_texture, ui_state);
    RestoreState(cmd_list, data);
    RestoreTargets(cmd_list);
  } else {
    RestoreState(cmd_list, data);
    native->OMSetRenderTargets(1, &hudless, FALSE, state->depth_stencil != 0 ? &dsv : nullptr);
    native->DrawInstanced(vertex_count, instance_count, first_vertex, first_instance);
    g_fg.EndUi(native, ui_texture, ui_state);
    RestoreTargets(cmd_list);
  }
}

bool OnDraw(command_list* cmd_list, uint32_t vertex_count, uint32_t instance_count, uint32_t first_vertex,
            uint32_t first_instance) {
  auto* const data = cmd_list->get_private_data<CmdData>();
  if (data == nullptr) return false;
  SignList(cmd_list, *data, true);
  ProfileWork(cmd_list, *data, 1);
  if (g_burst_armed.load()) CheckBurst(PipelineName(data->current.handle));
  // Object-only motion blur only while the game's motion blur runs (its passes are skipped when it is off).
  if (data->pass == Pass::kMotionBlur) g_blur_frame = g_frame.load();
  if (data->pass == Pass::kCameraMotion && g_config.object_blur && BlurRunning() &&
      CameraMotionDraw(cmd_list, vertex_count, instance_count, first_vertex, first_instance))
    return true;
  if (data->pass == Pass::kLightDir && g_config.enabled && g_config.ray_reconstruction && g_nvidia_ready &&
      g_dlss.rr_available() && RayTracingActive())
    MakeRrGuides(cmd_list, *data);
  if (data->pass == Pass::kAoReproj && RawMode() == 2)
    EditBoundConstants(cmd_list, shader_stage::pixel, 2, 240, 1, [](float* v) {
      if (v[0] == 0.0f) return false;
      v[0] = 0.0f;  // g_vPrevFrameStrengh.x: no history
      return true;
    });
  if (data->pass == Pass::kAoUpscale && (RawMode() == 2 || OurAoActive()) && StochasticAoUpscale(cmd_list, *data))
    return true;
  if (data->pass == Pass::kMotionPrep) {
    std::lock_guard resource_lock(g_resource_cache_mutex);
    data->depth = BoundResource(cmd_list, shader_stage::pixel, 0);       // g_StencilTexForCopy
    data->depth_copy = BoundResource(cmd_list, shader_stage::pixel, 2);  // g_DepthTex
    if (data->depth != 0) g_depth = data->depth.handle;
    if (data->depth_copy != 0) g_depth_copy = data->depth_copy.handle;
    if (g_config.render_scale < 1.0f || g_config.object_blur || g_config.frame_generation != 0) {
      // The scene's motion (g_MoveTex, R16G16_FLOAT), which the motion blur reads after the TAA. The depth buffers'
      // states are tracked from here on for the stretch and frame generation.
      for (uint32_t reg = 0; reg < 4; ++reg) {
        const resource r = BoundResource(cmd_list, shader_stage::pixel, reg);
        if (r != 0 && cmd_list->get_device()->get_resource_desc(r).texture.format == format::r16g16_float) {
          g_motion_src = r.handle;
          Watch(r.handle);
          break;
        }
      }
      Watch(data->depth.handle);
      Watch(data->depth_copy.handle);
    }
    return false;
  }
  if (BeforeTaaList(*data)) {
    if (data->pass == Pass::kDepthHalf && SsrWanted()) NoteHalfDepth(cmd_list);
    if (data->pass == Pass::kSsrConvert) StartSsrChain(cmd_list, *data);
    if ((data->pass == Pass::kSsrDown || data->pass == Pass::kSsrBlur) &&
        SsrMipDraw(cmd_list, *data, [&](ID3D12GraphicsCommandList* native) {
          native->DrawInstanced(vertex_count, instance_count, first_vertex, first_instance);
        }))
      return true;
  }
  if (data->pass == Pass::kTaa && vertex_count == 3 && instance_count == 1) {
    data->has_taa = true;
    if (g_passlog_frame.load() != 0) LogPass(cmd_list, *data);
    float screen[2] = {1, 1};
    ObserveTaaResolution(cmd_list, screen);
    bool taa_dirty = false;
    if ((g_config.wind_motion || g_config.npc_motion) && g_wind_ready.load())
      taa_dirty |= ResolveWind(cmd_list, *data);
    if (g_config.wind_motion && g_port_ready.load()) taa_dirty |= MergeWind(cmd_list, *data);
    if (g_config.object_blur && BlurRunning())
      taa_dirty |= ObjectBlurTransform(cmd_list, *data);  // before ReplaceTaa's stretch
    if (g_dump_remaining.load() > 0) DumpTaaInputs(cmd_list);
    return ReplaceTaa(cmd_list, *data, screen, taa_dirty);
  }
  DrawFix fix;
  if (data->post_fix) CorrectPostPass(cmd_list, *data, false, &fix);
  if ((fix.viewport || fix.scissor) &&
      DualDraw(cmd_list, *data, fix, [&](ID3D12GraphicsCommandList* native) {
        native->DrawInstanced(vertex_count, instance_count, first_vertex, first_instance);
      })) {
    OnPostPass(cmd_list, *data);
    return true;
  }
  // Its target is the TAA's input, which already holds the image after a pass-through.
  if (data->pass == Pass::kSharpen && data->taa_passthrough) return true;
  if (data->pass == Pass::kSharpen && data->dlss_applied && vertex_count == 3 && instance_count == 1) {
    if (!g_config.game_sharpening) return SkipSharpen(cmd_list);
    SetSharpenStrength(cmd_list, g_config.sharpen_strength);
  }
  OnPostPass(cmd_list, *data);
  if (data->pass == Pass::kToneMap && !g_config.chromatic_aberration) RemoveChromaticAberration(cmd_list);
  if (data->pass == Pass::kBlendUi && instance_count == 1 && g_fg.attached() && !g_upscale_at_composite)
    CaptureUi(cmd_list, *data, vertex_count, instance_count, first_vertex, first_instance);
  return false;
}

// Ray tracing (docs/raytracing.md; captures er117_rtmax_*). With the game's ray tracing on, every frame re-animates
// the swaying vegetation and the skinned characters in compute ("..._Animation" shaders) for the ray tracing scene and
// refits their bottom-level acceleration structures (about 200 refits, in groups: a few animation dispatches, then the
// refit), rebuilds the top level, traces two DispatchRays (AO at half size, shadows at full size; both follow the
// render scale) and denoises the shadows (GXRtPost_*: a temporal pass with 90% history, then a-trous filters).
// Development switches: skip parts to measure their cost, refit each structure only every Nth frame, and lengthen the
// shadow denoiser's history (a long jitter cycle makes the 10-frame history boil on grass).
std::atomic<uint32_t> g_rt_skip{0};         // remote "rtskip <mask>": 1 animation dispatches, 2 refits, 4 DispatchRays
std::atomic<float> g_rt_feedback{0.0f};     // remote "rtfeedback <weight>": the denoiser's history weight, 0 = game's
std::atomic<int> g_rt_constrain{-1};        // remote "rtconstrain 0|1|-1": its neighborhood clamp, -1 = game's (1)
// remote "rtraw on|off": the denoiser passes pass their input through (no history, no a-trous blend), so lighting
// gets the raw ray traced shadows and AO, as Ray Reconstruction wants them. rtskip 8 skips the denoiser dispatches
// altogether (their outputs keep the last values; for measuring their cost).
std::atomic<bool> g_rt_raw{false};
// remote "rrraw none|shadows|all": what the game's denoiser passes through while RR runs. The shadows are traced at
// the render size, the AO at half of it and upscaled afterwards, so raw AO reaches RR as 2x2 blocks of noise, which RR
// cannot tell from detail; "shadows" keeps the game's AO denoiser (the half-size pass and the a-trous filters). "all"
// also turns off the AO chain's own temporal pass (ScreenSpaceAO2_SeparatedReProj: g_vPrevFrameStrengh.x, the
// history weight, at cbSSAOParam2 byte 240) and replaces its upscale with a stochastic one (ao_upscale.hlsl). In
// grass the 4 half-size neighbors differ strongly, so picking one at random is noise of its own that more AO rays
// do not remove: "shadows" is the default until the AO is traced at full size (docs/raytracing.md).
std::atomic<int> g_rr_raw_mode{1};
int RawMode() { return g_rt_raw.load() ? 2 : RrProcessingActive() ? g_rr_raw_mode.load() : 0; }
bool RawDenoise() { return RawMode() != 0; }
std::atomic<uint64_t> g_rt_anim{0}, g_rt_refits{0}, g_rt_skipped{0}, g_rt_rays{0}, g_rt_tlas{0}, g_rt_edits{0};
std::atomic<uint64_t> g_rt_mismatches{0};  // refits whose schedule disagreed with their animation dispatches
std::atomic<uint64_t> g_rt_denoise{0};    // denoiser dispatches seen
std::atomic<uint64_t> g_rt_edit_fail[7];  // where the denoiser edit stopped (EditBoundConstants `step`)

// Refit schedule by distance (remote "rtdist <near> <far>", near 0 = off): objects nearer than `near` metres are
// refit every frame, up to `far` every Nth frame (rtrefit), beyond that every 2Nth (at most 8). The distances come
// from the last top-level build: its instances (64-byte D3D12_RAYTRACING_INSTANCE_DESC in an upload buffer; the
// transforms share the map's coordinates with SC_CameraPos) give each bottom-level structure's nearest distance.
std::shared_mutex g_blas_mutex;
std::unordered_map<uint64_t, float> g_blas_distance;     // bottom-level GPU address -> nearest instance distance^2
std::unordered_map<uint64_t, uint32_t> g_group_interval;  // (list kind, refit group) -> last interval
std::atomic<uint64_t> g_rt_dist_hits{0}, g_rt_dist_misses{0};
std::atomic<uint32_t> g_rt_buckets[3];  // structures near / middle / far at the last top-level build

uint32_t RefitInterval(uint64_t blas_address) {
  const uint32_t every = g_rt_refit_every.load(std::memory_order_relaxed);
  const float near_m = g_rt_near.load(std::memory_order_relaxed), far_m = g_rt_far.load(std::memory_order_relaxed);
  if (near_m <= 0.0f || blas_address == 0) return every;
  float dist2 = 0;
  {
    std::shared_lock lock(g_blas_mutex);
    const auto it = g_blas_distance.find(blas_address);
    if (it == g_blas_distance.end()) {
      ++g_rt_dist_misses;
      return every;
    }
    dist2 = it->second;
  }
  ++g_rt_dist_hits;
  if (dist2 < near_m * near_m) return 1;
  if (dist2 < far_m * far_m) return every;
  return (std::min)(every * 2, 8u);
}

uint64_t GroupKey(uint64_t signature, uint32_t group) { return (signature * 0x9E3779B97F4A7C15ull) ^ group; }

// The animation dispatches come before the refit they feed, so they follow the interval this group had last frame.
uint32_t PredictedInterval(uint64_t signature, uint32_t group) {
  std::shared_lock lock(g_blas_mutex);
  const auto it = g_group_interval.find(GroupKey(signature, group));
  return it == g_group_interval.end() ? 1u : it->second;
}

bool SkipThisFrame(uint32_t interval, uint32_t group) {
  return interval > 1 && (group + g_frame.load()) % interval != 0;
}

// The game's large upload buffers (its per-frame constant and instance ring) by GPU address, for build inputs whose
// address ReShade does not resolve to a resource (it then passes resource 0 and the address as the offset).
struct UploadBuffer {
  uint64_t address = 0, size = 0;
  resource buffer = {0};
};
std::mutex g_upload_mutex;
std::vector<UploadBuffer> g_upload_buffers;

void OnInitResource(device*, const resource_desc& desc, const subresource_data*, resource_usage, resource res) {
  if (desc.type != resource_type::buffer || desc.heap != memory_heap::upload || desc.buffer.size < (64u << 10))
    return;
  auto* const native = reinterpret_cast<ID3D12Resource*>(res.handle);
  if (native == nullptr) return;
  std::lock_guard lock(g_upload_mutex);
  g_upload_buffers.push_back({native->GetGPUVirtualAddress(), desc.buffer.size, res});
}

void OnDestroyResource(device* dev, resource res) {
  {
    std::lock_guard lock(g_upload_mutex);
    std::erase_if(g_upload_buffers, [res](const UploadBuffer& b) { return b.buffer == res; });
  }
  if (res == 0) return;
  {
    std::lock_guard lock(g_stencil_views_mutex);
    const auto it = g_stencil_views.find(res.handle);
    if (it != g_stencil_views.end()) {
      if (dev != nullptr) dev->destroy_resource_view(it->second);
      g_stencil_views.erase(it);
    }
  }
  std::lock_guard lock(g_resource_cache_mutex);
  bool invalidated = false;
  for (auto* cached : {&g_depth, &g_depth_copy, &g_motion_src, &g_emissive, &g_half_depth, &g_taa_source}) {
    uint64_t expected = res.handle;
    invalidated |= cached->compare_exchange_strong(expected, 0);
  }
  {
    std::lock_guard watched_lock(g_watched_mutex);
    for (Watched& w : g_watched) {
      if (w.res.load(std::memory_order_relaxed) == res.handle) {
        w.res.store(0, std::memory_order_relaxed);
        w.usage.store(0, std::memory_order_relaxed);
      }
    }
  }
  bool ssr = false;
  for (auto* cached : {&g_ssr_reflection, &g_ssr_blur, &g_ssr_linear}) {
    uint64_t expected = res.handle;
    ssr |= cached->compare_exchange_strong(expected, 0);
  }
  if (ssr) g_ssr_chain = false;
  {
    std::lock_guard sources_lock(g_ssr_sources_mutex);
    std::erase_if(g_ssr_depth_sources, [res](const auto& entry) {
      return entry.first == res.handle || entry.second == res.handle;
    });
  }
  if (invalidated) {
    g_rr_active = false;
    g_reset = true;
  }
}

// The buffer and offset of `size` bytes at `buffer`/`offset` as ReShade passed them, or false.
bool ResolveUpload(resource* buffer, uint64_t* offset, uint64_t size) {
  if (*buffer != 0) return true;
  std::lock_guard lock(g_upload_mutex);
  for (const UploadBuffer& b : g_upload_buffers)
    if (*offset >= b.address && *offset + size <= b.address + b.size) {
      *buffer = b.buffer;
      *offset -= b.address;
      return true;
    }
  return false;
}

std::atomic<uint64_t> g_rt_instance_reads{0}, g_rt_instance_fails{0};

void UpdateBlasDistances(device* dev, const acceleration_structure_build_input& in) {
  const float near_m = g_rt_near.load(std::memory_order_relaxed), far_m = g_rt_far.load(std::memory_order_relaxed);
  if (near_m <= 0.0f || in.type != acceleration_structure_build_input_type::instances ||
      in.instances.array_of_pointers || in.instances.count == 0 || in.instances.count > 65536)
    return;
  float camera[3];
  {
    std::lock_guard lock(g_camera_mutex);
    if (!g_camera_valid) return;
    std::memcpy(camera, g_camera_pos, sizeof(camera));
  }
  const size_t bytes = size_t{in.instances.count} * 64;
  resource buffer = in.instances.buffer;
  uint64_t offset = in.instances.offset;
  void* mapped = nullptr;
  if (!ResolveUpload(&buffer, &offset, bytes) ||
      !dev->map_buffer_region(buffer, offset, bytes, map_access::read_only, &mapped) || mapped == nullptr) {
    ++g_rt_instance_fails;
    return;
  }
  static std::mutex scratch_mutex;
  static std::vector<uint8_t> copy;
  static std::unordered_map<uint64_t, float> next;
  std::lock_guard scratch_lock(scratch_mutex);
  copy.resize(bytes);
  std::memcpy(copy.data(), mapped, bytes);
  dev->unmap_buffer_region(buffer);
  ++g_rt_instance_reads;
  next.clear();
  if (next.bucket_count() < in.instances.count) next.reserve(in.instances.count);
  uint32_t buckets[3] = {};
  const float near2 = near_m * near_m, far2 = far_m * far_m;
  for (uint32_t i = 0; i < in.instances.count; ++i) {
    const uint8_t* d = copy.data() + size_t{i} * 64;
    float m[12];
    uint64_t address = 0;
    std::memcpy(m, d, sizeof(m));
    std::memcpy(&address, d + 56, sizeof(address));
    if (address == 0) continue;
    const float dx = m[3] - camera[0], dy = m[7] - camera[1], dz = m[11] - camera[2];
    const float dist2 = dx * dx + dy * dy + dz * dz;
    const auto [it, inserted] = next.try_emplace(address, dist2);
    if (!inserted && dist2 < it->second) it->second = dist2;
  }
  for (const auto& [address, dist2] : next) ++buckets[dist2 < near2 ? 0 : dist2 < far2 ? 1 : 2];
  for (int i = 0; i < 3; ++i) g_rt_buckets[i].store(buckets[i], std::memory_order_relaxed);
  std::unique_lock lock(g_blas_mutex);
  g_blas_distance.swap(next);
}

bool OnDispatch(command_list* cmd_list, uint32_t, uint32_t, uint32_t) {
  auto* const data = cmd_list->get_private_data<CmdData>();
  if (data == nullptr) return false;
  SignList(cmd_list, *data, false);
  ProfileWork(cmd_list, *data, 2);
  if (data->post_fix) CorrectPostPass(cmd_list, *data, true);
  const uint16_t flags = data->pipe_flags;
  if ((flags & (kPipeAnim | kPipeRtPost)) == 0) return false;
  if ((flags & kPipeAnim) != 0) {
    ++g_rt_anim;
    // Skinned characters (C[...]_Animation_Skin, P[ChrCustomize]..._Skin) are refit every frame: a stale copy of the
    // player shadows the real one when they move. Vegetation can wait.
    if ((flags & kPipeAnimSkin) != 0) data->rt_group_keep = true;
    if (g_rt_skip.load(std::memory_order_relaxed) & 1) return true;
    if (!data->rt_group_keep && SkipThisFrame(PredictedInterval(data->signature, data->rt_group), data->rt_group)) {
      data->rt_group_anim_skipped = true;
      return true;
    }
    data->rt_group_animated = true;
  } else if ((g_rt_skip.load(std::memory_order_relaxed) & 8) && (flags & kPipeRtPost) != 0) {
    return true;
  } else if (RawMode() == 2 && (flags & kPipeRtAtrous) != 0) {
    // g_denoiseParam (b0): blendWeight at byte 136 (1 and 0.4 in the game's two passes); 0 keeps the input
    EditBoundConstants(cmd_list, shader_stage::compute, 0, 136, 1, [](float* v) {
      if (v[0] == 0.0f) return false;
      v[0] = 0.0f;
      return true;
    });
  } else if ((flags & kPipeRtVarShadow) != 0) {
    ++g_rt_denoise;
    // g_denoiseParam (b0) starts with TextureRect (uint2): the render size for the shadows, half of it for the AO.
    bool shadows = true;
    if (RawMode() == 1)
      EditBoundConstants(cmd_list, shader_stage::compute, 0, 0, 1, [&shadows](float* v) {
        uint32_t width = 0;
        std::memcpy(&width, v, sizeof(width));
        shadows = width + 4 >= g_input_width.load();
        return false;
      });
    const bool pass_raw = RawMode() == 2 || (RawMode() == 1 && shadows);
    const float weight = pass_raw ? 0.0001f : g_rt_feedback.load();
    const int constrain = pass_raw ? 0 : g_rt_constrain.load();
    // g_denoiseParam (b0): int enableConstrain at byte 16, int denoiseWidth at 20, float feedbackWeight at 24
    if (weight > 0.0f || constrain >= 0) {
      int step = 0;
      const bool raw = pass_raw;
      if (EditBoundConstants(cmd_list, shader_stage::compute, 0, 16, 3, [weight, constrain, raw](float* v) {
            if (v[2] <= 0.0f || v[2] >= 1.0f) return false;  // not the layout this expects
            if (weight > 0.0f) v[2] = weight;
            if (constrain >= 0) {
              const int32_t value = constrain;
              std::memcpy(&v[0], &value, sizeof(value));
            }
            if (raw) {
              const int32_t width = 0;  // denoiseWidth: no spatial filter either
              std::memcpy(&v[1], &width, sizeof(width));
            }
            return true;
          }, &step))
        ++g_rt_edits;
      else if (++g_rt_edit_fail[std::clamp(step, 0, 6)] == 1) {
        std::string keys;
        if (auto* const state = cmd_list->get_private_data<state_tracking>())
          for (const auto& entry : state->descriptor_tables) keys += " " + std::to_string(uint32_t(entry.first));
        Log(reshade::log::level::warning, "Denoiser edit stopped at step " + std::to_string(step) +
                                              "; descriptor table stages tracked:" + keys);
      }
    }
  }
  return false;
}

bool OnBuildAccelerationStructure(command_list* cmd_list, acceleration_structure_type type,
                                  acceleration_structure_build_flags, uint32_t input_count,
                                  const acceleration_structure_build_input* inputs, resource, uint64_t, resource_view,
                                  resource_view dest, acceleration_structure_build_mode mode) {
  if (auto* const data = cmd_list->get_private_data<CmdData>()) ProfileWork(cmd_list, *data, 4);
  if (type == acceleration_structure_type::top_level) {
    ++g_rt_tlas;
    if (input_count == 1 && inputs != nullptr) UpdateBlasDistances(cmd_list->get_device(), inputs[0]);
    return false;
  }
  auto* const data = cmd_list->get_private_data<CmdData>();
  if (data == nullptr) return false;
  const uint32_t group = data->rt_group++;
  const bool keep = data->rt_group_keep;
  const bool animated = data->rt_group_animated, anim_skipped = data->rt_group_anim_skipped;
  data->rt_group_keep = data->rt_group_animated = data->rt_group_anim_skipped = false;
  if (mode != acceleration_structure_build_mode::update) return false;  // only refits can wait
  ++g_rt_refits;
  // D3D12: an acceleration structure's view is its GPU address (reshade_api_resource.hpp).
  const uint32_t interval = keep ? 1u : RefitInterval(dest.handle);
  const uint64_t gkey = GroupKey(data->signature, group);
  bool changed = true;
  {
    std::shared_lock rlock(g_blas_mutex);
    const auto it = g_group_interval.find(gkey);
    if (it != g_group_interval.end() && it->second == interval) changed = false;
  }
  if (changed) {
    std::unique_lock wlock(g_blas_mutex);
    g_group_interval[gkey] = interval;
  }
  bool skip = SkipThisFrame(interval, group);
  // The animation dispatches decided with last frame's interval; when this one differs, the refit still follows them.
  if (animated || anim_skipped) {
    const bool follow = anim_skipped && !animated;
    if (follow != skip) ++g_rt_mismatches;
    skip = follow;
  }
  if ((g_rt_skip.load() & 2) || skip) {
    ++g_rt_skipped;
    return true;
  }
  return false;
}

// The ray generation shaders (GXRayGen_dirLightShadow, GXRayGen_ao) draw their random numbers with a sin hash of
// (pixel / size + frameRandom), frameRandom at byte 240 of g_sceneCB (cb0 of the global root signature). Ray
// Reconstruction needs fresh noise every frame; remote "rtrandom log" records frameRandom over 64 frames,
// "rtrandom free" replaces it with a new random value every frame, "rtrandom game" leaves it.
std::atomic<int> g_rt_random_mode{0};  // 0 game's, 1 free (a hash of the frame number)
// Rays per pixel: l_rayGenCB starts with uint aoSampleCount and uint dirLightShadowSampleCount. It is a local
// constant buffer: its GPU address sits in the ray generation record of the shader table, after the 32-byte shader
// identifier. Remote "rtsamples <ao> <shadow>" (0 = the game's) raises them for Ray Reconstruction; remote "rtalpha",
// "rtaolen" and "rtshadowfar" set the fields that decide the cost of alpha-tested foliage. The game writes these
// buffers every frame (about one edit per frame), from a ring whose addresses the AO and the shadow dispatches share
// over time, so only the overridden fields are written, onto this frame's values: writing back values remembered by
// address put one dispatch's values into the other's buffer (2026-10-12: shadows beyond l_shadowMaxDist, 1 opaque
// ray, every few frames: the screen flickered dark under the leaves).
std::atomic<uint32_t> g_rt_ao_samples{0}, g_rt_shadow_samples{0};
std::atomic<int> g_rt_ao_alpha{-1}, g_rt_shadow_alpha{-1};  // l_enableAoAlpha, l_enableShadowAlpha; -1 = the game's
std::atomic<float> g_rt_ao_length{0.0f};   // l_aoRayLengthRange.y in meters; 0 = the game's
std::atomic<float> g_rt_shadow_far{0.0f};  // l_shadowMaxDist (1 opaque ray beyond it) in meters; 0 = the game's

// The fields of l_rayGenCB (96 bytes, rt_raygen.hlsl) the overrides touch.
struct RayGenFields {
  uint32_t ao_samples = 0, shadow_samples = 0;  // bytes 0 and 4
  float ao_length = 0;                          // byte 52 (l_aoRayLengthRange.y)
  uint32_t ao_alpha = 0, shadow_alpha = 0;      // bytes 72 and 76
  float shadow_far = 0;                         // byte 88 (l_shadowMaxDist)

  static RayGenFields Read(const uint8_t* cb) {
    RayGenFields f;
    std::memcpy(&f.ao_samples, cb, 4);
    std::memcpy(&f.shadow_samples, cb + 4, 4);
    std::memcpy(&f.ao_length, cb + 52, 4);
    std::memcpy(&f.ao_alpha, cb + 72, 4);
    std::memcpy(&f.shadow_alpha, cb + 76, 4);
    std::memcpy(&f.shadow_far, cb + 88, 4);
    return f;
  }
  void Write(uint8_t* cb) const {
    std::memcpy(cb, &ao_samples, 4);
    std::memcpy(cb + 4, &shadow_samples, 4);
    std::memcpy(cb + 52, &ao_length, 4);
    std::memcpy(cb + 72, &ao_alpha, 4);
    std::memcpy(cb + 76, &shadow_alpha, 4);
    std::memcpy(cb + 88, &shadow_far, 4);
  }
  bool operator==(const RayGenFields&) const = default;
};
std::atomic<uint64_t> g_rt_sample_edits{0}, g_rt_sample_misses{0};
std::mutex g_rt_samples_mutex;
RayGenFields g_rt_game_fields;                 // under g_rt_samples_mutex: the last seen before the edit
std::vector<RayGenFields> g_rt_seen_fields;    // under g_rt_samples_mutex: the distinct sets seen (at most 8)

bool ResolveUpload(resource* buffer, uint64_t* offset, uint64_t size);

std::atomic<uint64_t> g_rt_sample_no_record{0};

void EditRayGenSamples(device* dev, const uint8_t* record_bytes, uint64_t raygen_size) {
  uint32_t shadow = g_rt_shadow_samples.load(std::memory_order_relaxed);
  uint32_t ao = g_rt_ao_samples.load(std::memory_order_relaxed);
  const bool our_ao = OurAoActive();
  if (ao == 0 && our_ao) ao = 1;
  if (shadow == 0 && our_ao) shadow = 1;
  const int ao_alpha = g_rt_ao_alpha.load(std::memory_order_relaxed);
  const int shadow_alpha = g_rt_shadow_alpha.load(std::memory_order_relaxed);
  const float ao_length = g_rt_ao_length.load(std::memory_order_relaxed);
  const float shadow_far = g_rt_shadow_far.load(std::memory_order_relaxed);
  if (ao == 0 && shadow == 0 && ao_alpha < 0 && shadow_alpha < 0 && ao_length <= 0.0f && shadow_far <= 0.0f) return;
  if (record_bytes == nullptr || raygen_size < 40) {
    ++g_rt_sample_no_record;
    return;
  }
  uint64_t args[4] = {};
  const size_t count = (std::min)(static_cast<size_t>((raygen_size - 32) / 8), size_t{4});
  std::memcpy(args, record_bytes + 32, count * 8);
  static std::atomic<bool> logged{false};
  const bool log_now = !logged.exchange(true);
  std::string log_text;
  auto* const descriptors = dev->get_private_data<erdlss::Descriptors>();
  for (size_t i = 0; i < count; ++i) {
    resource buffer = {0};
    uint64_t offset = args[i];
    bool resolved = offset != 0 && ResolveUpload(&buffer, &offset, 96);
    const char* how = "address";
    if (!resolved && offset != 0 && descriptors != nullptr) {
      // A local descriptor table: its first descriptor is l_rayGenCB's CBV (register b16 is the table's only CBV).
      descriptor_heap heap = {0};
      uint32_t slot = 0;
      dev->get_descriptor_heap_offset(descriptor_table{args[i]}, 0, 0, &heap, &slot);
      const buffer_range range = heap != 0 ? descriptors->Buffer(heap, slot) : buffer_range{};
      if (range.buffer != 0) {
        buffer = range.buffer;
        offset = range.offset;
        resolved = true;
        how = "table";
      }
    }
    if (log_now) {
      char text[96];
      std::snprintf(text, sizeof(text), " [%zu] %016llx %s", i, static_cast<unsigned long long>(args[i]),
                    resolved ? how : "unresolved");
      log_text += text;
    }
    if (!resolved) continue;
    void* cb = nullptr;
    if (!dev->map_buffer_region(buffer, offset, 96, map_access::read_write, &cb)) continue;
    uint32_t counts[2];
    std::memcpy(counts, cb, sizeof(counts));
    bool found = false;
    if (counts[0] <= 64 && counts[1] <= 64 && (counts[0] | counts[1]) != 0) {
      found = true;
      const RayGenFields now = RayGenFields::Read(static_cast<const uint8_t*>(cb));
      std::lock_guard lock(g_rt_samples_mutex);
      g_rt_game_fields = now;
      if (g_rt_seen_fields.size() < 8 &&
          std::find(g_rt_seen_fields.begin(), g_rt_seen_fields.end(), now) == g_rt_seen_fields.end())
        g_rt_seen_fields.push_back(now);
      RayGenFields want = now;
      if (ao != 0) want.ao_samples = ao;
      if (shadow != 0) want.shadow_samples = shadow;
      if (ao_alpha >= 0) want.ao_alpha = static_cast<uint32_t>(ao_alpha);
      if (shadow_alpha >= 0) want.shadow_alpha = static_cast<uint32_t>(shadow_alpha);
      if (ao_length > 0.0f) want.ao_length = ao_length;
      if (shadow_far > 0.0f) want.shadow_far = shadow_far;
      if (!(want == now)) {
        want.Write(static_cast<uint8_t*>(cb));
        ++g_rt_sample_edits;
      }
    }
    if (log_now) {
      char text[48];
      std::snprintf(text, sizeof(text), " (counts %u %u)", counts[0], counts[1]);
      log_text += text;
    }
    dev->unmap_buffer_region(buffer);
    if (found) {
      if (log_now) Log(reshade::log::level::info, "Ray generation record:" + log_text);
      return;
    }
  }
  if (log_now) Log(reshade::log::level::info, "Ray generation record:" + log_text);
  ++g_rt_sample_misses;
}

// Remote "rtsamples", "rtalpha", "rtaolen", "rtshadowfar": the game's values, the distinct sets seen, the overrides.
std::string RayGenFieldsText() {
  RayGenFields game;
  std::vector<RayGenFields> seen;
  {
    std::lock_guard lock(g_rt_samples_mutex);
    game = g_rt_game_fields;
    seen = g_rt_seen_fields;
  }
  const auto describe = [](const RayGenFields& f) {
    char text[160];
    std::snprintf(text, sizeof(text), "rays AO %u, shadows %u; alpha test AO %u, shadows %u; AO length %.2f m; "
                  "shadows opaque (1 ray) beyond %.1f m", f.ao_samples, f.shadow_samples, f.ao_alpha, f.shadow_alpha,
                  f.ao_length, f.shadow_far);
    return std::string(text);
  };
  const auto alpha = [](int v) { return std::string(v < 0 ? "game" : v != 0 ? "on" : "off"); };
  std::string result = "game's (last): " + describe(game) + ". Distinct sets seen: " + std::to_string(seen.size());
  for (const RayGenFields& f : seen) result += " [" + describe(f) + "]";
  char text[512];
  std::snprintf(text, sizeof(text),
                ". Overrides (0/game = the game's; with our AO 1 ray each): rays AO %u, shadows %u; alpha AO %s, "
                "shadows %s; AO length %.2f; shadow far %.1f. Edits %llu, records without the buffer %llu, records not "
                "readable %llu",
                g_rt_ao_samples.load(), g_rt_shadow_samples.load(), alpha(g_rt_ao_alpha).c_str(),
                alpha(g_rt_shadow_alpha).c_str(), g_rt_ao_length.load(), g_rt_shadow_far.load(),
                static_cast<unsigned long long>(g_rt_sample_edits.load()),
                static_cast<unsigned long long>(g_rt_sample_misses.load()),
                static_cast<unsigned long long>(g_rt_sample_no_record.load()));
  return result + text;
}
std::mutex g_rt_random_mutex;
std::vector<float> g_rt_random_log;  // under g_rt_random_mutex
bool g_rt_random_logging = false;
uint64_t g_rt_random_last_frame = 0;
std::atomic<uint64_t> g_rt_random_edits{0}, g_rt_random_fails{0};

float FrameRandom(uint64_t frame) {
  uint32_t v = static_cast<uint32_t>(frame) * 747796405u + 2891336453u;
  v = ((v >> ((v >> 28u) + 4u)) ^ v) * 277803737u;
  v = (v >> 22u) ^ v;
  return static_cast<float>(v & 0xFFFFFF) / 16777216.0f;
}

// The sun shadow dispatch runs one of our ray generation shaders (rt_pipeline.hpp) through a copy of its ray
// generation record with our shader identifier, in a ring of the add-on's upload memory, and the dispatch is issued
// again with that record. The game's shader table stays untouched (rewriting it could race a frame in flight).
constexpr uint32_t kRayGenSlots = 16;
constexpr uint32_t kRayGenSlotBytes = 256;  // multiple of the 64-byte shader table alignment
std::mutex g_raygen_ring_mutex;
resource g_raygen_ring = {0};
uint8_t* g_raygen_ring_mapped = nullptr;
bool g_raygen_ring_failed = false;
std::atomic<uint32_t> g_raygen_ring_next{0};
std::atomic<uint64_t> g_rt_raygen_redirects{0}, g_rt_raygen_unmapped{0};

bool EnsureRayGenRing(device* dev) {
  std::lock_guard lock(g_raygen_ring_mutex);
  if (g_raygen_ring != 0) return true;
  if (g_raygen_ring_failed) return false;
  const resource_desc desc(kRayGenSlots * kRayGenSlotBytes, memory_heap::upload, resource_usage::shader_resource);
  void* mapped = nullptr;
  if (!dev->create_resource(desc, nullptr, resource_usage::cpu_access, &g_raygen_ring) ||
      !dev->map_buffer_region(g_raygen_ring, 0, UINT64_MAX, map_access::write_only, &mapped)) {
    Log(reshade::log::level::error, "Could not create the ray generation record ring; using the game's shader.");
    if (g_raygen_ring != 0) dev->destroy_resource(g_raygen_ring);
    g_raygen_ring = {0};
    g_raygen_ring_failed = true;
    return false;
  }
  dev->set_resource_name(g_raygen_ring, "EldenRingDLSS ray generation records");
  g_raygen_ring_mapped = static_cast<uint8_t*>(mapped);
  return true;
}

void DestroyRayGenRing(device* dev) {
  std::lock_guard lock(g_raygen_ring_mutex);
  if (g_raygen_ring == 0) return;
  dev->unmap_buffer_region(g_raygen_ring);
  dev->destroy_resource(g_raygen_ring);
  g_raygen_ring = {0};
  g_raygen_ring_mapped = nullptr;
}

// The UAV bound at compute register u<reg> (ray tracing dispatches use the compute root signature), or 0.
resource BoundComputeUav(command_list* cmd_list, uint32_t reg) {
  device* const dev = cmd_list->get_device();
  auto* const state = cmd_list->get_private_data<state_tracking>();
  auto* const descriptors = dev->get_private_data<erdlss::Descriptors>();
  if (state == nullptr || descriptors == nullptr) return {0};
  auto it = state->descriptor_tables.find(shader_stage::all_compute);
  if (it == state->descriptor_tables.end())
    it = std::find_if(state->descriptor_tables.begin(), state->descriptor_tables.end(),
                      [](const auto& entry) { return (entry.first & shader_stage::compute) != 0; });
  if (it == state->descriptor_tables.end()) return {0};
  descriptor_heap heap = {0};
  uint32_t slot = 0;
  if (!descriptors->Find(dev, it->second.first, it->second.second, shader_stage::compute,
                         RegisterKind::kUnorderedAccess, reg, 0, &heap, &slot))
    return {0};
  const resource_view view = descriptors->View(heap, slot);
  return view == 0 ? resource{0} : dev->get_resource_from_view(view);
}

// Mode 2's AO leaves the shadow dispatch in the 4th channel of its output; the game's shadow denoiser writes that
// output again later, so the render-size region is copied right after our dispatch (into g_rt_ao_copy, declared with
// OurAoActive) and the AO upscale reads the copy.
std::atomic<uint64_t> g_rt_ao_skipped{0}, g_rt_ao_copies{0}, g_rt_ao_copy_failed{0};

void CopyShadowOutput(command_list* cmd_list, uint32_t width, uint32_t height) {
  device* const dev = cmd_list->get_device();
  const resource output = BoundComputeUav(cmd_list, 0);
  if (output == 0) {
    ++g_rt_ao_copy_failed;
    return;
  }
  const resource_desc desc = dev->get_resource_desc(output);
  std::lock_guard lock(g_rt_ao_mutex);
  if (g_rt_ao_copy != 0) {
    const resource_desc have = dev->get_resource_desc(g_rt_ao_copy);
    if (have.texture.width != desc.texture.width || have.texture.height != desc.texture.height ||
        have.texture.format != desc.texture.format) {
      std::lock_guard retire(g_dlss_mutex);
      g_retired.push_back({g_rt_ao_copy, g_frame.load()});
      g_has_retired.store(true, std::memory_order_relaxed);
      g_rt_ao_copy = {0};
    }
  }
  if (g_rt_ao_copy == 0) {
    const resource_desc copy(desc.texture.width, desc.texture.height, 1, 1, desc.texture.format, 1,
                             memory_heap::default_, resource_usage::copy_dest | resource_usage::shader_resource);
    if (desc.type != resource_type::texture_2d ||
        !dev->create_resource(copy, nullptr, resource_usage::shader_resource, &g_rt_ao_copy)) {
      g_rt_ao_copy = {0};
      ++g_rt_ao_copy_failed;
      return;
    }
    dev->set_resource_name(g_rt_ao_copy, "EldenRingDLSS render-size AO");
    Log(reshade::log::level::info, "Render-size AO from the shadow output: " + Describe(dev, output) + ".");
  }
  const resource resources[2] = {output, g_rt_ao_copy};
  const resource_usage before[2] = {resource_usage::unordered_access, resource_usage::shader_resource};
  const resource_usage during[2] = {resource_usage::copy_source, resource_usage::copy_dest};
  cmd_list->barrier(2, resources, before, during);
  const subresource_box box = {0, 0, 0, width, height, 1};
  cmd_list->copy_texture_region(output, 0, &box, g_rt_ao_copy, 0, &box);
  cmd_list->barrier(2, resources, during, before);
  g_rt_ao_copy_frame = g_frame.load() + 1;
  ++g_rt_ao_copies;
}

// Mode 4's frame index, written into g_sceneCB's padding after frameRandom (padd4, byte 244; 0 in the game's data).
std::atomic<uint64_t> g_rt_frame_index_writes{0}, g_rt_frame_index_fails{0};

void WriteFrameIndex(command_list* cmd_list) {
  const uint32_t frame = static_cast<uint32_t>(g_frame.load());
  uint32_t seen = 0;
  const bool written = EditBoundConstants(cmd_list, shader_stage::compute, 0, 244, 1, [&](float* v) {
    std::memcpy(&seen, v, sizeof(seen));
    if (seen == frame) return false;
    std::memcpy(v, &frame, sizeof(frame));
    return true;
  });
  if (written || seen == frame) {
    ++g_rt_frame_index_writes;
  } else {
    ++g_rt_frame_index_fails;
  }
}

// Routes the game's ray generation dispatches: rtgen 1 (the exact port) always, 2-4 only while Ray Reconstruction
// runs (OurAoActive); otherwise the game's own shaders run. True when the game's dispatch is to be skipped: the sun
// shadows ran with our shader instead, or the game's half-size AO is not needed.
bool RouteRayGen(command_list* cmd_list, const uint8_t* record_in, uint64_t raygen_size, resource miss,
                 uint64_t miss_offset, uint64_t miss_size, uint64_t miss_stride, resource hit, uint64_t hit_offset,
                 uint64_t hit_size, uint64_t hit_stride, resource callable, uint64_t callable_offset,
                 uint64_t callable_size, uint64_t callable_stride, uint32_t width, uint32_t height, uint32_t depth) {
  const int mode = g_rt_shadow_raygen.load(std::memory_order_relaxed);
  const bool our_ao = OurAoActive();
  if (mode == 0 || (mode >= 2 && !our_ao) || raygen_size < D3D12_SHADER_IDENTIFIER_SIZE_IN_BYTES ||
      raygen_size > kRayGenSlotBytes)
    return false;
  if (record_in == nullptr) {
    ++g_rt_raygen_unmapped;
    return false;
  }
  device* const dev = cmd_list->get_device();
  uint8_t record[kRayGenSlotBytes];
  std::memcpy(record, record_in, static_cast<size_t>(raygen_size));
  if (erdlss::rt_pipeline::IsGameAo(record)) {
    if (!our_ao) return false;
    ++g_rt_ao_skipped;
    return true;
  }
  const auto wanted = !our_ao   ? erdlss::ShadowRayGen::kPort
                      : mode == 4 ? erdlss::ShadowRayGen::kPortAoTemporal
                      : mode == 3 ? erdlss::ShadowRayGen::kPortAoBlue
                                  : erdlss::ShadowRayGen::kPortAo;
  uint8_t id[D3D12_SHADER_IDENTIFIER_SIZE_IN_BYTES];
  if (!erdlss::rt_pipeline::Replacement(record, wanted, id) || !EnsureRayGenRing(dev)) return false;
  if (wanted == erdlss::ShadowRayGen::kPortAoTemporal) WriteFrameIndex(cmd_list);
  std::memcpy(record, id, sizeof(id));  // the local root arguments after the identifier stay the game's
  const uint64_t slot = (g_raygen_ring_next++ % kRayGenSlots) * uint64_t{kRayGenSlotBytes};
  std::memcpy(g_raygen_ring_mapped + slot, record, static_cast<size_t>(raygen_size));
  cmd_list->dispatch_rays(g_raygen_ring, slot, raygen_size, miss, miss_offset, miss_size, miss_stride, hit, hit_offset,
                          hit_size, hit_stride, callable, callable_offset, callable_size, callable_stride, width,
                          height, depth);
  ++g_rt_raygen_redirects;
  if (our_ao) CopyShadowOutput(cmd_list, width, height);
  return true;
}

bool OnDispatchRays(command_list* cmd_list, resource raygen, uint64_t raygen_offset, uint64_t raygen_size,
                    resource miss, uint64_t miss_offset, uint64_t miss_size, uint64_t miss_stride, resource hit,
                    uint64_t hit_offset, uint64_t hit_size, uint64_t hit_stride, resource callable,
                    uint64_t callable_offset, uint64_t callable_size, uint64_t callable_stride, uint32_t width,
                    uint32_t height, uint32_t depth) {
  if (auto* const data = cmd_list->get_private_data<CmdData>()) ProfileWork(cmd_list, *data, 3);
  ++g_rt_rays;
  g_last_rays_frame = g_frame.load();
  // Map and read the upload-heap raygen shader record at most once for both EditRayGenSamples and RouteRayGen.
  const bool our_ao = OurAoActive();
  const int raygen_mode = g_rt_shadow_raygen.load(std::memory_order_relaxed);
  const bool want_route = raygen_mode != 0 && (raygen_mode < 2 || our_ao);
  const bool want_edit = our_ao || g_rt_shadow_samples.load(std::memory_order_relaxed) != 0 ||
                         g_rt_ao_samples.load(std::memory_order_relaxed) != 0 ||
                         g_rt_ao_alpha.load(std::memory_order_relaxed) >= 0 ||
                         g_rt_shadow_alpha.load(std::memory_order_relaxed) >= 0 ||
                         g_rt_ao_length.load(std::memory_order_relaxed) > 0.0f ||
                         g_rt_shadow_far.load(std::memory_order_relaxed) > 0.0f;
  uint8_t record_buf[kRayGenSlotBytes];
  const uint8_t* record_ptr = nullptr;
  if ((want_route || want_edit) && raygen_size >= D3D12_SHADER_IDENTIFIER_SIZE_IN_BYTES &&
      raygen_size <= kRayGenSlotBytes) {
    device* const dev = cmd_list->get_device();
    resource buf = raygen;
    uint64_t off = raygen_offset;
    void* mapped = nullptr;
    if (ResolveUpload(&buf, &off, raygen_size) &&
        dev->map_buffer_region(buf, off, raygen_size, map_access::read_only, &mapped) && mapped != nullptr) {
      std::memcpy(record_buf, mapped, static_cast<size_t>(raygen_size));
      dev->unmap_buffer_region(buf);
      record_ptr = record_buf;
    }
  }
  if (want_edit) EditRayGenSamples(cmd_list->get_device(), record_ptr, raygen_size);
  const int mode = g_rt_random_mode.load();
  bool logging;
  {
    std::lock_guard lock(g_rt_random_mutex);
    logging = g_rt_random_logging;
  }
  if (mode != 0 || logging) {
    const uint64_t frame = g_frame.load();
    float seen = 0.0f;
    const bool read = EditBoundConstants(cmd_list, shader_stage::compute, 0, 240, 1, [&](float* v) {
      seen = v[0];
      if (mode != 1) return false;
      v[0] = FrameRandom(frame);
      return true;
    }) || mode == 0;
    if (mode == 1) ++(read ? g_rt_random_edits : g_rt_random_fails);
    std::lock_guard lock(g_rt_random_mutex);
    if (g_rt_random_logging && frame != g_rt_random_last_frame) {
      g_rt_random_last_frame = frame;
      g_rt_random_log.push_back(seen);
      if (g_rt_random_log.size() >= 64) {
        g_rt_random_logging = false;
        std::string text = "frameRandom over 64 frames:";
        char value[16];
        for (const float f : g_rt_random_log) std::snprintf(value, sizeof(value), " %.4f", f), text += value;
        Log(reshade::log::level::info, text);
      }
    }
  }
  if ((g_rt_skip.load(std::memory_order_relaxed) & 4) != 0) return true;
  if (!want_route) return false;
  return RouteRayGen(cmd_list, record_ptr, raygen_size, miss, miss_offset, miss_size, miss_stride, hit, hit_offset,
                     hit_size, hit_stride, callable, callable_offset, callable_size, callable_stride, width, height,
                     depth);
}

bool KeyPressed(int vk) {
  static bool was_down[256] = {};
  if (vk <= 0 || vk >= 256) return false;
  const bool down = (GetAsyncKeyState(vk) & 0x8000) != 0;
  const bool pressed = down && !was_down[vk];
  was_down[vk] = down;
  return pressed;
}

const char* ColorSpaceName(color_space cs) {
  switch (cs) {
    case color_space::srgb_nonlinear: return "SDR (sRGB)";
    case color_space::extended_srgb_linear: return "scRGB (linear HDR)";
    case color_space::hdr10_st2084: return "HDR10 (PQ)";
    case color_space::hdr10_hlg: return "HDR (HLG)";
    default: return "unknown";
  }
}

std::atomic<color_space> g_output_space{color_space::unknown};

// Logs the game's output whenever it changes, e.g. when HDR is switched in the game's options.
void LogOutputMode(swapchain* sc) {
  static format last_format = format::unknown;
  static color_space last_space = color_space::unknown;
  const resource back_buffer = sc->get_current_back_buffer();
  if (back_buffer == 0) return;
  const format fmt = sc->get_device()->get_resource_desc(back_buffer).texture.format;
  const color_space space = sc->get_color_space();
  g_output_space = space;
  if (fmt == last_format && space == last_space) return;
  last_format = fmt;
  last_space = space;
  Log(reshade::log::level::info, std::string("Game output: ") + Describe(sc->get_device(), back_buffer) + ", " +
                                     ColorSpaceName(space) + ".");
}

// Holds the engine's dynamic-resolution scale at the render scale while DLSS upscales the frames, and at 1 otherwise
// (menus and loading screens without the composite included): nothing else upscales the scene. Applies from the
// next frame.
void ApplyRenderScale() {
  float scale = 1.0f;
  const uint64_t frame = g_frame.load();
  if (g_config.enabled && g_config.render_scale < 1.0f && g_nvidia_ready &&
      (frame <= g_last_upscale.load() + 4 || frame <= g_scale_requested.load() + 30)) {
    std::lock_guard lock(g_dlss_mutex);
    const float req = g_config.render_scale.load();
    const bool scale_ok = g_config.auto_drs
                              ? (req >= g_dlss.min_scale() - 0.005f && req <= g_dlss.feature_scale() + 0.005f)
                              : std::fabs(g_dlss.feature_scale() - req) < 0.001f;
    if (g_dlss.has_feature() && g_dlss.feature_hdr() != g_upscale_at_composite && scale_ok)
      scale = std::clamp(req, g_dlss.min_scale(), g_dlss.max_scale());
  }
  // DLSS needs about 8 x (output / render)^2 jitter positions when it upscales (NVIDIA); the game cycles through 8.
  const uint32_t phases = g_jitter_phases.load();
  g_taa_jitter.Apply(scale >= 1.0f ? 0u
                     : phases != 0 ? phases
                                   : std::clamp(static_cast<uint32_t>(std::ceil(8.0f / (scale * scale))), 9u, 64u));
  if (scale == 1.0f && !g_render_scale_set) return;  // never touch the engine without a reason
  if (!g_render_scale.found()) {
    if (g_render_scale_missing) return;
    if (!g_render_scale.Find()) {
      g_render_scale_missing = true;
      Log(reshade::log::level::warning, "The engine's dynamic-resolution scale was not found (game version?); the "
                                        "scene keeps rendering at full size.");
      return;
    }
  }
  if (g_render_scale.Set(scale)) g_render_scale_set = scale < 1.0f;
}

// With DRED on, describes the first device removal in the log and in shots/dred.txt.
void CheckDeviceRemoved() {
  static std::atomic<bool> reported{false};
  if (!g_config.dred || g_device == nullptr || reported.load()) return;
  const std::string report = erdlss::DredReport(reinterpret_cast<ID3D12Device*>(g_device->get_native()));
  if (report.empty() || reported.exchange(true)) return;
  Log(reshade::log::level::error, "DRED report:\n" + report);
  const fs::path dir = g_addon_dir / L"shots";
  std::error_code ec;
  fs::create_directories(dir, ec);
  std::ofstream(dir / L"dred.txt", std::ios::app) << "== frame " << g_frame.load() << "\n" << report;
}

void StartBenchmarkNow(uint64_t now_ms) {
  const bool dlss_on = g_config.enabled.load();
  const bool rr_on = RrProcessingActive();
  const float scale = g_config.render_scale.load();
  const bool fg_on = g_fg.loaded() && g_fg.generating();
  const uint32_t fg_mult = fg_on ? std::max<uint32_t>(2, g_fg.presented_multiplier()) : 1u;
  char lbl[64];
  const char* mode = !dlss_on ? "TAA" : rr_on ? "RR" : (scale >= 0.99f ? "DLAA" : "DLSS");
  if (dlss_on && scale < 0.99f)
    std::snprintf(lbl, sizeof(lbl), "%s %d%%%s", mode, static_cast<int>(std::lround(scale * 100.0f)),
                  fg_on ? (" FG" + std::to_string(fg_mult) + "x").c_str() : "");
  else
    std::snprintf(lbl, sizeof(lbl), "%s%s", mode, fg_on ? (" FG" + std::to_string(fg_mult) + "x").c_str() : "");
  const uint32_t dur = static_cast<uint32_t>(std::clamp(g_config.benchmark_duration_sec, 5, 120));
  {
    std::lock_guard lock(g_bench_mutex);
    g_bench.Start(dur, now_ms, lbl);
  }
  g_bench_running.store(true, std::memory_order_relaxed);
  ShowToast("Benchmark started (" + std::to_string(dur) + "s): " + std::string(lbl));
}

bool ExportBenchmarkCsv(std::string* out_rel) {
  std::string csv;
  {
    std::lock_guard lock(g_bench_mutex);
    if (g_bench.samples.empty()) return false;
    csv = g_bench.FormatCsv();
  }
  SYSTEMTIME st = {};
  GetLocalTime(&st);
  wchar_t fname[64];
  std::swprintf(fname, 64, L"bench_%04u%02u%02u_%02u%02u%02u.csv", st.wYear, st.wMonth, st.wDay, st.wHour, st.wMinute,
                st.wSecond);
  const fs::path dir = g_addon_dir / L"shots";
  std::error_code ec;
  fs::create_directories(dir, ec);
  std::ofstream out(dir / fname, std::ios::binary);
  if (!out) return false;
  out.write(csv.data(), static_cast<std::streamsize>(csv.size()));
  if (out_rel != nullptr) {
    char narrow[64];
    std::snprintf(narrow, sizeof(narrow), "shots/bench_%04u%02u%02u_%02u%02u%02u.csv", st.wYear, st.wMonth, st.wDay,
                  st.wHour, st.wMinute, st.wSecond);
    *out_rel = narrow;
  }
  return true;
}

void OnPresent(command_queue* queue, swapchain* sc, const rect*, const rect*, uint32_t, const rect*) {
  const uint64_t frame = ++g_frame;
  if (g_profiler.armed()) {
    UINT64 ticks = 0;
    if (SUCCEEDED(reinterpret_cast<ID3D12CommandQueue*>(queue->get_native())->GetTimestampFrequency(&ticks)))
      g_profiler.set_frequency(ticks);
  }
  CheckDeviceRemoved();
  if (sc != nullptr) LogOutputMode(sc);
  static bool nvidia_late = false;
  if (!nvidia_late && !g_nvidia_ready && g_nvidia_start_ms != 0 && GetTickCount64() > g_nvidia_start_ms + 20000) {
    nvidia_late = true;
    Log(reshade::log::level::warning, "NGX and NVAPI have not finished starting after 20 s; the game's TAA runs "
                                      "until they do.");
  }
  static LARGE_INTEGER frequency = {}, last = {};
  LARGE_INTEGER now;
  QueryPerformanceCounter(&now);
  if (frequency.QuadPart == 0) QueryPerformanceFrequency(&frequency);
  float dt_ms = 0.0f;
  if (last.QuadPart != 0) {
    dt_ms = static_cast<float>(1000.0 * (now.QuadPart - last.QuadPart) / frequency.QuadPart);
    g_frame_time_ms = dt_ms;
  }
  last = now;

  // Lightweight telemetry & DXGI VRAM monitor:
  // Frame-time push is 3 instructions; stats recompute (250 ms) and DXGI VRAM query (500 ms) only run when needed.
  const uint64_t now_ms = GetTickCount64();
  const bool bench_active = g_bench_running.load(std::memory_order_relaxed);
  const bool overlay_recent = now_ms < g_overlay_last_ms.load(std::memory_order_relaxed) + 1500;
  const bool need_telemetry = g_config.show_hud || overlay_recent || g_config.auto_drs || bench_active;
  const bool need_vram = g_config.show_hud || overlay_recent || g_config.vram_guard || bench_active;
  static uint64_t last_stats_ms = 0;
  static uint64_t last_vram_ms = 0;
  if (dt_ms > 0.0f && bench_active) {
    const float pc_lat = g_pc_latency_ms.load(std::memory_order_relaxed);
    const float gpu_ms = g_gpu_busy_ms.load(std::memory_order_relaxed);
    const float sc_now = g_config.render_scale.load(std::memory_order_relaxed);
    const bool fg_on = g_fg.loaded() && g_fg.generating();
    const uint32_t fg_mult = fg_on ? std::max<uint32_t>(2, g_fg.presented_multiplier()) : 1u;
    float vram_mb = 0.0f;
    {
      std::lock_guard tlock(g_telemetry_mutex);
      vram_mb = static_cast<float>(static_cast<double>(g_vram_usage_bytes) / 1048576.0);
    }
    bool done = false;
    erdlss::BenchmarkSummary completed;
    {
      std::lock_guard block(g_bench_mutex);
      if (g_bench.RecordFrame(dt_ms, pc_lat, gpu_ms, sc_now, vram_mb, fg_mult, now_ms)) {
        done = true;
        completed = g_bench.last;
        if (!g_bench_run_a.valid)
          g_bench_run_a = completed;
        else
          g_bench_run_b = completed;
      }
    }
    if (done) {
      g_bench_running.store(false, std::memory_order_relaxed);
      char tbuf[128];
      std::snprintf(tbuf, sizeof(tbuf), "Bench done (%s): %.1f FPS | 1%%: %.0f | 0.1%%: %.0f",
                    completed.label.c_str(), completed.avg_disp_fps, completed.low1_fps, completed.low01_fps);
      ShowToast(tbuf);
    }
  }
  if (dt_ms > 0.0f && need_telemetry) {
    float avg_fps_now = 0.0f;
    bool recomputed = false;
    {
      std::lock_guard lock(g_telemetry_mutex);
      g_ft_tracker.Push(dt_ms);
      if (now_ms >= last_stats_ms + 250) {
        g_ft_tracker.Recompute();
        avg_fps_now = g_ft_tracker.avg_fps;
        last_stats_ms = now_ms;
        recomputed = true;
      }
    }
    if (recomputed && g_config.auto_drs && g_config.enabled) {
      const uint64_t last_scene = g_last_scene_frame.load(std::memory_order_relaxed);
      const bool in_scene = last_scene != 0 && frame <= last_scene + 30;
      const float cur = g_config.render_scale.load();
      const float floor_s = std::max(g_config.auto_drs_min, g_dlss_min_scale.load(std::memory_order_relaxed));
      float ceil_s = std::clamp(g_config.auto_drs_max, floor_s, 0.95f);
      if (g_vram_guard_tier2_paused.load(std::memory_order_relaxed)) ceil_s = std::min(ceil_s, std::max(floor_s, 0.67f));
      const float gpu_ms = g_gpu_busy_ms.load(std::memory_order_relaxed);
      const float next = g_auto_drs.Update(in_scene, avg_fps_now, static_cast<float>(g_config.auto_drs_target_fps),
                                           cur, floor_s, ceil_s, now_ms, gpu_ms);
      g_drs_cpu_skip.store(g_auto_drs.cpu_limited_skip, std::memory_order_relaxed);
      if (std::fabs(next - cur) > 0.005f) {
        g_drs_direction.store(next > cur ? +1 : -1, std::memory_order_relaxed);
        g_drs_direction_ms.store(now_ms, std::memory_order_relaxed);
        SetRenderScale(next);
      }
    }
  }
  const bool need_latency = g_config.show_hud || overlay_recent || g_config.auto_drs || bench_active;
  if ((need_vram || need_latency) && now_ms >= last_vram_ms + 500) {
    last_vram_ms = now_ms;
    {
      const HWND fg_wnd = GetForegroundWindow();
      DWORD fg_pid = 0;
      if (fg_wnd != nullptr) GetWindowThreadProcessId(fg_wnd, &fg_pid);
      g_window_focused.store(fg_pid == GetCurrentProcessId(), std::memory_order_relaxed);
    }
    if (need_latency) {
      float lat = 0.0f;
      float gpu_ms = 0.0f;
      float cpu_sim = 0.0f;
      float os_q = 0.0f;
      if (g_fg.loaded()) {
        lat = g_fg.pc_latency_ms();
        gpu_ms = g_fg.gpu_busy_ms();
        cpu_sim = g_fg.cpu_sim_ms();
        os_q = g_fg.os_queue_ms();
      } else if (g_nvidia_ready && (g_config.reflex != 0 || g_config.reflex_fps_cap != 0)) {
        lat = g_reflex.QueryPcLatencyMs();
        gpu_ms = g_reflex.gpu_busy_ms();
        cpu_sim = g_reflex.cpu_sim_ms();
        os_q = g_reflex.os_queue_ms();
      }
      g_pc_latency_ms.store(lat, std::memory_order_relaxed);
      g_gpu_busy_ms.store(gpu_ms, std::memory_order_relaxed);
      g_cpu_sim_ms.store(cpu_sim, std::memory_order_relaxed);
      g_os_queue_ms.store(os_q, std::memory_order_relaxed);
    }
    if (need_vram) {
      DXGI_QUERY_VIDEO_MEMORY_INFO mem_info = {};
      bool have_vram = false;
      {
        std::lock_guard dxgi_lock(g_dxgi_mutex);
        if (g_dxgi_adapter != nullptr &&
            SUCCEEDED(g_dxgi_adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mem_info))) {
          have_vram = true;
        }
      }
      if (have_vram) {
        const float pct = mem_info.Budget > 0
                              ? 100.0f * static_cast<float>(mem_info.CurrentUsage) / static_cast<float>(mem_info.Budget)
                              : 0.0f;
        int guard_delta = 0;
        int tier2_delta = 0;
        {
          std::lock_guard lock(g_telemetry_mutex);
          g_vram_usage_bytes = mem_info.CurrentUsage;
          g_vram_budget_bytes = mem_info.Budget;
          g_vram_pct = pct;
          guard_delta = g_vram_guard.Update(g_config.vram_guard, pct, g_config.vram_guard_pct, now_ms);
          tier2_delta = g_vram_guard.UpdateTier2(g_config.vram_guard && g_config.vram_guard_tier2, pct,
                                                 g_config.vram_guard_pct, now_ms);
        }
        if (guard_delta != 0) {
          g_vram_guard_ssr_paused.store(guard_delta > 0, std::memory_order_relaxed);
          if (guard_delta > 0) {
            Log(reshade::log::level::info, "VRAM Guard: high VRAM usage, temporarily pausing native water reflections.");
            ShowToast("VRAM Guard: Water Reflections paused (high VRAM)");
          } else {
            Log(reshade::log::level::info, "VRAM Guard: VRAM recovered, resuming native water reflections.");
            ShowToast("VRAM Guard: Water Reflections resumed");
          }
        }
        if (tier2_delta != 0) {
          g_vram_guard_tier2_paused.store(tier2_delta > 0, std::memory_order_relaxed);
          if (tier2_delta > 0) {
            Log(reshade::log::level::info, "VRAM Guard Tier 2: critical VRAM usage, pausing Tree Wind & capping Auto-DRS.");
            ShowToast("VRAM Guard T2: Tree Wind paused & DRS capped");
          } else {
            Log(reshade::log::level::info, "VRAM Guard Tier 2: VRAM recovered, resuming Tree Wind & Auto-DRS.");
            ShowToast("VRAM Guard T2: Recovered");
          }
        }
      }
    }
  } else if ((!g_config.vram_guard && g_vram_guard_ssr_paused.load(std::memory_order_relaxed)) ||
             ((!g_config.vram_guard || !g_config.vram_guard_tier2) &&
              g_vram_guard_tier2_paused.load(std::memory_order_relaxed))) {
    std::lock_guard lock(g_telemetry_mutex);
    if (!g_config.vram_guard) {
      g_vram_guard.Update(false, 0.0f, g_config.vram_guard_pct, now_ms);
      g_vram_guard_ssr_paused.store(false, std::memory_order_relaxed);
    }
    if (!g_config.vram_guard || !g_config.vram_guard_tier2) {
      g_vram_guard.UpdateTier2(false, 0.0f, g_config.vram_guard_pct, now_ms);
      g_vram_guard_tier2_paused.store(false, std::memory_order_relaxed);
    }
  }

  // Hotkeys (ignored while Alt, Ctrl or Shift is held so Alt+F9 NVIDIA App recording etc. never collide).
  const bool modifier =
      ((GetAsyncKeyState(VK_MENU) | GetAsyncKeyState(VK_CONTROL) | GetAsyncKeyState(VK_SHIFT)) & 0x8000) != 0;
  // Multi-Mode Hold-to-Compare: temporarily bypasses DLSS, RCAS, or Wind+NPC MV while held, restoring on release.
  {
    const int ck = g_config.compare_hold_key;
    const bool held = !modifier && ck > 0 && ck < 256 && ((GetAsyncKeyState(ck) & 0x8000) != 0);
    if (held && !g_compare_active.load(std::memory_order_relaxed)) {
      g_compare_active_mode = std::clamp(g_config.compare_mode, 0, 2);
      g_compare_prev_enabled = g_config.enabled.load();
      g_compare_prev_rcas = g_config.rcas_sharpen;
      g_compare_prev_wind = g_config.wind_motion;
      g_compare_prev_npc = g_config.npc_motion;
      g_compare_active.store(true, std::memory_order_relaxed);
      if (g_compare_active_mode == 0 && g_compare_prev_enabled) SetDlssEnabled(false);
      else if (g_compare_active_mode == 1) g_config.rcas_sharpen = false;
      else if (g_compare_active_mode == 2) {
        g_config.wind_motion = false;
        g_config.npc_motion = false;
      }
    } else if (!held && g_compare_active.load(std::memory_order_relaxed)) {
      g_compare_active.store(false, std::memory_order_relaxed);
      if (g_compare_active_mode == 0 && g_compare_prev_enabled) SetDlssEnabled(true);
      else if (g_compare_active_mode == 1) g_config.rcas_sharpen = g_compare_prev_rcas;
      else if (g_compare_active_mode == 2) {
        g_config.wind_motion = g_compare_prev_wind;
        g_config.npc_motion = g_compare_prev_npc;
      }
    }
  }
  if (!modifier) {
    if (KeyPressed(g_config.toggle_key)) {
      g_compare_active.store(false, std::memory_order_relaxed);
      SetDlssEnabled(!g_config.enabled);
      SaveConfig();
      Log(reshade::log::level::info, g_config.enabled ? "DLSS on." : "DLSS off (game TAA).");
      ShowToast(g_config.enabled ? "DLSS: ON" : "DLSS: OFF (Game TAA)");
    }
    if (KeyPressed(g_config.hud_toggle_key)) {
      g_config.show_hud = !g_config.show_hud;
      SaveConfig();
      ShowToast(g_config.show_hud ? "Performance HUD: ON" : "Performance HUD: OFF");
    }
    if (KeyPressed(g_config.fg_toggle_key)) {
      if (g_fg.loaded()) {
        if (g_config.frame_generation != 0) {
          g_last_fg_mode = g_config.frame_generation;
          g_config.frame_generation = 0;
          g_fg.SetMode(0);
          SaveConfig();
          ShowToast("Frame Generation: OFF");
        } else {
          const int target = g_last_fg_mode != 0 ? g_last_fg_mode : 2;
          g_config.frame_generation = target;
          g_fg.SetMode(target);
          SaveConfig();
          ShowToast(target < 0 ? "Frame Generation: Dynamic" : "Frame Generation: " + std::to_string(target) + "x");
        }
      } else {
        ShowToast("Frame Gen not loaded (enable in menu & restart)");
      }
    }
    if (KeyPressed(g_config.scale_cycle_key)) {
      static constexpr float kCycleScales[] = {1.00f, 0.71f, 0.67f, 0.58f};
      static constexpr const char* kCycleNames[] = {"100% (DLAA)", "71% (Ultra Quality)", "67% (Quality)",
                                                    "58% (Balanced)"};
      const float cur = g_config.render_scale.load();
      int next = 0;
      for (int i = 0; i < 4; ++i) {
        if (cur > kCycleScales[i] + 0.015f) {
          next = i;
          break;
        }
        if (std::fabs(cur - kCycleScales[i]) <= 0.015f) {
          next = (i + 1) % 4;
          break;
        }
      }
      if (g_config.auto_drs) {
        g_config.auto_drs = false;
        g_auto_drs.Reset();
      }
      g_manual_render_scale = kCycleScales[next];
      SetRenderScale(kCycleScales[next]);
      SaveConfig();
      ShowToast(std::string("Render Scale: ") + kCycleNames[next]);
    }
    if (KeyPressed(g_config.rcas_toggle_key)) {
      g_config.rcas_sharpen = !g_config.rcas_sharpen;
      SaveConfig();
      ShowToast(g_config.rcas_sharpen ? "RCAS Sharpening: ON" : "RCAS Sharpening: OFF");
    }
    if (KeyPressed(g_config.profile_cycle_key)) {
      int next_slot = 0;
      for (int step = 1; step <= 3; ++step) {
        const int cand = ((g_active_profile_slot + step - 1) % 3) + 1;
        if (g_profile_saved[cand - 1]) {
          next_slot = cand;
          break;
        }
      }
      if (next_slot != 0)
        LoadUserProfile(next_slot);
      else
        ShowToast("No saved custom profiles yet");
    }
    if (KeyPressed(g_config.screenshot_key) && g_png_shot_pending.load(std::memory_order_relaxed) == 0) {
      g_png_shot_pending.store(2, std::memory_order_relaxed);
    }
    if (KeyPressed(g_config.benchmark_key)) {
      if (g_bench_running.load(std::memory_order_relaxed)) {
        {
          std::lock_guard block(g_bench_mutex);
          g_bench.Cancel();
        }
        g_bench_running.store(false, std::memory_order_relaxed);
        ShowToast("Benchmark cancelled");
      } else {
        StartBenchmarkNow(now_ms);
      }
    }
  }

  if (g_recreate.exchange(false) && g_nvidia_ready) {
    g_rr_active = false;
    queue->wait_idle();
    std::lock_guard lock(g_dlss_mutex);
    g_dlss.ReleaseFeature();
    g_dlss_vram_bytes.store(0, std::memory_order_relaxed);
  }
  LearnListKinds();
  ApplyRenderScale();
  const uint64_t passlog = g_passlog_frame.load();
  if (passlog != 0 && frame > passlog) {
    std::lock_guard lock(g_passlog_mutex);
    std::ofstream out(g_addon_dir / L"shots" / L"passlog.txt");
    out << "frame " << passlog << ", render scale " << g_config.render_scale << ", rendering "
        << g_input_width.load() << "x" << g_input_height.load() << "\n";
    for (const std::string& line : g_passlog) out << line << "\n";
    Log(reshade::log::level::info, "Pass log: " + std::to_string(g_passlog.size()) + " draws in shots/passlog.txt");
    g_passlog.clear();
    g_passlog_frame = 0;
  }
  if (g_has_retired.load(std::memory_order_relaxed) && g_device != nullptr) {
    std::lock_guard lock(g_dlss_mutex);
    for (auto it = g_retired.begin(); it != g_retired.end();) {
      if (frame > it->frame + 8) {
        g_device->destroy_resource(it->res);
        it = g_retired.erase(it);
      } else {
        ++it;
      }
    }
    g_has_retired.store(!g_retired.empty(), std::memory_order_relaxed);
  }
  // Reclaim VRAM from optional passes when disabled or unused for >10s, and free deferred retired textures after 8 frames.
  const uint64_t last_rays = g_last_rays_frame.load(std::memory_order_relaxed);
  const bool rt_recent = last_rays != 0 && frame < last_rays + 600;
  const bool keep_rr = g_config.enabled && g_config.ray_reconstruction && rt_recent;
  if (g_rr_guides.ready()) g_rr_guides.Trim(frame, keep_rr);
  if (g_stretch.ready()) g_stretch.Trim(frame, g_config.enabled && g_config.render_scale < 1.0f);
  if (g_object_blur.ready()) g_object_blur.Trim(frame, g_config.object_blur);
  if (g_rcas.ready()) {
    std::lock_guard lock(g_dlss_mutex);
    g_rcas.Trim(frame, g_config.enabled && g_config.rcas_sharpen);
  }
  if (g_water_ssr.ready()) {
    std::lock_guard ssr_lock(g_ssr_mutex);
    g_water_ssr.Trim(frame, SsrWanted());
  }
  if ((!keep_rr || g_rt_shadow_raygen.load(std::memory_order_relaxed) < 2) && g_rt_ao_copy != 0) {
    std::lock_guard ao_lock(g_rt_ao_mutex);
    if (g_rt_ao_copy != 0) {
      std::lock_guard retire(g_dlss_mutex);
      g_retired.push_back({g_rt_ao_copy, frame});
      g_has_retired.store(true, std::memory_order_relaxed);
      g_rt_ao_copy = {0};
    }
  }
}

// Saves the back buffer (game image without the ReShade overlay) as raw pixels plus a size/format line.
std::string CaptureScreenshot(effect_runtime* runtime, const std::string& name) {
  uint32_t width = 0, height = 0;
  runtime->get_screenshot_width_and_height(&width, &height);
  const resource back_buffer = runtime->get_current_back_buffer();
  const format fmt = runtime->get_device()->get_resource_desc(back_buffer).texture.format;
  const uint32_t bytes = fmt == format::r16g16b16a16_float ? 8 : 4;
  std::vector<uint8_t> pixels(static_cast<size_t>(width) * height * bytes);
  if (width == 0 || !runtime->capture_screenshot(pixels.data())) return "capture failed";
  const fs::path dir = g_addon_dir / L"shots";
  std::error_code ec;
  fs::create_directories(dir, ec);
  std::ofstream(dir / (name + ".bin"), std::ios::binary).write(reinterpret_cast<const char*>(pixels.data()),
                                                               static_cast<std::streamsize>(pixels.size()));
  std::ofstream(dir / (name + ".txt")) << width << " " << height << " " << static_cast<int>(fmt) << " "
                                       << static_cast<int>(g_output_space.load()) << "\n";
  return "saved shots/" + name + ".bin";
}

void FinishRemote(const std::string& request, const std::string& result) {
  std::ofstream(g_addon_dir / L"remote.done") << request << ": " << result << "\n";
  Log(reshade::log::level::info, "Remote: " + request + " -> " + result);
}

// Development remote control: commands written to remote.txt next to the add-on, e.g. "capture taa",
// "dlss off", "sharpen on", "strength 0.1", "preset 10", "ca off", "mv 8 grass", "vmask 1", "vmaskall on". The
// result goes to remote.done.
// Remote "drs": the render context and the fields around its screen percentages, as floats and hex.
std::string DescribeEngineResolution() {
  if (g_engine_res.global() == 0 && !g_engine_res.Find()) return "view setup pattern not found";
  const uintptr_t context = g_engine_res.Context();
  char text[2048];
  int n = std::snprintf(text, sizeof(text), "global 0x%llx, context 0x%llx",
                        static_cast<unsigned long long>(g_engine_res.global()),
                        static_cast<unsigned long long>(context));
  uint32_t words[28];
  if (context != 0 && g_engine_res.Read(0x960, words, sizeof(words))) {
    for (int i = 0; i < 28 && n < static_cast<int>(sizeof(text)) - 48; ++i) {
      float f;
      std::memcpy(&f, &words[i], 4);
      n += std::snprintf(text + n, sizeof(text) - n, "%s+%03x %g (%08x)", i % 4 == 0 ? "; " : " ", 0x960 + i * 4, f,
                         words[i]);
    }
  }
  return text;
}

// Saves a clean PNG screenshot asynchronously on a worker thread (HUD/Toast suppressed on the captured frame).
void CaptureCleanPngAsync(effect_runtime* runtime) {
  uint32_t width = 0, height = 0;
  runtime->get_screenshot_width_and_height(&width, &height);
  const resource back_buffer = runtime->get_current_back_buffer();
  const format fmt = runtime->get_device()->get_resource_desc(back_buffer).texture.format;
  const uint32_t bytes = fmt == format::r16g16b16a16_float ? 8u : 4u;
  std::vector<uint8_t> pixels(static_cast<size_t>(width) * height * bytes);
  if (width == 0 || !runtime->capture_screenshot(pixels.data())) {
    ShowToast("PNG Screenshot failed");
    return;
  }
  SYSTEMTIME st = {};
  GetLocalTime(&st);
  wchar_t fname[64];
  std::swprintf(fname, 64, L"ERDLSS_%04u%02u%02u_%02u%02u%02u.png", st.wYear, st.wMonth, st.wDay, st.wHour, st.wMinute,
                st.wSecond);
  const fs::path out_path = g_addon_dir / L"shots" / fname;
  char narrow_name[64];
  std::snprintf(narrow_name, sizeof(narrow_name), "shots/ERDLSS_%04u%02u%02u_%02u%02u%02u.png", st.wYear, st.wMonth,
                st.wDay, st.wHour, st.wMinute, st.wSecond);
  const uint32_t dxgi_fmt = static_cast<uint32_t>(fmt);
  std::thread([path = out_path, label = std::string(narrow_name), width, height, dxgi_fmt,
               buf = std::move(pixels)]() {
    if (erdlss::WriteBackBufferPng(path, width, height, dxgi_fmt, buf.data(), buf.size()))
      ShowToast("Saved " + label);
    else
      ShowToast("PNG save failed");
  }).detach();
}

void OnReshadePresent(effect_runtime* runtime) {
  if (g_png_shot_pending.load(std::memory_order_relaxed) == 1) {
    g_png_shot_pending.store(0, std::memory_order_relaxed);
    CaptureCleanPngAsync(runtime);
  }
  if (g_drs_probe.running()) {
    erdlss::DrsObservation obs;
    {
      std::lock_guard lock(g_drs_obs_mutex);
      obs = g_drs_obs;
    }
    g_drs_probe.OnFrame(g_frame.load(), obs);
  }
  {
    std::lock_guard lock(g_drs_mutex);
    if (g_drs_forcing) g_engine_res.Write(g_drs_offset, g_drs_values, sizeof(g_drs_values));
  }
  // The ported grass path (mode 1) or the stream-output path for everything (mode 0); then the stream-output path for
  // trees (mode 1) or characters, if the full one is not running.
  if (g_config.wind_motion && !(g_config.wind_mode == 1 ? g_port_ready.load() : g_wind_ready.load()) &&
      !g_wind_failed.load())
    StartWind(runtime);
  const bool trees = g_config.wind_motion && g_config.wind_mode == 1 && g_config.wind_trees && g_port_ready.load();
  if ((trees || g_config.npc_motion) && !(g_config.wind_motion && g_config.wind_mode == 0) && !g_wind_ready.load() &&
      !g_trees_failed.load())
    StartTrees(runtime);
  if (trees && g_wind_ready.load() && !g_trees_pipelines_added.load()) {
    std::lock_guard lock(g_wind_mutex);
    for (auto& [pipeline, source] : g_wind_sources)
      if (IsTreeMaterial(source.name) && !g_wind.IsWindPipeline(pipeline)) AddWindPipeline(pipeline, source);
    g_trees_pipelines_added = true;
  }
  if (g_config.npc_motion && g_wind_ready.load() && !g_skin.ready() && !g_skin_failed.load()) StartSkin();
  static std::string dump_request;  // the pending "mv" command, answered once its frames are saved
  static std::string burst_request;  // the armed "burst" command, pending as a dump once it fires
  if (g_burst_finals.load() > 0) CopyFinalImage(runtime);
  if (g_burst_fired.exchange(false)) {
    dump_request = burst_request;
    burst_request.clear();
  }
  static std::string stats_request;  // the pending "vegstats" command
  static int stats_frames = 0;
  static std::string wind_debug_request;  // the pending "winddebug" command
  static uint64_t wind_debug_frame = 0;
  static std::string tree_request;  // the pending "treedump" command
  static std::string profile_request;  // the pending "gpuprofile" command
  if (g_ui_profile_running.load(std::memory_order_relaxed)) {
    if (g_frame.load() > g_profiler.end() + 3) {
      command_queue* const queue = runtime->get_command_queue();
      queue->wait_idle();
      erdlss::g_marker_hook = nullptr;
      if (const uint32_t used = g_profiler.used(); used != 0)
        queue->get_immediate_command_list()->copy_query_heap_results(
            {reinterpret_cast<uint64_t>(g_profiler.heap())}, query_type::timestamp, 0, used,
            {reinterpret_cast<uint64_t>(g_profiler.readback())}, 0, sizeof(uint64_t));
      queue->flush_immediate_command_list();
      queue->wait_idle();
      std::vector<erdlss::GpuProfiler::PassSummary> passes;
      std::string summary = g_profiler.Summarize(&passes, 18);
      {
        std::lock_guard lock(g_ui_profile_mutex);
        g_ui_profile_status = std::move(summary);
        g_ui_profile_passes = std::move(passes);
      }
      g_ui_profile_running = false;
      ShowToast("GPU Pass Profile ready");
    }
    return;
  }
  if (profile_request.empty() && g_ui_profile_request.exchange(false)) {
    if (!g_profiler.ready() &&
        (g_device == nullptr || !g_profiler.Init(reinterpret_cast<ID3D12Device*>(g_device->get_native())))) {
      std::lock_guard lock(g_ui_profile_mutex);
      g_ui_profile_status = "could not create timestamp heap";
    } else {
      g_profiler.Arm(g_frame.load() + 2, 8, "ui");
      erdlss::g_marker_hook = &ProfileMarker;
      g_ui_profile_running = true;
      std::lock_guard lock(g_ui_profile_mutex);
      g_ui_profile_status = "Capturing 8 frames...";
    }
    return;
  }
  if (!profile_request.empty()) {
    if (g_frame.load() > g_profiler.end() + 3) {
      command_queue* const queue = runtime->get_command_queue();
      queue->wait_idle();
      erdlss::g_marker_hook = nullptr;
      // Through ReShade's API: the immediate list is only submitted when ReShade recorded something into it.
      if (const uint32_t used = g_profiler.used(); used != 0)
        queue->get_immediate_command_list()->copy_query_heap_results(
            {reinterpret_cast<uint64_t>(g_profiler.heap())}, query_type::timestamp, 0, used,
            {reinterpret_cast<uint64_t>(g_profiler.readback())}, 0, sizeof(uint64_t));
      queue->flush_immediate_command_list();
      queue->wait_idle();
      FinishRemote(profile_request, g_profiler.Write(g_addon_dir / L"shots"));
      profile_request.clear();
    }
    return;
  }
  if (!tree_request.empty()) {
    if (g_frame.load() > g_tree_end.load() + 3) {
      command_queue* const queue = runtime->get_command_queue();
      queue->wait_idle();
      // Through ReShade's API: the immediate list is only submitted when ReShade recorded something into it.
      queue->get_immediate_command_list()->copy_buffer_region(
          {reinterpret_cast<uint64_t>(g_tree_dump.output())}, 0, {reinterpret_cast<uint64_t>(g_tree_dump.readback())}, 0,
          erdlss::TreeDump::size());
      queue->flush_immediate_command_list();
      queue->wait_idle();
      FinishRemote(tree_request, g_tree_dump.Write(g_addon_dir / L"shots"));
      tree_request.clear();
      g_tree_end = 0;
    }
    return;
  }
  if (!wind_debug_request.empty()) {
    if (g_wind.debug_captured() || g_frame.load() > wind_debug_frame + 300) {
      runtime->get_command_queue()->wait_idle();
      std::string text = g_wind.DebugText();
      const fs::path dir = g_addon_dir / L"shots";
      std::error_code dir_ec;
      fs::create_directories(dir, dir_ec);
      std::ofstream(dir / L"winddebug.txt", std::ios::app) << "== frame " << g_frame.load() << "\n" << text;
      FinishRemote(wind_debug_request, "appended to shots/winddebug.txt");
      wind_debug_request.clear();
    }
    return;
  }
  if (!stats_request.empty()) {
    if (--g_stats_remaining <= 0) {
      g_stats_remaining = 0;
      FinishRemote(stats_request, WriteMaterialStats(stats_frames));
      stats_request.clear();
    }
    return;
  }
  if (!dump_request.empty()) {
    const uint64_t frame = g_frame.load();
    bool done;
    {
      std::lock_guard lock(g_dump_mutex);
      if (g_dump_remaining.load() > 0 && frame > g_dump_start + 600) g_dump_remaining = 0;  // no TAA (menu?)
      done = g_dump_remaining.load() == 0 && g_burst_finals.load() == 0 && frame > g_dump_last + 3;
    }
    if (done) {
      FinishRemote(dump_request, WriteDumps(runtime->get_command_queue()));
      dump_request.clear();
    }
    return;
  }
  if (!g_config.remote_control) return;
  static uint64_t counter = 0;
  if (++counter % 10 != 0) return;
  const fs::path request = g_addon_dir / L"remote.txt";
  std::error_code ec;
  if (!fs::exists(request, ec)) return;
  std::string line, command, arg, arg2;
  {
    std::ifstream in(request);
    std::getline(in, line);
    std::istringstream(line) >> command >> arg >> arg2;
  }
  fs::remove(request, ec);
  std::string result = "ok";
  if (command == "vegstats") {
    stats_frames = std::max(1, std::min(std::atoi(arg.c_str()), 600));
    {
      std::lock_guard lock(g_stats_mutex);
      g_stats.clear();
      g_time_samples.clear();
    }
    g_stats_remaining = stats_frames;
    stats_request = command + " " + arg;
    return;
  }
  if (command == "burst") {  // "burst <frames> <part of a pipeline name>": armed until such a pipeline draws
    if (arg2.empty()) {
      FinishRemote(command, "usage: burst <frames> <part of a pipeline name>");
      return;
    }
    {
      std::lock_guard lock(g_burst_mutex);
      g_burst_pattern = arg2;
    }
    g_burst_frames = std::clamp(std::atoi(arg.c_str()), 1, 16);
    g_burst_armed = true;
    burst_request = command + " " + arg + " " + arg2;
    FinishRemote(burst_request, "armed: waiting for a draw of a pipeline named *" + arg2 + "*");
    return;
  }
  if (command == "mv") {
    std::lock_guard lock(g_dump_mutex);
    g_dump_name = arg2.empty() ? "taa" : arg2;
    g_dump_start = g_frame.load() + 1;
    g_dump_last = 0;
    g_dump_remaining = std::max(1, std::min(std::atoi(arg.c_str()), 16));
    dump_request = command + " " + arg + " " + arg2;
    return;
  }
  if (command == "gpuprofile") {  // "gpuprofile <frames> <name>"
    if (!g_profiler.ready() &&
        (g_device == nullptr || !g_profiler.Init(reinterpret_cast<ID3D12Device*>(g_device->get_native())))) {
      FinishRemote(command + " " + arg, "could not create the timestamp heap");
      return;
    }
    const int frames = std::clamp(std::atoi(arg.c_str()), 1, 240);
    g_profiler.Arm(g_frame.load() + 2, static_cast<uint32_t>(frames), arg2.empty() ? "frame" : arg2);
    erdlss::g_marker_hook = &ProfileMarker;
    profile_request = command + " " + arg + " " + arg2;
    return;
  }
  if (command == "treedump") {
    if (!g_tree_dump.ready() &&
        (g_device == nullptr || !g_tree_dump.Init(reinterpret_cast<ID3D12Device*>(g_device->get_native())))) {
      FinishRemote(command + " " + arg, "could not create the tree dump pipeline");
      return;
    }
    const uint64_t first = g_frame.load() + 1;
    g_tree_first = first;
    g_tree_end = first + std::max(1, std::min(std::atoi(arg.c_str()), 16));
    tree_request = command + " " + arg;
    return;
  }
  if (command == "capture") {
    result = CaptureScreenshot(runtime, arg.empty() ? "shot" : arg);
  } else if (command == "dlss") {
    SetDlssEnabled(arg == "on");
  } else if (command == "sharpen") {
    g_config.game_sharpening = arg == "on";
  } else if (command == "strength") {
    g_config.sharpen_strength = std::strtof(arg.c_str(), nullptr);
  } else if (command == "preset") {
    g_config.preset = std::atoi(arg.c_str());
    g_recreate = true;
  } else if (command == "wind") {
    g_config.wind_motion = arg == "on";
  } else if (command == "windstats") {
    result = WindStats();
  } else if (command == "windtime") {
    g_wind.set_time_step(std::strtof(arg.c_str(), nullptr));
  } else if (command == "windresolve") {
    g_wind.set_resolve_draw(arg != "off");
  } else if (command == "winddepth") {
    g_wind.set_depth_tolerance(std::strtof(arg.c_str(), nullptr));
    g_wind_port.set_depth_tolerance(std::strtof(arg.c_str(), nullptr));
  } else if (command == "hwfill" || command == "hwexec" || command == "hwwatch") {
    // hwfill: execute breakpoint on the cbSceneParam fill (0x141A340F0 in 1.16) with a view-list snapshot.
    // hwexec <static va>: execute breakpoint (slot 2). hwwatch <address> [size]: write watch (slot 1).
    const uintptr_t base = reinterpret_cast<uintptr_t>(GetModuleHandleW(nullptr));
    bool ok;
    if (command == "hwfill") {
      ok = erdlss::HwBreakpoints::Arm(0, base + 0x1A340F0, erdlss::HwBreakpoints::Kind::kExecute, 1, 4, true);
    } else if (command == "hwexec") {
      const uintptr_t va = std::stoull(arg, nullptr, 16);
      ok = va > 0x140000000 &&
           erdlss::HwBreakpoints::Arm(2, base + (va - 0x140000000), erdlss::HwBreakpoints::Kind::kExecute, 1, 8, false);
    } else {
      const uintptr_t address = std::stoull(arg, nullptr, 16);
      const int size = arg2.empty() ? 4 : std::atoi(arg2.c_str());
      ok = erdlss::HwBreakpoints::Arm(1, address, erdlss::HwBreakpoints::Kind::kWrite, size, 8, false);
    }
    result = ok ? "armed" : "could not arm";
  } else if (command == "hwhits") {
    result = arg.empty() ? erdlss::HwBreakpoints::Describe(0) + "\n" + erdlss::HwBreakpoints::Describe(1) + "\n" +
                               erdlss::HwBreakpoints::Describe(2)
                         : erdlss::HwBreakpoints::Describe(std::atoi(arg.c_str()));
  } else if (command == "hwoff") {
    erdlss::HwBreakpoints::DisarmAll();
  } else if (command == "drsptr") {
    // drsptr <hex rva> [hex offset ...]: p = base + rva, then p = [p] + offset per offset; prints p and [p]
    const uintptr_t base = reinterpret_cast<uintptr_t>(GetModuleHandleW(nullptr));
    std::istringstream words(line);
    std::string skip, token;
    words >> skip >> token;
    uintptr_t p = base + std::stoull(token, nullptr, 16);
    bool ok = true;
    while (ok && words >> token) {
      uintptr_t next = 0;
      ok = erdlss::DrsProbe::Read(p, &next, 8) && next != 0;
      p = next + std::stoull(token, nullptr, 16);
    }
    uintptr_t value = 0;
    erdlss::DrsProbe::Read(p, &value, 8);
    char text[128];
    std::snprintf(text, sizeof(text), "%s 0x%llx, holds 0x%llx", ok ? "address" : "broken chain at",
                  static_cast<unsigned long long>(p), static_cast<unsigned long long>(value));
    result = text;
  } else if (command == "drsprobe") {
    // drsprobe <hex address> <hex size> [value]
    const float value = line.find_first_of('.') != std::string::npos
                            ? std::strtof(line.substr(line.find_last_of(' ') + 1).c_str(), nullptr)
                            : 0.67f;
    result = g_drs_probe.Start(std::stoull(arg, nullptr, 16), std::stoull(arg2, nullptr, 16), value,
                               g_addon_dir / L"shots" / L"drsprobe.txt");
  } else if (command == "drsstatus") {
    erdlss::DrsObservation obs;
    {
      std::lock_guard lock(g_drs_obs_mutex);
      obs = g_drs_obs;
    }
    char text[256];
    std::snprintf(text, sizeof(text), "%s; aa %.3f %.3f %.3f %.3f, post %.3f %.3f, scene %.3f %.3f, viewport %.0fx%.0f",
                  g_drs_probe.running() ? g_drs_probe.status().c_str() : "probe idle", obs.aa[0], obs.aa[1],
                  obs.aa[4], obs.aa[5], obs.post[0], obs.post[1], obs.percentages[0], obs.percentages[1],
                  obs.viewport[0], obs.viewport[1]);
    result = text;
  } else if (command == "drs") {
    result = DescribeEngineResolution();
  } else if (command == "drsforce") {
    // drsforce primary|secondary v0 v1 v2 v3, or drsforce off
    std::lock_guard lock(g_drs_mutex);
    if (arg == "off") {
      g_drs_forcing = false;
    } else {
      g_drs_offset = arg == "secondary" ? erdlss::EngineResolution::kSecondaryPercentage
                                        : erdlss::EngineResolution::kPrimaryPercentage;
      float v[4] = {1, 1, 1, 1};
      std::istringstream values(line);
      std::string skip;
      values >> skip >> skip;  // command and which
      int got = 0;
      while (got < 4 && values >> v[got]) ++got;
      if (got >= 1) {
        for (int i = got; i < 4; ++i) v[i] = v[got - 1];
        std::memcpy(g_drs_values, v, sizeof(v));
        g_drs_forcing = g_engine_res.global() != 0 || g_engine_res.Find();
      }
      char text[128];
      std::snprintf(text, sizeof(text), "%s %s %g %g %g %g", g_drs_forcing ? "forcing" : "not forcing", arg.c_str(),
                    g_drs_values[0], g_drs_values[1], g_drs_values[2], g_drs_values[3]);
      result = text;
    }
  } else if (command == "npc") {  // "npc" alone reports; "npc on|off" switches (and saves)
    if (!arg.empty()) {
      g_config.npc_motion = arg == "on";
      SaveConfig();
    }
    runtime->get_command_queue()->wait_idle();
    result = std::string(g_config.npc_motion ? "on" : "off") + ", " +
             (g_skin.ready() ? g_skin.Stats(g_frame.load()) : "not running: " + g_skin.status()) + "; " +
             std::to_string(g_wind.skin_pipeline_count()) + " character pipelines, " +
             std::to_string(g_wind.skin_draws()) + " streamed draws so far; " + NpcDrawStats();
  } else if (command == "reflex") {  // "reflex" alone reports; "reflex off|on|boost" switches (and saves)
    if (!arg.empty()) {
      g_config.reflex = arg == "boost" ? 2 : arg == "on" ? 1 : 0;
      ApplyReflexSettings();
      SaveConfig();
    }
    result = g_fg.loaded()    ? "through Streamline: " + g_fg.status()
             : g_nvidia_ready ? g_reflex.SleepStatus()
                              : DlssStatus();
  } else if (command == "fg") {  // "fg" alone reports; "fg 0|2-6|dynamic" switches (and saves)
    if (!arg.empty()) {
      const int mode = arg == "dynamic" ? -1 : std::atoi(arg.c_str());
      g_config.frame_generation = mode < 0 ? -1 : mode < 2 ? 0 : std::min(mode, 6);
      g_fg.SetMode(g_config.frame_generation);
      SaveConfig();
    }
    result = "FrameGeneration=" + std::to_string(g_config.frame_generation) + ", " +
             (g_fg.loaded() ? g_fg.status() : "Streamline not loaded: " + g_fg.status());
  } else if (command == "ssr") {  // "ssr" alone reports; "ssr on|off" switches (and saves)
    if (!arg.empty()) {
      g_config.water_reflections = arg == "on";
      SaveConfig();
    }
    std::lock_guard lock(g_ssr_mutex);
    char text[400];
    std::snprintf(text, sizeof(text),
                  "%s, %s; textures %ux%u, share %.1fx%.1f, %.0f MB; chains %llu, water draws %llu, mip draws %llu, "
                  "lit draws %llu (%llu in lists decided at submission), misses %llu; previous frame whole: %s",
                  g_config.water_reflections ? "on" : "off",
                  g_ssr_failed ? g_water_ssr.status().c_str() : g_ssr_chain.load() ? "running" : "not running",
                  g_water_ssr.width(), g_water_ssr.height(), g_water_ssr.share_width(), g_water_ssr.share_height(),
                  static_cast<double>(g_water_ssr.bytes()) / 1048576.0,
                  static_cast<unsigned long long>(g_ssr_chains.load()),
                  static_cast<unsigned long long>(g_ssr_water.load()),
                  static_cast<unsigned long long>(g_ssr_steps.load()), static_cast<unsigned long long>(g_ssr_lit.load()),
                  static_cast<unsigned long long>(g_ssr_lit_dual.load()),
                  static_cast<unsigned long long>(g_ssr_misses.load()),
                  g_ssr_prev_full.load() + 2 >= g_frame.load() && g_ssr_prev_full.load() != 0 ? "yes" : "no");
    result = text;
  } else if (command == "reflexlat") {  // the frame timeline; "reflexlat markers on|off" also marks with Reflex off
    if (arg == "markers") g_reflex.set_markers(arg2 == "on");
    result = g_nvidia_ready ? g_reflex.Timeline() : DlssStatus();
  } else if (command == "objblur") {  // "objblur" alone reports; "objblur on|off" switches (and saves)
    if (!arg.empty()) {
      SetObjectBlur(arg == "on");
      SaveConfig();
    }
    result = std::string(g_config.object_blur ? "on" : "off") + ", " + g_object_blur.status() + ", " +
             std::to_string(g_object_blur.copies()) + " camera copies, " + std::to_string(g_object_blur.transforms()) +
             " transforms";
  } else if (command == "npcstage") {
    if (!arg.empty()) g_npc_stage = std::clamp(std::atoi(arg.c_str()), 1, 3);
    result = "stage " + std::to_string(g_npc_stage.load());
  } else if (command == "npctest") {  // "npctest <m>": shift every previous pose (0 = off)
    g_skin.set_test_offset(std::strtof(arg.c_str(), nullptr));
  } else if (command == "npcdist") {
    g_skin.set_max_distance(std::strtof(arg.c_str(), nullptr));
  } else if (command == "npcbones") {
    g_skin.set_max_bones(static_cast<uint32_t>(std::clamp(std::atoi(arg.c_str()), 1, 1365)));
  } else if (command == "windtrees") {
    g_config.wind_trees = arg != "off";
  } else if (command == "treebatch") {  // "on", "off" (inline, as before), "verify", "alternate": see g_tree_mode
    if (!arg.empty()) {
      g_tree_mode = arg == "off" ? 0 : arg == "verify" ? 2 : arg == "alternate" ? 3 : 1;
      g_wind.set_tree_verify(g_tree_mode.load() == 2);
    }
    static const char* const kResults[] = {"tree wind patches inline", "tree wind patches run before their lists",
                                           "tree wind patches run before their lists, checked at each draw",
                                           "tree wind patches before their lists in odd frames, inline in even ones"};
    result = kResults[std::clamp(g_tree_mode.load(), 0, 3)];
  } else if (command == "windprepass") {
    g_config.wind_prepass = arg != "off";
  } else if (command == "windcost") {
    g_wind_port.set_cost_mode(std::atoi(arg.c_str()));
  } else if (command == "windmerge") {
    g_wind_port.set_merge(arg != "off");
    g_wind_port.set_merge_debug(arg == "drawn" ? 2 : arg == "merged" ? 1 : 0);
  } else if (command == "windfull") {
    g_wind.set_full_draw(arg != "off");
  } else if (command == "winddebug") {
    g_wind.RequestDebug();
    wind_debug_request = command;
    wind_debug_frame = g_frame.load();
    return;
  } else if (command == "vmask") {
    g_config.vegetation_mask = std::strtof(arg.c_str(), nullptr);
  } else if (command == "vmaskall") {
    g_config.mask_everything = arg == "on";
  } else if (command == "ca") {
    g_config.chromatic_aberration = arg == "on";
  } else if (command == "scale") {
    // scale <render scale>: not saved
    if (!arg.empty()) {
      g_rr_active = false;
      g_config.render_scale = erdlss::NormalizeRenderScale(std::strtof(arg.c_str(), nullptr), kMinRenderScale);
      if (g_config.render_scale < 1.0f) g_track_resource_states = true;
    }
    char text[160];
    std::snprintf(text, sizeof(text), "render scale %.3f, engine %.3f, rendering %ux%u of %ux%u",
                  g_config.render_scale.load(), g_render_scale.Get(), g_input_width.load(), g_input_height.load(),
                  g_render_width.load(), g_render_height.load());
    result = text;
  } else if (command == "stretch") {
    // stretch on|off: stretch the render-size inputs of the passes after the TAA (development)
    if (!arg.empty()) g_stretch_inputs = arg != "off";
    result = g_stretch_inputs ? "stretch on" : "stretch off";
  } else if (command == "jitter") {
    // jitter <phases>: the TAA's jitter cycle while upscaling, 8 = the game's, 0 = from the scale (development)
    if (!arg.empty()) g_jitter_phases = static_cast<uint32_t>(std::clamp(std::atoi(arg.c_str()), 0, 64));
    result = g_taa_jitter.status();
  } else if (command == "rtskip" || command == "rtrefit" || command == "rtfeedback" || command == "rtinfo" ||
             command == "rtdist" || command == "rtconstrain" || command == "rtraw") {
    if (command == "rtraw" && !arg.empty()) g_rt_raw = arg == "on";
    if (command == "rtconstrain" && !arg.empty()) g_rt_constrain = std::clamp(std::atoi(arg.c_str()), -1, 1);
    // ray tracing development switches (see OnDispatch); rtinfo: per-frame counts since the last rtinfo
    if (command == "rtskip" && !arg.empty()) g_rt_skip = static_cast<uint32_t>(std::atoi(arg.c_str()));
    if (command == "rtrefit" && !arg.empty()) g_rt_refit_every = static_cast<uint32_t>(std::clamp(std::atoi(arg.c_str()), 1, 16));
    if (command == "rtfeedback" && !arg.empty()) g_rt_feedback = std::clamp(std::strtof(arg.c_str(), nullptr), 0.0f, 0.995f);
    if (command == "rtdist" && !arg.empty()) {
      g_rt_near = (std::max)(0.0f, std::strtof(arg.c_str(), nullptr));
      if (!arg2.empty()) g_rt_far = (std::max)(g_rt_near.load(), std::strtof(arg2.c_str(), nullptr));
    }
    static uint64_t last_frame = 0, last[6] = {};
    const uint64_t now[6] = {g_rt_anim.load(), g_rt_refits.load(), g_rt_skipped.load(), g_rt_tlas.load(),
                             g_rt_rays.load(), g_rt_edits.load()};
    const uint64_t frames = (std::max)(uint64_t{1}, g_frame.load() - last_frame);
    double per[6];
    for (int i = 0; i < 6; ++i) per[i] = double(now[i] - last[i]) / double(frames), last[i] = now[i];
    last_frame = g_frame.load();
    char text[768];
    const uint64_t hits = g_rt_dist_hits.exchange(0), misses = g_rt_dist_misses.exchange(0);
    const uint64_t mismatches = g_rt_mismatches.exchange(0);
    std::snprintf(text, sizeof(text),
                  "distance schedule near %.0f m far %.0f m: structures %u / %u / %u, lookups %llu hit %llu missed, "
                  "instance reads %llu ok %llu failed; "
                  "raw %d, skip %u, refit every %u, feedback %.3f, constrain %d; per frame over %llu: %.1f animation dispatches, %.1f refits "
                  "(%.1f skipped, %.2f following their animation against the schedule), %.2f top-level builds, %.2f DispatchRays, %.2f denoiser edits; totals: %llu denoiser "
                  "dispatches, edit failures at steps 1-6: %llu %llu %llu %llu %llu %llu",
                  g_rt_near.load(), g_rt_far.load(), g_rt_buckets[0].load(), g_rt_buckets[1].load(),
                  g_rt_buckets[2].load(), static_cast<unsigned long long>(hits),
                  static_cast<unsigned long long>(misses),
                  static_cast<unsigned long long>(g_rt_instance_reads.load()),
                  static_cast<unsigned long long>(g_rt_instance_fails.load()),
                  g_rt_raw.load() ? 1 : 0, g_rt_skip.load(), g_rt_refit_every.load(), g_rt_feedback.load(),
                  g_rt_constrain.load(),
                  static_cast<unsigned long long>(frames), per[0], per[1], per[2],
                  static_cast<double>(mismatches) / static_cast<double>(frames), per[3], per[4], per[5],
                  static_cast<unsigned long long>(g_rt_denoise.load()),
                  static_cast<unsigned long long>(g_rt_edit_fail[1].load()),
                  static_cast<unsigned long long>(g_rt_edit_fail[2].load()),
                  static_cast<unsigned long long>(g_rt_edit_fail[3].load()),
                  static_cast<unsigned long long>(g_rt_edit_fail[4].load()),
                  static_cast<unsigned long long>(g_rt_edit_fail[5].load()),
                  static_cast<unsigned long long>(g_rt_edit_fail[6].load()));
    result = text;
  } else if (command == "passlog") {
    g_passlog_frame = g_frame.load() + 1;
    result = "logging the next frame's named draws to shots/passlog.txt";
  } else if (command == "rtgen") {
    // rtgen [0-4]: the sun shadow dispatch's ray generation shader: the game's, our port, our port + render-size AO
    // with PCG noise, the same with blue noise, the same with blue noise animated over frames
    if (!arg.empty()) g_rt_shadow_raygen = std::clamp(std::atoi(arg.c_str()), 0, 4);
    result = "shadow ray generation " + std::to_string(g_rt_shadow_raygen.load()) + "; " +
             erdlss::rt_pipeline::Status() + "; redirected " + std::to_string(g_rt_raygen_redirects.load()) + ", unmapped " +
             std::to_string(g_rt_raygen_unmapped.load()) + "; our AO " + (OurAoActive() ? "on" : "off") +
             ": game AO dispatches skipped " + std::to_string(g_rt_ao_skipped.load()) + ", copies " +
             std::to_string(g_rt_ao_copies.load()) + " (failed " + std::to_string(g_rt_ao_copy_failed.load()) +
             "), drawn " + std::to_string(g_ao_upscales.load()) + "; frame index writes " +
             std::to_string(g_rt_frame_index_writes.load()) + " (failed " + std::to_string(g_rt_frame_index_fails.load()) +
             ")";
  } else if (command == "rtsamples") {
    if (!arg.empty()) {
      g_rt_ao_samples = static_cast<uint32_t>(std::clamp(std::atoi(arg.c_str()), 0, 16));
      g_rt_shadow_samples = static_cast<uint32_t>(std::clamp(std::atoi(arg2.c_str()), 0, 16));
    }
    result = RayGenFieldsText();
  } else if (command == "rtalpha") {  // "rtalpha <ao> <shadow>": the alpha test per ray kind, on|off|game
    const auto parse = [](const std::string& v) { return v == "on" ? 1 : v == "off" ? 0 : -1; };
    if (!arg.empty()) {
      g_rt_ao_alpha = parse(arg);
      g_rt_shadow_alpha = parse(arg2.empty() ? std::string("game") : arg2);
    }
    result = RayGenFieldsText();
  } else if (command == "rtaolen") {  // "rtaolen <meters>": the AO rays' length; 0 = the game's
    if (!arg.empty()) g_rt_ao_length = (std::max)(0.0f, std::strtof(arg.c_str(), nullptr));
    result = RayGenFieldsText();
  } else if (command == "rtshadowfar") {  // "rtshadowfar <meters>": 1 opaque shadow ray beyond it; 0 = the game's
    if (!arg.empty()) g_rt_shadow_far = (std::max)(0.0f, std::strtof(arg.c_str(), nullptr));
    result = RayGenFieldsText();
  } else if (command == "rtrandom") {
    if (arg == "log") {
      std::lock_guard lock(g_rt_random_mutex);
      g_rt_random_log.clear();
      g_rt_random_logging = true;
    } else if (arg == "free" || arg == "game") {
      g_rt_random_mode = arg == "free" ? 1 : 0;
    }
    result = std::string("frameRandom ") + (g_rt_random_mode.load() == 1 ? "free" : "game's") + ", edits " +
             std::to_string(g_rt_random_edits.load()) + ", failed " + std::to_string(g_rt_random_fails.load()) +
             " (rtrandom log writes 64 values to the log)";
  } else if (command == "rrraw" || command == "rrpreset") {
    if (command == "rrraw" && !arg.empty()) g_rr_raw_mode = arg == "none" ? 0 : arg == "all" ? 2 : 1;
    if (command == "rrpreset" && !arg.empty()) {
      g_rr_preset = std::atoi(arg.c_str());
      g_recreate = true;
    }
    static const char* const kRaw[3] = {"none", "shadows", "all"};
    result = std::string("raw ") + kRaw[std::clamp(g_rr_raw_mode.load(), 0, 2)] + " (stochastic AO upscales " +
             std::to_string(g_ao_upscales.load()) + ")" + ", RR preset " +
             std::to_string(g_rr_preset.load()) + "; " + DlssStatus();
  } else if (command == "rrdump") {
    std::lock_guard lock(g_dump_mutex);
    g_rr_dump_name = arg.empty() ? "rr" : arg;
    result = "dumping the next Ray Reconstruction frame's guides to shots/" + g_rr_dump_name + "_*.bin";
  } else if (command == "rr") {
    // rr on|off: Ray Reconstruction instead of super resolution (saved)
    if (!arg.empty()) {
      SetRayReconstruction(arg == "on");
      SaveConfig();
    }
    result = std::string("Ray Reconstruction ") + (g_config.ray_reconstruction ? "on" : "off") +
             (g_nvidia_ready && g_dlss.rr_available() ? "" : " (not available)") + ", ray tracing " +
             (RayTracingActive() ? "on" : "off") + ", feature " +
             (g_nvidia_ready && g_dlss.has_feature() ? (g_dlss.feature_rr() ? "RR" : "SR") : "none") +
             ", guides drawn " +
             std::to_string(g_guides_runs.load()) + " times (last frame " + std::to_string(g_guides_frame.load()) +
             ", now " + std::to_string(g_frame.load()) + ")" + (g_rr_guides_failed ? ", guides failed" : "") +
             "; " + DlssStatus();
  } else if (command == "jitterinfo" || command == "jittersrc") {
    if (command == "jittersrc" && !arg.empty()) g_jitter_source = arg == "counter" ? 1 : 0;
    std::lock_guard lock(g_jitter_stats_mutex);
    std::string text = std::string("source ") + (g_jitter_source.load() == 1 ? "counter" : "scene") + "; matches";
    static const char* const kNames[12] = {"next", "next-y", "next-x", "next-xy", "cur", "cur-y",
                                           "cur-x", "cur-xy", "prev", "prev-y", "prev-x", "prev-xy"};
    for (int i = 0; i < 12; ++i)
      if (g_jitter_matches[i] != 0) text += std::string(" ") + kNames[i] + "=" + std::to_string(g_jitter_matches[i]);
    text += "; mismatches " + std::to_string(g_jitter_mismatches) + ", counter unread " +
            std::to_string(g_jitter_unread);
    for (const std::string& sample : g_jitter_samples) Log(reshade::log::level::info, "Jitter mismatch " + sample);
    result = text;
  } else if (command == "sceneinfo") {
    result = "scene constants from other cameras rejected: " + std::to_string(g_scene_rejected.load());
  } else if (command == "prect") {
    // prect on|off: the screen copy's rectangle of particle effects after the TAA
    if (!arg.empty()) g_screen_rect_fix = arg != "off";
    result = std::string("screen copy rectangles ") + (g_screen_rect_fix.load() ? "on" : "off");
  } else if (command == "psizes") {
    // psizes on|off: the scanned render-size constants of particles after the TAA (FixParticleSizes)
    if (!arg.empty()) g_particle_sizes = arg != "off";
    size_t pipelines = 0, places = 0;
    {
      std::lock_guard lock(g_particle_slots_mutex);
      pipelines = g_particle_slots.size();
      for (const auto& [pipeline, p] : g_particle_slots) places += p.slots.size();
    }
    result = std::string("particle sizes ") + (g_particle_sizes.load() ? "on" : "off") + ": " +
             std::to_string(pipelines) + " pipelines scanned, " + std::to_string(places) + " places, " +
             std::to_string(g_particle_size_fixes.load()) + " draws corrected";
  } else if (command == "dualrule") {
    if (!arg.empty()) g_dual_rule = std::clamp(std::atoi(arg.c_str()), 0, 3);
    result = "dual rule " + std::to_string(g_dual_rule.load());
  } else if (command == "surprises") {
    // surprises [reset]: the kinds drawn on the unexpected side of the TAA, most often first
    std::lock_guard lock(g_kinds_mutex);
    if (arg == "reset") {
      g_surprises.clear();
      g_surprise_lines = 0;
      result = "reset";
    } else {
      std::vector<std::pair<uint64_t, Surprise>> top(g_surprises.begin(), g_surprises.end());
      std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) {
        return a.second.after + a.second.before > b.second.after + b.second.before;
      });
      result = std::to_string(top.size()) + " kinds";
      for (size_t i = 0; i < top.size() && i < 12; ++i)
        result += "; " + KindName(top[i].first) + ": " + std::to_string(top[i].second.after) + " after, " +
                  std::to_string(top[i].second.before) + " before (state " + std::to_string(top[i].second.state) +
                  ")";
    }
  } else if (command == "dualinfo" || command == "dual") {
    if (command == "dual" && !arg.empty()) g_dual_enabled = arg != "off";
    result = std::string(g_dual_enabled.load() ? "on" : "off") + ", rule " + std::to_string(g_dual_rule.load()) +
             "; lists decided at submission: " +
             std::to_string(g_dual_lists.load()) + " (" +
             std::to_string(g_dual_after.load()) + " landed after the TAA), draws recorded twice: " +
             std::to_string(g_dual_draws.load()) + "; lists on the unexpected side: " +
             std::to_string(g_unhandled_after.load()) + " uncorrected after the TAA, " +
             std::to_string(g_unhandled_before.load()) + " corrected before it";
  } else if (command == "postinfo" || command == "postfix") {
    // postfix on|off: correct the passes after the TAA to full size (development)
    if (command == "postfix") g_post_fix = arg != "off";
    char text[256];
    std::snprintf(text, sizeof(text), "post fixes %s, %llu passes corrected; stretch %s (%llu runs); motion %s, "
                  "emissive %s, half depth %s",
                  g_post_fix ? "on" : "off", static_cast<unsigned long long>(g_post_fixes.load()),
                  g_stretch_failed ? "failed" : g_stretch.ready() ? "ready" : "not started",
                  static_cast<unsigned long long>(g_stretch.runs()), g_motion_src.load() ? "known" : "unknown",
                  g_emissive.load() ? "known" : "unknown", g_half_depth.load() ? "known" : "unknown");
    result = std::string(text) + "; " + g_taa_jitter.status();
  } else if (command == "upscaleat") {
    g_upscale_at_composite = arg == "composite";
    g_recreate = true;
    result = g_upscale_at_composite ? "upscaling at the composite (tonemapped input)" : "upscaling at the TAA";
  } else if (command == "mvbasis") {
    g_mv_full_basis = arg == "full";
    g_reset = true;
    result = g_mv_full_basis ? "motion vectors in output heights" : "motion vectors in render heights";
  } else {
    result = "unknown command";
  }
  FinishRemote(command + " " + arg, result);
}

// --- UI helpers: hotkey picker, VRAM bar, floating Mini Performance HUD, and Toast pill --------------------

struct HotkeyOption {
  int vk;
  const char* label;
};

constexpr HotkeyOption kHotkeyOptions[] = {
    {0, "Off"},
    {VK_F6, "F6"},
    {VK_F7, "F7"},
    {VK_F8, "F8"},
    {VK_F9, "F9"},
    {VK_F10, "F10"},
    {VK_F11, "F11"},
    {VK_F12, "F12"},
    {VK_INSERT, "Insert"},
    {VK_PAUSE, "Pause"},
    {VK_SCROLL, "Scroll Lock"},
    {VK_NUMPAD0, "Numpad 0"},
    {VK_NUMPAD1, "Numpad 1"},
    {VK_NUMPAD2, "Numpad 2"},
    {VK_NUMPAD3, "Numpad 3"},
    {VK_NUMPAD4, "Numpad 4"},
    {VK_NUMPAD5, "Numpad 5"},
    {VK_NUMPAD6, "Numpad 6"},
    {VK_NUMPAD7, "Numpad 7"},
    {VK_NUMPAD8, "Numpad 8"},
    {VK_NUMPAD9, "Numpad 9"},
};

std::string HotkeyLabel(int vk) {
  for (const HotkeyOption& opt : kHotkeyOptions)
    if (opt.vk == vk) return opt.label;
  char buf[24];
  std::snprintf(buf, sizeof(buf), "VK 0x%02X", vk);
  return buf;
}

bool HotkeyCombo(const char* label, int* vk) {
  const std::string preview = HotkeyLabel(*vk);
  bool changed = false;
  if (ImGui::BeginCombo(label, preview.c_str())) {
    for (const HotkeyOption& opt : kHotkeyOptions) {
      if (ImGui::Selectable(opt.label, *vk == opt.vk)) {
        *vk = opt.vk;
        changed = true;
      }
    }
    ImGui::EndCombo();
  }
  return changed;
}

ImVec4 VramBarColor(float pct) {
  if (pct >= 90.0f) return ImVec4(0.88f, 0.25f, 0.22f, 1.0f);
  if (pct >= 80.0f) return ImVec4(0.90f, 0.65f, 0.18f, 1.0f);
  return ImVec4(0.24f, 0.72f, 0.42f, 1.0f);
}

void DrawVramBar(uint64_t used_bytes, uint64_t budget_bytes, float pct, float width) {
  if (budget_bytes == 0) return;
  char text[64];
  std::snprintf(text, sizeof(text), "VRAM %.2f / %.2f GB (%.0f%%)",
                static_cast<double>(used_bytes) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(budget_bytes) / (1024.0 * 1024.0 * 1024.0), pct);
  ImGui::PushStyleColor(ImGuiCol_PlotHistogram, VramBarColor(pct));
  ImGui::ProgressBar(std::clamp(pct / 100.0f, 0.0f, 1.0f), ImVec2(width, 0.0f), text);
  ImGui::PopStyleColor();
}

// Color-coded frame-time pacing graph (green <= 1.35x avg, amber <= 2.0x avg, red > 2.0x spike) with target line.
void DrawFrameTimeGraph(const float* samples, size_t n, float avg_ms, float max_ms, float target_ms, float height) {
  if (samples == nullptr || n < 2) return;
  const float avail_w = ImGui::GetContentRegionAvail().x;
  const float w = std::max(80.0f, avail_w);
  const ImVec2 p0 = ImGui::GetCursorScreenPos();
  const ImVec2 p1(p0.x + w, p0.y + height);
  ImDrawList* const dl = ImGui::GetWindowDrawList();
  dl->AddRectFilled(p0, p1, IM_COL32(18, 22, 28, 210), 3.0f);
  const float ceiling = std::max(16.7f, max_ms);
  const float base_avg = std::max(2.0f, avg_ms);
  const float inner_w = w - 2.0f;
  const float inner_h = height - 2.0f;
  const float bar_w = inner_w / static_cast<float>(n);
  const float step = std::max(1.0f, bar_w);
  for (size_t i = 0; i < n; ++i) {
    const float ms = samples[i];
    const float frac = std::clamp(ms / ceiling, 0.02f, 1.0f);
    const float x0 = p0.x + 1.0f + static_cast<float>(i) * bar_w;
    const float x1 = std::min(p1.x - 1.0f, x0 + std::max(1.0f, step - (bar_w >= 3.0f ? 0.5f : 0.0f)));
    const float y0 = p1.y - 1.0f - frac * inner_h;
    const ImU32 col = (ms > base_avg * 2.0f && ms > 22.0f) ? IM_COL32(236, 74, 70, 245)
                    : (ms > base_avg * 1.35f)              ? IM_COL32(242, 184, 56, 235)
                                                           : IM_COL32(72, 214, 128, 220);
    dl->AddRectFilled(ImVec2(x0, y0), ImVec2(x1, p1.y - 1.0f), col);
  }
  if (target_ms > 0.5f && target_ms < ceiling) {
    const float ty = p1.y - 1.0f - (target_ms / ceiling) * inner_h;
    dl->AddLine(ImVec2(p0.x + 1.0f, ty), ImVec2(p1.x - 1.0f, ty), IM_COL32(95, 200, 245, 135), 1.0f);
  }
  dl->AddRect(p0, p1, IM_COL32(70, 82, 98, 160), 3.0f);
  ImGui::Dummy(ImVec2(w, height));
}

// Always-on lightweight ReShade overlay callback for the floating Mini Performance HUD, Hold-to-Compare pill,
// live Benchmark countdown pill, and Toasts. Fast-exits immediately with zero ImGui work whenever idle.
void OnReshadeOverlay(effect_runtime*) {
  const int shot_state = g_png_shot_pending.load(std::memory_order_relaxed);
  if (shot_state > 0) {
    if (shot_state == 2) g_png_shot_pending.store(1, std::memory_order_relaxed);
    return;  // clean screenshot frame: skip HUD and Toasts
  }

  const uint64_t now_ms = GetTickCount64();
  const bool toast_visible = now_ms < g_toast_until_ms.load(std::memory_order_relaxed);
  const bool compare_on = g_compare_active.load(std::memory_order_relaxed);
  const bool bench_on = g_bench_running.load(std::memory_order_relaxed);
  bool show_hud = g_config.show_hud;
  if (show_hud && g_config.hud_auto_hide) {
    const uint64_t cur_frame = g_frame.load(std::memory_order_relaxed);
    const uint64_t last_scene = g_last_scene_frame.load(std::memory_order_relaxed);
    if (last_scene == 0 || cur_frame > last_scene + 30) show_hud = false;
  }
  if (!show_hud && !toast_visible && !compare_on && !bench_on) return;

  const ImVec2 display = ImGui::GetIO().DisplaySize;
  if (display.x <= 0.0f || display.y <= 0.0f) return;

  constexpr ImGuiWindowFlags kOverlayFlags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize |
                                             ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing |
                                             ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoMove |
                                             ImGuiWindowFlags_NoInputs;
  const bool overlay_open = now_ms < g_overlay_last_ms.load(std::memory_order_relaxed) + 500;
  const bool hud_draggable = g_config.hud_free_pos && overlay_open;
  const ImGuiWindowFlags hud_flags =
      hud_draggable ? (ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize |
                       ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoNav)
                    : kOverlayFlags;

  if (show_hud) {
    float avg_fps = 0.0f, avg_ms = 0.0f, low1_fps = 0.0f, low01_fps = 0.0f, max_ms = 33.3f;
    uint32_t stutters = 0;
    float graph[erdlss::FrameTimeTracker::kHistory] = {};
    size_t graph_n = 0;
    uint64_t vram_used = 0, vram_budget = 0;
    float vram_pct = 0.0f;
    {
      std::lock_guard lock(g_telemetry_mutex);
      avg_fps = g_ft_tracker.avg_fps;
      avg_ms = g_ft_tracker.avg_ms;
      low1_fps = g_ft_tracker.low1_fps;
      low01_fps = g_ft_tracker.low01_fps;
      stutters = g_ft_tracker.stutter_count;
      max_ms = std::clamp(g_ft_tracker.max_ms * 1.15f, 16.7f, 66.7f);
      if (g_config.hud_graph && !g_config.hud_compact)
        graph_n = g_ft_tracker.CopyOrdered(graph, erdlss::FrameTimeTracker::kHistory);
      vram_used = g_vram_usage_bytes;
      vram_budget = g_vram_budget_bytes;
      vram_pct = g_vram_pct;
    }

    const float hud_scale = std::clamp(g_config.hud_scale, 0.80f, 1.40f);
    if (g_config.hud_free_pos) {
      const ImVec2 clamped(std::clamp(g_config.hud_pos_x, 0.0f, std::max(0.0f, display.x - 80.0f)),
                           std::clamp(g_config.hud_pos_y, 0.0f, std::max(0.0f, display.y - 40.0f)));
      ImGui::SetNextWindowPos(clamped, hud_draggable ? ImGuiCond_FirstUseEver : ImGuiCond_Always);
    } else {
      const int corner = std::clamp(g_config.hud_corner, 0, 3);
      const float ox = static_cast<float>(std::clamp(g_config.hud_offset_x, 0, 240));
      const float oy = static_cast<float>(std::clamp(g_config.hud_offset_y, 0, 240));
      const ImVec2 pos((corner & 1) ? display.x - ox : ox, (corner & 2) ? display.y - oy : oy);
      const ImVec2 pivot((corner & 1) ? 1.0f : 0.0f, (corner & 2) ? 1.0f : 0.0f);
      ImGui::SetNextWindowPos(pos, ImGuiCond_Always, pivot);
    }
    if (!g_config.hud_compact)
      ImGui::SetNextWindowSizeConstraints(ImVec2(260.0f * hud_scale, 0.0f), ImVec2(760.0f, 480.0f));
    ImGui::SetNextWindowBgAlpha(std::clamp(g_config.hud_opacity, 0.15f, 0.95f));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 6.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, g_config.hud_compact ? ImVec2(10.0f, 5.0f) : ImVec2(10.0f, 7.0f));
    if (ImGui::Begin("##EldenRingDLSS_HUD", nullptr, hud_flags)) {
      const bool scaled_font = std::fabs(hud_scale - 1.0f) > 0.01f;
      if (scaled_font) ImGui::PushFont(nullptr, ImGui::GetFontSize() * hud_scale);
      if (hud_draggable) {
        const ImVec2 cur = ImGui::GetWindowPos();
        if (std::fabs(cur.x - g_config.hud_pos_x) > 1.0f || std::fabs(cur.y - g_config.hud_pos_y) > 1.0f) {
          g_config.hud_pos_x = cur.x;
          g_config.hud_pos_y = cur.y;
          if (!ImGui::IsMouseDown(ImGuiMouseButton_Left)) SaveConfig();
        }
      }

      const bool dlss_on = g_config.enabled.load();
      const bool rr_on = RrProcessingActive();
      const float scale = g_config.render_scale.load();
      const bool fg_active = g_fg.loaded() && g_fg.generating();
      const uint32_t fg_mult = fg_active ? std::max<uint32_t>(2, g_fg.presented_multiplier()) : 1u;
      const float pc_lat = g_pc_latency_ms.load(std::memory_order_relaxed);
      const float gpu_busy = g_gpu_busy_ms.load(std::memory_order_relaxed);
      const int bottleneck = erdlss::ClassifyBottleneck(avg_ms, gpu_busy);
      const char* bn_tag = bottleneck == 1 ? "GPU" : bottleneck == 2 ? "CPU" : bottleneck == 3 ? "BAL" : "";
      const ImVec4 bn_col = bottleneck == 1 ? ImVec4(0.45f, 0.85f, 1.0f, 1.0f)
                          : bottleneck == 2 ? ImVec4(0.95f, 0.72f, 0.25f, 1.0f)
                                            : ImVec4(0.75f, 0.78f, 0.82f, 1.0f);
      const char* mode = !dlss_on ? "TAA" : rr_on ? "DLSS RR" : g_config.auto_drs ? "DRS" : (scale >= 0.99f ? "DLAA" : "DLSS");
      const bool drs_recent = g_config.auto_drs && now_ms < g_drs_direction_ms.load(std::memory_order_relaxed) + 2000;
      const int drs_dir = drs_recent ? g_drs_direction.load(std::memory_order_relaxed) : 0;
      const char* drs_arrow = drs_dir > 0 ? "^" : drs_dir < 0 ? "v" : "";
      const bool unfocused = !g_window_focused.load(std::memory_order_relaxed);
      const float target_ms = g_config.reflex_fps_cap > 0
                                  ? 1000.0f / static_cast<float>(g_config.reflex_fps_cap)
                                  : (g_config.auto_drs ? 1000.0f / static_cast<float>(g_config.auto_drs_target_fps) : 16.67f);

      if (g_config.hud_compact) {
        if (unfocused) {
          ImGui::TextColored(ImVec4(0.95f, 0.72f, 0.25f, 1.0f), "[BG]");
          ImGui::SameLine();
        }
        if (fg_active)
          ImGui::TextColored(ImVec4(0.45f, 0.92f, 0.58f, 1.0f), "%.0f FPS (FG %ux)",
                             avg_fps * static_cast<float>(fg_mult), fg_mult);
        else
          ImGui::TextColored(ImVec4(0.45f, 0.92f, 0.58f, 1.0f), "%.1f FPS", avg_fps);
        if (g_config.hud_show_low) {
          ImGui::SameLine();
          ImGui::TextDisabled("| 1%%:%.0f 0.1%%:%.0f", low1_fps, low01_fps);
        }
        if (g_config.hud_show_latency && pc_lat > 0.0f) {
          ImGui::SameLine();
          ImGui::TextDisabled("| %.1fms", pc_lat);
          if (bn_tag[0] != '\0') {
            ImGui::SameLine();
            ImGui::TextColored(bn_col, "[%s]", bn_tag);
          }
        }
        if (g_config.hud_show_vram && vram_budget > 0) {
          ImGui::SameLine();
          ImGui::TextColored(VramBarColor(vram_pct), "| %.1f/%.1fG",
                             static_cast<double>(vram_used) / (1024.0 * 1024.0 * 1024.0),
                             static_cast<double>(vram_budget) / (1024.0 * 1024.0 * 1024.0));
        }
        if (g_config.hud_show_mode) {
          ImGui::SameLine();
          if (dlss_on && scale < 0.99f)
            ImGui::TextDisabled("| %s %d%%%s", mode, static_cast<int>(std::lround(scale * 100.0f)), drs_arrow);
          else
            ImGui::TextDisabled("| %s", mode);
        }
      } else {
        if (hud_draggable) ImGui::TextColored(ImVec4(0.45f, 0.85f, 1.0f, 1.0f), "[Drag HUD]");
        if (unfocused) {
          ImGui::TextColored(ImVec4(0.95f, 0.72f, 0.25f, 1.0f), "[BG]");
          ImGui::SameLine();
        }
        if (fg_active) {
          const float disp_fps = avg_fps * static_cast<float>(fg_mult);
          ImGui::TextColored(ImVec4(0.45f, 0.92f, 0.58f, 1.0f), "%.0f FPS", disp_fps);
          ImGui::SameLine();
          ImGui::TextDisabled("(FG %ux | %.0f base  %.1fms)", fg_mult, avg_fps, avg_ms);
        } else {
          ImGui::TextColored(ImVec4(0.45f, 0.92f, 0.58f, 1.0f), "%.1f FPS", avg_fps);
          ImGui::SameLine();
          ImGui::TextDisabled("%.1f ms", avg_ms);
        }
        if (g_config.hud_show_low) {
          ImGui::SameLine();
          ImGui::TextDisabled("| 1%%:%.0f 0.1%%:%.0f", low1_fps, low01_fps);
        }

        if (g_config.hud_show_latency && (pc_lat > 0.0f || gpu_busy > 0.0f || stutters > 0)) {
          bool first = true;
          if (pc_lat > 0.0f) {
            ImGui::TextDisabled("Lat %.1fms", pc_lat);
            first = false;
          }
          if (gpu_busy > 0.0f) {
            if (!first) ImGui::SameLine();
            ImGui::TextDisabled("%sGPU %.1fms", first ? "" : "| ", gpu_busy);
            if (bn_tag[0] != '\0') {
              ImGui::SameLine();
              ImGui::TextColored(bn_col, "[%s]", bn_tag);
            }
            first = false;
          }
          if (stutters > 0) {
            if (!first) ImGui::SameLine();
            ImGui::TextColored(ImVec4(0.95f, 0.72f, 0.25f, 1.0f), "%sSpikes:%u", first ? "" : "| ", stutters);
          }
        }

        if (g_config.hud_show_mode) {
          const uint32_t iw = g_input_width.load(), ih = g_input_height.load();
          const uint32_t ow = g_render_width.load(), oh = g_render_height.load();
          const char* reflex_tag = g_config.reflex == 2                  ? " | Reflex+B"
                                   : (g_config.reflex == 1 || fg_active) ? " | Reflex"
                                                                         : "";
          if (dlss_on && iw != 0 && ow != 0 && (iw != ow || ih != oh)) {
            ImGui::Text("%s %d%%%s (%ux%u -> %ux%u)%s", mode, static_cast<int>(std::lround(scale * 100.0f)), drs_arrow,
                        iw, ih, ow, oh, reflex_tag);
          } else if (ow != 0) {
            ImGui::Text("%s (%ux%u)%s", mode, ow, oh, reflex_tag);
          } else {
            ImGui::Text("%s%s", mode, reflex_tag);
          }
        }

        if (g_config.hud_show_vram && vram_budget > 0) DrawVramBar(vram_used, vram_budget, vram_pct, -1.0f);
        if (g_vram_guard_tier2_paused.load(std::memory_order_relaxed))
          ImGui::TextColored(ImVec4(0.95f, 0.42f, 0.36f, 1.0f), "VRAM Guard T2: SSR + Tree Wind paused");
        else if (g_vram_guard_ssr_paused.load(std::memory_order_relaxed))
          ImGui::TextColored(ImVec4(0.95f, 0.72f, 0.25f, 1.0f), "VRAM Guard: Water SSR paused");
        if (g_config.hud_graph && graph_n > 2)
          DrawFrameTimeGraph(graph, graph_n, avg_ms, max_ms, target_ms, 34.0f * hud_scale);
      }
      if (scaled_font) ImGui::PopFont();
    }
    ImGui::End();
    ImGui::PopStyleVar(2);
  }

  if (compare_on) {
    static const char* const kCompareLabels[] = {
        "COMPARE: Native Game TAA (release key to restore DLSS)",
        "COMPARE: RCAS Sharpening OFF (release key to restore)",
        "COMPARE: Wind + NPC Motion Vectors OFF (release key to restore)",
    };
    const int cm = std::clamp(g_compare_active_mode, 0, 2);
    ImGui::SetNextWindowPos(ImVec2(display.x * 0.5f, 26.0f), ImGuiCond_Always, ImVec2(0.5f, 0.0f));
    ImGui::SetNextWindowBgAlpha(0.86f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 14.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(14.0f, 7.0f));
    ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1.0f, 0.85f, 0.35f, 1.0f));
    if (ImGui::Begin("##EldenRingDLSS_Compare", nullptr, kOverlayFlags))
      ImGui::TextUnformatted(kCompareLabels[cm]);
    ImGui::End();
    ImGui::PopStyleColor();
    ImGui::PopStyleVar(2);
  } else if (bench_on) {
    float rem = 0.0f;
    size_t n_frames = 0;
    std::string blabel;
    {
      std::lock_guard block(g_bench_mutex);
      rem = g_bench.RemainingSec(now_ms);
      n_frames = g_bench.samples.size();
      blabel = g_bench.label;
    }
    ImGui::SetNextWindowPos(ImVec2(display.x * 0.5f, 26.0f), ImGuiCond_Always, ImVec2(0.5f, 0.0f));
    ImGui::SetNextWindowBgAlpha(0.86f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 14.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(14.0f, 7.0f));
    ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.45f, 0.90f, 1.0f, 1.0f));
    if (ImGui::Begin("##EldenRingDLSS_BenchPill", nullptr, kOverlayFlags))
      ImGui::Text("BENCHMARK [%s]: %.1fs left (%zu frames)", blabel.c_str(), rem, n_frames);
    ImGui::End();
    ImGui::PopStyleColor();
    ImGui::PopStyleVar(2);
  } else if (toast_visible) {
    std::string msg;
    uint64_t start_ms = 0;
    {
      std::lock_guard lock(g_toast.mutex);
      msg = g_toast.message;
      start_ms = g_toast.start_ms;
    }
    if (!msg.empty() && now_ms >= start_ms) {
      const uint64_t age = now_ms - start_ms;
      if (age < ToastState::kDurationMs) {
        float alpha = 1.0f;
        const uint64_t fade_start = ToastState::kDurationMs - ToastState::kFadeMs;
        if (age > fade_start) alpha = 1.0f - static_cast<float>(age - fade_start) / static_cast<float>(ToastState::kFadeMs);
        alpha = std::clamp(alpha, 0.0f, 1.0f);
        ImGui::SetNextWindowPos(ImVec2(display.x * 0.5f, 26.0f), ImGuiCond_Always, ImVec2(0.5f, 0.0f));
        ImGui::SetNextWindowBgAlpha(0.82f * alpha);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 14.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(14.0f, 7.0f));
        ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.95f, 0.97f, 1.0f, alpha));
        if (ImGui::Begin("##EldenRingDLSS_Toast", nullptr, kOverlayFlags)) ImGui::TextUnformatted(msg.c_str());
        ImGui::End();
        ImGui::PopStyleColor();
        ImGui::PopStyleVar(2);
      }
    }
  }
}

// DLSS Frame Generation (FrameGeneration in the ini). Streamline loads with the game, so switching it on from off
// takes a restart; while it runs, the multiplier changes live.
void FrameGenerationOverlay() {
  const bool loaded = g_fg.loaded();
  // Off, 2x up to the GPU's maximum (4x until Streamline has said), and dynamic where supported.
  const int max = loaded ? std::clamp(g_fg.max_multiplier(), 2, 6) : 4;
  const bool dynamic = loaded && g_fg.dynamic_supported();
  const char* const names[] = {"Off", "2x", "3x", "4x", "5x", "6x", "Dynamic (up to the refresh rate)"};
  const int values[] = {0, 2, 3, 4, 5, 6, -1};
  int index = 0;
  for (int i = 0; i < 7; ++i)
    if (values[i] == g_config.frame_generation) index = i;
  const char* const preview = names[index];
  if (ImGui::BeginCombo("Frame generation", preview)) {
    for (int i = 0; i < 7; ++i) {
      if ((i >= 1 && i <= 5 && values[i] > max) || (i == 6 && !dynamic && g_config.frame_generation != -1)) continue;
      if (ImGui::Selectable(names[i], i == index)) {
        if (values[i] != 0) g_last_fg_mode = values[i];
        g_config.frame_generation = values[i];
        g_fg.SetMode(values[i]);
        SaveConfig();
        ShowToast(values[i] == 0 ? "Frame Generation: OFF"
                                 : (values[i] < 0 ? "Frame Generation: Dynamic"
                                                  : "Frame Generation: " + std::to_string(values[i]) + "x"));
      }
    }
    ImGui::EndCombo();
  }
  ImGui::SetItemTooltip("NVIDIA DLSS Frame Generation: shows generated frames between the game's own, made from its "
                        "depth, motion and the frame without the UI. RTX 40 or 50 series; more than 2x needs an RTX 50. "
                        "Needs hardware-accelerated GPU scheduling (Windows graphics settings), and turns Reflex on. "
                        "Loads when the game starts: switching it on from off takes effect at the next start.\n"
                        "Live toggle hotkey: %s.",
                        HotkeyLabel(g_config.fg_toggle_key).c_str());
  if (loaded) {
    if (g_fg.generating())
      ImGui::TextColored(ImVec4(0.45f, 0.90f, 0.55f, 1.0f), "  %s (presenting %ux%s)", g_fg.status().c_str(),
                         std::max<uint32_t>(2, g_fg.presented_multiplier()),
                         g_fg.vsync_supported() ? ", VRR/VSync ok" : "");
    else
      ImGui::TextDisabled("  %s", g_fg.status().c_str());
    ImGui::Indent();
    if (ImGui::Checkbox("Keep menus & map crisp (auto-pause FG)", &g_config.fg_menu_detection)) {
      ApplyFgOptions();
      SaveConfig();
    }
    ImGui::SetItemTooltip("Automatically detects fullscreen menus, map, and inventory screens so Frame Generation "
                          "won't distort UI text or icons. Recommended ON.");
    if (g_config.frame_generation == -1) {
      int dyn_target = static_cast<int>(std::lround(g_config.fg_dynamic_target_fps));
      const char* dyn_fmt = dyn_target == 0 ? "Monitor Refresh Rate" : "%d FPS";
      if (ImGui::SliderInt("Dynamic FG Target FPS", &dyn_target, 0, 360, dyn_fmt)) {
        if (dyn_target > 0 && dyn_target < 60) dyn_target = 60;
        g_config.fg_dynamic_target_fps = static_cast<float>(dyn_target);
        ApplyFgOptions();
        SaveConfig();
      }
      ImGui::SetItemTooltip("Target displayed FPS for Dynamic Multi-Frame Generation (RTX 50 series). Leave at 0 to "
                            "match your monitor's refresh rate automatically.");
    }
    if (ImGui::TreeNode("Advanced FG Tuning")) {
      const int sep_int = static_cast<int>(std::lround(g_config.fg_depth_separation));
      const char* sep_fmt = sep_int == 40 ? "40 (Default)" : "%.0f";
      if (ImGui::SliderFloat("Edge Artifact Control", &g_config.fg_depth_separation, 5.0f, 120.0f, sep_fmt)) {
        ApplyFgOptions();
        SaveConfig();
      }
      ImGui::SetItemTooltip("Controls how strictly Frame Generation separates foreground objects (character, weapons) "
                            "from the background.\nLeave at 40 (Default) unless you notice artifacts:\n"
                            "- Lower (15-30): reduces warping around your character or weapon edges.\n"
                            "- Higher (50-80): reduces ghosting on distant trees or foliage.");
      ImGui::SameLine();
      if (ImGui::SmallButton("Reset##fg_sep")) {
        g_config.fg_depth_separation = 40.0f;
        ApplyFgOptions();
        SaveConfig();
      }
      ImGui::TreePop();
    }
    ImGui::Unindent();
  } else if (g_config.frame_generation != 0) {
    ImGui::TextColored(ImVec4(0.95f, 0.78f, 0.30f, 1.0f), "  %s",
                       g_fg.status() == "off" ? "takes effect at the next start of the game"
                                              : ("unavailable: " + g_fg.status()).c_str());
  }
}

void ApplyProfilePreset(const char* name, bool enabled, bool rr, float scale, int preset, bool water_ssr,
                        bool sharpen, bool ca, bool wind, bool trees, bool npc, bool object_blur,
                        bool exposure = true) {
  SetDlssEnabled(enabled);
  if (g_config.ray_reconstruction.load() != rr) SetRayReconstruction(rr);
  g_config.auto_drs = false;
  g_auto_drs.Reset();
  g_manual_render_scale = scale;
  SetRenderScale(scale);
  if (g_config.preset != preset) {
    g_config.preset = preset;
    g_recreate = true;
  }
  g_config.water_reflections = water_ssr;
  g_config.game_sharpening = sharpen;
  g_config.game_exposure = exposure;
  g_config.chromatic_aberration = ca;
  g_config.wind_motion = wind;
  g_config.wind_trees = trees;
  g_config.npc_motion = npc;
  SetObjectBlur(object_blur);
  SaveConfig();
  ShowToast(std::string("Preset applied: ") + name);
}

void OnOverlay(effect_runtime*) {
  g_overlay_last_ms.store(GetTickCount64(), std::memory_order_relaxed);

  // Snapshot telemetry once for this ImGui frame.
  float avg_fps = 0.0f, avg_ms = 0.0f, low1_fps = 0.0f, low01_fps = 0.0f, max_ms = 33.3f;
  uint32_t stutter_count = 0;
  float graph[erdlss::FrameTimeTracker::kHistory] = {};
  size_t graph_n = 0;
  uint64_t vram_used = 0, vram_budget = 0;
  float vram_pct = 0.0f;
  {
    std::lock_guard lock(g_telemetry_mutex);
    avg_fps = g_ft_tracker.avg_fps;
    avg_ms = g_ft_tracker.avg_ms;
    low1_fps = g_ft_tracker.low1_fps;
    low01_fps = g_ft_tracker.low01_fps;
    stutter_count = g_ft_tracker.stutter_count;
    max_ms = std::clamp(g_ft_tracker.max_ms * 1.15f, 16.7f, 66.7f);
    graph_n = g_ft_tracker.CopyOrdered(graph, erdlss::FrameTimeTracker::kHistory);
    vram_used = g_vram_usage_bytes;
    vram_budget = g_vram_budget_bytes;
    vram_pct = g_vram_pct;
  }

  // --- Live Status Header ---
  const bool dlss_on = g_config.enabled.load();
  const bool rr_running = RrProcessingActive();
  const float scale = g_config.render_scale.load();
  const bool fg_active = g_fg.loaded() && g_fg.generating();
  const uint32_t fg_mult = fg_active ? std::max<uint32_t>(2, g_fg.presented_multiplier()) : 1u;

  if (!dlss_on) {
    ImGui::TextColored(ImVec4(0.75f, 0.75f, 0.75f, 1.0f), "[TAA]");
  } else if (rr_running) {
    ImGui::TextColored(ImVec4(0.45f, 0.85f, 1.0f, 1.0f), "[DLSS RR]");
  } else if (scale >= 0.99f) {
    ImGui::TextColored(ImVec4(0.42f, 0.92f, 0.56f, 1.0f), "[DLAA]");
  } else {
    ImGui::TextColored(ImVec4(0.42f, 0.92f, 0.56f, 1.0f), "[DLSS %d%%]",
                       static_cast<int>(std::lround(scale * 100.0f)));
  }
  const uint32_t iw = g_input_width.load(), ih = g_input_height.load();
  const uint32_t ow = g_render_width.load(), oh = g_render_height.load();
  if (ow != 0) {
    ImGui::SameLine();
    if (dlss_on && iw != 0 && (iw != ow || ih != oh))
      ImGui::Text("%ux%u -> %ux%u", iw, ih, ow, oh);
    else
      ImGui::Text("%ux%u", ow, oh);
  }
  if (avg_fps > 0.0f) {
    ImGui::SameLine();
    if (fg_active)
      ImGui::TextDisabled("| %.0f FPS (FG %ux)", avg_fps * static_cast<float>(fg_mult), fg_mult);
    else
      ImGui::TextDisabled("| %.1f FPS (1%%: %.0f)", avg_fps, low1_fps);
  }
  if (vram_budget > 0) DrawVramBar(vram_used, vram_budget, vram_pct, -1.0f);

  // --- Quick-Action Utility Bar ---
  {
    const bool bench_running_now = g_bench_running.load(std::memory_order_relaxed);
    if (ImGui::SmallButton("Clean PNG")) {
      if (g_png_shot_pending.load(std::memory_order_relaxed) == 0)
        g_png_shot_pending.store(2, std::memory_order_relaxed);
    }
    ImGui::SetItemTooltip("Saves a clean PNG screenshot without the mod HUD into mod/EldenRingDLSS/shots/.");
    ImGui::SameLine();
    char bench_btn[32];
    std::snprintf(bench_btn, sizeof(bench_btn), bench_running_now ? "Stop Bench##qa" : "Bench %ds##qa",
                  std::clamp(g_config.benchmark_duration_sec, 5, 120));
    if (bench_running_now) ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.68f, 0.25f, 0.22f, 1.0f));
    if (ImGui::SmallButton(bench_btn)) {
      if (bench_running_now) {
        {
          std::lock_guard block(g_bench_mutex);
          g_bench.Cancel();
        }
        g_bench_running.store(false, std::memory_order_relaxed);
        ShowToast("Benchmark cancelled");
      } else {
        StartBenchmarkNow(GetTickCount64());
      }
    }
    if (bench_running_now) ImGui::PopStyleColor();
    ImGui::SetItemTooltip("Starts or cancels a timed benchmark capture (results & A/B compare under Telemetry).");
    ImGui::SameLine();
    if (ImGui::SmallButton("Reload .ini")) {
      LoadConfig();
      ApplyReflexSettings();
      ApplyFgOptions();
      ShowToast("Reloaded EldenRingDLSS.ini");
    }
    ImGui::SetItemTooltip("Re-reads EldenRingDLSS.ini live without restarting the game.");
    ImGui::SameLine();
    if (ImGui::SmallButton("Open Folder")) {
      ShellExecuteW(nullptr, L"open", g_addon_dir.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
    }
    ImGui::SetItemTooltip("Opens mod/EldenRingDLSS in Windows Explorer (config, shots, CSV benchmarks).");
  }

  // --- Smart Configuration Advisor Banner ---
  {
    const bool adv_double_sharp = g_config.rcas_sharpen && g_config.game_sharpening;
    const bool adv_over_mip = dlss_on && scale < 0.99f && g_config.mip_bias < -1.25f;
    const bool adv_vrr_uncapped =
        g_config.frame_generation >= 2 && g_config.reflex_fps_cap == 0 && g_display_refresh_hz >= 100;
    const bool adv_remote = g_config.remote_control;
    if (adv_double_sharp || adv_over_mip || adv_vrr_uncapped || adv_remote) {
      ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1.0f, 0.82f, 0.32f, 1.0f));
      if (adv_double_sharp) {
        ImGui::TextUnformatted("Advisor: RCAS + Game Sharpening are both ON (double-sharpening halos).");
        ImGui::SameLine();
        if (ImGui::SmallButton("Fix##adv_sharp")) {
          g_config.game_sharpening = false;
          SaveConfig();
          ShowToast("Disabled Game Sharpening (RCAS kept)");
        }
      }
      if (adv_vrr_uncapped) {
        const int rec_cap = erdlss::ComputeVrrBaseFpsCap(g_display_refresh_hz, g_config.frame_generation);
        ImGui::Text("Advisor: FG %dx uncapped on %d Hz display (recommend %d base FPS VRR cap).",
                    g_config.frame_generation, g_display_refresh_hz, rec_cap);
        ImGui::SameLine();
        if (ImGui::SmallButton("Apply Cap##adv_vrr")) {
          g_config.reflex_fps_cap = rec_cap;
          ApplyReflexSettings();
          SaveConfig();
          ShowToast("Applied VRR Reflex Cap: " + std::to_string(rec_cap) + " base FPS");
        }
      }
      if (adv_over_mip) {
        ImGui::Text("Advisor: Base MipBias %+.2f is very negative while upscaling (foliage shimmer).",
                    g_config.mip_bias);
        ImGui::SameLine();
        if (ImGui::SmallButton("Reset -1.00##adv_mip")) {
          g_config.mip_bias = -1.0f;
          SaveConfig();
          ShowToast("MipBias reset to -1.00 (takes effect on restart)");
        }
      }
      if (adv_remote) {
        ImGui::TextUnformatted("Advisor: RemoteControl polling is enabled (dev option).");
        ImGui::SameLine();
        if (ImGui::SmallButton("Disable##adv_rem")) {
          g_config.remote_control = false;
          SaveConfig();
          ShowToast("RemoteControl disabled");
        }
      }
      ImGui::PopStyleColor();
    }
  }

  // --- 1-Click Profile Presets ---
  ImGui::SeparatorText("Quick Presets");
  if (ImGui::SmallButton("DLAA Ultra")) {
    ApplyProfilePreset("DLAA Ultra", true, false, 1.00f, 0, true, false, false, true, true, true, false);
  }
  ImGui::SetItemTooltip("100%% native DLAA, Preset K, CA off, Wind/Tree/NPC motion vectors on.");
  ImGui::SameLine();
  if (ImGui::SmallButton("Quality 71%")) {
    ApplyProfilePreset("Quality 71%", true, false, 0.71f, 0, true, false, false, true, true, true, false);
  }
  ImGui::SetItemTooltip("71%% Ultra Quality (ideal for 1440p), Preset K, native water SSR, CA off, full motion vectors.");
  ImGui::SameLine();
  if (ImGui::SmallButton("Balanced 58%")) {
    ApplyProfilePreset("Balanced 58%", true, false, 0.58f, 0, true, false, false, true, true, true, false);
  }
  ImGui::SetItemTooltip("58%% Balanced upscaling, Preset K, native water SSR, CA off, full motion vectors.");
  ImGui::SameLine();
  if (ImGui::SmallButton("RT + RR")) {
    ApplyProfilePreset("RT + Ray Reconstruction", true, true, 0.67f, 0, true, false, false, true, true, true, false);
  }
  ImGui::SetItemTooltip("67%% Quality + DLSS Ray Reconstruction for in-game Ray Tracing, CA off, full motion vectors.");
  ImGui::SameLine();
  if (ImGui::SmallButton("Defaults")) {
    ApplyProfilePreset("Defaults", true, false, 1.00f, 0, true, false, true, false, true, false, false);
  }
  ImGui::SetItemTooltip("Restore stock DLAA defaults (keeps your Frame Generation, Reflex, HUD, and hotkey settings).");

  // --- Custom User Profiles (3 named slots in EldenRingDLSS.ini) ---
  static bool edit_profile_names = false;
  ImGui::TextDisabled("My Profiles:");
  for (int slot = 1; slot <= 3; ++slot) {
    ImGui::SameLine();
    const bool has_saved = g_profile_saved[slot - 1];
    char load_lbl[64], save_lbl[24];
    std::snprintf(load_lbl, sizeof(load_lbl), "%s##load_p%d", g_profile_names[slot - 1].c_str(), slot);
    std::snprintf(save_lbl, sizeof(save_lbl), "S##save_p%d", slot);
    if (has_saved) ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.18f, 0.44f, 0.56f, 1.0f));
    if (ImGui::SmallButton(load_lbl)) LoadUserProfile(slot);
    if (has_saved) ImGui::PopStyleColor();
    if (has_saved && !g_profile_summaries[slot - 1].empty())
      ImGui::SetItemTooltip("Load '%s'\nSaved: %s", g_profile_names[slot - 1].c_str(),
                            g_profile_summaries[slot - 1].c_str());
    else
      ImGui::SetItemTooltip("'%s' is empty. Click S beside it to save your current settings.",
                            g_profile_names[slot - 1].c_str());
    ImGui::SameLine(0.0f, 2.0f);
    if (ImGui::SmallButton(save_lbl)) SaveUserProfile(slot);
    ImGui::SetItemTooltip("Save current DLSS, scale, Auto-DRS, RCAS, Reflex, and motion vector settings into '%s'.",
                          g_profile_names[slot - 1].c_str());
  }
  ImGui::SameLine();
  if (ImGui::SmallButton(edit_profile_names ? "Done##ren" : "Rename##ren")) edit_profile_names = !edit_profile_names;
  if (edit_profile_names) {
    ImGui::Indent();
    for (int slot = 1; slot <= 3; ++slot) {
      char buf[32] = {};
      std::snprintf(buf, sizeof(buf), "%s", g_profile_names[slot - 1].c_str());
      char id[24];
      std::snprintf(id, sizeof(id), "Slot %d name", slot);
      ImGui::SetNextItemWidth(160.0f);
      if (ImGui::InputText(id, buf, sizeof(buf))) SaveUserProfileName(slot, buf);
    }
    ImGui::Unindent();
  }

  // --- Upscaling & Image ---
  if (ImGui::CollapsingHeader("Upscaling & Image", ImGuiTreeNodeFlags_DefaultOpen)) {
    bool enabled = g_config.enabled;
    if (ImGui::Checkbox("Use DLSS instead of the game's TAA", &enabled)) {
      SetDlssEnabled(enabled);
      SaveConfig();
      ShowToast(enabled ? "DLSS: ON" : "DLSS: OFF (Game TAA)");
    }
    ImGui::SetItemTooltip("Toggle in game with %s (ToggleKey in EldenRingDLSS.ini).",
                          HotkeyLabel(g_config.toggle_key).c_str());

    bool rr = g_config.ray_reconstruction;
    if (ImGui::Checkbox("Ray Reconstruction", &rr)) {
      SetRayReconstruction(rr);
      SaveConfig();
      ShowToast(rr ? "Ray Reconstruction: ON" : "Ray Reconstruction: OFF");
    }
    ImGui::SetItemTooltip("DLSS Ray Reconstruction replaces the game's ray tracing denoisers, which blur the sun "
                          "shadows of grass and leaves and ghost under trees. Works while the game's ray tracing is on "
                          "(Ray Tracing Quality in the graphics settings). The add-on then traces its own sun shadow "
                          "and AO rays, one of each per pixel at the render size (RtShadowRayGen in EldenRingDLSS.ini, "
                          "0 keeps the game's).");
    if (g_config.ray_reconstruction) {
      const char* state = "Running";
      if (!g_config.enabled)
        state = "Needs DLSS enabled";
      else if (!g_nvidia_ready)
        state = "Starting...";
      else if (!g_dlss.rr_available())
        state = "Unavailable: nvngx_dlssd.dll is missing or GPU driver is too old";
      else if (g_rr_guides_failed)
        state = "Unavailable: guide buffers could not be created (see ReShade.log)";
      else if (!RayTracingActive())
        state = "Standby: turn on Ray Tracing Quality in Elden Ring's graphics settings to activate";
      else if (!rr_running)
        state = "Starting...";
      else if (OurAoActive())
        state = "Active (using optimized sun shadow & AO rays)";
      ImGui::Indent();
      ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.62f, 0.65f, 0.70f, 1.0f));
      ImGui::TextWrapped("%s", state);
      ImGui::PopStyleColor();

      // Friendly 1-click foliage performance preset wrapping the 3 BLAS refit parameters.
      const uint32_t cur_refit = g_rt_refit_every.load();
      const float cur_near = g_rt_near.load();
      const float cur_far = g_rt_far.load();
      int foliage_idx = 3;  // Custom
      if (cur_refit == 2 && std::fabs(cur_near - 20.0f) < 0.5f && std::fabs(cur_far - 50.0f) < 0.5f)
        foliage_idx = 0;
      else if (cur_refit == 1 && std::fabs(cur_near - 35.0f) < 0.5f && std::fabs(cur_far - 80.0f) < 0.5f)
        foliage_idx = 1;
      else if (cur_refit == 4 && std::fabs(cur_near - 15.0f) < 0.5f && std::fabs(cur_far - 35.0f) < 0.5f)
        foliage_idx = 2;
      static const char* const kFoliageModes[] = {"Balanced (Recommended)", "Max Quality", "Performance", "Custom"};
      if (ImGui::Combo("RT Foliage Speed", &foliage_idx, kFoliageModes, foliage_idx == 3 ? 4 : 3)) {
        if (foliage_idx == 0) {
          g_rt_refit_every = 2;
          g_rt_near = 20.0f;
          g_rt_far = 50.0f;
        } else if (foliage_idx == 1) {
          g_rt_refit_every = 1;
          g_rt_near = 35.0f;
          g_rt_far = 80.0f;
        } else if (foliage_idx == 2) {
          g_rt_refit_every = 4;
          g_rt_near = 15.0f;
          g_rt_far = 35.0f;
        }
        SaveConfig();
      }
      ImGui::SetItemTooltip("Controls how often wind-swaying tree shadows update for Ray Tracing.\n"
                            "- Balanced (Recommended): best mix of smooth shadows and FPS.\n"
                            "- Max Quality: updates nearby foliage every frame (heavier on GPU).\n"
                            "- Performance: boosts FPS in dense forests.");

      int grass_stab_pct = std::clamp(static_cast<int>(std::lround(-g_config.rr_veg_responsivity * 100.0f)), 0, 100);
      const char* grass_fmt = grass_stab_pct == 0 ? "Off (Default)" : "%d%%";
      if (ImGui::SliderInt("Grass Anti-Shimmer", &grass_stab_pct, 0, 100, grass_fmt)) {
        g_config.rr_veg_responsivity = -static_cast<float>(grass_stab_pct) / 100.0f;
        SaveConfig();
      }
      ImGui::SetItemTooltip("Reduces shimmering or sparkling on swaying grass when Ray Reconstruction is active. "
                            "Leave Off unless you notice grass flicker, then try 30%% - 50%%.");

      if (ImGui::TreeNode("Advanced RT & Denoiser Tuning")) {
        static const char* const kRrPresetNames[] = {"Auto (Latest - F)", "F (Latest)", "E (Balanced)", "D (Legacy)"};
        static const int kRrPresetVals[] = {0, 6, 5, 4};
        int rrp_idx = 0;
        const int cur_rrp = g_rr_preset.load();
        for (int i = 0; i < 4; ++i)
          if (kRrPresetVals[i] == cur_rrp) rrp_idx = i;
        if (ImGui::Combo("AI Denoiser Model", &rrp_idx, kRrPresetNames, 4)) {
          g_rr_preset = kRrPresetVals[rrp_idx];
          g_recreate = true;
          SaveConfig();
        }
        ImGui::SetItemTooltip("DLSS Ray Reconstruction AI model. Auto (F) gives the cleanest shadows and reflections.");

        static const char* const kRayGenNames[] = {
            "Optimized Rays (Recommended)", "Game Default Rays", "Optimized Shadow Only", "Optimized + AO (Fast)",
            "Optimized + AO (Blue Noise)"};
        static const int kRayGenVals[] = {4, 0, 1, 2, 3};
        int rg_idx = 0;
        const int cur_rg = std::clamp(g_rt_shadow_raygen.load(), 0, 4);
        for (int i = 0; i < 5; ++i)
          if (kRayGenVals[i] == cur_rg) rg_idx = i;
        if (ImGui::Combo("Ray Tracing Mode", &rg_idx, kRayGenNames, 5)) {
          g_rt_shadow_raygen = kRayGenVals[rg_idx];
          SaveConfig();
        }
        ImGui::SetItemTooltip("Optimized Rays replaces Elden Ring's noisy 2-ray shadow + half-res AO with cleaner "
                              "full-res temporal rays (sharper shadows and faster GPU time under Ray Reconstruction).");

        int refit_n = static_cast<int>(g_rt_refit_every.load());
        if (ImGui::SliderInt("Tree Shadow Update", &refit_n, 1, 8, "Every %d frames")) {
          g_rt_refit_every = static_cast<uint32_t>(refit_n);
          SaveConfig();
        }
        ImGui::SetItemTooltip("How often nearby moving foliage updates its ray-traced shadows (1 = every frame, "
                              "2 = balanced, 4+ = faster).");

        float rt_near = g_rt_near.load();
        float rt_far = g_rt_far.load();
        if (ImGui::SliderFloat("Full-Speed Radius", &rt_near, 0.0f, 60.0f, "%.0f m")) {
          g_rt_near = rt_near;
          if (g_rt_far.load() < rt_near) g_rt_far = rt_near;
          SaveConfig();
        }
        ImGui::SetItemTooltip("Distance around the camera where moving trees update shadows at full speed.");
        if (ImGui::SliderFloat("Reduced-Speed Radius", &rt_far, rt_near, 120.0f, "%.0f m")) {
          g_rt_far = rt_far;
          SaveConfig();
        }
        ImGui::SetItemTooltip("Distance beyond which distant foliage updates shadows less frequently to save FPS.");
        ImGui::TreePop();
      }
      ImGui::Unindent();
    } else if (g_config.enabled && g_nvidia_ready && g_dlss.rr_available() && RayTracingActive()) {
      ImGui::TextColored(ImVec4(0.45f, 0.85f, 1.0f, 1.0f), "  recommended: the game's ray tracing is on");
    }

    char default_name[16];
    std::snprintf(default_name, sizeof(default_name), "Default (%s)",
                  erdlss::DefaultPresetLetter(g_config.render_scale));
    const char* const preset_names[] = {default_name, "E (older CNN model, lightest)", "J", "K", "L", "M"};
    static const int kPresetValues[] = {0, 5, 10, 11, 12, 13};
    constexpr int kPresetCount = 6;
    int index = 0;
    for (int i = 0; i < kPresetCount; ++i)
      if (kPresetValues[i] == g_config.preset) index = i;
    if (ImGui::Combo("Preset", &index, preset_names, kPresetCount)) {
      g_config.preset = kPresetValues[index];
      g_recreate = true;
      SaveConfig();
    }
    ImGui::SetItemTooltip("K: transformer model, NVIDIA's default for DLAA, Quality and Balanced.\n"
                          "M and L: newer transformer models, NVIDIA's defaults for Performance and Ultra Performance.\n"
                          "They cost more than K, much more on RTX 20 and 30 cards (NVIDIA recommends K there).\n"
                          "E: the older CNN model, about half of K's cost.");
    if (rr_running) ImGui::TextDisabled("  not used while Ray Reconstruction runs (it has its own model)");

    static int scale_percent = 0;
    if (!ImGui::IsAnyItemActive()) scale_percent = static_cast<int>(std::lround(g_config.render_scale * 100.0f));
    ImGui::SliderInt("Render scale", &scale_percent, static_cast<int>(kMinRenderScale * 100.0f), 100, "%d%%");
    if (ImGui::IsItemDeactivatedAfterEdit()) {
      if (g_config.auto_drs) {
        g_config.auto_drs = false;
        g_auto_drs.Reset();
      }
      g_manual_render_scale = erdlss::NormalizeRenderScale(scale_percent / 100.0f, kMinRenderScale);
      SetRenderScale(g_manual_render_scale);
      scale_percent = static_cast<int>(std::lround(g_config.render_scale.load() * 100.0f));
      SaveConfig();
    }
    ImGui::SetItemTooltip("The scene renders at this share of the screen size (per axis) and DLSS upscales it: 100%% "
                          "is DLAA, 67%% matches DLSS Quality, 58%% Balanced, 50%% Performance. The texture mip bias "
                          "follows at the next start.");

    // Quick scale buttons right under the slider.
    struct ScaleBtn {
      const char* label;
      float value;
    };
    constexpr ScaleBtn kScaleBtns[] = {
        {"DLAA 100%", 1.00f}, {"71%", 0.71f}, {"67% Qual", 0.67f}, {"58% Bal", 0.58f}, {"50% Perf", 0.50f},
    };
    for (int i = 0; i < 5; ++i) {
      if (i > 0) ImGui::SameLine();
      const bool active = !g_config.auto_drs && std::fabs(g_config.render_scale.load() - kScaleBtns[i].value) < 0.015f;
      if (active) ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.20f, 0.55f, 0.34f, 1.0f));
      if (ImGui::SmallButton(kScaleBtns[i].label)) {
        if (g_config.auto_drs) {
          g_config.auto_drs = false;
          g_auto_drs.Reset();
        }
        g_manual_render_scale = kScaleBtns[i].value;
        SetRenderScale(kScaleBtns[i].value);
        scale_percent = static_cast<int>(std::lround(kScaleBtns[i].value * 100.0f));
        SaveConfig();
        ShowToast(std::string("Render Scale: ") + kScaleBtns[i].label);
      }
      if (active) ImGui::PopStyleColor();
    }
    if (g_render_scale_missing)
      ImGui::TextColored(ImVec4(0.95f, 0.72f, 0.25f, 1.0f),
                         "  the engine's scale control was not found; rendering at full size");

    // Auto-DRS (Dynamic Resolution Scaling by Target Base FPS).
    if (ImGui::Checkbox("Auto-DRS (dynamic render scale by target FPS)", &g_config.auto_drs)) {
      g_auto_drs.Reset();
      if (g_config.auto_drs) {
        g_manual_render_scale = g_config.render_scale.load();
        SetRenderScale(std::clamp(g_manual_render_scale, g_config.auto_drs_min, g_config.auto_drs_max));
        ShowToast("Auto-DRS: ON (Target " + std::to_string(g_config.auto_drs_target_fps) + " base FPS)");
      } else {
        SetRenderScale(g_manual_render_scale);
        ShowToast("Auto-DRS: OFF");
      }
      ApplyFgOptions();
      SaveConfig();
    }
    ImGui::SetItemTooltip("Automatically scales render resolution smoothly between Min and Max to hold your target "
                          "base FPS without recreating the DLSS feature (zero stutter). With 2x Frame Gen on a 144 Hz "
                          "monitor, try Target = 68-70 base FPS.");
    if (g_config.auto_drs) {
      ImGui::Indent();
      if (ImGui::SliderInt("Target base FPS", &g_config.auto_drs_target_fps, 30, 180, "%d FPS")) SaveConfig();
      int min_pct = static_cast<int>(std::lround(g_config.auto_drs_min * 100.0f));
      int max_pct = static_cast<int>(std::lround(g_config.auto_drs_max * 100.0f));
      if (ImGui::SliderInt("Min scale", &min_pct, 50, 90, "%d%%")) {
        g_config.auto_drs_min = min_pct / 100.0f;
        if (g_config.auto_drs_max < g_config.auto_drs_min) g_config.auto_drs_max = g_config.auto_drs_min;
        SaveConfig();
      }
      if (ImGui::SliderInt("Max scale", &max_pct, std::max(55, min_pct), 95, "%d%%")) {
        g_config.auto_drs_max = max_pct / 100.0f;
        SaveConfig();
      }
      ImGui::TextDisabled("Active scale: %d%% (DLSS floor: %d%%)%s",
                          static_cast<int>(std::lround(g_config.render_scale.load() * 100.0f)),
                          static_cast<int>(std::lround(g_dlss_min_scale.load(std::memory_order_relaxed) * 100.0f)),
                          g_drs_cpu_skip.load(std::memory_order_relaxed) ? "  [CPU-bound: holding scale]" : "");
      ImGui::Unindent();
    }

    if (ImGui::Checkbox("Native-size water reflections", &g_config.water_reflections)) SaveConfig();
    ImGui::SetItemTooltip("Below a 100%% render scale the game traces the water's reflections at the render scale too. "
                          "This traces them at the size the game uses at 100%%, in buffers of the add-on's own.");
    if (g_vram_guard_ssr_paused.load(std::memory_order_relaxed)) {
      ImGui::TextColored(ImVec4(0.95f, 0.72f, 0.25f, 1.0f), "  paused by VRAM Guard (high VRAM usage)");
    } else if (g_config.water_reflections && SsrWanted()) {
      std::unique_lock lock(g_ssr_mutex, std::try_to_lock);
      if (lock.owns_lock()) {
        if (g_ssr_failed)
          ImGui::TextColored(ImVec4(0.95f, 0.45f, 0.40f, 1.0f), "  unavailable: %s", g_water_ssr.status().c_str());
        else if (g_water_ssr.sized() && g_ssr_chain.load())
          ImGui::TextDisabled("  tracing %ldx%ld (%.0f MB)", std::lround(g_water_ssr.share_width()),
                              std::lround(g_water_ssr.share_height()),
                              static_cast<double>(g_water_ssr.bytes()) / 1048576.0);
        else
          ImGui::TextDisabled("  waiting for the game's water reflections");
      }
    }

    if (ImGui::Checkbox("Image Sharpening (RCAS)", &g_config.rcas_sharpen)) {
      SaveConfig();
      ShowToast(g_config.rcas_sharpen ? "Image Sharpening: ON" : "Image Sharpening: OFF");
    }
    ImGui::SetItemTooltip("Clean, halo-free image sharpening applied to DLSS output (AMD FidelityFX RCAS, HDR-safe). "
                          "Recommended over Elden Ring's built-in sharpen filter. Sweet spot: 35%% - 55%%.");
    if (g_config.rcas_sharpen) {
      ImGui::Indent();
      int sharp_pct = std::clamp(static_cast<int>(std::lround(g_config.rcas_strength * 100.0f)), 0, 100);
      if (ImGui::SliderInt("Sharpness", &sharp_pct, 0, 100, "%d%%")) {
        g_config.rcas_strength = static_cast<float>(sharp_pct) / 100.0f;
        SaveConfig();
      }
      ImGui::SetItemTooltip("35%% - 55%% is the sweet spot for 1440p/4K without over-sharpening grass or leaves.");
      if (g_rcas.ready()) {
        if (g_rcas.last_was_direct())
          ImGui::TextDisabled("  Zero-copy direct (0.0 MB VRAM)");
        else if (g_rcas.bytes() > 0)
          ImGui::TextDisabled("  Buffered (%.1f MB VRAM)", static_cast<double>(g_rcas.bytes()) / 1048576.0);
      }
      if (g_config.game_sharpening)
        ImGui::TextColored(ImVec4(0.95f, 0.72f, 0.25f, 1.0f),
                           "Tip: disable Game's built-in sharpening under Advanced Image Tuning to avoid halos.");
      ImGui::Unindent();
    }

    if (ImGui::Checkbox("Chromatic Aberration (edge color fringe)", &g_config.chromatic_aberration)) SaveConfig();
    ImGui::SetItemTooltip("Elden Ring's lens effect that splits red and blue near screen edges. Turning this OFF makes "
                          "the sides of the screen noticeably cleaner. Works with DLSS on or off.");

    // Friendly preset combo for Texture LOD / Mip Bias (fine control kept inside Advanced Image Tuning).
    {
      int mip_idx = 4;  // Custom
      if (std::fabs(g_config.mip_bias + 1.0f) < 0.02f) mip_idx = 0;
      else if (std::fabs(g_config.mip_bias) < 0.02f) mip_idx = 1;
      else if (std::fabs(g_config.mip_bias + 0.5f) < 0.02f) mip_idx = 2;
      else if (std::fabs(g_config.mip_bias + 1.5f) < 0.02f) mip_idx = 3;
      static const char* const kMipNames[] = {
          "Sharp (Recommended)", "Soft / Game Default", "Balanced", "Extra Sharp", "Custom"};
      static const float kMipVals[] = {-1.0f, 0.0f, -0.5f, -1.5f};
      if (ImGui::Combo("Texture Sharpness (restart)", &mip_idx, kMipNames, mip_idx == 4 ? 5 : 4)) {
        if (mip_idx < 4) {
          g_config.mip_bias = kMipVals[mip_idx];
          SaveConfig();
          ShowToast("Texture Sharpness saved (takes effect on restart)");
        }
      }
      ImGui::SetItemTooltip("Keeps ground, armor, and rock textures crisp when DLSS upscales (adjusts texture detail "
                            "bias at startup).\n- Sharp (Recommended): NVIDIA's optimal -1.0 setting.\n"
                            "- Soft / Game Default: Elden Ring's stock 0.0 setting.\n"
                            "Currently active: %+.2f on %llu samplers. Takes effect after restarting the game.",
                            g_applied_mip_bias, static_cast<unsigned long long>(g_biased_samplers.load()));
    }

    if (ImGui::TreeNode("Advanced Image Tuning")) {
      if (ImGui::Checkbox("Game's built-in sharpening (legacy)", &g_config.game_sharpening)) SaveConfig();
      ImGui::SetItemTooltip("Elden Ring's original TAA sharpen filter. Keep OFF when using Image Sharpening (RCAS) to "
                            "avoid double-sharpening halos.");
      if (g_config.game_sharpening) {
        ImGui::Indent();
        if (ImGui::SliderFloat("Game sharpen strength", &g_config.sharpen_strength, 0.0f, 0.5f, "%.2f")) SaveConfig();
        ImGui::SetItemTooltip("Elden Ring's default is 0.25.");
        ImGui::Unindent();
      }
      if (ImGui::Checkbox("Use game's auto-exposure", &g_config.game_exposure)) {
        g_reset = true;
        SaveConfig();
      }
      ImGui::SetItemTooltip("Passes Elden Ring's brightness exposure to DLSS (Recommended ON). Turn OFF to let DLSS "
                            "estimate exposure on its own.");
      if (ImGui::SliderFloat("Custom Mip Bias (restart)", &g_config.mip_bias, -2.0f, 0.0f, "%+.2f")) SaveConfig();
      ImGui::SameLine();
      if (ImGui::SmallButton("Auto##mip")) {
        g_config.mip_bias = -1.0f;
        SaveConfig();
      }
      ImGui::SetItemTooltip("Exact base texture LOD bias added to log2(render_scale) at startup (-1.00 = NVIDIA Auto). "
                            "Currently applied: %+.2f on %llu samplers.",
                            g_applied_mip_bias, static_cast<unsigned long long>(g_biased_samplers.load()));
      ImGui::TreePop();
    }
  }

  // --- Frame Generation & Reflex ---
  if (ImGui::CollapsingHeader("Frame Generation & Reflex", ImGuiTreeNodeFlags_DefaultOpen)) {
    FrameGenerationOverlay();
    const char* const reflex_modes[] = {"Off", "On", "On + Boost"};
    int rmode = std::clamp(g_config.reflex, 0, 2);
    if (ImGui::Combo("NVIDIA Reflex", &rmode, reflex_modes, 3)) {
      g_config.reflex = rmode;
      ApplyReflexSettings();
      SaveConfig();
      ShowToast(std::string("Reflex: ") + reflex_modes[rmode]);
    }
    ImGui::SetItemTooltip("Lowers input latency when GPU-bound. On + Boost keeps GPU clocks up during CPU-limited "
                          "scenes to reduce frame-time spikes.\nStatus: %s",
                          g_fg.loaded()    ? "Runs through Streamline (always active while Frame Gen is on)."
                          : g_nvidia_ready ? g_reflex.status().c_str()
                                           : "Starting.");

    int fps_cap = g_config.reflex_fps_cap;
    const char* cap_fmt = fps_cap == 0 ? "Unlimited" : "%d base FPS";
    if (ImGui::SliderInt("Reflex base FPS cap", &fps_cap, 0, 240, cap_fmt)) {
      if (fps_cap > 0 && fps_cap < 30) fps_cap = 30;
      g_config.reflex_fps_cap = fps_cap;
      ApplyReflexSettings();
      SaveConfig();
    }
    ImGui::SetItemTooltip("Hardware low-latency frame limiter via NVIDIA Reflex (base rendered FPS before Frame Gen).\n"
                          "For G-Sync/VRR + 2x FG on 144 Hz, capping base to 69 FPS (~138 displayed) avoids V-Sync "
                          "latency spikes and gives ultra-flat frame pacing.");
    struct CapBtn {
      const char* label;
      int cap;
    };
    constexpr CapBtn kCapBtns[] = {{"Off", 0}, {"60", 60}, {"69", 69}, {"78", 78}, {"116", 116}};
    for (int i = 0; i < 5; ++i) {
      if (i > 0) ImGui::SameLine();
      const bool active = g_config.reflex_fps_cap == kCapBtns[i].cap;
      if (active) ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.20f, 0.55f, 0.34f, 1.0f));
      if (ImGui::SmallButton(kCapBtns[i].label)) {
        g_config.reflex_fps_cap = kCapBtns[i].cap;
        ApplyReflexSettings();
        SaveConfig();
        ShowToast(kCapBtns[i].cap == 0 ? "Reflex FPS Cap: Unlimited"
                                       : "Reflex FPS Cap: " + std::to_string(kCapBtns[i].cap) + " base FPS");
      }
      if (active) ImGui::PopStyleColor();
    }
    ImGui::SameLine();
    const int fg_div = g_config.frame_generation >= 2 ? g_config.frame_generation : (fg_active ? static_cast<int>(fg_mult) : 1);
    const int auto_cap = erdlss::ComputeVrrBaseFpsCap(g_display_refresh_hz, fg_div);
    char auto_cap_lbl[48];
    std::snprintf(auto_cap_lbl, sizeof(auto_cap_lbl), "Auto VRR (%dHz -> %d)", g_display_refresh_hz, auto_cap);
    if (g_config.reflex_fps_cap == auto_cap) ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.18f, 0.48f, 0.62f, 1.0f));
    if (ImGui::SmallButton(auto_cap_lbl)) {
      g_display_refresh_hz = QueryDisplayRefreshHz();
      const int fresh_cap = erdlss::ComputeVrrBaseFpsCap(g_display_refresh_hz, fg_div);
      g_config.reflex_fps_cap = fresh_cap;
      ApplyReflexSettings();
      SaveConfig();
      ShowToast("VRR Reflex Cap: " + std::to_string(fresh_cap) + " base FPS (" + std::to_string(g_display_refresh_hz) +
                " Hz, FG " + std::to_string(fg_div) + "x)");
    }
    if (g_config.reflex_fps_cap == auto_cap) ImGui::PopStyleColor();
    ImGui::SetItemTooltip("Auto-calculates NVIDIA Reflex G-Sync/VRR safe base FPS cap for your %d Hz monitor%s.",
                          g_display_refresh_hz, fg_div > 1 ? " with Frame Generation" : "");
    const float pc_lat = g_pc_latency_ms.load(std::memory_order_relaxed);
    const float gpu_busy = g_gpu_busy_ms.load(std::memory_order_relaxed);
    const float cpu_sim = g_cpu_sim_ms.load(std::memory_order_relaxed);
    const float os_q = g_os_queue_ms.load(std::memory_order_relaxed);
    const int bn = erdlss::ClassifyBottleneck(avg_ms, gpu_busy);
    if (pc_lat > 0.0f || gpu_busy > 0.0f) {
      ImGui::TextDisabled("  Live PC latency: %.1f ms | GPU busy: %.1f ms%s", pc_lat, gpu_busy,
                          bn == 1 ? "  [GPU-bound]" : bn == 2 ? "  [CPU-bound]" : bn == 3 ? "  [Balanced]" : "");
      if (cpu_sim > 0.05f || os_q > 0.05f) {
        ImGui::TextDisabled("  Pipeline: CPU Sim %.1f ms | OS Queue %.1f ms | GPU Render %.1f ms", cpu_sim, os_q,
                            gpu_busy);
      }
    }
  }

  // --- Motion Vectors & Blur ---
  if (ImGui::CollapsingHeader("Motion Vectors & Blur")) {
    if (ImGui::Checkbox("Wind motion vectors", &g_config.wind_motion)) SaveConfig();
    ImGui::SetItemTooltip("Gives grass and bushes swaying in the wind motion vectors, so DLSS (or the game's TAA) can "
                          "follow them instead of smearing.");
    if (g_config.wind_motion && g_config.wind_mode == 1) {
      ImGui::Indent();
      if (ImGui::Checkbox("Tree motion vectors", &g_config.wind_trees)) SaveConfig();
      ImGui::SetItemTooltip("Also gives SpeedTree trees and shrubs motion vectors (~%d MB VRAM).",
                            g_config.wind_tree_capacity * 32 + 13);
      ImGui::Unindent();
    }
    if (ImGui::Checkbox("Enemy, NPC and animal motion vectors", &g_config.npc_motion)) SaveConfig();
    ImGui::SetItemTooltip("Gives moving enemies, NPCs and animals motion vectors from last frame's pose (~64 MB VRAM "
                          "plus the tree path's stream buffers).");
    if (g_config.npc_motion && g_skin_failed.load())
      ImGui::TextColored(ImVec4(0.95f, 0.45f, 0.40f, 1.0f), "  unavailable: %s", g_skin.status().c_str());
    bool object_blur = g_config.object_blur;
    if (ImGui::Checkbox("Object-only motion blur", &object_blur)) {
      SetObjectBlur(object_blur);
      SaveConfig();
    }
    ImGui::SetItemTooltip("With the game's motion blur on (Low, Medium or High), blurs only moving objects; turning "
                          "the camera no longer blurs the scene.");
    if (g_config.wind_motion) {
      std::unique_lock lock(g_wind_mutex, std::try_to_lock);
      if (lock.owns_lock()) {
        if (g_config.wind_mode == 1)
          ImGui::TextDisabled("  grass: %s (%zu); trees: %s (%zu); %llu errors%s%s",
                              g_port_ready.load() ? "running" : g_wind_port.status().c_str(),
                              g_wind_port.pipeline_count(),
                              g_wind_ready.load() ? (g_config.wind_trees ? "running" : "paused")
                              : g_config.wind_trees ? g_wind.status().c_str()
                                                    : "off",
                              g_wind.pipeline_count(), static_cast<unsigned long long>(g_wind_errors.load()),
                              g_wind_error.empty() ? "" : ": ", g_wind_error.c_str());
        else
          ImGui::TextDisabled("  %s, %zu pipelines, %llu errors%s%s",
                              g_wind_ready.load() ? "running (stream output)" : g_wind.status().c_str(),
                              g_wind.pipeline_count(), static_cast<unsigned long long>(g_wind_errors.load()),
                              g_wind_error.empty() ? "" : ": ", g_wind_error.c_str());
      }
    }
  }

  // --- HUD, Hotkeys & VRAM Guard ---
  if (ImGui::CollapsingHeader("HUD, Hotkeys & VRAM Guard")) {
    if (ImGui::Checkbox("Show floating Performance HUD", &g_config.show_hud)) SaveConfig();
    ImGui::SetItemTooltip("Non-interactive mini HUD showing FPS, FG multiplier, 1%% low, resolution, VRAM, and frame "
                          "time graph. Zero overhead when off. Toggle hotkey: %s.",
                          HotkeyLabel(g_config.hud_toggle_key).c_str());
    if (g_config.show_hud) {
      ImGui::Indent();
      if (ImGui::Checkbox("Free draggable position (drag HUD while menu open)", &g_config.hud_free_pos)) SaveConfig();
      if (!g_config.hud_free_pos) {
        const char* const corners[] = {"Top-Left", "Top-Right", "Bottom-Left", "Bottom-Right"};
        if (ImGui::Combo("HUD corner", &g_config.hud_corner, corners, 4)) SaveConfig();
        if (ImGui::SliderInt("Corner offset X", &g_config.hud_offset_x, 0, 240, "%d px")) SaveConfig();
        if (ImGui::SliderInt("Corner offset Y", &g_config.hud_offset_y, 0, 240, "%d px")) SaveConfig();
      } else {
        ImGui::TextDisabled("  Position: (%.0f, %.0f) - drag HUD box with left mouse", g_config.hud_pos_x,
                            g_config.hud_pos_y);
      }
      if (ImGui::SliderFloat("HUD font scale", &g_config.hud_scale, 0.80f, 1.40f, "%.2fx")) SaveConfig();
      if (ImGui::Checkbox("Compact 1-line bar", &g_config.hud_compact)) SaveConfig();
      ImGui::SetItemTooltip("Minimal single-line bar instead of the full card.");
      if (ImGui::Checkbox("Auto-hide in menus / loading screens", &g_config.hud_auto_hide)) SaveConfig();
      ImGui::SetItemTooltip("Automatically hides the HUD while the 3D scene is not rendering (title screen, loading).");
      if (ImGui::SliderFloat("HUD opacity", &g_config.hud_opacity, 0.15f, 0.95f, "%.2f")) SaveConfig();
      ImGui::TextDisabled("HUD elements:");
      if (ImGui::Checkbox("1% / 0.1% Low", &g_config.hud_show_low)) SaveConfig();
      ImGui::SameLine();
      if (ImGui::Checkbox("Latency & GPU Busy", &g_config.hud_show_latency)) SaveConfig();
      if (ImGui::Checkbox("Mode & Resolution", &g_config.hud_show_mode)) SaveConfig();
      ImGui::SameLine();
      if (ImGui::Checkbox("VRAM Bar", &g_config.hud_show_vram)) SaveConfig();
      if (!g_config.hud_compact) {
        ImGui::SameLine();
        if (ImGui::Checkbox("Graph", &g_config.hud_graph)) SaveConfig();
      }
      ImGui::Unindent();
    }
    if (ImGui::Checkbox("Show on-screen toast notifications", &g_config.show_toasts)) SaveConfig();
    ImGui::SetItemTooltip("Shows a brief auto-fading pill at top-center when hotkeys, presets, or VRAM Guard trigger.");

    ImGui::SeparatorText("Hotkeys (ignored when Alt/Ctrl/Shift held)");
    if (HotkeyCombo("Toggle DLSS", &g_config.toggle_key)) SaveConfig();
    if (HotkeyCombo("Toggle Performance HUD", &g_config.hud_toggle_key)) SaveConfig();
    if (HotkeyCombo("Toggle Frame Generation", &g_config.fg_toggle_key)) SaveConfig();
    if (HotkeyCombo("Cycle Render Scale (100/71/67/58%)", &g_config.scale_cycle_key)) SaveConfig();
    if (HotkeyCombo("Toggle RCAS Sharpening", &g_config.rcas_toggle_key)) SaveConfig();
    if (HotkeyCombo("Cycle Saved Custom Profiles", &g_config.profile_cycle_key)) SaveConfig();
    if (HotkeyCombo("Hold-to-Compare key", &g_config.compare_hold_key)) SaveConfig();
    ImGui::SetItemTooltip("Hold this key to temporarily bypass the selected feature below; release to restore.");
    {
      static const char* const kCompareModes[] = {"Native Game TAA", "RCAS Sharpening OFF", "Wind + NPC Motion Vectors OFF"};
      int cm = std::clamp(g_config.compare_mode, 0, 2);
      if (ImGui::Combo("Hold-to-Compare target", &cm, kCompareModes, 3)) {
        g_config.compare_mode = cm;
        SaveConfig();
      }
    }
    if (HotkeyCombo("Clean PNG Screenshot (no HUD)", &g_config.screenshot_key)) SaveConfig();
    ImGui::SetItemTooltip("Saves a clean PNG screenshot without the mod HUD into mod/EldenRingDLSS/shots/.");
    if (HotkeyCombo("Start / Cancel Benchmark", &g_config.benchmark_key)) SaveConfig();
    ImGui::SetItemTooltip("Starts or cancels a timed benchmark run (see Telemetry & GPU Profiler).");

    ImGui::SeparatorText("VRAM Guard");
    if (ImGui::Checkbox("Auto-pause Water Reflections when VRAM is high", &g_config.vram_guard)) SaveConfig();
    ImGui::SetItemTooltip("Monitors DXGI local GPU memory every 500 ms. If usage stays above the threshold for 2 s, "
                          "temporarily pauses native-size water reflections (saving ~100-170 MB VRAM) without changing "
                          "your saved setting, and resumes automatically once VRAM drops 6%% below the threshold.");
    if (g_config.vram_guard) {
      ImGui::Indent();
      if (ImGui::SliderInt("VRAM threshold", &g_config.vram_guard_pct, 80, 98, "%d%%")) SaveConfig();
      if (ImGui::Checkbox("Tier 2 emergency guard (+3%%: pause Tree Wind & cap Auto-DRS)", &g_config.vram_guard_tier2))
        SaveConfig();
      ImGui::SetItemTooltip("For 8 GB GPUs: if VRAM still climbs to threshold+3%% (max 99%%), also pauses Tree Wind "
                            "streaming and caps Auto-DRS at 67%% to prevent WDDM shared-RAM thrashing.");
      if (g_vram_guard_tier2_paused.load(std::memory_order_relaxed))
        ImGui::TextColored(ImVec4(0.95f, 0.42f, 0.36f, 1.0f), "Status: Tier 2 Active (SSR + Tree Wind paused, DRS capped)");
      else if (g_vram_guard_ssr_paused.load(std::memory_order_relaxed))
        ImGui::TextColored(ImVec4(0.95f, 0.72f, 0.25f, 1.0f), "Status: Tier 1 Active (Water Reflections paused)");
      else
        ImGui::TextDisabled("Status: Standby (resumes below %d%%)", std::max(74, g_config.vram_guard_pct - 6));
      ImGui::Unindent();
    }
  }

  // --- Telemetry & Live GPU Profiler ---
  if (ImGui::CollapsingHeader("Telemetry & GPU Profiler")) {
    const float pc_lat = g_pc_latency_ms.load(std::memory_order_relaxed);
    const float gpu_busy = g_gpu_busy_ms.load(std::memory_order_relaxed);
    const float cpu_sim = g_cpu_sim_ms.load(std::memory_order_relaxed);
    const float os_q = g_os_queue_ms.load(std::memory_order_relaxed);
    const int bn = erdlss::ClassifyBottleneck(avg_ms, gpu_busy);
    const float target_ms = g_config.reflex_fps_cap > 0
                                ? 1000.0f / static_cast<float>(g_config.reflex_fps_cap)
                                : (g_config.auto_drs ? 1000.0f / static_cast<float>(g_config.auto_drs_target_fps) : 16.67f);
    if (avg_fps > 0.0f) {
      if (fg_active)
        ImGui::Text("FPS: %.0f displayed (FG %ux) | %.1f base (%.2f ms)",
                    avg_fps * static_cast<float>(fg_mult), fg_mult, avg_fps, avg_ms);
      else
        ImGui::Text("FPS: %.1f (%.2f ms)", avg_fps, avg_ms);
      ImGui::Text("1%% Low: %.1f | 0.1%% Low: %.1f | Stutter spikes: %u", low1_fps, low01_fps, stutter_count);
      ImGui::Text("PC Latency: %.1f ms | GPU Busy: %.1f ms (%s) | %s", pc_lat, gpu_busy,
                  bn == 1 ? "GPU-bound" : bn == 2 ? "CPU-bound" : bn == 3 ? "Balanced" : "N/A",
                  ColorSpaceName(g_output_space.load()));
      if (cpu_sim > 0.05f || os_q > 0.05f) {
        ImGui::TextDisabled("Pipeline breakdown: CPU Sim %.1f ms | OS Queue %.1f ms | GPU Render %.1f ms", cpu_sim, os_q,
                            gpu_busy);
      }
      if (graph_n > 2) DrawFrameTimeGraph(graph, graph_n, avg_ms, max_ms, target_ms, 58.0f);
    }
    if (ImGui::SmallButton("Reset Stats")) {
      std::lock_guard lock(g_telemetry_mutex);
      g_ft_tracker.Reset();
      ShowToast("Telemetry stats reset");
    }
    ImGui::SameLine();
    if (ImGui::SmallButton("Save Clean PNG")) {
      if (g_png_shot_pending.load(std::memory_order_relaxed) == 0)
        g_png_shot_pending.store(2, std::memory_order_relaxed);
    }
    ImGui::SetItemTooltip("Captures a clean PNG screenshot (hides mod HUD for 1 frame) into mod/EldenRingDLSS/shots/.");
    ImGui::SameLine();
    if (ImGui::SmallButton("Copy Diagnostics Report")) {
      std::ostringstream rep;
      rep << "EldenRingDLSS Diagnostics Report\n";
      rep << "GPU: " << g_gpu_name << " | Display: " << ow << "x" << oh << " @ " << g_display_refresh_hz << " Hz ("
          << ColorSpaceName(g_output_space.load()) << ")\n";
      rep << "DLLs: DLSS " << g_dll_versions.dlss << " | DLSS-D " << g_dll_versions.dlssd << " | DLSS-G "
          << g_dll_versions.fg << "\n";
      rep << "Mode: " << (!dlss_on ? "TAA" : rr_running ? "DLSS RR" : (scale >= 0.99f ? "DLAA" : "DLSS"))
          << " (" << static_cast<int>(std::lround(scale * 100.0f)) << "%, " << iw << "x" << ih << " -> " << ow << "x"
          << oh << ") | FG: " << g_config.frame_generation << " | Reflex: " << g_config.reflex
          << " (cap " << g_config.reflex_fps_cap << ") | RCAS: " << (g_config.rcas_sharpen ? g_config.rcas_strength : 0.0f)
          << " | AutoDRS: " << (g_config.auto_drs ? 1 : 0) << "\n";
      char mbuf[256];
      std::snprintf(mbuf, sizeof(mbuf),
                    "Perf: %.1f base FPS (%.2f ms) | 1%% Low: %.1f | 0.1%% Low: %.1f | Spikes: %u | Lat: %.1f ms | GPU Busy: %.1f ms | VRAM: %.2f/%.2f GB (%.0f%%)\n",
                    avg_fps, avg_ms, low1_fps, low01_fps, stutter_count, pc_lat, gpu_busy,
                    static_cast<double>(vram_used) / (1024.0 * 1024.0 * 1024.0),
                    static_cast<double>(vram_budget) / (1024.0 * 1024.0 * 1024.0), vram_pct);
      rep << mbuf;
      {
        std::lock_guard lock(g_ui_profile_mutex);
        if (!g_ui_profile_passes.empty()) {
          rep << "GPU Pass Profiler (" << g_ui_profile_status << "):\n";
          for (const auto& p : g_ui_profile_passes) {
            char pbuf[160];
            std::snprintf(pbuf, sizeof(pbuf), "  %-48s %6.3f ms (%4.1f calls/f)\n", p.label.c_str(), p.avg_ms,
                          p.calls_per_frame);
            rep << pbuf;
          }
        }
      }
      ShowToast(CopyTextToClipboard(rep.str()) ? "Diagnostics copied to clipboard" : "Clipboard copy failed");
    }
    ImGui::SetItemTooltip("Copies GPU, display, DLL versions, settings, telemetry, and profiler breakdown to clipboard.");
    ImGui::TextDisabled("GPU: %s (%d Hz)", g_gpu_name.c_str(), g_display_refresh_hz);
    ImGui::TextDisabled("DLLs: DLSS %s | DLSS-D %s | DLSS-G %s", g_dll_versions.dlss.c_str(),
                        g_dll_versions.dlssd.c_str(), g_dll_versions.fg.c_str());
    ImGui::Text("Texture mip bias: %+.2f on %llu samplers (set at startup)", g_applied_mip_bias,
                static_cast<unsigned long long>(g_biased_samplers.load()));
    if (!g_nvidia_ready) {
      ImGui::TextUnformatted("DLSS: starting NVIDIA's libraries");
    } else {
      std::unique_lock lock(g_dlss_mutex, std::try_to_lock);
      if (lock.owns_lock()) ImGui::Text("DLSS: %s", g_dlss.status().c_str());
    }
    ImGui::Text("TAA draws: %llu   DLSS frames: %llu   failures: %llu",
                static_cast<unsigned long long>(g_taa_draws.load()),
                static_cast<unsigned long long>(g_dlss_frames.load()),
                static_cast<unsigned long long>(g_failures.load()));
    {
      std::lock_guard lock(g_info_mutex);
      if (!g_taa_info.empty()) ImGui::TextWrapped("%s", g_taa_info.c_str());
    }
    {
      std::lock_guard lock(g_scene_mutex);
      ImGui::Text("Jitter (NDC): %+.6f %+.6f   exposure %.3g", g_scene.jitter_ndc_x, g_scene.jitter_ndc_y,
                  g_scene.exposure);
    }

    ImGui::SeparatorText("In-Game Benchmark & A/B Compare");
    {
      static const int kDurs[] = {10, 15, 30, 60};
      static const char* const kDurNames[] = {"10 s", "15 s", "30 s", "60 s"};
      int dur_idx = 1;
      for (int i = 0; i < 4; ++i)
        if (kDurs[i] == g_config.benchmark_duration_sec) dur_idx = i;
      ImGui::SetNextItemWidth(76.0f);
      if (ImGui::Combo("Duration##bench", &dur_idx, kDurNames, 4)) {
        g_config.benchmark_duration_sec = kDurs[dur_idx];
        SaveConfig();
      }
      ImGui::SameLine();
      const bool bench_running_now = g_bench_running.load(std::memory_order_relaxed);
      if (bench_running_now) {
        float rem = 0.0f;
        {
          std::lock_guard block(g_bench_mutex);
          rem = g_bench.RemainingSec(GetTickCount64());
        }
        char clbl[32];
        std::snprintf(clbl, sizeof(clbl), "Cancel (%.1fs)##bench", rem);
        if (ImGui::SmallButton(clbl)) {
          {
            std::lock_guard block(g_bench_mutex);
            g_bench.Cancel();
          }
          g_bench_running.store(false, std::memory_order_relaxed);
          ShowToast("Benchmark cancelled");
        }
      } else {
        if (ImGui::SmallButton("Start Benchmark")) StartBenchmarkNow(GetTickCount64());
      }

      erdlss::BenchmarkSummary last_sum, run_a, run_b;
      bool has_samples = false;
      {
        std::lock_guard block(g_bench_mutex);
        last_sum = g_bench.last;
        run_a = g_bench_run_a;
        run_b = g_bench_run_b;
        has_samples = !g_bench.samples.empty();
      }
      if (last_sum.valid) {
        ImGui::SameLine();
        if (ImGui::SmallButton("Store A")) {
          std::lock_guard block(g_bench_mutex);
          g_bench_run_a = g_bench.last;
          ShowToast("Stored as Run A");
        }
        ImGui::SameLine();
        if (ImGui::SmallButton("Store B")) {
          std::lock_guard block(g_bench_mutex);
          g_bench_run_b = g_bench.last;
          ShowToast("Stored as Run B");
        }
      }
      if (has_samples) {
        ImGui::SameLine();
        if (ImGui::SmallButton("Export CSV")) {
          std::string rel;
          if (ExportBenchmarkCsv(&rel))
            ShowToast("Saved " + rel);
          else
            ShowToast("CSV export failed");
        }
      }
      if (run_a.valid || run_b.valid) {
        ImGui::SameLine();
        if (ImGui::SmallButton("Clear A/B")) {
          std::lock_guard block(g_bench_mutex);
          g_bench_run_a = {};
          g_bench_run_b = {};
        }
        if (ImGui::BeginTable("##bench_ab", 4,
                              ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp)) {
          ImGui::TableSetupColumn("Metric", ImGuiTableColumnFlags_WidthStretch, 1.5f);
          ImGui::TableSetupColumn(run_a.valid ? ("A: " + run_a.label).c_str() : "Run A", ImGuiTableColumnFlags_WidthStretch, 1.1f);
          ImGui::TableSetupColumn(run_b.valid ? ("B: " + run_b.label).c_str() : "Run B", ImGuiTableColumnFlags_WidthStretch, 1.1f);
          ImGui::TableSetupColumn("Delta", ImGuiTableColumnFlags_WidthFixed, 72.0f);
          ImGui::TableHeadersRow();
          const auto row = [&](const char* name, float a, float b, const char* fmt, bool higher_better) {
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(name);
            ImGui::TableNextColumn();
            if (run_a.valid) ImGui::Text(fmt, a); else ImGui::TextDisabled("-");
            ImGui::TableNextColumn();
            if (run_b.valid) ImGui::Text(fmt, b); else ImGui::TextDisabled("-");
            ImGui::TableNextColumn();
            if (run_a.valid && run_b.valid && std::fabs(a) > 0.001f) {
              const float pct = 100.0f * (b - a) / a;
              const bool good = higher_better ? (pct >= 0.5f) : (pct <= -0.5f);
              const bool bad = higher_better ? (pct <= -0.5f) : (pct >= 0.5f);
              const ImVec4 col = good ? ImVec4(0.42f, 0.92f, 0.56f, 1.0f)
                               : bad  ? ImVec4(0.95f, 0.45f, 0.40f, 1.0f)
                                      : ImVec4(0.75f, 0.78f, 0.82f, 1.0f);
              ImGui::TextColored(col, "%+.1f%%", pct);
            } else {
              ImGui::TextDisabled("-");
            }
          };
          row("Avg Disp FPS", run_a.avg_disp_fps, run_b.avg_disp_fps, "%.1f", true);
          row("Avg Base FPS", run_a.avg_base_fps, run_b.avg_base_fps, "%.1f", true);
          row("1% Low FPS", run_a.low1_fps, run_b.low1_fps, "%.1f", true);
          row("0.1% Low FPS", run_a.low01_fps, run_b.low01_fps, "%.1f", true);
          row("99th %ile (ms)", run_a.p99_ms, run_b.p99_ms, "%.2f", false);
          row("Stutter Spikes", static_cast<float>(run_a.stutters), static_cast<float>(run_b.stutters), "%.0f", false);
          row("Avg Latency (ms)", run_a.avg_lat_ms, run_b.avg_lat_ms, "%.1f", false);
          row("Avg GPU Busy (ms)", run_a.avg_gpu_ms, run_b.avg_gpu_ms, "%.1f", false);
          row("Peak VRAM (MB)", run_a.peak_vram_mb, run_b.peak_vram_mb, "%.0f", false);
          ImGui::EndTable();
        }
      }
    }

    ImGui::SeparatorText("Mod VRAM Footprint Breakdown");
    {
      const uint64_t b_ngx = g_dlss_vram_bytes.load(std::memory_order_relaxed);
      const uint64_t b_out = g_output_bytes.load(std::memory_order_relaxed);
      const uint64_t b_rcas = g_rcas.bytes();
      uint64_t b_ssr = 0;
      {
        std::unique_lock lock(g_ssr_mutex, std::try_to_lock);
        if (lock.owns_lock()) b_ssr = g_water_ssr.bytes();
      }
      const uint64_t b_grass = g_wind_port.bytes();
      const uint64_t b_tree = g_wind.bytes();
      const uint64_t b_skin = g_skin.bytes();
      const uint64_t b_rr = g_rr_guides.bytes();
      const uint64_t b_stretch = g_stretch.bytes();
      const uint64_t b_blur = g_object_blur.bytes();
      const uint64_t b_fg_dlssg = g_fg.estimated_vram_bytes();
      const uint64_t b_fg_ui = g_fg.ui_target_bytes();
      const uint64_t b_total =
          b_ngx + b_out + b_rcas + b_ssr + b_grass + b_tree + b_skin + b_rr + b_stretch + b_blur + b_fg_dlssg + b_fg_ui;
      if (ImGui::BeginTable("##vram_breakdown", 2,
                            ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp)) {
        ImGui::TableSetupColumn("Subsystem", ImGuiTableColumnFlags_WidthStretch, 2.5f);
        ImGui::TableSetupColumn("VRAM (MB)", ImGuiTableColumnFlags_WidthFixed, 86.0f);
        ImGui::TableHeadersRow();
        const auto vrow = [](const char* label, uint64_t bytes, bool always_show) {
          if (!always_show && bytes == 0) return;
          ImGui::TableNextRow();
          ImGui::TableNextColumn();
          ImGui::TextUnformatted(label);
          ImGui::TableNextColumn();
          ImGui::Text("%.1f MB", static_cast<double>(bytes) / 1048576.0);
        };
        vrow("DLSS-SR / RR (NGX exact)", b_ngx, true);
        vrow("DLSS Output Target", b_out, true);
        vrow("RCAS Sharpening", b_rcas, g_config.rcas_sharpen);
        vrow("Native Water SSR", b_ssr, b_ssr > 0);
        vrow("Wind Grass (Ported)", b_grass, b_grass > 0);
        vrow("Tree Wind / Stream SO", b_tree, b_tree > 0);
        vrow("NPC Skin Motion", b_skin, b_skin > 0);
        vrow("Ray Reconstruction Guides", b_rr, b_rr > 0);
        vrow("Post-TAA Stretch", b_stretch, b_stretch > 0);
        vrow("Object Motion Blur", b_blur, b_blur > 0);
        vrow("DLSS-G Frame Gen (Streamline est.)", b_fg_dlssg, b_fg_dlssg > 0);
        vrow("Frame Gen UI Target", b_fg_ui, b_fg_ui > 0);
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        ImGui::TextColored(ImVec4(0.45f, 0.85f, 1.0f, 1.0f), "Total Mod Overhead");
        ImGui::TableNextColumn();
        ImGui::TextColored(ImVec4(0.45f, 0.85f, 1.0f, 1.0f), "%.1f MB", static_cast<double>(b_total) / 1048576.0);
        ImGui::EndTable();
      }
    }

    ImGui::SeparatorText("Live GPU Pass Profiler");
    const bool running = g_ui_profile_running.load(std::memory_order_relaxed);
    ImGui::BeginDisabled(running);
    if (ImGui::Button(running ? "Capturing 8 frames..." : "Measure GPU Passes (8 frames)")) {
      g_ui_profile_request.store(true, std::memory_order_relaxed);
    }
    ImGui::EndDisabled();
    ImGui::SetItemTooltip("Temporarily arms D3D12 timestamp queries for 8 frames and displays the top GPU passes in "
                          "ms/frame. Zero overhead when idle.");

    std::string prof_status;
    std::vector<erdlss::GpuProfiler::PassSummary> passes;
    {
      std::lock_guard lock(g_ui_profile_mutex);
      prof_status = g_ui_profile_status;
      passes = g_ui_profile_passes;
    }
    if (!prof_status.empty()) ImGui::TextDisabled("%s", prof_status.c_str());
    if (!passes.empty() &&
        ImGui::BeginTable("##gpu_passes", 3,
                          ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp)) {
      ImGui::TableSetupColumn("Pass", ImGuiTableColumnFlags_WidthStretch, 3.0f);
      ImGui::TableSetupColumn("Avg (ms)", ImGuiTableColumnFlags_WidthFixed, 68.0f);
      ImGui::TableSetupColumn("Calls/f", ImGuiTableColumnFlags_WidthFixed, 56.0f);
      ImGui::TableHeadersRow();
      for (const auto& p : passes) {
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        ImGui::TextUnformatted(p.label.c_str());
        ImGui::TableNextColumn();
        ImGui::Text("%.3f", p.avg_ms);
        ImGui::TableNextColumn();
        ImGui::Text("%.1f", p.calls_per_frame);
      }
      ImGui::EndTable();
    }
  }

  // --- Developer ---
  if (ImGui::CollapsingHeader("Developer")) {
    bool changed = ImGui::Checkbox("Flip jitter X", &g_config.flip_jitter_x);
    changed |= ImGui::Checkbox("Flip jitter Y", &g_config.flip_jitter_y);
    changed |= ImGui::Checkbox("Flip motion vectors", &g_config.flip_motion);
    changed |= ImGui::Checkbox("Use the depth copy", &g_config.use_depth_copy);
    if (changed) {
      g_reset = true;
      SaveConfig();
    }
    if (ImGui::Checkbox("Enable remote.txt polling", &g_config.remote_control)) SaveConfig();
    ImGui::SetItemTooltip("Polls remote.txt next to the add-on for automated test commands. Keep off during gameplay.");
    if (ImGui::Checkbox("GPU crash report (DRED, restart)", &g_config.dred)) SaveConfig();
    ImGui::SetItemTooltip("Enables Windows D3D12 DRED breadcrumbs at startup (minimal overhead). If the GPU ever hangs "
                          "or resets, writes the exact failing pass and page-fault address to shots/dred.txt.");
    if (g_fg.loaded()) {
      if (ImGui::Checkbox("Show only DLSS-G interpolated frames (debug)", &g_config.fg_show_only_interpolated)) {
        ApplyFgOptions();
        SaveConfig();
      }
      ImGui::SetItemTooltip("Enables Streamline's eShowOnlyInterpolatedFrame debug flag so you can visually inspect "
                            "purely generated frames for motion/UI artifacts.");
    }
  }
}

void Initialize(HMODULE module) {
  wchar_t path[MAX_PATH] = {};
  GetModuleFileNameW(module, path, MAX_PATH);
  g_addon_dir = fs::path(path).parent_path();
  g_ini_path = g_addon_dir / L"EldenRingDLSS.ini";
  g_dll_versions.dlss = QueryDllVersion(g_addon_dir / L"nvngx_dlss.dll");
  g_dll_versions.dlssd = QueryDllVersion(g_addon_dir / L"nvngx_dlssd.dll");
  g_dll_versions.fg = QueryDllVersion(g_addon_dir / L"sl.dlss_g.dll");
  g_display_refresh_hz = QueryDisplayRefreshHz();
  LoadConfig();
  // The bias is baked into samplers as the game creates them, so it follows the DLSS settings at startup. Below full
  // size, textures need log2(render / output) more (NVIDIA's guidance).
  g_applied_mip_bias = g_config.enabled ? g_config.mip_bias + std::log2(g_config.render_scale) : 0.0f;
  char text[160];
  std::snprintf(text, sizeof(text), "Loaded. DLSS %s; render scale %.2f; toggle key %d; texture mip bias %+.2f.",
                g_config.enabled ? "on" : "off", g_config.render_scale.load(), g_config.toggle_key, g_applied_mip_bias);
  Log(reshade::log::level::info, text);
}

// DRED has to be on before the device exists, and its debug interface cannot be loaded from DllMain.
bool OnCreateDevice(device_api api, uint32_t&) {
  static bool tried = false;
  if (api == device_api::d3d12 && g_config.dred && !tried) {
    tried = true;
    const bool on = erdlss::EnableDred();
    Log(on ? reshade::log::level::info : reshade::log::level::warning,
        on ? "DRED on: breadcrumbs and page faults are reported if the GPU stops."
           : "DRED unavailable (no D3D12 debug interface).");
  }
  return false;  // the API version stays as it is
}

}  // namespace

BOOL APIENTRY DllMain(HMODULE module, DWORD reason, LPVOID) {
  switch (reason) {
    case DLL_PROCESS_ATTACH:
      if (!reshade::register_addon(module)) return FALSE;
      Initialize(module);
      erdlss::Descriptors::RegisterEvents();
      state_tracking::register_events();
      reshade::register_event<reshade::addon_event::create_device>(OnCreateDevice);
      reshade::register_event<reshade::addon_event::init_device>(OnInitDevice);
      reshade::register_event<reshade::addon_event::destroy_device>(OnDestroyDevice);
      reshade::register_event<reshade::addon_event::init_command_list>(OnInitCommandList);
      reshade::register_event<reshade::addon_event::destroy_command_list>(OnDestroyCommandList);
      reshade::register_event<reshade::addon_event::reset_command_list>(OnResetCommandList);
      reshade::register_event<reshade::addon_event::close_command_list>(OnCloseCommandList);
      reshade::register_event<reshade::addon_event::bind_render_targets_and_depth_stencil>(OnBindRenderTargets);
      reshade::register_event<reshade::addon_event::create_sampler>(OnCreateSampler);
      reshade::register_event<reshade::addon_event::init_pipeline>(OnInitPipeline);
      reshade::register_event<reshade::addon_event::destroy_pipeline>(OnDestroyPipeline);
      reshade::register_event<reshade::addon_event::bind_pipeline>(OnBindPipeline);
      reshade::register_event<reshade::addon_event::bind_index_buffer>(OnBindIndexBuffer);
      reshade::register_event<reshade::addon_event::draw_indexed>(OnDrawIndexed);
      reshade::register_event<reshade::addon_event::draw>(OnDraw);
      reshade::register_event<reshade::addon_event::dispatch>(OnDispatch);
      reshade::register_event<reshade::addon_event::dispatch_rays>(OnDispatchRays);
      reshade::register_event<reshade::addon_event::build_acceleration_structure>(OnBuildAccelerationStructure);
      reshade::register_event<reshade::addon_event::init_resource>(OnInitResource);
      reshade::register_event<reshade::addon_event::destroy_resource>(OnDestroyResource);
      reshade::register_event<reshade::addon_event::execute_command_list>(OnExecuteCommandList);
      // Always available for live settings changes; the callback exits immediately until state tracking is needed.
      reshade::register_event<reshade::addon_event::barrier>(OnBarrier);
      reshade::register_event<reshade::addon_event::present>(OnPresent);
      // After every other present callback, right before the swap chain presents, and right after it.
      reshade::register_event<reshade::addon_event::present>(
          [](command_queue*, swapchain*, const rect*, const rect*, uint32_t, const rect*) {
            if (g_fg.loaded())
              g_fg.BeforePresent();
            else
              g_reflex.BeforePresent();
          });
      reshade::register_event<reshade::addon_event::finish_present>([](command_queue*, swapchain*) {
        if (g_fg.loaded())
          g_fg.AfterPresent();
        else
          g_reflex.AfterPresent();
      });
      // Frame generation pauses around fullscreen changes and resizes.
      reshade::register_event<reshade::addon_event::set_fullscreen_state>([](swapchain*, bool, void*) {
        g_fg.HoldOff();
        return false;
      });
      reshade::register_event<reshade::addon_event::destroy_swapchain>([](swapchain*, bool resize) {
        if (resize) g_fg.HoldOff();
      });
      reshade::register_event<reshade::addon_event::reshade_present>(OnReshadePresent);
      reshade::register_event<reshade::addon_event::reshade_overlay>(OnReshadeOverlay);
      reshade::register_overlay(nullptr, OnOverlay);
      break;
    case DLL_PROCESS_DETACH:
      erdlss::rt_pipeline::RemoveHook();
      erdlss::FrameGeneration::RemoveHooks();
      reshade::unregister_addon(module);
      break;
  }
  return TRUE;
}
