// Standalone regressions for the addon callbacks and native wrappers. Including the event implementation keeps
// these checks on the actual helpers without exporting a test-only interface from the addon.
// SPDX-License-Identifier: MIT
#include "../src/addon.cpp"

#include <DirectXPackedVector.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <cstdio>
#include <numeric>
#include <random>
#include <stdexcept>

// Dlss's log callback normally runs inside ReShade. Only logging is provided in this standalone process.
extern "C" __declspec(dllexport) void ReShadeRegisterAddon() {}
extern "C" __declspec(dllexport) void ReShadeUnregisterAddon() {}
extern "C" __declspec(dllexport) void ReShadeLogMessage(void*, int, const char*) {}

namespace {
int checks = 0;
void Check(bool ok, const char* description) {
  if (!ok) throw std::runtime_error(description);
  ++checks;
}

void CheckRrTransitions() {
  g_config.enabled = true;
  g_config.ray_reconstruction = true;
  g_config.render_scale = 0.5f;
  g_frame = 100;
  g_recreate = false;
  g_upscale_at_composite = false;
  g_rt_raw = false;
  g_rr_raw_mode = 1;
  g_rt_shadow_raygen = 3;
  auto success = [] { RrEvaluation evaluation; evaluation.Complete(true); };
  success();
  Check(RawMode() == 1 && OurAoActive(), "successful RR should enable its raw lighting");
  SetDlssEnabled(false);
  Check(!g_rr_active && RawMode() == 0 && !OurAoActive(), "F9/overlay/remote disable must restore game lighting");
  SetDlssEnabled(true);
  Check(RawMode() == 0, "reenabling DLSS must wait for successful RR");
  success();
  g_config.ray_reconstruction = false;
  Check(RawMode() == 0 && !OurAoActive(), "RR off must override a previously active feature");
  g_config.ray_reconstruction = true;
  g_recreate = true;
  Check(RawMode() == 0 && !OurAoActive(), "feature recreation must restore denoising");
  g_recreate = false;
  g_frame = 101;
  Check(RawMode() == 1, "RR can supply the next frame's lighting");
  g_frame = 103;
  Check(RawMode() == 0, "menus/loading must expire the previous RR result");
  success();
  g_config.render_scale = 0.67f;
  Check(RawMode() == 0, "changed render scale must not reuse previous RR eligibility");
  g_config.render_scale = 0.5f;
  { RrEvaluation failed; }
  Check(!g_rr_active && RawMode() == 0, "early return/evaluation failure must clear RR state");
  success();
  { RrEvaluation sr; sr.Complete(false); }
  Check(RawMode() == 0, "SR must keep the game's denoisers");
  g_rt_raw = true;
  Check(RawMode() == 2, "explicit development raw override should remain available");
  g_rt_raw = false;
}

void CheckResourceDestruction() {
  const resource destroyed{0x12345000}, other{0x23456000};
  g_depth = g_depth_copy = g_motion_src = g_emissive = g_half_depth = g_taa_source = destroyed.handle;
  g_upload_buffers.push_back({0x1000, 65536, destroyed});
  g_upload_buffers.push_back({0x2000, 65536, other});
  Watch(destroyed.handle);
  Watch(other.handle);
  g_track_resource_states = true;
  const resource_usage read = resource_usage::shader_resource;
  OnBarrier(nullptr, 1, &destroyed, nullptr, &read);
  OnBarrier(nullptr, 1, &other, nullptr, &read);
  g_reset = false;
  g_rr_active = true;
  // Native resource destruction can reenter the callback from a guarded pass.
  {
    std::lock_guard lock(g_resource_cache_mutex);
    OnDestroyResource(nullptr, destroyed);
  }
  Check(g_depth == 0 && g_depth_copy == 0 && g_motion_src == 0 && g_emissive == 0 && g_half_depth == 0 &&
            g_taa_source == 0, "destroyed resource must be removed from all texture caches");
  Check(WatchedUsage(destroyed.handle) == resource_usage::undefined, "destroyed resource must lose tracked state");
  Check(WatchedUsage(other.handle) == read, "unrelated resource state must survive invalidation");
  Check(g_upload_buffers.size() == 1 && g_upload_buffers[0].buffer == other, "only destroyed upload entry is removed");
  Check(g_reset && !g_rr_active, "target recreation must reset temporal history and raw RR lighting");
  Watch(destroyed.handle);
  Check(WatchedUsage(destroyed.handle) == resource_usage::undefined, "reused resource address must start with no state");
  OnDestroyResource(nullptr, other);
  OnDestroyResource(nullptr, destroyed);
}

void CheckScaleTransitions() {
  Check(FeatureRenderSize(3840, 1920, 0.67f) == 2572 && FeatureRenderSize(2160, 1080, 0.67f) == 1448,
        "50% input must create a 67% feature at the requested size");
  Check(!AtRequestedRenderSize(3840, 1920, 0.67f), "transitional old size must not trigger shrinking the new feature");
  Check(AtRequestedRenderSize(3840, 2572, 0.67f), "new scale should settle at the engine's rounded dimensions");
  Check(FeatureRenderSize(3840, 2572, 0.5f) == 1920, "scale decreases must not retain the old larger creation size");
  Check(FeatureRenderSize(3840, 3840, 0.5f) == 1920, "native/loading input must still create the requested scaled feature");
  Check(FeatureRenderSize(3840, 1920, 1.0f) == 3840, "returning to DLAA must create native input capacity");
  Check(FeatureRenderSize(3840, 2224, 0.58f) >= 2224, "engine width rounding must remain accepted");
}

void CheckLiveBlur() {
  g_config.render_scale = 1.0f;
  g_config.object_blur = false;
  g_track_resource_states = false;
  const resource motion{0x34567000};
  g_motion_src = motion.handle;
  Watch(motion.handle);
  const resource_usage read = resource_usage::shader_resource;
  OnBarrier(nullptr, 1, &motion, nullptr, &read);
  Check(WatchedUsage(motion.handle) == resource_usage::undefined, "unused barrier listener should be dormant");
  SetObjectBlur(true);
  OnBarrier(nullptr, 1, &motion, nullptr, &read);
  Check(g_config.object_blur && WatchedUsage(motion.handle) == read,
        "enabling object blur at native size must start tracking motion state");
  SetObjectBlur(false);
  Check(!g_config.object_blur, "live object blur disable must apply");
  OnDestroyResource(nullptr, motion);
}

void CheckGpuWrappers(const std::wstring& sdk_dir) {
  Microsoft::WRL::ComPtr<IDXGIFactory6> factory;
  Microsoft::WRL::ComPtr<IDXGIAdapter1> adapter;
  Microsoft::WRL::ComPtr<ID3D12Device> device;
  Check(SUCCEEDED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory))), "create DXGI factory");
  Check(SUCCEEDED(factory->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
                                                     IID_PPV_ARGS(&adapter))), "select GPU");
  Check(SUCCEEDED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&device))), "create D3D12 device");
  Microsoft::WRL::ComPtr<ID3D12CommandQueue> queue;
  Microsoft::WRL::ComPtr<ID3D12CommandAllocator> allocator;
  Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList> list;
  Microsoft::WRL::ComPtr<ID3D12Fence> fence;
  const D3D12_COMMAND_QUEUE_DESC queue_desc = {};
  Check(SUCCEEDED(device->CreateCommandQueue(&queue_desc, IID_PPV_ARGS(&queue))), "create queue");
  Check(SUCCEEDED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator))), "create allocator");
  Check(SUCCEEDED(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator.Get(), nullptr,
                                           IID_PPV_ARGS(&list))), "create list");
  Check(SUCCEEDED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence))), "create fence");
  erdlss::Dlss dlss;
  const fs::path logs = fs::temp_directory_path() / L"erdlss-regressions";
  fs::create_directories(logs);
  Check(dlss.Init(device.Get(), sdk_dir, logs.wstring()), dlss.status().c_str());
  Check(dlss.Create(list.Get(), 3840, 2160, FeatureRenderSize(3840, 1920, 0.67f),
                    FeatureRenderSize(2160, 1080, 0.67f), 0.67f, 13, true, false), dlss.status().c_str());
  Check(dlss.accepts(2572, 1448), "real NGX feature must accept the requested 67% input");
  Check(std::clamp(0.67f, dlss.min_scale(), dlss.max_scale()) > 0.66f,
        "real NGX scale clamp must allow the increase from 50% to 67%");
  Check(SUCCEEDED(list->Close()), "close feature creation list");
  ID3D12CommandList* lists[] = {list.Get()};
  queue->ExecuteCommandLists(1, lists);
  Check(SUCCEEDED(queue->Signal(fence.Get(), 1)), "signal feature creation");
  HANDLE event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
  Check(event != nullptr, "create completion event");
  Check(SUCCEEDED(fence->SetEventOnCompletion(1, event)), "set completion event");
  const DWORD wait = WaitForSingleObject(event, 10000);
  CloseHandle(event);
  Check(wait == WAIT_OBJECT_0, "wait for feature creation before release");
  Check(SUCCEEDED(allocator->Reset()) && SUCCEEDED(list->Reset(allocator.Get(), nullptr)), "reset creation list");
  Check(dlss.rr_available(), "Ray Reconstruction must be available for the GPU checks");
  Check(dlss.Create(list.Get(), 3840, 2160, FeatureRenderSize(3840, 1920, 0.67f),
                    FeatureRenderSize(2160, 1080, 0.67f), 0.67f, 0, true, false, true), dlss.status().c_str());
  Check(dlss.feature_rr() && dlss.accepts(2572, 1448), "real RR feature must accept the increased render size");
  Check(dlss.vram_bytes() > 0, "NGX_DLSSD_GET_STATS_2 must report positive VRAM usage for RR feature");
  Check(SUCCEEDED(list->Close()), "close RR creation list");
  queue->ExecuteCommandLists(1, lists);
  Check(SUCCEEDED(queue->Signal(fence.Get(), 2)), "signal RR creation");
  event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
  Check(event != nullptr, "create RR completion event");
  Check(SUCCEEDED(fence->SetEventOnCompletion(2, event)), "set RR completion event");
  const DWORD rr_wait = WaitForSingleObject(event, 10000);
  CloseHandle(event);
  Check(rr_wait == WAIT_OBJECT_0, "wait for RR creation before release");
  dlss.Shutdown();

  erdlss::SkinMotion skin;
  Check(skin.Init(device.Get()), skin.status().c_str());
  const uint64_t scope_a = skin.BeginList(), scope_b = skin.BeginList();
  erdlss::SkinMotion::Job a, b, a_second;
  // These input addresses are used only for CPU job planning; they are never submitted to the GPU.
  auto prepare = [&](uint64_t scope, uint32_t part, erdlss::SkinMotion::Job* job) {
    return skin.PrepareJob(0x100000, 4096, 0x200000, 4096, 0x300000, 0x400000, 4096, 1, part, 100, scope, job);
  };
  Check(prepare(scope_a, 1, &a) && prepare(scope_b, 2, &b) && prepare(scope_a, 3, &a_second), "prepare parallel NPC jobs");
  Check(a.prev != b.prev && a.store_offset != b.store_offset, "parallel lists must not alias previous-pose windows");
  Check(a_second.prev == a.prev && a_second.store_offset == a.store_offset,
        "draws within a list should still share their window");
  Check(!prepare(0, 1, &a), "an unscoped NPC job must be rejected");
  skin.Shutdown();
}

// The water reflections' depth pass on a synthetic depth buffer, with the D3D12 debug layer when it is installed.
void CheckWaterSsr() {
  Microsoft::WRL::ComPtr<ID3D12Debug> debug;
  const bool validated = SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&debug)));
  if (validated) debug->EnableDebugLayer();
  Microsoft::WRL::ComPtr<IDXGIFactory6> factory;
  Microsoft::WRL::ComPtr<IDXGIAdapter1> adapter;
  Microsoft::WRL::ComPtr<ID3D12Device> device;
  Check(SUCCEEDED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory))), "create DXGI factory");
  Check(SUCCEEDED(factory->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
                                                     IID_PPV_ARGS(&adapter))), "select GPU");
  Check(SUCCEEDED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&device))), "create D3D12 device");
  Microsoft::WRL::ComPtr<ID3D12CommandQueue> queue;
  Microsoft::WRL::ComPtr<ID3D12CommandAllocator> allocator;
  Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList> list;
  Microsoft::WRL::ComPtr<ID3D12Fence> fence;
  const D3D12_COMMAND_QUEUE_DESC queue_desc = {};
  Check(SUCCEEDED(device->CreateCommandQueue(&queue_desc, IID_PPV_ARGS(&queue))), "create queue");
  Check(SUCCEEDED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator))), "create allocator");
  Check(SUCCEEDED(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator.Get(), nullptr,
                                           IID_PPV_ARGS(&list))), "create list");
  Check(SUCCEEDED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence))), "create fence");

  erdlss::WaterSsr ssr;
  using Target = erdlss::WaterSsr::Target;
  Check(ssr.Init(device.Get()), ssr.status().c_str());
  Check(!ssr.Prepare(1920, 1080, 1.0f, 1.0f, 1), "a whole share needs no textures");
  Check(ssr.Prepare(1920, 1080, 0.5f, 0.5f, 1) && ssr.width() == 3840 && ssr.height() == 2160 &&
            ssr.share_width() == 1920.0f && ssr.share_height() == 1080.0f,
        "at 50% the share of the textures must be the engine's whole half size");
  Check(ssr.Prepare(1920, 1080, 0.67f, 0.67f, 2) && ssr.width() == 2880 && ssr.height() == 1632 &&
            ssr.share_width() >= 1920.0f && ssr.share_height() >= 1080.0f,
        "at 67% the textures must round up to multiples of 32 and cover the engine's half size");
  Check(ssr.MipWidth(5) == 90 && ssr.MipHeight(5) == 51 && erdlss::WaterSsr::Level(Target::kBlur, 1) == 0,
        "mip sizes and the blur texture's levels");

  // A 4K depth buffer at 0.25 with one nearer texel (0.75) at (101, 51); reversed Z, so the nearer one must win.
  D3D12_HEAP_PROPERTIES heap = {};
  heap.Type = D3D12_HEAP_TYPE_DEFAULT;
  D3D12_RESOURCE_DESC desc = {};
  desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
  desc.Width = 3840;
  desc.Height = 2160;
  desc.DepthOrArraySize = 1;
  desc.MipLevels = 1;
  desc.Format = DXGI_FORMAT_R32G8X24_TYPELESS;
  desc.SampleDesc.Count = 1;
  desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
  D3D12_CLEAR_VALUE clear = {};
  clear.Format = DXGI_FORMAT_D32_FLOAT_S8X24_UINT;
  Microsoft::WRL::ComPtr<ID3D12Resource> depth;
  Check(SUCCEEDED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_DEPTH_WRITE,
                                                  &clear, IID_PPV_ARGS(&depth))), "create the source depth");
  Microsoft::WRL::ComPtr<ID3D12DescriptorHeap> dsv_heap;
  const D3D12_DESCRIPTOR_HEAP_DESC dsv_desc = {D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 1, D3D12_DESCRIPTOR_HEAP_FLAG_NONE, 0};
  Check(SUCCEEDED(device->CreateDescriptorHeap(&dsv_desc, IID_PPV_ARGS(&dsv_heap))), "create a DSV heap");
  D3D12_DEPTH_STENCIL_VIEW_DESC dv = {};
  dv.Format = DXGI_FORMAT_D32_FLOAT_S8X24_UINT;
  dv.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2D;
  const D3D12_CPU_DESCRIPTOR_HANDLE dsv = dsv_heap->GetCPUDescriptorHandleForHeapStart();
  device->CreateDepthStencilView(depth.Get(), &dv, dsv);
  list->ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_DEPTH, 0.25f, 0, 0, nullptr);
  const D3D12_RECT near_texel = {101, 51, 102, 52};
  list->ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_DEPTH, 0.75f, 0, 1, &near_texel);
  constexpr D3D12_RESOURCE_STATES kRead =
      D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
  D3D12_RESOURCE_BARRIER barrier = erdlss::Transition(depth.Get(), D3D12_RESOURCE_STATE_DEPTH_WRITE, kRead);
  list->ResourceBarrier(1, &barrier);
  const float depth_param[2] = {-5.00679e-06f, 19.9731f};  // g_vDepthComputeParam .x and .z from the 67% capture
  Check(ssr.ConvertDepth(list.Get(), depth.Get(), depth_param), "run the depth pass");
  // The other entry points' transitions, for the debug layer.
  ssr.BeginWater(list.Get(), 0, 1);
  ssr.EndWater(list.Get());
  Check(!ssr.BeginChain(list.Get(), Target::kBlur, 0), "the blur texture has no top mip");
  for (uint32_t mip = 1; mip < erdlss::WaterSsr::kMips; ++mip)
    for (const Target target : {Target::kReflection, Target::kBlur}) {
      Check(ssr.BeginChain(list.Get(), target, mip), "begin a mip draw");
      ssr.EndChain(list.Get(), target, mip);
    }

  // Read back the linear depth and the depth plane.
  struct Readback {
    ID3D12Resource* texture;
    D3D12_RESOURCE_STATES state;
    DXGI_FORMAT format;
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint;
    UINT64 bytes;
    Microsoft::WRL::ComPtr<ID3D12Resource> buffer;
  };
  Readback reads[2] = {{ssr.linear_depth(), kRead, DXGI_FORMAT_R16_FLOAT, {}, 0, nullptr},
                       {ssr.depth(), D3D12_RESOURCE_STATE_DEPTH_WRITE, DXGI_FORMAT_R32_TYPELESS, {}, 0, nullptr}};
  for (Readback& r : reads) {
    const D3D12_RESOURCE_DESC td = r.texture->GetDesc();
    device->GetCopyableFootprints(&td, 0, 1, 0, &r.footprint, nullptr, nullptr, &r.bytes);
    r.buffer.Attach(erdlss::CreateBuffer(device.Get(), r.bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST));
    Check(r.buffer != nullptr, "create a readback buffer");
    barrier = erdlss::Transition(r.texture, r.state, D3D12_RESOURCE_STATE_COPY_SOURCE);
    list->ResourceBarrier(1, &barrier);
    D3D12_TEXTURE_COPY_LOCATION dst = {r.buffer.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
    dst.PlacedFootprint = r.footprint;
    D3D12_TEXTURE_COPY_LOCATION src = {r.texture, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    src.SubresourceIndex = 0;
    list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    barrier = erdlss::Transition(r.texture, D3D12_RESOURCE_STATE_COPY_SOURCE, r.state);
    list->ResourceBarrier(1, &barrier);
  }
  Check(SUCCEEDED(list->Close()), "close the depth pass list");
  ID3D12CommandList* lists[] = {list.Get()};
  queue->ExecuteCommandLists(1, lists);
  Check(SUCCEEDED(queue->Signal(fence.Get(), 1)), "signal the depth pass");
  HANDLE event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
  Check(event != nullptr && SUCCEEDED(fence->SetEventOnCompletion(1, event)) &&
            WaitForSingleObject(event, 10000) == WAIT_OBJECT_0, "wait for the depth pass");
  CloseHandle(event);

  const auto texel = [](const Readback& r, uint32_t x, uint32_t y) {
    void* data = nullptr;
    const D3D12_RANGE range = {0, static_cast<SIZE_T>(r.bytes)};
    Check(SUCCEEDED(r.buffer->Map(0, &range, &data)) && data != nullptr, "map a readback buffer");
    const auto* row = static_cast<const uint8_t*>(data) + static_cast<size_t>(y) * r.footprint.Footprint.RowPitch;
    float value;
    if (r.format == DXGI_FORMAT_R16_FLOAT) {
      uint16_t half;
      std::memcpy(&half, row + x * 2, 2);
      value = DirectX::PackedVector::XMConvertHalfToFloat(half);
    } else {
      std::memcpy(&value, row + x * 4, 4);  // the depth plane of D32S8 copies as R32
    }
    const D3D12_RANGE none = {0, 0};
    r.buffer->Unmap(0, &none);
    return value;
  };
  const Readback& lin = reads[0];
  const Readback& dep = reads[1];
  const auto linear = [&](float d) { return -(depth_param[1] * (depth_param[0] - d)); };
  const auto close = [](float a, float b, float tolerance) { return std::fabs(a - b) <= tolerance; };
  // (76, 38) covers the source texel (101, 51): 101.5 / (3840 / 2880) and 51.5 / (2160 / 1632).
  Check(close(texel(dep, 76, 38), 0.75f, 1e-6f) && close(texel(dep, 75, 38), 0.25f, 1e-6f) &&
            close(texel(dep, 77, 38), 0.25f, 1e-6f) && close(texel(dep, 76, 37), 0.25f, 1e-6f) &&
            close(texel(dep, 76, 39), 0.25f, 1e-6f),
        "the nearest full-size texel must win, in the texel that covers it");
  Check(close(texel(lin, 76, 38), linear(0.75f), 0.02f) && close(texel(lin, 75, 38), linear(0.25f), 0.01f),
        "the linear depth must follow GXSsrConvertDepth's formula");
  // The share is 1930 x 1094 texels (67% of 2880 x 1632, rounded up), then a far border of 2 texels.
  Check(close(texel(dep, 1929, 1093), 0.25f, 1e-6f) && texel(dep, 1930, 500) == 0.0f &&
            texel(dep, 1931, 500) == 0.0f && texel(dep, 500, 1095) == 0.0f,
        "the share must hold the scene and the border the far plane");
  Check(close(texel(lin, 1931, 500), linear(0.0f), 1e-6f), "the border's linear depth must be the far plane's");

  if (validated) {
    Microsoft::WRL::ComPtr<ID3D12InfoQueue> info;
    if (SUCCEEDED(device.As(&info))) {
      uint64_t errors = 0;
      for (UINT64 i = 0, n = info->GetNumStoredMessages(); i < n; ++i) {
        SIZE_T size = 0;
        info->GetMessage(i, nullptr, &size);
        std::vector<uint8_t> buffer(size);
        auto* const message = reinterpret_cast<D3D12_MESSAGE*>(buffer.data());
        if (FAILED(info->GetMessage(i, message, &size)) || message->Severity > D3D12_MESSAGE_SEVERITY_ERROR) continue;
        std::fprintf(stderr, "D3D12: %s\n", message->pDescription);
        ++errors;
      }
      Check(errors == 0, "the D3D12 debug layer must report no errors");
    }
  }
  std::printf("water reflections checked (D3D12 debug layer %s)\n", validated ? "on" : "not installed");
  ssr.Shutdown();
}

// A D3D12 device with the debug layer when it is installed, a direct queue and one list for the GPU checks below.
struct GpuTest {
  bool validated = false;
  Microsoft::WRL::ComPtr<ID3D12Device> device;
  Microsoft::WRL::ComPtr<ID3D12CommandQueue> queue;
  Microsoft::WRL::ComPtr<ID3D12CommandAllocator> allocator;
  Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList> list;
  Microsoft::WRL::ComPtr<ID3D12Fence> fence;
  HANDLE event = nullptr;
  uint64_t fence_value = 0;

  GpuTest() {
    Microsoft::WRL::ComPtr<ID3D12Debug> debug;
    validated = SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&debug)));
    if (validated) debug->EnableDebugLayer();
    Microsoft::WRL::ComPtr<IDXGIFactory6> factory;
    Microsoft::WRL::ComPtr<IDXGIAdapter1> adapter;
    Check(SUCCEEDED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory))), "create DXGI factory");
    Check(SUCCEEDED(factory->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
                                                       IID_PPV_ARGS(&adapter))), "select GPU");
    Check(SUCCEEDED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&device))),
          "create D3D12 device");
    const D3D12_COMMAND_QUEUE_DESC queue_desc = {};
    Check(SUCCEEDED(device->CreateCommandQueue(&queue_desc, IID_PPV_ARGS(&queue))), "create queue");
    Check(SUCCEEDED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator))),
          "create allocator");
    Check(SUCCEEDED(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator.Get(), nullptr,
                                             IID_PPV_ARGS(&list))), "create list");
    Check(SUCCEEDED(list->Close()), "close the new list");
    Check(SUCCEEDED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence))), "create fence");
    event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    Check(event != nullptr, "create completion event");
  }
  ~GpuTest() {
    if (event != nullptr) CloseHandle(event);
  }

  ID3D12GraphicsCommandList* Begin() {
    Check(SUCCEEDED(allocator->Reset()) && SUCCEEDED(list->Reset(allocator.Get(), nullptr)), "reset the list");
    return list.Get();
  }
  // Closes and executes the list, then waits until the GPU is done with everything on the queue.
  void Finish(const char* what) {
    Check(SUCCEEDED(list->Close()), "close the list");
    ID3D12CommandList* lists[] = {list.Get()};
    queue->ExecuteCommandLists(1, lists);
    Wait(what);
  }
  // Waits until the GPU is done with everything on the queue.
  void Wait(const char* what) {
    ++fence_value;
    Check(SUCCEEDED(queue->Signal(fence.Get(), fence_value)) &&
              SUCCEEDED(fence->SetEventOnCompletion(fence_value, event)) &&
              WaitForSingleObject(event, 10000) == WAIT_OBJECT_0,
          what);
  }
  void CheckDebugLayer() {
    if (!validated) return;
    Microsoft::WRL::ComPtr<ID3D12InfoQueue> info;
    if (FAILED(device.As(&info))) return;
    uint64_t errors = 0;
    for (UINT64 i = 0, n = info->GetNumStoredMessages(); i < n; ++i) {
      SIZE_T size = 0;
      info->GetMessage(i, nullptr, &size);
      std::vector<uint8_t> buffer(size);
      auto* const message = reinterpret_cast<D3D12_MESSAGE*>(buffer.data());
      if (FAILED(info->GetMessage(i, message, &size)) || message->Severity > D3D12_MESSAGE_SEVERITY_ERROR) continue;
      std::fprintf(stderr, "D3D12: %s\n", message->pDescription);
      ++errors;
    }
    Check(errors == 0, "the D3D12 debug layer must report no errors");
  }
};

// The NPC previous poses on the GPU (skin_motion.hlsl). 16 characters of one model share a bone window and stand still
// 1.5 m apart, each drawn as two mesh parts in a shuffled order, while the bone pool lists them in a new order every
// frame. Every character must get its own bones from the frame before. The lookups of a list run together, so this
// also catches entries lost between them (2026-10-21: soldiers at a castle took their neighbors' poses).
void CheckSkinMotion() {
  GpuTest gpu;
  erdlss::SkinMotion skin;
  Check(skin.Init(gpu.device.Get()), skin.status().c_str());
  erdlss::PreLists pre;

  // Per frame in an upload buffer: the bone window (cbObjMatrix), the instance data (cbInstanceData, 13 float4s per
  // character), one cbInstanceIdxParam per character and the index buffer (g_InstanceIndexBuffer).
  constexpr uint32_t kChars = 16, kBones = 10, kFrames = 12, kFloats = kBones * 12;
  constexpr uint32_t kWindow = kChars * kBones * 48, kInstanceData = kChars * 13 * 16;
  constexpr uint32_t kInstancesAt = kWindow, kIdxAt = kInstancesAt + kInstanceData, kIndexAt = kIdxAt + kChars * 256;
  constexpr uint32_t kFrameBytes = kIndexAt + 256;
  static_assert(kWindow % 256 == 0 && kInstanceData % 256 == 0, "constant buffer views start at multiples of 256");
  Microsoft::WRL::ComPtr<ID3D12Resource> inputs, readback;
  inputs.Attach(erdlss::CreateBuffer(gpu.device.Get(), uint64_t{kFrames} * kFrameBytes, D3D12_HEAP_TYPE_UPLOAD,
                                     D3D12_RESOURCE_STATE_GENERIC_READ));
  readback.Attach(erdlss::CreateBuffer(gpu.device.Get(), kWindow, D3D12_HEAP_TYPE_READBACK,
                                       D3D12_RESOURCE_STATE_COPY_DEST));
  Check(inputs != nullptr && readback != nullptr, "create the NPC input and readback buffers");
  uint8_t* mapped = nullptr;
  const D3D12_RANGE none = {0, 0};
  Check(SUCCEEDED(inputs->Map(0, &none, reinterpret_cast<void**>(&mapped))), "map the NPC inputs");
  const auto bone_value = [](uint32_t frame, uint32_t character, uint32_t value) {
    return static_cast<float>(frame * 10000 + character * 100 + value / 12) + static_cast<float>(value % 12) / 16.0f;
  };

  std::mt19937 random(7);
  std::vector<uint32_t> slot_of(kChars);  // the character's place in this frame's bone pool
  uint32_t mismatches = 0;
  for (uint32_t frame = 0; frame < kFrames; ++frame) {
    std::vector<uint32_t> pool(kChars);
    std::iota(pool.begin(), pool.end(), 0u);
    std::shuffle(pool.begin(), pool.end(), random);
    uint8_t* const base = mapped + static_cast<size_t>(frame) * kFrameBytes;
    for (uint32_t slot = 0; slot < kChars; ++slot) {
      const uint32_t character = pool[slot];
      slot_of[character] = slot;
      auto* const bones = reinterpret_cast<float*>(base) + static_cast<size_t>(slot) * kFloats;
      for (uint32_t v = 0; v < kFloats; ++v) bones[v] = bone_value(frame, character, v);
      // PerInstanceData: mWorld's translation in the .w of its rows, matricesData (the first bone) in row 4.
      auto* const instance = reinterpret_cast<float*>(base + kInstancesAt) + static_cast<size_t>(slot) * 13 * 4;
      std::fill(instance, instance + 13 * 4, 0.0f);
      instance[3] = static_cast<float>(character % 4) * 1.5f;
      instance[7] = 0.0f;
      instance[11] = static_cast<float>(character / 4) * 1.5f;
      const uint32_t first = slot * kBones;
      std::memcpy(&instance[16], &first, 4);
    }
    for (uint32_t character = 0; character < kChars; ++character) {
      const int32_t offset = static_cast<int32_t>(character);  // VC_InstanceIdxOffset: the draw's index entry
      std::memcpy(base + kIdxAt + character * 256, &offset, 4);
      std::memcpy(base + kIndexAt + character * 4, &slot_of[character], 4);
    }

    const D3D12_GPU_VIRTUAL_ADDRESS va = inputs->GetGPUVirtualAddress() + uint64_t{frame} * kFrameBytes;
    const uint64_t scope = skin.BeginList();
    std::vector<erdlss::SkinMotion::Job> jobs;
    for (const uint32_t part : {0x51u, 0x52u})
      for (uint32_t character = 0; character < kChars; ++character) {
        erdlss::SkinMotion::Job job;
        Check(skin.PrepareJob(va, kWindow, va + kInstancesAt, kInstanceData, va + kIdxAt + character * 256,
                              va + kIndexAt, kChars * 4, 1, part, 100 + frame, scope, &job),
              "plan an NPC job");
        jobs.push_back(job);
      }
    std::shuffle(jobs.begin(), jobs.end(), random);
    Check(std::all_of(jobs.begin(), jobs.end(), [&](const auto& job) { return job.prev == jobs[0].prev; }),
          "the draws of one window and list share its previous pose");
    Check(pre.Run(gpu.queue.Get(),
                  [&](ID3D12GraphicsCommandList* cmd, int slot) { return skin.RecordJobs(cmd, slot, jobs); }),
          "submit the NPC jobs");

    // The frame's end (the add-on records it at the TAA), and the previous-pose window for checking.
    ID3D12GraphicsCommandList* const list = gpu.Begin();
    skin.RecordFrameEnd(list);
    list->CopyBufferRegion(readback.Get(), 0, skin.prev_buffer(),
                           jobs[0].prev - skin.prev_buffer()->GetGPUVirtualAddress(), kWindow);
    gpu.Finish("wait for the NPC frame");

    void* data = nullptr;
    const D3D12_RANGE all = {0, kWindow};
    Check(SUCCEEDED(readback->Map(0, &all, &data)) && data != nullptr, "map the readback");
    const auto* const prev = static_cast<const float*>(data);
    for (uint32_t character = 0; character < kChars; ++character) {
      const float* const bones = prev + static_cast<size_t>(slot_of[character]) * kFloats;
      for (uint32_t v = 0; v < kFloats; ++v)
        if (bones[v] != bone_value(frame > 0 ? frame - 1 : 0, character, v)) {
          std::fprintf(stderr, "frame %u: character %u has %.4f where %.4f belongs (frame * 10000 + character * 100)\n",
                       frame, character, bones[v], bone_value(frame > 0 ? frame - 1 : 0, character, v));
          ++mismatches;
          break;
        }
    }
    readback->Unmap(0, &none);
  }
  inputs->Unmap(0, nullptr);
  std::printf("NPC previous poses: %u of %u characters wrong over %u frames\n", mismatches, kChars * kFrames, kFrames);
  Check(mismatches == 0, "every character must get its own bones from the frame before");
  gpu.CheckDebugLayer();
  pre.Shutdown();
  skin.Shutdown();
}

// The SpeedTree wind patches (tree_wind.hlsl). 24 trees of one shader stand still 7 m apart and are drawn in four draws
// that group and order them anew every frame, each tree at a shuffled place of its draw's windows (through the index
// buffer at an offset). The patches of a frame run together before its lists, as the add-on runs them, and every third
// frame inline with barriers ("treebatch off"). Every tree's patched entry must be its wind from the frame before.
// The patches that run before their lists are checked at their draws ("treebatch verify"), which must find nothing
// wrong, except in one frame where the game's wind and a tree's position change between the patches and the draws.
void CheckTreeWind() {
  GpuTest gpu;
  erdlss::WindMotion wind;
  Check(wind.Init(gpu.device.Get(), 3000), wind.status().c_str());
  wind.set_tree_verify(true);
  erdlss::PreLists pre;
  uint32_t counts[7] = {}, last_counts[7] = {};

  constexpr uint32_t kTrees = 24, kDraws = 4, kPerDraw = kTrees / kDraws, kFrames = 12, kEntry = 17 * 16;
  constexpr uint32_t kIdxOffset = 3, kIndexEntries = 16, kModel = 0x5EED, kChangedFrame = 7;
  // Per draw: its cbSpeedTreeWind and cbInstanceData windows, cbInstanceIdxParam and g_InstanceIndexBuffer.
  constexpr uint32_t kWindBytes = (kPerDraw * kEntry + 255) & ~255u, kInstanceBytes = (kPerDraw * 13 * 16 + 255) & ~255u;
  constexpr uint32_t kInstancesAt = kWindBytes, kIdxAt = kInstancesAt + kInstanceBytes, kIndexAt = kIdxAt + 256;
  constexpr uint32_t kDrawBytes = kIndexAt + 256, kFrameBytes = kDraws * kDrawBytes;
  Microsoft::WRL::ComPtr<ID3D12Resource> inputs, readback;
  inputs.Attach(erdlss::CreateBuffer(gpu.device.Get(), uint64_t{kFrames} * kFrameBytes, D3D12_HEAP_TYPE_UPLOAD,
                                     D3D12_RESOURCE_STATE_GENERIC_READ));
  readback.Attach(erdlss::CreateBuffer(gpu.device.Get(), kDraws * kWindBytes, D3D12_HEAP_TYPE_READBACK,
                                       D3D12_RESOURCE_STATE_COPY_DEST));
  Check(inputs != nullptr && readback != nullptr, "create the tree input and readback buffers");
  uint8_t* mapped = nullptr;
  const D3D12_RANGE none = {0, 0};
  Check(SUCCEEDED(inputs->Map(0, &none, reinterpret_cast<void**>(&mapped))), "map the tree inputs");
  const auto wind_value = [](uint32_t frame, uint32_t tree, uint32_t value) {
    return static_cast<float>(frame * 100000 + tree * 1000 + value);
  };

  {
    erdlss::WindMotion::TreeJob job;
    const D3D12_GPU_VIRTUAL_ADDRESS va = inputs->GetGPUVirtualAddress();
    Check(!wind.PrepareTreeJob(va, kWindBytes, va + kInstancesAt, kInstanceBytes, va + kIdxAt, va + kIndexAt,
                               kIndexEntries * 4, 0, kModel, &job) &&
              !wind.PrepareTreeJob(va, 65536 + 256, va + kInstancesAt, kInstanceBytes, va + kIdxAt, va + kIndexAt,
                                   kIndexEntries * 4, kPerDraw, kModel, &job),
          "tree jobs without instances or with a window over 64 KB are refused");
  }

  std::mt19937 random(11);
  uint32_t mismatches = 0;
  for (uint32_t frame = 0; frame < kFrames; ++frame) {
    std::vector<uint32_t> order(kTrees);  // the trees of draw d are order[d * kPerDraw ...]
    std::iota(order.begin(), order.end(), 0u);
    std::shuffle(order.begin(), order.end(), random);
    std::vector<std::vector<uint32_t>> place(kDraws, std::vector<uint32_t>(kPerDraw));  // instance -> window index
    std::vector<erdlss::WindMotion::TreeJob> jobs(kDraws);
    const D3D12_GPU_VIRTUAL_ADDRESS frame_va = inputs->GetGPUVirtualAddress() + uint64_t{frame} * kFrameBytes;
    for (uint32_t d = 0; d < kDraws; ++d) {
      uint8_t* const base = mapped + static_cast<size_t>(frame) * kFrameBytes + static_cast<size_t>(d) * kDrawBytes;
      std::iota(place[d].begin(), place[d].end(), 0u);
      std::shuffle(place[d].begin(), place[d].end(), random);
      std::memset(base, 0, kDrawBytes);
      for (uint32_t k = 0; k < kPerDraw; ++k) {
        const uint32_t tree = order[d * kPerDraw + k], idx = place[d][k];
        auto* const entry = reinterpret_cast<float*>(base) + static_cast<size_t>(idx) * 17 * 4;
        for (uint32_t v = 0; v < 17 * 4; ++v) entry[v] = wind_value(frame, tree, v);
        // PerInstanceData: the tree's position in the .w of mWorld's rows.
        auto* const instance = reinterpret_cast<float*>(base + kInstancesAt) + static_cast<size_t>(idx) * 13 * 4;
        instance[3] = static_cast<float>(tree % 6) * 7.0f;
        instance[7] = 0.5f;
        instance[11] = static_cast<float>(tree / 6) * 7.0f;
        std::memcpy(base + kIndexAt + (kIdxOffset + k) * 4, &idx, 4);
      }
      const int32_t offset = kIdxOffset;  // VC_InstanceIdxOffset
      std::memcpy(base + kIdxAt, &offset, 4);
      const D3D12_GPU_VIRTUAL_ADDRESS va = frame_va + uint64_t{d} * kDrawBytes;
      Check(wind.PrepareTreeJob(va, kWindBytes, va + kInstancesAt, kInstanceBytes, va + kIdxAt, va + kIndexAt,
                                kIndexEntries * 4, kPerDraw, kModel, &jobs[d]),
            "plan a tree job");
    }

    const bool inline_patches = frame % 3 == 2;
    if (!inline_patches)
      Check(pre.Run(gpu.queue.Get(),
                    [&](ID3D12GraphicsCommandList* cmd, int) { return wind.RecordTreeJobs(cmd, jobs); }),
            "submit the tree jobs");
    if (frame == kChangedFrame) {
      // After the patches, before the draws: draw 1's wind and the position of draw 2's first tree change.
      gpu.Wait("wait for the tree patches");
      uint8_t* const base = mapped + static_cast<size_t>(frame) * kFrameBytes;
      for (uint32_t idx = 0; idx < kPerDraw; ++idx)
        reinterpret_cast<float*>(base + kDrawBytes + idx * kEntry)[0] += 0.5f;
      reinterpret_cast<float*>(base + 2 * kDrawBytes + kInstancesAt + place[2][0] * 13 * 16)[3] += 100.0f;
    }
    // Each draw: an inline patch, or the check of its patch from before the list.
    ID3D12GraphicsCommandList* const list = gpu.Begin();
    for (uint32_t d = 0; d < kDraws; ++d) wind.RecordTreeWind(list, jobs[d], d == 0, !inline_patches);
    // The frame's end (the add-on records it at the TAA), and the patched copies for checking. Inline patches and
    // checks leave the ring as constant buffers.
    wind.RecordFrameEnd(list);
    ID3D12Resource* const ring = wind.tree_ring_buffer();
    {
      const D3D12_RESOURCE_BARRIER to = erdlss::Transition(ring, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
                                                           D3D12_RESOURCE_STATE_COPY_SOURCE);
      list->ResourceBarrier(1, &to);
    }
    for (uint32_t d = 0; d < kDraws; ++d)
      list->CopyBufferRegion(readback.Get(), uint64_t{d} * kWindBytes, ring,
                             jobs[d].copy - ring->GetGPUVirtualAddress(), kPerDraw * kEntry);
    gpu.Finish("wait for the tree frame");

    void* data = nullptr;
    const D3D12_RANGE all = {0, kDraws * kWindBytes};
    Check(SUCCEEDED(readback->Map(0, &all, &data)) && data != nullptr, "map the readback");
    for (uint32_t d = 0; d < kDraws; ++d)
      for (uint32_t k = 0; k < kPerDraw; ++k) {
        const uint32_t tree = order[d * kPerDraw + k];
        const float* const entry =
            static_cast<const float*>(data) + (static_cast<size_t>(d) * kWindBytes + place[d][k] * kEntry) / 4;
        for (uint32_t v = 0; v < 17 * 4; ++v)
          if (entry[v] != wind_value(frame > 0 ? frame - 1 : 0, tree, v)) {
            std::fprintf(stderr, "frame %u (%s): tree %u has %.0f where %.0f belongs (frame * 100000 + tree * 1000)\n",
                         frame, inline_patches ? "inline" : "batched", tree, entry[v],
                         wind_value(frame > 0 ? frame - 1 : 0, tree, v));
            ++mismatches;
            break;
          }
      }
    readback->Unmap(0, &none);

    // The checks of this frame's patches: trees checked, with last frame's entry, with a differing copy (and an
    // entry), with this frame's entry differing from the draw's wind, missing from this frame's table.
    Check(wind.TreeVerifyCounts(counts), "read the check counts");
    uint32_t delta[7];
    for (int i = 0; i < 7; ++i) delta[i] = counts[i] - last_counts[i];
    std::copy(counts, counts + 7, last_counts);
    const uint32_t checked = inline_patches ? 0 : kTrees, found = frame == 0 ? 0 : checked;
    const bool changed = frame == kChangedFrame;
    const uint32_t expected[7] = {1, checked, found - (changed ? 1 : 0), changed ? 1u : 0u, 0, changed ? kPerDraw : 0,
                                  changed ? 1u : 0u};
    if (!std::equal(delta, delta + 7, expected)) {
      std::fprintf(stderr, "frame %u: check counts %u %u %u %u %u %u %u, expected %u %u %u %u %u %u %u\n", frame,
                   delta[0], delta[1], delta[2], delta[3], delta[4], delta[5], delta[6], expected[0], expected[1],
                   expected[2], expected[3], expected[4], expected[5], expected[6]);
      ++mismatches;
    }
  }
  inputs->Unmap(0, nullptr);
  std::printf("tree wind: %u of %u trees wrong over %u frames (with the checks)\n", mismatches, kTrees * kFrames,
              kFrames);
  Check(mismatches == 0, "every tree must get its own wind from the frame before, and the checks must agree");
  gpu.CheckDebugLayer();
  pre.Shutdown();
  wind.Shutdown();
}

// Exercises Phase 2 Stretch (render-size temp, bilinear R11G11B10_FLOAT with clamp, nearest R16G16_FLOAT, fast
// subrect R32_FLOAT depth copy for D32S8/D32) and ObjectBlur (subrect CopyTextureRegion + SharedSrvRing) on the real
// GPU with the D3D12 debug layer enabled.
void CheckStretchAndBlur() {
  Microsoft::WRL::ComPtr<ID3D12Debug> debug;
  const bool validated = SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&debug)));
  if (validated) debug->EnableDebugLayer();
  Microsoft::WRL::ComPtr<IDXGIFactory6> factory;
  Microsoft::WRL::ComPtr<IDXGIAdapter1> adapter;
  Microsoft::WRL::ComPtr<ID3D12Device> device;
  Check(SUCCEEDED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory))), "create DXGI factory");
  Check(SUCCEEDED(factory->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
                                                      IID_PPV_ARGS(&adapter))), "select GPU");
  Check(SUCCEEDED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&device))),
        "create D3D12 device");
  Microsoft::WRL::ComPtr<ID3D12InfoQueue> info_queue;
  device.As(&info_queue);

  Microsoft::WRL::ComPtr<ID3D12CommandQueue> queue;
  Microsoft::WRL::ComPtr<ID3D12CommandAllocator> allocator;
  Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList> list;
  Microsoft::WRL::ComPtr<ID3D12Fence> fence;
  const D3D12_COMMAND_QUEUE_DESC qd = {};
  Check(SUCCEEDED(device->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue))), "create queue");
  Check(SUCCEEDED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator))),
        "create allocator");
  Check(SUCCEEDED(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator.Get(), nullptr,
                                            IID_PPV_ARGS(&list))), "create list");
  Check(SUCCEEDED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence))), "create fence");

  erdlss::SharedSrvRing ring;
  Check(ring.Init(device.Get()), "init SharedSrvRing");
  erdlss::Stretch stretch;
  Check(stretch.Init(device.Get(), &ring), stretch.status().c_str());
  erdlss::ObjectBlur blur;
  Check(blur.Init(device.Get(), &ring), blur.status().c_str());

  constexpr uint32_t kW = 64, kH = 32, kSubW = 32, kSubH = 16;
  const auto make_tex = [&](DXGI_FORMAT fmt, D3D12_RESOURCE_FLAGS flags, D3D12_RESOURCE_STATES state) {
    D3D12_HEAP_PROPERTIES hp = {};
    hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC d = {};
    d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    d.Width = kW;
    d.Height = kH;
    d.DepthOrArraySize = 1;
    d.MipLevels = 1;
    d.Format = fmt;
    d.SampleDesc.Count = 1;
    d.Flags = flags;
    Microsoft::WRL::ComPtr<ID3D12Resource> res;
    Check(SUCCEEDED(device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, state, nullptr, IID_PPV_ARGS(&res))),
          "create stretch test texture");
    return res;
  };
  constexpr D3D12_RESOURCE_STATES kPsr = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
  auto emissive = make_tex(DXGI_FORMAT_R11G11B10_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                           D3D12_RESOURCE_STATE_RENDER_TARGET);
  auto motion = make_tex(DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                         D3D12_RESOURCE_STATE_RENDER_TARGET);
  auto full_mv = make_tex(DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                          D3D12_RESOURCE_STATE_RENDER_TARGET);
  auto d32s8 = make_tex(DXGI_FORMAT_R32G8X24_TYPELESS, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
                        D3D12_RESOURCE_STATE_DEPTH_WRITE);
  auto d32 = make_tex(DXGI_FORMAT_R32_TYPELESS, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
                      D3D12_RESOURCE_STATE_DEPTH_WRITE);

  Microsoft::WRL::ComPtr<ID3D12DescriptorHeap> rtv_heap, dsv_heap;
  D3D12_DESCRIPTOR_HEAP_DESC hd = {D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 3, D3D12_DESCRIPTOR_HEAP_FLAG_NONE, 0};
  Check(SUCCEEDED(device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&rtv_heap))), "rtv heap");
  hd = {D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 2, D3D12_DESCRIPTOR_HEAP_FLAG_NONE, 0};
  Check(SUCCEEDED(device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&dsv_heap))), "dsv heap");
  const UINT rtv_inc = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
  const UINT dsv_inc = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV);
  D3D12_CPU_DESCRIPTOR_HANDLE r0 = rtv_heap->GetCPUDescriptorHandleForHeapStart();
  D3D12_CPU_DESCRIPTOR_HANDLE r1 = {r0.ptr + rtv_inc}, r2 = {r0.ptr + 2 * rtv_inc};
  device->CreateRenderTargetView(emissive.Get(), nullptr, r0);
  device->CreateRenderTargetView(motion.Get(), nullptr, r1);
  device->CreateRenderTargetView(full_mv.Get(), nullptr, r2);
  D3D12_CPU_DESCRIPTOR_HANDLE ds0 = dsv_heap->GetCPUDescriptorHandleForHeapStart();
  D3D12_CPU_DESCRIPTOR_HANDLE ds1 = {ds0.ptr + dsv_inc};
  D3D12_DEPTH_STENCIL_VIEW_DESC dv = {};
  dv.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2D;
  dv.Format = DXGI_FORMAT_D32_FLOAT_S8X24_UINT;
  device->CreateDepthStencilView(d32s8.Get(), &dv, ds0);
  dv.Format = DXGI_FORMAT_D32_FLOAT;
  device->CreateDepthStencilView(d32.Get(), &dv, ds1);

  // Fill active subrect [0..32, 0..16] with distinct values and garbage outside it.
  const float bright[4] = {8.0f, 4.0f, 2.0f, 1.0f}, left_val[4] = {1.0f, 0.0f, 0.0f, 0.0f},
              right_val[4] = {3.0f, 0.0f, 0.0f, 0.0f};
  list->ClearRenderTargetView(r0, bright, 0, nullptr);  // poison outside subrect
  const D3D12_RECT left_sub = {0, 0, 16, kSubH}, right_sub = {16, 0, kSubW, kSubH};
  list->ClearRenderTargetView(r0, left_val, 1, &left_sub);
  list->ClearRenderTargetView(r0, right_val, 1, &right_sub);

  const float cam_mv[4] = {0.25f, -0.5f, 0, 0}, obj_mv[4] = {0.75f, 0.25f, 0, 0};
  list->ClearRenderTargetView(r1, cam_mv, 0, nullptr);
  list->ClearRenderTargetView(r2, obj_mv, 0, nullptr);
  // RecordCameraCopy with subrect CopyTextureRegion while `motion` is in RENDER_TARGET.
  Check(blur.RecordCameraCopy(list.Get(), motion.Get(), kSubW, kSubH), "ObjectBlur subrect RecordCameraCopy");

  list->ClearDepthStencilView(ds0, D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL, 0.1f, 0x5A, 0, nullptr);
  const D3D12_RECT d_box = {0, 0, kSubW, kSubH};
  list->ClearDepthStencilView(ds0, D3D12_CLEAR_FLAG_DEPTH, 0.625f, 0, 1, &d_box);
  list->ClearDepthStencilView(ds1, D3D12_CLEAR_FLAG_DEPTH, 0.125f, 0, 0, nullptr);
  list->ClearDepthStencilView(ds1, D3D12_CLEAR_FLAG_DEPTH, 0.875f, 0, 1, &d_box);

  D3D12_RESOURCE_BARRIER to_read[5] = {
      erdlss::Transition(emissive.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, kPsr),
      erdlss::Transition(motion.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, kPsr),
      erdlss::Transition(full_mv.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE),
      erdlss::Transition(d32s8.Get(), D3D12_RESOURCE_STATE_DEPTH_WRITE,
                         D3D12_RESOURCE_STATE_DEPTH_READ | kPsr),
      erdlss::Transition(d32.Get(), D3D12_RESOURCE_STATE_DEPTH_WRITE, kPsr),
  };
  list->ResourceBarrier(5, to_read);

  // Run ObjectBlur::RecordTransform using the shared ring, then all 4 Stretch passes in a batch (single SetDescriptorHeaps).
  Check(blur.RecordTransform(list.Get(), full_mv.Get(), motion.Get(), kPsr, kSubW, kSubH),
        "ObjectBlur RecordTransform");
  Check(stretch.Run(list.Get(), d32s8.Get(), D3D12_RESOURCE_STATE_DEPTH_READ | kPsr, kSubW, kSubH, true),
        "Stretch D32S8");
  Check(stretch.Run(list.Get(), d32.Get(), kPsr, kSubW, kSubH, false), "Stretch D32");
  Check(stretch.Run(list.Get(), motion.Get(), kPsr, kSubW, kSubH, false), "Stretch R16G16");
  Check(stretch.Run(list.Get(), emissive.Get(), kPsr, kSubW, kSubH, false), "Stretch R11G11B10 bilinear");

  // Read back d32s8 depth plane and emissive to verify exact float32 depth and clamped bilinear emissive.
  struct Rb {
    ID3D12Resource* tex;
    D3D12_RESOURCE_STATES state;
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp;
    UINT64 bytes;
    Microsoft::WRL::ComPtr<ID3D12Resource> buf;
  };
  Rb rbs[2] = {{d32s8.Get(), D3D12_RESOURCE_STATE_DEPTH_READ | kPsr, {}, 0, nullptr},
               {emissive.Get(), kPsr, {}, 0, nullptr}};
  for (Rb& r : rbs) {
    const D3D12_RESOURCE_DESC td = r.tex->GetDesc();
    device->GetCopyableFootprints(&td, 0, 1, 0, &r.fp, nullptr, nullptr, &r.bytes);
    r.buf.Attach(erdlss::CreateBuffer(device.Get(), r.bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST));
    D3D12_RESOURCE_BARRIER b = erdlss::Transition(r.tex, r.state, D3D12_RESOURCE_STATE_COPY_SOURCE);
    list->ResourceBarrier(1, &b);
    D3D12_TEXTURE_COPY_LOCATION dst = {r.buf.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
    dst.PlacedFootprint = r.fp;
    D3D12_TEXTURE_COPY_LOCATION src = {r.tex, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    src.SubresourceIndex = 0;
    list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    b = erdlss::Transition(r.tex, D3D12_RESOURCE_STATE_COPY_SOURCE, r.state);
    list->ResourceBarrier(1, &b);
  }

  Check(SUCCEEDED(list->Close()), "close stretch test list");
  ID3D12CommandList* lists[] = {list.Get()};
  queue->ExecuteCommandLists(1, lists);
  Check(SUCCEEDED(queue->Signal(fence.Get(), 1)), "signal stretch test");
  HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
  Check(ev != nullptr && SUCCEEDED(fence->SetEventOnCompletion(1, ev)) && WaitForSingleObject(ev, 10000) == WAIT_OBJECT_0,
        "wait stretch test");
  CloseHandle(ev);

  // Verify D32S8 stretched depth at bottom-right (63, 31) is exact 0.625f (not poisoned 0.1f).
  {
    void* p = nullptr;
    const D3D12_RANGE range = {0, static_cast<SIZE_T>(rbs[0].bytes)};
    Check(SUCCEEDED(rbs[0].buf->Map(0, &range, &p)) && p != nullptr, "map depth readback");
    const auto* row = static_cast<const uint8_t*>(p) + 31 * rbs[0].fp.Footprint.RowPitch;
    float d_br = 0;
    std::memcpy(&d_br, row + 63 * sizeof(float), sizeof(float));
    rbs[0].buf->Unmap(0, nullptr);
    Check(d_br == 0.625f, "D32S8 stretched depth must match exact IEEE-754 float32 subrect value");
  }
  // Verify R11G11B10 bilinear emissive: middle boundary (x=31/32) blends between 1.0 and 3.0, and right edge (x=63)
  // stays at 3.0 (never bleeds into the 8.0 poison outside the active subrect).
  {
    void* p = nullptr;
    const D3D12_RANGE range = {0, static_cast<SIZE_T>(rbs[1].bytes)};
    Check(SUCCEEDED(rbs[1].buf->Map(0, &range, &p)) && p != nullptr, "map emissive readback");
    const auto unpack_r11 = [](uint32_t packed) -> float {
      const uint32_t bits = packed & 0x7FFu;
      const uint32_t exp = (bits >> 6) & 0x1Fu, mant = bits & 0x3Fu;
      if (exp == 0) return std::ldexp(static_cast<float>(mant), -20);
      return std::ldexp(static_cast<float>(64 + mant), static_cast<int>(exp) - 21);
    };
    const auto* row = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(p) + 15 * rbs[1].fp.Footprint.RowPitch);
    const float r_left = unpack_r11(row[10]);
    const float r_mid = unpack_r11(row[31]);
    const float r_edge = unpack_r11(row[63]);
    rbs[1].buf->Unmap(0, nullptr);
    Check(std::fabs(r_left - 1.0f) < 0.05f, "emissive left interior stays 1.0");
    Check(r_mid > 1.1f && r_mid < 2.9f, "emissive boundary smoothly bilinearly interpolated");
    Check(std::fabs(r_edge - 3.0f) < 0.05f, "emissive right edge clamped to 3.0 with zero subrect bleed");
  }

  // HDR-safe RCAS GPU test on R16G16B16A16_FLOAT with SharedSrvRing (verifies sharpening, flat invariance, HDR safety).
  {
    erdlss::Rcas rcas;
    Check(rcas.Init(device.Get(), &ring), "Rcas::Init with SharedSrvRing");
    auto hdr_tex = make_tex(DXGI_FORMAT_R16G16B16A16_FLOAT,
                            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                            D3D12_RESOURCE_STATE_RENDER_TARGET);
    Microsoft::WRL::ComPtr<ID3D12DescriptorHeap> rcas_rtv;
    D3D12_DESCRIPTOR_HEAP_DESC rhd = {D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1, D3D12_DESCRIPTOR_HEAP_FLAG_NONE, 0};
    Check(SUCCEEDED(device->CreateDescriptorHeap(&rhd, IID_PPV_ARGS(&rcas_rtv))), "rcas rtv heap");
    const D3D12_CPU_DESCRIPTOR_HANDLE rcas_r0 = rcas_rtv->GetCPUDescriptorHandleForHeapStart();
    device->CreateRenderTargetView(hdr_tex.Get(), nullptr, rcas_r0);

    Check(SUCCEEDED(allocator->Reset()) && SUCCEEDED(list->Reset(allocator.Get(), nullptr)), "reset list for RCAS");
    const float bg[4] = {0.25f, 0.25f, 0.25f, 0.75f};
    const float mid_px[4] = {0.60f, 0.60f, 0.60f, 0.75f};
    const float hdr_px[4] = {2.00f, 2.00f, 2.00f, 0.75f};
    const float dark_leaf[4] = {0.004f, 0.004f, 0.004f, 0.75f};
    const D3D12_RECT mid_rect = {16, 16, 17, 17};
    const D3D12_RECT hdr_rect = {32, 16, 33, 17};
    const D3D12_RECT dark_rect = {48, 16, 49, 17};
    list->ClearRenderTargetView(rcas_r0, bg, 0, nullptr);
    list->ClearRenderTargetView(rcas_r0, mid_px, 1, &mid_rect);
    list->ClearRenderTargetView(rcas_r0, hdr_px, 1, &hdr_rect);
    list->ClearRenderTargetView(rcas_r0, dark_leaf, 1, &dark_rect);
    const D3D12_RESOURCE_BARRIER to_uav =
        erdlss::Transition(hdr_tex.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    list->ResourceBarrier(1, &to_uav);

    // Test with Elden Ring-like pre-exposed HDR (exposure = 13.2) at max strength 1.0.
    ID3D12Resource* const sharp =
        rcas.Run(list.Get(), hdr_tex.Get(), kW, kH, DXGI_FORMAT_R16G16B16A16_FLOAT, 1.0f, 13.2f, 1);
    Check(sharp != nullptr, "Rcas::Run must return sharpened output");

    D3D12_PLACED_SUBRESOURCE_FOOTPRINT rcas_fp = {};
    UINT64 rcas_bytes = 0;
    const D3D12_RESOURCE_DESC sdesc = sharp->GetDesc();
    device->GetCopyableFootprints(&sdesc, 0, 1, 0, &rcas_fp, nullptr, nullptr, &rcas_bytes);
    Microsoft::WRL::ComPtr<ID3D12Resource> rcas_rb;
    D3D12_HEAP_PROPERTIES rbhp = {D3D12_HEAP_TYPE_READBACK};
    D3D12_RESOURCE_DESC rbd = {};
    rbd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rbd.Width = rcas_bytes;
    rbd.Height = 1;
    rbd.DepthOrArraySize = 1;
    rbd.MipLevels = 1;
    rbd.SampleDesc.Count = 1;
    rbd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    Check(SUCCEEDED(device->CreateCommittedResource(&rbhp, D3D12_HEAP_FLAG_NONE, &rbd, D3D12_RESOURCE_STATE_COPY_DEST,
                                                    nullptr, IID_PPV_ARGS(&rcas_rb))),
          "rcas readback buffer");
    const D3D12_RESOURCE_BARRIER to_src =
        erdlss::Transition(sharp, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    list->ResourceBarrier(1, &to_src);
    D3D12_TEXTURE_COPY_LOCATION src_loc = {sharp, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {0}};
    D3D12_TEXTURE_COPY_LOCATION dst_loc = {rcas_rb.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {rcas_fp}};
    list->CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, nullptr);
    Check(SUCCEEDED(list->Close()), "close RCAS list");
    ID3D12CommandList* cl = list.Get();
    queue->ExecuteCommandLists(1, &cl);
    HANDLE ev2 = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    Check(ev2 != nullptr && SUCCEEDED(queue->Signal(fence.Get(), 2)) && SUCCEEDED(fence->SetEventOnCompletion(2, ev2)) &&
              WaitForSingleObject(ev2, 10000) == WAIT_OBJECT_0,
          "wait RCAS");
    CloseHandle(ev2);

    void* p = nullptr;
    const D3D12_RANGE range = {0, static_cast<SIZE_T>(rcas_bytes)};
    Check(SUCCEEDED(rcas_rb->Map(0, &range, &p)) && p != nullptr, "map RCAS readback");
    auto read_rgba16f = [&](uint32_t x, uint32_t y) {
      const auto* px = reinterpret_cast<const DirectX::PackedVector::HALF*>(
          static_cast<const uint8_t*>(p) + y * rcas_fp.Footprint.RowPitch + x * 8);
      return std::array<float, 4>{DirectX::PackedVector::XMConvertHalfToFloat(px[0]),
                                  DirectX::PackedVector::XMConvertHalfToFloat(px[1]),
                                  DirectX::PackedVector::XMConvertHalfToFloat(px[2]),
                                  DirectX::PackedVector::XMConvertHalfToFloat(px[3])};
    };
    const auto flat = read_rgba16f(4, 4);
    const auto mid = read_rgba16f(16, 16);
    const auto hdr = read_rgba16f(32, 16);
    const auto dark = read_rgba16f(48, 16);
    rcas_rb->Unmap(0, nullptr);
    Check(std::fabs(flat[0] - 0.25f) < 0.005f && std::fabs(flat[3] - 0.75f) < 0.005f,
          "RCAS must leave flat regions and alpha unchanged");
    Check(std::isfinite(mid[0]) && mid[0] > 0.61f && mid[0] < 1.5f,
          "RCAS must sharpen mid-tone detail without clipping");
    Check(std::isfinite(hdr[0]) && hdr[0] > 2.01f && hdr[0] < 8.0f,
          "RCAS in exposed perceptual HDR mode must sharpen bright speculars safely without NaN/ringing");
    Check(std::isfinite(dark[0]) && dark[0] >= 0.0020f,
          "RCAS must never crush shadowed backlit foliage to black even at strength 1.0");

    // Also verify RCAS directly on DXGI_FORMAT_R11G11B10_FLOAT (Elden Ring's actual TAA target format).
    auto r11_tex = make_tex(DXGI_FORMAT_R11G11B10_FLOAT,
                            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                            D3D12_RESOURCE_STATE_RENDER_TARGET);
    device->CreateRenderTargetView(r11_tex.Get(), nullptr, rcas_r0);
    Check(SUCCEEDED(allocator->Reset()) && SUCCEEDED(list->Reset(allocator.Get(), nullptr)), "reset list for R11 RCAS");
    const float dark_rock[4] = {0.003f, 0.004f, 0.006f, 1.0f};
    list->ClearRenderTargetView(rcas_r0, dark_rock, 0, nullptr);
    const D3D12_RESOURCE_BARRIER r11_uav =
        erdlss::Transition(r11_tex.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    list->ResourceBarrier(1, &r11_uav);
    ID3D12Resource* const r11_sharp =
        rcas.Run(list.Get(), r11_tex.Get(), kW, kH, DXGI_FORMAT_R11G11B10_FLOAT, 0.45f, 24.1f, 2);
    Check(r11_sharp != nullptr, "Rcas::Run must succeed on DXGI_FORMAT_R11G11B10_FLOAT");
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT r11_fp = {};
    UINT64 r11_bytes = 0;
    const D3D12_RESOURCE_DESC r11_desc = r11_sharp->GetDesc();
    device->GetCopyableFootprints(&r11_desc, 0, 1, 0, &r11_fp, nullptr, nullptr, &r11_bytes);
    Microsoft::WRL::ComPtr<ID3D12Resource> r11_rb;
    rbd.Width = r11_bytes;
    Check(SUCCEEDED(device->CreateCommittedResource(&rbhp, D3D12_HEAP_FLAG_NONE, &rbd, D3D12_RESOURCE_STATE_COPY_DEST,
                                                    nullptr, IID_PPV_ARGS(&r11_rb))),
          "r11 readback buffer");
    const D3D12_RESOURCE_BARRIER r11_src =
        erdlss::Transition(r11_sharp, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    list->ResourceBarrier(1, &r11_src);
    D3D12_TEXTURE_COPY_LOCATION r11_sl = {r11_sharp, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {0}};
    D3D12_TEXTURE_COPY_LOCATION r11_dl = {r11_rb.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {r11_fp}};
    list->CopyTextureRegion(&r11_dl, 0, 0, 0, &r11_sl, nullptr);
    Check(SUCCEEDED(list->Close()), "close R11 RCAS list");
    ID3D12CommandList* cl3 = list.Get();
    queue->ExecuteCommandLists(1, &cl3);
    HANDLE ev3 = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    Check(ev3 != nullptr && SUCCEEDED(queue->Signal(fence.Get(), 3)) && SUCCEEDED(fence->SetEventOnCompletion(3, ev3)) &&
              WaitForSingleObject(ev3, 10000) == WAIT_OBJECT_0,
          "wait R11 RCAS");
    CloseHandle(ev3);
    void* p3 = nullptr;
    const D3D12_RANGE range3 = {0, static_cast<SIZE_T>(r11_bytes)};
    Check(SUCCEEDED(r11_rb->Map(0, &range3, &p3)) && p3 != nullptr, "map R11 RCAS readback");
    const uint32_t packed =
        reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(p3) + 16 * r11_fp.Footprint.RowPitch)[16];
    r11_rb->Unmap(0, nullptr);
    auto unpack11 = [](uint32_t bits) -> float {
      const uint32_t e = (bits >> 6) & 0x1Fu, m = bits & 0x3Fu;
      return e == 0 ? std::ldexp(static_cast<float>(m), -20) : std::ldexp(static_cast<float>(64 + m), int(e) - 21);
    };
    const float r_out = unpack11(packed & 0x7FFu);
    const float g_out = unpack11((packed >> 11) & 0x7FFu);
    Check(std::fabs(r_out - 0.003f) < 0.0005f && std::fabs(g_out - 0.004f) < 0.0005f,
          "RCAS on R11G11B10_FLOAT must preserve dark rock values exactly on flat regions");

    // Zero-copy Rcas::RunDirect test: target with ALLOW_UNORDERED_ACCESS must write directly with 0 internal bytes.
    {
      erdlss::Rcas direct_rcas;
      Check(direct_rcas.Init(device.Get(), &ring), "direct_rcas Init");
      auto direct_dst = make_tex(DXGI_FORMAT_R16G16B16A16_FLOAT,
                                 D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                                 D3D12_RESOURCE_STATE_RENDER_TARGET);
      auto no_uav_dst = make_tex(DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                                 D3D12_RESOURCE_STATE_RENDER_TARGET);
      Check(SUCCEEDED(allocator->Reset()) && SUCCEEDED(list->Reset(allocator.Get(), nullptr)), "reset list RunDirect");
      bool wrote_direct = false;
      ID3D12Resource* const d_out = direct_rcas.RunDirect(list.Get(), hdr_tex.Get(), direct_dst.Get(),
                                                          D3D12_RESOURCE_STATE_RENDER_TARGET, kW, kH,
                                                          DXGI_FORMAT_R16G16B16A16_FLOAT, 0.8f, 13.2f, 3, &wrote_direct);
      Check(wrote_direct && d_out == direct_dst.Get() && direct_rcas.last_was_direct() && direct_rcas.bytes() == 0,
            "RunDirect on UAV-capable target must write directly with 0 internal VRAM");
      // Read back direct_dst (left in RENDER_TARGET state by RunDirect) to verify sharpened pixels.
      const D3D12_RESOURCE_BARRIER d_to_src =
          erdlss::Transition(direct_dst.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE);
      list->ResourceBarrier(1, &d_to_src);
      D3D12_TEXTURE_COPY_LOCATION d_sl = {direct_dst.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {0}};
      D3D12_TEXTURE_COPY_LOCATION d_dl = {rcas_rb.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {rcas_fp}};
      list->CopyTextureRegion(&d_dl, 0, 0, 0, &d_sl, nullptr);
      // Also verify graceful fallback when target lacks ALLOW_UNORDERED_ACCESS.
      bool wrote_fallback = true;
      ID3D12Resource* const fb_out = direct_rcas.RunDirect(list.Get(), hdr_tex.Get(), no_uav_dst.Get(),
                                                           D3D12_RESOURCE_STATE_RENDER_TARGET, kW, kH,
                                                           DXGI_FORMAT_R16G16B16A16_FLOAT, 0.8f, 13.2f, 4,
                                                           &wrote_fallback);
      Check(!wrote_fallback && fb_out != nullptr && fb_out != no_uav_dst.Get() && !direct_rcas.last_was_direct() &&
                direct_rcas.bytes() > 0,
            "RunDirect on non-UAV target must seamlessly fall back to internal buffer");
      Check(SUCCEEDED(list->Close()), "close RunDirect list");
      ID3D12CommandList* cl4 = list.Get();
      queue->ExecuteCommandLists(1, &cl4);
      HANDLE ev4 = CreateEventW(nullptr, FALSE, FALSE, nullptr);
      Check(ev4 != nullptr && SUCCEEDED(queue->Signal(fence.Get(), 4)) && SUCCEEDED(fence->SetEventOnCompletion(4, ev4)) &&
                WaitForSingleObject(ev4, 10000) == WAIT_OBJECT_0,
            "wait RunDirect");
      CloseHandle(ev4);
      void* p4 = nullptr;
      Check(SUCCEEDED(rcas_rb->Map(0, &range, &p4)) && p4 != nullptr, "map RunDirect readback");
      const auto* px_mid = reinterpret_cast<const DirectX::PackedVector::HALF*>(
          static_cast<const uint8_t*>(p4) + 16 * rcas_fp.Footprint.RowPitch + 16 * 8);
      const float direct_mid_r = DirectX::PackedVector::XMConvertHalfToFloat(px_mid[0]);
      rcas_rb->Unmap(0, nullptr);
      Check(std::isfinite(direct_mid_r) && direct_mid_r > 0.61f && direct_mid_r < 1.5f,
            "RunDirect must write sharpened HDR pixels straight into the external target");
      direct_rcas.Shutdown();
    }

    rcas.Trim(700, false);
    rcas.Trim(710, false);
    rcas.Shutdown();
  }

  uint64_t debug_errors = 0;
  if (info_queue) {
    const UINT64 n = info_queue->GetNumStoredMessages();
    for (UINT64 i = 0; i < n; ++i) {
      SIZE_T len = 0;
      info_queue->GetMessage(i, nullptr, &len);
      std::vector<uint8_t> buf(len);
      auto* msg = reinterpret_cast<D3D12_MESSAGE*>(buf.data());
      if (SUCCEEDED(info_queue->GetMessage(i, msg, &len)) &&
          (msg->Severity == D3D12_MESSAGE_SEVERITY_CORRUPTION || msg->Severity == D3D12_MESSAGE_SEVERITY_ERROR)) {
        std::fprintf(stderr, "D3D12 ERROR: %s\n", msg->pDescription);
        ++debug_errors;
      }
    }
  }
  Check(debug_errors == 0, "Stretch + ObjectBlur + RCAS + SharedSrvRing must produce zero D3D12 Debug Layer errors");
  blur.Shutdown();
  stretch.Shutdown();
  ring.Shutdown();
  std::printf(
      "stretch+blur+rcas GPU checked: D32S8/D32/R16G16/R11G11B10+ObjectBlur+RCAS(HDR)+SharedSrvRing, debug layer %s\n",
      validated ? "on (0 errors)" : "off");
}

// After a game update: the version-specific lookups (the TAA filter's vtable through the RTTI, the resolution
// scale's code pattern) against an eldenring.exe, mapped as an image without running it.
void CheckGameExe(const std::wstring& path) {
  const HMODULE image = LoadLibraryExW(path.c_str(), nullptr, LOAD_LIBRARY_AS_IMAGE_RESOURCE);
  if (image == nullptr) throw std::runtime_error("the executable could not be mapped as an image");
  // An image-resource handle has its low bits set.
  const auto* const module = reinterpret_cast<const uint8_t*>(reinterpret_cast<uintptr_t>(image) & ~uintptr_t{3});
  const uintptr_t vtable = erdlss::TaaJitter::FindVtable(module);
  erdlss::RenderScale scale;
  const bool pattern = scale.Find(module);
  FreeLibrary(image);
  Check(vtable != 0, "the TAA filter's vtable must be found through the RTTI");
  Check(pattern, "the resolution scale's code pattern must match");
  std::printf("game executable checked: TAA filter vtable at +0x%llX, resolution scale pattern found\n",
              static_cast<unsigned long long>(vtable - reinterpret_cast<uintptr_t>(module)));
}
void CheckTelemetryAndVramGuard() {
  erdlss::FrameTimeTracker ft;
  for (int i = 0; i < 100; ++i) ft.Push(10.0f);  // 100 FPS
  ft.Push(25.0f);                                // 1 slow frame (40 FPS)
  ft.Recompute();
  Check(ft.count == 101, "tracker must record 101 samples");
  Check(ft.avg_fps > 97.0f && ft.avg_fps < 99.5f, "avg FPS should reflect 100x10ms + 1x25ms");
  Check(ft.low1_fps > 55.0f && ft.low1_fps < 58.0f, "1% low of 101 samples averages the slowest 2 frames (17.5 ms)");

  // Wrap-around chronological ordering test (> 120 samples).
  for (int i = 0; i < 50; ++i) ft.Push(5.0f + static_cast<float>(i) * 0.1f);
  float ordered[erdlss::FrameTimeTracker::kHistory] = {};
  const size_t n = ft.CopyOrdered(ordered, erdlss::FrameTimeTracker::kHistory);
  Check(n == erdlss::FrameTimeTracker::kHistory, "wrapped ring buffer must return full history");
  Check(std::fabs(ordered[n - 1] - 9.9f) < 0.01f, "newest sample must sit at the tail of CopyOrdered");
  Check(std::fabs(ordered[n - 50] - 5.0f) < 0.01f, "chronological ordering must match insertion order across wrap");

  // VRAM Guard hysteresis state machine test.
  erdlss::VramGuardState guard;
  Check(guard.Update(true, 95.0f, 92, 1000) == 0 && !guard.paused, "brief VRAM spike must not trip immediately");
  Check(guard.Update(true, 95.0f, 92, 2500) == 0 && !guard.paused, "spike shorter than 2s must not trip");
  Check(guard.Update(true, 95.0f, 92, 3000) == +1 && guard.paused, "sustained >=2s high VRAM must pause water SSR");
  Check(guard.Update(true, 90.0f, 92, 9000) == 0 && guard.paused, "hysteresis band (90% > 86%) must stay paused");
  Check(guard.Update(true, 85.0f, 92, 10000) == 0 && guard.paused, "brief drop below low mark must wait 3s");
  Check(guard.Update(true, 85.0f, 92, 13000) == -1 && !guard.paused, "sustained >=3s low VRAM must resume water SSR");
  Check(guard.Update(true, 95.0f, 92, 20000) == 0 && guard.Update(true, 95.0f, 92, 22000) == +1,
        "VRAM Guard must be able to re-trip");
  Check(guard.Update(false, 95.0f, 92, 23000) == -1 && !guard.paused, "disabling VRAM Guard must resume immediately");

  // SsrWanted must respect g_vram_guard_ssr_paused without mutating config.water_reflections.
  g_config.enabled = true;
  g_config.water_reflections = true;
  g_config.render_scale = 0.71f;
  g_vram_guard_ssr_paused = false;
  Check(SsrWanted(), "SsrWanted should be true when enabled and upscaling");
  g_vram_guard_ssr_paused = true;
  Check(!SsrWanted() && g_config.water_reflections, "VRAM Guard pause must suppress SsrWanted without mutating config");
  g_vram_guard_ssr_paused = false;

  // Auto-DRS hysteresis controller tests.
  erdlss::AutoDrsController drs;
  float s = 0.75f;
  // Within deadband [67..75] for target 70 -> no change.
  s = drs.Update(true, 69.0f, 70.0f, s, 0.58f, 0.80f, 1000);
  Check(std::fabs(s - 0.75f) < 0.001f, "Auto-DRS must hold steady inside deadband");
  // Drop below target - 3 -> steps down by 0.04.
  s = drs.Update(true, 64.0f, 70.0f, s, 0.58f, 0.80f, 1200);
  Check(std::fabs(s - 0.71f) < 0.001f, "Auto-DRS must step down when FPS drops below target");
  // Cooldown prevents immediate second drop within 500 ms.
  const float s_cool = drs.Update(true, 60.0f, 70.0f, s, 0.58f, 0.80f, 1400);
  Check(std::fabs(s_cool - s) < 0.001f, "Auto-DRS must respect drop cooldown");
  // Recovery waits 1500 ms and steps up gently by 0.02.
  Check(std::fabs(drs.Update(true, 80.0f, 70.0f, s, 0.58f, 0.80f, 2200) - s) < 0.001f,
        "Auto-DRS recovery must respect 1.5s raise cooldown");
  s = drs.Update(true, 80.0f, 70.0f, s, 0.58f, 0.80f, 2800);
  Check(std::fabs(s - 0.73f) < 0.001f, "Auto-DRS must step up gently once FPS recovers");
  // Inactive (loading/menu) must leave scale untouched.
  Check(std::fabs(drs.Update(false, 20.0f, 70.0f, s, 0.58f, 0.80f, 5000) - s) < 0.001f,
        "Auto-DRS must not adjust scale while inactive");

  // CPU-bound Auto-DRS guard: at 50 FPS (20 ms frame) with only 10 ms GPU busy (50% GPU), do not drop scale.
  const float s_cpu = drs.Update(true, 50.0f, 70.0f, s, 0.58f, 0.80f, 6000, 10.0f);
  Check(std::fabs(s_cpu - s) < 0.001f && drs.cpu_limited_skip,
        "Auto-DRS must hold render scale when clearly CPU-bound");
  // GPU-bound Auto-DRS: at 50 FPS (20 ms frame) with 18.5 ms GPU busy (92.5% GPU), drop scale.
  const float s_gpu = drs.Update(true, 50.0f, 70.0f, s, 0.58f, 0.80f, 7000, 18.5f);
  Check(s_gpu < s - 0.02f && !drs.cpu_limited_skip,
        "Auto-DRS must drop render scale when GPU-bound below target");

  // 0.1% low, stutter spike detection, and Reset().
  erdlss::FrameTimeTracker st;
  for (int i = 0; i < 30; ++i) st.Push(10.0f);
  st.Recompute();
  Check(st.stutter_count == 0, "steady 10ms frames must have 0 stutters");
  st.Push(42.0f);   // > max(33.3, 2*avg) and < 500ms -> counts as stutter
  st.Push(800.0f);  // loading stall >= 500ms -> ignored as gameplay stutter
  st.Recompute();
  Check(st.stutter_count == 1, "single gameplay spike counted while loading stall ignored");
  Check(st.low01_fps > 0.0f && st.low01_fps <= st.low1_fps + 0.01f, "0.1% low must not exceed 1% low");
  st.Reset();
  Check(st.count == 0 && st.stutter_count == 0 && st.avg_fps == 0.0f, "Reset must clear telemetry");

  // Scale normalization (avoids NGX 0xBAD00010 dead-zone (0.95, 1.0)).
  Check(std::fabs(erdlss::NormalizeRenderScale(0.99f) - 1.00f) < 0.001f, "0.99 snaps to 1.00 DLAA");
  Check(std::fabs(erdlss::NormalizeRenderScale(0.96f) - 1.00f) < 0.001f, "0.96 snaps to 1.00 DLAA");
  Check(std::fabs(erdlss::NormalizeRenderScale(0.955f) - 0.95f) < 0.001f, "0.955 clamps to 0.95 max upscale");
  Check(std::fabs(erdlss::NormalizeRenderScale(0.71f) - 0.71f) < 0.001f, "0.71 passes through unchanged");

  // VRR / G-Sync base FPS cap and bottleneck classifier.
  Check(erdlss::ComputeVrrBaseFpsCap(144, 2) == 69, "144Hz @ 2x FG -> 69 base FPS");
  Check(erdlss::ComputeVrrBaseFpsCap(165, 2) == 79, "165Hz @ 2x FG -> 79 base FPS");
  Check(erdlss::ComputeVrrBaseFpsCap(240, 2) == 113, "240Hz @ 2x FG -> 113 base FPS");
  Check(erdlss::ComputeVrrBaseFpsCap(144, 1) == 139, "144Hz @ 1x -> 139 FPS");
  Check(erdlss::ClassifyBottleneck(16.0f, 15.0f) == 1, "93% GPU busy -> GPU-bound");
  Check(erdlss::ClassifyBottleneck(16.0f, 10.0f) == 2, "62% GPU busy -> CPU-bound");
  Check(erdlss::ClassifyBottleneck(16.0f, 12.8f) == 3, "80% GPU busy -> Balanced");

  // Zero-dependency PNG encoder verification (RGB10A2 -> PNG header/chunks).
  uint32_t pix10[4] = {
      1023u,                   // red
      1023u << 10,             // green
      1023u << 20,             // blue
      1023u | (1023u << 10) | (1023u << 20),  // white
  };
  const fs::path png_tmp = fs::temp_directory_path() / L"erdlss_test_shot.png";
  Check(erdlss::WriteBackBufferPng(png_tmp, 2, 2, 24u, reinterpret_cast<const uint8_t*>(pix10), sizeof(pix10)),
        "WriteBackBufferPng must encode R10G10B10A2_UNORM cleanly");
  std::ifstream pf(png_tmp, std::ios::binary);
  std::vector<uint8_t> pbytes((std::istreambuf_iterator<char>(pf)), std::istreambuf_iterator<char>());
  pf.close();
  std::error_code rm_ec;
  fs::remove(png_tmp, rm_ec);
  Check(pbytes.size() > 50 && pbytes[0] == 137 && pbytes[1] == 'P' && pbytes[2] == 'N' && pbytes[3] == 'G',
        "PNG file must start with valid PNG signature");
  Check(pbytes[12] == 'I' && pbytes[13] == 'H' && pbytes[14] == 'D' && pbytes[15] == 'R',
        "PNG file must contain IHDR chunk");

  // VRAM Guard Tier 2 emergency hysteresis (+3% trip, -4% resume).
  erdlss::VramGuardState t2;
  Check(t2.UpdateTier2(true, 94.0f, 92, 1000) == 0 && !t2.tier2_paused, "94% is below Tier 2 threshold (95%)");
  Check(t2.UpdateTier2(true, 95.5f, 92, 1000) == 0 && !t2.tier2_paused, "Tier 2 must wait 2s before tripping");
  Check(t2.UpdateTier2(true, 95.5f, 92, 3000) == +1 && t2.tier2_paused, "sustained >=95% for 2s must trip Tier 2");
  Check(t2.UpdateTier2(true, 90.0f, 92, 8000) == 0 && t2.tier2_paused, "90% stays in Tier 2 hysteresis (>88%)");
  Check(t2.UpdateTier2(true, 87.5f, 92, 9000) == 0 && t2.tier2_paused, "Tier 2 recovery must wait 3s");
  Check(t2.UpdateTier2(true, 87.5f, 92, 12000) == -1 && !t2.tier2_paused, "sustained <=88% for 3s must recover Tier 2");
  Check(t2.UpdateTier2(true, 96.0f, 92, 15000) == 0 && t2.UpdateTier2(true, 96.0f, 92, 17000) == +1,
        "Tier 2 must re-trip cleanly");
  Check(t2.UpdateTier2(false, 96.0f, 92, 18000) == -1 && !t2.tier2_paused, "disabling Tier 2 recovers immediately");

  // In-game BenchmarkRecorder lifecycle, percentiles, GPU-bound %, and CSV export.
  erdlss::BenchmarkRecorder bench;
  bench.Start(10, 1000, "DLSS 71% FG2x");
  Check(bench.running && std::fabs(bench.RemainingSec(3500) - 7.5f) < 0.01f, "BenchmarkRecorder remaining countdown");
  for (int i = 0; i < 98; ++i)
    Check(!bench.RecordFrame(10.0f, 24.0f, 9.2f, 0.71f, 5400.0f, 2, 1000 + static_cast<uint64_t>(i + 1) * 100),
          "benchmark must stay running before duration elapses");
  Check(!bench.RecordFrame(40.0f, 32.0f, 12.0f, 0.71f, 5800.0f, 2, 10900), "spike frame before end");
  Check(bench.RecordFrame(10.0f, 24.0f, 9.2f, 0.71f, 5500.0f, 2, 11000), "benchmark must finalize at duration");
  Check(!bench.running && bench.last.valid && bench.last.frames == 100, "finalized benchmark frame count");
  Check(bench.last.avg_base_fps > 95.0f && bench.last.avg_base_fps < 98.0f, "benchmark avg base FPS");
  Check(bench.last.avg_disp_fps > 190.0f && bench.last.avg_disp_fps < 200.0f, "benchmark avg displayed FPS (2x FG)");
  Check(bench.last.stutters == 1, "benchmark must count 40ms spike as 1 stutter");
  Check(std::fabs(bench.last.peak_vram_mb - 5800.0f) < 0.1f, "benchmark peak VRAM tracking");
  Check(bench.last.gpu_bound_pct > 95.0f, "99/100 frames at 92% GPU busy -> >95% GPU-bound");
  const std::string csv = bench.FormatCsv();
  Check(csv.find("frame,frame_time_ms,base_fps,disp_fps") == 0 && csv.find("\n100,10.000,") != std::string::npos,
        "FormatCsv must emit valid header and 100 data rows");

  // ComputeRrCameraMatrices sanity check (analytic perspective inverse recovers view rotation & unjittered projection).
  erdlss::FgCamera cam;
  // Column-major row-vector perspective matrix P with non-zero TAA jitter (jx=0.002, jy=-0.001).
  double p_rm[4][4] = {};
  p_rm[0][0] = 1.0;
  p_rm[1][1] = 1.7777778;
  p_rm[2][0] = 0.002;
  p_rm[2][1] = -0.001;
  p_rm[2][2] = -0.0001;
  p_rm[2][3] = 1.0;
  p_rm[3][2] = 0.1;
  // 90-degree Y rotation view matrix V: x' = -z, y' = y, z' = x.
  double v_rm[4][4] = {{0, 0, 1, 0}, {0, 1, 0, 0}, {-1, 0, 0, 0}, {0, 0, 0, 1}};
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 4; ++c) {
      cam.proj[c * 4 + r] = static_cast<float>(p_rm[r][c]);
      double acc = 0.0;
      for (int k = 0; k < 4; ++k) acc += v_rm[r][k] * p_rm[k][c];
      cam.view_proj[c * 4 + r] = static_cast<float>(acc);
    }
  }
  float w2v[16] = {}, v2c[16] = {};
  Check(ComputeRrCameraMatrices(cam, w2v, v2c), "ComputeRrCameraMatrices must succeed for valid jittered FgCamera");
  Check(std::fabs(w2v[2] - 1.0f) < 1e-4f && std::fabs(w2v[5] - 1.0f) < 1e-4f && std::fabs(w2v[8] + 1.0f) < 1e-4f &&
            std::fabs(w2v[15] - 1.0f) < 1e-4f,
        "ComputeRrCameraMatrices must recover exact camera rotation matrix in world_to_view");
  Check(std::fabs(v2c[0] - 1.0f) < 1e-4f && std::fabs(v2c[8]) < 1e-6f && std::fabs(v2c[9]) < 1e-6f,
        "ComputeRrCameraMatrices must output strictly unjittered view_to_clip");
}
}  // namespace

int wmain(int argc, wchar_t** argv) {
  try {
    CheckRrTransitions();
    CheckResourceDestruction();
    CheckScaleTransitions();
    CheckLiveBlur();
    CheckTelemetryAndVramGuard();
    if (argc == 3 && std::wstring_view(argv[1]) == L"--gpu") CheckGpuWrappers(fs::absolute(argv[2]).wstring());
    else if (argc == 2 && std::wstring_view(argv[1]) == L"--water") CheckWaterSsr();
    else if (argc == 2 && std::wstring_view(argv[1]) == L"--stretch") CheckStretchAndBlur();
    else if (argc == 2 && std::wstring_view(argv[1]) == L"--npc") CheckSkinMotion();
    else if (argc == 2 && std::wstring_view(argv[1]) == L"--trees") CheckTreeWind();
    else if (argc == 3 && std::wstring_view(argv[1]) == L"--exe") CheckGameExe(fs::absolute(argv[2]).wstring());
    else if (argc != 1)
      throw std::runtime_error(
          "usage: erdlss_regressions [--gpu <SDK DLL directory> | --water | --stretch | --npc | --trees | --exe <eldenring.exe>]");
    std::printf("PASS: %d regression checks\n", checks);
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL: %s\n", error.what());
    return 1;
  }
}
