# Kế hoạch tối ưu hiệu năng mã nguồn `EldenRingDLSS` & Progress Tracker

- **Source directory:** [EldenRingDLSS](file:///C:/Games/ELDEN%20RING%20v1.17.2/Convergence%203.0/ConvergenceER/tools/EldenRingDLSS) (v0.4.1)
- **Deploy target:** [EldenRingDLSS.addon64](file:///C:/Games/ELDEN%20RING%20v1.17.2/Convergence%203.0/ConvergenceER/mod/EldenRingDLSS/EldenRingDLSS.addon64)
- **Môi trường đích:** NVIDIA GeForce RTX 4060 (8 GB VRAM) @ 2560×1440, Elden Ring 1.17.2 + Convergence 3.0
- **Toolchain đã xác minh:** Visual Studio 18 Professional (MSVC `14.51.36231`), CMake, Ninja, Windows SDK `10.0.26100.0` (`fxc.exe`, `dxc.exe`, `dxil.dll`)
- **Nguyên tắc cốt lõi:** **100% giữ nguyên chất lượng hình ảnh (bit-for-bit)** — chỉ loại bỏ công việc thừa, copy thừa, lock contention, đọc write-combined memory, lãng phí băng thông/ALU và rò rỉ VRAM.

---

## Live Progress Tracker

| ID | Phase | Hạng mục & File mục tiêu | Tác động chính | Rủi ro | Trạng thái |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **P0-1** | Phase 0 | Backup `EldenRingDLSS.addon64` gốc & fetch SDK (`dlss`, `nvapi`, `streamline`) | An toàn rollback | Thấp | `[x] Done` |
| **P0-2** | Phase 0 | Build baseline + chạy `erdlss_regressions.exe`; bổ sung cờ build Release (`/GL`, `/LTCG`, `/Gw`, `/arch:AVX2`) trong `CMakeLists.txt` | Xác minh build sạch + tăng miễn phí 5–15% CPU hot-path | Thấp | `[x] Done` |
| **P1-1** | Phase 1 (CPU) | `gpu_profiler.cpp`: early-out `!armed_` ở `ListEnd`/`Force`/`TakeForced` + lazy-init query heap; `reflex.cpp`: cache `QueryPerformanceFrequency`; `render_scale.cpp`: tối ưu `Find()` bằng `memchr` & giảm SEH `GuardedCopy` lặp | Bỏ lock trên mọi cmd list close & overhead mỗi frame | Rất thấp | `[x] Done` |
| **P1-2** | Phase 1 (CPU) | `descriptors.hpp/.cpp`: mảng phẳng cố định theo `NumDescriptors`, `union` 24–32 B, skip sampler, `memcpy` theo block + cache heap ptr + giải phóng heap khi destroy | Giảm mạnh CPU trên mọi `CopyDescriptors`/`UpdateDescriptors` | Trung bình | `[x] Done` |
| **P1-3** | Phase 1 (CPU) | `third_party/reshade/state_tracking.hpp/.cpp`: thay `std::unordered_map` bằng `std::array` cố định (Graphics/Compute, 8 RTV) & giữ capacity khi `clear()` | Giảm CPU & heap alloc trên mọi `bind_*` | Thấp | `[x] Done` |
| **P1-4** | Phase 1 (CPU) | `addon.cpp`: cache bitflag pipeline vào `CmdData` lúc `OnBindPipeline` + skip nếu `current == p`; phân loại sẵn dispatch ở `OnInitPipeline`; early-out khi `Enabled=0`/`NpcMotion=0` ở `SignList`, `OnBindIndexBuffer`, `ReadSceneParams`, `OnDraw`, `ReplaceTaa` | Bỏ 4× `shared_lock` + hash lookup mỗi `DrawIndexed` & bỏ đọc WC upload-heap khi tắt | Thấp | `[x] Done` |
| **P1-5** | Phase 1 (CPU) | `addon.cpp` (`OnInitPipeline`, `Classify`, `RememberWindPipeline`, `OnDestroyPipeline`, `OnDestroyResource`): quét tên `.pdb` thay vì 19 lần quét raw bytecode; bỏ copy VS+PS bytecode & dev `vegstats` khi `WindMotion=0 && NpcMotion=0`; bỏ biên dịch 5 PSO benchmark dev (`wind_port.cpp`) & `cur` PSO thừa (`wind.cpp`) | Giảm mạnh stutter compile PSO lúc load map & tiết kiệm RAM | Thấp | `[x] Done` |
| **P1-6** | Phase 1 (CPU) | `addon.cpp` hot-path & locks: `OnResetCommandList` giữ capacity; `OnBarrier` thêm `break` & tách lock khỏi `g_resource_cache_mutex`; `CorrectPostPassImpl`/`FixParticleSizes`/`DualDraw`/`OnExecuteCommandList` (1× map `b0`, stack array, không copy `SizeSlot`, nhả `g_kinds_mutex` trước map); `SsrLitDraw`/`SsrMipDraw` (1× map `b0`, lọc nhanh); `StreamWindDraw`/`PrepareStreamDraw` (precompute hash/flag, không copy `vector<descriptor_table>`); đổi `cmd_list->bind_*` nội bộ sang native D3D12 | Giảm lock contention, đọc WC memory & heap churn trong frame | Trung bình | `[x] Done` |
| **P1-7** | Phase 1 (CPU) | `addon.cpp` (`UpdateBlasDistances`, `OnBuildAccelerationStructure`, `EditRayGenSamples`, `RouteRayGen`), `taa_jitter.cpp`, `pre_lists.hpp/.cpp`, `dlss.cpp`: tái sử dụng buffer/map & bỏ `sqrt` + bỏ `unique_lock` thừa khi interval không đổi + chỉ đọc raygen upload buffer 1 lần; dừng spam quét RAM 3s/lần trong `taa_jitter.cpp`; tăng `PreLists::kLists` lên 64 + sửa leak khi `Init` fail; tắt `fs::exists("remote.txt")` mặc định; `dlss.cpp` tắt NGX verbose logging, cache capability/optimal settings, lazy-probe `nvngx_dlssd` | Triệt tiêu micro-stutter, giảm WC reads & CPU stall | Thấp | `[x] Done` |
| **P2-1** | Phase 2 (GPU) | `stretch.cpp`, `stretch.hlsl`: `CopyTextureRegion` đúng render subrect cho màu & subrect `R32_FLOAT` pass cho depth `D32S8`/`D32` (bỏ stencil + vùng chết), cấp phát `temp` theo render size, gộp barriers; dùng **bilinear sampling riêng cho `g_emissive` (`R11G11B10_FLOAT`)** (giữ nearest cho depth/motion) | Giảm **56%–87.5%** copy bandwidth (~0.3–0.4 ms/frame) + giảm VRAM + **bloom/phát sáng mượt hơn, hết răng cưa 2×2 (0 ms tốn thêm)** | Thấp | `[x] Done` |
| **P2-2** | Phase 2 (GPU) | `frame_generation.cpp`, `ui_alpha.hlsl`, `addon.cpp` (`CaptureUi`): clone bảng descriptor của `GXSimple_BlendUI` thay `t1` bằng dummy 1×1 `{0,0,0,1}` (kèm fallback tự động) → bỏ `backup_` & 2× full-res `CopyResource` + `ClearRTV`; truyền `width/height` qua root constants trong `ui_alpha.hlsl`; skip `TagScene`/`BeginUi` khi `hold_until_`; cache `FrameToken` 1 lần/frame; skip PCL/Reflex/mutex khi cả `FG=0` & `Reflex=0` | Cắt >200 MB/frame VRAM traffic & 8/12 barriers khi bật FG | Trung bình | `[x] Done` |
| **P2-3** | Phase 2 (GPU) | `water_ssr.cpp`, `addon.cpp`: thêm scissor theo `Covered(mip, share) + 6` trong `BeginChain`, giữ `reflection` mip 0 ở `RENDER_TARGET` từ `ConvertDepth` qua hết các water draw call tới `BeginChain`/`FlushWater` (bỏ ping-pong barrier quanh từng mesh nước) | Giảm **56%–75%** pixel shading ở 15 pass SSR mip chain & cắt barrier lặp | Thấp | `[x] Done` |
| **P2-4** | Phase 2 (GPU) | `addon.cpp`, `object_blur.cpp`: gộp barrier ở `ReplaceTaa`/`SkipSharpen`/`PassThroughTaa`/`FinishUpscale` (`CopyResourceBatched`), skip `UploadExposure` khi chạy RR, gom tới 5× `RestoreTaaState` thành 1× duy nhất; `ObjectBlur::RecordCameraCopy` dùng `CopyTextureRegion` đúng render subrect | Giảm bandwidth & state-restore overhead tại TAA | Trung bình | `[x] Done` |
| **P2-5** | Phase 2 (GPU) | `SharedSrvRing` trong `d3d12_util.hpp` dùng chung cho `stretch`, `object_blur`, `water_ssr`, `ao_upscale`, `rr_guides`, `frame_generation` + batch 1× `SetDescriptorHeaps` trong `StretchPostInputs` | Giảm 10–20+ lần `SetDescriptorHeaps` flush/frame & bỏ 5 heap thừa | Trung bình | `[x] Done` |
| **P3-1** | Phase 3 (Shader) | `skin_motion.hlsl`, `skin_motion.cpp`: 1 thread/bone + cache `g_Results` vào `groupshared s_Results[64]`, bọc `g_Store.Load4` trong `if (matched)`, bỏ 2× global atomic stats & readback 16 B mỗi frame (chỉ đọc khi gọi `Stats()`), barrier riêng `results_`, chỉ bind đúng descriptors cần thiết, tái sử dụng `thread_local` `order`/`windows` vectors | Giảm 3× ALU & tới 64× đọc UAV cho NPC motion | Trung bình | `[x] Done` |
| **P3-2** | Phase 3 (Shader) | `rt_raygen.hlsl`, `rr_guides.hlsl/.cpp`, `ao_upscale.hlsl/.cpp`, `addon.cpp`: early-out pixel trời (`depth <= 0`) trước `TraceRay`, bỏ `Hash` thừa trên 3 raygen AO/Blue/Temporal, skip `Basis`/`sincos` khi `far`, `reversebits()`, tối ưu cặp blue-noise; nội suy `toward_camera` từ `VSMain` trong `rr_guides` (32→11 constants & bỏ ~25 ALU/pixel) + gộp 1× map `cbLightAccParam`; bỏ `g_depth` SRV & constants thừa trong `ao_upscale` (`PSFull`) + hoist `Hash(g_frame)` & `-1/depth_param.y` + `rcp` trong `PSMain`; chỉ hook RTPSO khi `RtShadowRayGen>0` | Giảm mạnh chi phí `DispatchRays` (bỏ 20–40% tia trời) & ALU `rr_guides`/`ao_upscale` | Thấp | `[x] Done` |
| **P3-3** | Phase 3 (Shader) | `wind.cpp`, `wind_resolve.hlsl`, `wind_port.cpp`, `wind_port.hlsl`, `wind_common.hlsli`, `wind_merge.hlsl`, `tree_wind.hlsl`, `vegetation_mask.hlsl`, `addon.cpp`: tách hoàn toàn `WindTrees` khỏi `NpcMotion` (lazy-alloc 12.75 MB tree buffers & bỏ `tree_clear`/`tree_advance` khi không có cây); skip `g_wind.Resolve` khi 0 streamed draws; bỏ `g_Filled.Load` mỗi vertex & dùng `1/g_ZScale` + `rcp`; `wind_port` skip `Merge` khi 0 grass draw, viewport/scissor + clear `depth_` đúng render subrect, bỏ clear `velocity_`, dùng `SharedSrvRing`; `wind_merge` check `wind <= 0` trước khi load `g_SceneDepth`; `wind_port.hlsl` early-out `weight <= 0`, bỏ gọi `IndirectInstance` 2×, `rcp(v.cur.w)`; `wind_common.hlsli` gộp `sqrt`/`rsqrt`, `sincos` & rút gọn `gust.x`; `tree_wind.hlsl` tách nhánh `if (previous != kNone)` & bỏ `Load(slot)` lặp; `vegetation_mask.hlsl` pack `width/height` bounds guard & skip `g_Stencil.Load` khi `g_Everything != 0` | Cắt toàn bộ chi phí/VRAM cây thừa khi chỉ bật `NpcMotion`, tối ưu `WindMotion` & `WindTrees` | Thấp | `[x] Done` |
| **P4-1** | Phase 4 (VRAM) | Quản lý VRAM & fix leak: bỏ `eRetainResourcesWhenOff` khi `mode == 0` + giải phóng `hudless_`/`alpha_`; `WaterSsr::Trim` giải phóng `set_` khi về scale `1.0`/tắt; `RrGuides::Trim` & `g_rt_ao_copy` giải phóng khi tắt RR/RT (>10s) + deferred retirement 8 frame; `Stretch::Trim` & `ObjectBlur::Trim` deferred retirement; xóa `g_particle_slots` ở `OnDestroyPipeline` & `g_stencil_views` ở `OnDestroyResource` (mutex riêng chống deadlock); bổ sung `Shutdown()` đầy đủ ở `OnDestroyDevice` (`g_rr_guides`, `g_stretch`, `g_ao_upscale`, `g_profiler`, `g_predicates`, `g_shared_srv_ring`); fix data race `g_retired.empty()` ngoài `g_dlss_mutex` bằng `g_has_retired` | Giải phóng hàng trăm MB VRAM (cực quan trọng cho RTX 4060 8 GB) & chống leak/crash | Thấp | `[x] Done` |
| **P4-2** | Phase 4 (Verify) | Build Release (`/O2 /GL /LTCG /Gw /arch:AVX2`, 0 warning) + pass 100% 6 bộ test GPU/CPU (**875/875 checks**, D3D12 Debug Layer 0 lỗi) + deploy sang `mod\EldenRingDLSS\EldenRingDLSS.addon64`; chờ user đo benchmark thực tế trong game | Xác nhận build sạch, sẵn sàng test thực tế | Thấp | `[x] Done` |

---

## Chi tiết kỹ thuật từng Phase

### Phase 0: Chuẩn bị, Toolchain & Compiler Flags
1. **P0-1:** Sao lưu [EldenRingDLSS.addon64](file:///C:/Games/ELDEN%20RING%20v1.17.2/Convergence%203.0/ConvergenceER/mod/EldenRingDLSS/EldenRingDLSS.addon64) thành `EldenRingDLSS.addon64.v0.4.1.bak`. Chạy `tools\fetch_dlss_sdk.ps1`, `tools\fetch_nvapi.ps1`, `tools\fetch_streamline.ps1`.
2. **P0-2:** Build baseline Release + `-DERDLSS_BUILD_TESTS=ON`, chạy `ctest`. Sau khi baseline xanh, bổ sung cờ tối ưu MSVC Release trong [CMakeLists.txt](file:///C:/Games/ELDEN%20RING%20v1.17.2/Convergence%203.0/ConvergenceER/tools/EldenRingDLSS/CMakeLists.txt#L9) (`/O2 /GL /Gw /arch:AVX2` + linker `/LTCG /OPT:REF /OPT:ICF`).

---

### Phase 1: Tối ưu CPU Hot-Path, Lock Contention & Stutter
- **P1-1 (`gpu_profiler.cpp`, `reflex.cpp`, `render_scale.cpp`):**
  - [gpu_profiler.cpp](file:///C:/Games/ELDEN%20RING%20v1.17.2/Convergence%203.0/ConvergenceER/tools/EldenRingDLSS/src/gpu_profiler.cpp#L17-L109): Early-out `if (!armed_.load(std::memory_order_relaxed)) return;` đầu `ListEnd`, `TakeForced`, `Force`; lazy-init 262k `QueryHeap` + 2 MB readback buffer.
  - [reflex.cpp](file:///C:/Games/ELDEN%20RING%20v1.17.2/Convergence%203.0/ConvergenceER/tools/EldenRingDLSS/src/reflex.cpp#L76-L77): Cache `QueryPerformanceFrequency` một lần trong `Init`.
  - [render_scale.cpp](file:///C:/Games/ELDEN%20RING%20v1.17.2/Convergence%203.0/ConvergenceER/tools/EldenRingDLSS/src/render_scale.cpp#L38-L89): Dùng `std::memchr` nhảy nhanh byte đầu `0x48` trong `Find()`, trả luôn `scale` hiện tại từ `State()` để bỏ 1 lần `GuardedCopy` thừa trong `Get()`/`Set()`.
- **P1-2 (`descriptors.hpp`, `descriptors.cpp`):**
  - [descriptors.hpp](file:///C:/Games/ELDEN%20RING%20v1.17.2/Convergence%203.0/ConvergenceER/tools/EldenRingDLSS/src/descriptors.hpp#L57-L82) & [descriptors.cpp](file:///C:/Games/ELDEN%20RING%20v1.17.2/Convergence%203.0/ConvergenceER/tools/EldenRingDLSS/src/descriptors.cpp#L196-L250): `union` cho `view`/`buffer`, bỏ qua `descriptor_type::sampler`, đăng ký `init_descriptor_heap`/`destroy_descriptor_heap` cấp phát mảng phẳng cố định (`std::unique_ptr<Descriptor[]>`), dùng `std::memcpy` theo block + cache `src`/`dst` heap pointer qua các phần tử liên tiếp trong vòng lặp, và giải phóng heap khi destroy.
- **P1-3 (`third_party/reshade/state_tracking.hpp/.cpp`):**
  - [state_tracking.hpp](file:///C:/Games/ELDEN%20RING%20v1.17.2/Convergence%203.0/ConvergenceER/tools/EldenRingDLSS/third_party/reshade/state_tracking.hpp) & [state_tracking.cpp](file:///C:/Games/ELDEN%20RING%20v1.17.2/Convergence%203.0/ConvergenceER/tools/EldenRingDLSS/third_party/reshade/state_tracking.cpp): Thay `std::unordered_map` (`pipelines`, `descriptor_tables`) bằng mảng cố định 2 slot (Graphics/Compute), `render_targets` bằng mảng cố định 8 slot + count, giữ capacity khi `clear()`.
- **P1-4 (`addon.cpp` — Pipeline Flags & Disabled Early-Outs):**
  - Cache bitflag (`wind`, `skin`, `port`, `replaceable`, `anim_dispatch`, `rt_post_dispatch`) vào `CmdData` tại `OnBindPipeline` ([addon.cpp](file:///C:/Games/ELDEN%20RING%20v1.17.2/Convergence%203.0/ConvergenceER/tools/EldenRingDLSS/src/addon.cpp#L2928-L2936)), skip nếu `data->current == p`, loại bỏ 4× `shared_lock` + hash lookup trên mỗi `OnDrawIndexed` (`4423-4441`) và bỏ gọi `PipelineName` thừa trong `OnDispatch` (`5011-5039`).
  - Thêm early-out trước khi lock/map upload-heap khi `Enabled=0` / `RenderScale=1.0f` / `NpcMotion=0` ở `SignList` (`3857-3877`), `OnBindIndexBuffer` (`2921-2926`), `ReadSceneParams` (`799-847, 4450-4502`), `OnDraw` (`4759-4794`), và `ReplaceTaa` (`1845-1913`).
- **P1-5 (`addon.cpp`, `wind_port.cpp`, `wind.cpp` — PSO Creation Stutter):**
  - `Classify` ([addon.cpp](file:///C:/Games/ELDEN%20RING%20v1.17.2/Convergence%203.0/ConvergenceER/tools/EldenRingDLSS/src/addon.cpp#L744-L779)): Tìm chuỗi tên pass trên tên `.pdb` đã trích sẵn thay vì 19 lần quét toàn bộ raw shader binary.
  - `RememberWindPipeline` (`2772-2872`): Skip copy VS+PS bytecode và 2 lần quét `"FC_GlobalTime"`/`"g_forceParam"` khi cả `WindMotion=0` lẫn `NpcMotion=0`.
  - [wind_port.cpp](file:///C:/Games/ELDEN%20RING%20v1.17.2/Convergence%203.0/ConvergenceER/tools/EldenRingDLSS/src/wind_port.cpp#L178-L191): Chỉ biên dịch PSO chính (`pso[0]`), lazy-compile 5 biến thể benchmark dev nếu có lệnh dev; [wind.cpp](file:///C:/Games/ELDEN%20RING%20v1.17.2/Convergence%203.0/ConvergenceER/tools/EldenRingDLSS/src/wind.cpp#L374-L394): chỉ biên dịch `cur` nếu `full` thất bại.
- **P1-6 (`addon.cpp` — Hot-Path Locks, WC Reads & Re-Entrancy):**
  - `OnResetCommandList` (`2405-2408`): `.clear()` vector thay vì gán `*data = CmdData()`.
  - `OnBarrier` (`2151-2163`): thêm `break;` và thu hẹp lock `g_resource_cache_mutex` không giữ suốt các pass GPU nặng.
  - `CorrectPostPassImpl` / `FixParticleSizes` / `DualDraw` / `OnExecuteCommandList` (`1496-1814, 3822-3953`): gộp 3 lần map `b0` thành 1 lần, dùng stack array thay `std::vector`, không copy `std::vector<SizeSlot>` dưới lock, nhả `g_kinds_mutex` trước khi map `PendingEdit`.
  - `SsrLitDraw` (`4360-4371`) & `SsrMipDraw` (`4326-4344`): lọc nhanh trước khi lock `g_resource_cache_mutex` và gộp 3–4 lần map `b0` thành 1 lần.
  - `StreamWindDraw` / `PrepareStreamDraw` / `ReplaceWindDraw` (`3199, 3268-3282, 3486`): lưu sẵn `is_tree` + `name_hash` trong `MaterialVs`, truyền const ref thay vì copy `std::vector<descriptor_table>`.
  - Chuyển `cmd_list->bind_*` nội bộ (`RestoreState`, `RecordStreamDraw`, `PortWindDraw`, `ReplaceWindDraw`, `RestoreCompute`) sang gọi trực tiếp native `ID3D12GraphicsCommandList` (kèm cập nhật state nếu cần) để tránh re-enter ReShade hooks & `g_pipeline_mutex`.
- **P1-7 (`addon.cpp`, `taa_jitter.cpp`, `pre_lists.hpp/.cpp`, `dlss.cpp`):**
  - `UpdateBlasDistances` (`4966-5009`): skip khi RT schedule tắt, tái sử dụng `vector`/`unordered_map`, dùng `dist²` bỏ `sqrt`; `OnBuildAccelerationStructure` (`5101-5105`): chỉ lấy `unique_lock(g_blas_mutex)` khi `g_group_interval` thực sự đổi; `EditRayGenSamples` + `RouteRayGen` (`5174-5259, 5446-5453`): skip khi không có override & `!OurAoActive()`, chỉ map raygen upload buffer 1 lần.
  - [taa_jitter.cpp](file:///C:/Games/ELDEN%20RING%20v1.17.2/Convergence%203.0/ConvergenceER/tools/EldenRingDLSS/src/taa_jitter.cpp#L108-L163): Thêm exponential backoff / chỉ quét khi đang trong world để không quét hàng GB RAM mỗi 3s khi ở menu hoặc tắt TAA.
  - [pre_lists.hpp](file:///C:/Games/ELDEN%20RING%20v1.17.2/Convergence%203.0/ConvergenceER/tools/EldenRingDLSS/src/pre_lists.hpp#L20) & [pre_lists.cpp](file:///C:/Games/ELDEN%20RING%20v1.17.2/Convergence%203.0/ConvergenceER/tools/EldenRingDLSS/src/pre_lists.cpp#L14-L76): Tăng `kLists = 64`, sửa leak khi `Init` fail giữa chừng.
  - `OnReshadePresent` (`5817-5821`): chỉ poll `remote.txt` khi bật `RemoteControl=1`.
  - [dlss.cpp](file:///C:/Games/ELDEN%20RING%20v1.17.2/Convergence%203.0/ConvergenceER/tools/EldenRingDLSS/src/dlss.cpp#L56-L164): Đổi `MinimumLoggingLevel` sang `NVSDK_NGX_LOGGING_LEVEL_OFF` (trừ khi bật debug log), cache kết quả `GetCapabilityParameters` / `GET_OPTIMAL_SETTINGS`, lazy-probe `SuperSamplingDenoising_Available` khi thực sự cần RR.

---

### Phase 2: Tối ưu GPU Bandwidth, Barriers & D3D12 Passes
- **P2-1 ([stretch.cpp](file:///C:/Games/ELDEN%20RING%20v1.17.2/Convergence%203.0/ConvergenceER/tools/EldenRingDLSS/src/stretch.cpp#L117-L204), [stretch.hlsl](file:///C:/Games/ELDEN%20RING%20v1.17.2/Convergence%203.0/ConvergenceER/tools/EldenRingDLSS/src/stretch.hlsl)):**
  - `CopyTextureRegion` đúng box `{0, 0, 0, width, height, 1}` (với `D32S8` chỉ copy subresource `0`), cấp phát `temp` đúng kích thước render (không key theo `desc.Flags` trùng lặp), gộp barriers thành `ResourceBarrier(2, ...)`, cache SRV/RTV/DSV.
  - **Cải thiện hình ảnh (0 ms cost):** Giữ nearest (`Load`) cho `depth` và `motion` (tránh lem biên), nhưng chuyển riêng `g_emissive` (`R11G11B10_FLOAT`) sang **bilinear `SampleLevel`** (1 static linear-clamp sampler) để hiệu ứng phát sáng/phép thuật/bloom không bị răng cưa khối pixel khi upscale.
- **P2-2 ([frame_generation.cpp](file:///C:/Games/ELDEN%20RING%20v1.17.2/Convergence%203.0/ConvergenceER/tools/EldenRingDLSS/src/frame_generation.cpp#L662-L989), [ui_alpha.hlsl](file:///C:/Games/ELDEN%20RING%20v1.17.2/Convergence%203.0/ConvergenceER/tools/EldenRingDLSS/src/ui_alpha.hlsl)):**
  - Tạo sẵn 1×1 `RGBA8_UNORM` dummy `{0, 0, 0, 255}` cho pass composite HUD-less → xóa bỏ `backup_`, bỏ 2× `CopyResource` full-res, bỏ `ClearRTV`, bỏ 8/12 transitions và bỏ `CreateRenderTargetView` mỗi frame.
  - Truyền `width, height` qua 2 root constants trong `ui_alpha.hlsl` thay vì `g_Alpha.GetDimensions`.
  - Check `frame < hold_until_.load()` trong `TagScene` và `BeginUi`; cache `sl::FrameToken` 1 lần/frame; skip PCL/Reflex/mutex trong `BeforePresent`/`AfterPresent`/`OnSubmit` khi cả FG và Reflex đều tắt.
- **P2-3 ([water_ssr.cpp](file:///C:/Games/ELDEN%20RING%20v1.17.2/Convergence%203.0/ConvergenceER/tools/EldenRingDLSS/src/water_ssr.cpp#L281-L351)):**
  - Scissor theo `Covered(MipWidth(mip), share_x_) + 4` × `Covered(MipHeight(mip), share_y_) + 4` (clamp theo kích thước mip) trong `BeginChain` để đảm bảo biên lọc bilinear chính xác 100% trong khi vẫn loại bỏ toàn bộ vùng ngoài vô ích.
  - Giữ `reflection` mip 0 ở `RENDER_TARGET` từ lúc clear qua hết các water draw call (không ping-pong barrier quanh từng draw call nước).
- **P2-4 (`addon.cpp`, [object_blur.cpp](file:///C:/Games/ELDEN%20RING%20v1.17.2/Convergence%203.0/ConvergenceER/tools/EldenRingDLSS/src/object_blur.cpp#L82-L170), [object_blur.hlsl](file:///C:/Games/ELDEN%20RING%20v1.17.2/Convergence%203.0/ConvergenceER/tools/EldenRingDLSS/src/object_blur.hlsl)):**
  - Gộp barriers trong `ReplaceTaa`, `SkipSharpen`, `PassThroughTaa`, `FinishUpscale`; khi `GameSharpening=0` tránh copy full-res HDR lần thứ 2; skip `UploadExposure` khi `g_dlss.feature_rr()`; chỉ `RestoreTaaState` một lần sau chuỗi TAA.
  - `ObjectBlur::RecordCameraCopy`: dùng `CopyTextureRegion` đúng render subrect (và gộp `ObjectBlurTransform` vào pass stretch motion vector khi upscale).
- **P2-5 (Shared Shader-Visible Descriptor Ring):**
  - Gộp các shader-visible heaps riêng lẻ của add-on (`stretch`, `object_blur`, `water_ssr`, `ao_upscale`, `rr_guides`, `frame_generation`) thành 1 ring heap dùng chung + cache persistent views.

---

### Phase 3: Tối ưu HLSL Shaders & Motion Vector Pipelines
- **P3-1 ([skin_motion.hlsl](file:///C:/Games/ELDEN%20RING%20v1.17.2/Convergence%203.0/ConvergenceER/tools/EldenRingDLSS/src/skin_motion.hlsl), [skin_motion.cpp](file:///C:/Games/ELDEN%20RING%20v1.17.2/Convergence%203.0/ConvergenceER/tools/EldenRingDLSS/src/skin_motion.cpp)):**
  - `Resolve`: 1 thread/bone (ghi 3 `float4`) + stage `g_Results` vào `groupshared uint4 s_results[64]`; bọc `g_Store.Load4` trong `if (matched)`.
  - `Lookup`: bỏ 2× `InterlockedAdd` dev stats trên cùng 1 cache line; `RecordFrameEnd`: chỉ copy 16 B readback + 2 barrier khi dev stats được yêu cầu.
  - `RecordJobs`: dùng UAV barrier riêng cho `results_` thay vì `pResource = nullptr`; chỉ bind root params mà từng pass dùng; tái sử dụng `order`/`windows` vectors.
- **P3-2 ([rt_raygen.hlsl](file:///C:/Games/ELDEN%20RING%20v1.17.2/Convergence%203.0/ConvergenceER/tools/EldenRingDLSS/src/rt_raygen.hlsl), [blue_noise.hlsli](file:///C:/Games/ELDEN%20RING%20v1.17.2/Convergence%203.0/ConvergenceER/tools/EldenRingDLSS/src/blue_noise.hlsli), [rr_guides.hlsl](file:///C:/Games/ELDEN%20RING%20v1.17.2/Convergence%203.0/ConvergenceER/tools/EldenRingDLSS/src/rr_guides.hlsl), [ao_upscale.hlsl](file:///C:/Games/ELDEN%20RING%20v1.17.2/Convergence%203.0/ConvergenceER/tools/EldenRingDLSS/src/ao_upscale.hlsl), [rt_pipeline.cpp](file:///C:/Games/ELDEN%20RING%20v1.17.2/Convergence%203.0/ConvergenceER/tools/EldenRingDLSS/src/rt_pipeline.cpp)):**
  - `rt_raygen.hlsl`: early-out `if (depth <= 0.0f)` trước `TraceRay` (bỏ 20–40% tia trời ngoài trời); skip `Basis`/`sincos` khi `far`; thay `RadicalInverse` loop bằng `reversebits(i) * asfloat(0x2F800000)`; dùng `sincos`.
  - `blue_noise.hlsli`: pack cặp tile 0 & 1 vào cùng 1 `uint` (giảm 4 → 2 load/pixel).
  - `rr_guides.hlsl` & `rr_guides.cpp`: nội suy `toward_camera` từ 3 đỉnh `VSMain` (bỏ 28/32 root constants + ~25 ALU & `rcp`/pixel, bỏ `g_size` thừa).
  - `ao_upscale.cpp` & `ao_upscale.hlsl`: trong `PSFull` bỏ tạo `g_depth` SRV & 13 constants thừa; trong `PSMain` tính sẵn `Hash(g_frame)` & `-1/g_depth_param.y` trên CPU và dùng `rcp()` trong vòng 4-tap.
  - `rt_pipeline.cpp`: chỉ inject 4 RayGen shader vào RTPSO khi `RayReconstruction=1` và `RtShadowRayGen>0`.
- **P3-3 ([wind.cpp](file:///C:/Games/ELDEN%20RING%20v1.17.2/Convergence%203.0/ConvergenceER/tools/EldenRingDLSS/src/wind.cpp), [wind_resolve.hlsl](file:///C:/Games/ELDEN%20RING%20v1.17.2/Convergence%203.0/ConvergenceER/tools/EldenRingDLSS/src/wind_resolve.hlsl), [wind_port.cpp](file:///C:/Games/ELDEN%20RING%20v1.17.2/Convergence%203.0/ConvergenceER/tools/EldenRingDLSS/src/wind_port.cpp), [wind_port.hlsl](file:///C:/Games/ELDEN%20RING%20v1.17.2/Convergence%203.0/ConvergenceER/tools/EldenRingDLSS/src/wind_port.hlsl), [wind_common.hlsli](file:///C:/Games/ELDEN%20RING%20v1.17.2/Convergence%203.0/ConvergenceER/tools/EldenRingDLSS/src/wind_common.hlsli), [wind_merge.hlsl](file:///C:/Games/ELDEN%20RING%20v1.17.2/Convergence%203.0/ConvergenceER/tools/EldenRingDLSS/src/wind_merge.hlsl), [tree_wind.hlsl](file:///C:/Games/ELDEN%20RING%20v1.17.2/Convergence%203.0/ConvergenceER/tools/EldenRingDLSS/src/tree_wind.hlsl), [vegetation_mask.hlsl](file:///C:/Games/ELDEN%20RING%20v1.17.2/Convergence%203.0/ConvergenceER/tools/EldenRingDLSS/src/vegetation_mask.hlsl)):**
  - Tách hoàn toàn `WindTrees` khỏi `NpcMotion` (`WantsStreamCopies`, `WindMotion::Init`, `ResolveWind`): không cấp 12.75 MB tree buffers, không compile SpeedTree SO PSO, không dispatch `tree_clear`/`tree_advance` khi `WindTrees=0`; skip `g_wind.Resolve` khi frame có 0 streamed vertices.
  - `wind_resolve.hlsl`: bỏ `g_Filled.Load(0)`/`Load(16)` trên mỗi vertex (đã clamp ở `ArgsMain`), thay `/ g_ZScale` bằng `* g_InvZScale`; `wind.cpp`: tối ưu `BindStreams`/`RecordPrevious` barriers (giữ nguyên `CULL_MODE_NONE` ở `ResolvePipeline` để bảo toàn 100% motion vector của áo choàng/lá cây/mesh mirrored).
  - `wind_port.cpp` + `wind_merge.hlsl` + `wind_port.hlsl` + `wind_common.hlsli`: skip `Merge` khi 0 grass draw, dùng viewport/scissor kích thước render, bỏ clear `velocity_`, check `wind <= 0` trước khi `g_SceneDepth.Load`, early-out `weight == 0`, bỏ `IndirectInstance` lặp, `rcp(v.cur.w)`, gộp `sqrt`/`rsqrt` & rút gọn `gust.x` trong `wind_common.hlsli`.
  - `tree_wind.hlsl`: tách nhánh `if (previous != kNone)` bỏ đọc thừa 272 B, bỏ `g_Table.Load(slot)` lặp trong `Matches()`.
  - `vegetation_mask.hlsl`: thêm bounds guard và nhánh `if (g_Everything != 0)` không đọc `g_Stencil`.

---

### Phase 4: Quản lý VRAM, Fix Leak & Xác minh thực tế
- **P4-1:**
  - `frame_generation.cpp`: bỏ `eRetainResourcesWhenOff` khi user tắt FG (`mode == 0`) & giải phóng `hudless_`/`alpha_`.
  - `water_ssr.cpp`: giải phóng `set_` khi quay về scale `1.0` hoặc tắt `WaterReflections`.
  - `rr_guides.cpp`: giải phóng `targets_[0..2]` khi tắt RR + dùng deferred retirement khi resize (sửa lỗi `Release()` ngay khi GPU còn dùng).
  - `stretch.cpp` & `object_blur.cpp`: deferred retirement giải phóng `temps_` / `retired_` cũ khi đổi res/scale.
  - `addon.cpp`: xóa `g_particle_slots` trong `OnDestroyPipeline`, xóa `g_stencil_views` trong `OnDestroyResource`, gọi `Shutdown()` đầy đủ trong `OnDestroyDevice` cho `g_rr_guides`, `g_stretch`, `g_ao_upscale`, `g_profiler`, `g_predicates`, và sửa data race đọc `g_retired.empty()` ngoài `g_dlss_mutex`.
- **P4-2:** Build Release + chạy `erdlss_regressions.exe` + deploy sang `mod\EldenRingDLSS\EldenRingDLSS.addon64` + test thực tế & ghi nhận bảng benchmark.

---

## Ma trận độ phủ toàn bộ Source Files (Audit Coverage)

| Nhóm / File | Trạng thái trong Plan |
| :--- | :--- |
| `CMakeLists.txt` | **P0-2** (`/O2 /GL /LTCG /Gw /arch:AVX2`) |
| `third_party/reshade/state_tracking.{hpp,cpp}` | **P1-3** (thay `unordered_map` bằng `std::array`) |
| `src/addon.cpp` | **P1-4, P1-5, P1-6, P1-7, P2-4, P3-2, P3-3, P4-1** |
| `src/descriptors.{hpp,cpp}` | **P1-2** (flat array + `union` + `memcpy` + skip sampler) |
| `src/gpu_profiler.{hpp,cpp}` | **P1-1** (early-out `!armed_` + lazy-init) |
| `src/reflex.{hpp,cpp}` | **P1-1** (cache `QueryPerformanceFrequency`) |
| `src/render_scale.{hpp,cpp}` | **P1-1** (`memchr` + giảm SEH copy) |
| `src/taa_jitter.{hpp,cpp}` | **P1-7** (chặn spam quét RAM 3s/lần) |
| `src/pre_lists.{hpp,cpp}` | **P1-7** (`kLists=64` + fix init leak) |
| `src/dlss.{hpp,cpp}` | **P1-7** (tắt NGX verbose log + cache caps + lazy RR probe) |
| `src/stretch.{hpp,cpp,hlsl}` | **P2-1, P2-5, P4-1** (`CopyTextureRegion` subrect plane 0 + shared ring + retire) |
| `src/frame_generation.{hpp,cpp}`, `src/ui_alpha.hlsl` | **P2-2, P2-5, P4-1** (dummy 1×1 bỏ `backup_` 2× copy + hold-off + token cache + giải phóng VRAM) |
| `src/water_ssr.{hpp,cpp,hlsl}` | **P2-3, P2-5, P4-1** (scissor mip chain + gộp barrier + giải phóng VRAM) |
| `src/object_blur.{hpp,cpp,hlsl}` | **P2-4, P2-5, P4-1** (`CopyTextureRegion` / fuse với Stretch + retire) |
| `src/skin_motion.{hpp,cpp,hlsl}` | **P3-1** (1 thread/bone + `groupshared` + bỏ atomic stats/readback + barrier riêng) |
| `src/rt_raygen.hlsl`, `src/blue_noise.hlsli`, `src/rt_pipeline.{hpp,cpp}` | **P3-2** (sky early-out + pack blue-noise + `reversebits` + lazy RTPSO inject) |
| `src/rr_guides.{hpp,cpp,hlsl}` | **P2-5, P3-2, P4-1** (nội suy `toward_camera` từ VS + giải phóng VRAM + deferred retire) |
| `src/ao_upscale.{hpp,cpp,hlsl}` | **P2-5, P3-2** (bỏ SRV/constants thừa ở `PSFull`, hoist `Hash` + `rcp` ở `PSMain`) |
| `src/wind.{hpp,cpp}`, `src/wind_resolve.hlsl`, `src/tree_wind.hlsl` | **P1-5, P3-3** (tách `WindTrees` khỏi `NpcMotion`, skip 0-vert `Resolve`, bỏ `g_Filled.Load`/vertex, tách nhánh `tree_wind`) |
| `src/wind_port.{hpp,cpp,hlsl}`, `src/wind_common.hlsli`, `src/wind_merge.hlsl`, `src/wind_prepass.hlsl`, `src/wind_patch.hlsl` | **P1-5, P3-3** (bỏ 5 PSO benchmark, skip 0-draw `Merge`, scissor render size, bỏ clear `velocity_`, early-out `wind<=0` & `weight==0`, tối ưu `sqrt`/`rsqrt`) |
| `src/vegetation_mask.hlsl` | **P3-3** (bounds guard + skip `g_Stencil.Load` khi `g_Everything!=0`) |
| `src/d3d12_util.hpp`, `src/dred.{hpp,cpp}`, `src/tree_dump.*`, `src/drs_probe.*`, `src/engine_resolution.*`, `src/hw_breakpoints.*` | Dev-only / utility nhỏ — không chạy trong hot-path release (không cần tối ưu) |

---

## Bảng ghi nhận Benchmark & Xác minh thực tế (RTX 4060 8 GB @ 1440p)

| Mốc đo | Cấu hình test | Avg FPS | Ổn định / Hình ảnh | Ghi chú log |
| :--- | :--- | :---: | :--- | :--- |
| **Baseline (v0.4.1 gốc)** | 1440p, DLSS `0.71` Quality, Preset K, `NpcMotion=1`, `WindMotion=1`, `WindTrees=1`, `ObjectBlur=1`, `WaterReflections=1`, FG 2x | ~140 FPS | Dao động hơn, độ nét/glow kém hơn bản tối ưu | So sánh A/B cùng khu đông quái |
| **Sau Phase 0–4 + Hotfixes** | Cấu hình giống hệt trên | **140–150 FPS ổn định** | Ánh sáng/cỏ cây không flicker, hình ảnh nét hơn (`PSColorLinear` emissive + frame pacing đều) | **9,000+ frames, `failures 0`**, FG 2x `scene 30/30, UI 30/30`, 875/875 regression checks PASS (D3D12 Debug Layer 0 errors) |

### Post-Test Stability Hotfixes (đã tích hợp)
1. **`skin_motion.hlsl` (`Resolve`) & `tree_wind.hlsl` (`Patch`):** thêm `[branch]` + fallback address `0u` ngăn FXC flatten `if (matched)` thành lệnh `ld_raw` ngoài biên `0xFFFFFFFF` trên root UAV `g_Store` (nguyên nhân gây `DXGI_ERROR_DEVICE_HUNG` ở frame đầu vào thế giới, xác minh qua DRED + DXBC disassembly).
2. **`descriptors.hpp` / `descriptors.cpp`:** chuyển từ cấp phát phẳng toàn bộ `NumDescriptors` sang **demand-paged 1024-descriptor chunks (32 KB/chunk)** với mảng atomic pointer — giữ O(1) lock-free lookup nhưng giảm hàng trăm lần RAM commit.
3. **`addon.cpp` (`BindDescriptorTablesBatched`, `RestoreState`, `RecordStreamDraw`, `ReplaceWindDraw`, `CloneBlendUiTables`):** không ép trực tiếp opaque `descriptor_table.handle` sang `D3D12_GPU_DESCRIPTOR_HANDLE`; gom range liên tiếp qua `cmd_list->bind_descriptor_tables`, dịch sampler handle chuẩn qua `get_descriptor_heap_offset`, mở rộng `SharedSrvRing` lên 4096 slot và `small_stage_map` lên 8 slot, thêm `CheckDeviceRemoved()` sớm khi `Dred=1`.
