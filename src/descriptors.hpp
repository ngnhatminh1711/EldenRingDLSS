// Tracks root signatures (pipeline layouts) and the contents of descriptor heaps, so the resource bound to a
// shader register at a draw can be looked up. Adapted from ReShade's examples/utils/descriptor_tracking
// (Copyright (C) 2021 Patrick Mours, BSD-3-Clause OR MIT), extended to keep the ranges of root signature 1.1
// tables and to resolve registers through a whole layout.
// SPDX-License-Identifier: MIT

#pragma once

#include <reshade.hpp>

#include <concurrent_unordered_map.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace erdlss {

enum class RegisterKind { kConstantBuffer, kShaderResource, kUnorderedAccess, kSampler };

class __declspec(uuid("7d3f0a52-8b1e-4d6a-9c3e-2f5b8e4a1c07")) Descriptors {
 public:
  // Registers the add-on events the tracking needs. Call once from DllMain after register_addon.
  static void RegisterEvents();
  static void UnregisterEvents();

  // Finds the heap slot holding the descriptor bound to `reg` (in register space `space`) for `stage`,
  // given the layout and the descriptor tables bound per root parameter (index = parameter).
  bool Find(reshade::api::device* device, reshade::api::pipeline_layout layout,
            const reshade::api::descriptor_table* tables, size_t table_count, reshade::api::shader_stage stage,
            RegisterKind kind, uint32_t reg, uint32_t space, reshade::api::descriptor_heap* heap,
            uint32_t* offset) const;
  bool Find(reshade::api::device* device, reshade::api::pipeline_layout layout,
            const std::vector<reshade::api::descriptor_table>& tables, reshade::api::shader_stage stage,
            RegisterKind kind, uint32_t reg, uint32_t space, reshade::api::descriptor_heap* heap,
            uint32_t* offset) const {
    return Find(device, layout, tables.data(), tables.size(), stage, kind, reg, space, heap, offset);
  }

  reshade::api::resource_view View(reshade::api::descriptor_heap heap, uint32_t offset) const;
  // A root parameter as tracked: tables keep their ranges; root constants keep one range whose count is the number of
  // 32-bit values; root descriptors keep their single range.
  struct ParamInfo {
    reshade::api::pipeline_layout_param_type type;
    std::vector<reshade::api::descriptor_range> ranges;
  };
  std::vector<ParamInfo> Params(reshade::api::pipeline_layout layout) const;

  // True when root parameters 0-6 are the vertex-stage tables of the game's material layout: b0-3, b4-13, t0-3,
  // t4-19, t20-65, s0-3, s4-15 (what the wind stream-output root signature mirrors).
  bool HasMaterialVertexTables(reshade::api::pipeline_layout layout) const;
  // One line per root parameter: its type and register ranges (for development logs).
  std::string Describe(reshade::api::pipeline_layout layout) const;
  reshade::api::buffer_range Buffer(reshade::api::descriptor_heap heap, uint32_t offset) const;

 private:
  struct Param {
    reshade::api::pipeline_layout_param_type type = reshade::api::pipeline_layout_param_type::push_descriptors;
    std::vector<reshade::api::descriptor_range> ranges;
  };
  struct Descriptor {
    reshade::api::descriptor_type type = reshade::api::descriptor_type::sampler;
    union {
      reshade::api::resource_view view;
      reshade::api::buffer_range buffer;
    };
    Descriptor() : type(reshade::api::descriptor_type::sampler), buffer{} {}
  };
  static_assert(std::is_trivially_copyable_v<Descriptor>);
  static constexpr uint32_t kChunkShift = 10;
  static constexpr uint32_t kChunkSize = 1u << kChunkShift;  // 1024 descriptors (32 KB per demand-paged chunk)
  static constexpr uint32_t kMaxChunks = 4096;               // up to 4,194,304 descriptors per heap

  struct HeapData {
    std::unique_ptr<std::atomic<Descriptor*>[]> chunks;
    uint32_t num_chunks = 0;  // 0 for non-CBV_SRV_UAV heaps (e.g. samplers)
    uint32_t size = 0;
    std::mutex alloc_mutex;
    std::vector<std::unique_ptr<Descriptor[]>> chunk_storage;
  };
  struct HandleHash {
    size_t operator()(uint64_t handle) const { return (handle >> 4) * 11400714819323198485ull; }
  };

  HeapData* GetOrCreateHeap(reshade::api::device* device, reshade::api::descriptor_heap heap);
  const HeapData* FindHeap(reshade::api::descriptor_heap heap) const;
  static Descriptor* GetOrCreateChunk(HeapData* hd, uint32_t chunk_index);
  static const Descriptor* FindChunk(const HeapData* hd, uint32_t chunk_index);

  static void OnInitDevice(reshade::api::device* device);
  static void OnDestroyDevice(reshade::api::device* device);
  static void OnInitPipelineLayout(reshade::api::device* device, uint32_t count,
                                   const reshade::api::pipeline_layout_param* params,
                                   reshade::api::pipeline_layout layout);
  static void OnDestroyPipelineLayout(reshade::api::device* device, reshade::api::pipeline_layout layout);
  static bool OnCopyDescriptorTables(reshade::api::device* device, uint32_t count,
                                     const reshade::api::descriptor_table_copy* copies);
  static bool OnUpdateDescriptorTables(reshade::api::device* device, uint32_t count,
                                       const reshade::api::descriptor_table_update* updates);

  concurrency::concurrent_unordered_map<uint64_t, HeapData*, HandleHash> heaps_;
  std::mutex heaps_mutex_;
  std::vector<std::unique_ptr<HeapData>> heaps_storage_;
  concurrency::concurrent_unordered_map<uint64_t, std::vector<Param>, HandleHash> layouts_;
};

}  // namespace erdlss
