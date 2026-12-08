// SPDX-License-Identifier: MIT

#include "descriptors.hpp"

#include <d3d12.h>

#include <algorithm>
#include <cstring>

using namespace reshade::api;

namespace erdlss {
namespace {

bool Matches(RegisterKind kind, descriptor_type type) {
  switch (kind) {
    case RegisterKind::kConstantBuffer:
      return type == descriptor_type::constant_buffer;
    case RegisterKind::kShaderResource:
      return type == descriptor_type::shader_resource_view || type == descriptor_type::buffer_shader_resource_view ||
             type == descriptor_type::acceleration_structure;
    case RegisterKind::kUnorderedAccess:
      return type == descriptor_type::unordered_access_view || type == descriptor_type::buffer_unordered_access_view;
    case RegisterKind::kSampler:
      return type == descriptor_type::sampler || type == descriptor_type::sampler_with_resource_view;
  }
  return false;
}

}  // namespace

void Descriptors::RegisterEvents() {
  reshade::register_event<reshade::addon_event::init_device>(OnInitDevice);
  reshade::register_event<reshade::addon_event::destroy_device>(OnDestroyDevice);
  reshade::register_event<reshade::addon_event::init_pipeline_layout>(OnInitPipelineLayout);
  reshade::register_event<reshade::addon_event::destroy_pipeline_layout>(OnDestroyPipelineLayout);
  reshade::register_event<reshade::addon_event::copy_descriptor_tables>(OnCopyDescriptorTables);
  reshade::register_event<reshade::addon_event::update_descriptor_tables>(OnUpdateDescriptorTables);
}

void Descriptors::UnregisterEvents() {
  reshade::unregister_event<reshade::addon_event::init_device>(OnInitDevice);
  reshade::unregister_event<reshade::addon_event::destroy_device>(OnDestroyDevice);
  reshade::unregister_event<reshade::addon_event::init_pipeline_layout>(OnInitPipelineLayout);
  reshade::unregister_event<reshade::addon_event::destroy_pipeline_layout>(OnDestroyPipelineLayout);
  reshade::unregister_event<reshade::addon_event::copy_descriptor_tables>(OnCopyDescriptorTables);
  reshade::unregister_event<reshade::addon_event::update_descriptor_tables>(OnUpdateDescriptorTables);
}

bool Descriptors::Find(device* device, pipeline_layout layout, const descriptor_table* tables, size_t table_count,
                       shader_stage stage, RegisterKind kind, uint32_t reg, uint32_t space, descriptor_heap* heap,
                       uint32_t* offset) const {
  const auto it = layouts_.find(layout.handle);
  if (it == layouts_.end()) return false;
  const std::vector<Param>& params = it->second;
  const size_t limit = (std::min)(params.size(), table_count);
  for (size_t index = 0; index < limit; ++index) {
    if (tables[index] == 0) continue;
    const Param& param = params[index];
    if (param.type != pipeline_layout_param_type::descriptor_table &&
        param.type != pipeline_layout_param_type::descriptor_table_with_flags)
      continue;
    for (const descriptor_range& range : param.ranges) {
      if ((range.visibility & stage) == 0 || !Matches(kind, range.type) || range.dx_register_space != space) continue;
      if (reg < range.dx_register_index || (range.count != UINT32_MAX && reg - range.dx_register_index >= range.count))
        continue;
      device->get_descriptor_heap_offset(tables[index], range.binding + (reg - range.dx_register_index), 0, heap,
                                         offset);
      return true;
    }
  }
  return false;
}

const Descriptors::HeapData* Descriptors::FindHeap(descriptor_heap heap) const {
  const auto it = heaps_.find(heap.handle);
  return it != heaps_.end() ? it->second : nullptr;
}

Descriptors::HeapData* Descriptors::GetOrCreateHeap(device* dev, descriptor_heap heap) {
  if (heap.handle == 0) return nullptr;
  if (const auto it = heaps_.find(heap.handle); it != heaps_.end()) return it->second;
  std::lock_guard lock(heaps_mutex_);
  if (const auto it = heaps_.find(heap.handle); it != heaps_.end()) return it->second;
  auto data = std::make_unique<HeapData>();
  if (dev != nullptr && dev->get_api() == device_api::d3d12) {
    auto* const d3d_heap = reinterpret_cast<ID3D12DescriptorHeap*>(heap.handle);
    const D3D12_DESCRIPTOR_HEAP_DESC desc = d3d_heap->GetDesc();
    if (desc.Type == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV && desc.NumDescriptors > 0) {
      const uint32_t chunks =
          (std::min)(kMaxChunks, (desc.NumDescriptors + kChunkSize - 1) >> kChunkShift);
      data->chunks = std::make_unique<std::atomic<Descriptor*>[]>(chunks);
      for (uint32_t c = 0; c < chunks; ++c) data->chunks[c].store(nullptr, std::memory_order_relaxed);
      data->num_chunks = chunks;
      data->size = (std::min)(desc.NumDescriptors, chunks << kChunkShift);
    }
  }
  HeapData* const ptr = data.get();
  heaps_storage_.push_back(std::move(data));
  heaps_.insert({heap.handle, ptr});
  return ptr;
}

Descriptors::Descriptor* Descriptors::GetOrCreateChunk(HeapData* hd, uint32_t chunk_index) {
  if (hd == nullptr || chunk_index >= hd->num_chunks) return nullptr;
  Descriptor* chunk = hd->chunks[chunk_index].load(std::memory_order_acquire);
  if (chunk != nullptr) return chunk;
  std::lock_guard lock(hd->alloc_mutex);
  chunk = hd->chunks[chunk_index].load(std::memory_order_relaxed);
  if (chunk != nullptr) return chunk;
  auto storage = std::make_unique<Descriptor[]>(kChunkSize);
  std::memset(storage.get(), 0, static_cast<size_t>(kChunkSize) * sizeof(Descriptor));
  chunk = storage.get();
  hd->chunk_storage.push_back(std::move(storage));
  hd->chunks[chunk_index].store(chunk, std::memory_order_release);
  return chunk;
}

const Descriptors::Descriptor* Descriptors::FindChunk(const HeapData* hd, uint32_t chunk_index) {
  if (hd == nullptr || chunk_index >= hd->num_chunks) return nullptr;
  return hd->chunks[chunk_index].load(std::memory_order_acquire);
}

resource_view Descriptors::View(descriptor_heap heap, uint32_t offset) const {
  const HeapData* const hd = FindHeap(heap);
  if (hd == nullptr || offset >= hd->size) return {0};
  const Descriptor* const chunk = FindChunk(hd, offset >> kChunkShift);
  if (chunk == nullptr) return {0};
  const Descriptor& d = chunk[offset & (kChunkSize - 1)];
  return Matches(RegisterKind::kShaderResource, d.type) || Matches(RegisterKind::kUnorderedAccess, d.type) ||
                 d.type == descriptor_type::sampler_with_resource_view
             ? d.view
             : resource_view{0};
}

buffer_range Descriptors::Buffer(descriptor_heap heap, uint32_t offset) const {
  const HeapData* const hd = FindHeap(heap);
  if (hd == nullptr || offset >= hd->size) return {};
  const Descriptor* const chunk = FindChunk(hd, offset >> kChunkShift);
  if (chunk == nullptr) return {};
  const Descriptor& d = chunk[offset & (kChunkSize - 1)];
  return d.type == descriptor_type::constant_buffer || d.type == descriptor_type::shader_storage_buffer
             ? d.buffer
             : buffer_range{};
}

std::vector<Descriptors::ParamInfo> Descriptors::Params(pipeline_layout layout) const {
  std::vector<ParamInfo> out;
  const auto it = layouts_.find(layout.handle);
  if (it == layouts_.end()) return out;
  for (const Param& param : it->second) out.push_back({param.type, param.ranges});
  return out;
}

bool Descriptors::HasMaterialVertexTables(pipeline_layout layout) const {
  const auto it = layouts_.find(layout.handle);
  if (it == layouts_.end() || it->second.size() < 7) return false;
  struct Expected {
    descriptor_type type;
    uint32_t first, count;
  };
  static const Expected kExpected[] = {
      {descriptor_type::constant_buffer, 0, 4},       {descriptor_type::constant_buffer, 4, 10},
      {descriptor_type::shader_resource_view, 0, 4},  {descriptor_type::shader_resource_view, 4, 16},
      {descriptor_type::shader_resource_view, 20, 46}, {descriptor_type::sampler, 0, 4},
      {descriptor_type::sampler, 4, 12},
  };
  for (size_t i = 0; i < 7; ++i) {
    const Param& param = it->second[i];
    if ((param.type != pipeline_layout_param_type::descriptor_table &&
         param.type != pipeline_layout_param_type::descriptor_table_with_flags) ||
        param.ranges.size() != 1)
      return false;
    const descriptor_range& r = param.ranges[0];
    const bool view = kExpected[i].type == descriptor_type::shader_resource_view;
    const bool type_ok = view ? Matches(RegisterKind::kShaderResource, r.type) : r.type == kExpected[i].type;
    if (!type_ok || r.dx_register_index != kExpected[i].first || r.count != kExpected[i].count ||
        r.dx_register_space != 0 || r.binding != 0 || (r.visibility & shader_stage::vertex) == 0)
      return false;
  }
  return true;
}

std::string Descriptors::Describe(pipeline_layout layout) const {
  const auto it = layouts_.find(layout.handle);
  if (it == layouts_.end()) return "unknown layout\n";
  static const char* kTypes[] = {"table", "root constants", "root descriptor", "push ranges", "table", "push ranges"};
  static const char* kKinds[] = {"s", "s+view", "t", "u", "t(buf)", "u(buf)", "b", "st", "b(dyn)", "st(dyn)", "as"};
  std::string out;
  for (size_t i = 0; i < it->second.size(); ++i) {
    const Param& param = it->second[i];
    const auto type = static_cast<uint32_t>(param.type);
    out += "  [" + std::to_string(i) + "] " + (type < 6 ? kTypes[type] : "?") + ":";
    for (const descriptor_range& r : param.ranges) {
      if (param.type == pipeline_layout_param_type::push_constants) {
        out += " b" + std::to_string(r.dx_register_index) + " (" + std::to_string(r.count) + " dwords) vis" +
               std::to_string(static_cast<uint32_t>(r.visibility)) + ";";
        continue;
      }
      const auto kind = static_cast<uint32_t>(r.type);
      const std::string last =
          r.count == UINT32_MAX ? "+" : r.count > 1 ? "-" + std::to_string(r.dx_register_index + r.count - 1) : "";
      out += " " + std::string(kind < 11 ? kKinds[kind] : "?") + std::to_string(r.dx_register_index) + last +
             (r.dx_register_space != 0 ? " space" + std::to_string(r.dx_register_space) : "") + " @" +
             std::to_string(r.binding) + " vis" + std::to_string(static_cast<uint32_t>(r.visibility)) + ";";
    }
    out += "\n";
  }
  return out;
}

void Descriptors::OnInitDevice(device* device) { device->create_private_data<Descriptors>(); }

void Descriptors::OnDestroyDevice(device* device) { device->destroy_private_data<Descriptors>(); }

void Descriptors::OnInitPipelineLayout(device* device, uint32_t count, const pipeline_layout_param* params,
                                       pipeline_layout layout) {
  auto* self = device->get_private_data<Descriptors>();
  if (self == nullptr) return;
  std::vector<Param> copy(count);
  for (uint32_t i = 0; i < count; ++i) {
    copy[i].type = params[i].type;
    switch (params[i].type) {
      case pipeline_layout_param_type::descriptor_table:
        copy[i].ranges.assign(params[i].descriptor_table.ranges,
                              params[i].descriptor_table.ranges + params[i].descriptor_table.count);
        break;
      case pipeline_layout_param_type::descriptor_table_with_flags:
        for (uint32_t r = 0; r < params[i].descriptor_table_with_flags.count; ++r)
          copy[i].ranges.push_back(params[i].descriptor_table_with_flags.ranges[r]);  // slices off the flags
        break;
      case pipeline_layout_param_type::push_descriptors:
        copy[i].ranges.push_back(params[i].push_descriptors);
        break;
      case pipeline_layout_param_type::push_constants: {
        const constant_range& c = params[i].push_constants;
        copy[i].ranges.push_back({c.binding, c.dx_register_index, c.dx_register_space, c.count, c.visibility, 1,
                                  descriptor_type::constant_buffer});
        break;
      }
      default:
        break;
    }
  }
  self->layouts_[layout.handle] = std::move(copy);
}

void Descriptors::OnDestroyPipelineLayout(device* device, pipeline_layout layout) {
  auto* self = device->get_private_data<Descriptors>();
  if (self == nullptr) return;
  const auto it = self->layouts_.find(layout.handle);
  if (it != self->layouts_.end()) it->second.clear();  // concurrent_unordered_map cannot erase safely
}

bool Descriptors::OnCopyDescriptorTables(device* device, uint32_t count, const descriptor_table_copy* copies) {
  auto* self = device->get_private_data<Descriptors>();
  if (self == nullptr) return false;
  uint64_t cached_src_handle = 0, cached_dst_handle = 0;
  HeapData *cached_src = nullptr, *cached_dst = nullptr;
  for (uint32_t i = 0; i < count; ++i) {
    const descriptor_table_copy& copy = copies[i];
    if (copy.count == 0) continue;
    descriptor_heap src_heap, dst_heap;
    uint32_t src_offset = 0, dst_offset = 0;
    device->get_descriptor_heap_offset(copy.source_table, copy.source_binding, copy.source_array_offset, &src_heap,
                                       &src_offset);
    device->get_descriptor_heap_offset(copy.dest_table, copy.dest_binding, copy.dest_array_offset, &dst_heap,
                                       &dst_offset);
    if (src_heap.handle != cached_src_handle) {
      cached_src_handle = src_heap.handle;
      cached_src = self->GetOrCreateHeap(device, src_heap);
    }
    if (dst_heap.handle != cached_dst_handle) {
      cached_dst_handle = dst_heap.handle;
      cached_dst = self->GetOrCreateHeap(device, dst_heap);
    }
    if (cached_src == nullptr || cached_dst == nullptr || cached_src->num_chunks == 0 || cached_dst->num_chunks == 0)
      continue;
    if (src_offset >= cached_src->size || dst_offset >= cached_dst->size) continue;
    uint32_t remaining = (std::min)({copy.count, cached_src->size - src_offset, cached_dst->size - dst_offset});
    if (remaining == 0) continue;
    const bool backward = cached_src == cached_dst && dst_offset > src_offset && dst_offset < src_offset + remaining;
    if (!backward) {
      uint32_t s = src_offset, d = dst_offset;
      while (remaining > 0) {
        const uint32_t s_in = s & (kChunkSize - 1);
        const uint32_t d_in = d & (kChunkSize - 1);
        const uint32_t step = (std::min)({remaining, kChunkSize - s_in, kChunkSize - d_in});
        const Descriptor* const src_chunk = FindChunk(cached_src, s >> kChunkShift);
        if (src_chunk == nullptr) {
          if (Descriptor* const dst_chunk = cached_dst->chunks[d >> kChunkShift].load(std::memory_order_acquire))
            std::memset(dst_chunk + d_in, 0, static_cast<size_t>(step) * sizeof(Descriptor));
        } else if (Descriptor* const dst_chunk = GetOrCreateChunk(cached_dst, d >> kChunkShift)) {
          if (src_chunk == dst_chunk)
            std::memmove(dst_chunk + d_in, src_chunk + s_in, static_cast<size_t>(step) * sizeof(Descriptor));
          else
            std::memcpy(dst_chunk + d_in, src_chunk + s_in, static_cast<size_t>(step) * sizeof(Descriptor));
        }
        s += step;
        d += step;
        remaining -= step;
      }
    } else {
      uint32_t s_end = src_offset + remaining, d_end = dst_offset + remaining;
      while (remaining > 0) {
        const uint32_t s_in_end = ((s_end - 1) & (kChunkSize - 1)) + 1;
        const uint32_t d_in_end = ((d_end - 1) & (kChunkSize - 1)) + 1;
        const uint32_t step = (std::min)({remaining, s_in_end, d_in_end});
        const uint32_t s = s_end - step, d = d_end - step;
        const uint32_t s_in = s & (kChunkSize - 1), d_in = d & (kChunkSize - 1);
        const Descriptor* const src_chunk = FindChunk(cached_src, s >> kChunkShift);
        if (src_chunk == nullptr) {
          if (Descriptor* const dst_chunk = cached_dst->chunks[d >> kChunkShift].load(std::memory_order_acquire))
            std::memset(dst_chunk + d_in, 0, static_cast<size_t>(step) * sizeof(Descriptor));
        } else if (Descriptor* const dst_chunk = GetOrCreateChunk(cached_dst, d >> kChunkShift)) {
          std::memmove(dst_chunk + d_in, src_chunk + s_in, static_cast<size_t>(step) * sizeof(Descriptor));
        }
        s_end = s;
        d_end = d;
        remaining -= step;
      }
    }
  }
  return false;
}

bool Descriptors::OnUpdateDescriptorTables(device* device, uint32_t count, const descriptor_table_update* updates) {
  auto* self = device->get_private_data<Descriptors>();
  if (self == nullptr) return false;
  uint64_t cached_handle = 0;
  HeapData* cached_heap = nullptr;
  for (uint32_t i = 0; i < count; ++i) {
    const descriptor_table_update& update = updates[i];
    if (update.count == 0 || update.type == descriptor_type::sampler) continue;
    descriptor_heap heap;
    uint32_t offset = 0;
    device->get_descriptor_heap_offset(update.table, update.binding, update.array_offset, &heap, &offset);
    if (heap.handle != cached_handle) {
      cached_handle = heap.handle;
      cached_heap = self->GetOrCreateHeap(device, heap);
    }
    if (cached_heap == nullptr || cached_heap->num_chunks == 0 || offset >= cached_heap->size) continue;
    uint32_t remaining = (std::min)(update.count, cached_heap->size - offset);
    uint32_t written = 0;
    while (remaining > 0) {
      const uint32_t pos = offset + written;
      const uint32_t in_chunk = pos & (kChunkSize - 1);
      const uint32_t n = (std::min)(remaining, kChunkSize - in_chunk);
      Descriptor* const dst = GetOrCreateChunk(cached_heap, pos >> kChunkShift);
      if (dst == nullptr) break;
      Descriptor* const out = dst + in_chunk;
      switch (update.type) {
        case descriptor_type::sampler_with_resource_view: {
          const auto* const src = static_cast<const sampler_with_resource_view*>(update.descriptors) + written;
          for (uint32_t k = 0; k < n; ++k) {
            out[k].type = update.type;
            out[k].view = src[k].view;
          }
          break;
        }
        case descriptor_type::shader_resource_view:
        case descriptor_type::unordered_access_view:
        case descriptor_type::buffer_shader_resource_view:
        case descriptor_type::buffer_unordered_access_view:
        case descriptor_type::acceleration_structure: {
          const auto* const src = static_cast<const resource_view*>(update.descriptors) + written;
          for (uint32_t k = 0; k < n; ++k) {
            out[k].type = update.type;
            out[k].view = src[k];
          }
          break;
        }
        case descriptor_type::constant_buffer:
        case descriptor_type::shader_storage_buffer: {
          const auto* const src = static_cast<const buffer_range*>(update.descriptors) + written;
          for (uint32_t k = 0; k < n; ++k) {
            out[k].type = update.type;
            out[k].buffer = src[k];
          }
          break;
        }
        default:
          break;
      }
      written += n;
      remaining -= n;
    }
  }
  return false;
}

}  // namespace erdlss
