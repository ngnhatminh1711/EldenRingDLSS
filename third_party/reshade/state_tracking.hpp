/*
 * Copyright (C) 2022 Patrick Mours
 * SPDX-License-Identifier: BSD-3-Clause OR MIT
 */

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

template <typename T, size_t InlineCapacity>
struct small_vec
{
	std::array<T, InlineCapacity> inline_data{};
	size_t count = 0;
	std::vector<T> overflow;

	bool empty() const { return count == 0; }
	size_t size() const { return count; }
	const T *data() const { return overflow.empty() ? inline_data.data() : overflow.data(); }
	T *data() { return overflow.empty() ? inline_data.data() : overflow.data(); }
	const T *begin() const { return data(); }
	const T *end() const { return data() + count; }
	T *begin() { return data(); }
	T *end() { return data() + count; }
	const T &operator[](size_t i) const { return data()[i]; }
	T &operator[](size_t i) { return data()[i]; }

	void clear()
	{
		count = 0;
		overflow.clear();
	}
	void resize(size_t n)
	{
		if (n <= InlineCapacity && overflow.empty())
		{
			for (size_t i = count; i < n; ++i)
				inline_data[i] = T{};
			count = n;
			return;
		}
		if (overflow.empty() && count > 0)
			overflow.assign(inline_data.data(), inline_data.data() + count);
		overflow.resize(n);
		count = n;
	}
	void assign(const T *first, const T *last)
	{
		const size_t n = static_cast<size_t>(last - first);
		if (n <= InlineCapacity)
		{
			overflow.clear();
			std::copy(first, last, inline_data.data());
			count = n;
			return;
		}
		overflow.assign(first, last);
		count = n;
	}
};

template <typename Key, typename Value, size_t Capacity = 4>
struct small_stage_map
{
	using entry_type = std::pair<Key, Value>;
	std::array<entry_type, Capacity> entries{};
	size_t count = 0;

	bool empty() const { return count == 0; }
	size_t size() const { return count; }
	entry_type *begin() { return entries.data(); }
	entry_type *end() { return entries.data() + count; }
	const entry_type *begin() const { return entries.data(); }
	const entry_type *end() const { return entries.data() + count; }

	entry_type *find(Key k)
	{
		for (size_t i = 0; i < count; ++i)
			if (entries[i].first == k)
				return &entries[i];
		return end();
	}
	const entry_type *find(Key k) const
	{
		for (size_t i = 0; i < count; ++i)
			if (entries[i].first == k)
				return &entries[i];
		return end();
	}
	Value &operator[](Key k)
	{
		if (auto *it = find(k); it != end())
			return it->second;
		if (count < Capacity)
		{
			entries[count].first = k;
			return entries[count++].second;
		}
		entries[Capacity - 1].first = k;
		return entries[Capacity - 1].second;
	}
	void clear()
	{
		count = 0;
	}
};

/// <summary>
/// A state block capturing current state of a command list.
/// </summary>
struct state_block
{
	/// <summary>
	/// Binds all state captured by this state block on the specified command list.
	/// </summary>
	/// <param name="cmd_list">Target command list to bind the state on.</param>
	void apply(reshade::api::command_list *cmd_list) const;

	/// <summary>
	/// Removes all state in this state block.
	/// </summary>
	void clear();

	small_vec<reshade::api::resource_view, 8> render_targets;
	reshade::api::resource_view depth_stencil = { 0 };
	small_stage_map<reshade::api::pipeline_stage, reshade::api::pipeline, 8> pipelines;
	reshade::api::primitive_topology primitive_topology = reshade::api::primitive_topology::undefined;
	uint32_t blend_constant = 0;
	uint32_t sample_mask = 0xFFFFFFFF;
	uint32_t front_stencil_reference_value = 0;
	uint32_t back_stencil_reference_value = 0;
	small_vec<reshade::api::viewport, 8> viewports;
	small_vec<reshade::api::rect, 8> scissor_rects;
	small_stage_map<reshade::api::shader_stage, std::pair<reshade::api::pipeline_layout, std::vector<reshade::api::descriptor_table>>, 8> descriptor_tables;
};

/// <summary>
/// An instance of this is automatically created for all command lists and can be queried with <c>cmd_list->get_private_data&lt;state_tracking&gt;()</c> (assuming state tracking was registered via <see cref="state_tracking::register_events"/>).
/// </summary>
class __declspec(uuid("c9abddf0-f9c2-4a7b-af49-89d8d470e207")) state_tracking : public state_block
{
public:
	/// <summary>
	/// Registers all the necessary add-on events for state tracking to work.
	/// </summary>
	static void register_events();
	/// <summary>
	/// Unregisters all the necessary add-on events for state tracking to work.
	/// </summary>
	static void unregister_events();
};
