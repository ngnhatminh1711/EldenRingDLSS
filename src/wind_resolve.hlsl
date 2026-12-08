// Writes motion vectors for wind-animated vegetation into the TAA's motion texture. The vertices come from the game's
// own vertex shaders, streamed out twice per draw: once with the previous frame's camera and wind time (g_Prev) and
// once with the current ones (g_Cur, from the game's draw itself), in the same order. Fragments only write where
// their depth matches the scene depth, i.e. where this vegetation is what the camera actually sees (alpha-tested
// holes keep the motion behind them). The hardware depth test (reverse-Z, greater-equal against the scene depth,
// with positions pulled forward by g_ZScale) drops occluded fragments before the pixel shader.
// SPDX-License-Identifier: MIT

StructuredBuffer<float4> g_Prev : register(t0);
StructuredBuffer<float4> g_Cur : register(t1);
ByteAddressBuffer g_Filled : register(t2);  // bytes streamed out: previous at 0, current at 16
Texture2D<float> g_Depth : register(t3);

cbuffer Params : register(b0) {
  float2 g_Scale;           // NDC delta to the game's encoding: (0.5 * width / height, -0.5) * FC_VelocityEncodeParam.x
  float g_Bias;             // FC_VelocityEncodeParam.y
  float g_DepthTolerance;   // relative
  uint g_Capacity;          // ArgsMain: vertices per stream buffer; PSMain: asfloat(g_Capacity) = 1 / g_ZScale
  float g_ZScale;           // 1 + g_DepthTolerance
};

struct Vertex {
  float4 position : SV_Position;
  float4 prev : TEXCOORD0;
  float4 cur : TEXCOORD1;
};

Vertex VSMain(uint id : SV_VertexID) {
  Vertex v;
  // ArgsMain already clamped VertexCountPerInstance to min(filled0, filled1) / 16 <= g_Capacity.
  v.prev = g_Prev[id];
  v.cur = g_Cur[id];
  v.position = v.cur;
  v.position.z *= g_ZScale;
  return v;
}

// Draw arguments for the resolve: the vertices both streams hold (whole triangles), at most the capacity, so the
// draw does not run the vertex shader over the whole buffer.
RWByteAddressBuffer g_Args : register(u0);

[numthreads(1, 1, 1)]
void ArgsMain() {
  const uint count = min(min(g_Filled.Load(0), g_Filled.Load(16)) / 16, g_Capacity) / 3 * 3;
  g_Args.Store4(0, uint4(count, 1, 0, 0));
}

float2 PSMain(Vertex v) : SV_Target {
  const float scene = g_Depth.Load(int3(v.position.xy, 0));
  if (abs(scene - v.position.z * asfloat(g_Capacity)) > g_DepthTolerance * max(scene, 1e-7)) discard;
  const float2 delta = v.cur.xy * rcp(v.cur.w) - v.prev.xy * rcp(v.prev.w);
  return delta * g_Scale + g_Bias;
}
