// HDR-safe Robust Contrast Adaptive Sharpening (RCAS) compute shader.
// Runs directly on DLSS's output texture before the copy back to the game's TAA target.
// For linear HDR targets, maps the 5-tap cross through a reversible Reinhard perceptual curve so bright specular
// highlights never ring or clip, then inverts back to exact linear HDR.
// SPDX-License-Identifier: MIT

cbuffer Params : register(b0) {
  uint g_Width;
  uint g_Height;
  float g_Sharpness;  // [0, 1]
  float g_Exposure;   // > 0: linear HDR pre-exposed by 1/g_Exposure; <= 0: display-referred [0, 1]
};

Texture2D<float4> g_Input : register(t0);
RWTexture2D<float4> g_Output : register(u0);

// Maps linear HDR (scaled by the game's tonemapper exposure) into perceptual gamma (~2.0) [0, 1)
// so RCAS operates in the perceptual domain AMD designed it for and never crushes dark foliage.
float3 ToPerceptual(float3 c) {
  c = max(c, 0.0);
  if (g_Exposure > 0.0) {
    const float3 ex = c * g_Exposure;
    return sqrt(ex / (1.0 + ex));
  }
  return saturate(c);
}

float3 FromPerceptual(float3 p) {
  p = clamp(p, 0.0, 0.999);
  if (g_Exposure > 0.0) {
    const float3 t = p * p;
    return (t / (1.0 - t)) / g_Exposure;
  }
  return p;
}

float FastLuma(float3 c) { return 0.25 * c.r + 0.5 * c.g + 0.25 * c.b; }

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  if (id.x >= g_Width || id.y >= g_Height) return;

  const int2 maxCoord = int2(g_Width - 1, g_Height - 1);
  const int2 p = int2(id.xy);

  const float4 srcE = g_Input.Load(int3(p, 0));
  const float3 b = ToPerceptual(g_Input.Load(int3(clamp(p + int2(0, -1), int2(0, 0), maxCoord), 0)).rgb);
  const float3 d = ToPerceptual(g_Input.Load(int3(clamp(p + int2(-1, 0), int2(0, 0), maxCoord), 0)).rgb);
  const float3 e = ToPerceptual(srcE.rgb);
  const float3 f = ToPerceptual(g_Input.Load(int3(clamp(p + int2(1, 0), int2(0, 0), maxCoord), 0)).rgb);
  const float3 h = ToPerceptual(g_Input.Load(int3(clamp(p + int2(0, 1), int2(0, 0), maxCoord), 0)).rgb);

  const float3 mn4 = min(min(b, d), min(f, h));
  const float3 mx4 = max(max(b, d), max(f, h));
  const float3 mn5 = min(mn4, e);
  const float3 mx5 = max(mx4, e);

  // Maximum non-clipping negative filter weight per channel.
  const float3 hitMin = mn5 / max(4.0 * mx4, 1e-5);
  const float3 hitMax = (1.0 - mx5) / max(4.0 * (1.0 - mn4), 1e-5);
  const float3 lobe3 = -min(hitMin, hitMax);
  const float lobe = max(lobe3.r, max(lobe3.g, lobe3.b));

  // AMD FidelityFX RCAS limit (-0.1875) + mild anti-noise damping on high-frequency 1px contrast spikes.
  const float lb = FastLuma(b);
  const float ld = FastLuma(d);
  const float le = FastLuma(e);
  const float lf = FastLuma(f);
  const float lh = FastLuma(h);
  const float lRange = max(max(max(lb, ld), max(lf, lh)), le) - min(min(min(lb, ld), min(lf, lh)), le);
  float nz = abs(0.25 * (lb + ld + lf + lh) - le) / max(lRange, 1e-5);
  nz = -0.5 * saturate(nz) + 1.0;

  const float w = clamp(lobe, -0.1875, 0.0) * saturate(g_Sharpness) * nz;
  float3 outP = (w * (b + d + f + h) + e) / (4.0 * w + 1.0);
  // Prevent dark undershoot halos on backlit foliage/shadows while preserving bright detail crispness.
  outP = max(outP, e * 0.78);

  g_Output[p] = float4(FromPerceptual(outP), srcE.a);
}
