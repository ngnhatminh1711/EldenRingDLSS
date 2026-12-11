// Zero-dependency standard PNG writer for back-buffer screenshot capture (SDR RGBA8/BGRA8/RGB10A2 and scRGB FP16).
// Uses uncompressed stored DEFLATE blocks inside a standard zlib stream so it requires no COM/WIC initialization or
// external libraries and works identically on Windows and Wine/Proton.
// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>

namespace erdlss {

namespace png_detail {

inline uint32_t Crc32(const uint8_t* data, size_t len) {
  static uint32_t table[256] = {};
  static bool init = false;
  if (!init) {
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t c = i;
      for (int k = 0; k < 8; ++k) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
      table[i] = c;
    }
    init = true;
  }
  uint32_t c = 0xFFFFFFFFu;
  for (size_t i = 0; i < len; ++i) c = table[(c ^ data[i]) & 0xFFu] ^ (c >> 8);
  return c ^ 0xFFFFFFFFu;
}

inline void PutBe32(std::vector<uint8_t>& out, uint32_t v) {
  out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
  out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
  out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
  out.push_back(static_cast<uint8_t>(v & 0xFFu));
}

inline void AppendChunk(std::vector<uint8_t>& out, const char type[4], const uint8_t* data, size_t len) {
  PutBe32(out, static_cast<uint32_t>(len));
  const size_t type_pos = out.size();
  out.insert(out.end(), type, type + 4);
  if (len > 0) out.insert(out.end(), data, data + len);
  const uint32_t crc = Crc32(out.data() + type_pos, 4 + len);
  PutBe32(out, crc);
}

inline float HalfToFloat(uint16_t h) {
  const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x3FFu;
  uint32_t bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      float f = static_cast<float>(mant) / 1024.0f * (1.0f / 16384.0f);
      return sign ? -f : f;
    }
  } else if (exp == 31) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

inline uint8_t LinearToSrgbByte(float v) {
  if (!(v > 0.0f)) return 0;
  // Gentle Reinhard compression for scRGB HDR highlights (> 1.0).
  if (v > 1.0f) v = v / (1.0f + (v - 1.0f) * 0.5f);
  v = std::clamp(v, 0.0f, 1.0f);
  const float s = v <= 0.0031308f ? v * 12.92f : 1.055f * std::pow(v, 1.0f / 2.4f) - 0.055f;
  return static_cast<uint8_t>(std::lround(std::clamp(s, 0.0f, 1.0f) * 255.0f));
}

}  // namespace png_detail

// Encodes RGB24 scanlines (width * height * 3 bytes) into a standard PNG byte stream.
inline std::vector<uint8_t> EncodeRgb24Png(uint32_t width, uint32_t height, const uint8_t* rgb24) {
  std::vector<uint8_t> png;
  if (width == 0 || height == 0 || rgb24 == nullptr) return png;

  const size_t row_bytes = static_cast<size_t>(width) * 3;
  const size_t raw_size = static_cast<size_t>(height) * (1 + row_bytes);
  std::vector<uint8_t> raw(raw_size);
  for (uint32_t y = 0; y < height; ++y) {
    uint8_t* dst = raw.data() + static_cast<size_t>(y) * (1 + row_bytes);
    dst[0] = 0;  // PNG filter type 0 (None)
    std::memcpy(dst + 1, rgb24 + static_cast<size_t>(y) * row_bytes, row_bytes);
  }

  // Adler-32 over unfiltered scanlines.
  uint32_t s1 = 1, s2 = 0;
  for (size_t i = 0; i < raw_size; ++i) {
    s1 = (s1 + raw[i]) % 65521u;
    s2 = (s2 + s1) % 65521u;
  }
  const uint32_t adler = (s2 << 16) | s1;

  // Build zlib stream using stored (non-compressed) DEFLATE blocks (max 65535 bytes each).
  constexpr size_t kMaxBlock = 65535;
  const size_t blocks = (raw_size + kMaxBlock - 1) / kMaxBlock;
  std::vector<uint8_t> zlib;
  zlib.reserve(2 + raw_size + blocks * 5 + 4);
  zlib.push_back(0x78);  // CMF: DEFLATE, 32K window
  zlib.push_back(0x01);  // FLG: no dict, check bits valid (0x7801 % 31 == 0)
  for (size_t off = 0; off < raw_size;) {
    const size_t n = std::min(kMaxBlock, raw_size - off);
    const bool final_block = (off + n >= raw_size);
    const uint16_t len = static_cast<uint16_t>(n);
    const uint16_t nlen = static_cast<uint16_t>(~len);
    zlib.push_back(final_block ? 0x01 : 0x00);
    zlib.push_back(static_cast<uint8_t>(len & 0xFFu));
    zlib.push_back(static_cast<uint8_t>((len >> 8) & 0xFFu));
    zlib.push_back(static_cast<uint8_t>(nlen & 0xFFu));
    zlib.push_back(static_cast<uint8_t>((nlen >> 8) & 0xFFu));
    zlib.insert(zlib.end(), raw.data() + off, raw.data() + off + n);
    off += n;
  }
  png_detail::PutBe32(zlib, adler);

  static constexpr uint8_t kSig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
  png.reserve(8 + 25 + 12 + zlib.size() + 12);
  png.insert(png.end(), kSig, kSig + 8);

  std::vector<uint8_t> ihdr;
  ihdr.reserve(13);
  png_detail::PutBe32(ihdr, width);
  png_detail::PutBe32(ihdr, height);
  ihdr.push_back(8);  // bit depth
  ihdr.push_back(2);  // color type: truecolor RGB
  ihdr.push_back(0);  // compression
  ihdr.push_back(0);  // filter
  ihdr.push_back(0);  // interlace
  png_detail::AppendChunk(png, "IHDR", ihdr.data(), ihdr.size());
  png_detail::AppendChunk(png, "IDAT", zlib.data(), zlib.size());
  png_detail::AppendChunk(png, "IEND", nullptr, 0);
  return png;
}

// Converts a captured back-buffer (ReShade/DXGI format: 24 = R10G10B10A2_UNORM, 10 = R16G16B16A16_FLOAT,
// 87/91 = B8G8R8A8, 28/29 = R8G8B8A8) into a standard RGB24 PNG file on disk.
inline bool WriteBackBufferPng(const std::filesystem::path& path, uint32_t width, uint32_t height, uint32_t dxgi_format,
                               const uint8_t* pixels, size_t byte_count) {
  if (width == 0 || height == 0 || pixels == nullptr) return false;
  const size_t count = static_cast<size_t>(width) * height;
  const size_t bpp = (dxgi_format == 10u) ? 8u : 4u;
  if (byte_count < count * bpp) return false;

  std::vector<uint8_t> rgb(count * 3);
  if (dxgi_format == 24u) {  // DXGI_FORMAT_R10G10B10A2_UNORM
    const auto* src = reinterpret_cast<const uint32_t*>(pixels);
    for (size_t i = 0; i < count; ++i) {
      const uint32_t v = src[i];
      rgb[i * 3 + 0] = static_cast<uint8_t>(((v & 0x3FFu) * 255u + 511u) / 1023u);
      rgb[i * 3 + 1] = static_cast<uint8_t>((((v >> 10) & 0x3FFu) * 255u + 511u) / 1023u);
      rgb[i * 3 + 2] = static_cast<uint8_t>((((v >> 20) & 0x3FFu) * 255u + 511u) / 1023u);
    }
  } else if (dxgi_format == 10u) {  // DXGI_FORMAT_R16G16B16A16_FLOAT (scRGB)
    const auto* src = reinterpret_cast<const uint16_t*>(pixels);
    for (size_t i = 0; i < count; ++i) {
      rgb[i * 3 + 0] = png_detail::LinearToSrgbByte(png_detail::HalfToFloat(src[i * 4 + 0]));
      rgb[i * 3 + 1] = png_detail::LinearToSrgbByte(png_detail::HalfToFloat(src[i * 4 + 1]));
      rgb[i * 3 + 2] = png_detail::LinearToSrgbByte(png_detail::HalfToFloat(src[i * 4 + 2]));
    }
  } else if (dxgi_format == 87u || dxgi_format == 91u) {  // B8G8R8A8_UNORM(_SRGB)
    for (size_t i = 0; i < count; ++i) {
      rgb[i * 3 + 0] = pixels[i * 4 + 2];
      rgb[i * 3 + 1] = pixels[i * 4 + 1];
      rgb[i * 3 + 2] = pixels[i * 4 + 0];
    }
  } else {  // R8G8B8A8_UNORM(_SRGB) fallback
    for (size_t i = 0; i < count; ++i) {
      rgb[i * 3 + 0] = pixels[i * 4 + 0];
      rgb[i * 3 + 1] = pixels[i * 4 + 1];
      rgb[i * 3 + 2] = pixels[i * 4 + 2];
    }
  }

  const std::vector<uint8_t> png = EncodeRgb24Png(width, height, rgb.data());
  if (png.empty()) return false;
  std::error_code ec;
  std::filesystem::create_directories(path.parent_path(), ec);
  std::ofstream out(path, std::ios::binary);
  if (!out) return false;
  out.write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
  return out.good();
}

}  // namespace erdlss
