//===- HMXF16OutputTests.cpp - HMX FP16 output conversion tests ----------===//
//
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause.
// For more license information:
//   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
//
//===----------------------------------------------------------------------===//

#include <array>
#include <cstdint>
#include <cstring>

#include <gtest/gtest.h>

extern "C" void
hexkl_unpack_accumulator_f16_to_f32(const uint16_t *src, float *dst,
                                    uint32_t valid_rows, uint32_t valid_cols,
                                    uint32_t dst_row_stride_bytes);

namespace {

constexpr uint32_t kRows = 32;
constexpr uint32_t kCols = 32;
constexpr uint32_t kRowBytes = kCols * sizeof(float);
constexpr uint32_t kDstRowStrideBytes = kRowBytes + 12;
constexpr uint32_t kDstBaseOffsetBytes = 4;

uint16_t toHalfBits(float value) {
  __fp16 half = static_cast<__fp16>(value);
  uint16_t bits;
  std::memcpy(&bits, &half, sizeof(bits));
  return bits;
}

float fromHalfBits(uint16_t bits) {
  __fp16 half;
  std::memcpy(&half, &bits, sizeof(bits));
  return static_cast<float>(half);
}

// Checks Crouton-to-row-major conversion with padded output rows.
TEST(HMXF16Output, ConvertsCroutonTileToStridedRowMajorF32) {
  alignas(128) std::array<uint16_t, kRows * kCols> sourceStorage{};
  uint16_t *source = sourceStorage.data();
  // Sentinels expose writes before the base pointer and between output rows.
  alignas(128)
      std::array<uint8_t, kRows * kDstRowStrideBytes + kDstBaseOffsetBytes>
          destinationStorage;
  destinationStorage.fill(0xa5);
  float *destination = reinterpret_cast<float *>(destinationStorage.data() +
                                                 kDstBaseOffsetBytes);

  // HMX stores adjacent rows interleaved for each column.
  for (uint32_t rowPair = 0; rowPair < kRows / 2; ++rowPair) {
    for (uint32_t col = 0; col < kCols; ++col) {
      const float row0Value =
          static_cast<float>((rowPair * 2 + col * 3) % 257) / 8.0f - 16.0f;
      const float row1Value =
          static_cast<float>((rowPair * 5 + col * 7) % 263) / 16.0f - 8.0f;
      source[rowPair * 2 * kCols + 2 * col] = toHalfBits(row0Value);
      source[rowPair * 2 * kCols + 2 * col + 1] = toHalfBits(row1Value);
    }
  }

  hexkl_unpack_accumulator_f16_to_f32(source, destination, kRows, kCols,
                                      kDstRowStrideBytes);

  for (uint32_t row = 0; row < kRows; ++row) {
    for (uint32_t col = 0; col < kCols; ++col) {
      const uint16_t sourceBits =
          source[(row / 2) * 2 * kCols + 2 * col + (row & 1)];
      float actual;
      std::memcpy(&actual,
                  reinterpret_cast<const uint8_t *>(destination) +
                      row * kDstRowStrideBytes + col * sizeof(float),
                  sizeof(actual));
      EXPECT_FLOAT_EQ(actual, fromHalfBits(sourceBits));
    }
    for (uint32_t byte = kRowBytes; byte < kDstRowStrideBytes; ++byte) {
      EXPECT_EQ(destinationStorage[kDstBaseOffsetBytes +
                                   row * kDstRowStrideBytes + byte],
                0xa5);
    }
  }
}

// Checks that partial tiles leave invalid output elements untouched.
TEST(HMXF16Output, HandlesPartialTileWithoutOverstore) {
  constexpr uint32_t validRows = 19;
  constexpr uint32_t validCols = 21;
  // The valid region is smaller than the tile; padding must remain untouched.
  alignas(128) std::array<uint16_t, kRows * kCols> source{};
  for (uint32_t row = 0; row < kRows; ++row) {
    for (uint32_t col = 0; col < kCols; ++col) {
      source[(row / 2) * 2 * kCols + 2 * col + (row & 1)] =
          toHalfBits(static_cast<float>(row * kCols + col) - 100.0f);
    }
  }

  alignas(128)
      std::array<uint8_t, kRows * kDstRowStrideBytes + kDstBaseOffsetBytes>
          destinationStorage;
  destinationStorage.fill(0xa5);
  float *destination = reinterpret_cast<float *>(destinationStorage.data() +
                                                 kDstBaseOffsetBytes);
  hexkl_unpack_accumulator_f16_to_f32(source.data(), destination, validRows,
                                      validCols, kDstRowStrideBytes);

  for (uint32_t row = 0; row < kRows; ++row) {
    for (uint32_t col = 0; col < kDstRowStrideBytes / sizeof(float); ++col) {
      const uint8_t *element = reinterpret_cast<const uint8_t *>(destination) +
                               row * kDstRowStrideBytes + col * sizeof(float);
      if (row < validRows && col < validCols) {
        float actual;
        std::memcpy(&actual, element, sizeof(actual));
        EXPECT_FLOAT_EQ(
            actual,
            fromHalfBits(source[(row / 2) * 2 * kCols + 2 * col + (row & 1)]));
      } else {
        for (uint32_t byte = 0; byte < sizeof(float); ++byte)
          EXPECT_EQ(element[byte], 0xa5);
      }
    }
    for (uint32_t byte = (kDstRowStrideBytes / sizeof(float)) * sizeof(float);
         byte < kDstRowStrideBytes; ++byte) {
      EXPECT_EQ(destinationStorage[kDstBaseOffsetBytes +
                                   row * kDstRowStrideBytes + byte],
                0xa5);
    }
  }
}

} // namespace
