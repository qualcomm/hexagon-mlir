//===- HMXWeightLayoutTests.cpp - HMX weight layout tests ----------------===//
//
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause.
// For more license information:
//   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
//
//===----------------------------------------------------------------------===//

#include <array>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

extern "C" void hexkl_pack_weight_kn_i8(uint8_t *dst, const int8_t *src,
                                        uint32_t kTileCount,
                                        uint32_t nTileCount,
                                        uint32_t srcRowStrideBytes);

namespace {

constexpr uint32_t kTileSize = 32;
constexpr uint32_t kKGroupSize = 4;
constexpr uint32_t kTileBytes = kTileSize * kTileSize;
constexpr uint32_t kMaxKTileCount = 3;
constexpr uint32_t kMaxNTileCount = 5;

// Verify packing across tile boundaries with padded, unaligned source rows.
void checkWeightWindow(uint32_t kTileCount, uint32_t nTileCount) {
  const uint32_t kSize = kTileCount * kTileSize;
  const uint32_t nSize = nTileCount * kTileSize;
  const uint32_t rowStride = nSize + 13;
  std::vector<uint8_t> sourceStorage((size_t)kSize * rowStride + 1, 0);
  int8_t *source = reinterpret_cast<int8_t *>(sourceStorage.data() + 1);

  for (uint32_t k = 0; k < kSize; ++k)
    for (uint32_t n = 0; n < nSize; ++n)
      source[(size_t)k * rowStride + n] = (int8_t)(k * 37 + n * 13);

  alignas(128) std::array<uint8_t, kMaxKTileCount * kMaxNTileCount * kTileBytes>
      packed{};
  hexkl_pack_weight_kn_i8(packed.data(), source, kTileCount, nTileCount,
                          rowStride);

  // Compare every packed byte against its source K/N coordinate.
  for (uint32_t nTile = 0; nTile < nTileCount; ++nTile) {
    for (uint32_t kTile = 0; kTile < kTileCount; ++kTile) {
      for (uint32_t kGroup = 0; kGroup < kTileSize / kKGroupSize; ++kGroup) {
        for (uint32_t nLocal = 0; nLocal < kTileSize; ++nLocal) {
          for (uint32_t kLane = 0; kLane < kKGroupSize; ++kLane) {
            size_t packedOffset =
                ((size_t)nTile * kTileCount + kTile) * kTileBytes +
                kGroup * kTileSize * kKGroupSize + nLocal * kKGroupSize + kLane;
            size_t sourceOffset =
                (size_t)(kTile * kTileSize + kGroup * kKGroupSize + kLane) *
                    rowStride +
                nTile * kTileSize + nLocal;
            EXPECT_EQ(packed[packedOffset],
                      static_cast<uint8_t>(source[sourceOffset]));
          }
        }
      }
    }
  }
}

// Checks four N tiles across three K tiles.
TEST(HMXWeightLayout, PacksFourN32Tiles) { checkWeightWindow(3, 4); }

// Checks packing when N extends past four tiles.
TEST(HMXWeightLayout, PacksFourN32TilesAndGenericTail) {
  checkWeightWindow(3, 5);
}

// Checks the generic path with fewer than four N tiles.
TEST(HMXWeightLayout, UsesGenericPathBelowFourN32Tiles) {
  checkWeightWindow(2, 3);
}

} // namespace
