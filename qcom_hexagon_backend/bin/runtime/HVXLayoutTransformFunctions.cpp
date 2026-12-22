// Copyright (c) Qualcomm Technologies, Inc.
// All Rights Reserved.
// Confidential and Proprietary - Qualcomm Technologies, Inc.

// HVX-vectorized data-movement helpers, including equivalents of these
// hexkl_micro_hmx_primitives.c operations:
//   hexkl_micro_hmx_copy_submatrix_to_8b_activation()  DDR row-major -> VTCM u8
//   tile hexkl_micro_hmx_copy_32b_to_submatrix()            VTCM i32 tile ->
//   DDR row-major
// The FP16 accumulator-output helper fuses crouton-to-row-major layout
// conversion with FP16-to-FP32 widening for one 32x32 tile. Addon-equivalent
// helpers preserve the original signatures and return codes; none validate
// arguments (see the _safe() variants for that).
//
// The u8 activation tile is HEXKL_HMX_INT8_BLOCK_N_ROW x
// HEXKL_HMX_INT8_BLOCK_N_COL (64 x 32) bytes, stored row-major and contiguous,
// so four consecutive tile rows occupy exactly one 128-byte HVX vector. The
// first copy is therefore a gather of 64 32-byte row segments -- strided by
// input_cols in the source -- into 16 vector stores that are aligned by
// construction, since vtcm_base[out_offset] is
// HEXKL_HMX_ACTIVATION_ALIGNMENT-aligned.
//
// The i32 accumulator tile is 64 x 32 int32, so each crouton row is already an
// aligned HVX vector. A panel copy reads the same row from four adjacent N32
// croutons and writes those four vectors to the contiguous 128-channel output
// row. No data shuffle is needed; the four croutons provide 128 channels.

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "AEEStdErr.h"

#ifdef __GNUC__
#define restrict __restrict__
#endif
#include "hexkl_micro.h"
#ifdef __GNUC__
#undef restrict
#endif

static constexpr uint32_t kF16TileRows = 32U;
static constexpr uint32_t kF16TileCols = 32U;
static constexpr uint32_t kF16RowBytes = kF16TileCols * sizeof(uint16_t);

#if defined(__hexagon__) && defined(__HVX__)

#include "hexagon_circ_brev_intrinsics.h" // Q6_vmaskedstoreq_QAV()
#include "hexagon_protos.h"
#include "hexagon_types.h"

namespace {

constexpr uint32_t kTileRows =
    HEXKL_HMX_INT8_BLOCK_N_ROW; // 64 rows per activation tile
constexpr uint32_t kTileCols =
    HEXKL_HMX_INT8_BLOCK_N_COL;      // 32 bytes per tile row
constexpr uint32_t kVecBytes = 128U; // HVX vector width
typedef __fp16 F16Vector64 __attribute__((vector_size(128)));
typedef float F32Vector64 __attribute__((vector_size(256)));
typedef float F32Vector32 __attribute__((vector_size(128)));
constexpr uint32_t kRowsPerVec =
    kVecBytes / kTileCols; // 4 tile rows per vector
constexpr uint32_t kAccRowBytes =
    kTileCols * sizeof(int32_t); // one i32 accumulator row
constexpr uint32_t kWeightTileK = 32U;
constexpr uint32_t kWeightTileN = 32U;
constexpr uint32_t kWeightTileBytes =
    kWeightTileK * kWeightTileN * sizeof(int8_t);
constexpr uint32_t kWeightKGroupRows = 4U;
constexpr uint32_t kWeightKGroupsPerTile = kWeightTileK / kWeightKGroupRows;
constexpr uint32_t kWeightKGroupBytes =
    kWeightKGroupRows * kWeightTileN * sizeof(int8_t);

static_assert(kRowsPerVec * kTileCols == kVecBytes,
              "tile rows must tile the HVX vector exactly");
static_assert(kTileRows % kRowsPerVec == 0,
              "tile height must be a multiple of the pack factor");
static_assert(kAccRowBytes == kVecBytes,
              "an i32 accumulator row must be exactly one HVX vector");
static_assert(kWeightTileBytes % HEXKL_HMX_WEIGHTS_ALIGNMENT == 0,
              "weight tile offsets must preserve HMX alignment");
static_assert(kWeightKGroupBytes == kVecBytes,
              "four K rows must fill one HVX vector");

inline HVX_Vector load_unaligned(const void *addr) {
#pragma pack(push, 1)
  struct UnalignedVector {
    HVX_Vector value;
  };
#pragma pack(pop)
  return static_cast<const UnalignedVector *>(addr)->value;
}

inline void store_unaligned(void *addr, HVX_Vector value) {
#pragma pack(push, 1)
  struct UnalignedVector {
    HVX_Vector value;
  };
#pragma pack(pop)
  static_cast<UnalignedVector *>(addr)->value = value;
}

// Loads the `valid` source bytes at `p` into vector lanes [0, valid) without
// touching any byte the caller has not guaranteed to be readable.
//
// A 128-byte aligned vector load cannot cross a page boundary, so the aligned
// block containing `p` is always safe to read once `p` itself is valid. Bytes
// [p, p+valid) reach into the next aligned block only when (p & 127) + valid >
// 128, and in that case byte p+valid-1 -- which the caller guarantees -- lives
// in that next block, so it is mapped too. Lanes at or above `valid` hold
// unspecified bytes.
inline HVX_Vector load_row_bounded(const uint8_t *p, uint32_t valid) {
  const uintptr_t addr = (uintptr_t)p;
  const uint32_t off = (uint32_t)(addr & (uintptr_t)(kVecBytes - 1));
  const HVX_Vector *lo =
      (const HVX_Vector *)(addr & ~(uintptr_t)(kVecBytes - 1));
  // (off + valid - 1) & 128 is 128 exactly when the segment spills into lo + 1.
  const HVX_Vector *hi = lo + (((off + valid - 1) & kVecBytes) / kVecBytes);
  return Q6_V_valign_VVR(*hi, *lo, off);
}

// Interleaves one 32-column slice from four source-row vectors into one tile.
inline HVX_Vector pack_activation_rows(HVX_Vector v0, HVX_Vector v1,
                                       HVX_Vector v2, HVX_Vector v3) {
  HVX_VectorPair p01 = Q6_W_vshuff_VVR(v1, v0, kTileCols);
  HVX_VectorPair p23 = Q6_W_vshuff_VVR(v3, v2, kTileCols);
  HVX_VectorPair p0123 =
      Q6_W_vshuff_VVR(Q6_V_lo_W(p23), Q6_V_lo_W(p01), 2 * kTileCols);
  return Q6_V_lo_W(p0123);
}

// Packs four adjacent K32 tiles from four 128-byte activation rows.
inline void pack_four_k32_tiles_from_rows(HVX_Vector v0, HVX_Vector v1,
                                          HVX_Vector v2, HVX_Vector v3,
                                          HVX_Vector *packed) {
  HVX_VectorPair p01 = Q6_W_vshuff_VVR(v1, v0, kTileCols);
  HVX_VectorPair p23 = Q6_W_vshuff_VVR(v3, v2, kTileCols);
  HVX_VectorPair pairLow =
      Q6_W_vshuff_VVR(Q6_V_lo_W(p23), Q6_V_lo_W(p01), 2 * kTileCols);
  HVX_VectorPair pairHigh =
      Q6_W_vshuff_VVR(Q6_V_hi_W(p23), Q6_V_hi_W(p01), 2 * kTileCols);
  packed[0] = Q6_V_lo_W(pairLow);
  packed[1] = Q6_V_lo_W(pairHigh);
  packed[2] = Q6_V_hi_W(pairLow);
  packed[3] = Q6_V_hi_W(pairHigh);
}

// Packs eight M rows and stores both halves into four adjacent K32 croutons.
inline void pack_eight_activation_rows_to_croutons(
    HVX_Vector row0, HVX_Vector row1, HVX_Vector row2, HVX_Vector row3,
    HVX_Vector row4, HVX_Vector row5, HVX_Vector row6, HVX_Vector row7,
    uint8_t *dest, uint32_t firstKTile, size_t rowOffset) {
  constexpr size_t tileBytes = (size_t)kTileRows * kTileCols;
  HVX_Vector lowerRows[4];
  HVX_Vector upperRows[4];
  pack_four_k32_tiles_from_rows(row0, row1, row2, row3, lowerRows);
  pack_four_k32_tiles_from_rows(row4, row5, row6, row7, upperRows);

  uint8_t *firstCrouton = dest + (size_t)firstKTile * tileBytes + rowOffset;
  HVX_Vector *crouton0 = (HVX_Vector *)firstCrouton;
  HVX_Vector *crouton1 = (HVX_Vector *)(firstCrouton + tileBytes);
  HVX_Vector *crouton2 = (HVX_Vector *)(firstCrouton + 2 * tileBytes);
  HVX_Vector *crouton3 = (HVX_Vector *)(firstCrouton + 3 * tileBytes);
  crouton0[0] = lowerRows[0];
  crouton0[1] = upperRows[0];
  crouton1[0] = lowerRows[1];
  crouton1[1] = upperRows[1];
  crouton2[0] = lowerRows[2];
  crouton2[1] = upperRows[2];
  crouton3[0] = lowerRows[3];
  crouton3[1] = upperRows[3];
}

// Bounded == false uses full unaligned loads, so the caller must prove that
// each source row has 128 readable bytes. Partial row groups clamp loads to
// the last valid row and mask duplicated output rows.
template <bool Bounded>
inline HVX_Vector pack_four_rows(const uint8_t *row0, uint32_t stride,
                                 uint32_t valid_rows, uint32_t valid_cols) {
  const uint32_t last = valid_rows - 1;
  const uint8_t *p0 = row0;
  const uint8_t *p1 = row0 + (size_t)(last < 1 ? last : 1) * stride;
  const uint8_t *p2 = row0 + (size_t)(last < 2 ? last : 2) * stride;
  const uint8_t *p3 = row0 + (size_t)last * stride;

  HVX_Vector v0 =
      Bounded ? load_row_bounded(p0, valid_cols) : load_unaligned(p0);
  HVX_Vector v1 =
      Bounded ? load_row_bounded(p1, valid_cols) : load_unaligned(p1);
  HVX_Vector v2 =
      Bounded ? load_row_bounded(p2, valid_cols) : load_unaligned(p2);
  HVX_Vector v3 =
      Bounded ? load_row_bounded(p3, valid_cols) : load_unaligned(p3);

  return pack_activation_rows(v0, v1, v2, v3);
}

// Byte predicate enabling the first `cols` bytes of each 32-byte tile row, used
// to leave the column padding of a partial tile untouched exactly as the scalar
// reference does. valign(m, vzero, 128 - n) shifts m up by n bytes,
// zero-filling.
inline HVX_VectorPred column_mask(uint32_t cols) {
  const HVX_Vector zero = Q6_V_vzero();
  HVX_Vector m = Q6_V_vand_QR(Q6_Q_vsetq_R(cols), -1);
  m = Q6_V_vor_VV(m, Q6_V_valign_VVR(m, zero, kVecBytes - kTileCols));
  m = Q6_V_vor_VV(m, Q6_V_valign_VVR(m, zero, kVecBytes - 2 * kTileCols));
  return Q6_Q_vand_VR(m, -1);
}

// Writes the low `nbytes` lanes of `v` to [dst, dst + nbytes) and touches no
// other byte, for any alignment of `dst` and any nbytes in [1, 128].
//
// A predicated vector store needs a vector-aligned address, so the range is
// covered by the one or two aligned blocks it spans. The data is first rotated
// up by the destination's misalignment, putting source byte i in lane (off + i)
// % 128, which is where both blocks expect to find it.
inline void store_row_bounded(void *dst, HVX_Vector v, uint32_t nbytes) {
  const uintptr_t addr = (uintptr_t)dst;
  const uint32_t off = (uint32_t)(addr & (uintptr_t)(kVecBytes - 1));
  HVX_Vector *blk = (HVX_Vector *)(addr & ~(uintptr_t)(kVecBytes - 1));
  const uint32_t end = off + nbytes;

  v = Q6_V_vlalign_VVR(v, v, off);
  const HVX_VectorPred lo =
      Q6_Q_vsetq_R(off); // lanes [0, off), i.e. before the range

  if (end >= kVecBytes) {
    // Range runs to the end of this block; vsetq(128) would wrap to the empty
    // predicate, so the upper bound is expressed by storing where !lo holds.
    Q6_vmaskedstorenq_QAV(lo, blk, v);
    if (end > kVecBytes)
      Q6_vmaskedstoreq_QAV(Q6_Q_vsetq_R(end - kVecBytes), blk + 1, v);
  } else {
    // Single block: enable lanes [off, end) as "neither below off nor at/above
    // end".
    Q6_vmaskedstorenq_QAV(Q6_Q_or_QQn(lo, Q6_Q_vsetq_R(end)), blk, v);
  }
}

// Reorder four K rows spanning 128 N values into four WH vectors, one per
// 32-column N tile.
inline void pack_four_k_rows(HVX_Vector kRow0, HVX_Vector kRow1,
                             HVX_Vector kRow2, HVX_Vector kRow3,
                             HVX_Vector *packed) {
  HVX_VectorPair pair01 = Q6_W_vshuff_VVR(kRow1, kRow0, -1);
  HVX_VectorPair pair23 = Q6_W_vshuff_VVR(kRow3, kRow2, -1);
  HVX_VectorPair pairLow =
      Q6_W_vshuff_VVR(Q6_V_lo_W(pair23), Q6_V_lo_W(pair01), -2);
  HVX_VectorPair pairHigh =
      Q6_W_vshuff_VVR(Q6_V_hi_W(pair23), Q6_V_hi_W(pair01), -2);
  packed[0] = Q6_V_lo_W(pairLow);
  packed[1] = Q6_V_hi_W(pairLow);
  packed[2] = Q6_V_lo_W(pairHigh);
  packed[3] = Q6_V_hi_W(pairHigh);
}

} // namespace

#ifdef __cplusplus
extern "C" {
#endif

// Packs row-major 32x32 F16 K tiles into HMX activation-horizontal layout.
void hexkl_pack_activation_k_f16(const uint16_t *src, uint8_t *dst,
                                 uint32_t valid_rows, uint32_t valid_cols,
                                 uint32_t src_row_stride_bytes) {
  // The destination holds one contiguous AH tile for each 32-column K tile.
  uint16_t *dst_f16 =
      (uint16_t *)__builtin_assume_aligned(dst, HEXKL_HMX_ACTIVATION_ALIGNMENT);
  if (valid_rows != kF16TileRows || valid_cols == 0 ||
      valid_cols % kF16TileCols != 0)
    return;

  const uint32_t tile_count = valid_cols / kF16TileCols;
  HVX_Vector *dst_vectors = (HVX_Vector *)dst_f16;

  if (tile_count == 1 && src_row_stride_bytes == kF16RowBytes) {
    // Two adjacent rows fill one vector; shuffle them into one AH vector.
    for (uint32_t row_pair = 0; row_pair < kF16TileRows / 2; ++row_pair) {
      const uint8_t *row_pair_src =
          (const uint8_t *)src + (size_t)(2 * row_pair) * src_row_stride_bytes;
      dst_vectors[row_pair] = Q6_Vh_vshuff_Vh(load_unaligned(row_pair_src));
    }
    return;
  }

  for (uint32_t row_pair = 0; row_pair < kF16TileRows / 2; ++row_pair) {
    const uint8_t *row0 =
        (const uint8_t *)src + (size_t)(2 * row_pair) * src_row_stride_bytes;
    const uint8_t *row1 = row0 + src_row_stride_bytes;
    uint32_t tile = 0;

    // A pair of N32 tiles forms one full 128-byte source vector per row.
    for (; tile + 1 < tile_count; tile += 2) {
      const uint8_t *row0_pair = row0 + (size_t)tile * kF16RowBytes;
      const uint8_t *row1_pair = row1 + (size_t)tile * kF16RowBytes;
      HVX_Vector row0Vec = load_unaligned(row0_pair);
      HVX_Vector row1Vec = load_unaligned(row1_pair);
      HVX_VectorPair rowPairData = Q6_W_vshuff_VVR(row1Vec, row0Vec, -2);
      const uint32_t dstVector = tile * (kF16TileRows / 2) + row_pair;
      dst_vectors[dstVector] = Q6_V_lo_W(rowPairData);
      dst_vectors[dstVector + kF16TileRows / 2] = Q6_V_hi_W(rowPairData);
    }

    if (tile < tile_count) {
      const uint8_t *row0_tail = row0 + (size_t)tile * kF16RowBytes;
      const uint8_t *row1_tail = row1 + (size_t)tile * kF16RowBytes;
      HVX_Vector row0Vec = load_row_bounded(row0_tail, kF16RowBytes);
      HVX_Vector row1Vec = load_row_bounded(row1_tail, kF16RowBytes);
      HVX_VectorPair rowPairData = Q6_W_vshuff_VVR(row1Vec, row0Vec, -2);
      dst_vectors[tile * (kF16TileRows / 2) + row_pair] =
          Q6_V_lo_W(rowPairData);
    }
  }
}

// Copies one flat row-major 32x32 F16 tile to an output tile using explicit
// destination strides.
void hexkl_copy_f16_tile(const uint16_t *src, uint16_t *dst,
                         uint32_t valid_rows, uint32_t valid_cols,
                         uint32_t dst_row_stride_bytes,
                         uint32_t dst_col_stride_bytes) {
  for (uint32_t row = 0; row < valid_rows; ++row) {
    const uint8_t *src_row = (const uint8_t *)src + (size_t)row * kF16RowBytes;
    uint8_t *dst_row = (uint8_t *)dst + (size_t)row * dst_row_stride_bytes;
    if (dst_col_stride_bytes == sizeof(uint16_t)) {
      memcpy(dst_row, src_row, (size_t)valid_cols * sizeof(uint16_t));
      continue;
    }
    for (uint32_t col = 0; col < valid_cols; ++col) {
      const uint16_t *src_elem = (const uint16_t *)src_row + col;
      uint16_t *dst_elem =
          (uint16_t *)(dst_row + (size_t)col * dst_col_stride_bytes);
      *dst_elem = *src_elem;
    }
  }
}

// Unpacks one 32x32 F16 crouton accumulator tile and widens it to row-major
// F32. Source and destination may reside in any addressable memory.
void hexkl_unpack_accumulator_f16_to_f32(const uint16_t *src, float *dst,
                                         uint32_t valid_rows,
                                         uint32_t valid_cols,
                                         uint32_t dst_row_stride_bytes) {
  const uint8_t *src_bytes =
      static_cast<const uint8_t *>(__builtin_assume_aligned(src, kVecBytes));
  uint8_t *dst_bytes = reinterpret_cast<uint8_t *>(dst);
  if (valid_rows == 0 || valid_cols == 0)
    return;
  if (valid_rows > kF16TileRows)
    valid_rows = kF16TileRows;
  if (valid_cols > kF16TileCols)
    valid_cols = kF16TileCols;

  // Each crouton vector contains 32 interleaved row pairs.
  for (uint32_t row_pair = 0; row_pair < kF16TileRows / 2; ++row_pair) {
    HVX_Vector crouton_pair = *reinterpret_cast<const HVX_Vector *>(
        src_bytes + (size_t)row_pair * kVecBytes);
    HVX_Vector row_major_pair = Q6_Vh_vdeal_Vh(crouton_pair);
    F16Vector64 half_values =
        *reinterpret_cast<const F16Vector64 *>(&row_major_pair);
    F32Vector64 fp32_values = __builtin_convertvector(half_values, F32Vector64);
    F32Vector32 row0_values = __builtin_shufflevector(
        fp32_values, fp32_values, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13,
        14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31);
    F32Vector32 row1_values = __builtin_shufflevector(
        fp32_values, fp32_values, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42,
        43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60,
        61, 62, 63);
    uint8_t *row0 = dst_bytes + (size_t)(2 * row_pair) * dst_row_stride_bytes;
    uint8_t *row1 = row0 + dst_row_stride_bytes;
    if (2 * row_pair < valid_rows) {
      if (valid_cols == kF16TileCols)
        store_unaligned(row0, *reinterpret_cast<HVX_Vector *>(&row0_values));
      else
        for (uint32_t col = 0; col < valid_cols; ++col)
          reinterpret_cast<float *>(row0)[col] = row0_values[col];
    }
    if (2 * row_pair + 1 < valid_rows) {
      if (valid_cols == kF16TileCols)
        store_unaligned(row1, *reinterpret_cast<HVX_Vector *>(&row1_values));
      else
        for (uint32_t col = 0; col < valid_cols; ++col)
          reinterpret_cast<float *>(row1)[col] = row1_values[col];
    }
  }
}

// Packs a row-major I8 K-by-N tile block into HMX WH layout. Tile counts are in
// 32x32 units; src starts at the selected block and retains the full matrix's
// row stride. dst must be weight-aligned and holds [N32][K32][K-group-of-4]
// tiles, with each group ordered [N-lane][K-lane].
// TODO: For k <32, HMX just requires k to be rounded/padded to a multiple of 4
// instead of padding to 32. Check if this is supported by HexKL APIs.
void hexkl_pack_weight_kn_i8(uint8_t *dst, const int8_t *src,
                             uint32_t k_tile_count, uint32_t n_tile_count,
                             uint32_t src_row_stride_bytes) {
  uint8_t *dstBytes = static_cast<uint8_t *>(
      __builtin_assume_aligned(dst, HEXKL_HMX_WEIGHTS_ALIGNMENT));
  const uint8_t *srcBytes = reinterpret_cast<const uint8_t *>(src);

  uint32_t nTile = 0;
  // Four adjacent N32 tiles make each source row a full 128-byte HVX vector.
  for (; nTile + 4 <= n_tile_count; nTile += 4) {
    for (uint32_t kTile = 0; kTile < k_tile_count; ++kTile) {
      for (uint32_t kGroup = 0; kGroup < kWeightKGroupsPerTile; ++kGroup) {
        const size_t sourceRow =
            (size_t)(kTile * kWeightTileK + kGroup * kWeightKGroupRows) *
            src_row_stride_bytes;
        const uint8_t *row0 = srcBytes + sourceRow + nTile * kWeightTileN;
        HVX_Vector kRow0 = load_unaligned(row0);
        HVX_Vector kRow1 = load_unaligned(row0 + src_row_stride_bytes);
        HVX_Vector kRow2 = load_unaligned(row0 + 2 * src_row_stride_bytes);
        HVX_Vector kRow3 = load_unaligned(row0 + 3 * src_row_stride_bytes);
        HVX_Vector packed[4];
        pack_four_k_rows(kRow0, kRow1, kRow2, kRow3, packed);

        for (uint32_t nSubtile = 0; nSubtile < 4; ++nSubtile) {
          const size_t outputOffset =
              ((size_t)(nTile + nSubtile) * k_tile_count + kTile) *
                  kWeightTileBytes +
              kGroup * kWeightKGroupBytes;
          *reinterpret_cast<HVX_Vector *>(dstBytes + outputOffset) =
              packed[nSubtile];
        }
      }
    }
  }

  // Bound loads to one N32 tile for any remaining columns.
  for (; nTile < n_tile_count; ++nTile) {
    for (uint32_t kTile = 0; kTile < k_tile_count; ++kTile) {
      const size_t tileOffset =
          ((size_t)nTile * k_tile_count + kTile) * kWeightTileBytes;
      for (uint32_t kGroup = 0; kGroup < kWeightKGroupsPerTile; ++kGroup) {
        const size_t sourceRow =
            (size_t)(kTile * kWeightTileK + kGroup * kWeightKGroupRows) *
            src_row_stride_bytes;
        const uint8_t *row0 =
            srcBytes + sourceRow + (size_t)nTile * kWeightTileN;
        HVX_Vector kRow0 = load_row_bounded(row0, kWeightTileN);
        HVX_Vector kRow1 =
            load_row_bounded(row0 + src_row_stride_bytes, kWeightTileN);
        HVX_Vector kRow2 =
            load_row_bounded(row0 + 2 * src_row_stride_bytes, kWeightTileN);
        HVX_Vector kRow3 =
            load_row_bounded(row0 + 3 * src_row_stride_bytes, kWeightTileN);
        HVX_Vector packed[4];
        pack_four_k_rows(kRow0, kRow1, kRow2, kRow3, packed);
        *reinterpret_cast<HVX_Vector *>(
            dstBytes + tileOffset + kGroup * kWeightKGroupBytes) = packed[0];
      }
    }
  }
}

int hexkl_micro_hmx_copy_submatrix_to_8b_activation_hvx(
    uint8_t *vtcm_base, uint32_t out_offset, const uint8_t *input_matrix,
    uint32_t tile_row, uint32_t tile_col, uint32_t input_rows,
    uint32_t input_cols) {
  uint8_t *dest = (uint8_t *)__builtin_assume_aligned(
      &vtcm_base[out_offset], HEXKL_HMX_ACTIVATION_ALIGNMENT);

  const uint32_t src_row0 = tile_row * kTileRows;
  const uint32_t src_col0 = tile_col * kTileCols;
  const uint8_t *submat_start =
      &input_matrix[(size_t)src_row0 * input_cols + src_col0];

  const uint32_t rows_to_process =
      (input_rows - src_row0 >= kTileRows) ? kTileRows : input_rows - src_row0;
  const uint32_t cols_to_process =
      (input_cols - src_col0 >= kTileCols) ? kTileCols : input_cols - src_col0;

  // Leading groups whose 128-byte unaligned loads all stay inside the input
  // matrix use the single-instruction load; the rest switch to the
  // two-aligned-load form, so nothing is assumed about allocation padding
  // beyond input_rows x input_cols. The bound is carried as a running offset
  // compare: Hexagon has no divide instruction, so computing a row count here
  // would cost a libcall.
  const size_t matrix_bytes = (size_t)input_rows * input_cols;
  const ptrdiff_t fast_limit =
      (ptrdiff_t)matrix_bytes -
      (ptrdiff_t)kVecBytes; // < 0 disables the fast path
  const size_t last_row_off = (size_t)(kRowsPerVec - 1) * input_cols;
  const size_t group_step = (size_t)kRowsPerVec * input_cols;
  const uint32_t full_groups_end = rows_to_process / kRowsPerVec * kRowsPerVec;

  uint32_t row = 0;
  size_t group_off = (size_t)src_row0 * input_cols + src_col0;
  const uint8_t *src = submat_start;

  if (cols_to_process == kTileCols) {
    // Full-width tile: every byte of each vector is live, so store
    // unconditionally. Two vectors per iteration: eight independent row loads
    // give the scheduler enough in flight to cover load latency (measured ~20%
    // over a single-vector body on a full tile).
    for (; row + 2 * kRowsPerVec <= full_groups_end &&
           (ptrdiff_t)(group_off + group_step + last_row_off) <= fast_limit;
         row += 2 * kRowsPerVec, group_off += 2 * group_step,
         src += 2 * group_step) {
      HVX_Vector lo =
          pack_four_rows<false>(src, input_cols, kRowsPerVec, kTileCols);
      HVX_Vector hi = pack_four_rows<false>(src + group_step, input_cols,
                                            kRowsPerVec, kTileCols);
      *(HVX_Vector *)(dest + row * kTileCols) = lo;
      *(HVX_Vector *)(dest + (row + kRowsPerVec) * kTileCols) = hi;
    }
    for (; row < full_groups_end &&
           (ptrdiff_t)(group_off + last_row_off) <= fast_limit;
         row += kRowsPerVec, group_off += group_step, src += group_step)
      *(HVX_Vector *)(dest + row * kTileCols) =
          pack_four_rows<false>(src, input_cols, kRowsPerVec, kTileCols);
    for (; row < full_groups_end; row += kRowsPerVec, src += group_step)
      *(HVX_Vector *)(dest + row * kTileCols) =
          pack_four_rows<true>(src, input_cols, kRowsPerVec, kTileCols);
    if (row < rows_to_process) {
      const uint32_t rem = rows_to_process - row;
      Q6_vmaskedstoreq_QAV(
          Q6_Q_vsetq_R(rem * kTileCols), (HVX_Vector *)(dest + row * kTileCols),
          pack_four_rows<true>(src, input_cols, rem, kTileCols));
    }
  } else {
    // Partial-width tile: the scalar reference leaves dest bytes at or above
    // cols_to_process untouched, so gate every store on the column predicate.
    const HVX_VectorPred qcol = column_mask(cols_to_process);
    for (; row < full_groups_end &&
           (ptrdiff_t)(group_off + last_row_off) <= fast_limit;
         row += kRowsPerVec, group_off += group_step, src += group_step)
      Q6_vmaskedstoreq_QAV(
          qcol, (HVX_Vector *)(dest + row * kTileCols),
          pack_four_rows<false>(src, input_cols, kRowsPerVec, cols_to_process));
    for (; row < full_groups_end; row += kRowsPerVec, src += group_step)
      Q6_vmaskedstoreq_QAV(
          qcol, (HVX_Vector *)(dest + row * kTileCols),
          pack_four_rows<true>(src, input_cols, kRowsPerVec, cols_to_process));
    if (row < rows_to_process) {
      const uint32_t rem = rows_to_process - row;
      Q6_vmaskedstoreq_QAV(
          Q6_Q_and_QQ(qcol, Q6_Q_vsetq_R(rem * kTileCols)),
          (HVX_Vector *)(dest + row * kTileCols),
          pack_four_rows<true>(src, input_cols, rem, cols_to_process));
    }
  }

  return AEE_SUCCESS;
}

// Packs selected 64x32 row-major U8 activation K tiles into HMX activation
// layout.
void hexkl_pack_activation_k_u8(uint8_t *vtcm_base, uint32_t out_offset,
                                const uint8_t *input_matrix, uint32_t tile_row,
                                uint32_t k_tile_start, uint32_t k_tile_count,
                                uint32_t input_cols) {
  uint8_t *dest = static_cast<uint8_t *>(__builtin_assume_aligned(
      &vtcm_base[out_offset], HEXKL_HMX_ACTIVATION_ALIGNMENT));
  const uint32_t src_row0 = tile_row * kTileRows;
  const size_t first_k_byte = (size_t)k_tile_start * kTileCols;

  uint32_t kTile = 0;
  for (; kTile + 4 <= k_tile_count; kTile += 4) {
    for (uint32_t row = 0; row < kTileRows; row += 8) {
      const uint8_t *row0 = input_matrix +
                            (size_t)(src_row0 + row) * input_cols +
                            first_k_byte + (size_t)kTile * kTileCols;
      const uint8_t *row1 = row0 + input_cols;
      const uint8_t *row2 = row1 + input_cols;
      const uint8_t *row3 = row2 + input_cols;
      const uint8_t *row4 = row3 + input_cols;
      const uint8_t *row5 = row4 + input_cols;
      const uint8_t *row6 = row5 + input_cols;
      const uint8_t *row7 = row6 + input_cols;
      HVX_Vector src0 = load_unaligned(row0);
      HVX_Vector src1 = load_unaligned(row1);
      HVX_Vector src2 = load_unaligned(row2);
      HVX_Vector src3 = load_unaligned(row3);
      HVX_Vector src4 = load_unaligned(row4);
      HVX_Vector src5 = load_unaligned(row5);
      HVX_Vector src6 = load_unaligned(row6);
      HVX_Vector src7 = load_unaligned(row7);

      pack_eight_activation_rows_to_croutons(src0, src1, src2, src3, src4, src5,
                                             src6, src7, dest, kTile,
                                             (size_t)row * kTileCols);
    }
  }

  constexpr uint32_t tileBytes = kTileRows * kTileCols;

  for (uint32_t kTile = 0; kTile < k_tile_count; ++kTile) {
    for (uint32_t row = 0; row < kTileRows; row += kRowsPerVec) {
      const uint8_t *src = input_matrix +
                           (size_t)(src_row0 + row) * input_cols +
                           first_k_byte + (size_t)kTile * kTileCols;
      uint8_t *dst = dest + (size_t)kTile * tileBytes + (size_t)row * kTileCols;
      *reinterpret_cast<HVX_Vector *>(dst) =
          pack_four_rows<true>(src, input_cols, kRowsPerVec, kTileCols);
    }
  }
}

// Mirror of the above in the opposite direction. vtcm_base[in_offset] must be
// HEXKL_HMX_WEIGHTS_ALIGNMENT-aligned, as checked by the _safe() variant; the
// tile is read with aligned vector loads, one per accumulator row.
int hexkl_micro_hmx_copy_32b_to_submatrix_hvx(
    uint8_t *vtcm_base, uint32_t in_offset, int32_t *output_matrix,
    uint32_t tile_row, uint32_t tile_col, uint32_t output_rows,
    uint32_t output_cols) {
  const HVX_Vector *src = (const HVX_Vector *)__builtin_assume_aligned(
      &vtcm_base[in_offset], HEXKL_HMX_WEIGHTS_ALIGNMENT);

  const uint32_t dst_row0 = tile_row * kTileRows;
  const uint32_t dst_col0 = tile_col * kTileCols;

  const uint32_t rows_to_process = (output_rows - dst_row0 >= kTileRows)
                                       ? kTileRows
                                       : output_rows - dst_row0;
  const uint32_t cols_to_process = (output_cols - dst_col0 >= kTileCols)
                                       ? kTileCols
                                       : output_cols - dst_col0;

  const size_t dst_stride = (size_t)output_cols * sizeof(int32_t);
  const uint32_t row_bytes = cols_to_process * (uint32_t)sizeof(int32_t);
  uint8_t *dst =
      (uint8_t *)&output_matrix[(size_t)dst_row0 * output_cols + dst_col0];

  uint32_t row = 0;
  if (row_bytes == kVecBytes) {
    // Full-width tile: every one of the 128 destination bytes is live, so a
    // single unaligned store per row writes exactly the bytes the scalar
    // reference does. Four rows per iteration keeps several independent stores
    // in flight.
    for (; row + 4 <= rows_to_process; row += 4, dst += 4 * dst_stride) {
      HVX_Vector v0 = src[row + 0];
      HVX_Vector v1 = src[row + 1];
      HVX_Vector v2 = src[row + 2];
      HVX_Vector v3 = src[row + 3];
      store_unaligned(dst, v0);
      store_unaligned(dst + dst_stride, v1);
      store_unaligned(dst + 2 * dst_stride, v2);
      store_unaligned(dst + 3 * dst_stride, v3);
    }
    for (; row < rows_to_process; row++, dst += dst_stride)
      store_unaligned(dst, src[row]);
  } else {
    // Partial-width tile: the scalar reference leaves destination elements at
    // or above cols_to_process untouched, so each row goes out as a bounded
    // store.
    for (; row < rows_to_process; row++, dst += dst_stride)
      store_row_bounded(dst, src[row], row_bytes);
  }

  return AEE_SUCCESS;
}

// Unpacks contiguous 64x32 crouton I32 accumulator tiles along N to row-major
// output.
int hexkl_unpack_accumulator_n_i32(uint8_t *vtcm_base, uint32_t in_offset,
                                   int32_t *output_matrix, uint32_t tile_row,
                                   uint32_t tile_col, uint32_t num_n_tiles,
                                   uint32_t output_rows, uint32_t output_cols) {
  const uint32_t dst_row0 = tile_row * kTileRows;
  const uint32_t dst_col0 = tile_col * kTileCols;
  if (dst_row0 >= output_rows || dst_col0 >= output_cols || !num_n_tiles)
    return AEE_SUCCESS;

  const uint32_t rows_to_process = (output_rows - dst_row0 >= kTileRows)
                                       ? kTileRows
                                       : output_rows - dst_row0;
  const uint32_t available_cols = output_cols - dst_col0;
  const size_t full_panel_bytes =
      (size_t)num_n_tiles * kTileCols * sizeof(int32_t);
  if (full_panel_bytes > (size_t)available_cols * sizeof(int32_t)) {
    const uint32_t available_tiles =
        (available_cols + kTileCols - 1) / kTileCols;
    const uint32_t tiles_to_process =
        (num_n_tiles < available_tiles) ? num_n_tiles : available_tiles;
    for (uint32_t tile = 0; tile < tiles_to_process; ++tile) {
      hexkl_micro_hmx_copy_32b_to_submatrix_hvx(
          vtcm_base, in_offset + tile * kTileRows * kTileCols * sizeof(int32_t),
          output_matrix, tile_row, tile_col + tile, output_rows, output_cols);
    }
    return AEE_SUCCESS;
  }

  const HVX_Vector *accumulator_rows =
      (const HVX_Vector *)__builtin_assume_aligned(
          &vtcm_base[in_offset], HEXKL_HMX_ACTIVATION_ALIGNMENT);
  const size_t vectors_per_crouton = kTileRows;
  const size_t output_row_stride = (size_t)output_cols * sizeof(int32_t);

  uint32_t tile = 0;
  for (; tile + 4 <= num_n_tiles; tile += 4) {
    const HVX_Vector *crouton0_rows =
        accumulator_rows + (size_t)(tile + 0) * vectors_per_crouton;
    const HVX_Vector *crouton1_rows =
        accumulator_rows + (size_t)(tile + 1) * vectors_per_crouton;
    const HVX_Vector *crouton2_rows =
        accumulator_rows + (size_t)(tile + 2) * vectors_per_crouton;
    const HVX_Vector *crouton3_rows =
        accumulator_rows + (size_t)(tile + 3) * vectors_per_crouton;
    uint8_t *dst_row =
        (uint8_t *)&output_matrix[(size_t)dst_row0 * output_cols + dst_col0 +
                                  tile * kTileCols];
    for (uint32_t row = 0; row < rows_to_process; ++row) {
      HVX_Vector crouton0_row = *crouton0_rows++;
      HVX_Vector crouton1_row = *crouton1_rows++;
      HVX_Vector crouton2_row = *crouton2_rows++;
      HVX_Vector crouton3_row = *crouton3_rows++;
      store_unaligned(dst_row, crouton0_row);
      store_unaligned(dst_row + kVecBytes, crouton1_row);
      store_unaligned(dst_row + 2 * kVecBytes, crouton2_row);
      store_unaligned(dst_row + 3 * kVecBytes, crouton3_row);
      dst_row += output_row_stride;
    }
  }

  for (; tile < num_n_tiles; ++tile) {
    const HVX_Vector *crouton_rows =
        accumulator_rows + (size_t)tile * vectors_per_crouton;
    uint8_t *dst_row =
        (uint8_t *)&output_matrix[(size_t)dst_row0 * output_cols +
                                  (size_t)(tile_col + tile) * kTileCols];
    for (uint32_t row = 0; row < rows_to_process; ++row) {
      HVX_Vector value = *crouton_rows++;
      store_unaligned(dst_row, value);
      dst_row += output_row_stride;
    }
  }

  return AEE_SUCCESS;
}

#ifdef __cplusplus
}
#endif

#else // !(__hexagon__ && __HVX__)

#ifdef __cplusplus
extern "C" {
#endif

// Scalar fallbacks for builds without HVX, so the entry points stay linkable.
int hexkl_micro_hmx_copy_submatrix_to_8b_activation_hvx(
    uint8_t *vtcm_base, uint32_t out_offset, const uint8_t *input_matrix,
    uint32_t tile_row, uint32_t tile_col, uint32_t input_rows,
    uint32_t input_cols) {
  return hexkl_micro_hmx_copy_submatrix_to_8b_activation(
      vtcm_base, out_offset, input_matrix, tile_row, tile_col, input_rows,
      input_cols);
}

// Scalar implementation of the row-major-to-HMX U8 activation pack.
void hexkl_pack_activation_k_u8(uint8_t *vtcm_base, uint32_t out_offset,
                                const uint8_t *input_matrix, uint32_t tile_row,
                                uint32_t k_tile_start, uint32_t k_tile_count,
                                uint32_t input_cols) {
  const uint32_t tileBytes =
      HEXKL_HMX_INT8_BLOCK_N_ROW * HEXKL_HMX_INT8_BLOCK_N_COL;
  const uint32_t srcRow = tile_row * HEXKL_HMX_INT8_BLOCK_N_ROW;
  const size_t firstKByte = (size_t)k_tile_start * HEXKL_HMX_INT8_BLOCK_N_COL;
  for (uint32_t kTile = 0; kTile < k_tile_count; ++kTile)
    for (uint32_t row = 0; row < HEXKL_HMX_INT8_BLOCK_N_ROW; ++row) {
      const uint8_t *src = input_matrix + (size_t)(srcRow + row) * input_cols +
                           firstKByte +
                           (size_t)kTile * HEXKL_HMX_INT8_BLOCK_N_COL;
      uint8_t *dst = vtcm_base + out_offset + kTile * tileBytes +
                     (size_t)row * HEXKL_HMX_INT8_BLOCK_N_COL;
      memcpy(dst, src, HEXKL_HMX_INT8_BLOCK_N_COL);
    }
}

int hexkl_micro_hmx_copy_32b_to_submatrix_hvx(
    uint8_t *vtcm_base, uint32_t in_offset, int32_t *output_matrix,
    uint32_t tile_row, uint32_t tile_col, uint32_t output_rows,
    uint32_t output_cols) {
  return hexkl_micro_hmx_copy_32b_to_submatrix(
      vtcm_base, in_offset, output_matrix, tile_row, tile_col, output_rows,
      output_cols);
}

// Scalar implementation of the crouton-to-row-major I32 accumulator unpack.
int hexkl_unpack_accumulator_n_i32(uint8_t *vtcm_base, uint32_t in_offset,
                                   int32_t *output_matrix, uint32_t tile_row,
                                   uint32_t tile_col, uint32_t num_n_tiles,
                                   uint32_t output_rows, uint32_t output_cols) {
  for (uint32_t tile = 0; tile < num_n_tiles; ++tile) {
    hexkl_micro_hmx_copy_32b_to_submatrix(
        vtcm_base,
        in_offset + tile * HEXKL_HMX_INT8_BLOCK_N_ROW *
                        HEXKL_HMX_INT8_BLOCK_N_COL * sizeof(int32_t),
        output_matrix, tile_row, tile_col + tile, output_rows, output_cols);
  }
  return AEE_SUCCESS;
}

// Scalar counterpart of the HVX packer; preserves the same [N32][K32]
// destination ordering and WH byte layout.
// Scalar implementation of the row-major-to-HMX I8 weight pack.
void hexkl_pack_weight_kn_i8(uint8_t *dst, const int8_t *src,
                             uint32_t k_tile_count, uint32_t n_tile_count,
                             uint32_t src_row_stride_bytes) {
  for (uint32_t nTile = 0; nTile < n_tile_count; ++nTile) {
    for (uint32_t kTile = 0; kTile < k_tile_count; ++kTile) {
      uint8_t *dstTile = dst + ((size_t)nTile * k_tile_count + kTile) * 32 * 32;
      const uint8_t *srcTile = reinterpret_cast<const uint8_t *>(src) +
                               (size_t)kTile * 32 * src_row_stride_bytes +
                               (size_t)nTile * 32;
      for (uint32_t kGroup = 0; kGroup < 8; ++kGroup) {
        for (uint32_t n = 0; n < 32; ++n) {
          for (uint32_t kLane = 0; kLane < 4; ++kLane) {
            dstTile[kGroup * 128 + n * 4 + kLane] =
                srcTile[(size_t)(kGroup * 4 + kLane) * src_row_stride_bytes +
                        n];
          }
        }
      }
    }
  }
}

#ifdef __cplusplus
}
#endif

#endif // __hexagon__ && __HVX__
