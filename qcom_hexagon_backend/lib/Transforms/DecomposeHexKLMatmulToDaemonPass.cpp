//===- DecomposeHexKLMatmulToDaemonPass.cpp - hexkl.matmul -> daemon ops --===//
//
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause.
// For more license information:
//   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
//
//===----------------------------------------------------------------------===//
//
// Patterns to decompose hexkl::MatmulOp for the dedicated-HMX-thread (daemon)
// model.  Unlike DecomposeHexKLMatmulPass, which emits the inline accumulator
// loop (setup_acc_read / acc_clear / mm / acc_read) that each worker runs on
// its own HMX engine, this pass keeps only the worker-side layout ops and
// replaces the accumulator work with queued micro-HMX jobs. Static u8i8 and
// f16 shapes use a compile-time-configured per-worker workspace, preparing
// activations and N-output groups for reuse and falling back to K dispatch
// chunks when full K does not fit. The queue job ABI and daemon remain
// micro-granular in this implementation.
//
//===----------------------------------------------------------------------===//

#include "hexagon/Dialect/HexKL/IR/HexKLDialect.h"
#include "hexagon/Transforms/Transforms.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
// Runtime queue header: pure standard-C, reachable via the backend's
// include_directories(bin). Gives this pass the one true
// HMX_MICRO_QUEUE_LANE_DEPTH so the kRing invariant below is not a stale
// mirror.
#include <algorithm>
#include <limits>

#include "runtime/HMXMicroDaemon/HMXMicroDaemon.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "decompose-hexkl-matmul-to-daemon"

using namespace mlir;
using namespace hexagon;

#define GEN_PASS_DEF_DECOMPOSEHEXKLMATMULTODAEMON
#include "hexagon/Transforms/Passes.h.inc"

namespace {

// HMX block geometry and alignment, mirrored from the HexKL addon header
// hexkl_micro.h. That header is the device addon's (built against the Hexagon
// toolchain by bin/runtime), so it is NOT on this host pass's include path --
// hence these copies. Names match the addon macros so they stay greppable if
// the addon changes.
//
// Int8 blocks are 64x32x32, not f16 blocks rescaled by element size: activation
// tiles are 2048 B and i32 accumulator tiles are 8192 B.
static constexpr int64_t kHmxActivationAlignment = 2048; // ..._ACTIVATION_...
static constexpr int64_t kHmxWeightsAlignment = 128;     // ..._WEIGHTS_...
static constexpr int64_t kF16BlockRows = 32;             // ..._F16_BLOCK_N_ROW
static constexpr int64_t kF16BlockCols = 32;             // ..._F16_BLOCK_N_COL
static constexpr int64_t kF16BlockInner = 32;  // ..._F16_BLOCK_N_INNER
static constexpr int64_t kInt8BlockRows = 64;  // ..._INT8_BLOCK_N_ROW
static constexpr int64_t kInt8BlockCols = 32;  // ..._INT8_BLOCK_N_COL
static constexpr int64_t kInt8BlockInner = 32; // ..._INT8_BLOCK_N_INNER

// Maximum consecutive K-tiles reducible in one deep-mm dispatch (mirrored from
// the HMXMicroDaemon.h limits, which mirror the HexKL addon limits).
static constexpr int64_t kDeepDepthU8I8 = HMX_MICRO_DEEP_DEPTH_U8I8;

// Legacy ring-path VTCM layout, used by f16 and dynamic-shape matmuls. Static
// u8i8 matmuls use U8I8DaemonPlan instead. These constants allocate tile slots;
// they do not implement Phase 2 producer/consumer ping-pong or DMA pipelining.
// Layout: [activation ring | weight ring | flat outputs | accumulator outputs |
// scratch buffers]. Ring depth must exceed queue depth to keep a slot from
// being overwritten while its job is still queued. Extra depth permits worker
// runahead but consumes VTCM, so it is not inherently a performance win.
static constexpr int64_t kRing = 8; // Activation/weight ring slots per worker.
static constexpr int64_t kNumFlat =
    1; // Flat-result slots; currently single-buffered.
static constexpr int64_t kNumAcc =
    1; // Acc-read slots; currently single-buffered.
static constexpr int64_t kNumScr =
    1; // Conversion scratch slots; currently single-buffered.

static constexpr int64_t kRingMask = kRing - 1;
static_assert((kRing & kRingMask) == 0, "kRing must be a power of two");
// Enforce the WAR invariant documented above: dispatch backpressure bounds
// outstanding jobs to the lane depth, and a ring slot is reused every kRing
// K-blocks, so its prior tile is drained before reuse only when kRing exceeds
// the lane depth. Was comment-only; assert it against the real queue constant.
static_assert(kRing >= HMX_MICRO_QUEUE_LANE_DEPTH + 1,
              "kRing must exceed HMX_MICRO_QUEUE_LANE_DEPTH so dispatch "
              "backpressure drains a ring slot's prior tile before reuse");

// Legacy ring-path VTCM layout, in bytes. Offsets are relative to one worker's
// VTCM slice; `perInstBytes` is the complete slice size. Tile sizes and block
// dimensions follow the element type's HMX geometry.
struct TileLayout {
  int64_t actTileBytes;  // One activation slot's size and ring stride.
  int64_t wgtTileBytes;  // One weight slot's size and ring stride.
  int64_t flatTileBytes; // One flat result slot; zero when unused.
  int64_t accTileBytes;  // One HMX accumulator-read result slot.
  int64_t scrTileBytes;  // One layout-conversion scratch slot; zero if unused.
  int64_t rowBlockRows;  // M rows in one physical HMX output tile.
  int64_t colBlockCols;  // N columns in one physical HMX output tile.
  int64_t innerBlock;    // K elements in one physical HMX reduction tile.
  int64_t wgtBase;       // Start of the weight ring in the worker slice.
  int64_t flatOff;       // Start of flat-result storage.
  int64_t accOff;        // Start of accumulator-read result storage.
  int64_t scrOff;        // Start of conversion scratch storage.
  int64_t perInstBytes; // Total bytes reserved for this worker's legacy layout.
};

// Builds the legacy per-worker ring layout and records each buffer's byte
// offset.
static constexpr TileLayout
makeTileLayout(int64_t actTileBytes, int64_t wgtTileBytes,
               int64_t flatTileBytes, int64_t accTileBytes,
               int64_t scrTileBytes, int64_t rowBlockRows, int64_t colBlockCols,
               int64_t innerBlock) {
  TileLayout l{};
  l.actTileBytes = actTileBytes;
  l.wgtTileBytes = wgtTileBytes;
  l.flatTileBytes = flatTileBytes;
  l.accTileBytes = accTileBytes;
  l.scrTileBytes = scrTileBytes;
  l.rowBlockRows = rowBlockRows;
  l.colBlockCols = colBlockCols;
  l.innerBlock = innerBlock;
  l.wgtBase = kRing * actTileBytes;
  l.flatOff = l.wgtBase + kRing * wgtTileBytes;
  l.accOff = l.flatOff + kNumFlat * flatTileBytes;
  l.scrOff = l.accOff + kNumAcc * accTileBytes;
  l.perInstBytes = l.scrOff + kNumScr * scrTileBytes;
  return l;
}

// F16 uses 32x32, 2048-byte tiles and staged activation/result conversion.
static constexpr int64_t kF16ActTileBytes = kF16BlockRows * kF16BlockInner * 2;
static constexpr int64_t kF16WgtTileBytes = kF16BlockInner * kF16BlockCols * 2;
static constexpr int64_t kF16ResTileBytes = kF16BlockRows * kF16BlockCols * 2;
static constexpr TileLayout kF16Layout = makeTileLayout(
    kF16ActTileBytes, kF16WgtTileBytes, kF16ResTileBytes, kF16ResTileBytes,
    kF16ActTileBytes, kF16BlockRows, kF16BlockCols, kF16BlockInner);

// u8i8 uses 2048/1024/8192-byte activation/weight/accumulator tiles. Its fused
// load and store operations need no flat or scratch staging.
static constexpr int64_t kU8I8ActTileBytes =
    kInt8BlockRows * kInt8BlockInner * 1;
static constexpr int64_t kU8I8WgtTileBytes =
    kInt8BlockInner * kInt8BlockCols * 1;
static constexpr int64_t kU8I8AccTileBytes =
    kInt8BlockRows * kInt8BlockCols * 4;
static constexpr TileLayout kU8I8Layout = makeTileLayout(
    kU8I8ActTileBytes, kU8I8WgtTileBytes, /*flatTileBytes=*/0,
    kU8I8AccTileBytes,
    /*scrTileBytes=*/0, kInt8BlockRows, kInt8BlockCols, kInt8BlockInner);

// Addon alignment preconditions: activation slot and thread strides must align,
// as must the weight base and stride.
static_assert(kF16Layout.actTileBytes % kHmxActivationAlignment == 0 &&
                  kU8I8Layout.actTileBytes % kHmxActivationAlignment == 0,
              "activation ring stride must be HEXKL_HMX_ACTIVATION_ALIGNMENT "
              "aligned");
static_assert(kF16Layout.perInstBytes % kHmxActivationAlignment == 0 &&
                  kU8I8Layout.perInstBytes % kHmxActivationAlignment == 0,
              "per-instance stride must keep each thread's activation offsets "
              "HEXKL_HMX_ACTIVATION_ALIGNMENT aligned");
static_assert(kF16Layout.wgtBase % kHmxWeightsAlignment == 0 &&
                  kU8I8Layout.wgtBase % kHmxWeightsAlignment == 0 &&
                  kF16Layout.wgtTileBytes % kHmxWeightsAlignment == 0 &&
                  kU8I8Layout.wgtTileBytes % kHmxWeightsAlignment == 0,
              "weight base and ring stride must be "
              "HEXKL_HMX_WEIGHTS_ALIGNMENT aligned");

// MatmulExecutionStrategy options:
//
// FullOutputStripe retains full K and all N32 output tiles together
// NStreamed retains full K but processes N in output groups. This is done so
// that the weight tile can be used for all N32 output tiles in the group.
// KNStreamed processes K in dispatch chunks, preserving each N32 accumulator
// across chunks; a group may retain any number of completed N32 outputs.
//
// M is tiled to the physical row height for the operand type: 32 for f16,
// 64 for u8i8.

enum class MatmulExecutionStrategy { FullOutputStripe, NStreamed, KNStreamed };

// Compile-time VTCM plan for one static u8i8 matmul. Tile counts refer to full
// physical K32/N32 tiles; partial physical HMX tiles are rejected separately.
// The fit helper consumes proposed tile counts and returns aligned offsets and
// total bytes; those temporary counts do not need to be stored in this plan.
struct U8I8DaemonPlan {
  int64_t kTiles;               // Total complete K32 tiles in the reduction
  int64_t nTiles;               // Total complete N32 output tiles
  int64_t nTilesPerOutputGroup; // Maximum N32 tiles retained per output group
  int64_t kTilesPerDispatch; // K32 tiles in one deep dispatch; for KNStreamed,
                             // also the staged K-chunk size.
  int64_t wgtBase;           // Byte offset of weights within the worker slice
  int64_t accBase;           // Byte offset of outputs within the worker slice
  int64_t requiredBytes; // Aligned workspace size; must not exceed the budget
  MatmulExecutionStrategy strategy;
};

// Rounds a byte offset up to the requested alignment.
static int64_t alignToBytes(int64_t bytes, int64_t alignment) {
  return ((bytes + alignment - 1) / alignment) * alignment;
}

// Places the activation region at offset zero, then aligns and places weights
// and accumulator outputs. Returns false when these regions exceed the worker
// budget.
static bool computeU8I8VtcmLayout(int64_t budgetBytes, int64_t actTileCount,
                                  int64_t wgtTileCount, int64_t accTileCount,
                                  int64_t &wgtBase, int64_t &accBase,
                                  int64_t &requiredBytes) {
  __int128 actBytes = static_cast<__int128>(actTileCount) * kU8I8ActTileBytes;
  __int128 wgtBytes = static_cast<__int128>(wgtTileCount) * kU8I8WgtTileBytes;
  __int128 accBytes = static_cast<__int128>(accTileCount) * kU8I8AccTileBytes;
  if (actBytes > budgetBytes || wgtBytes > budgetBytes ||
      accBytes > budgetBytes)
    return false;

  wgtBase =
      alignToBytes(static_cast<int64_t>(actBytes), kHmxActivationAlignment);
  __int128 accStart = static_cast<__int128>(wgtBase) + wgtBytes;
  if (accStart > budgetBytes)
    return false;
  accBase =
      alignToBytes(static_cast<int64_t>(accStart), kHmxActivationAlignment);
  __int128 total = static_cast<__int128>(accBase) + accBytes;
  if (total > budgetBytes)
    return false;
  requiredBytes = static_cast<int64_t>(total);
  return true;
}

// Chooses a VTCM-feasible strategy, preferring full K and reducing output-group
// width before falling back to the largest K dispatch chunk that fits.
static FailureOr<U8I8DaemonPlan> makeU8I8DaemonPlan(int64_t mDim, int64_t kDim,
                                                    int64_t nDim,
                                                    int64_t budgetBytes,
                                                    int64_t n32GroupLimit) {
  if (mDim <= 0 || kDim <= 0 || nDim <= 0 || mDim % kInt8BlockRows != 0 ||
      kDim % kInt8BlockInner != 0 || nDim % kInt8BlockCols != 0 ||
      n32GroupLimit < 0)
    return failure();

  U8I8DaemonPlan plan{};
  plan.kTiles = kDim / kInt8BlockInner;
  plan.nTiles = nDim / kInt8BlockCols;
  int64_t maxNTilesPerOutputGroup =
      n32GroupLimit == 0 ? plan.nTiles : std::min(plan.nTiles, n32GroupLimit);

  int64_t wgtBase = 0;
  int64_t accBase = 0;
  int64_t requiredBytes = 0;
  auto commitPlan = [&](int64_t candidateNTilesPerOutputGroup,
                        int64_t kTilesPerDispatch,
                        MatmulExecutionStrategy strategy) {
    plan.nTilesPerOutputGroup = candidateNTilesPerOutputGroup;
    plan.kTilesPerDispatch = kTilesPerDispatch;
    plan.wgtBase = wgtBase;
    plan.accBase = accBase;
    plan.requiredBytes = requiredBytes;
    plan.strategy = strategy;
  };

  // Preserve full K and retain a whole N-output group of weights and outputs.
  // Reduce output-group width only as much as needed to fit the configured
  // workspace.
  for (int64_t candidateNTilesPerOutputGroup = maxNTilesPerOutputGroup;
       candidateNTilesPerOutputGroup > 0; --candidateNTilesPerOutputGroup) {
    if (computeU8I8VtcmLayout(budgetBytes, plan.kTiles,
                              plan.kTiles * candidateNTilesPerOutputGroup,
                              candidateNTilesPerOutputGroup, wgtBase, accBase,
                              requiredBytes)) {
      MatmulExecutionStrategy strategy =
          candidateNTilesPerOutputGroup == plan.nTiles
              ? MatmulExecutionStrategy::FullOutputStripe
              : MatmulExecutionStrategy::NStreamed;
      commitPlan(candidateNTilesPerOutputGroup,
                 std::min(plan.kTiles, kDeepDepthU8I8), strategy);
      return plan;
    }
  }

  // Full K does not fit. Maximize K32 tiles per dispatch first, then use the
  // remaining VTCM for the widest N32 output group. Keep each
  // output tile's accumulator ownership across all K dispatch chunks before
  // moving on.
  int64_t maxKTilesPerDispatch = std::min(
      plan.kTiles,
      std::min(kDeepDepthU8I8, (budgetBytes - kU8I8AccTileBytes) /
                                   (kU8I8ActTileBytes + kU8I8WgtTileBytes)));
  for (int64_t kTilesPerDispatch = maxKTilesPerDispatch; kTilesPerDispatch > 0;
       --kTilesPerDispatch) {
    for (int64_t candidateNTilesPerOutputGroup = maxNTilesPerOutputGroup;
         candidateNTilesPerOutputGroup > 0; --candidateNTilesPerOutputGroup) {
      if (!computeU8I8VtcmLayout(
              budgetBytes, kTilesPerDispatch, kTilesPerDispatch,
              candidateNTilesPerOutputGroup, wgtBase, accBase, requiredBytes))
        continue;
      commitPlan(candidateNTilesPerOutputGroup, kTilesPerDispatch,
                 MatmulExecutionStrategy::KNStreamed);
      return plan;
    }
  }
  return failure();
}

struct F16DaemonPlan {
  int64_t kTiles;
  int64_t nTiles;
  int64_t nTilesPerOutputGroup;
  int64_t kTilesPerDispatch;
  int64_t wgtBase;
  int64_t accBase;
  int64_t scratchBase;
  int64_t requiredBytes;
  MatmulExecutionStrategy strategy;
};

// Computes aligned per-worker VTCM offsets for activation, weight, accumulator,
// and output-conversion scratch buffers, and checks the total against the
// budget.
static bool computeF16VtcmLayout(int64_t budgetBytes, int64_t actTileCount,
                                 int64_t wgtTileCount, int64_t accTileCount,
                                 int64_t &wgtBase, int64_t &accBase,
                                 int64_t &scratchBase, int64_t &requiredBytes) {
  __int128 actBytes = static_cast<__int128>(actTileCount) * kF16ActTileBytes;
  __int128 wgtBytes = static_cast<__int128>(wgtTileCount) * kF16WgtTileBytes;
  __int128 accBytes = static_cast<__int128>(accTileCount) * kF16ResTileBytes;
  if (actBytes > budgetBytes || wgtBytes > budgetBytes ||
      accBytes + kF16ResTileBytes > budgetBytes)
    return false;

  __int128 alignedWgtBase =
      alignToBytes(static_cast<int64_t>(actBytes), kHmxActivationAlignment);
  __int128 alignedAccBase = alignToBytes(
      static_cast<int64_t>(alignedWgtBase + wgtBytes), kHmxActivationAlignment);
  __int128 alignedScratchBase = alignToBytes(
      static_cast<int64_t>(alignedAccBase + accBytes), kHmxActivationAlignment);
  __int128 total = alignedScratchBase + kF16ResTileBytes;
  if (total > budgetBytes)
    return false;

  wgtBase = static_cast<int64_t>(alignedWgtBase);
  accBase = static_cast<int64_t>(alignedAccBase);
  scratchBase = static_cast<int64_t>(alignedScratchBase);
  requiredBytes = static_cast<int64_t>(total);
  return true;
}

// Selects a static F16 strategy and its per-worker VTCM layout.
static FailureOr<F16DaemonPlan> makeF16DaemonPlan(int64_t mDim, int64_t kDim,
                                                  int64_t nDim,
                                                  int64_t budgetBytes,
                                                  int64_t n32GroupLimit) {
  if (mDim <= 0 || kDim <= 0 || nDim <= 0 || mDim % kF16BlockRows != 0 ||
      kDim % kF16BlockInner != 0 || nDim % kF16BlockCols != 0 ||
      n32GroupLimit < 0)
    return failure();

  F16DaemonPlan plan{};
  plan.kTiles = kDim / kF16BlockInner;
  plan.nTiles = nDim / kF16BlockCols;
  int64_t maxNTilesPerOutputGroup =
      n32GroupLimit == 0 ? plan.nTiles : std::min(plan.nTiles, n32GroupLimit);

  int64_t wgtBase = 0;
  int64_t accBase = 0;
  int64_t scratchBase = 0;
  int64_t requiredBytes = 0;
  auto commitPlan = [&](int64_t nTilesPerOutputGroup, int64_t kTilesPerDispatch,
                        MatmulExecutionStrategy strategy) {
    plan.nTilesPerOutputGroup = nTilesPerOutputGroup;
    plan.kTilesPerDispatch = kTilesPerDispatch;
    plan.wgtBase = wgtBase;
    plan.accBase = accBase;
    plan.scratchBase = scratchBase;
    plan.requiredBytes = requiredBytes;
    plan.strategy = strategy;
  };

  for (int64_t nTilesPerOutputGroup = maxNTilesPerOutputGroup;
       nTilesPerOutputGroup > 0; --nTilesPerOutputGroup) {
    if (!computeF16VtcmLayout(
            budgetBytes, plan.kTiles, plan.kTiles * nTilesPerOutputGroup,
            nTilesPerOutputGroup, wgtBase, accBase, scratchBase, requiredBytes))
      continue;
    MatmulExecutionStrategy strategy =
        nTilesPerOutputGroup == plan.nTiles
            ? MatmulExecutionStrategy::FullOutputStripe
            : MatmulExecutionStrategy::NStreamed;
    commitPlan(nTilesPerOutputGroup,
               std::min<int64_t>(plan.kTiles, HMX_MICRO_DEEP_DEPTH_F16),
               strategy);
    return plan;
  }

  int64_t maxKWindowTiles =
      std::min<int64_t>(plan.kTiles, HMX_MICRO_DEEP_DEPTH_F16);
  for (int64_t kTilesPerDispatch = maxKWindowTiles; kTilesPerDispatch > 0;
       --kTilesPerDispatch) {
    for (int64_t nTilesPerOutputGroup = maxNTilesPerOutputGroup;
         nTilesPerOutputGroup > 0; --nTilesPerOutputGroup) {
      if (!computeF16VtcmLayout(budgetBytes, kTilesPerDispatch,
                                kTilesPerDispatch, nTilesPerOutputGroup,
                                wgtBase, accBase, scratchBase, requiredBytes))
        continue;
      commitPlan(nTilesPerOutputGroup, kTilesPerDispatch,
                 MatmulExecutionStrategy::KNStreamed);
      return plan;
    }
  }
  return failure();
}

// MLIR values and plan-derived constants shared by the static-u8i8 emitters.
// `tidBase` globalizes worker-local VTCM offsets; `i32GlobalWgtBase` and
// `i32GlobalAccBase` are precomputed bases for the corresponding slot helpers.
// Dimension values are kept both as index loop bounds and as i32 operands for
// HexKL layout/copy operations.
struct U8I8RewriteContext {
  // Source/destination operands and daemon handles used by emitted operations.
  PatternRewriter &rewriter;
  Value lhs;
  Value rhs;
  Value result;
  Value vtcm;
  Value queue;
  Value threadId;
  Location loc;
  Type i32Ty;
  // Plan-derived static trip counts and maximum N-group width.
  int64_t kTilesStatic;
  int64_t kTilesPerDispatchStatic;
  int64_t nOutputGroupsStatic;
  int64_t nTilesPerOutputGroupStatic;
  bool nTilesDivideEvenlyIntoOutputGroups;
  // Constants and SSA values shared by the strategy-specific emitters.
  Value i32Zero;
  Value idx0;
  Value idx1;
  Value rowStep;
  Value colStep;
  Value kTilesBound;
  Value idxKTilesPerDispatch;
  Value i32KTilesPerDispatch;
  Value kLastTile;
  Value nTilesBound;
  Value nOutputGroupsBound;
  Value idxTilesPerOutputGroup;
  Value i32TilesPerOutputGroup;
  Value i32RowBlock;
  Value i32ColBlock;
  Value i32ActTileBytes;
  Value i32WgtTileBytes;
  Value i32AccTileBytes;
  Value i32WgtBase;
  Value i32AccBase;
  Value i32KTileCount;
  Value i32GlobalWgtBase;
  Value i32GlobalAccBase;
  // Runtime dimensions and the worker's base offset into the shared VTCM map.
  Value dimM;
  Value dimN;
  Value rows;
  Value inner;
  Value cols;
  Value tidBase;

  // Materializes plan constants and dimensions used by the u8i8 emitters.
  U8I8RewriteContext(hexkl::MatmulOp op, PatternRewriter &rewriter, Value lhs,
                     Value rhs, Value result, Value vtcm, Value queue,
                     Value threadId, int64_t vtcmBudgetBytes,
                     const U8I8DaemonPlan &plan)
      : rewriter(rewriter), lhs(lhs), rhs(rhs), result(result), vtcm(vtcm),
        queue(queue), threadId(threadId), loc(op.getLoc()),
        i32Ty(rewriter.getI32Type()), kTilesStatic(plan.kTiles),
        kTilesPerDispatchStatic(plan.kTilesPerDispatch),
        nOutputGroupsStatic((plan.nTiles + plan.nTilesPerOutputGroup - 1) /
                            plan.nTilesPerOutputGroup),
        nTilesPerOutputGroupStatic(plan.nTilesPerOutputGroup),
        nTilesDivideEvenlyIntoOutputGroups(
            (plan.nTiles % plan.nTilesPerOutputGroup) == 0) {
    i32Zero = arith::ConstantIntOp::create(rewriter, loc, i32Ty, 0);
    idx0 = arith::ConstantIndexOp::create(rewriter, loc, 0);
    idx1 = arith::ConstantIndexOp::create(rewriter, loc, 1);
    rowStep = arith::ConstantIndexOp::create(rewriter, loc, kInt8BlockRows);
    colStep = arith::ConstantIndexOp::create(rewriter, loc, kInt8BlockCols);
    kTilesBound = arith::ConstantIndexOp::create(rewriter, loc, plan.kTiles);
    idxKTilesPerDispatch =
        arith::ConstantIndexOp::create(rewriter, loc, plan.kTilesPerDispatch);
    i32KTilesPerDispatch = arith::ConstantIntOp::create(rewriter, loc, i32Ty,
                                                        plan.kTilesPerDispatch);
    kLastTile = arith::ConstantIndexOp::create(rewriter, loc, plan.kTiles - 1);
    nTilesBound = arith::ConstantIndexOp::create(rewriter, loc, plan.nTiles);
    nOutputGroupsBound =
        arith::ConstantIndexOp::create(rewriter, loc, nOutputGroupsStatic);
    idxTilesPerOutputGroup = arith::ConstantIndexOp::create(
        rewriter, loc, plan.nTilesPerOutputGroup);
    i32TilesPerOutputGroup = arith::ConstantIntOp::create(
        rewriter, loc, i32Ty, plan.nTilesPerOutputGroup);
    i32RowBlock =
        arith::ConstantIntOp::create(rewriter, loc, i32Ty, kInt8BlockRows);
    i32ColBlock =
        arith::ConstantIntOp::create(rewriter, loc, i32Ty, kInt8BlockCols);
    i32ActTileBytes =
        arith::ConstantIntOp::create(rewriter, loc, i32Ty, kU8I8ActTileBytes);
    i32WgtTileBytes =
        arith::ConstantIntOp::create(rewriter, loc, i32Ty, kU8I8WgtTileBytes);
    i32AccTileBytes =
        arith::ConstantIntOp::create(rewriter, loc, i32Ty, kU8I8AccTileBytes);
    i32WgtBase =
        arith::ConstantIntOp::create(rewriter, loc, i32Ty, plan.wgtBase);
    i32AccBase =
        arith::ConstantIntOp::create(rewriter, loc, i32Ty, plan.accBase);
    i32KTileCount =
        arith::ConstantIntOp::create(rewriter, loc, i32Ty, plan.kTiles);
    dimM = memref::DimOp::create(rewriter, loc, lhs, idx0);
    dimN = memref::DimOp::create(rewriter, loc, rhs, idx1);
    rows = arith::IndexCastOp::create(rewriter, loc, i32Ty, dimM);
    Value dimK = memref::DimOp::create(rewriter, loc, lhs, idx1);
    inner = arith::IndexCastOp::create(rewriter, loc, i32Ty, dimK);
    cols = arith::IndexCastOp::create(rewriter, loc, i32Ty, dimN);
    Value perInstanceBytes =
        arith::ConstantIntOp::create(rewriter, loc, i32Ty, vtcmBudgetBytes);
    tidBase = arith::MulIOp::create(rewriter, loc, threadId, perInstanceBytes);
    // Pre-fold the per-worker weight / acc bases so the common offset helpers
    // avoid the trailing (wgtBase + tidBase) / (accBase + tidBase) adds inside
    // every loop body.
    i32GlobalWgtBase =
        arith::AddIOp::create(rewriter, loc, tidBase, i32WgtBase);
    i32GlobalAccBase =
        arith::AddIOp::create(rewriter, loc, tidBase, i32AccBase);
  }

  // Adds the current worker's base to a local VTCM offset.
  Value globalOffset(OpBuilder &builder, Location location,
                     Value localOffset) const {
    return arith::AddIOp::create(builder, location, tidBase, localOffset);
  }

  // Computes the VTCM offset of an activation ring slot.
  Value actOffsetForSlot(OpBuilder &builder, Location location,
                         Value slot) const {
    Value bytes =
        arith::MulIOp::create(builder, location, slot, i32ActTileBytes);
    return globalOffset(builder, location, bytes);
  }

  // Computes the VTCM offset of a weight ring slot.
  Value weightOffsetForSlot(OpBuilder &builder, Location location,
                            Value slot) const {
    Value bytes =
        arith::MulIOp::create(builder, location, slot, i32WgtTileBytes);
    return arith::AddIOp::create(builder, location, i32GlobalWgtBase, bytes);
  }

  // Computes the VTCM offset of an accumulator output tile.
  Value accOffsetForTile(OpBuilder &builder, Location location,
                         Value tile) const {
    Value bytes =
        arith::MulIOp::create(builder, location, tile, i32AccTileBytes);
    return arith::AddIOp::create(builder, location, i32GlobalAccBase, bytes);
  }
};

// Holds plan-derived values used to emit static F16 matmul operations.
struct F16RewriteContext {
  PatternRewriter &rewriter;
  Value lhs;
  Value rhs;
  Value result;
  Value vtcm;
  Value queue;
  Value threadId;
  Location loc;
  Type i32Ty;
  int64_t kTilesStatic;
  int64_t kTilesPerDispatchStatic;
  int64_t nOutputGroupsStatic;
  bool nTilesDivideEvenlyIntoOutputGroups;
  Value i32Zero;
  Value idx0;
  Value idx1;
  Value rowStep;
  Value kTilesBound;
  Value nTilesBound;
  Value nOutputGroupsBound;
  Value idxTilesPerOutputGroup;
  Value idxKTilesPerDispatch;
  Value i32TilesPerOutputGroup;
  Value i32RowBlock;
  Value i32ActTileBytes;
  Value i32WgtTileBytes;
  Value i32AccTileBytes;
  Value i32KTileCount;
  Value i32WgtBase;
  Value i32AccBase;
  Value i32ScratchBase;
  Value i32GlobalWgtBase;
  Value i32GlobalAccBase;
  Value i32GlobalScratchBase;
  Value dimM;
  Value rows;
  Value inner;
  Value cols;
  Value tidBase;

  // Materializes plan constants and dimensions used by the F16 emitters.
  F16RewriteContext(hexkl::MatmulOp op, PatternRewriter &rewriter, Value lhs,
                    Value rhs, Value result, Value vtcm, Value queue,
                    Value threadId, int64_t budgetBytes,
                    const F16DaemonPlan &plan)
      : rewriter(rewriter), lhs(lhs), rhs(rhs), result(result), vtcm(vtcm),
        queue(queue), threadId(threadId), loc(op.getLoc()),
        i32Ty(rewriter.getI32Type()), kTilesStatic(plan.kTiles),
        kTilesPerDispatchStatic(plan.kTilesPerDispatch),
        nOutputGroupsStatic((plan.nTiles + plan.nTilesPerOutputGroup - 1) /
                            plan.nTilesPerOutputGroup),
        nTilesDivideEvenlyIntoOutputGroups(
            plan.nTiles % plan.nTilesPerOutputGroup == 0) {
    i32Zero = arith::ConstantIntOp::create(rewriter, loc, i32Ty, 0);
    idx0 = arith::ConstantIndexOp::create(rewriter, loc, 0);
    idx1 = arith::ConstantIndexOp::create(rewriter, loc, 1);
    rowStep = arith::ConstantIndexOp::create(rewriter, loc, kF16BlockRows);
    kTilesBound = arith::ConstantIndexOp::create(rewriter, loc, plan.kTiles);
    nTilesBound = arith::ConstantIndexOp::create(rewriter, loc, plan.nTiles);
    nOutputGroupsBound =
        arith::ConstantIndexOp::create(rewriter, loc, nOutputGroupsStatic);
    idxTilesPerOutputGroup = arith::ConstantIndexOp::create(
        rewriter, loc, plan.nTilesPerOutputGroup);
    idxKTilesPerDispatch =
        arith::ConstantIndexOp::create(rewriter, loc, plan.kTilesPerDispatch);
    i32TilesPerOutputGroup = arith::ConstantIntOp::create(
        rewriter, loc, i32Ty, plan.nTilesPerOutputGroup);
    i32RowBlock =
        arith::ConstantIntOp::create(rewriter, loc, i32Ty, kF16BlockRows);
    i32ActTileBytes =
        arith::ConstantIntOp::create(rewriter, loc, i32Ty, kF16ActTileBytes);
    i32WgtTileBytes =
        arith::ConstantIntOp::create(rewriter, loc, i32Ty, kF16WgtTileBytes);
    i32AccTileBytes =
        arith::ConstantIntOp::create(rewriter, loc, i32Ty, kF16ResTileBytes);
    i32KTileCount =
        arith::ConstantIntOp::create(rewriter, loc, i32Ty, plan.kTiles);
    i32WgtBase =
        arith::ConstantIntOp::create(rewriter, loc, i32Ty, plan.wgtBase);
    i32AccBase =
        arith::ConstantIntOp::create(rewriter, loc, i32Ty, plan.accBase);
    i32ScratchBase =
        arith::ConstantIntOp::create(rewriter, loc, i32Ty, plan.scratchBase);
    dimM = memref::DimOp::create(rewriter, loc, lhs, idx0);
    rows = arith::IndexCastOp::create(rewriter, loc, i32Ty, dimM);
    Value dimK = memref::DimOp::create(rewriter, loc, lhs, idx1);
    inner = arith::IndexCastOp::create(rewriter, loc, i32Ty, dimK);
    Value dimN = memref::DimOp::create(rewriter, loc, rhs, idx1);
    cols = arith::IndexCastOp::create(rewriter, loc, i32Ty, dimN);
    Value perWorker =
        arith::ConstantIntOp::create(rewriter, loc, i32Ty, budgetBytes);
    tidBase = arith::MulIOp::create(rewriter, loc, threadId, perWorker);
    i32GlobalWgtBase =
        arith::AddIOp::create(rewriter, loc, tidBase, i32WgtBase);
    i32GlobalAccBase =
        arith::AddIOp::create(rewriter, loc, tidBase, i32AccBase);
    i32GlobalScratchBase =
        arith::AddIOp::create(rewriter, loc, tidBase, i32ScratchBase);
  }

  // Computes a worker-local activation tile offset.
  Value actOffset(OpBuilder &builder, Location loc, Value tile) const {
    return arith::AddIOp::create(
        builder, loc, tidBase,
        arith::MulIOp::create(builder, loc, tile, i32ActTileBytes));
  }

  // Computes a worker-local weight tile offset.
  Value weightOffset(OpBuilder &builder, Location loc, Value tile) const {
    return arith::AddIOp::create(
        builder, loc, i32GlobalWgtBase,
        arith::MulIOp::create(builder, loc, tile, i32WgtTileBytes));
  }

  // Computes a worker-local accumulator tile offset.
  Value accOffset(OpBuilder &builder, Location loc, Value tile) const {
    return arith::AddIOp::create(
        builder, loc, i32GlobalAccBase,
        arith::MulIOp::create(builder, loc, tile, i32AccTileBytes));
  }
};

struct OutputGroupBounds {
  Value firstNTile;
  Value nTilesInOutputGroup;
};

using U8I8OutputGroupBounds = OutputGroupBounds;

// Compute per-output-group bounds from an output-group index (not a column byte
// offset). When nTiles is a compile-time multiple of nTilesPerOutputGroup the
// active-tile count is just the hoisted index constant; otherwise the last
// output group's partial count comes from a single subi+minui pair.
template <typename RewriteContext>
static OutputGroupBounds getOutputGroupBounds(const RewriteContext &ctx,
                                              OpBuilder &builder, Location loc,
                                              Value outputGroupIdx) {
  Value outputGroupIdxI32 =
      arith::IndexCastOp::create(builder, loc, ctx.i32Ty, outputGroupIdx);
  Value firstNTile = arith::MulIOp::create(builder, loc, outputGroupIdxI32,
                                           ctx.i32TilesPerOutputGroup);
  Value nTilesInOutputGroup;
  if (ctx.nTilesDivideEvenlyIntoOutputGroups) {
    nTilesInOutputGroup = ctx.idxTilesPerOutputGroup;
  } else {
    Value firstNTileIndex = arith::MulIOp::create(builder, loc, outputGroupIdx,
                                                  ctx.idxTilesPerOutputGroup);
    Value remaining =
        arith::SubIOp::create(builder, loc, ctx.nTilesBound, firstNTileIndex);
    nTilesInOutputGroup = arith::MinUIOp::create(builder, loc, remaining,
                                                 ctx.idxTilesPerOutputGroup);
  }
  return {firstNTile, nTilesInOutputGroup};
}

// Emits the output-group loop, eliding it when the plan contains only one
// group.
template <typename RewriteContext, typename OutputGroupBody>
static void emitOutputGroupLoop(const RewriteContext &ctx, OpBuilder &builder,
                                Location loc, OutputGroupBody &&body) {
  if (ctx.nOutputGroupsStatic == 1) {
    body(builder, loc,
         OutputGroupBounds{ctx.i32Zero, ctx.idxTilesPerOutputGroup});
    return;
  }

  scf::ForOp::create(
      builder, loc, ctx.idx0, ctx.nOutputGroupsBound, ctx.idx1, ValueRange{},
      [&](OpBuilder &outputGroupBuilder, Location outputGroupLoc,
          Value outputGroupIdx, ValueRange) {
        body(outputGroupBuilder, outputGroupLoc,
             getOutputGroupBounds(ctx, outputGroupBuilder, outputGroupLoc,
                                  outputGroupIdx));
        scf::YieldOp::create(outputGroupBuilder, outputGroupLoc);
      });
}

// Maps an output row to its physical HMX row tile.
template <typename RewriteContext>
static Value getOutputRowTile(const RewriteContext &ctx, OpBuilder &builder,
                              Location loc, Value row) {
  Value rowI32 = arith::IndexCastOp::create(builder, loc, ctx.i32Ty, row);
  return arith::DivUIOp::create(builder, loc, rowI32, ctx.i32RowBlock);
}

// Emits the schedule that keeps full K and all N tiles resident.
template <typename RewriteContext, typename StrategyPolicy>
static void emitFullOutputStripe(const RewriteContext &ctx,
                                 StrategyPolicy &policy) {
  policy.prepareAllWeights(ctx, ctx.rewriter, ctx.loc);
  scf::ForOp::create(
      ctx.rewriter, ctx.loc, ctx.idx0, ctx.dimM, ctx.rowStep, ValueRange{},
      [&](OpBuilder &rowBuilder, Location rowLoc, Value row, ValueRange) {
        Value rowTile = getOutputRowTile(ctx, rowBuilder, rowLoc, row);
        policy.prepareActivations(ctx, rowBuilder, rowLoc, rowTile);
        emitOutputGroupLoop(
            ctx, rowBuilder, rowLoc,
            [&](OpBuilder &groupBuilder, Location groupLoc,
                OutputGroupBounds group) {
              scf::ForOp::create(
                  groupBuilder, groupLoc, ctx.idx0, group.nTilesInOutputGroup,
                  ctx.idx1, ValueRange{},
                  [&](OpBuilder &tileBuilder, Location tileLoc, Value nLocal,
                      ValueRange) {
                    policy.dispatchPrepacked(ctx, tileBuilder, tileLoc, rowTile,
                                             group, nLocal);
                    scf::YieldOp::create(tileBuilder, tileLoc);
                  });
              hexkl::MicroHMXWaitIdleOp::create(groupBuilder, groupLoc,
                                                ctx.queue, ctx.threadId);
              policy.storeGroup(ctx, groupBuilder, groupLoc, rowTile, group);
            });
        scf::YieldOp::create(rowBuilder, rowLoc);
      });
}

// Keeps one N group's full-K weights resident while streaming all M tiles.
template <typename RewriteContext, typename StrategyPolicy>
static void emitNStreamed(const RewriteContext &ctx, StrategyPolicy &policy) {
  emitOutputGroupLoop(
      ctx, ctx.rewriter, ctx.loc,
      [&](OpBuilder &groupBuilder, Location groupLoc, OutputGroupBounds group) {
        // Prepare entire N group's weight in VTCM so that it can be used for
        // all M tiles.
        policy.prepareGroupWeights(ctx, groupBuilder, groupLoc, group);
        scf::ForOp::create(
            groupBuilder, groupLoc, ctx.idx0, ctx.dimM, ctx.rowStep,
            ValueRange{},
            [&](OpBuilder &rowBuilder, Location rowLoc, Value row, ValueRange) {
              Value rowTile = getOutputRowTile(ctx, rowBuilder, rowLoc, row);
              policy.prepareActivations(ctx, rowBuilder, rowLoc, rowTile);
              scf::ForOp::create(
                  rowBuilder, rowLoc, ctx.idx0, group.nTilesInOutputGroup,
                  ctx.idx1, ValueRange{},
                  [&](OpBuilder &tileBuilder, Location tileLoc, Value nLocal,
                      ValueRange) {
                    policy.dispatchPrepacked(ctx, tileBuilder, tileLoc, rowTile,
                                             group, nLocal);
                    scf::YieldOp::create(tileBuilder, tileLoc);
                  });
              // Complete this group's queued tiles before writing the output.
              hexkl::MicroHMXWaitIdleOp::create(rowBuilder, rowLoc, ctx.queue,
                                                ctx.threadId);
              policy.storeGroup(ctx, rowBuilder, rowLoc, rowTile, group);
              scf::YieldOp::create(rowBuilder, rowLoc);
            });
      });
}

// Emits each output tile in K chunks when full K cannot stay resident.
template <typename RewriteContext, typename StrategyPolicy>
static void emitKNStreamed(const RewriteContext &ctx, StrategyPolicy &policy) {
  // Handle one M tile at a time to bound the live working set.
  scf::ForOp::create(
      ctx.rewriter, ctx.loc, ctx.idx0, ctx.dimM, ctx.rowStep, ValueRange{},
      [&](OpBuilder &rowBuilder, Location rowLoc, Value row, ValueRange) {
        Value rowTile = getOutputRowTile(ctx, rowBuilder, rowLoc, row);
        emitOutputGroupLoop(
            ctx, rowBuilder, rowLoc,
            [&](OpBuilder &groupBuilder, Location groupLoc,
                OutputGroupBounds group) {
              // Stream K for each N tile instead of keeping full K resident.
              scf::ForOp::create(
                  groupBuilder, groupLoc, ctx.idx0, group.nTilesInOutputGroup,
                  ctx.idx1, ValueRange{},
                  [&](OpBuilder &tileBuilder, Location tileLoc, Value nLocal,
                      ValueRange) {
                    policy.dispatchKStreamed(ctx, tileBuilder, tileLoc, rowTile,
                                             group, nLocal);
                    scf::YieldOp::create(tileBuilder, tileLoc);
                  });
              // Store the completed N group before advancing to the next one.
              policy.storeGroup(ctx, groupBuilder, groupLoc, rowTile, group);
            });
        scf::YieldOp::create(rowBuilder, rowLoc);
      });
}

// Prepares the full K activation stripe for the current 64-row M tile.
static void emitU8I8ActivationTiles(const U8I8RewriteContext &ctx,
                                    OpBuilder &builder, Location loc,
                                    Value rowTile) {
  Value outOffset = ctx.actOffsetForSlot(builder, loc, ctx.i32Zero);
  hexkl::MicroHMXCopyActivationKWindowHvxOp::create(
      builder, loc, ctx.vtcm, outOffset, ctx.lhs, rowTile, ctx.i32Zero,
      ctx.i32KTileCount, ctx.inner);
}

// Emit all K dispatches for one output tile. When all K tiles fit in one
// dispatch, skip the loop. Otherwise advance by kTilesPerDispatch and use the
// final dispatch's active tile count for n_blocks.
static void emitU8I8DispatchKLoop(const U8I8RewriteContext &ctx,
                                  OpBuilder &builder, Location loc,
                                  Value accOff, Value firstActOffset,
                                  Value firstWeightOffset) {
  if (ctx.kTilesStatic <= ctx.kTilesPerDispatchStatic) {
    Value trueVal =
        arith::ConstantIntOp::create(builder, loc, builder.getI1Type(), 1);
    hexkl::MicroHMXDispatchOp::create(
        builder, loc, ctx.queue, ctx.threadId, firstActOffset,
        firstWeightOffset, accOff, ctx.i32KTileCount, trueVal, trueVal, "u8i8");
    return;
  }
  Value kStep = ctx.idxKTilesPerDispatch;
  Value i32DispatchLimit = ctx.i32KTilesPerDispatch;
  scf::ForOp::create(
      builder, loc, ctx.idx0, ctx.kTilesBound, kStep, ValueRange{},
      [&](OpBuilder &b, Location l, Value kStart, ValueRange) {
        Value kStartI32 = arith::IndexCastOp::create(b, l, ctx.i32Ty, kStart);
        Value remaining =
            arith::SubIOp::create(b, l, ctx.i32KTileCount, kStartI32);
        Value nBlocks =
            arith::MinUIOp::create(b, l, remaining, i32DispatchLimit);
        Value actByteDelta =
            arith::MulIOp::create(b, l, kStartI32, ctx.i32ActTileBytes);
        Value wgtByteDelta =
            arith::MulIOp::create(b, l, kStartI32, ctx.i32WgtTileBytes);
        Value actOff =
            arith::AddIOp::create(b, l, firstActOffset, actByteDelta);
        Value weightOff =
            arith::AddIOp::create(b, l, firstWeightOffset, wgtByteDelta);
        Value clearAcc = arith::CmpIOp::create(b, l, arith::CmpIPredicate::eq,
                                               kStart, ctx.idx0);
        Value nextKStart = arith::AddIOp::create(b, l, kStartI32, nBlocks);
        Value writeOut = arith::CmpIOp::create(b, l, arith::CmpIPredicate::eq,
                                               nextKStart, ctx.i32KTileCount);
        hexkl::MicroHMXDispatchOp::create(b, l, ctx.queue, ctx.threadId, actOff,
                                          weightOff, accOff, nBlocks, clearAcc,
                                          writeOut, "u8i8");
        scf::YieldOp::create(b, l);
      });
}

// Prepares weights for every N32 tile when the complete N stripe is resident.
static void emitU8I8AllWeightTiles(const U8I8RewriteContext &ctx) {
  Value firstWeightOffset =
      ctx.globalOffset(ctx.rewriter, ctx.loc, ctx.i32WgtBase);
  Value nTileCount = arith::IndexCastOp::create(ctx.rewriter, ctx.loc,
                                                ctx.i32Ty, ctx.nTilesBound);
  hexkl::MicroHMXRmToWhI8WindowHvxOp::create(
      ctx.rewriter, ctx.loc, ctx.vtcm, firstWeightOffset, ctx.rhs, ctx.i32Zero,
      ctx.i32Zero, ctx.i32KTileCount, nTileCount);
}

// Prepares all K weights for each N32 tile in one output group.
static void emitU8I8OutputGroupWeightTiles(const U8I8RewriteContext &ctx,
                                           OpBuilder &builder, Location loc,
                                           U8I8OutputGroupBounds outputGroup) {
  Value firstWeightOffset = ctx.globalOffset(builder, loc, ctx.i32WgtBase);
  Value nTileCount = arith::IndexCastOp::create(
      builder, loc, ctx.i32Ty, outputGroup.nTilesInOutputGroup);
  hexkl::MicroHMXRmToWhI8WindowHvxOp::create(
      builder, loc, ctx.vtcm, firstWeightOffset, ctx.rhs, ctx.i32Zero,
      outputGroup.firstNTile, ctx.i32KTileCount, nTileCount);
}

// Dispatches one output tile using activation and weight data already staged in
// VTCM.
static void emitU8I8PrepackedOutputTile(const U8I8RewriteContext &ctx,
                                        OpBuilder &builder, Location loc,
                                        Value accOff, Value firstWeightOffset) {
  Value firstActOffset = ctx.actOffsetForSlot(builder, loc, ctx.i32Zero);
  emitU8I8DispatchKLoop(ctx, builder, loc, accOff, firstActOffset,
                        firstWeightOffset);
}

// Converts and stores the completed accumulator tiles for one output group.
static void emitU8I8OutputGroupStores(const U8I8RewriteContext &ctx,
                                      OpBuilder &builder, Location loc,
                                      Value rowTile, Value firstNTile,
                                      Value nTilesInOutputGroup) {
  Value accOff = ctx.accOffsetForTile(builder, loc, ctx.i32Zero);
  Value nTilesInOutputGroupI32 =
      arith::IndexCastOp::create(builder, loc, ctx.i32Ty, nTilesInOutputGroup);
  hexkl::MicroHMXCopy32bPanelToSubmatrixOp::create(
      builder, loc, ctx.vtcm, accOff, ctx.result, rowTile, firstNTile,
      nTilesInOutputGroupI32, ctx.rows, ctx.cols);
}

// Stages one contiguous K window and submits it as a deep micro job.
static void emitU8I8KNStageAndDispatch(const U8I8RewriteContext &ctx,
                                       OpBuilder &builder, Location loc,
                                       Value rowTile, Value colTile,
                                       Value kStart, Value kTilesInDispatch,
                                       Value accOff) {
  Value kStartI32 = arith::IndexCastOp::create(builder, loc, ctx.i32Ty, kStart);
  Value kTilesInDispatchI32 =
      arith::IndexCastOp::create(builder, loc, ctx.i32Ty, kTilesInDispatch);
  Value firstActOffset = ctx.actOffsetForSlot(builder, loc, ctx.i32Zero);
  hexkl::MicroHMXCopyActivationKWindowHvxOp::create(
      builder, loc, ctx.vtcm, firstActOffset, ctx.lhs, rowTile, kStartI32,
      kTilesInDispatchI32, ctx.inner);

  Value kTileCountI32 = kTilesInDispatchI32;
  Value oneNTile = arith::ConstantIntOp::create(builder, loc, ctx.i32Ty, 1);
  Value firstWeightOffset = ctx.weightOffsetForSlot(builder, loc, ctx.i32Zero);
  hexkl::MicroHMXRmToWhI8WindowHvxOp::create(
      builder, loc, ctx.vtcm, firstWeightOffset, ctx.rhs, kStartI32, colTile,
      kTileCountI32, oneNTile);

  Value dispatchActOffset = ctx.actOffsetForSlot(builder, loc, ctx.i32Zero);
  Value dispatchWgtOffset = ctx.weightOffsetForSlot(builder, loc, ctx.i32Zero);
  // The planner caps each contiguous dispatch at the u8i8 deep-mode limit.
  Value nBlocks =
      arith::IndexCastOp::create(builder, loc, ctx.i32Ty, kTilesInDispatch);
  Value clearAcc = arith::CmpIOp::create(builder, loc, arith::CmpIPredicate::eq,
                                         kStart, ctx.idx0);
  Value dispatchEndKTile =
      arith::AddIOp::create(builder, loc, kStart, kTilesInDispatch);
  Value writeOut = arith::CmpIOp::create(builder, loc, arith::CmpIPredicate::eq,
                                         dispatchEndKTile, ctx.kTilesBound);
  hexkl::MicroHMXDispatchOp::create(
      builder, loc, ctx.queue, ctx.threadId, dispatchActOffset,
      dispatchWgtOffset, accOff, nBlocks, clearAcc, writeOut, "u8i8");
  hexkl::MicroHMXWaitIdleOp::create(builder, loc, ctx.queue, ctx.threadId);
}

// Emits the K-window loop for one N32 output tile. Wait after each window so
// the staging slots can be reused without releasing partial-accumulator
// ownership to another lane.
static void emitU8I8KNDispatchesForTile(const U8I8RewriteContext &ctx,
                                        OpBuilder &builder, Location loc,
                                        Value rowTile, Value colTile,
                                        Value accOff) {
  scf::ForOp::create(
      builder, loc, ctx.idx0, ctx.kTilesBound, ctx.idxKTilesPerDispatch,
      ValueRange{},
      [&](OpBuilder &dispatchBuilder, Location dispatchLoc, Value kStart,
          ValueRange) {
        Value requestedEnd = arith::AddIOp::create(
            dispatchBuilder, dispatchLoc, kStart, ctx.idxKTilesPerDispatch);
        Value dispatchEndKTile = arith::MinUIOp::create(
            dispatchBuilder, dispatchLoc, requestedEnd, ctx.kTilesBound);
        Value kTilesInDispatch = arith::SubIOp::create(
            dispatchBuilder, dispatchLoc, dispatchEndKTile, kStart);
        emitU8I8KNStageAndDispatch(ctx, dispatchBuilder, dispatchLoc, rowTile,
                                   colTile, kStart, kTilesInDispatch, accOff);
        scf::YieldOp::create(dispatchBuilder, dispatchLoc);
      });
}

// Binds generic schedule hooks to u8i8 staging and dispatch operations.
struct U8I8StrategyPolicy {
  void prepareAllWeights(const U8I8RewriteContext &ctx, OpBuilder &, Location) {
    emitU8I8AllWeightTiles(ctx);
  }

  void prepareGroupWeights(const U8I8RewriteContext &ctx, OpBuilder &builder,
                           Location loc, OutputGroupBounds group) {
    emitU8I8OutputGroupWeightTiles(ctx, builder, loc, group);
  }

  void prepareActivations(const U8I8RewriteContext &ctx, OpBuilder &builder,
                          Location loc, Value rowTile) {
    emitU8I8ActivationTiles(ctx, builder, loc, rowTile);
  }

  void dispatchPrepacked(const U8I8RewriteContext &ctx, OpBuilder &builder,
                         Location loc, Value, OutputGroupBounds, Value nLocal) {
    Value nLocalI32 =
        arith::IndexCastOp::create(builder, loc, ctx.i32Ty, nLocal);
    Value accOff = ctx.accOffsetForTile(builder, loc, nLocalI32);
    Value weightSlot =
        arith::MulIOp::create(builder, loc, nLocalI32, ctx.i32KTileCount);
    Value weightStart = ctx.weightOffsetForSlot(builder, loc, weightSlot);
    emitU8I8PrepackedOutputTile(ctx, builder, loc, accOff, weightStart);
  }

  void dispatchKStreamed(const U8I8RewriteContext &ctx, OpBuilder &builder,
                         Location loc, Value rowTile, OutputGroupBounds group,
                         Value nLocal) {
    Value nLocalI32 =
        arith::IndexCastOp::create(builder, loc, ctx.i32Ty, nLocal);
    Value colTile =
        arith::AddIOp::create(builder, loc, group.firstNTile, nLocalI32);
    Value accOff = ctx.accOffsetForTile(builder, loc, nLocalI32);
    emitU8I8KNDispatchesForTile(ctx, builder, loc, rowTile, colTile, accOff);
  }

  void storeGroup(const U8I8RewriteContext &ctx, OpBuilder &builder,
                  Location loc, Value rowTile, OutputGroupBounds group) {
    emitU8I8OutputGroupStores(ctx, builder, loc, rowTile, group.firstNTile,
                              group.nTilesInOutputGroup);
  }
};

// Emits the full-output-stripe schedule for u8i8 matmuls.
static void emitU8I8FullOutputStripe(U8I8RewriteContext &ctx) {
  U8I8StrategyPolicy policy;
  emitFullOutputStripe(ctx, policy);
}

// Emits the N-streamed schedule for u8i8 matmuls.
static void emitU8I8NStreamed(U8I8RewriteContext &ctx) {
  U8I8StrategyPolicy policy;
  emitNStreamed(ctx, policy);
}

// Emits the K/N-streamed schedule for u8i8 matmuls.
static void emitU8I8KNStreamed(U8I8RewriteContext &ctx) {
  U8I8StrategyPolicy policy;
  emitKNStreamed(ctx, policy);
}

// Stages a contiguous K window of activations for one M tile.
static void emitF16ActivationWindow(const F16RewriteContext &ctx,
                                    OpBuilder &builder, Location loc,
                                    Value rowTile, Value firstKTile,
                                    Value tileCount) {
  Value actOff = ctx.actOffset(builder, loc, ctx.i32Zero);
  hexkl::MicroHMXRmToAhF16HvxOp::create(builder, loc, ctx.vtcm, actOff, ctx.lhs,
                                        rowTile, firstKTile, tileCount,
                                        ctx.rows, ctx.inner);
}

// Stages all K activations for one M tile.
static void emitF16ActivationStripe(const F16RewriteContext &ctx,
                                    OpBuilder &builder, Location loc,
                                    Value rowTile) {
  Value tileCount =
      arith::IndexCastOp::create(builder, loc, ctx.i32Ty, ctx.kTilesBound);
  emitF16ActivationWindow(ctx, builder, loc, rowTile, ctx.i32Zero, tileCount);
}

// Stages all K weight tiles for one N tile.
static void emitF16WeightTileLoop(const F16RewriteContext &ctx,
                                  OpBuilder &builder, Location loc,
                                  Value nLocal, Value colTile) {
  Value nLocalI32 = arith::IndexCastOp::create(builder, loc, ctx.i32Ty, nLocal);
  Value firstSlot =
      arith::MulIOp::create(builder, loc, nLocalI32, ctx.i32KTileCount);
  scf::ForOp::create(
      builder, loc, ctx.idx0, ctx.kTilesBound, ctx.idx1, ValueRange{},
      [&](OpBuilder &tileBuilder, Location tileLoc, Value kTile, ValueRange) {
        Value kTileI32 =
            arith::IndexCastOp::create(tileBuilder, tileLoc, ctx.i32Ty, kTile);
        Value weightSlot =
            arith::AddIOp::create(tileBuilder, tileLoc, firstSlot, kTileI32);
        Value weightOff = ctx.weightOffset(tileBuilder, tileLoc, weightSlot);
        hexkl::MicroHMXRmToWhF16Op::create(tileBuilder, tileLoc, ctx.vtcm,
                                           weightOff, ctx.rhs, kTileI32,
                                           colTile, ctx.cols);
        scf::YieldOp::create(tileBuilder, tileLoc);
      });
}

// Stages weights for every N tile in an output group.
static void emitF16GroupWeights(const F16RewriteContext &ctx,
                                OpBuilder &builder, Location loc,
                                OutputGroupBounds group) {
  scf::ForOp::create(
      builder, loc, ctx.idx0, group.nTilesInOutputGroup, ctx.idx1, ValueRange{},
      [&](OpBuilder &tileBuilder, Location tileLoc, Value nLocal, ValueRange) {
        Value nLocalI32 =
            arith::IndexCastOp::create(tileBuilder, tileLoc, ctx.i32Ty, nLocal);
        Value colTile = arith::AddIOp::create(tileBuilder, tileLoc,
                                              group.firstNTile, nLocalI32);
        emitF16WeightTileLoop(ctx, tileBuilder, tileLoc, nLocal, colTile);
        scf::YieldOp::create(tileBuilder, tileLoc);
      });
}

// Stages weights for the complete N dimension.
static void emitF16AllWeights(const F16RewriteContext &ctx) {
  emitF16GroupWeights(ctx, ctx.rewriter, ctx.loc,
                      {ctx.i32Zero, ctx.nTilesBound});
}

// Enqueues one F16 dispatch and marks accumulator start/final chunks.
static void emitF16Dispatch(const F16RewriteContext &ctx, OpBuilder &builder,
                            Location loc, Value kStart, Value kCount,
                            Value actStart, Value weightStart, Value accOff) {
  Value kStartI32 = arith::IndexCastOp::create(builder, loc, ctx.i32Ty, kStart);
  Value actOff = arith::AddIOp::create(
      builder, loc, actStart,
      arith::MulIOp::create(builder, loc, kStartI32, ctx.i32ActTileBytes));
  Value weightOff = arith::AddIOp::create(
      builder, loc, weightStart,
      arith::MulIOp::create(builder, loc, kStartI32, ctx.i32WgtTileBytes));
  Value nBlocks = arith::IndexCastOp::create(builder, loc, ctx.i32Ty, kCount);
  Value clearAcc = arith::CmpIOp::create(builder, loc, arith::CmpIPredicate::eq,
                                         kStart, ctx.idx0);
  Value end = arith::AddIOp::create(builder, loc, kStart, kCount);
  Value writeOut = arith::CmpIOp::create(builder, loc, arith::CmpIPredicate::eq,
                                         end, ctx.kTilesBound);
  hexkl::MicroHMXDispatchOp::create(builder, loc, ctx.queue, ctx.threadId,
                                    actOff, weightOff, accOff, nBlocks,
                                    clearAcc, writeOut, "f16");
}

// Splits a K reduction into daemon-supported F16 dispatches.
static void emitF16DispatchChunks(const F16RewriteContext &ctx,
                                  OpBuilder &builder, Location loc,
                                  Value weightStart, Value accOff) {
  Value actStart = ctx.actOffset(builder, loc, ctx.i32Zero);
  if (ctx.kTilesStatic <= ctx.kTilesPerDispatchStatic) {
    emitF16Dispatch(ctx, builder, loc, ctx.idx0, ctx.kTilesBound, actStart,
                    weightStart, accOff);
    return;
  }
  scf::ForOp::create(
      builder, loc, ctx.idx0, ctx.kTilesBound, ctx.idxKTilesPerDispatch,
      ValueRange{},
      [&](OpBuilder &dispatchBuilder, Location dispatchLoc, Value kStart,
          ValueRange) {
        Value requestedEnd = arith::AddIOp::create(
            dispatchBuilder, dispatchLoc, kStart, ctx.idxKTilesPerDispatch);
        Value end = arith::MinUIOp::create(dispatchBuilder, dispatchLoc,
                                           requestedEnd, ctx.kTilesBound);
        Value count =
            arith::SubIOp::create(dispatchBuilder, dispatchLoc, end, kStart);
        emitF16Dispatch(ctx, dispatchBuilder, dispatchLoc, kStart, count,
                        actStart, weightStart, accOff);
        scf::YieldOp::create(dispatchBuilder, dispatchLoc);
      });
}

// Converts and stores completed F16 accumulator tiles.
static void emitF16OutputGroupStores(const F16RewriteContext &ctx,
                                     OpBuilder &builder, Location loc,
                                     Value rowTile, OutputGroupBounds group) {
  scf::ForOp::create(
      builder, loc, ctx.idx0, group.nTilesInOutputGroup, ctx.idx1, ValueRange{},
      [&](OpBuilder &tileBuilder, Location tileLoc, Value nLocal, ValueRange) {
        Value nLocalI32 =
            arith::IndexCastOp::create(tileBuilder, tileLoc, ctx.i32Ty, nLocal);
        Value colTile = arith::AddIOp::create(tileBuilder, tileLoc,
                                              group.firstNTile, nLocalI32);
        Value accOff = ctx.accOffset(tileBuilder, tileLoc, nLocalI32);
        if (cast<MemRefType>(ctx.result.getType()).getElementType().isF16()) {
          hexkl::MicroHMXAhToRmF16Op::create(tileBuilder, tileLoc, ctx.vtcm,
                                             ctx.i32GlobalScratchBase, accOff);
          hexkl::MicroHMXCopyF16ToF16SubmatrixHvxOp::create(
              tileBuilder, tileLoc, ctx.vtcm, ctx.i32GlobalScratchBase,
              ctx.result, rowTile, colTile, ctx.rows, ctx.cols);
        } else {
          hexkl::MicroHMXCroutonF16ToF32SubmatrixHvxOp::create(
              tileBuilder, tileLoc, ctx.vtcm, accOff, ctx.result, rowTile,
              colTile, ctx.rows, ctx.cols);
        }
        scf::YieldOp::create(tileBuilder, tileLoc);
      });
}

// Stages and dispatches K windows for one F16 output tile.
static void emitF16KNOutputTile(const F16RewriteContext &ctx,
                                OpBuilder &builder, Location loc, Value rowTile,
                                OutputGroupBounds group, Value nLocal) {
  Value nLocalI32 = arith::IndexCastOp::create(builder, loc, ctx.i32Ty, nLocal);
  Value colTile =
      arith::AddIOp::create(builder, loc, group.firstNTile, nLocalI32);
  Value accOff = ctx.accOffset(builder, loc, nLocalI32);
  scf::ForOp::create(
      builder, loc, ctx.idx0, ctx.kTilesBound, ctx.idxKTilesPerDispatch,
      ValueRange{},
      [&](OpBuilder &dispatchBuilder, Location dispatchLoc, Value kStart,
          ValueRange) {
        Value requestedEnd = arith::AddIOp::create(
            dispatchBuilder, dispatchLoc, kStart, ctx.idxKTilesPerDispatch);
        Value end = arith::MinUIOp::create(dispatchBuilder, dispatchLoc,
                                           requestedEnd, ctx.kTilesBound);
        Value count =
            arith::SubIOp::create(dispatchBuilder, dispatchLoc, end, kStart);
        Value kStartI32 = arith::IndexCastOp::create(
            dispatchBuilder, dispatchLoc, ctx.i32Ty, kStart);
        Value countI32 = arith::IndexCastOp::create(
            dispatchBuilder, dispatchLoc, ctx.i32Ty, count);
        emitF16ActivationWindow(ctx, dispatchBuilder, dispatchLoc, rowTile,
                                kStartI32, countI32);
        scf::ForOp::create(
            dispatchBuilder, dispatchLoc, ctx.idx0, count, ctx.idx1,
            ValueRange{},
            [&](OpBuilder &stageBuilder, Location stageLoc, Value kLocal,
                ValueRange) {
              Value kTile =
                  arith::AddIOp::create(stageBuilder, stageLoc, kStart, kLocal);
              Value kTileI32 = arith::IndexCastOp::create(
                  stageBuilder, stageLoc, ctx.i32Ty, kTile);
              Value kLocalI32 = arith::IndexCastOp::create(
                  stageBuilder, stageLoc, ctx.i32Ty, kLocal);
              Value weightOff =
                  ctx.weightOffset(stageBuilder, stageLoc, kLocalI32);
              hexkl::MicroHMXRmToWhF16Op::create(stageBuilder, stageLoc,
                                                 ctx.vtcm, weightOff, ctx.rhs,
                                                 kTileI32, colTile, ctx.cols);
              scf::YieldOp::create(stageBuilder, stageLoc);
            });
        Value clearAcc =
            arith::CmpIOp::create(dispatchBuilder, dispatchLoc,
                                  arith::CmpIPredicate::eq, kStart, ctx.idx0);
        Value writeOut = arith::CmpIOp::create(dispatchBuilder, dispatchLoc,
                                               arith::CmpIPredicate::eq, end,
                                               ctx.kTilesBound);
        Value actOff = ctx.actOffset(dispatchBuilder, dispatchLoc, ctx.i32Zero);
        Value weightOff =
            ctx.weightOffset(dispatchBuilder, dispatchLoc, ctx.i32Zero);
        hexkl::MicroHMXDispatchOp::create(
            dispatchBuilder, dispatchLoc, ctx.queue, ctx.threadId, actOff,
            weightOff, accOff, countI32, clearAcc, writeOut, "f16");
        hexkl::MicroHMXWaitIdleOp::create(dispatchBuilder, dispatchLoc,
                                          ctx.queue, ctx.threadId);
        scf::YieldOp::create(dispatchBuilder, dispatchLoc);
      });
}

// Binds generic schedule hooks to F16 staging and dispatch operations.
struct F16StrategyPolicy {
  void prepareAllWeights(const F16RewriteContext &ctx, OpBuilder &, Location) {
    emitF16AllWeights(ctx);
  }

  void prepareGroupWeights(const F16RewriteContext &ctx, OpBuilder &builder,
                           Location loc, OutputGroupBounds group) {
    emitF16GroupWeights(ctx, builder, loc, group);
  }

  void prepareActivations(const F16RewriteContext &ctx, OpBuilder &builder,
                          Location loc, Value rowTile) {
    emitF16ActivationStripe(ctx, builder, loc, rowTile);
  }

  void dispatchPrepacked(const F16RewriteContext &ctx, OpBuilder &builder,
                         Location loc, Value, OutputGroupBounds, Value nLocal) {
    Value nLocalI32 =
        arith::IndexCastOp::create(builder, loc, ctx.i32Ty, nLocal);
    Value slot =
        arith::MulIOp::create(builder, loc, nLocalI32, ctx.i32KTileCount);
    Value weightStart = ctx.weightOffset(builder, loc, slot);
    Value accOff = ctx.accOffset(builder, loc, nLocalI32);
    emitF16DispatchChunks(ctx, builder, loc, weightStart, accOff);
  }

  void dispatchKStreamed(const F16RewriteContext &ctx, OpBuilder &builder,
                         Location loc, Value rowTile, OutputGroupBounds group,
                         Value nLocal) {
    emitF16KNOutputTile(ctx, builder, loc, rowTile, group, nLocal);
  }

  void storeGroup(const F16RewriteContext &ctx, OpBuilder &builder,
                  Location loc, Value rowTile, OutputGroupBounds group) {
    emitF16OutputGroupStores(ctx, builder, loc, rowTile, group);
  }
};

// Emits the selected loop schedule for a planned static F16 matmul.
static LogicalResult
emitStaticF16MatmulPlan(hexkl::MatmulOp op, PatternRewriter &rewriter,
                        Value lhs, Value rhs, Value result, Value vtcm,
                        Value queue, Value threadId, int64_t budgetBytes,
                        const F16DaemonPlan &plan) {
  F16RewriteContext ctx(op, rewriter, lhs, rhs, result, vtcm, queue, threadId,
                        budgetBytes, plan);
  F16StrategyPolicy policy;
  switch (plan.strategy) {
  case MatmulExecutionStrategy::FullOutputStripe:
    emitFullOutputStripe(ctx, policy);
    break;
  case MatmulExecutionStrategy::NStreamed:
    emitNStreamed(ctx, policy);
    break;
  case MatmulExecutionStrategy::KNStreamed:
    emitKNStreamed(ctx, policy);
    break;
  }
  rewriter.eraseOp(op);
  return success();
}

// Validates static F16 tile sizes, plans VTCM use, and rewrites the matmul.
static LogicalResult planAndRewriteStaticF16Matmul(
    hexkl::MatmulOp op, PatternRewriter &rewriter, Value lhs, Value rhs,
    Value result, Value vtcm, Value queue, Value threadId,
    ArrayRef<int64_t> lhsShape, ArrayRef<int64_t> rhsShape,
    int64_t vtcmBudgetBytes, int64_t n32GroupLimit) {
  if (lhsShape[0] % kF16BlockRows != 0 || lhsShape[1] % kF16BlockInner != 0 ||
      rhsShape[1] % kF16BlockCols != 0) {
    op.emitError("static f16 daemon matmul dimensions must be exact ")
        << kF16BlockRows << "x" << kF16BlockCols << "x" << kF16BlockInner
        << " HMX tile multiples; partial physical tiles are not supported";
    return failure();
  }
  FailureOr<F16DaemonPlan> plan = makeF16DaemonPlan(
      lhsShape[0], lhsShape[1], rhsShape[1], vtcmBudgetBytes, n32GroupLimit);
  if (failed(plan))
    return rewriter.notifyMatchFailure(
        op, "no exact f16 HMX tile plan fits the configured VTCM budget");
  return emitStaticF16MatmulPlan(op, rewriter, lhs, rhs, result, vtcm, queue,
                                 threadId, vtcmBudgetBytes, *plan);
}

// Lowers the selected static-u8i8 strategy and removes the original matmul op.
static LogicalResult
emitStaticU8I8MatmulPlan(hexkl::MatmulOp op, PatternRewriter &rewriter,
                         Value lhs, Value rhs, Value result, Value vtcm,
                         Value queue, Value threadId, int64_t vtcmBudgetBytes,
                         const U8I8DaemonPlan &plan) {
  U8I8RewriteContext ctx(op, rewriter, lhs, rhs, result, vtcm, queue, threadId,
                         vtcmBudgetBytes, plan);
  switch (plan.strategy) {
  case MatmulExecutionStrategy::NStreamed:
    emitU8I8NStreamed(ctx);
    break;
  case MatmulExecutionStrategy::FullOutputStripe:
    emitU8I8FullOutputStripe(ctx);
    break;
  case MatmulExecutionStrategy::KNStreamed:
    emitU8I8KNStreamed(ctx);
    break;
  }
  rewriter.eraseOp(op);
  return success();
}

// Validates static HMX tile multiples, builds the VTCM plan, and emits its
// loops.
static LogicalResult planAndRewriteStaticU8I8Matmul(
    hexkl::MatmulOp op, PatternRewriter &rewriter, Value lhs, Value rhs,
    Value result, Value vtcm, Value queue, Value threadId,
    ArrayRef<int64_t> lhsShape, ArrayRef<int64_t> rhsShape,
    int64_t vtcmBudgetBytes, int64_t n32GroupLimit) {

  if (lhsShape[0] % kInt8BlockRows != 0 || lhsShape[1] % kInt8BlockInner != 0 ||
      rhsShape[1] % kInt8BlockCols != 0) {
    op.emitError("static u8i8 daemon matmul dimensions must be exact ")
        << kInt8BlockRows << "x" << kInt8BlockCols << "x" << kInt8BlockInner
        << " HMX tile multiples; partial physical tiles are not supported";
    return failure();
  }

  // Prepare the matmul execution plan
  FailureOr<U8I8DaemonPlan> plan = makeU8I8DaemonPlan(
      lhsShape[0], lhsShape[1], rhsShape[1], vtcmBudgetBytes, n32GroupLimit);

  if (failed(plan))
    return rewriter.notifyMatchFailure(
        op, "no exact u8i8 HMX tile plan fits the configured VTCM budget");

  // Rewrite the original matmul op based on the selected execution plan
  return emitStaticU8I8MatmulPlan(op, rewriter, lhs, rhs, result, vtcm, queue,
                                  threadId, vtcmBudgetBytes, *plan);
}

struct DaemonFuncArgs {
  func::FuncOp funcOp;
  Value threadId;
  Value vtcm;
  Value queue;
};

// Retrieves the injected daemon handles from the enclosing function.
static FailureOr<DaemonFuncArgs> getDaemonFuncArgs(hexkl::MatmulOp op) {
  auto funcOp = op->getParentOfType<func::FuncOp>();
  if (!funcOp || !funcOp->hasAttr("hexkl_hmx.thread_id_arg") ||
      !funcOp->hasAttr("hexkl_hmx.vtcm_base_arg") ||
      !funcOp->hasAttr("hexkl_hmx.queue_arg")) {
    op.emitError("hexkl.matmul (daemon) requires hexkl_hmx.thread_id_arg, "
                 "hexkl_hmx.vtcm_base_arg and hexkl_hmx.queue_arg on the "
                 "enclosing func; run InjectHMXThreadIdArgPass, "
                 "InjectHMXVtcmBaseArgPass and InjectHMXQueueArgPass first");
    return failure();
  }

  unsigned numArgs = funcOp.getNumArguments();
  return DaemonFuncArgs{funcOp, funcOp.getArgument(numArgs - 3),
                        funcOp.getArgument(numArgs - 2),
                        funcOp.getArgument(numArgs - 1)};
}

// Records the function's job kind and rejects mixed daemon job types.
static LogicalResult setDaemonJobKind(func::FuncOp funcOp, hexkl::MatmulOp op,
                                      PatternRewriter &rewriter,
                                      StringRef jobKind) {
  if (auto existing =
          funcOp->getAttrOfType<StringAttr>("hexkl_hmx.daemon_job_kind")) {
    if (existing.getValue() != jobKind) {
      op.emitError("hexkl.matmul (daemon) of kind '")
          << jobKind << "' conflicts with this func's existing "
          << "hexkl_hmx.daemon_job_kind = '" << existing.getValue()
          << "': a single daemon queue cannot serve mixed f16/u8i8 jobs";
      return failure();
    }
  } else {
    funcOp->setAttr("hexkl_hmx.daemon_job_kind",
                    rewriter.getStringAttr(jobKind));
  }
  return success();
}

struct DecomposeHexKLMatmulToDaemon final
    : public OpRewritePattern<hexkl::MatmulOp> {
  DecomposeHexKLMatmulToDaemon(MLIRContext *ctx, int64_t vtcmBudgetBytes,
                               int64_t hmxN32GroupLimit)
      : OpRewritePattern(ctx), vtcmBudgetBytes(vtcmBudgetBytes),
        hmxN32GroupLimit(hmxN32GroupLimit) {}

  // Uses the static planner or the legacy path to lower a daemon matmul.
  LogicalResult matchAndRewrite(hexkl::MatmulOp op,
                                PatternRewriter &rewriter) const override {
    Value lhs = op.getLhs();
    Value rhs = op.getRhs();
    Value result = op.getOuts();

    auto lhsType = cast<MemRefType>(lhs.getType());
    auto rhsType = cast<MemRefType>(rhs.getType());
    auto resultType = cast<MemRefType>(result.getType());

    // hexkl.matmul's verifier only allows (f16,f16,{f16,f32}) or
    // (i8,i8,i32); tell the two paths apart once here.
    bool isF16 = lhsType.getElementType().isF16();
    bool isU8I8 = lhsType.getElementType().isInteger(8);
    if (!isF16 && !isU8I8) {
      return rewriter.notifyMatchFailure(
          op, "expected f16 or i8 (u8i8) element type");
    }

    // Validate rank (must be 2D)
    ArrayRef<int64_t> lhsShape = lhsType.getShape();
    ArrayRef<int64_t> rhsShape = rhsType.getShape();
    ArrayRef<int64_t> resultShape = resultType.getShape();

    if (lhsShape.size() != 2 || rhsShape.size() != 2 ||
        resultShape.size() != 2) {
      return rewriter.notifyMatchFailure(op, "only 2D matmul supported");
    }

    // Validate static shape compatibility if available
    if (lhsType.hasStaticShape() && rhsType.hasStaticShape() &&
        resultType.hasStaticShape()) {
      int64_t M = lhsShape[0];
      int64_t K_lhs = lhsShape[1];
      int64_t K_rhs = rhsShape[0];
      int64_t N = rhsShape[1];
      int64_t M_out = resultShape[0];
      int64_t N_out = resultShape[1];

      if (K_lhs != K_rhs) {
        return rewriter.notifyMatchFailure(
            op, "inner dimensions mismatch: lhs K != rhs K");
      }
      if (M != M_out || N != N_out) {
        return rewriter.notifyMatchFailure(op, "output dimensions mismatch");
      }
    }

    FailureOr<DaemonFuncArgs> daemonArgs = getDaemonFuncArgs(op);
    if (failed(daemonArgs))
      return failure();
    func::FuncOp funcOp = daemonArgs->funcOp;
    Value threadId = daemonArgs->threadId;
    Value vtcm = daemonArgs->vtcm;
    Value queue = daemonArgs->queue;

    // One function cannot mix job kinds because its daemon VTCM slice has one
    // layout. The daemon itself supports per-job accumulator modes.
    StringRef jobKind = isF16 ? "f16" : "u8i8";
    if (failed(setDaemonJobKind(funcOp, op, rewriter, jobKind)))
      return failure();

    funcOp->setAttr("hexkl_hmx.vtcm_per_instance_bytes",
                    rewriter.getI64IntegerAttr(vtcmBudgetBytes));

    // Static full-tile u8i8 and f16 shapes use their VTCM-aware planners;
    // dynamic and unsupported-tail shapes keep the legacy lowering.
    if (isU8I8 && lhsType.hasStaticShape() && rhsType.hasStaticShape() &&
        resultType.hasStaticShape()) {
      return planAndRewriteStaticU8I8Matmul(
          op, rewriter, lhs, rhs, result, vtcm, queue, threadId, lhsShape,
          rhsShape, vtcmBudgetBytes, hmxN32GroupLimit);
    }

    if (isF16 && lhsType.hasStaticShape() && rhsType.hasStaticShape() &&
        resultType.hasStaticShape() && lhsShape[0] % kF16BlockRows == 0 &&
        lhsShape[1] % kF16BlockInner == 0 && rhsShape[1] % kF16BlockCols == 0) {
      return planAndRewriteStaticF16Matmul(op, rewriter, lhs, rhs, result, vtcm,
                                           queue, threadId, lhsShape, rhsShape,
                                           vtcmBudgetBytes, hmxN32GroupLimit);
    }

    return rewriteLegacyRingMatmul(op, rewriter, lhs, rhs, result, vtcm, queue,
                                   threadId, isF16, jobKind, vtcmBudgetBytes);
  }

private:
  // Lowers dynamic-shape matmuls through the legacy one-K32-job ring.
  LogicalResult rewriteLegacyRingMatmul(hexkl::MatmulOp op,
                                        PatternRewriter &rewriter, Value lhs,
                                        Value rhs, Value result, Value vtcm,
                                        Value queue, Value threadId, bool isF16,
                                        StringRef jobKind,
                                        int64_t vtcmBudgetBytes) const {
    Location loc = op.getLoc();
    // Constants
    auto i32Ty = rewriter.getI32Type();

    // Select the element-type-specific tile geometry and VTCM layout.
    const TileLayout &layout = isF16 ? kF16Layout : kU8I8Layout;

    Value idx0 = arith::ConstantIndexOp::create(rewriter, loc, 0);
    Value idx1 = arith::ConstantIndexOp::create(rewriter, loc, 1);
    Value idxRowStep =
        arith::ConstantIndexOp::create(rewriter, loc, layout.rowBlockRows);
    Value idxColStep =
        arith::ConstantIndexOp::create(rewriter, loc, layout.colBlockCols);
    Value idxInner =
        arith::ConstantIndexOp::create(rewriter, loc, layout.innerBlock);
    Value idxInnerMinus1 =
        arith::ConstantIndexOp::create(rewriter, loc, layout.innerBlock - 1);

    Value i32_rowBlock =
        arith::ConstantIntOp::create(rewriter, loc, i32Ty, layout.rowBlockRows);
    Value i32_colBlock =
        arith::ConstantIntOp::create(rewriter, loc, i32Ty, layout.colBlockCols);
    // Activation and weight rings have independent strides.
    Value i32_actTileBytes =
        arith::ConstantIntOp::create(rewriter, loc, i32Ty, layout.actTileBytes);
    Value i32_wgtTileBytes =
        arith::ConstantIntOp::create(rewriter, loc, i32Ty, layout.wgtTileBytes);
    // Ring mask and weight-ring base offset.
    Value i32_ringMask =
        arith::ConstantIntOp::create(rewriter, loc, i32Ty, kRingMask);
    Value i32_wgtBase =
        arith::ConstantIntOp::create(rewriter, loc, i32Ty, layout.wgtBase);
    // n_blocks=1 for the legacy ring path: one K-tile per dispatch. The deep
    // variant is only used by the static-u8i8 planner above.
    Value i32_one = arith::ConstantIntOp::create(rewriter, loc, i32Ty, 1);

    // Dimensions
    Value dimM = memref::DimOp::create(rewriter, loc, lhs, idx0);
    Value dimK = memref::DimOp::create(rewriter, loc, lhs, idx1);
    Value dimN = memref::DimOp::create(rewriter, loc, rhs, idx1);

    Value M = arith::IndexCastOp::create(rewriter, loc, i32Ty, dimM);
    Value K = arith::IndexCastOp::create(rewriter, loc, i32Ty, dimK);
    Value N = arith::IndexCastOp::create(rewriter, loc, i32Ty, dimN);

    // numKTiles = ceil(k / innerBlock)
    Value kPlusInner =
        arith::AddIOp::create(rewriter, loc, dimK, idxInnerMinus1);
    Value kTiles = arith::DivUIOp::create(rewriter, loc, kPlusInner, idxInner);
    Value kTilesMinus1 = arith::SubIOp::create(rewriter, loc, kTiles, idx1);

    // Loop-invariant result-buffer offsets.
    Value accLocal =
        arith::ConstantIntOp::create(rewriter, loc, i32Ty, layout.accOff);
    Value perInstBytesI32 =
        arith::ConstantIntOp::create(rewriter, loc, i32Ty, vtcmBudgetBytes);

    // Convert a per-instance offset to a global VTCM offset.
    Value tidBase =
        arith::MulIOp::create(rewriter, loc, threadId, perInstBytesI32);
    auto g = [&](OpBuilder &b, Location loc, Value localOff) -> Value {
      return arith::AddIOp::create(b, loc, tidBase, localOff);
    };

    // The staged f16 path alone uses flat and scratch buffers.
    Value accOffG = g(rewriter, loc, accLocal);
    Value flatOffG, scrOffG;
    if (isF16) {
      Value flatLocal =
          arith::ConstantIntOp::create(rewriter, loc, i32Ty, layout.flatOff);
      Value scrLocal =
          arith::ConstantIntOp::create(rewriter, loc, i32Ty, layout.scrOff);
      flatOffG = g(rewriter, loc, flatLocal);
      scrOffG = g(rewriter, loc, scrLocal);
    }

    // K is innermost to bound live ring tiles independently of K.
    scf::ForOp::create(
        rewriter, loc, idx0, dimM, idxRowStep, ValueRange{},
        [&](OpBuilder &b, Location loc, Value row, ValueRange) {
          Value rowI32 = arith::IndexCastOp::create(b, loc, i32Ty, row);
          Value rowTile = arith::DivUIOp::create(b, loc, rowI32, i32_rowBlock);

          scf::ForOp::create(
              b, loc, idx0, dimN, idxColStep, ValueRange{},
              [&](OpBuilder &bb, Location loc, Value col, ValueRange) {
                Value colI32 = arith::IndexCastOp::create(bb, loc, i32Ty, col);
                Value colTile =
                    arith::DivUIOp::create(bb, loc, colI32, i32_colBlock);

                // Dispatch each K block through a backpressure-protected slot.
                scf::ForOp::create(
                    bb, loc, idx0, kTiles, idx1, ValueRange{},
                    [&](OpBuilder &bbb, Location loc, Value ktIdx, ValueRange) {
                      Value kt =
                          arith::IndexCastOp::create(bbb, loc, i32Ty, ktIdx);

                      // Ring slot p = kt & kRingMask; activation and weight use
                      // independent strides.
                      Value p =
                          arith::AndIOp::create(bbb, loc, kt, i32_ringMask);
                      Value actLocal =
                          arith::MulIOp::create(bbb, loc, p, i32_actTileBytes);
                      Value actOffG = g(bbb, loc, actLocal);
                      Value wgtSlot =
                          arith::MulIOp::create(bbb, loc, p, i32_wgtTileBytes);
                      Value wgtLocal =
                          arith::AddIOp::create(bbb, loc, wgtSlot, i32_wgtBase);
                      Value wgtOffG = g(bbb, loc, wgtLocal);

                      // F16 stages activation; u8i8 has fused copy and layout.
                      if (isF16) {
                        hexkl::MicroHMXCopySubmatrixToF16Op::create(
                            bbb, loc, vtcm, scrOffG, lhs, rowTile, kt, M, K);
                        hexkl::MicroHMXRmToAhF16Op::create(bbb, loc, vtcm,
                                                           actOffG, scrOffG);
                        hexkl::MicroHMXRmToWhF16Op::create(
                            bbb, loc, vtcm, wgtOffG, rhs, kt, colTile, N);
                      } else {
                        hexkl::MicroHMXCopySubmatrixTo8bActivationOp::create(
                            bbb, loc, vtcm, actOffG, lhs, rowTile, kt, M, K);
                        hexkl::MicroHMXRmToWhI8Op::create(
                            bbb, loc, vtcm, wgtOffG, rhs, kt, colTile, N);
                      }

                      // clear_acc on first K-block, write_out on last.
                      Value clearAcc = arith::CmpIOp::create(
                          bbb, loc, arith::CmpIPredicate::eq, ktIdx, idx0);
                      Value writeOut = arith::CmpIOp::create(
                          bbb, loc, arith::CmpIPredicate::eq, ktIdx,
                          kTilesMinus1);

                      hexkl::MicroHMXDispatchOp::create(
                          bbb, loc, queue, threadId, actOffG, wgtOffG, accOffG,
                          i32_one, clearAcc, writeOut, jobKind);
                      scf::YieldOp::create(bbb, loc);
                    });

                // Wait until the daemon drains this lane and publishes
                // acc_read.
                hexkl::MicroHMXWaitIdleOp::create(bb, loc, queue, threadId);

                // F16-to-F32 fuses crouton layout conversion with widening;
                // F16 output still needs AH-to-RM conversion. U8I8 stores
                // directly from the accumulator tile.
                if (isF16) {
                  if (cast<MemRefType>(result.getType())
                          .getElementType()
                          .isF16()) {
                    hexkl::MicroHMXAhToRmF16Op::create(bb, loc, vtcm, flatOffG,
                                                       accOffG);
                    hexkl::MicroHMXCopyF16ToF16SubmatrixHvxOp::create(
                        bb, loc, vtcm, flatOffG, result, rowTile, colTile, M,
                        N);
                  } else {
                    hexkl::MicroHMXCroutonF16ToF32SubmatrixHvxOp::create(
                        bb, loc, vtcm, accOffG, result, rowTile, colTile, M, N);
                  }
                } else {
                  hexkl::MicroHMXCopy32bToSubmatrixOp::create(
                      bb, loc, vtcm, accOffG, result, rowTile, colTile, M, N);
                }
                scf::YieldOp::create(bb, loc);
              });

          scf::YieldOp::create(b, loc);
        });

    rewriter.eraseOp(op);
    return success();
  }

  int64_t vtcmBudgetBytes;
  int64_t hmxN32GroupLimit;
};

// Checks per-worker alignment, legacy-ring minimum size, and i32 offset
// addressability. Physical VTCM availability is enforced by the launcher
// allocation request, not by this compile-time validation.
static LogicalResult validateDaemonVtcmBudget(Operation *op,
                                              int64_t budgetBytes) {
  if (budgetBytes <= 0 || budgetBytes % kHmxActivationAlignment != 0 ||
      budgetBytes >
          std::numeric_limits<int32_t>::max() / HMX_MICRO_QUEUE_MAX_LANES) {
    op->emitError("HMX daemon VTCM budget must be positive, a multiple of ")
        << kHmxActivationAlignment
        << " bytes, and keep all worker offsets within signed i32";
    return failure();
  }
  int64_t minimumLayoutBytes =
      std::max(kF16Layout.perInstBytes, kU8I8Layout.perInstBytes);
  if (budgetBytes < minimumLayoutBytes) {
    op->emitError("HMX daemon VTCM budget must be at least ")
        << minimumLayoutBytes << " bytes for the legacy ring layout";
    return failure();
  }
  return success();
}

// Rejects negative output-group limits before rewrite construction.
static LogicalResult validateDaemonN32GroupLimit(Operation *op,
                                                 int64_t groupLimit) {
  if (groupLimit < 0) {
    op->emitError("HMX N32 output-group limit must be non-negative");
    return failure();
  }
  return success();
}

// Registers the daemon matmul rewrite pattern with its planning limits.
void populateDecomposeHexKLMatmulToDaemonPatterns(RewritePatternSet &patterns,
                                                  int64_t vtcmBudgetBytes,
                                                  int64_t hmxN32GroupLimit) {
  patterns.add<DecomposeHexKLMatmulToDaemon>(patterns.getContext(),
                                             vtcmBudgetBytes, hmxN32GroupLimit);
}

// Validates pass options and applies the daemon matmul rewrite.
struct DecomposeHexKLMatmulToDaemonPass
    : public ::impl::DecomposeHexKLMatmulToDaemonBase<
          DecomposeHexKLMatmulToDaemonPass> {
  using Base = ::impl::DecomposeHexKLMatmulToDaemonBase<
      DecomposeHexKLMatmulToDaemonPass>;

  explicit DecomposeHexKLMatmulToDaemonPass(
      const DecomposeHexKLMatmulToDaemonOptions &options)
      : Base(options) {}

  // Registers dialects created by the rewrite.
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<hexkl::HexKLDialect, arith::ArithDialect, scf::SCFDialect,
                    memref::MemRefDialect>();
  }

  // Validates options and applies the rewrite patterns.
  void runOnOperation() override {
    if (failed(validateDaemonVtcmBudget(getOperation().getOperation(),
                                        vtcmBudgetBytes)))
      return signalPassFailure();
    if (failed(validateDaemonN32GroupLimit(getOperation().getOperation(),
                                           hmxN32GroupLimit)))
      return signalPassFailure();
    // The daemon converts row-major RHS tiles to WH. Applying that conversion
    // to prepacked WH bytes would reorder them a second time. Reject these
    // inputs before rewriting, including when this pass is invoked directly.
    WalkResult packedRhs = getOperation()->walk([](hexkl::MatmulOp op) {
      if (!op->hasAttr("rhs_prepacked_wh") &&
          !op->hasAttr("rhs_prepacked_layout"))
        return WalkResult::advance();
      op.emitOpError("prepacked WH RHS is not supported by the micro-daemon "
                     "decomposition; use micro mode");
      return WalkResult::interrupt();
    });
    if (packedRhs.wasInterrupted())
      return signalPassFailure();

    RewritePatternSet patterns(&getContext());
    populateDecomposeHexKLMatmulToDaemonPatterns(patterns, vtcmBudgetBytes,
                                                 hmxN32GroupLimit);
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns)))) {
      return signalPassFailure();
    }
  }
};

} // namespace

// Creates the configured daemon matmul pass.
std::unique_ptr<InterfacePass<mlir::FunctionOpInterface>>
hexagon::createDecomposeHexKLMatmulToDaemonPass(
    const DecomposeHexKLMatmulToDaemonOptions &options) {
  return std::make_unique<DecomposeHexKLMatmulToDaemonPass>(options);
}
