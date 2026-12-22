//===- VTCMTilingCompositePass.cpp - VTCM tiling for composite ops --------===//
//
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause.
// For more license information:
//   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
//
//===----------------------------------------------------------------------===//
//
// Tiles composite ops (softmax, rms_norm, layer_norm) along parallel dims so
// that operands fit in VTCM.  If they already fit, operands are moved to VTCM
// without tiling.  When tiling is needed, the generated scf.for is annotated
// with `tiled_generic` + `all_parallel` for downstream double-buffering.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/TileUsingInterface.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Interfaces/DestinationStyleOpInterface.h"
#include "mlir/Interfaces/TilingInterface.h"
#include "mlir/Pass/Pass.h"

#include "hexagon/Conversion/LinalgToLLVM/Common.h"
#include "hexagon/Conversion/LinalgToLLVM/LinalgToLLVM.h"
#include "hexagon/Conversion/LinalgToLLVM/VTCMUtils.h"
#include "hexagon/Dialect/Composite/IR/CompositeOps.h"

#include <cmath>
#include <limits>

using namespace mlir;
using namespace mlir::utils;
using namespace hexagon;

#define GEN_PASS_DEF_VTCMTILINGCOMPOSITE
#include "hexagon/Conversion/LinalgToLLVM/Passes.h.inc"

namespace {

static bool isTargetCompositeOp(Operation *op) {
  // LayerNormOp excluded: its getTiledImplementation does not slice the
  // mean_out/rstd_out side outputs, so tiling would produce wrong results.
  return isa<composite::SoftmaxOp, composite::RmsNormOp>(op);
}

/// Extract static ranges from TilingInterface::getIterationDomain().
/// Returns false if any dimension is dynamic.
static bool getStaticRanges(TilingInterface tilingOp,
                            SmallVectorImpl<int64_t> &ranges) {
  OpBuilder b(tilingOp.getContext());
  b.setInsertionPoint(tilingOp);
  SmallVector<Range> domain = tilingOp.getIterationDomain(b);
  ranges.clear();
  ranges.reserve(domain.size());
  for (const Range &r : domain) {
    std::optional<int64_t> size = getConstantIntValue(r.size);
    if (!size)
      return false;
    ranges.push_back(*size);
  }
  return true;
}

/// Total memory footprint (bytes) of all tensor operands at the given iteration
/// sizes.  Simpler than VTCMTilingOptions because composite ops have a direct
/// operand-to-iteration-domain mapping (no indexing_maps), so each operand's
/// last N dims map to the last N iteration dims.
static int64_t computeFootprint(Operation *op, ArrayRef<int64_t> iterSizes) {
  int64_t total = 0;
  int64_t iterRank = iterSizes.size();
  for (Value operand : op->getOperands()) {
    auto tt = dyn_cast<RankedTensorType>(operand.getType());
    if (!tt)
      continue;
    auto elemSize = getElementSizeInBytes(tt.getElementType());
    int64_t operandRank = tt.getRank();
    if (!elemSize || operandRank > iterRank)
      return std::numeric_limits<int64_t>::max();
    int64_t numElements = 1;
    for (int64_t i = 0; i < operandRank; ++i)
      numElements *= iterSizes[iterRank - operandRank + i];
    total += numElements * (*elemSize);
  }
  return total;
}

/// Power-of-2 reduction factor to bring `size` within `budget`.
static int64_t getReductionFactor(int64_t size, int64_t budget) {
  if (size <= budget)
    return 1;
  auto ratio = static_cast<double>(size) / budget;
  return 1LL << static_cast<int64_t>(std::ceil(std::log2(ratio)));
}

/// Order parallel dimensions by tiling effectiveness (halve each, pick
/// smallest footprint first).
static SmallVector<int64_t>
generateTilingPriorityOrder(TilingInterface tilingOp,
                            ArrayRef<int64_t> staticRanges) {
  Operation *op = tilingOp.getOperation();
  auto iteratorTypes = tilingOp.getLoopIteratorTypes();
  SmallVector<int64_t> effectiveSizes(staticRanges.begin(), staticRanges.end());

  SmallVector<int64_t> ordering;
  // Only tile parallel dims: composite ops compute reductions (max, sum) that
  // require the full reduction axis, so splitting it would be incorrect.
  for (auto targetType : {IteratorType::parallel}) {
    SmallVector<std::pair<int64_t, int64_t>> dimFootprints;
    for (int64_t d = 0, e = staticRanges.size(); d < e; ++d) {
      if (iteratorTypes[d] != targetType)
        continue;
      int64_t saved = effectiveSizes[d];
      effectiveSizes[d] = std::max<int64_t>(saved / 2, 1);
      int64_t fp = computeFootprint(op, effectiveSizes);
      dimFootprints.push_back({fp, d});
      effectiveSizes[d] = saved;
    }
    llvm::sort(dimFootprints);
    for (auto [fp, d] : dimFootprints)
      ordering.push_back(d);
  }

  return ordering;
}

/// Compute tile sizes so the footprint fits within the VTCM budget.  Returns
/// full ranges (no tiling), reduced tile sizes, or nullopt if it cannot fit.
static std::optional<SmallVector<int64_t>>
determineTileSizes(TilingInterface tilingOp, ArrayRef<int64_t> staticRanges,
                   int64_t budget) {
  Operation *op = tilingOp.getOperation();
  int64_t fullFootprint = computeFootprint(op, staticRanges);

  if (fullFootprint <= budget)
    return SmallVector<int64_t>(staticRanges.begin(), staticRanges.end());

  auto priorityDims = generateTilingPriorityOrder(tilingOp, staticRanges);
  SmallVector<int64_t> tileSizes(staticRanges.begin(), staticRanges.end());
  int64_t rf = getReductionFactor(fullFootprint, budget);

  for (int64_t d : priorityDims) {
    tileSizes[d] = std::max<int64_t>(tileSizes[d] / rf, 1);
    int64_t fp = computeFootprint(op, tileSizes);
    if (fp <= budget)
      return tileSizes;
    rf = getReductionFactor(fp, budget);
  }

  return std::nullopt;
}

/// Move DPS inputs to VTCM (copy) and DPS inits to VTCM (alloc-only, since
/// composite ops are write-only in their init operand).
static void moveOperandsToVTCM(IRRewriter &rewriter, Operation *op) {
  auto dstOp = cast<DestinationStyleOpInterface>(op);
  Location loc = op->getLoc();

  for (OpOperand *input : dstOp.getDpsInputOperands()) {
    if (!isa<RankedTensorType>(input->get().getType()))
      continue;
    Value vtcmCopy = copyToVTCM(rewriter, input->get(), loc);
    rewriter.modifyOpInPlace(op, [&]() { input->set(vtcmCopy); });
  }

  for (OpOperand &init : dstOp.getDpsInitsMutable()) {
    if (!isa<RankedTensorType>(init.get().getType()))
      continue;
    Value vtcmAlloc = allocOnVTCM(rewriter, init.get(), loc);
    rewriter.modifyOpInPlace(op, [&]() { init.set(vtcmAlloc); });
  }
}

/// Copy each result back to DDR and replace downstream uses.
static void copyResultsToDDR(IRRewriter &rewriter, Operation *op) {
  for (OpResult result : op->getResults()) {
    Value ddrCopy = copyToDDR(rewriter, result, op->getLoc());
    rewriter.replaceAllUsesExcept(result, ddrCopy, ddrCopy.getDefiningOp());
  }
}

//===----------------------------------------------------------------------===//
// VTCMTilingCompositePass
//===----------------------------------------------------------------------===//

struct VTCMTilingCompositePass
    : public ::impl::VTCMTilingCompositeBase<VTCMTilingCompositePass> {
  explicit VTCMTilingCompositePass(const VTCMTilingCompositeOptions &options)
      : Base(options) {}

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<bufferization::BufferizationDialect, scf::SCFDialect,
                    tensor::TensorDialect>();
  }

  void runOnOperation() override;
};

void VTCMTilingCompositePass::runOnOperation() {
  int64_t budget = vtcmBudget > 0 ? vtcmBudget : (int64_t)vtcmSizeInBytes;
  auto funcOp = getOperation();

  SmallVector<Operation *> candidates;
  funcOp.walk([&](Operation *op) {
    if (isTargetCompositeOp(op))
      candidates.push_back(op);
  });

  for (Operation *op : candidates) {
    auto tilingOp = cast<TilingInterface>(op);
    IRRewriter rewriter(op->getContext());

    SmallVector<int64_t> staticRanges;
    if (!getStaticRanges(tilingOp, staticRanges))
      continue;

    auto tileSizes = determineTileSizes(tilingOp, staticRanges, budget);
    if (!tileSizes)
      continue;

    // Already fits — move operands without tiling.
    if (llvm::equal(*tileSizes, staticRanges)) {
      moveOperandsToVTCM(rewriter, op);
      copyResultsToDDR(rewriter, op);
      continue;
    }

    // Non-zero tile sizes for all dims → fully static extract_slice types.
    SmallVector<OpFoldResult> tileSizesOFR;
    auto *ctx = op->getContext();
    for (int64_t ts : *tileSizes)
      tileSizesOFR.push_back(IntegerAttr::get(IndexType::get(ctx), ts));

    scf::SCFTilingOptions tilingOptions;
    tilingOptions.setTileSizes(tileSizesOFR);
    tilingOptions.setLoopType(scf::SCFTilingOptions::LoopType::ForOp);

    rewriter.setInsertionPoint(op);
    FailureOr<scf::SCFTilingResult> tiledResults =
        scf::tileUsingSCF(rewriter, tilingOp, tilingOptions);
    if (failed(tiledResults))
      continue;

    rewriter.replaceOp(op, tiledResults->replacements);

    assert(!tiledResults->tiledOps.empty() && "expected tiled op");
    moveOperandsToVTCM(rewriter, tiledResults->tiledOps[0]);

    // Annotate loop for downstream double-buffering passes.
    if (!tiledResults->loops.empty()) {
      Operation *loop = tiledResults->loops[0].getOperation();
      loop->setAttr("tiled_generic", UnitAttr::get(ctx));
      loop->setAttr("all_parallel", UnitAttr::get(ctx));
    }
  }
}

} // namespace

std::unique_ptr<InterfacePass<mlir::FunctionOpInterface>>
hexagon::createVTCMTilingCompositePass(
    const VTCMTilingCompositeOptions &options) {
  return std::make_unique<VTCMTilingCompositePass>(options);
}
