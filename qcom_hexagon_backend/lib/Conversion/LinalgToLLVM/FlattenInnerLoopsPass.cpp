//===- FlattenInnerLoopsPass.cpp - Form contiguous vector-sized groups ----===//
//
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause.
// For more license information:
//   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
//
//===----------------------------------------------------------------------===//

#include "hexagon/Conversion/LinalgToLLVM/Common.h"
#include "hexagon/Conversion/LinalgToLLVM/LinalgToLLVM.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Bufferization/IR/BufferizableOpInterface.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"

#include <numeric>

using namespace mlir;
using namespace mlir::hexagon;

#define GEN_PASS_DEF_HEXAGONFLATTENINNERLOOPS
#include "hexagon/Conversion/LinalgToLLVM/Passes.h.inc"

namespace {

static bool isLikelyContiguous(Value value, int64_t numDims) {
  bufferization::BufferizationOptions options;
  options.bufferizeFunctionBoundaries = true;
  options.setFunctionBoundaryTypeConversion(
      bufferization::LayoutMapOption::IdentityLayoutMap);
  // Assume dense storage for profitability when inference is inconclusive.
  // Actual bufferization still inserts copies where needed.
  options.unknownTypeConverterFn = [](TensorType type, Attribute memorySpace,
                                      const auto &) {
    return bufferization::getMemRefTypeWithStaticIdentityLayout(type,
                                                                memorySpace);
  };
  bufferization::BufferizationState state;
  auto bufferType = bufferization::getBufferType(value, options, state);
  if (failed(bufferType))
    return false;
  auto type = dyn_cast<MemRefType>(*bufferType);
  return type && type.areTrailingDimsContiguous(numDims);
}

static LogicalResult flattenInnerLoops(linalg::LinalgOp op) {
  unsigned numLoops = op.getNumLoops();
  // TODO: Support reduction loops where possible.
  if (!isa<linalg::GenericOp, linalg::CopyOp>(op.getOperation()) ||
      !op.hasPureTensorSemantics() || numLoops < 2 ||
      op.getNumParallelLoops() != numLoops)
    return success();

  auto tileSize = computeDataTileSize(op);
  auto ranges = op.getStaticLoopRanges();
  int64_t innerSize = ranges.back();
  if (!tileSize || innerSize <= 0 || innerSize >= *tileSize)
    return success();

  auto maps = op.getIndexingMapsArray();
  if (!llvm::all_of(maps, [&](AffineMap map) {
        return map.isProjectedPermutation() &&
               (!map.isFunctionOfDim(numLoops - 1) ||
                map.getDimPosition(map.getNumResults() - 1) == numLoops - 1);
      }))
    return success();

  for (int d = numLoops - 2; d >= 0; --d) {
    if (ranges[d] <= 0)
      break;
    ReassociationIndices group(numLoops - d);
    std::iota(group.begin(), group.end(), d);
    if (!linalg::areDimSequencesPreserved(maps, {group}))
      break;
    for (OpOperand &operand : op->getOpOperands()) {
      if (op.getMatchingIndexingMap(&operand).isFunctionOfDim(numLoops - 1) &&
          !isLikelyContiguous(operand.get(), group.size()))
        return success();
    }

    int64_t rows = *tileSize / std::gcd<int64_t>(*tileSize, innerSize);
    if (ranges[d] % rows != 0) {
      // Track divisibility without multiplying potentially large extents.
      innerSize =
          std::gcd<int64_t>(*tileSize, innerSize) * std::gcd(rows, ranges[d]);
      continue;
    }

    SmallVector<ReassociationIndices> reassociation;
    for (int i = 0; i < d; ++i)
      reassociation.push_back({i});
    reassociation.push_back(group);

    IRRewriter rewriter(op.getContext());
    rewriter.setInsertionPoint(op);
    linalg::LinalgOp target = op;
    if (rows < ranges[d]) {
      // Keep an outer loop over row groups instead of flattening it away.
      SmallVector<int64_t> tileSizes(numLoops, 0);
      tileSizes[d] = rows;
      linalg::LinalgTilingOptions options;
      options.setTileSizes(tileSizes);
      auto tiled = linalg::tileLinalgOp(rewriter, op, options);
      if (failed(tiled))
        return op.emitError("failed to tile contiguous row groups");
      target = tiled->op;
      rewriter.replaceOp(op, tiled->tensorResults);
      rewriter.setInsertionPoint(target);
    }
    auto collapsed =
        linalg::collapseOpIterationDims(target, reassociation, rewriter);
    if (failed(collapsed))
      return target.emitError("failed to collapse contiguous parallel loops");
    rewriter.replaceOp(target, collapsed->results);
    break;
  }
  return success();
}

struct HexagonFlattenInnerLoopsPass
    : ::impl::HexagonFlattenInnerLoopsBase<HexagonFlattenInnerLoopsPass> {
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<affine::AffineDialect, arith::ArithDialect,
                    bufferization::BufferizationDialect, linalg::LinalgDialect,
                    scf::SCFDialect, tensor::TensorDialect>();
  }

  void runOnOperation() override {
    if (getOperation()
            .walk([](linalg::LinalgOp op) {
              return failed(flattenInnerLoops(op)) ? WalkResult::interrupt()
                                                   : WalkResult::advance();
            })
            .wasInterrupted())
      signalPassFailure();
  }
};

} // namespace

std::unique_ptr<OperationPass<func::FuncOp>>
hexagon::createHexagonFlattenInnerLoopsPass() {
  return std::make_unique<HexagonFlattenInnerLoopsPass>();
}
