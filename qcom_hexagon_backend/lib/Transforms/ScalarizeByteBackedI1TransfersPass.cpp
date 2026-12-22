//===- ScalarizeByteBackedI1TransfersPass.cpp -----------------------------===//
//
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause.
// For more license information:
//   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
//
//===----------------------------------------------------------------------===//
//
// Values in `memref<...xi1>` use one byte per element. The default lowerings
// for vector read/writes do not conform to that layout. This is commonly seen
// when reading/writing masks. We can do intermediate scalarization when
// reading/writing masks to use the proper layout.
//
// Scalarization only applies to vectors that are:
//  - rank-1
//  - unit-stride
//  - unmasked
//  - static shape
//  - inbounds
//
// We rewrite `vector.transfer_read` ops to a collection of `memref.load` ops
// assembled by `vector.from_elements`
//
// We rewrite `vector.transfer_write` ops to per-lane `vector.extract` and
// `memref.store` ops.
//
// Scalarization is bounded to 128-element vectors by default to limit scalar IR
// growth.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "hexagon/Transforms/Transforms.h"

using namespace mlir;
using namespace hexagon;

#define GEN_PASS_DEF_SCALARIZEBYTEBACKEDI1TRANSFERS
#include "hexagon/Transforms/Passes.h.inc"

namespace {

struct ByteBackedI1TransferReadPattern
    : public OpRewritePattern<vector::TransferReadOp> {
  ByteBackedI1TransferReadPattern(MLIRContext *context, int64_t maxElements)
      : OpRewritePattern(context), maxElements(maxElements) {}

  LogicalResult matchAndRewrite(vector::TransferReadOp op,
                                PatternRewriter &rewriter) const override {
    auto memrefType = dyn_cast<MemRefType>(op.getBase().getType());
    auto vectorType = dyn_cast<VectorType>(op.getVector().getType());
    auto inBounds = op.getInBounds();
    SmallVector<int64_t> strides;
    int64_t offset;
    if (!memrefType || memrefType.getRank() != 1 ||
        !memrefType.getElementType().isInteger(1) || !vectorType ||
        vectorType.getRank() != 1 || !vectorType.hasStaticShape() ||
        !vectorType.getElementType().isInteger(1) ||
        vectorType.getDimSize(0) > maxElements || op.getIndices().size() != 1 ||
        !op.getPermutationMap().isIdentity() || op.getMask() ||
        inBounds.size() != 1 ||
        failed(memrefType.getStridesAndOffset(strides, offset)) ||
        strides[0] != 1)
      return failure();

    auto inBoundsValue = dyn_cast<BoolAttr>(inBounds[0]);
    if (!inBoundsValue || !inBoundsValue.getValue())
      return failure();

    SmallVector<Value> elements;
    elements.reserve(vectorType.getDimSize(0));
    for (int64_t lane = 0; lane < vectorType.getDimSize(0); ++lane) {
      Value index = op.getIndices().front();
      if (lane != 0) {
        Value laneOffset =
            arith::ConstantIndexOp::create(rewriter, op.getLoc(), lane);
        index = arith::AddIOp::create(rewriter, op.getLoc(), index, laneOffset);
      }
      elements.push_back(memref::LoadOp::create(
          rewriter, op.getLoc(), op.getBase(), ValueRange{index}));
    }

    Value result = vector::FromElementsOp::create(rewriter, op.getLoc(),
                                                  vectorType, elements)
                       .getResult();
    rewriter.replaceOp(op, result);
    return success();
  }

  int64_t maxElements;
};

struct ByteBackedI1TransferWritePattern
    : public OpRewritePattern<vector::TransferWriteOp> {
  ByteBackedI1TransferWritePattern(MLIRContext *context, int64_t maxElements)
      : OpRewritePattern(context), maxElements(maxElements) {}

  LogicalResult matchAndRewrite(vector::TransferWriteOp op,
                                PatternRewriter &rewriter) const override {
    auto memrefType = dyn_cast<MemRefType>(op.getBase().getType());
    auto vectorType = dyn_cast<VectorType>(op.getVector().getType());
    auto inBounds = op.getInBounds();
    SmallVector<int64_t> strides;
    int64_t offset;
    if (!memrefType || memrefType.getRank() != 1 ||
        !memrefType.getElementType().isInteger(1) || !vectorType ||
        vectorType.getRank() != 1 || !vectorType.hasStaticShape() ||
        !vectorType.getElementType().isInteger(1) ||
        vectorType.getDimSize(0) > maxElements || op.getIndices().size() != 1 ||
        !op.getPermutationMap().isIdentity() || op.getMask() ||
        inBounds.size() != 1 ||
        failed(memrefType.getStridesAndOffset(strides, offset)) ||
        strides[0] != 1)
      return failure();

    auto inBoundsValue = dyn_cast<BoolAttr>(inBounds[0]);
    if (!inBoundsValue || !inBoundsValue.getValue())
      return failure();

    for (int64_t lane = 0; lane < vectorType.getDimSize(0); ++lane) {
      Value index = op.getIndices().front();
      if (lane != 0) {
        Value laneOffset =
            arith::ConstantIndexOp::create(rewriter, op.getLoc(), lane);
        index = arith::AddIOp::create(rewriter, op.getLoc(), index, laneOffset);
      }
      Value element = vector::ExtractOp::create(
          rewriter, op.getLoc(), op.getVector(), ArrayRef<int64_t>{lane});
      memref::StoreOp::create(rewriter, op.getLoc(), element, op.getBase(),
                              ValueRange{index});
    }

    rewriter.eraseOp(op);
    return success();
  }

  int64_t maxElements;
};
static void doByteBackedI1TransferScalarization(ModuleOp moduleOp,
                                                int64_t maxElements) {
  RewritePatternSet patterns(moduleOp.getContext());
  patterns.add<ByteBackedI1TransferReadPattern>(patterns.getContext(),
                                                maxElements);
  patterns.add<ByteBackedI1TransferWritePattern>(patterns.getContext(),
                                                 maxElements);
  FrozenRewritePatternSet frozenPatterns = std::move(patterns);

  moduleOp.walk([&](func::FuncOp funcOp) {
    (void)applyPatternsGreedily(funcOp, frozenPatterns);
  });
}

struct ScalarizeByteBackedI1TransfersPass
    : public ::impl::ScalarizeByteBackedI1TransfersBase<
          ScalarizeByteBackedI1TransfersPass> {
public:
  explicit ScalarizeByteBackedI1TransfersPass(int64_t maxElements)
      : maxElements(maxElements) {}

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, func::FuncDialect,
                    memref::MemRefDialect, vector::VectorDialect>();
  }

  void runOnOperation() override {
    doByteBackedI1TransferScalarization(getOperation(), maxElements);
  }

private:
  int64_t maxElements;
};

} // namespace

std::unique_ptr<OperationPass<ModuleOp>>
hexagon::createScalarizeByteBackedI1TransfersPass(int64_t maxElements) {
  return std::make_unique<ScalarizeByteBackedI1TransfersPass>(maxElements);
}
