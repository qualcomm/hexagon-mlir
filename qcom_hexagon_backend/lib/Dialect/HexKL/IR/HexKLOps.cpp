//===- HexKLOps.cpp - HexKL Ops  ------------------------------------------===//
//
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause.
// For more license information:
//   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
//
//===----------------------------------------------------------------------===//

#include "hexagon/Common/Common.h"
#include "hexagon/Dialect/HexKL/IR/HexKLDialect.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ValueBoundsOpInterface.h"
#include "mlir/Support/LLVM.h"
#include <cmath>

using namespace mlir;
using namespace mlir::hexkl;

/// Dialect creation, the instance will be owned by the context. This is the
/// point of registration of custom operations for the dialect.
void HexKLDialect::registerOperations() {
  addOperations<
#define GET_OP_LIST
#include "hexagon/Dialect/HexKL/IR/HexKLOps.cpp.inc"
      >();
}

//===----------------------------------------------------------------------===//
// ODS-Generated Declarations
//===----------------------------------------------------------------------===//

#define GET_OP_CLASSES
#include "hexagon/Dialect/HexKL/IR/HexKLOps.cpp.inc"

// Rank and dimension agreement are checked by MatmulOp::verify below.
// These extra checks describe physical WH storage, including direct IR users.
static LogicalResult verifyPackedRhs(MatmulOp op) {
  auto rhsType = cast<ShapedType>(op.getRhs().getType());
  const bool packed = op->hasAttr("rhs_prepacked_wh");
  auto layout = op->getAttrOfType<StringAttr>("rhs_prepacked_layout");
  if (!packed) {
    if (layout)
      return op.emitOpError("packed layout requires rhs_prepacked_wh");
    return success();
  }
  if (!rhsType.hasStaticShape() || rhsType.getDimSize(0) <= 0 ||
      rhsType.getDimSize(1) <= 0 || rhsType.getDimSize(0) % 32 ||
      rhsType.getDimSize(1) % 32)
    return op.emitOpError("prepacked WH RHS requires positive static rank-2 "
                          "dimensions divisible by 32");
  if (auto memrefType = dyn_cast<MemRefType>(rhsType))
    if (!memrefType.getLayout().isIdentity())
      return op.emitOpError(
          "prepacked WH RHS requires contiguous identity-layout storage");
  if (layout && layout.getValue() != "hexkl_wh")
    return op.emitOpError("packed RHS has an unsupported WH layout");
  if (rhsType.getElementType().isInteger(8) && !layout)
    return op.emitOpError("packed i8 RHS requires hexkl_wh layout");
  return success();
}

// Requires 1D memref<i8> in VTCM (memory space 1).
static LogicalResult verifyHmxBlockMemref(Operation *op, Value v) {
  auto memrefType = dyn_cast<MemRefType>(v.getType());
  if (!memrefType)
    return op->emitOpError("expected hmx_block to be a memref");

  if (!memrefType.hasRank() || memrefType.getRank() != 1)
    return op->emitOpError("hmx_block must be a rank-1 memref");

  auto elem = dyn_cast<IntegerType>(memrefType.getElementType());
  if (!elem || elem.getWidth() != 8)
    return op->emitOpError("hmx_block element type must be i8");

  if (memrefType.getMemorySpaceAsInt() != hexagon::VTCM_ADDRESS_SPACE)
    return op->emitOpError(
        "hmx_block must be in VTCM address space (memory space 1)");

  return success();
}

/// Verify that if a value is a constant integer, it must be non-negative.
static LogicalResult verifyNonNegativeIfConst(Operation *op, Value v,
                                              StringRef name) {
  if (auto c = mlir::getConstantIntValue(v))
    if (*c < 0)
      return op->emitOpError() << name << " must be non-negative";
  return success();
}

/// Helper function to verify non-negative operands.
/// Returns failure if verification fails.
template <typename... Args>
static LogicalResult verifyNonNegative(Operation *op, Value v, StringRef name,
                                       Args... args) {
  if (failed(verifyNonNegativeIfConst(op, v, name)))
    return failure();
  if constexpr (sizeof...(args) > 0) {
    return verifyNonNegative(op, args...);
  }
  return success();
}

LogicalResult MatmulOp::verify() {
  Operation *op = getOperation();
  if (Attribute attr = op->getAttr("hexkl.activation_scale")) {
    auto scale = dyn_cast<FloatAttr>(attr);
    if (!scale ||
        !std::isfinite(static_cast<float>(scale.getValueAsDouble())) ||
        static_cast<float>(scale.getValueAsDouble()) <= 0)
      return emitOpError("hexkl.activation_scale must be a positive finite "
                         "FP32-representable float");
  }
  auto lhsType = cast<ShapedType>(getLhs().getType());
  auto rhsType = cast<ShapedType>(getRhs().getType());
  auto outsType = cast<ShapedType>(getOuts().getType());
  Type lhsElem = lhsType.getElementType();
  Type rhsElem = rhsType.getElementType();
  Type outsElem = outsType.getElementType();

  const bool packed = op->hasAttr("rhs_prepacked_wh");
  const bool f16Output = outsElem.isF16() || outsElem.isF32();
  bool isF16Combo = lhsElem.isF16() && rhsElem.isF16() && f16Output;
  // Packed INT8 is storage for FP16 HMX, not the native integer path.
  bool packedI8 =
      packed && lhsElem.isF16() && rhsElem.isInteger(8) && f16Output;
  bool isU8I8Combo = !packed && lhsElem.isInteger(8) && rhsElem.isInteger(8) &&
                     outsElem.isInteger(32);
  if (!isF16Combo && !isU8I8Combo && !packedI8)
    return op->emitOpError("expected (lhs, rhs, outs) element types to be "
                           "either (f16, f16, "
                           "f16|f32) or (i8, i8, i32); got (")
           << lhsElem << ", " << rhsElem << ", " << outsElem << ")";

  if (lhsType.getRank() != 2 || rhsType.getRank() != 2 ||
      outsType.getRank() != 2)
    return op->emitOpError("expected lhs, rhs and outs to be rank 2");

  auto checkDim = [&](StringRef name, int64_t a, int64_t b) -> LogicalResult {
    if (ShapedType::isDynamic(a) || ShapedType::isDynamic(b) || a == b)
      return success();
    return op->emitOpError("mismatched ")
           << name << " dimension: " << a << " vs " << b;
  };
  if (failed(checkDim("K", lhsType.getDimSize(1), rhsType.getDimSize(0))) ||
      failed(checkDim("M", lhsType.getDimSize(0), outsType.getDimSize(0))) ||
      failed(checkDim("N", rhsType.getDimSize(1), outsType.getDimSize(1))))
    return failure();

  if (getNumResults() == 1 && getResult()[0].getType() != outsType)
    return op->emitOpError("expected result type to match outs type");

  return verifyPackedRhs(*this);
}

void MatmulOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  for (OpOperand &operand : getOperation()->getOpOperands()) {
    if (!isa<MemRefType>(operand.get().getType()))
      continue;
    effects.emplace_back(MemoryEffects::Read::get(), &operand,
                         SideEffects::DefaultResource::get());
    if (isDpsInit(&operand))
      effects.emplace_back(MemoryEffects::Write::get(), &operand,
                           SideEffects::DefaultResource::get());
  }
}

//===----------------------------------------------------------------------===//
// MatmulOp TilingInterface
//
// Domain is (M, N, K); only M is tiled. K is a reduction into an overwritten
// `outs`, and the lowering ignores strides, so N tiles would be misread.
//===----------------------------------------------------------------------===//

SmallVector<utils::IteratorType> MatmulOp::getLoopIteratorTypes() {
  return {utils::IteratorType::parallel, utils::IteratorType::parallel,
          utils::IteratorType::reduction};
}

SmallVector<Range> MatmulOp::getIterationDomain(OpBuilder &b) {
  Location loc = getLoc();
  OpFoldResult zero = b.getIndexAttr(0), one = b.getIndexAttr(1);
  return {Range{zero, linalg::createFoldedDimOp(b, loc, getLhs(), 0), one},
          Range{zero, linalg::createFoldedDimOp(b, loc, getOuts(), 1), one},
          Range{zero, linalg::createFoldedDimOp(b, loc, getLhs(), 1), one}};
}

static bool coversWholeDim(OpFoldResult offset, OpFoldResult size, Value shaped,
                           int64_t dim) {
  if (!isZeroInteger(offset))
    return false;
  FailureOr<bool> equal =
      ValueBoundsConstraintSet::areEqual(size, {shaped, dim});
  return succeeded(equal) && *equal;
}

FailureOr<TilingResult>
MatmulOp::getTiledImplementation(OpBuilder &b, ArrayRef<OpFoldResult> offsets,
                                 ArrayRef<OpFoldResult> sizes) {
  Location loc = getLoc();
  if (offsets.size() != 3 || sizes.size() != 3)
    return failure();
  if (!hasPureTensorSemantics())
    return failure();
  if (!coversWholeDim(offsets[1], sizes[1], getOuts(), 1) ||
      !coversWholeDim(offsets[2], sizes[2], getLhs(), 1))
    return failure();

  OpFoldResult n = tensor::getMixedSize(b, loc, getOuts(), 1);
  OpFoldResult k = tensor::getMixedSize(b, loc, getLhs(), 1);

  OpFoldResult zero = b.getIndexAttr(0), one = b.getIndexAttr(1);
  SmallVector<OpFoldResult> unit{one, one};
  auto lhs = tensor::ExtractSliceOp::create(
      b, loc, getLhs(), {offsets[0], zero}, {sizes[0], k}, unit);
  auto outs = tensor::ExtractSliceOp::create(
      b, loc, getOuts(), {offsets[0], zero}, {sizes[0], n}, unit);
  auto tiled = MatmulOp::create(b, loc, TypeRange{outs.getType()},
                                lhs.getResult(), getRhs(), outs.getResult());
  tiled->setAttrs(getOperation()->getAttrs());
  return TilingResult{
      {tiled}, SmallVector<Value>(tiled->getResults()), {lhs, outs}};
}

LogicalResult MatmulOp::getResultTilePosition(
    OpBuilder &b, unsigned resultNumber, ArrayRef<OpFoldResult> offsets,
    ArrayRef<OpFoldResult> sizes, SmallVector<OpFoldResult> &resultOffsets,
    SmallVector<OpFoldResult> &resultSizes) {
  if (resultNumber != 0 || offsets.size() != 3 || sizes.size() != 3)
    return failure();
  resultOffsets = {offsets[0], offsets[1]};
  resultSizes = {sizes[0], sizes[1]};
  return success();
}

LogicalResult MatmulOp::getIterationDomainTileFromResultTile(
    OpBuilder &b, unsigned resultNumber, ArrayRef<OpFoldResult> offsets,
    ArrayRef<OpFoldResult> sizes, SmallVectorImpl<OpFoldResult> &iterOffsets,
    SmallVectorImpl<OpFoldResult> &iterSizes) {
  if (resultNumber != 0 || offsets.size() != 2 || sizes.size() != 2 ||
      !hasPureTensorSemantics())
    return failure();
  iterOffsets.assign({offsets[0], offsets[1], b.getIndexAttr(0)});
  iterSizes.assign(
      {sizes[0], sizes[1], tensor::getMixedSize(b, getLoc(), getLhs(), 1)});
  return success();
}

FailureOr<TilingResult>
MatmulOp::generateResultTileValue(OpBuilder &b, unsigned resultNumber,
                                  ArrayRef<OpFoldResult> offsets,
                                  ArrayRef<OpFoldResult> sizes) {
  SmallVector<OpFoldResult> iterOffsets, iterSizes;
  if (failed(getIterationDomainTileFromResultTile(
          b, resultNumber, offsets, sizes, iterOffsets, iterSizes)))
    return failure();
  return getTiledImplementation(b, iterOffsets, iterSizes);
}

LogicalResult MicroHMXSetupAccReadF16Op::verify() {
  return verifyHmxBlockMemref(getOperation(), getHmxBlock());
}

LogicalResult MicroHMXCopySubmatrixToF16Op::verify() {
  Operation *op = getOperation();
  if (failed(verifyHmxBlockMemref(op, getHmxBlock())))
    return failure();

  return verifyNonNegative(op, getOutOffset(), "out_offset", getTileRow(),
                           "tile_row", getTileCol(), "tile_col", getInputRows(),
                           "input_rows", getInputCols(), "input_cols");
}

LogicalResult MicroHMXRmToAhF16Op::verify() {
  Operation *op = getOperation();
  if (failed(verifyHmxBlockMemref(op, getHmxBlock())))
    return failure();

  return verifyNonNegative(op, getActivationOutOffset(),
                           "activation_out_offset", getFlatInOffset(),
                           "flat_in_offset");
}

LogicalResult MicroHMXRmToAhF16HvxOp::verify() {
  Operation *op = getOperation();
  if (failed(verifyHmxBlockMemref(op, getHmxBlock())))
    return failure();
  auto srcType = dyn_cast<MemRefType>(getSrc().getType());
  if (!srcType || srcType.getRank() != 2 || !srcType.getElementType().isF16())
    return op->emitOpError("src must be a rank-2 f16 memref");
  SmallVector<int64_t> srcStrides;
  int64_t srcOffset;
  if (failed(srcType.getStridesAndOffset(srcStrides, srcOffset)) ||
      srcStrides[1] != 1)
    return op->emitOpError("src must have contiguous columns");

  int64_t srcRows = srcType.getShape()[0];
  int64_t srcCols = srcType.getShape()[1];
  if ((!ShapedType::isDynamic(srcRows) && srcRows % 32 != 0) ||
      (!ShapedType::isDynamic(srcCols) && srcCols % 32 != 0))
    return op->emitOpError("static source dimensions must be multiples of 32");

  if (auto tileCount = getConstantIntValue(getTileCount()))
    if (*tileCount < 1)
      return op->emitOpError("tile_count must be positive");

  return verifyNonNegative(op, getOutOffset(), "out_offset", getTileRow(),
                           "tile_row", getTileCol(), "tile_col", getTileCount(),
                           "tile_count", getInputRows(), "input_rows",
                           getInputCols(), "input_cols");
}

LogicalResult MicroHMXRmToWhF16Op::verify() {
  Operation *op = getOperation();
  if (failed(verifyHmxBlockMemref(op, getHmxBlock())))
    return failure();

  return verifyNonNegative(op, getWeightOffset(), "weight_offset", getTileRow(),
                           "tile_row", getTileCol(), "tile_col", getWtCols(),
                           "wt_cols");
}

LogicalResult MicroHMXMmF16Op::verify() {
  Operation *op = getOperation();
  if (failed(verifyHmxBlockMemref(op, getHmxBlock())))
    return failure();

  return verifyNonNegative(op, getActivationOffset(), "activation_offset",
                           getWeightOffset(), "weight_offset");
}

LogicalResult MicroHMXAccReadF16Op::verify() {
  Operation *op = getOperation();
  if (failed(verifyHmxBlockMemref(op, getHmxBlock())))
    return failure();

  return verifyNonNegative(op, getOutOffset(), "out_offset");
}

LogicalResult MicroHMXAhToRmF16Op::verify() {
  Operation *op = getOperation();
  if (failed(verifyHmxBlockMemref(op, getHmxBlock())))
    return failure();

  return verifyNonNegative(op, getFlatOutOffset(), "flat_out_offset",
                           getActivationInOffset(), "activation_in_offset");
}

LogicalResult MicroHMXCopyF16ToF32SubmatrixOp::verify() {
  Operation *op = getOperation();
  if (failed(verifyHmxBlockMemref(op, getHmxBlock())))
    return failure();

  return verifyNonNegative(op, getInOffset(), "in_offset", getTileRow(),
                           "tile_row", getTileCol(), "tile_col",
                           getOutputRows(), "output_rows", getOutputCols(),
                           "output_cols");
}

LogicalResult MicroHMXCroutonF16ToF32SubmatrixHvxOp::verify() {
  Operation *op = getOperation();
  auto srcType = dyn_cast<MemRefType>(getSrc().getType());
  if (!srcType || srcType.getRank() != 1 ||
      !srcType.getElementType().isInteger(8))
    return op->emitOpError("src must be a rank-1 i8 memref");

  auto dstType = dyn_cast<MemRefType>(getDst().getType());
  if (!dstType || dstType.getRank() != 2 || !dstType.getElementType().isF32())
    return op->emitOpError("dst must be a rank-2 f32 memref");

  return verifyNonNegative(op, getInOffset(), "in_offset", getTileRow(),
                           "tile_row", getTileCol(), "tile_col",
                           getOutputRows(), "output_rows", getOutputCols(),
                           "output_cols");
}

LogicalResult MicroHMXCopyF16ToF16SubmatrixHvxOp::verify() {
  Operation *op = getOperation();
  if (failed(verifyHmxBlockMemref(op, getHmxBlock())))
    return failure();
  auto dstType = dyn_cast<MemRefType>(getDst().getType());
  if (!dstType || dstType.getRank() != 2 || !dstType.getElementType().isF16())
    return op->emitOpError("dst must be a rank-2 f16 memref");

  return verifyNonNegative(op, getInOffset(), "in_offset", getTileRow(),
                           "tile_row", getTileCol(), "tile_col",
                           getOutputRows(), "output_rows", getOutputCols(),
                           "output_cols");
}

LogicalResult MicroHMXCopySubmatrixTo8bActivationOp::verify() {
  Operation *op = getOperation();
  if (failed(verifyHmxBlockMemref(op, getHmxBlock())))
    return failure();

  return verifyNonNegative(op, getOutOffset(), "out_offset", getTileRow(),
                           "tile_row", getTileCol(), "tile_col", getInputRows(),
                           "input_rows", getInputCols(), "input_cols");
}

LogicalResult MicroHMXCopyActivationKWindowHvxOp::verify() {
  Operation *op = getOperation();
  if (failed(verifyHmxBlockMemref(op, getHmxBlock())))
    return failure();

  auto srcType = dyn_cast<MemRefType>(getSrc().getType());
  if (!srcType || srcType.getRank() != 2 ||
      !srcType.getElementType().isInteger(8))
    return op->emitOpError("src must be a rank-2 i8 memref");
  if (!srcType.getLayout().isIdentity())
    return op->emitOpError("src must have an identity row-major layout");
  if (failed(verifyNonNegative(op, getOutOffset(), "out_offset", getTileRow(),
                               "tile_row", getKTileStart(), "k_tile_start",
                               getKTileCount(), "k_tile_count", getInputCols(),
                               "input_cols")))
    return failure();

  SmallVector<int64_t> srcStrides;
  int64_t srcOffset;
  if (failed(srcType.getStridesAndOffset(srcStrides, srcOffset)) ||
      srcStrides[1] != 1)
    return op->emitOpError("src must have contiguous columns");

  int64_t rowStride = srcStrides[0];
  int64_t mDim = srcType.getShape()[0];
  int64_t kDim = srcType.getShape()[1];
  if (ShapedType::isDynamic(mDim))
    return op->emitOpError("M dimension must be static");
  if (mDim % 64 != 0)
    return op->emitOpError("static M dimension must be a multiple of 64");
  if (!ShapedType::isDynamic(kDim) && !ShapedType::isDynamic(rowStride) &&
      rowStride != kDim)
    return op->emitOpError("src must be row-major contiguous");
  if (!ShapedType::isDynamic(kDim) && kDim % 32 != 0)
    return op->emitOpError("static K dimension must be a multiple of 32");

  auto kStart = getConstantIntValue(getKTileStart());
  auto kCount = getConstantIntValue(getKTileCount());
  auto rowTile = getConstantIntValue(getTileRow());
  if (rowTile && !ShapedType::isDynamic(mDim) && *rowTile >= mDim / 64)
    return op->emitOpError("M tile index exceeds src bounds");
  if (kCount && *kCount == 0)
    return op->emitOpError("k_tile_count must be positive");
  if (kStart && kCount && !ShapedType::isDynamic(kDim) &&
      (*kStart > kDim / 32 || *kCount > kDim / 32 - *kStart))
    return op->emitOpError("K tile window exceeds src bounds");

  return success();
}

LogicalResult MicroHMXRmToWhI8Op::verify() {
  Operation *op = getOperation();
  if (failed(verifyHmxBlockMemref(op, getHmxBlock())))
    return failure();

  return verifyNonNegative(op, getWeightOffset(), "weight_offset", getTileRow(),
                           "tile_row", getTileCol(), "tile_col", getWtCols(),
                           "wt_cols");
}

LogicalResult MicroHMXRmToWhI8WindowHvxOp::verify() {
  Operation *op = getOperation();
  if (failed(verifyHmxBlockMemref(op, getHmxBlock())))
    return failure();

  auto srcType = dyn_cast<MemRefType>(getSrc().getType());
  if (!srcType || srcType.getRank() != 2 ||
      !srcType.getElementType().isInteger(8))
    return op->emitOpError("src must be a rank-2 i8 memref");

  SmallVector<int64_t> srcStrides;
  int64_t srcOffset;
  if (failed(srcType.getStridesAndOffset(srcStrides, srcOffset)) ||
      srcStrides[1] != 1)
    return op->emitOpError("src must have contiguous columns");

  int64_t kDim = srcType.getShape()[0];
  int64_t nDim = srcType.getShape()[1];
  if ((!ShapedType::isDynamic(kDim) && kDim % 32 != 0) ||
      (!ShapedType::isDynamic(nDim) && nDim % 32 != 0))
    return op->emitOpError("static source dimensions must be multiples of 32");

  auto kStart = getConstantIntValue(getKTileStart());
  auto nStart = getConstantIntValue(getNTileStart());
  auto kCount = getConstantIntValue(getKTileCount());
  auto nCount = getConstantIntValue(getNTileCount());
  if (kCount)
    if (*kCount <= 0)
      return op->emitOpError("k_tile_count must be positive");
  if (nCount)
    if (*nCount <= 0)
      return op->emitOpError("n_tile_count must be positive");

  if (kStart && kCount && !ShapedType::isDynamic(kDim) &&
      (*kStart > kDim / 32 || *kCount > kDim / 32 - *kStart))
    return op->emitOpError("K tile window exceeds src bounds");
  if (nStart && nCount && !ShapedType::isDynamic(nDim) &&
      (*nStart > nDim / 32 || *nCount > nDim / 32 - *nStart))
    return op->emitOpError("N tile window exceeds src bounds");

  return verifyNonNegative(op, getWeightOffset(), "weight_offset",
                           getKTileStart(), "k_tile_start", getNTileStart(),
                           "n_tile_start", getKTileCount(), "k_tile_count",
                           getNTileCount(), "n_tile_count");
}

LogicalResult MicroHMXCopy32bToSubmatrixOp::verify() {
  Operation *op = getOperation();
  if (failed(verifyHmxBlockMemref(op, getHmxBlock())))
    return failure();

  return verifyNonNegative(op, getInOffset(), "in_offset", getTileRow(),
                           "tile_row", getTileCol(), "tile_col",
                           getOutputRows(), "output_rows", getOutputCols(),
                           "output_cols");
}

LogicalResult MicroHMXCopy32bPanelToSubmatrixOp::verify() {
  Operation *op = getOperation();
  if (failed(verifyHmxBlockMemref(op, getHmxBlock())))
    return failure();

  return verifyNonNegative(op, getInOffset(), "in_offset", getTileRow(),
                           "tile_row", getTileCol(), "tile_col", getNumNTiles(),
                           "num_n_tiles", getOutputRows(), "output_rows",
                           getOutputCols(), "output_cols");
}

LogicalResult MicroHMXDispatchOp::verify() {
  // Keep the accepted set closed: the daemon maps this string onto an
  // HMXMicroJobKind, and an unrecognised value would silently fall back to the
  // f16 runtime functions and corrupt results rather than fail.
  StringRef kind = getJobKind();
  if (kind != "f16" && kind != "u8i8")
    return emitOpError("job_kind must be \"f16\" or \"u8i8\"; got \"")
           << kind << "\"";
  return success();
}
