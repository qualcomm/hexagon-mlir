//===-- MatmulToHexKLPass.cpp - linalg.matmul to hexkl ops --------===//
//
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause.
// For more license information:
//   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
//
//===----------------------------------------------------------------------===//
//
// Converts linalg.matmul with FP16 inputs to hexkl.matmul.
//
// Macro mode: Uses hexkl_macro_* API (f16 output only, upcast to f32 if needed)
//             Requires constant weights (preprocessed at compile-time)
// Micro mode: Uses hexkl_micro_* API (more flexible I/O dtype, memory
// allocation)
//
//
//===----------------------------------------------------------------------===//

#include "hexagon/Dialect/HexKL/IR/HexKLDialect.h"
#include "hexagon/Transforms/BatchMatmulToSCF.h"
#include "hexagon/Transforms/LinalgUtils.h"
#include "hexagon/Transforms/Transforms.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "matmul-to-hexkl"

using namespace mlir;
using namespace hexagon;

namespace mlir {
namespace hexagon {
#define GEN_PASS_DEF_MATMULTOHEXKL
#include "hexagon/Transforms/Passes.h.inc"
} // namespace hexagon
} // namespace mlir

namespace {

static bool isI32Fill(Value value, int64_t expected);

static bool isAddReduction(linalg::ReduceOp reduce, int64_t columns) {
  if (reduce.getInputs().size() != 1 || reduce.getInits().size() != 1)
    return false;

  auto inputType = dyn_cast<RankedTensorType>(reduce.getInputs()[0].getType());
  auto resultType = dyn_cast<RankedTensorType>(reduce.getResult(0).getType());
  if (!inputType || !resultType || inputType.getRank() != 2 ||
      resultType.getRank() != 1 || resultType.getShape()[0] != columns ||
      !resultType.getElementType().isInteger(32))
    return false;

  auto dimensions = reduce.getDimensions();
  if (dimensions.size() != 1 || dimensions[0] != 0)
    return false;

  // The correction assumes a plain column sum, not a sum with a bias.
  if (!isI32Fill(reduce.getInits()[0], 0))
    return false;

  Block &body = reduce.getRegion().front();
  auto yield = dyn_cast<linalg::YieldOp>(body.getTerminator());
  if (!yield || yield.getNumOperands() != 1 || body.getNumArguments() != 2)
    return false;

  auto add = yield.getOperand(0).getDefiningOp<arith::AddIOp>();
  if (!add)
    return false;

  return (add.getLhs() == body.getArgument(0) &&
          add.getRhs() == body.getArgument(1)) ||
         (add.getLhs() == body.getArgument(1) &&
          add.getRhs() == body.getArgument(0));
}

static bool isElementwiseRank2Generic(linalg::GenericOp generic,
                                      unsigned numInputs) {
  if (generic.getDpsInputOperands().size() != numInputs ||
      generic.getDpsInits().size() != 1 || generic.getNumLoops() != 2)
    return false;

  auto maps = generic.getIndexingMapsArray();
  if (maps.size() != numInputs + 1 ||
      !llvm::all_of(maps, [](AffineMap map) { return map.isIdentity(); }))
    return false;

  auto iterators = generic.getIteratorTypesArray();
  return iterators.size() == 2 &&
         llvm::all_of(iterators, [](utils::IteratorType iterator) {
           return iterator == utils::IteratorType::parallel;
         });
}

static bool isI32Fill(Value value, int64_t expected) {
  auto fill = value.getDefiningOp<linalg::FillOp>();
  if (!fill || fill.getInputs().size() != 1)
    return false;

  auto constant = fill.getInputs()[0].getDefiningOp<arith::ConstantOp>();
  if (!constant)
    return false;

  auto integer = dyn_cast<IntegerAttr>(constant.getValue());
  return integer && integer.getType().isInteger(32) &&
         integer.getInt() == expected;
}

// Return true if `value` is an i32 tensor created by linalg.fill.
static bool isI32TensorFill(Value value) {
  auto fill = value.getDefiningOp<linalg::FillOp>();
  if (!fill || fill.getInputs().size() != 1)
    return false;
  return fill.getInputs()[0].getType().isInteger(32);
}

// Match a rank-1 input broadcast into a rank-2 tensor:
//
//   source[m]  --broadcast across columns n-->  value[m,n]  (dimension 0)
//   source[n]  --broadcast across rows m----->  value[m,n]  (dimension 1)
//
// `value` is the rank-2 broadcast result. `sourceDimension` selects the value
// axis read from the rank-1 source (0 for rows, 1 for columns). On success,
// `source` is populated with that original rank-1 input.
// Example: sumK[n] broadcast across rows gives sumKBroadcast[m,n]; passing
// sourceDimension 1 returns sumK in `source`.
static bool getRank1BroadcastSource(Value value, unsigned sourceDimension,
                                    Value &source) {
  auto broadcast = value.getDefiningOp<linalg::GenericOp>();
  if (!broadcast || broadcast.getDpsInputOperands().size() != 1 ||
      broadcast.getDpsInits().size() != 1 || broadcast.getNumLoops() != 2)
    return false;
  auto maps = broadcast.getIndexingMapsArray();
  if (maps.size() != 2 || !maps[0].isProjectedPermutation() ||
      !maps[1].isIdentity() || maps[0].getNumResults() != 1 ||
      maps[0].getResult(0) !=
          getAffineDimExpr(sourceDimension, broadcast.getContext()))
    return false;
  Block &body = broadcast.getRegion().front();
  auto yield = dyn_cast<linalg::YieldOp>(body.getTerminator());
  if (!yield || body.getNumArguments() != 2 ||
      yield.getOperand(0) != body.getArgument(0))
    return false;

  source = broadcast.getDpsInputOperand(0)->get();
  return true;
}

// Recover the unsigned 8-bit activation code before tl.dot's signed
// representation:
//
//   centered_i8 = trunc_i8(activation_i32 - 128)
//
// Return the recovered activation_i32. emitUnsignedCodeNarrow later
// truncates it to i8 storage; HMX interprets those same bits as the u8
// left-hand operand.
static bool getUnsignedCodeBeforeCentering(Value centeredI8,
                                           Value &activationI32) {
  auto narrow = centeredI8.getDefiningOp<linalg::GenericOp>();
  if (!narrow || !isElementwiseRank2Generic(narrow, 1))
    return false;

  auto centeredI8Type = dyn_cast<RankedTensorType>(centeredI8.getType());
  Value centeredI32 = narrow.getDpsInputOperand(0)->get();
  auto centeredI32Type = dyn_cast<RankedTensorType>(centeredI32.getType());
  if (!centeredI8Type || !centeredI32Type ||
      !centeredI8Type.getElementType().isInteger(8) ||
      !centeredI32Type.getElementType().isInteger(32) ||
      centeredI8Type.getShape() != centeredI32Type.getShape())
    return false;

  Block &narrowBody = narrow.getRegion().front();
  auto narrowYield = dyn_cast<linalg::YieldOp>(narrowBody.getTerminator());
  if (!narrowYield || narrowBody.getNumArguments() != 2)
    return false;
  auto trunc = narrowYield.getOperand(0).getDefiningOp<arith::TruncIOp>();
  if (!trunc || trunc.getIn() != narrowBody.getArgument(0))
    return false;

  auto center = centeredI32.getDefiningOp<linalg::GenericOp>();
  if (!center || !isElementwiseRank2Generic(center, 2))
    return false;
  Block &centerBody = center.getRegion().front();
  auto centerYield = dyn_cast<linalg::YieldOp>(centerBody.getTerminator());
  if (!centerYield || centerBody.getNumArguments() != 3)
    return false;
  auto subtract = centerYield.getOperand(0).getDefiningOp<arith::SubIOp>();
  if (!subtract || subtract.getLhs() != centerBody.getArgument(0) ||
      subtract.getRhs() != centerBody.getArgument(1) ||
      !isI32Fill(center.getDpsInputOperand(1)->get(), 128))
    return false;

  Value activationBeforeCentering = center.getDpsInputOperand(0)->get();
  if (activationBeforeCentering.getType() != centeredI32.getType())
    return false;

  activationI32 = activationBeforeCentering;
  return true;
}

// Narrow the unsigned activation held in i32 to the byte HMX consumes:
//   activation_byte = trunc_i8(activation_i32)
static Value emitUnsignedCodeNarrow(PatternRewriter &rewriter, Location loc,
                                    Value activationI32) {
  auto inputType = cast<RankedTensorType>(activationI32.getType());
  auto resultType =
      RankedTensorType::get(inputType.getShape(), rewriter.getI8Type());
  Value init = tensor::EmptyOp::create(rewriter, loc, resultType.getShape(),
                                       resultType.getElementType());
  AffineMap id = rewriter.getMultiDimIdentityMap(2);
  SmallVector<utils::IteratorType> iters(2, utils::IteratorType::parallel);
  auto narrow = linalg::GenericOp::create(
      rewriter, loc, resultType, ValueRange{activationI32}, ValueRange{init},
      SmallVector<AffineMap>{id, id}, iters,
      [&](OpBuilder &b, Location bodyLoc, ValueRange args) {
        Value narrowed =
            arith::TruncIOp::create(b, bodyLoc, b.getI8Type(), args[0]);
        linalg::YieldOp::create(b, bodyLoc, narrowed);
      });
  return narrow.getResult(0);
}

// Match an elementwise add and return its correction operand.
//
//   dot(act_u8 - 128, weight_centered) + correction
//   \_______________________/   \________/
//         expectedOperand       otherOperand (returned)
//   correction = (128 - act_zero) * sum(weight), or 128 * sum(weight).
//
// The preferred rewrite emits
// HMX_u8i8(act_u8, weight_centered) - act_zero * sum(weight).
static bool isElementwiseAdd(Value value, Value expectedOperand,
                             Value &otherOperand) {
  auto addGeneric = value.getDefiningOp<linalg::GenericOp>();
  if (!addGeneric || !isElementwiseRank2Generic(addGeneric, 2))
    return false;
  Block &addBody = addGeneric.getRegion().front();
  auto addYield = dyn_cast<linalg::YieldOp>(addBody.getTerminator());
  if (!addYield || addBody.getNumArguments() != 3)
    return false;
  auto add = addYield.getOperand(0).getDefiningOp<arith::AddIOp>();
  if (!add)
    return false;

  // The expected operand can be either add input; 1 - inputIndex selects the
  // other input, which is the correction tensor.
  for (unsigned inputIndex = 0; inputIndex != 2; ++inputIndex) {
    if (addGeneric.getDpsInputOperand(inputIndex)->get() != expectedOperand)
      continue;
    Value argument = addBody.getArgument(inputIndex);
    Value otherArgument = addBody.getArgument(1 - inputIndex);
    if ((add.getLhs() == argument && add.getRhs() == otherArgument) ||
        (add.getRhs() == argument && add.getLhs() == otherArgument)) {
      otherOperand = addGeneric.getDpsInputOperand(1 - inputIndex)->get();
      return true;
    }
  }
  return false;
}

// Match the source correction and return its factor.
//
//   correction[m,n] = (128 - act_zero[m]) * sum(weight_centered[:,n])
//                      \________________/   \__________________/
//                           factor                  colsum[n]
//
// On success, `factor` receives the (128 - act_zero) tensor.
static bool getColumnSumMultiplier(Value correction, Value expectedColsum,
                                   Value &factor) {
  auto multiply = correction.getDefiningOp<linalg::GenericOp>();
  if (!multiply || !isElementwiseRank2Generic(multiply, 2))
    return false;
  Block &multiplyBody = multiply.getRegion().front();
  auto multiplyYield = dyn_cast<linalg::YieldOp>(multiplyBody.getTerminator());
  if (!multiplyYield || multiplyBody.getNumArguments() != 3)
    return false;
  auto mul = multiplyYield.getOperand(0).getDefiningOp<arith::MulIOp>();
  if (!mul)
    return false;

  // Find the broadcast(sum) input; with two inputs, 1 - inputIndex selects
  // the other multiply input, which is the factor.
  for (unsigned inputIndex = 0; inputIndex != 2; ++inputIndex) {
    Value columnSum;
    if (!getRank1BroadcastSource(multiply.getDpsInputOperand(inputIndex)->get(),
                                 1, columnSum) ||
        columnSum != expectedColsum)
      continue;

    Value sumArgument = multiplyBody.getArgument(inputIndex);
    Value factorArgument = multiplyBody.getArgument(1 - inputIndex);
    if ((mul.getLhs() == sumArgument && mul.getRhs() == factorArgument) ||
        (mul.getRhs() == sumArgument && mul.getLhs() == factorArgument)) {
      factor = multiply.getDpsInputOperand(1 - inputIndex)->get();
      return true;
    }
  }
  return false;
}

// Match factor = 128 - act_zero and return act_zero.
static bool getActivationZeroPointFromFactor(Value factor,
                                             Value &activationZero) {
  // Verify that the row factor is broadcast across every output column.
  Value rowFactor;
  if (!getRank1BroadcastSource(factor, 0, rowFactor))
    return false;

  // Verify that each row value is computed as `128 - act_zero`.
  auto rowSubtract = rowFactor.getDefiningOp<linalg::GenericOp>();
  if (!rowSubtract || rowSubtract.getDpsInputOperands().size() != 2 ||
      rowSubtract.getDpsInits().size() != 1 || rowSubtract.getNumLoops() != 1)
    return false;
  auto subtractMaps = rowSubtract.getIndexingMapsArray();
  if (subtractMaps.size() != 3 ||
      !llvm::all_of(subtractMaps,
                    [](AffineMap map) { return map.isIdentity(); }))
    return false;
  Block &subtractBody = rowSubtract.getRegion().front();
  auto subtractYield = dyn_cast<linalg::YieldOp>(subtractBody.getTerminator());
  if (!subtractYield || subtractBody.getNumArguments() != 3)
    return false;
  auto subtractOp = subtractYield.getOperand(0).getDefiningOp<arith::SubIOp>();
  if (!subtractOp)
    return false;

  // Confirm that the left input is the 128 constant, then return the RHS.
  if (!isI32Fill(rowSubtract.getDpsInputOperand(0)->get(), 128) ||
      subtractOp.getLhs() != subtractBody.getArgument(0) ||
      subtractOp.getRhs() != subtractBody.getArgument(1))
    return false;

  activationZero = rowSubtract.getDpsInputOperand(1)->get();
  return true;
}

// Match the artificial signed-representation correction for a zero activation
// zero point:
//
//   result[m,n] = dot(act_u8 - 128, weight_centered)[m,n] + correction[m,n]
//   correction[m,n] = broadcast(128 * sum(weight_centered[:,n]))
//
// [correction: the other operand of the post-matmul add;
//  expectedColsum: column sum of the weight operand]
//
// This function verifies that `correction` is exactly the broadcast of
// 128 * expectedColsum. Direct u8 HMX removes this complete artificial
// correction.
static bool isBroadcastOf128TimesColumnSum(Value correction,
                                           Value expectedColsum) {
  // The column value must be broadcast to every output row.
  Value scaled;
  if (!getRank1BroadcastSource(correction, 1, scaled))
    return false;

  // The per-column value must be exactly `128 * expectedColsum`.
  auto multiply = scaled.getDefiningOp<linalg::GenericOp>();
  if (!multiply || multiply.getDpsInputOperands().size() != 2 ||
      multiply.getDpsInits().size() != 1 || multiply.getNumLoops() != 1)
    return false;
  auto multiplyMaps = multiply.getIndexingMapsArray();
  if (multiplyMaps.size() != 3 ||
      !llvm::all_of(multiplyMaps,
                    [](AffineMap map) { return map.isIdentity(); }))
    return false;
  Block &multiplyBody = multiply.getRegion().front();
  auto multiplyYield = dyn_cast<linalg::YieldOp>(multiplyBody.getTerminator());
  if (!multiplyYield || multiplyBody.getNumArguments() != 3)
    return false;
  auto mul = multiplyYield.getOperand(0).getDefiningOp<arith::MulIOp>();
  if (!mul)
    return false;

  // The multiply is commutative, so the column sum can be either input.
  for (unsigned inputIndex = 0; inputIndex != 2; ++inputIndex) {
    if (multiply.getDpsInputOperand(inputIndex)->get() != expectedColsum)
      continue;
    if (!isI32Fill(multiply.getDpsInputOperand(1 - inputIndex)->get(), 128))
      continue;
    Value colsumArgument = multiplyBody.getArgument(inputIndex);
    Value constantArgument = multiplyBody.getArgument(1 - inputIndex);
    if ((mul.getLhs() == colsumArgument && mul.getRhs() == constantArgument) ||
        (mul.getRhs() == colsumArgument && mul.getLhs() == constantArgument))
      return true;
  }
  return false;
}

static bool isExactCenteredI8Producer(Value narrow, Value &wide) {
  auto narrowGeneric = narrow.getDefiningOp<linalg::GenericOp>();
  if (!narrowGeneric || !isElementwiseRank2Generic(narrowGeneric, 1))
    return false;

  auto narrowType = dyn_cast<RankedTensorType>(narrow.getType());
  auto wideType = dyn_cast<RankedTensorType>(
      narrowGeneric.getDpsInputOperand(0)->get().getType());
  if (!narrowType || !wideType || narrowType.getRank() != 2 ||
      wideType.getRank() != 2 || !narrowType.getElementType().isInteger(8) ||
      !wideType.getElementType().isInteger(32) ||
      narrowType.getShape() != wideType.getShape())
    return false;

  Block &narrowBody = narrowGeneric.getRegion().front();
  auto narrowYield = dyn_cast<linalg::YieldOp>(narrowBody.getTerminator());
  if (!narrowYield || narrowYield.getNumOperands() != 1 ||
      narrowBody.getNumArguments() != 2)
    return false;
  auto trunc = narrowYield.getOperand(0).getDefiningOp<arith::TruncIOp>();
  if (!trunc || trunc.getIn() != narrowBody.getArgument(0))
    return false;

  wide = narrowGeneric.getDpsInputOperand(0)->get();
  auto centerGeneric = wide.getDefiningOp<linalg::GenericOp>();
  if (!centerGeneric || !isElementwiseRank2Generic(centerGeneric, 2))
    return false;

  Block &centerBody = centerGeneric.getRegion().front();
  auto centerYield = dyn_cast<linalg::YieldOp>(centerBody.getTerminator());
  if (!centerYield || centerYield.getNumOperands() != 1 ||
      centerBody.getNumArguments() != 3)
    return false;
  auto subtract = centerYield.getOperand(0).getDefiningOp<arith::SubIOp>();
  if (!subtract || subtract.getLhs() != centerBody.getArgument(0) ||
      subtract.getRhs() != centerBody.getArgument(1))
    return false;

  Value unsignedInput = centerGeneric.getDpsInputOperand(0)->get();
  auto unsignedGeneric = unsignedInput.getDefiningOp<linalg::GenericOp>();
  if (!unsignedGeneric || !isElementwiseRank2Generic(unsignedGeneric, 1))
    return false;

  Block &unsignedBody = unsignedGeneric.getRegion().front();
  auto unsignedYield = dyn_cast<linalg::YieldOp>(unsignedBody.getTerminator());
  if (!unsignedYield || unsignedYield.getNumOperands() != 1 ||
      unsignedBody.getNumArguments() != 2)
    return false;
  auto extui = unsignedYield.getOperand(0).getDefiningOp<arith::ExtUIOp>();
  if (!extui || extui.getIn() != unsignedBody.getArgument(0) ||
      !extui.getIn().getType().isInteger(8))
    return false;

  // Weight zero points can be runtime i32 values, not just the constant 128.
  return isI32TensorFill(centerGeneric.getDpsInputOperand(1)->get());
}

static Value findExistingColumnSum(Value weight, Operation *matmul) {
  auto weightType = dyn_cast<RankedTensorType>(weight.getType());
  if (!weightType || weightType.getRank() != 2)
    return {};

  int64_t columns = weightType.getShape()[1];
  auto findReduction = [&](Value input) -> Value {
    for (Operation *user : input.getUsers()) {
      auto reduce = dyn_cast<linalg::ReduceOp>(user);
      if (reduce && reduce.getInputs()[0] == input &&
          reduce->getBlock() == matmul->getBlock() &&
          reduce->isBeforeInBlock(matmul) && isAddReduction(reduce, columns))
        return reduce.getResult(0);
    }
    return {};
  };

  if (Value result = findReduction(weight))
    return result;

  Value wide;
  if (isExactCenteredI8Producer(weight, wide))
    return findReduction(wide);

  return {};
}

// HMX mm_u8i8 uses unsigned activations and signed weights. Convert signed i8
// dot exactly as mm_u8i8(A ^ 0x80, B) - 128 * colsum(B). The XOR bias cancels
// an existing producer-side shift; K-edge weight padding must be zero.
struct U8I8Emitter {
  PatternRewriter &rewriter;
  Location loc;

  // %biased = xori(%src, 0x80), elementwise over a rank-2 i8 tensor.
  Value emitBias(TypedValue<RankedTensorType> src) const {
    auto srcType = src.getType();
    Value init = tensor::EmptyOp::create(rewriter, loc, srcType.getShape(),
                                         srcType.getElementType());
    AffineMap id = rewriter.getMultiDimIdentityMap(2);
    SmallVector<utils::IteratorType> iters(2, utils::IteratorType::parallel);
    auto op = linalg::GenericOp::create(
        rewriter, loc, srcType, ValueRange{src}, ValueRange{init},
        SmallVector<AffineMap>{id, id}, iters,
        [&](OpBuilder &b, Location loc, ValueRange args) {
          // 0x80 as i8 is -128; xor flips the sign bit, mapping the signed
          // range onto the unsigned one that mm_u8i8 expects.
          Value signBit = arith::ConstantOp::create(
              b, loc, b.getIntegerAttr(b.getI8Type(), -128));
          linalg::YieldOp::create(
              b, loc,
              arith::XOrIOp::create(b, loc, args[0], signBit).getResult());
        });
    return op.getResult(0);
  }

  // %colsum[n] = sum over k of sext(%weight[k][n]) : tensor<Nxi32>
  Value emitColSum(TypedValue<RankedTensorType> weight, Type i32Ty) const {
    int64_t n = weight.getType().getShape()[1];
    auto vecType = RankedTensorType::get({n}, i32Ty);
    Value zero = arith::ConstantOp::create(rewriter, loc,
                                           rewriter.getIntegerAttr(i32Ty, 0));
    Value empty =
        tensor::EmptyOp::create(rewriter, loc, vecType.getShape(), i32Ty);
    Value init = linalg::FillOp::create(rewriter, loc, ValueRange{zero},
                                        ValueRange{empty})
                     .getResult(0);

    // Iteration space (n, k): n parallel, k reduction.  Weight is indexed
    // [k][n], so its map is (d0, d1) -> (d1, d0).
    MLIRContext *ctx = rewriter.getContext();
    AffineExpr d0 = getAffineDimExpr(0, ctx), d1 = getAffineDimExpr(1, ctx);
    SmallVector<AffineMap> maps = {
        AffineMap::get(2, 0, {d1, d0}, ctx), // weight[k][n]
        AffineMap::get(2, 0, {d0}, ctx),     // colsum[n]
    };
    SmallVector<utils::IteratorType> iters = {utils::IteratorType::parallel,
                                              utils::IteratorType::reduction};
    auto op = linalg::GenericOp::create(
        rewriter, loc, vecType, ValueRange{weight}, ValueRange{init}, maps,
        iters, [&](OpBuilder &b, Location loc, ValueRange args) {
          // Widen before accumulating: K can be large enough that an i8 sum
          // wraps.
          Value wide = arith::ExtSIOp::create(b, loc, i32Ty, args[0]);
          linalg::YieldOp::create(
              b, loc, arith::AddIOp::create(b, loc, args[1], wide).getResult());
        });
    return op.getResult(0);
  }

  // %out[m,n] = %raw[m,n] - 128 * %colsum[n]
  Value emitCorrection(Value raw, Value colsum,
                       RankedTensorType outType) const {
    Value init = tensor::EmptyOp::create(rewriter, loc, outType.getShape(),
                                         outType.getElementType());
    MLIRContext *ctx = rewriter.getContext();
    AffineExpr d0 = getAffineDimExpr(0, ctx), d1 = getAffineDimExpr(1, ctx);
    SmallVector<AffineMap> maps = {
        AffineMap::get(2, 0, {d0, d1}, ctx), // raw[m][n]
        AffineMap::get(2, 0, {d1}, ctx),     // colsum[n] broadcast over m
        AffineMap::get(2, 0, {d0, d1}, ctx), // out[m][n]
    };
    SmallVector<utils::IteratorType> iters(2, utils::IteratorType::parallel);
    auto op = linalg::GenericOp::create(
        rewriter, loc, outType, ValueRange{raw, colsum}, ValueRange{init}, maps,
        iters, [&](OpBuilder &b, Location loc, ValueRange args) {
          Value c128 = arith::ConstantOp::create(
              b, loc, b.getIntegerAttr(outType.getElementType(), 128));
          Value scaled = arith::MulIOp::create(b, loc, args[1], c128);
          linalg::YieldOp::create(
              b, loc,
              arith::SubIOp::create(b, loc, args[0], scaled).getResult());
        });
    return op.getResult(0);
  }

  // Emit the remaining activation zero-point correction after direct u8 HMX:
  //
  //   raw - act_zero[m] * colsum[n]
  //
  // The recovered act_zero is rank-1 over M and colsum is rank-1 over N. HexKL
  // has no bias operand today, so this fused generic is its bias-equivalent
  // path without retaining any 128 signedness arithmetic.
  Value emitActivationZeroPointCorrection(Value raw, Value activationZero,
                                          Value colsum,
                                          RankedTensorType outType) const {
    Value init = tensor::EmptyOp::create(rewriter, loc, outType.getShape(),
                                         outType.getElementType());
    MLIRContext *ctx = rewriter.getContext();
    AffineExpr d0 = getAffineDimExpr(0, ctx), d1 = getAffineDimExpr(1, ctx);
    SmallVector<AffineMap> maps = {
        AffineMap::get(2, 0, {d0, d1}, ctx), // raw[m][n]
        AffineMap::get(2, 0, {d0}, ctx),     // act_zero[m]
        AffineMap::get(2, 0, {d1}, ctx),     // colsum[n]
        AffineMap::get(2, 0, {d0, d1}, ctx), // out[m][n]
    };
    SmallVector<utils::IteratorType> iters(2, utils::IteratorType::parallel);
    auto op = linalg::GenericOp::create(
        rewriter, loc, outType, ValueRange{raw, activationZero, colsum},
        ValueRange{init}, maps, iters,
        [&](OpBuilder &b, Location bodyLoc, ValueRange args) {
          Value correction =
              arith::MulIOp::create(b, bodyLoc, args[1], args[2]);
          Value result = arith::SubIOp::create(b, bodyLoc, args[0], correction);
          linalg::YieldOp::create(b, bodyLoc, result);
        });
    return op.getResult(0);
  }
};

static bool isFullPackedReshape(Operation *op) {
  if (!isa<tensor::CollapseShapeOp, tensor::ExpandShapeOp>(op))
    return false;
  auto source = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
  auto result = dyn_cast<RankedTensorType>(op->getResult(0).getType());
  return source && result && source.hasStaticShape() &&
         result.hasStaticShape() &&
         source.getElementType() == result.getElementType() &&
         source.getNumElements() == result.getNumElements();
}

// WH bytes are opaque storage. Only identity casts and marked RHS consumers
// can use them; an ordinary tensor operation would read the wrong elements.
static bool hasOnlyPackedUses(Value value, StringAttr layout) {
  for (OpOperand &use : value.getUses()) {
    Operation *owner = use.getOwner();
    if (isa<tensor::CastOp, memref::CastOp, bufferization::ToTensorOp>(owner) ||
        isFullPackedReshape(owner)) {
      if (use.getOperandNumber() != 0 ||
          !hasOnlyPackedUses(owner->getResult(0), layout))
        return false;
      continue;
    }
    if (isa<linalg::MatmulOp, hexkl::MatmulOp>(owner) &&
        use.getOperandNumber() == 1 &&
        (owner->hasAttr("rhs_prepacked_wh") ||
         owner->hasAttr("rhs_prepacked_layout")) &&
        owner->getAttrOfType<StringAttr>("rhs_prepacked_layout") == layout)
      continue;
    return false;
  }
  return true;
}

struct MatmulToHexKL final : public OpRewritePattern<linalg::MatmulOp> {
  bool isMacroMode;

  MatmulToHexKL(MLIRContext *ctx, bool macroMode)
      : OpRewritePattern(ctx), isMacroMode(macroMode) {}

  bool isConstantWeight(Value weight) const {
    return weight.getDefiningOp<arith::ConstantOp>() != nullptr;
  }

  LogicalResult matchAndRewrite(linalg::MatmulOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();

    Value rawB = op.getDpsInputOperand(1)->get();
    StringAttr layout = op->getAttrOfType<StringAttr>("rhs_prepacked_layout");
    const bool packed = op->hasAttr("rhs_prepacked_wh") || bool(layout);
    Value storage = rawB;
    while (Operation *def = storage.getDefiningOp()) {
      if (!isa<tensor::CastOp, memref::CastOp, bufferization::ToTensorOp>(def))
        break;
      storage = def->getOperand(0);
    }
    if (packed && !hasOnlyPackedUses(storage, layout))
      return rewriter.notifyMatchFailure(
          op, "packed WH storage has an unmarked or unsupported consumer");
    if (packed && isMacroMode)
      return rewriter.notifyMatchFailure(op,
                                         "prepacked WH requires Micro mode");
    if (packed && op.getIndexingMapsArray() !=
                      linalg::MatmulOp::getDefaultIndexingMaps(op.getContext()))
      return rewriter.notifyMatchFailure(
          op, "packed WH requires canonical RHS indexing");

    // Packed i8 is storage for an FP16 HMX operand, not native integer HMX.
    // Do not relax FP32 activations here: that remains a separate opt-in pass.
    if (packed && isa<RankedTensorType>(rawB.getType()) &&
        cast<RankedTensorType>(rawB.getType()).getElementType().isInteger(8)) {
      Value rawA = op.getDpsInputOperand(0)->get();
      Value rawC = op.getDpsInitOperand(0)->get();
      auto a = dyn_cast<RankedTensorType>(rawA.getType());
      auto b = cast<RankedTensorType>(rawB.getType());
      auto c = dyn_cast<RankedTensorType>(rawC.getType());
      // Linalg verifies logical shape agreement; HexKL verifies WH tile bounds.
      if (!a || !c || !a.hasStaticShape() || !b.hasStaticShape() ||
          !c.hasStaticShape() || !a.getElementType().isF16() ||
          !c.getElementType().isF32() || !layout)
        return rewriter.notifyMatchFailure(op, "unsupported packed i8 matmul");
      Value output = tensor::EmptyOp::create(rewriter, loc, c.getShape(),
                                             c.getElementType());
      auto matmul =
          hexkl::MatmulOp::create(rewriter, loc, c, rawA, rawB, output);
      matmul->setAttr("rhs_prepacked_wh", rewriter.getUnitAttr());
      matmul->setAttr("rhs_prepacked_layout", layout);
      if (Attribute scale = op->getAttr("hexkl.activation_scale"))
        matmul->setAttr("hexkl.activation_scale", scale);
      rewriter.replaceOp(op, matmul->getResults());
      return success();
    }

    const auto rank = 2;
    // Macro mode has no u8i8 entry point (hexkl_macro_* is f16-only), so only
    // micro mode admits the (i8, i8) -> i32 contract.
    HMXMatmulKind kind = HMXMatmulKind::F16;
    auto check = isHMXTypeAndRankCompatible(op, rewriter, rank,
                                            /*allowU8I8=*/!isMacroMode, &kind);
    if (failed(check))
      return failure();

    auto [A, B, C] = *check;

    int64_t M = A.getType().getShape()[0];
    int64_t K = A.getType().getShape()[1];
    int64_t N = B.getType().getShape()[1];

    // The u8i8 weight-layout API processes complete K=32 blocks and has no
    // K-bound argument for zero-padding a tail tile.
    if (kind == HMXMatmulKind::U8I8 && (K <= 0 || K % 32 != 0)) {
      return rewriter.notifyMatchFailure(
          op, "u8i8 micro mode requires a positive static K multiple of 32");
    }

    // rm_to_wh_i8 has no N bound and reads full 32-column tiles.
    if (kind == HMXMatmulKind::U8I8 && (N <= 0 || N % 32 != 0)) {
      return rewriter.notifyMatchFailure(
          op, "u8i8 micro mode requires a positive static N multiple of 32");
    }

    if (isMacroMode) {
      // Macro mode requires constant weights
      if (!isConstantWeight(B)) {
        return rewriter.notifyMatchFailure(
            op, "macro mode requires constant weights (weight must be "
                "arith.constant)");
      }

      const int64_t MAX_N_ROW = 1600;
      const int64_t MAX_N_COL = 5120;
      const int64_t MAX_N_INNER = 76030;

      if (M > MAX_N_ROW) {
        return rewriter.notifyMatchFailure(
            op, "macro mode: M=" + std::to_string(M) + " exceeds max " +
                    std::to_string(MAX_N_ROW));
      }

      if (N > MAX_N_COL) {
        return rewriter.notifyMatchFailure(
            op, "macro mode: N=" + std::to_string(N) + " exceeds max " +
                    std::to_string(MAX_N_COL));
      }

      if (K > MAX_N_INNER) {
        return rewriter.notifyMatchFailure(
            op, "macro mode: K=" + std::to_string(K) + " exceeds max " +
                    std::to_string(MAX_N_INNER));
      }

      const int64_t BLOCK_SIZE = 32;

      if ((M % BLOCK_SIZE) != 0) {
        return rewriter.notifyMatchFailure(
            op, "macro mode: M=" + std::to_string(M) + " must be multiple of " +
                    std::to_string(BLOCK_SIZE));
      }

      if (N % BLOCK_SIZE != 0) {
        return rewriter.notifyMatchFailure(
            op, "macro mode: N=" + std::to_string(N) + " must be multiple of " +
                    std::to_string(BLOCK_SIZE));
      }

      if (K % BLOCK_SIZE != 0) {
        return rewriter.notifyMatchFailure(
            op, "macro mode: K=" + std::to_string(K) + " must be multiple of " +
                    std::to_string(BLOCK_SIZE));
      }
    }

    LLVM_DEBUG({
      llvm::dbgs() << "[" << DEBUG_TYPE
                   << "] Converting matmul to hexkl.matmul ("
                   << (isMacroMode ? "macro" : "micro") << " mode):\n";
      llvm::dbgs() << "  LHS: " << A.getType() << " (M=" << M << ", K=" << K
                   << ")\n";
      llvm::dbgs() << "  RHS: " << B.getType() << " (K=" << K << ", N=" << N
                   << ")\n";
      llvm::dbgs() << "  Output: " << C.getType() << " (M=" << M << ", N=" << N
                   << ")\n";
      if (isMacroMode) {
        llvm::dbgs() << "  Weight is constant: "
                     << (isConstantWeight(B) ? "yes" : "no") << "\n";
      }
    });

    auto cType = C.getType();
    if (isMacroMode) {
      auto f16Shape = cType.getShape();
      auto f16Type = RankedTensorType::get(f16Shape, rewriter.getF16Type());
      Value f16Output = tensor::EmptyOp::create(rewriter, loc, f16Shape,
                                                rewriter.getF16Type());

      auto hexklMatmul =
          hexkl::MatmulOp::create(rewriter, loc, f16Type, A, B, f16Output);

      Value result = hexklMatmul->getResult(0);

      if (cType.getElementType().isF32()) {
        Value f32Output = tensor::EmptyOp::create(rewriter, loc, f16Shape,
                                                  rewriter.getF32Type());

        AffineMap identityMap = rewriter.getMultiDimIdentityMap(2);
        SmallVector<AffineMap> indexingMaps = {identityMap, identityMap};
        SmallVector<utils::IteratorType> iteratorTypes = {
            utils::IteratorType::parallel, utils::IteratorType::parallel};

        auto castOp = linalg::GenericOp::create(
            rewriter, loc, cType, result, f32Output, indexingMaps,
            iteratorTypes, [&](OpBuilder &b, Location loc, ValueRange args) {
              Value f16Val = args[0];
              Value f32Val =
                  arith::ExtFOp::create(b, loc, rewriter.getF32Type(), f16Val);
              linalg::YieldOp::create(b, loc, f32Val);
            });

        result = castOp.getResult(0);
      }

      rewriter.replaceOp(op, result);

    } else if (kind == HMXMatmulKind::U8I8) {
      Type i32Ty = cType.getElementType();
      // Preferred quantized-dot lowering. Triton can present an unsigned
      // activation as trunc(act_u8 - 128): tl.dot needs signed i8 operands,
      // while HMX natively wants u8 x i8. If the matching post-dot correction
      // is present, lower directly from act_u8 and fold the two 128 terms into
      // the existing zero-point correction:
      //
      //   raw result: HMX(act_u8, weight)
      //   signed-representation correction: -128 * sum(weight)
      //   activation zero-point correction: (128 - act_zero) * sum(weight)
      //
      //   raw result - 128 * sum(weight)
      //              + (128 - act_zero) * sum(weight)
      //     = HMX(act_u8, weight) - act_zero * sum(weight)
      //
      // Matching the consumer is required: a linalg.matmul result denotes a
      // signed dot on its own, and replacing it with an unsigned HMX result
      // without rewriting that consumer would be incorrect.
      Value activationI32;
      Value existingColSum = findExistingColumnSum(B, op);
      bool recoveredUnsignedCode =
          getUnsignedCodeBeforeCentering(A, activationI32);
      bool hasSingleUser = op.getResult(0).hasOneUse();
      // Match activation-zero-point correction
      if (existingColSum && recoveredUnsignedCode && hasSingleUser) {
        Operation *user = *op.getResult(0).getUsers().begin();
        auto addGeneric = dyn_cast<linalg::GenericOp>(user);
        Value correction;
        Value factor;
        Value activationZero;
        if (addGeneric && isElementwiseAdd(addGeneric.getResult(0),
                                           op.getResult(0), correction)) {
          bool hasActivationZeroPoint =
              getColumnSumMultiplier(correction, existingColSum, factor) &&
              getActivationZeroPointFromFactor(factor, activationZero);
          bool hasZeroActivationCorrection =
              !hasActivationZeroPoint &&
              isBroadcastOf128TimesColumnSum(correction, existingColSum);
          if (hasActivationZeroPoint || hasZeroActivationCorrection) {
            U8I8Emitter emit{rewriter, loc};
            Value unsignedA =
                emitUnsignedCodeNarrow(rewriter, loc, activationI32);
            Value rawOut =
                tensor::EmptyOp::create(rewriter, loc, cType.getShape(), i32Ty);
            auto hexklMatmul = hexkl::MatmulOp::create(rewriter, loc, cType,
                                                       unsignedA, B, rawOut);
            Value result = hexklMatmul->getResult(0);
            if (hasActivationZeroPoint)
              result = emit.emitActivationZeroPointCorrection(
                  result, activationZero, existingColSum, cType);

            rewriter.replaceOp(op, hexklMatmul->getResult(0));
            rewriter.replaceOp(addGeneric, result);
            return success();
          }
        }
      }

      // Signed i8 x i8 -> i32 via HMX's unsigned-activation MAC. See
      // U8I8Emitter for the identity; the result is bit-exact.
      //
      // Note this reuses the f16 path's pre-existing assumption that
      // linalg.matmul's incoming C is dead (triton-shared emits a linalg.fill 0
      // into it): hexkl.matmul overwrites its destination rather than
      // accumulating, so a nonzero C would be dropped.
      U8I8Emitter emit{rewriter, loc};

      Value biasedA = emit.emitBias(A);
      Value colSum = findExistingColumnSum(B, op);
      if (!colSum)
        colSum = emit.emitColSum(B, i32Ty);

      Value rawOut =
          tensor::EmptyOp::create(rewriter, loc, cType.getShape(), i32Ty);
      auto hexklMatmul =
          hexkl::MatmulOp::create(rewriter, loc, cType, biasedA, B, rawOut);

      Value corrected =
          emit.emitCorrection(hexklMatmul->getResult(0), colSum, cType);
      rewriter.replaceOp(op, corrected);

    } else {
      Value outputOperand = tensor::EmptyOp::create(
          rewriter, loc, cType.getShape(), cType.getElementType());

      auto hexklMatmul =
          hexkl::MatmulOp::create(rewriter, loc, cType, A, B, outputOperand);
      if (packed) {
        hexklMatmul->setAttr("rhs_prepacked_wh", rewriter.getUnitAttr());
        if (layout)
          hexklMatmul->setAttr("rhs_prepacked_layout", layout);
      }
      // Per-site calibrated scale; overrides the name-keyed scale file.
      if (Attribute scale = op->getAttr("hexkl.activation_scale"))
        hexklMatmul->setAttr("hexkl.activation_scale", scale);

      rewriter.replaceOp(op, hexklMatmul->getResult(0));
    }

    return success();
  }
};

struct MatmulToHexKLPass
    : public hexagon::impl::MatmulToHexKLBase<MatmulToHexKLPass> {
  using hexagon::impl::MatmulToHexKLBase<MatmulToHexKLPass>::MatmulToHexKLBase;

  void getDependentDialects(DialectRegistry &registry) const override {
    registry
        .insert<hexkl::HexKLDialect, arith::ArithDialect, linalg::LinalgDialect,
                tensor::TensorDialect, scf::SCFDialect,
                bufferization::BufferizationDialect, memref::MemRefDialect>();
  }

  void runOnOperation() override {
    bool isMacroMode = (mode == "macro");

    if (mode != "macro" && mode != "micro") {
      emitError(getOperation()->getLoc(),
                "Invalid mode '" + mode + "'. Must be 'macro' or 'micro'");
      return signalPassFailure();
    }

    LLVM_DEBUG(llvm::dbgs()
               << "[" << DEBUG_TYPE << "] Running MatmulToHexKLPass (" << mode
               << " mode)\n");

    RewritePatternSet patterns(&getContext());
    patterns.add<MatmulToHexKL>(&getContext(), isMacroMode);
    if (!isMacroMode)
      patterns.add<LoopedHMXMatmul>(&getContext());

    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns)))) {
      LLVM_DEBUG(llvm::dbgs()
                 << "[" << DEBUG_TYPE << "] Pattern application failed\n");
      return signalPassFailure();
    }

    // A missed packed match must fail, not run a row-major generic on WH bytes.
    bool missedPacked = false;
    getOperation()->walk([&](linalg::MatmulOp op) {
      if (op->hasAttr("rhs_prepacked_wh") ||
          op->hasAttr("rhs_prepacked_layout")) {
        op.emitError("prepacked WH matmul did not lower to HexKL Micro; check "
                     "operand types, shapes, and mode");
        missedPacked = true;
      }
    });
    if (missedPacked)
      return signalPassFailure();

    LLVM_DEBUG(llvm::dbgs()
               << "[" << DEBUG_TYPE << "] MatmulToHexKLPass complete\n");
  }
};

} // namespace

namespace mlir {
namespace hexagon {

std::unique_ptr<InterfacePass<mlir::FunctionOpInterface>>
createMatmulToHexKLPass(const MatmulToHexKLOptions &options) {
  return std::make_unique<MatmulToHexKLPass>(options);
}

} // namespace hexagon
} // namespace mlir
