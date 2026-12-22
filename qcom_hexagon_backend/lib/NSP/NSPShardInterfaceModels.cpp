//===- NSPShardInterface.cpp - NSP Shard Interface Models -----------------===//
//
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause.
// For more license information:
//   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
//
//===----------------------------------------------------------------------===//
//
// Register shard::ShardingInterface external models for a focused set of
// "boundary / view / sink / structural" operations that appear in the NSP
// sharding + SPMD pipeline.
//
// Rationale
// ---------
// shard-propagation depends on shard::ShardingInterface. If an operation does
// not implement it, propagation may stop at that boundary.
//
// This file covers non-structured ops that commonly appear around:
//   * View-like transformations
//   * Allocation / copy boundaries
//   * Bufferization boundaries (tensor <-> memref)
//   * Scalar / control-flow constructs
//   * Elementwise math/arith ops (e.g., math.exp, math.tanh)
//   * linalg.transpose / linalg.reduce sharding models
//
// Design Principles
// -----------------
// * Preserve existing sharding when semantically safe.
// * Treat boundaries as propagation boundaries, not compute semantics.
// * For elementwise ops, propagate sharding operand <-> result.
//
//===----------------------------------------------------------------------===//

#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/SymbolTable.h"

// Dialects / ops we model.
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinDialect.h"
#include "mlir/IR/BuiltinOps.h"

// Shard interface.
#include "mlir/Dialect/Shard/Interfaces/ShardingInterface.h"
#include "mlir/Dialect/Shard/Interfaces/ShardingInterfaceImpl.h"

using namespace mlir;

namespace {

/// Returns a ranked shaped rank from the first ranked shaped operand/result.
/// Falls back to 0 if nothing is ranked (best-effort for propagation).
static int64_t getFirstRankedShapedRank(Operation *op) {
  auto getRank = [](Type t) -> std::optional<int64_t> {
    if (auto st = dyn_cast<ShapedType>(t)) {
      if (st.hasRank())
        return st.getRank();
    }
    return std::nullopt;
  };

  for (Type t : op->getOperandTypes())
    if (auto r = getRank(t))
      return *r;
  for (Type t : op->getResultTypes())
    if (auto r = getRank(t))
      return *r;

  return 0;
}

static bool hasRankedShapedType(Operation *op) {
  auto isRankedShaped = [](Type t) {
    auto st = dyn_cast<ShapedType>(t);
    return st && st.hasRank();
  };
  for (Type t : op->getOperandTypes())
    if (isRankedShaped(t))
      return true;
  for (Type t : op->getResultTypes())
    if (isRankedShaped(t))
      return true;
  return false;
}

static SmallVector<AffineMap> makeIdentityMapsForOp(Operation *op,
                                                    int64_t rank) {
  MLIRContext *ctx = op->getContext();
  AffineMap id = AffineMap::getMultiDimIdentityMap(rank, ctx);

  SmallVector<AffineMap> maps;
  maps.reserve(op->getNumOperands() + op->getNumResults());
  for (unsigned i = 0, e = op->getNumOperands() + op->getNumResults(); i < e;
       ++i)
    maps.push_back(id);
  return maps;
}

static SmallVector<utils::IteratorType> makeParallelIters(int64_t rank) {
  SmallVector<utils::IteratorType> iters;
  iters.reserve(rank);
  for (int64_t i = 0; i < rank; ++i)
    iters.push_back(utils::IteratorType::parallel);
  return iters;
}

/// Convert a Sharding's split-axes into a ShardingArray.
/// For these ops we treat each tensor dimension as an independent iterator.
static shard::ShardingArray toShardingArray(shard::Sharding sharding) {
  shard::ShardingArray arr;
  if (!sharding)
    return arr;

  arr.reserve(sharding.getSplitAxes().size());
  for (shard::GridAxesAttr axesAttr : sharding.getSplitAxes()) {
    SmallVector<shard::GridAxis> axes;
    auto ref = axesAttr.asArrayRef();
    axes.reserve(ref.size());
    for (int16_t a : ref)
      axes.push_back(a);
    arr.push_back(std::move(axes));
  }

  // Keep at least one sub-array to distinguish "not sharded" from "no info".
  shard::removeTrailingEmptySubArray(arr);
  return arr;
}

/// Build a Sharding from a ShardingOption by treating each shardingArray entry
/// as the split-axes for the corresponding tensor dimension.
static shard::Sharding fromShardingOption(Operation *op,
                                          const shard::ShardingOption &opt,
                                          int64_t rank) {
  if (!opt.grid)
    return shard::Sharding();

  SmallVector<shard::GridAxesAttr> splitAxes;
  splitAxes.reserve(rank);

  MLIRContext *ctx = op->getContext();
  ArrayRef<SmallVector<shard::GridAxis>> arr = opt.shardingArray;

  for (int64_t i = 0; i < rank; ++i) {
    SmallVector<int16_t> axesI16;
    if (i < (int64_t)arr.size()) {
      axesI16.reserve(arr[i].size());
      for (shard::GridAxis a : arr[i])
        axesI16.push_back(static_cast<int16_t>(a));
    }
    splitAxes.push_back(shard::GridAxesAttr::get(ctx, axesI16));
  }

  return shard::Sharding::get(opt.grid, splitAxes);
}

/// Create a ShardingOption corresponding to a specific value sharding.
static FailureOr<shard::ShardingOption>
makeValueShardingOption(shard::Sharding s) {
  if (!s)
    return shard::ShardingOption::makeEmpty();
  return shard::ShardingOption(toShardingArray(s), s.getGridAttr());
}

/// Build a ShardingOption directly from a sharding array and grid.
static FailureOr<shard::ShardingOption>
makeShardingOptionFromAxes(shard::ShardingArray arr, FlatSymbolRefAttr grid) {
  if (!grid)
    return shard::ShardingOption::makeEmpty();
  return shard::ShardingOption(std::move(arr), grid);
}

/// Convert split_axes into a fixed-size sharding array of rank `rank`.
static shard::ShardingArray toFixedRankShardingArray(shard::Sharding sharding,
                                                     int64_t rank) {
  shard::ShardingArray arr;
  arr.resize(rank);

  if (!sharding)
    return arr;

  auto splitAxes = sharding.getSplitAxes();
  for (int64_t i = 0; i < rank && i < (int64_t)splitAxes.size(); ++i) {
    for (int16_t a : splitAxes[i].asArrayRef())
      arr[i].push_back(a);
  }
  return arr;
}

/// Permute a sharding array according to a transpose permutation.
///
/// For linalg.transpose with permutation P:
///   result_dim[i] = input_dim[P[i]]
///
/// Therefore:
///   result_axes[i] = input_axes[P[i]]
static shard::ShardingArray
permuteShardingArray(ArrayRef<SmallVector<shard::GridAxis>> in,
                     ArrayRef<int64_t> permutation) {
  shard::ShardingArray out;
  out.resize(permutation.size());

  for (size_t i = 0; i < permutation.size(); ++i) {
    int64_t src = permutation[i];
    if (src >= 0 && src < (int64_t)in.size())
      out[i] = in[src];
  }
  return out;
}

/// Inverse permutation for transpose.
static shard::ShardingArray
inversePermuteShardingArray(ArrayRef<SmallVector<shard::GridAxis>> in,
                            ArrayRef<int64_t> permutation) {
  shard::ShardingArray out;
  out.resize(permutation.size());

  for (size_t i = 0; i < permutation.size(); ++i) {
    int64_t src = permutation[i];
    if (src >= 0 && src < (int64_t)out.size() && i < in.size())
      out[src] = in[i];
  }
  return out;
}

/// Project input split_axes through a linalg.reduce.
///
/// If the input is rank-N and the reduction removes dimensions in `dims`,
/// then the output keeps only the split_axes of the non-reduced dimensions,
/// preserving order.
static shard::ShardingArray
projectReduceInputToOutput(ArrayRef<SmallVector<shard::GridAxis>> in,
                           ArrayRef<int64_t> reductionDims) {
  llvm::SmallDenseSet<int64_t> reduced;
  for (int64_t d : reductionDims)
    reduced.insert(d);

  shard::ShardingArray out;
  for (int64_t i = 0; i < (int64_t)in.size(); ++i) {
    if (!reduced.contains(i))
      out.push_back(in[i]);
  }
  return out;
}

/// Expand output split_axes back to the input rank for linalg.reduce.
/// Note: Reduced dimensions are conservatively marked replicated.
static shard::ShardingArray
expandReduceOutputToInput(ArrayRef<SmallVector<shard::GridAxis>> out,
                          int64_t inputRank, ArrayRef<int64_t> reductionDims) {
  llvm::SmallDenseSet<int64_t> reduced;
  for (int64_t d : reductionDims)
    reduced.insert(d);

  shard::ShardingArray in;
  in.resize(inputRank);

  int64_t outIdx = 0;
  for (int64_t i = 0; i < inputRank; ++i) {
    if (reduced.contains(i))
      continue;
    if (outIdx < (int64_t)out.size())
      in[i] = out[outIdx++];
  }
  return in;
}

//===----------------------------------------------------------------------===//
// tensor.expand_shape / tensor.collapse_shape helpers
//===----------------------------------------------------------------------===//

/// Return, for each source dimension, the representative result dimension that
/// should carry the sharding.
///
/// This only supports the conservative unit-expansion case, such as:
///   tensor<M> -> tensor<M x 1>
///
/// In that form, the original dimension maps to the only non-unit dimension in
/// its reassociation group. Newly inserted unit dimensions remain replicated.
///
/// General reshapes are intentionally not modeled here, because the mapping is
/// not a simple affine/view-like sharding projection.
static std::optional<SmallVector<int64_t>>
getUnitExpandRepresentativeDims(tensor::ExpandShapeOp expand) {
  auto srcTy = dyn_cast<RankedTensorType>(expand->getOperand(0).getType());
  auto resultTy = dyn_cast<RankedTensorType>(expand->getResult(0).getType());
  if (!srcTy || !resultTy)
    return std::nullopt;

  SmallVector<ReassociationIndices> reassociation =
      expand.getReassociationIndices();

  if ((int64_t)reassociation.size() != srcTy.getRank())
    return std::nullopt;

  SmallVector<int64_t> representatives;
  representatives.reserve(srcTy.getRank());

  for (ArrayRef<int64_t> group : reassociation) {
    if (group.empty())
      return std::nullopt;

    int64_t representative = -1;
    int64_t nonUnitDims = 0;

    for (int64_t resultDim : group) {
      if (resultDim < 0 || resultDim >= resultTy.getRank())
        return std::nullopt;

      int64_t dimSize = resultTy.getDimSize(resultDim);

      // Dynamic dimensions inside a multi-dim reassociation group cannot be
      // proven to be unit expansions. Keep the model conservative.
      if (ShapedType::isDynamic(dimSize)) {
        if (group.size() != 1)
          return std::nullopt;
        representative = resultDim;
        ++nonUnitDims;
        continue;
      }

      if (dimSize != 1) {
        representative = resultDim;
        ++nonUnitDims;
      }
    }

    if (nonUnitDims > 1)
      return std::nullopt;

    // All expanded dimensions are unit dimensions. This is degenerate, but
    // still view-like; pick the first result dimension as the representative.
    if (representative < 0)
      representative = group.front();

    representatives.push_back(representative);
  }

  return representatives;
}

static shard::ShardingArray expandInputShardingToExpandShapeResult(
    ArrayRef<SmallVector<shard::GridAxis>> input,
    ArrayRef<int64_t> representatives, int64_t resultRank) {
  shard::ShardingArray result;
  result.resize(resultRank);

  for (auto [srcDim, resultDim] : llvm::enumerate(representatives)) {
    if ((int64_t)srcDim < (int64_t)input.size() && resultDim < resultRank)
      result[resultDim] = input[srcDim];
  }

  return result;
}

static shard::ShardingArray collapseExpandShapeResultShardingToInput(
    ArrayRef<SmallVector<shard::GridAxis>> result,
    ArrayRef<int64_t> representatives, int64_t inputRank) {
  shard::ShardingArray input;
  input.resize(inputRank);

  for (auto [srcDim, resultDim] : llvm::enumerate(representatives)) {
    if ((int64_t)srcDim < inputRank && resultDim < (int64_t)result.size())
      input[srcDim] = result[resultDim];
  }

  return input;
}

/// Return, for each result dimension of tensor.collapse_shape, the source
/// dimension that should carry the sharding.
///
/// This only supports conservative unit-collapse cases, such as:
///   tensor<1xM> -> tensor<M>
///
/// In that form, the collapsed result dimension maps to the only non-unit
/// dimension in its reassociation group. Collapsed unit dimensions remain
/// replicated.
///
/// General reshapes are intentionally not modeled here, because the mapping is
/// not a simple affine/view-like sharding projection.
static std::optional<SmallVector<int64_t>>
getUnitCollapseRepresentativeDims(tensor::CollapseShapeOp collapse) {
  auto srcTy = dyn_cast<RankedTensorType>(collapse->getOperand(0).getType());
  auto resultTy = dyn_cast<RankedTensorType>(collapse->getResult(0).getType());
  if (!srcTy || !resultTy)
    return std::nullopt;

  SmallVector<ReassociationIndices> reassociation =
      collapse.getReassociationIndices();

  if ((int64_t)reassociation.size() != resultTy.getRank())
    return std::nullopt;

  SmallVector<int64_t> representatives;
  representatives.reserve(resultTy.getRank());

  for (ArrayRef<int64_t> group : reassociation) {
    if (group.empty())
      return std::nullopt;

    int64_t representative = -1;
    int64_t nonUnitDims = 0;

    for (int64_t sourceDim : group) {
      if (sourceDim < 0 || sourceDim >= srcTy.getRank())
        return std::nullopt;

      int64_t dimSize = srcTy.getDimSize(sourceDim);

      // Dynamic dimensions inside a multi-dim reassociation group cannot be
      // proven to be unit collapses. Keep the model conservative.
      if (ShapedType::isDynamic(dimSize)) {
        if (group.size() != 1)
          return std::nullopt;
        representative = sourceDim;
        ++nonUnitDims;
        continue;
      }

      if (dimSize != 1) {
        representative = sourceDim;
        ++nonUnitDims;
      }
    }

    if (nonUnitDims > 1)
      return std::nullopt;

    // All collapsed dimensions are unit dimensions. This is degenerate, but
    // still view-like; pick the first source dimension as the representative.
    if (representative < 0)
      representative = group.front();

    representatives.push_back(representative);
  }

  return representatives;
}

static shard::ShardingArray collapseSourceShardingToCollapseShapeResult(
    ArrayRef<SmallVector<shard::GridAxis>> source,
    ArrayRef<int64_t> representatives, int64_t resultRank) {
  shard::ShardingArray result;
  result.resize(resultRank);

  for (auto [resultDim, sourceDim] : llvm::enumerate(representatives)) {
    if ((int64_t)resultDim < resultRank && sourceDim < (int64_t)source.size())
      result[resultDim] = source[sourceDim];
  }

  return result;
}

static shard::ShardingArray expandCollapseShapeResultShardingToSource(
    ArrayRef<SmallVector<shard::GridAxis>> result,
    ArrayRef<int64_t> representatives, int64_t sourceRank) {
  shard::ShardingArray source;
  source.resize(sourceRank);

  for (auto [resultDim, sourceDim] : llvm::enumerate(representatives)) {
    if (sourceDim < sourceRank && (int64_t)resultDim < (int64_t)result.size())
      source[sourceDim] = result[resultDim];
  }

  return source;
}

/// Partition helper: clone `op` with `partitionedOperands` and map results.
static LogicalResult partitionByCloning(Operation *op,
                                        ArrayRef<Value> partitionedOperands,
                                        IRMapping &partitionMap,
                                        OpBuilder &builder) {
  if (partitionedOperands.size() != op->getNumOperands())
    return failure();

  IRMapping localMap;
  for (auto [oldV, newV] : llvm::zip(op->getOperands(), partitionedOperands))
    localMap.map(oldV, newV);

  Operation *cloned = builder.clone(*op, localMap);
  for (auto [oldR, newR] : llvm::zip(op->getResults(), cloned->getResults()))
    partitionMap.map(oldR, newR);

  return success();
}

//===----------------------------------------------------------------------===//
// Generic models
//===----------------------------------------------------------------------===//

/// Generic model for scalar/control-flow ops that should not participate in
/// sharding. It tells shard-propagation to ignore the op instead of erroring
/// out.
template <typename OpTy>
struct NoShardingModel
    : public shard::ShardingInterface::ExternalModel<NoShardingModel<OpTy>,
                                                     OpTy> {
  SmallVector<utils::IteratorType> getLoopIteratorTypes(Operation *) const {
    return {};
  }
  SmallVector<shard::ReductionKind>
  getReductionLoopIteratorKinds(Operation *) const {
    return {};
  }
  SmallVector<AffineMap> getIndexingMaps(Operation *) const { return {}; }

  FailureOr<shard::ShardingOption>
  getShardingOption(Operation *, ArrayRef<shard::Sharding>,
                    ArrayRef<shard::Sharding>) const {
    return shard::ShardingOption::makeEmpty();
  }

  FailureOr<std::vector<shard::Sharding>>
  getShardingAnnotations(Operation *op, const shard::ShardingOption &) const {
    std::vector<shard::Sharding> res;
    res.resize(op->getNumOperands() + op->getNumResults(), shard::Sharding());
    return res;
  }

  LogicalResult addShardingAnnotations(Operation *, OpBuilder &,
                                       const shard::ShardingOption &) const {
    return success();
  }

  LogicalResult partition(Operation *op, ArrayRef<Value> partitionedOperands,
                          ArrayRef<shard::Sharding>, ArrayRef<shard::Sharding>,
                          IRMapping &partitionMap, SymbolTableCollection &,
                          OpBuilder &builder) const {
    return partitionByCloning(op, partitionedOperands, partitionMap, builder);
  }
};

/// Generic elementwise model for unary/binary arith/math ops.
/// For ranked shaped types, propagate sharding operand <-> result.
/// For pure scalars, behave like NoShardingModel (empty info).
template <typename OpTy>
struct ElementwiseShardingModel
    : public shard::ShardingInterface::ExternalModel<
          ElementwiseShardingModel<OpTy>, OpTy> {

  SmallVector<AffineMap> getIndexingMaps(Operation *op) const {
    if (!hasRankedShapedType(op))
      return {};
    int64_t rank = getFirstRankedShapedRank(op);
    return makeIdentityMapsForOp(op, rank);
  }

  SmallVector<utils::IteratorType> getLoopIteratorTypes(Operation *op) const {
    if (!hasRankedShapedType(op))
      return {};
    int64_t rank = getFirstRankedShapedRank(op);
    return makeParallelIters(rank);
  }

  SmallVector<shard::ReductionKind>
  getReductionLoopIteratorKinds(Operation *) const {
    return {};
  }

  FailureOr<shard::ShardingOption>
  getShardingOption(Operation *op, ArrayRef<shard::Sharding> operandShardings,
                    ArrayRef<shard::Sharding> resultShardings) const {
    // Scalar-only instances: no sharding info.
    if (!hasRankedShapedType(op))
      return shard::ShardingOption::makeEmpty();

    // Prefer the first known operand sharding.
    for (shard::Sharding s : operandShardings)
      if (s)
        return makeValueShardingOption(s);

    // Otherwise accept a proposed result sharding.
    for (shard::Sharding s : resultShardings)
      if (s)
        return makeValueShardingOption(s);

    return shard::ShardingOption::makeEmpty();
  }

  FailureOr<std::vector<shard::Sharding>>
  getShardingAnnotations(Operation *op,
                         const shard::ShardingOption &opt) const {
    std::vector<shard::Sharding> res;
    res.resize(op->getNumOperands() + op->getNumResults(), shard::Sharding());

    if (!hasRankedShapedType(op))
      return res;

    int64_t rank = getFirstRankedShapedRank(op);
    shard::Sharding s = fromShardingOption(op, opt, rank);

    for (auto &x : res)
      x = s;
    return res;
  }

  LogicalResult addShardingAnnotations(Operation *, OpBuilder &,
                                       const shard::ShardingOption &) const {
    // Elementwise ops do not need explicit shard ops inserted.
    return success();
  }

  LogicalResult partition(Operation *op, ArrayRef<Value> partitionedOperands,
                          ArrayRef<shard::Sharding>, ArrayRef<shard::Sharding>,
                          IRMapping &partitionMap, SymbolTableCollection &,
                          OpBuilder &builder) const {
    return partitionByCloning(op, partitionedOperands, partitionMap, builder);
  }
};

/// Result-only model for ops with 0 operands and (typically) 1 result.
/// Useful for tensor constants: accept a proposed result sharding when present.
template <typename OpTy>
struct ResultOnlyShardingModel : public shard::ShardingInterface::ExternalModel<
                                     ResultOnlyShardingModel<OpTy>, OpTy> {

  SmallVector<AffineMap> getIndexingMaps(Operation *op) const {
    if (!hasRankedShapedType(op))
      return {};
    int64_t rank = getFirstRankedShapedRank(op);
    return makeIdentityMapsForOp(op, rank);
  }

  SmallVector<utils::IteratorType> getLoopIteratorTypes(Operation *op) const {
    if (!hasRankedShapedType(op))
      return {};
    int64_t rank = getFirstRankedShapedRank(op);
    return makeParallelIters(rank);
  }

  SmallVector<shard::ReductionKind>
  getReductionLoopIteratorKinds(Operation *) const {
    return {};
  }

  FailureOr<shard::ShardingOption>
  getShardingOption(Operation *op, ArrayRef<shard::Sharding>,
                    ArrayRef<shard::Sharding> resultShardings) const {
    if (!hasRankedShapedType(op))
      return shard::ShardingOption::makeEmpty();

    if (!resultShardings.empty() && resultShardings[0])
      return makeValueShardingOption(resultShardings[0]);

    return shard::ShardingOption::makeEmpty();
  }

  FailureOr<std::vector<shard::Sharding>>
  getShardingAnnotations(Operation *op,
                         const shard::ShardingOption &opt) const {
    std::vector<shard::Sharding> res;
    res.resize(op->getNumOperands() + op->getNumResults(), shard::Sharding());

    if (!hasRankedShapedType(op))
      return res;

    int64_t rank = getFirstRankedShapedRank(op);
    shard::Sharding s = fromShardingOption(op, opt, rank);
    for (auto &x : res)
      x = s;
    return res;
  }

  LogicalResult addShardingAnnotations(Operation *, OpBuilder &,
                                       const shard::ShardingOption &) const {
    return success();
  }

  LogicalResult partition(Operation *op, ArrayRef<Value> partitionedOperands,
                          ArrayRef<shard::Sharding>, ArrayRef<shard::Sharding>,
                          IRMapping &partitionMap, SymbolTableCollection &,
                          OpBuilder &builder) const {
    return partitionByCloning(op, partitionedOperands, partitionMap, builder);
  }
};

//===----------------------------------------------------------------------===//
// memref.reinterpret_cast / memref.alloc / memref.copy
//===----------------------------------------------------------------------===//

struct ReinterpretCastShardingModel
    : public shard::ShardingInterface::ExternalModel<
          ReinterpretCastShardingModel, memref::ReinterpretCastOp> {
  SmallVector<AffineMap> getIndexingMaps(Operation *op) const {
    int64_t rank = getFirstRankedShapedRank(op);
    return makeIdentityMapsForOp(op, rank);
  }
  SmallVector<utils::IteratorType> getLoopIteratorTypes(Operation *op) const {
    int64_t rank = getFirstRankedShapedRank(op);
    return makeParallelIters(rank);
  }
  SmallVector<shard::ReductionKind>
  getReductionLoopIteratorKinds(Operation *) const {
    return {};
  }

  FailureOr<shard::ShardingOption>
  getShardingOption(Operation *op, ArrayRef<shard::Sharding> operandShardings,
                    ArrayRef<shard::Sharding> resultShardings) const {
    (void)resultShardings;
    if (op->getNumOperands() != 1 || op->getNumResults() != 1)
      return failure();

    if (!operandShardings.empty() && operandShardings[0])
      return makeValueShardingOption(operandShardings[0]);

    return shard::ShardingOption::makeEmpty();
  }

  FailureOr<std::vector<shard::Sharding>>
  getShardingAnnotations(Operation *op,
                         const shard::ShardingOption &opt) const {
    int64_t rank = getFirstRankedShapedRank(op);
    shard::Sharding s = fromShardingOption(op, opt, rank);

    std::vector<shard::Sharding> res;
    res.reserve(2);
    res.push_back(s);
    res.push_back(s);
    return res;
  }

  LogicalResult addShardingAnnotations(Operation *, OpBuilder &,
                                       const shard::ShardingOption &) const {
    return success();
  }

  LogicalResult partition(Operation *op, ArrayRef<Value> partitionedOperands,
                          ArrayRef<shard::Sharding>, ArrayRef<shard::Sharding>,
                          IRMapping &partitionMap, SymbolTableCollection &,
                          OpBuilder &builder) const {
    return partitionByCloning(op, partitionedOperands, partitionMap, builder);
  }
};

struct AllocShardingModel
    : public shard::ShardingInterface::ExternalModel<AllocShardingModel,
                                                     memref::AllocOp> {
  SmallVector<AffineMap> getIndexingMaps(Operation *op) const {
    int64_t rank = getFirstRankedShapedRank(op);
    return makeIdentityMapsForOp(op, rank);
  }
  SmallVector<utils::IteratorType> getLoopIteratorTypes(Operation *op) const {
    int64_t rank = getFirstRankedShapedRank(op);
    return makeParallelIters(rank);
  }
  SmallVector<shard::ReductionKind>
  getReductionLoopIteratorKinds(Operation *) const {
    return {};
  }

  FailureOr<shard::ShardingOption>
  getShardingOption(Operation *op, ArrayRef<shard::Sharding>,
                    ArrayRef<shard::Sharding> resultShardings) const {
    if (op->getNumOperands() != 0 || op->getNumResults() != 1)
      return failure();

    if (!resultShardings.empty() && resultShardings[0])
      return makeValueShardingOption(resultShardings[0]);

    return shard::ShardingOption::makeEmpty();
  }

  FailureOr<std::vector<shard::Sharding>>
  getShardingAnnotations(Operation *op,
                         const shard::ShardingOption &opt) const {
    int64_t rank = getFirstRankedShapedRank(op);
    shard::Sharding s = fromShardingOption(op, opt, rank);

    std::vector<shard::Sharding> res;
    res.reserve(1);
    res.push_back(s);
    return res;
  }

  LogicalResult addShardingAnnotations(Operation *, OpBuilder &,
                                       const shard::ShardingOption &) const {
    return success();
  }

  LogicalResult partition(Operation *op, ArrayRef<Value> partitionedOperands,
                          ArrayRef<shard::Sharding>, ArrayRef<shard::Sharding>,
                          IRMapping &partitionMap, SymbolTableCollection &,
                          OpBuilder &builder) const {
    return partitionByCloning(op, partitionedOperands, partitionMap, builder);
  }
};

struct CopyShardingModel
    : public shard::ShardingInterface::ExternalModel<CopyShardingModel,
                                                     memref::CopyOp> {
  SmallVector<AffineMap> getIndexingMaps(Operation *op) const {
    int64_t rank = getFirstRankedShapedRank(op);
    return makeIdentityMapsForOp(op, rank);
  }
  SmallVector<utils::IteratorType> getLoopIteratorTypes(Operation *op) const {
    int64_t rank = getFirstRankedShapedRank(op);
    return makeParallelIters(rank);
  }
  SmallVector<shard::ReductionKind>
  getReductionLoopIteratorKinds(Operation *) const {
    return {};
  }

  FailureOr<shard::ShardingOption>
  getShardingOption(Operation *op, ArrayRef<shard::Sharding> operandShardings,
                    ArrayRef<shard::Sharding>) const {
    if (op->getNumOperands() != 2 || op->getNumResults() != 0)
      return failure();

    // Prefer src sharding; otherwise accept dst sharding.
    if (operandShardings.size() >= 1 && operandShardings[0])
      return makeValueShardingOption(operandShardings[0]);
    if (operandShardings.size() >= 2 && operandShardings[1])
      return makeValueShardingOption(operandShardings[1]);

    return shard::ShardingOption::makeEmpty();
  }

  FailureOr<std::vector<shard::Sharding>>
  getShardingAnnotations(Operation *op,
                         const shard::ShardingOption &opt) const {
    int64_t rank = getFirstRankedShapedRank(op);
    shard::Sharding s = fromShardingOption(op, opt, rank);

    std::vector<shard::Sharding> res;
    res.reserve(2);
    res.push_back(s); // src
    res.push_back(s); // dst
    return res;
  }

  LogicalResult addShardingAnnotations(Operation *, OpBuilder &,
                                       const shard::ShardingOption &) const {
    return success();
  }

  LogicalResult partition(Operation *op, ArrayRef<Value> partitionedOperands,
                          ArrayRef<shard::Sharding>, ArrayRef<shard::Sharding>,
                          IRMapping &partitionMap, SymbolTableCollection &,
                          OpBuilder &builder) const {
    return partitionByCloning(op, partitionedOperands, partitionMap, builder);
  }
};

//===----------------------------------------------------------------------===//
// bufferization.alloc_tensor / bufferization.to_tensor /
// bufferization.to_buffer
//===----------------------------------------------------------------------===//

struct AllocTensorShardingModel
    : public shard::ShardingInterface::ExternalModel<
          AllocTensorShardingModel, bufferization::AllocTensorOp> {

  SmallVector<AffineMap> getIndexingMaps(Operation *op) const {
    int64_t rank = getFirstRankedShapedRank(op);
    return makeIdentityMapsForOp(op, rank);
  }

  SmallVector<utils::IteratorType> getLoopIteratorTypes(Operation *op) const {
    int64_t rank = getFirstRankedShapedRank(op);
    return makeParallelIters(rank);
  }

  SmallVector<shard::ReductionKind>
  getReductionLoopIteratorKinds(Operation *) const {
    return {};
  }

  FailureOr<shard::ShardingOption>
  getShardingOption(Operation *op, ArrayRef<shard::Sharding> operandShardings,
                    ArrayRef<shard::Sharding> resultShardings) const {

    auto alloc = cast<bufferization::AllocTensorOp>(op);

    // If alloc_tensor copies from another tensor, inherit its sharding.
    if (Value copy = alloc.getCopy()) {
      for (auto [idx, operand] : llvm::enumerate(op->getOperands())) {
        if (operand == copy) {
          if (idx < operandShardings.size() && operandShardings[idx])
            return makeValueShardingOption(operandShardings[idx]);
          break;
        }
      }
    }

    // Otherwise accept proposed result sharding.
    if (!resultShardings.empty() && resultShardings[0])
      return makeValueShardingOption(resultShardings[0]);

    return shard::ShardingOption::makeEmpty();
  }

  FailureOr<std::vector<shard::Sharding>>
  getShardingAnnotations(Operation *op,
                         const shard::ShardingOption &opt) const {

    int64_t rank = getFirstRankedShapedRank(op);
    shard::Sharding s = fromShardingOption(op, opt, rank);

    std::vector<shard::Sharding> res;
    res.resize(op->getNumOperands() + op->getNumResults(), shard::Sharding());

    // Only annotate the result tensor.
    if (!res.empty())
      res.back() = s;

    return res;
  }

  LogicalResult addShardingAnnotations(Operation *, OpBuilder &,
                                       const shard::ShardingOption &) const {
    return success();
  }

  LogicalResult partition(Operation *op, ArrayRef<Value> partitionedOperands,
                          ArrayRef<shard::Sharding>, ArrayRef<shard::Sharding>,
                          IRMapping &partitionMap, SymbolTableCollection &,
                          OpBuilder &builder) const {
    return partitionByCloning(op, partitionedOperands, partitionMap, builder);
  }
};

struct ToTensorShardingModel
    : public shard::ShardingInterface::ExternalModel<
          ToTensorShardingModel, bufferization::ToTensorOp> {
  SmallVector<AffineMap> getIndexingMaps(Operation *op) const {
    int64_t rank = getFirstRankedShapedRank(op);
    return makeIdentityMapsForOp(op, rank);
  }
  SmallVector<utils::IteratorType> getLoopIteratorTypes(Operation *op) const {
    int64_t rank = getFirstRankedShapedRank(op);
    return makeParallelIters(rank);
  }
  SmallVector<shard::ReductionKind>
  getReductionLoopIteratorKinds(Operation *) const {
    return {};
  }

  FailureOr<shard::ShardingOption>
  getShardingOption(Operation *op, ArrayRef<shard::Sharding>,
                    ArrayRef<shard::Sharding> resultShardings) const {
    if (op->getNumOperands() != 1 || op->getNumResults() != 1)
      return failure();

    if (!resultShardings.empty() && resultShardings[0])
      return makeValueShardingOption(resultShardings[0]);

    return shard::ShardingOption::makeEmpty();
  }

  FailureOr<std::vector<shard::Sharding>>
  getShardingAnnotations(Operation *op,
                         const shard::ShardingOption &opt) const {
    int64_t rank = getFirstRankedShapedRank(op);
    shard::Sharding s = fromShardingOption(op, opt, rank);

    std::vector<shard::Sharding> res;
    res.reserve(2);
    res.push_back(s);
    res.push_back(s);
    return res;
  }

  LogicalResult addShardingAnnotations(Operation *, OpBuilder &,
                                       const shard::ShardingOption &) const {
    return success();
  }

  LogicalResult partition(Operation *op, ArrayRef<Value> partitionedOperands,
                          ArrayRef<shard::Sharding>, ArrayRef<shard::Sharding>,
                          IRMapping &partitionMap, SymbolTableCollection &,
                          OpBuilder &builder) const {
    return partitionByCloning(op, partitionedOperands, partitionMap, builder);
  }
};

struct ToBufferShardingModel
    : public shard::ShardingInterface::ExternalModel<
          ToBufferShardingModel, bufferization::ToBufferOp> {
  SmallVector<AffineMap> getIndexingMaps(Operation *op) const {
    int64_t rank = getFirstRankedShapedRank(op);
    return makeIdentityMapsForOp(op, rank);
  }
  SmallVector<utils::IteratorType> getLoopIteratorTypes(Operation *op) const {
    int64_t rank = getFirstRankedShapedRank(op);
    return makeParallelIters(rank);
  }
  SmallVector<shard::ReductionKind>
  getReductionLoopIteratorKinds(Operation *) const {
    return {};
  }

  FailureOr<shard::ShardingOption>
  getShardingOption(Operation *op, ArrayRef<shard::Sharding>,
                    ArrayRef<shard::Sharding> resultShardings) const {
    if (op->getNumOperands() != 1 || op->getNumResults() != 1)
      return failure();

    if (!resultShardings.empty() && resultShardings[0])
      return makeValueShardingOption(resultShardings[0]);

    return shard::ShardingOption::makeEmpty();
  }

  FailureOr<std::vector<shard::Sharding>>
  getShardingAnnotations(Operation *op,
                         const shard::ShardingOption &opt) const {
    int64_t rank = getFirstRankedShapedRank(op);
    shard::Sharding s = fromShardingOption(op, opt, rank);

    std::vector<shard::Sharding> res;
    res.reserve(2);
    res.push_back(s);
    res.push_back(s);
    return res;
  }

  LogicalResult addShardingAnnotations(Operation *, OpBuilder &,
                                       const shard::ShardingOption &) const {
    return success();
  }

  LogicalResult partition(Operation *op, ArrayRef<Value> partitionedOperands,
                          ArrayRef<shard::Sharding>, ArrayRef<shard::Sharding>,
                          IRMapping &partitionMap, SymbolTableCollection &,
                          OpBuilder &builder) const {
    return partitionByCloning(op, partitionedOperands, partitionMap, builder);
  }
};

//===----------------------------------------------------------------------===//
// tensor.expand_shape
//===----------------------------------------------------------------------===//

struct ExpandShapeShardingModel
    : public shard::ShardingInterface::ExternalModel<ExpandShapeShardingModel,
                                                     tensor::ExpandShapeOp> {

  SmallVector<AffineMap> getIndexingMaps(Operation *op) const {
    auto expand = cast<tensor::ExpandShapeOp>(op);
    auto resultTy = dyn_cast<RankedTensorType>(op->getResult(0).getType());
    if (!resultTy)
      return {};

    auto representatives = getUnitExpandRepresentativeDims(expand);
    if (!representatives)
      return {};

    MLIRContext *ctx = op->getContext();
    int64_t resultRank = resultTy.getRank();

    SmallVector<AffineExpr> inputExprs;
    inputExprs.reserve(representatives->size());
    for (int64_t resultDim : *representatives)
      inputExprs.push_back(getAffineDimExpr(resultDim, ctx));

    SmallVector<AffineExpr> resultExprs;
    resultExprs.reserve(resultRank);
    for (int64_t dim = 0; dim < resultRank; ++dim)
      resultExprs.push_back(getAffineDimExpr(dim, ctx));

    return {
        AffineMap::get(resultRank, 0, inputExprs, ctx),
        AffineMap::get(resultRank, 0, resultExprs, ctx),
    };
  }

  SmallVector<utils::IteratorType> getLoopIteratorTypes(Operation *op) const {
    auto resultTy = dyn_cast<RankedTensorType>(op->getResult(0).getType());
    if (!resultTy)
      return {};
    return makeParallelIters(resultTy.getRank());
  }

  SmallVector<shard::ReductionKind>
  getReductionLoopIteratorKinds(Operation *) const {
    return {};
  }

  FailureOr<shard::ShardingOption>
  getShardingOption(Operation *op, ArrayRef<shard::Sharding> operandShardings,
                    ArrayRef<shard::Sharding> resultShardings) const {
    if (op->getNumOperands() != 1 || op->getNumResults() != 1)
      return failure();

    auto expand = cast<tensor::ExpandShapeOp>(op);
    auto srcTy = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
    auto resultTy = dyn_cast<RankedTensorType>(op->getResult(0).getType());
    if (!srcTy || !resultTy)
      return shard::ShardingOption::makeEmpty();

    auto representatives = getUnitExpandRepresentativeDims(expand);
    if (!representatives)
      return shard::ShardingOption::makeEmpty();

    // Canonicalize the option as input-rank sharding.
    if (!operandShardings.empty() && operandShardings[0])
      return makeValueShardingOption(operandShardings[0]);

    if (!resultShardings.empty() && resultShardings[0]) {
      auto resultArr =
          toFixedRankShardingArray(resultShardings[0], resultTy.getRank());
      auto inputArr = collapseExpandShapeResultShardingToInput(
          resultArr, *representatives, srcTy.getRank());
      return makeShardingOptionFromAxes(std::move(inputArr),
                                        resultShardings[0].getGridAttr());
    }

    return shard::ShardingOption::makeEmpty();
  }

  FailureOr<std::vector<shard::Sharding>>
  getShardingAnnotations(Operation *op,
                         const shard::ShardingOption &opt) const {
    auto expand = cast<tensor::ExpandShapeOp>(op);
    auto srcTy = cast<RankedTensorType>(op->getOperand(0).getType());
    auto resultTy = cast<RankedTensorType>(op->getResult(0).getType());

    auto representatives = getUnitExpandRepresentativeDims(expand);
    if (!representatives)
      return failure();

    std::vector<shard::Sharding> res;
    res.resize(2, shard::Sharding());

    shard::Sharding inputSharding =
        fromShardingOption(op, opt, srcTy.getRank());
    res[0] = inputSharding;

    auto inputArr = toFixedRankShardingArray(inputSharding, srcTy.getRank());
    auto resultArr = expandInputShardingToExpandShapeResult(
        inputArr, *representatives, resultTy.getRank());
    auto resultOpt = makeShardingOptionFromAxes(std::move(resultArr),
                                                inputSharding.getGridAttr());

    res[1] = succeeded(resultOpt)
                 ? fromShardingOption(op, *resultOpt, resultTy.getRank())
                 : shard::Sharding();

    return res;
  }

  LogicalResult addShardingAnnotations(Operation *, OpBuilder &,
                                       const shard::ShardingOption &) const {
    return success();
  }

  LogicalResult partition(Operation *op, ArrayRef<Value> partitionedOperands,
                          ArrayRef<shard::Sharding>, ArrayRef<shard::Sharding>,
                          IRMapping &partitionMap, SymbolTableCollection &,
                          OpBuilder &builder) const {
    return partitionByCloning(op, partitionedOperands, partitionMap, builder);
  }
};

//===----------------------------------------------------------------------===//
// tensor.collapse_shape
//===----------------------------------------------------------------------===//

struct CollapseShapeShardingModel
    : public shard::ShardingInterface::ExternalModel<CollapseShapeShardingModel,
                                                     tensor::CollapseShapeOp> {

  SmallVector<AffineMap> getIndexingMaps(Operation *op) const {
    auto collapse = cast<tensor::CollapseShapeOp>(op);
    auto srcTy = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
    if (!srcTy)
      return {};

    auto representatives = getUnitCollapseRepresentativeDims(collapse);
    if (!representatives)
      return {};

    MLIRContext *ctx = op->getContext();
    int64_t sourceRank = srcTy.getRank();

    SmallVector<AffineExpr> sourceExprs;
    sourceExprs.reserve(sourceRank);
    for (int64_t dim = 0; dim < sourceRank; ++dim)
      sourceExprs.push_back(getAffineDimExpr(dim, ctx));

    SmallVector<AffineExpr> resultExprs;
    resultExprs.reserve(representatives->size());
    for (int64_t sourceDim : *representatives)
      resultExprs.push_back(getAffineDimExpr(sourceDim, ctx));

    return {
        AffineMap::get(sourceRank, 0, sourceExprs, ctx),
        AffineMap::get(sourceRank, 0, resultExprs, ctx),
    };
  }

  SmallVector<utils::IteratorType> getLoopIteratorTypes(Operation *op) const {
    auto srcTy = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
    if (!srcTy)
      return {};
    return makeParallelIters(srcTy.getRank());
  }

  SmallVector<shard::ReductionKind>
  getReductionLoopIteratorKinds(Operation *) const {
    return {};
  }

  FailureOr<shard::ShardingOption>
  getShardingOption(Operation *op, ArrayRef<shard::Sharding> operandShardings,
                    ArrayRef<shard::Sharding> resultShardings) const {
    if (op->getNumOperands() != 1 || op->getNumResults() != 1)
      return failure();

    auto collapse = cast<tensor::CollapseShapeOp>(op);
    auto srcTy = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
    auto resultTy = dyn_cast<RankedTensorType>(op->getResult(0).getType());
    if (!srcTy || !resultTy)
      return shard::ShardingOption::makeEmpty();

    auto representatives = getUnitCollapseRepresentativeDims(collapse);
    if (!representatives)
      return shard::ShardingOption::makeEmpty();

    // Canonicalize the option as source-rank sharding.
    if (!operandShardings.empty() && operandShardings[0])
      return makeValueShardingOption(operandShardings[0]);

    if (!resultShardings.empty() && resultShardings[0]) {
      auto resultArr =
          toFixedRankShardingArray(resultShardings[0], resultTy.getRank());
      auto sourceArr = expandCollapseShapeResultShardingToSource(
          resultArr, *representatives, srcTy.getRank());
      return makeShardingOptionFromAxes(std::move(sourceArr),
                                        resultShardings[0].getGridAttr());
    }

    return shard::ShardingOption::makeEmpty();
  }

  FailureOr<std::vector<shard::Sharding>>
  getShardingAnnotations(Operation *op,
                         const shard::ShardingOption &opt) const {
    auto collapse = cast<tensor::CollapseShapeOp>(op);
    auto srcTy = cast<RankedTensorType>(op->getOperand(0).getType());
    auto resultTy = cast<RankedTensorType>(op->getResult(0).getType());

    auto representatives = getUnitCollapseRepresentativeDims(collapse);
    if (!representatives)
      return failure();

    std::vector<shard::Sharding> res;
    res.resize(2, shard::Sharding());

    shard::Sharding sourceSharding =
        fromShardingOption(op, opt, srcTy.getRank());
    res[0] = sourceSharding;

    auto sourceArr = toFixedRankShardingArray(sourceSharding, srcTy.getRank());
    auto resultArr = collapseSourceShardingToCollapseShapeResult(
        sourceArr, *representatives, resultTy.getRank());
    auto resultOpt = makeShardingOptionFromAxes(std::move(resultArr),
                                                sourceSharding.getGridAttr());

    res[1] = succeeded(resultOpt)
                 ? fromShardingOption(op, *resultOpt, resultTy.getRank())
                 : shard::Sharding();

    return res;
  }

  LogicalResult addShardingAnnotations(Operation *, OpBuilder &,
                                       const shard::ShardingOption &) const {
    return success();
  }

  LogicalResult partition(Operation *op, ArrayRef<Value> partitionedOperands,
                          ArrayRef<shard::Sharding>, ArrayRef<shard::Sharding>,
                          IRMapping &partitionMap, SymbolTableCollection &,
                          OpBuilder &builder) const {
    return partitionByCloning(op, partitionedOperands, partitionMap, builder);
  }
};

//===----------------------------------------------------------------------===//
// linalg.transpose / linalg.reduce / linalg.fill
//===----------------------------------------------------------------------===//

struct FillShardingModel
    : public shard::ShardingInterface::ExternalModel<FillShardingModel,
                                                     linalg::FillOp> {
  // linalg.fill(value, init) -> result
  //
  // Indexing maps:
  //   value (scalar): empty map  — no loop dimension
  //   init  (tensor): identity   — same shape as result
  //   result(tensor): identity
  //
  // Loop iterators: all-parallel over the output rank.
  SmallVector<AffineMap> getIndexingMaps(Operation *op) const {
    auto fill = cast<linalg::FillOp>(op);
    auto outTy = dyn_cast<RankedTensorType>(fill.result().getType());
    if (!outTy)
      return {};

    MLIRContext *ctx = op->getContext();
    int64_t rank = outTy.getRank();
    AffineMap id = AffineMap::getMultiDimIdentityMap(rank, ctx);
    AffineMap scalar = AffineMap::get(rank, 0, {}, ctx);

    // value -> scalar (empty), init -> identity, result -> identity
    return {scalar, id, id};
  }

  SmallVector<utils::IteratorType> getLoopIteratorTypes(Operation *op) const {
    auto fill = cast<linalg::FillOp>(op);
    auto outTy = dyn_cast<RankedTensorType>(fill.result().getType());
    if (!outTy)
      return {};
    return makeParallelIters(outTy.getRank());
  }

  SmallVector<shard::ReductionKind>
  getReductionLoopIteratorKinds(Operation *) const {
    return {};
  }

  FailureOr<shard::ShardingOption>
  getShardingOption(Operation *op, ArrayRef<shard::Sharding> operandShardings,
                    ArrayRef<shard::Sharding> resultShardings) const {
    // operandShardings[0] = value (scalar, always replicated — ignore)
    // operandShardings[1] = init tensor
    if (operandShardings.size() >= 2 && operandShardings[1])
      return makeValueShardingOption(operandShardings[1]);

    if (!resultShardings.empty() && resultShardings[0])
      return makeValueShardingOption(resultShardings[0]);

    return shard::ShardingOption::makeEmpty();
  }

  FailureOr<std::vector<shard::Sharding>>
  getShardingAnnotations(Operation *op,
                         const shard::ShardingOption &opt) const {
    auto fill = cast<linalg::FillOp>(op);
    auto outTy = cast<RankedTensorType>(fill.result().getType());

    shard::Sharding tensorSharding =
        fromShardingOption(op, opt, outTy.getRank());

    std::vector<shard::Sharding> res;
    res.resize(op->getNumOperands() + op->getNumResults(), shard::Sharding());
    // res[0] = value (scalar) -> replicated (empty Sharding)
    res[1] = tensorSharding; // init
    res[2] = tensorSharding; // result
    return res;
  }

  LogicalResult addShardingAnnotations(Operation *, OpBuilder &,
                                       const shard::ShardingOption &) const {
    return success();
  }

  LogicalResult partition(Operation *op, ArrayRef<Value> partitionedOperands,
                          ArrayRef<shard::Sharding>, ArrayRef<shard::Sharding>,
                          IRMapping &partitionMap, SymbolTableCollection &,
                          OpBuilder &builder) const {
    return partitionByCloning(op, partitionedOperands, partitionMap, builder);
  }
};

struct TransposeShardingModel
    : public shard::ShardingInterface::ExternalModel<TransposeShardingModel,
                                                     linalg::TransposeOp> {
  SmallVector<AffineMap> getIndexingMaps(Operation *op) const {
    auto transpose = cast<linalg::TransposeOp>(op);
    auto inputTy = dyn_cast<ShapedType>(transpose.getInput().getType());
    auto outputTy = dyn_cast<ShapedType>(transpose.getInit().getType());
    if (!inputTy || !outputTy || !inputTy.hasRank() || !outputTy.hasRank())
      return {};

    MLIRContext *ctx = op->getContext();
    int64_t inRank = inputTy.getRank();
    int64_t outRank = outputTy.getRank();

    SmallVector<AffineExpr> inExprs;
    SmallVector<AffineExpr> outExprs;
    inExprs.reserve(inRank);
    outExprs.reserve(outRank);

    for (int64_t i = 0; i < inRank; ++i)
      inExprs.push_back(mlir::getAffineDimExpr(i, ctx));

    auto perm = transpose.getPermutation();
    for (int64_t i = 0; i < outRank; ++i)
      outExprs.push_back(mlir::getAffineDimExpr(perm[i], ctx));

    return {
        AffineMap::get(inRank, 0, inExprs, ctx),
        AffineMap::get(inRank, 0, outExprs, ctx),
    };
  }

  SmallVector<utils::IteratorType> getLoopIteratorTypes(Operation *op) const {
    auto transpose = cast<linalg::TransposeOp>(op);
    auto inputTy = dyn_cast<ShapedType>(transpose.getInput().getType());
    if (!inputTy || !inputTy.hasRank())
      return {};
    return makeParallelIters(inputTy.getRank());
  }

  SmallVector<shard::ReductionKind>
  getReductionLoopIteratorKinds(Operation *) const {
    return {};
  }

  FailureOr<shard::ShardingOption>
  getShardingOption(Operation *op, ArrayRef<shard::Sharding> operandShardings,
                    ArrayRef<shard::Sharding> resultShardings) const {
    auto transpose = cast<linalg::TransposeOp>(op);
    auto perm = transpose.getPermutation();

    if (!operandShardings.empty() && operandShardings[0]) {
      auto arr = toFixedRankShardingArray(
          operandShardings[0],
          cast<ShapedType>(transpose.getInput().getType()).getRank());
      return makeShardingOptionFromAxes(permuteShardingArray(arr, perm),
                                        operandShardings[0].getGridAttr());
    }

    if (!resultShardings.empty() && resultShardings[0]) {
      auto arr = toFixedRankShardingArray(
          resultShardings[0],
          cast<ShapedType>(transpose.getResult()[0].getType()).getRank());
      return makeShardingOptionFromAxes(inversePermuteShardingArray(arr, perm),
                                        resultShardings[0].getGridAttr());
    }

    return shard::ShardingOption::makeEmpty();
  }

  FailureOr<std::vector<shard::Sharding>>
  getShardingAnnotations(Operation *op,
                         const shard::ShardingOption &opt) const {
    auto transpose = cast<linalg::TransposeOp>(op);
    auto inputTy = cast<ShapedType>(transpose.getInput().getType());
    auto resultTy = cast<ShapedType>(transpose.getResult()[0].getType());

    std::vector<shard::Sharding> res;
    res.resize(op->getNumOperands() + op->getNumResults(), shard::Sharding());

    shard::Sharding resultSharding =
        fromShardingOption(op, opt, resultTy.getRank());
    res[1] = resultSharding;

    auto resultArr =
        toFixedRankShardingArray(resultSharding, resultTy.getRank());
    auto inputArr =
        inversePermuteShardingArray(resultArr, transpose.getPermutation());
    auto inputOpt = makeShardingOptionFromAxes(std::move(inputArr),
                                               resultSharding.getGridAttr());
    res[0] = succeeded(inputOpt)
                 ? fromShardingOption(op, *inputOpt, inputTy.getRank())
                 : shard::Sharding();

    return res;
  }

  LogicalResult addShardingAnnotations(Operation *, OpBuilder &,
                                       const shard::ShardingOption &) const {
    return success();
  }

  LogicalResult partition(Operation *op, ArrayRef<Value> partitionedOperands,
                          ArrayRef<shard::Sharding>, ArrayRef<shard::Sharding>,
                          IRMapping &partitionMap, SymbolTableCollection &,
                          OpBuilder &builder) const {
    return partitionByCloning(op, partitionedOperands, partitionMap, builder);
  }
};

struct ReduceShardingModel
    : public shard::ShardingInterface::ExternalModel<ReduceShardingModel,
                                                     linalg::ReduceOp> {
  SmallVector<AffineMap> getIndexingMaps(Operation *) const { return {}; }

  SmallVector<utils::IteratorType> getLoopIteratorTypes(Operation *) const {
    return {};
  }

  SmallVector<shard::ReductionKind>
  getReductionLoopIteratorKinds(Operation *) const {
    return {};
  }

  FailureOr<shard::ShardingOption>
  getShardingOption(Operation *op, ArrayRef<shard::Sharding> operandShardings,
                    ArrayRef<shard::Sharding> resultShardings) const {
    auto reduce = cast<linalg::ReduceOp>(op);
    auto inputTy = dyn_cast<ShapedType>(reduce.getInputs()[0].getType());
    auto resultTy = dyn_cast<ShapedType>(reduce.getResults()[0].getType());
    if (!inputTy || !resultTy || !inputTy.hasRank() || !resultTy.hasRank())
      return shard::ShardingOption::makeEmpty();

    SmallVector<int64_t> dims;
    for (int64_t d : reduce.getDimensions())
      dims.push_back(d);

    if (!operandShardings.empty() && operandShardings[0]) {
      auto inArr =
          toFixedRankShardingArray(operandShardings[0], inputTy.getRank());
      auto outArr = projectReduceInputToOutput(inArr, dims);
      return makeShardingOptionFromAxes(outArr,
                                        operandShardings[0].getGridAttr());
    }

    if (!resultShardings.empty() && resultShardings[0]) {
      auto outArr =
          toFixedRankShardingArray(resultShardings[0], resultTy.getRank());
      auto inArr = expandReduceOutputToInput(outArr, inputTy.getRank(), dims);
      return makeShardingOptionFromAxes(inArr,
                                        resultShardings[0].getGridAttr());
    }

    return shard::ShardingOption::makeEmpty();
  }

  FailureOr<std::vector<shard::Sharding>>
  getShardingAnnotations(Operation *op,
                         const shard::ShardingOption &opt) const {
    std::vector<shard::Sharding> res;
    res.resize(op->getNumOperands() + op->getNumResults(), shard::Sharding());

    auto reduce = cast<linalg::ReduceOp>(op);
    auto inputTy = cast<ShapedType>(reduce.getInputs()[0].getType());
    auto resultTy = cast<ShapedType>(reduce.getResults()[0].getType());
    SmallVector<int64_t> dims;
    for (int64_t d : reduce.getDimensions())
      dims.push_back(d);

    shard::Sharding inputSharding =
        fromShardingOption(op, opt, inputTy.getRank());
    res[0] = inputSharding;

    auto inArr = toFixedRankShardingArray(inputSharding, inputTy.getRank());
    auto outArr = projectReduceInputToOutput(inArr, dims);
    auto outOpt = makeShardingOptionFromAxes(std::move(outArr),
                                             inputSharding.getGridAttr());
    res[1] = succeeded(outOpt)
                 ? fromShardingOption(op, *outOpt, resultTy.getRank())
                 : shard::Sharding();

    return res;
  }

  LogicalResult addShardingAnnotations(Operation *, OpBuilder &,
                                       const shard::ShardingOption &) const {
    return success();
  }

  LogicalResult partition(Operation *op, ArrayRef<Value> partitionedOperands,
                          ArrayRef<shard::Sharding>, ArrayRef<shard::Sharding>,
                          IRMapping &partitionMap, SymbolTableCollection &,
                          OpBuilder &builder) const {
    return partitionByCloning(op, partitionedOperands, partitionMap, builder);
  }
};

} // namespace

//===----------------------------------------------------------------------===//
// Registration
//===----------------------------------------------------------------------===//

namespace mlir {
namespace hexagon {

/// Register all external sharding interface models used by the NSP pipeline.
/// This must be called during compiler initialization (DialectRegistry setup).
void registerNSPShardInterfaceModels(DialectRegistry &registry) {
  // Memref boundaries / structural ops.
  registry.addExtension(+[](MLIRContext *ctx, memref::MemRefDialect *dialect) {
    (void)dialect;
    memref::ReinterpretCastOp::attachInterface<ReinterpretCastShardingModel>(
        *ctx);
    memref::AllocOp::attachInterface<AllocShardingModel>(*ctx);
    memref::CopyOp::attachInterface<CopyShardingModel>(*ctx);

    // View-like memref op: sharding-transparent (dynamic sizes/offsets make
    // a precise model complex; treat as opaque boundary for propagation).
    memref::SubViewOp::attachInterface<NoShardingModel<memref::SubViewOp>>(
        *ctx);
    memref::CastOp::attachInterface<NoShardingModel<memref::CastOp>>(*ctx);

    // Scalar/elementwise store: sharding-transparent. The store writes a
    // single computed value (e.g. a scalar boolean from new_ones) to a
    // single-element buffer; no sharding dimension exists.
    memref::StoreOp::attachInterface<NoShardingModel<memref::StoreOp>>(*ctx);

    // Pointer/metadata extraction: sharding-transparent.
    memref::ExtractAlignedPointerAsIndexOp::attachInterface<
        NoShardingModel<memref::ExtractAlignedPointerAsIndexOp>>(*ctx);
  });

  // Bufferization boundaries.
  registry.addExtension(
      +[](MLIRContext *ctx, bufferization::BufferizationDialect *dialect) {
        (void)dialect;
        bufferization::AllocTensorOp::attachInterface<AllocTensorShardingModel>(
            *ctx);
        bufferization::ToTensorOp::attachInterface<ToTensorShardingModel>(*ctx);
        bufferization::ToBufferOp::attachInterface<ToBufferShardingModel>(*ctx);
        // Terminal tensor-to-buffer sink: treated as a hard propagation
        // boundary in NSPShardingPropagationPass (skipped via early return).
        // Register NoShardingModel so that the MLIR verifier does not reject
        // the op for missing interface when it encounters it during
        // verification passes that run before our custom propagation guard
        // fires.
        bufferization::MaterializeInDestinationOp::attachInterface<
            NoShardingModel<bufferization::MaterializeInDestinationOp>>(*ctx);
      });

  // Tensor view-like ops.
  registry.addExtension(+[](MLIRContext *ctx, tensor::TensorDialect *dialect) {
    (void)dialect;
    tensor::ExpandShapeOp::attachInterface<ExpandShapeShardingModel>(*ctx);
    tensor::CollapseShapeOp::attachInterface<CollapseShapeShardingModel>(*ctx);
    // Slice / empty: sharding-transparent for propagation purposes.
    // extract_slice produces a ranked tensor but its offset/size/stride
    // operands are scalars; treat as a propagation boundary (no-op model).
    tensor::ExtractSliceOp::attachInterface<
        NoShardingModel<tensor::ExtractSliceOp>>(*ctx);
    tensor::EmptyOp::attachInterface<ResultOnlyShardingModel<tensor::EmptyOp>>(
        *ctx);
  });

  // Linalg structural ops (Transpose, Reduce & Fill)
  registry.addExtension(+[](MLIRContext *ctx, linalg::LinalgDialect *dialect) {
    (void)dialect;
    linalg::TransposeOp::attachInterface<TransposeShardingModel>(*ctx);
    linalg::ReduceOp::attachInterface<ReduceShardingModel>(*ctx);
    linalg::FillOp::attachInterface<FillShardingModel>(*ctx);
  });

  // Affine: load/store/apply are scalar address/index computations used in
  // vectorized kernels after bufferization. They carry no tensor sharding
  // semantics; treat as sharding-transparent so propagation continues past
  // them.
  registry.addExtension(+[](MLIRContext *ctx, affine::AffineDialect *dialect) {
    (void)dialect;
    affine::AffineLoadOp::attachInterface<
        NoShardingModel<affine::AffineLoadOp>>(*ctx);
    affine::AffineStoreOp::attachInterface<
        NoShardingModel<affine::AffineStoreOp>>(*ctx);
    affine::AffineApplyOp::attachInterface<
        NoShardingModel<affine::AffineApplyOp>>(*ctx);
  });

  // Control-flow (modeled as sharding-transparent for now).
  registry.addExtension(+[](MLIRContext *ctx, scf::SCFDialect *dialect) {
    (void)dialect;
    scf::ForOp::attachInterface<NoShardingModel<scf::ForOp>>(*ctx);
    scf::YieldOp::attachInterface<NoShardingModel<scf::YieldOp>>(*ctx);
    scf::IfOp::attachInterface<NoShardingModel<scf::IfOp>>(*ctx);
  });

  // Arith: mix of scalar and tensor elementwise ops.
  registry.addExtension(+[](MLIRContext *ctx, arith::ArithDialect *dialect) {
    (void)dialect;

    // Constants may produce tensors; accept proposed result sharding.
    arith::ConstantOp::attachInterface<
        ResultOnlyShardingModel<arith::ConstantOp>>(*ctx);

    // Casts / loop-bound plumbing ops (scalar/control oriented).
    arith::IndexCastOp::attachInterface<NoShardingModel<arith::IndexCastOp>>(
        *ctx);

    // Scalar integer comparison / min / max / bit ops used for index/mask
    // calculations in fused kernels — sharding-transparent.
    arith::CmpIOp::attachInterface<NoShardingModel<arith::CmpIOp>>(*ctx);
    arith::CmpFOp::attachInterface<NoShardingModel<arith::CmpFOp>>(*ctx);
    arith::MinSIOp::attachInterface<NoShardingModel<arith::MinSIOp>>(*ctx);
    arith::MaxSIOp::attachInterface<NoShardingModel<arith::MaxSIOp>>(*ctx);
    arith::MinUIOp::attachInterface<NoShardingModel<arith::MinUIOp>>(*ctx);
    arith::MaxUIOp::attachInterface<NoShardingModel<arith::MaxUIOp>>(*ctx);
    arith::AndIOp::attachInterface<NoShardingModel<arith::AndIOp>>(*ctx);
    arith::OrIOp::attachInterface<NoShardingModel<arith::OrIOp>>(*ctx);
    arith::XOrIOp::attachInterface<NoShardingModel<arith::XOrIOp>>(*ctx);
    arith::SelectOp::attachInterface<NoShardingModel<arith::SelectOp>>(*ctx);
    arith::ExtSIOp::attachInterface<NoShardingModel<arith::ExtSIOp>>(*ctx);
    arith::ExtUIOp::attachInterface<NoShardingModel<arith::ExtUIOp>>(*ctx);
    arith::TruncIOp::attachInterface<NoShardingModel<arith::TruncIOp>>(*ctx);
    arith::TruncFOp::attachInterface<NoShardingModel<arith::TruncFOp>>(*ctx);
    arith::SIToFPOp::attachInterface<NoShardingModel<arith::SIToFPOp>>(*ctx);
    arith::FPToSIOp::attachInterface<NoShardingModel<arith::FPToSIOp>>(*ctx);
    arith::UIToFPOp::attachInterface<NoShardingModel<arith::UIToFPOp>>(*ctx);
    arith::FPToUIOp::attachInterface<NoShardingModel<arith::FPToUIOp>>(*ctx);
    arith::ShLIOp::attachInterface<NoShardingModel<arith::ShLIOp>>(*ctx);
    arith::ShRSIOp::attachInterface<NoShardingModel<arith::ShRSIOp>>(*ctx);
    arith::ShRUIOp::attachInterface<NoShardingModel<arith::ShRUIOp>>(*ctx);
    arith::RemSIOp::attachInterface<NoShardingModel<arith::RemSIOp>>(*ctx);
    arith::RemUIOp::attachInterface<NoShardingModel<arith::RemUIOp>>(*ctx);
    arith::DivSIOp::attachInterface<NoShardingModel<arith::DivSIOp>>(*ctx);
    arith::DivUIOp::attachInterface<NoShardingModel<arith::DivUIOp>>(*ctx);
    arith::NegFOp::attachInterface<NoShardingModel<arith::NegFOp>>(*ctx);
    arith::ExtFOp::attachInterface<NoShardingModel<arith::ExtFOp>>(*ctx);

    // Elementwise (works for tensors; becomes "empty" for scalars).
    arith::AddFOp::attachInterface<ElementwiseShardingModel<arith::AddFOp>>(
        *ctx);
    arith::SubFOp::attachInterface<ElementwiseShardingModel<arith::SubFOp>>(
        *ctx);
    arith::MulFOp::attachInterface<ElementwiseShardingModel<arith::MulFOp>>(
        *ctx);
    arith::DivFOp::attachInterface<ElementwiseShardingModel<arith::DivFOp>>(
        *ctx);

    arith::AddIOp::attachInterface<ElementwiseShardingModel<arith::AddIOp>>(
        *ctx);
    arith::SubIOp::attachInterface<ElementwiseShardingModel<arith::SubIOp>>(
        *ctx);
    arith::MulIOp::attachInterface<ElementwiseShardingModel<arith::MulIOp>>(
        *ctx);
  });

  // Math: Commonly used ops: exp/tanh/erf
  registry.addExtension(+[](MLIRContext *ctx, math::MathDialect *dialect) {
    (void)dialect;
    math::ExpOp::attachInterface<ElementwiseShardingModel<math::ExpOp>>(*ctx);
    math::TanhOp::attachInterface<ElementwiseShardingModel<math::TanhOp>>(*ctx);
    math::ErfOp::attachInterface<ElementwiseShardingModel<math::ErfOp>>(*ctx);
  });

  // LLVM dialect ops that should be ignored by sharding propagation.
  registry.addExtension(+[](MLIRContext *ctx, LLVM::LLVMDialect *dialect) {
    (void)dialect;

    // External/runtime call boundary: do not propagate sharding through it.
    LLVM::CallOp::attachInterface<NoShardingModel<LLVM::CallOp>>(*ctx);

    // Pointer/Integer conversion ops: metadata/address plumbing only
    LLVM::IntToPtrOp::attachInterface<NoShardingModel<LLVM::IntToPtrOp>>(*ctx);
    LLVM::PtrToIntOp::attachInterface<NoShardingModel<LLVM::PtrToIntOp>>(*ctx);
  });

  // Builtin dialect: type-plumbing cast produced by conversion frameworks.
  // It carries no compute semantics; treat as a sharding-transparent boundary.
  registry.addExtension(+[](MLIRContext *ctx, BuiltinDialect *dialect) {
    (void)dialect;
    UnrealizedConversionCastOp::attachInterface<
        NoShardingModel<UnrealizedConversionCastOp>>(*ctx);
  });
}

} // namespace hexagon
} // namespace mlir
