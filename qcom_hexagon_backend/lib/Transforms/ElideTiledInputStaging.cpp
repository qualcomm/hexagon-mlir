//===- ElideTiledInputStaging.cpp - Elide DDR input staging ---------------===//
//
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause.
//
//===----------------------------------------------------------------------===//
//
// The Triton frontend lowers masked loads into a padded DDR staging buffer
// (called an input snapshot here). It fills the buffer with padding when
// needed, copies the valid source elements into it, and exposes it as a tensor.
// Simplified IR, with %dst_view selecting the valid region of %stage:
//
//   %stage = memref.alloc() : memref<8x64xf32>
//   scf.if %partial {
//     linalg.fill ins(%pad) outs(%stage)
//   }
//   memref.copy %src_view, %dst_view
//   %tensor = bufferization.to_tensor %stage restrict
//
// VTCMTiling then copies each input tile from this staging buffer into VTCM:
//
//   Source --> DDR staging --> VTCM tile
//
// InputStagingElision::tryCreateTile() recognizes this pattern during VTCM
// promotion and constructs padded tiles directly from the original source:
//
//   Source --> VTCM tile
//
// It uses tensor::bubbleUpPadSlice to find the valid tile region and upstream
// bufferization to materialize the tile in VTCM. Boundary tiles are filled with
// padding and receive only the valid elements. Full tiles use a static-shaped
// copy, preserving the opportunity for downstream DMA lowering.
//
// Before delaying the source read, alias and memory-effect analysis check that
// intervening operations cannot write to or free the source. Unsupported
// control flow is rejected. Profitability checks keep staging for shared inputs
// and for inputs whose tiles would repeatedly read the same source region.
//
// After promotion, eraseUnusedInputSnapshots() removes staging allocations and
// their initialization once their tensor results have no remaining uses.
//
//===----------------------------------------------------------------------===//

#include "hexagon/Transforms/ElideTiledInputStaging.h"
#include "hexagon/Common/Common.h"
#include "mlir/Analysis/AliasAnalysis.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/BufferizableOpInterface.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Tensor/IR/TensorTilingInterfaceImpl.h"
#include "mlir/Dialect/Tensor/Utils/Utils.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Dominance.h"
#include "llvm/ADT/ScopeExit.h"

using namespace mlir;

namespace {
static bool hasSingleUseChain(Value tensor) {
  while (tensor.hasOneUse()) {
    auto slice = tensor.getDefiningOp<tensor::ExtractSliceOp>();
    if (!slice)
      return true;
    tensor = slice.getSource();
  }
  return false;
}

static bool isTiledInputElisionProfitable(AffineMap map,
                                          ArrayRef<int64_t> fullLoopRanges,
                                          ArrayRef<int64_t> tileRanges) {
  if (!map.isProjectedPermutation(true))
    return false;
  // Keep staging if tiling a broadcast dimension would repeat source reads.
  for (auto [dim, size] : llvm::enumerate(fullLoopRanges))
    if (!map.isFunctionOfDim(dim) &&
        (ShapedType::isDynamic(size) || size != tileRanges[dim]))
      return false;
  return true;
}

static bool isDDR(MemRefType type) {
  Attribute space = type.getMemorySpace();
  return !space ||
         (isa<IntegerAttr>(space) && cast<IntegerAttr>(space).getInt() == 0);
}

static bool isConstant(OpFoldResult value, int64_t expected) {
  return getConstantIntValue(value) == expected;
}

static bool isSupportedInput(MemRefType type) {
  SmallVector<int64_t> strides;
  int64_t offset;
  return succeeded(type.getStridesAndOffset(strides, offset)) &&
         ((type.getRank() == 1 && strides[0] == 1) || type.getRank() == 2);
}

// Match the OR of partial-dimension tests emitted for a rectangular mask.
static bool isPaddingGuard(Value condition, ArrayRef<OpFoldResult> valid,
                           ArrayRef<int64_t> shape) {
  SmallVector<bool> covered(shape.size(), false);
  SmallVector<Value> worklist{condition};
  while (!worklist.empty()) {
    Value value = worklist.pop_back_val();
    if (auto either = value.getDefiningOp<arith::OrIOp>()) {
      worklist.append({either.getLhs(), either.getRhs()});
      continue;
    }
    if (isConstant(value, 0))
      continue;
    auto cmp = value.getDefiningOp<arith::CmpIOp>();
    bool matched = false;
    for (unsigned d = 0; d < shape.size(); ++d)
      if (cmp && cmp.getPredicate() == arith::CmpIPredicate::slt &&
          isEqualConstantIntOrValue(cmp.getLhs(), valid[d]) &&
          isConstant(cmp.getRhs(), shape[d])) {
        covered[d] = true;
        matched = true;
      }
    if (!matched)
      return false;
  }
  for (unsigned d = 0; d < shape.size(); ++d)
    if (!covered[d] && !isConstant(valid[d], shape[d]))
      return false;
  return true;
}

// Only sequential structured control flow is supported. In particular, do
// not delay a staged read into async.execute or a parallel region.
static Operation *ancestorInBlock(Operation *op, Block *block) {
  while (op && op->getBlock() != block) {
    op = op->getParentOp();
    if (!isa_and_nonnull<scf::ForOp, scf::IfOp>(op))
      return nullptr;
  }
  return op;
}

static bool mayChangeSource(Operation *op, Value source,
                            AliasAnalysis &aliases) {
  auto effects = getEffectsRecursively(op);
  if (!effects)
    return true;
  for (const MemoryEffects::EffectInstance &effect : *effects) {
    if (!isa<MemoryEffects::Write, MemoryEffects::Free>(effect.getEffect()))
      continue;
    if (!effect.getValue() || !aliases.alias(source, effect.getValue()).isNo())
      return true;
  }
  return false;
}

// Match the frontend's padded input copy independently of its consumer.
struct InputSnapshot {
  memref::CopyOp copy;
  linalg::FillOp fill;
  scf::IfOp fillGuard;
  SmallVector<memref::SubViewOp> views;
  SmallVector<bufferization::ToTensorOp> tensors;
  SmallVector<OpFoldResult> valid;
};

static std::optional<InputSnapshot> inputSnapshot(memref::AllocOp alloc) {
  auto type = alloc.getType();
  if (!type.hasStaticShape() || !isDDR(type) ||
      !type.getLayout().isIdentity() || type.getRank() < 1 ||
      type.getRank() > 2)
    return std::nullopt;
  InputSnapshot s;
  for (Operation *user : alloc->getUsers()) {
    if (auto tensor = dyn_cast<bufferization::ToTensorOp>(user)) {
      if (!tensor.getRestrict())
        return std::nullopt;
      s.tensors.push_back(tensor);
      continue;
    }
    if (auto fill = dyn_cast<linalg::FillOp>(user)) {
      if (s.fill || fill.getOutputs()[0] != alloc)
        return std::nullopt;
      s.fill = fill;
      continue;
    }
    if (auto view = dyn_cast<memref::SubViewOp>(user)) {
      if (!view->hasOneUse() || view.getType().getRank() != type.getRank() ||
          !llvm::all_of(view.getMixedOffsets(),
                        [](OpFoldResult v) { return isConstant(v, 0); }) ||
          !llvm::all_of(view.getMixedStrides(),
                        [](OpFoldResult v) { return isConstant(v, 1); }))
        return std::nullopt;
      s.views.push_back(view);
      user = *view->getUsers().begin();
      s.valid = view.getMixedSizes();
    }
    auto copy = dyn_cast<memref::CopyOp>(user);
    if (!copy || s.copy || copy.getSource() == alloc ||
        (copy.getTarget() != alloc &&
         !llvm::is_contained(
             s.views, copy.getTarget().getDefiningOp<memref::SubViewOp>())))
      return std::nullopt;
    s.copy = copy;
  }
  if (!s.copy || s.copy->getBlock() != alloc->getBlock())
    return std::nullopt;
  auto source = dyn_cast<MemRefType>(s.copy.getSource().getType());
  if (!source || source.getRank() != type.getRank() ||
      !isSupportedInput(source))
    return std::nullopt;
  if (s.valid.empty())
    for (int64_t n : type.getShape())
      s.valid.push_back(
          IntegerAttr::get(IndexType::get(alloc.getContext()), n));
  if (s.fill) {
    Operation *fillTop = s.fill;
    if (s.fill->getBlock() != alloc->getBlock()) {
      auto guard = dyn_cast<scf::IfOp>(s.fill->getParentOp());
      if (!guard || guard->getBlock() != alloc->getBlock() ||
          guard.getNumResults() || !guard.getElseRegion().empty() ||
          guard.thenBlock()->getOperations().size() != 2 ||
          !isPaddingGuard(guard.getCondition(), s.valid, type.getShape()))
        return std::nullopt;
      s.fillGuard = guard;
      fillTop = guard;
    }
    if (!fillTop->isBeforeInBlock(s.copy))
      return std::nullopt;
  } else {
    for (int64_t d = 0; d < type.getRank(); ++d)
      if (!isConstant(s.valid[d], type.getDimSize(d)))
        return std::nullopt;
  }
  return s;
}

static Value directInputTile(IRRewriter &b, Value tensor,
                             ArrayRef<Operation *> tileLoops) {
  auto type = dyn_cast<RankedTensorType>(tensor.getType());
  if (!type || !type.hasStaticShape() || type.getRank() < 1 ||
      type.getRank() > 2)
    return {};
  SmallVector<tensor::ExtractSliceOp> slices;
  Value base = tensor;
  while (auto slice = base.getDefiningOp<tensor::ExtractSliceOp>()) {
    if (slice.getSourceType().getRank() != type.getRank() ||
        !llvm::all_of(slice.getMixedStrides(),
                      [](OpFoldResult v) { return isConstant(v, 1); }))
      return {};
    slices.push_back(slice);
    base = slice.getSource();
  }
  auto bridge = base.getDefiningOp<bufferization::ToTensorOp>();
  if (!bridge)
    return {};
  auto alloc = bridge.getBuffer().getDefiningOp<memref::AllocOp>();
  if (!alloc)
    return {};
  auto snapshot = inputSnapshot(alloc);
  if (!snapshot || llvm::count_if(snapshot->tensors,
                                  [](auto t) { return !t->use_empty(); }) != 1)
    return {};
  Operation *point = &*b.getInsertionPoint();
  auto fn = point->getParentOfType<func::FuncOp>();
  if (!fn)
    return {};
  DominanceInfo dominance(fn);
  if (snapshot->fill &&
      !dominance.dominates(snapshot->fill.getInputs()[0], point))
    return {};
  Operation *last = ancestorInBlock(point, snapshot->copy->getBlock());
  if (!last || !snapshot->copy->isBeforeInBlock(last))
    return {};
  for (Operation *op = point; op->getBlock() != snapshot->copy->getBlock();
       op = op->getParentOp()) {
    auto loop = dyn_cast<scf::ForOp>(op->getParentOp());
    if (!loop || llvm::is_contained(tileLoops, loop.getOperation()))
      continue;
    if (auto trips = loop.getStaticTripCount(); trips && trips->ule(1))
      continue;
    return {};
  }
  AliasAnalysis aliases(fn);
  for (Operation *op = snapshot->copy->getNextNode();; op = op->getNextNode()) {
    if (mayChangeSource(op, snapshot->copy.getSource(), aliases))
      return {};
    if (op == last)
      break;
  }
  Location loc = point->getLoc();
  Value zero = arith::ConstantIndexOp::create(b, loc, 0);
  SmallVector<OpFoldResult> offsets(type.getRank(), zero), sizes;
  for (auto slice : slices)
    for (int64_t d = 0; d < type.getRank(); ++d)
      offsets[d] =
          arith::AddIOp::create(b, loc, cast<Value>(offsets[d]),
                                getValueOrCreateConstantIndexOp(
                                    b, loc, slice.getMixedOffsets()[d]))
              .getResult();
  for (int64_t size : type.getShape())
    sizes.push_back(b.getIndexAttr(size));
  Value padding = snapshot->fill
                      ? snapshot->fill.getInputs()[0]
                      : arith::ConstantOp::create(
                            b, loc, b.getZeroAttr(type.getElementType()));
  auto sourceType = cast<MemRefType>(snapshot->copy.getSource().getType());
  auto source = bufferization::ToTensorOp::create(
      b, loc,
      RankedTensorType::get(sourceType.getShape(), type.getElementType()),
      snapshot->copy.getSource(), false, false);
  auto rollback = llvm::scope_exit([&] {
    b.setInsertionPoint(point);
    while (point->getPrevNode() != source.getOperation())
      b.eraseOp(point->getPrevNode());
    b.eraseOp(source);
  });
  auto paddedType =
      RankedTensorType::get(alloc.getType().getShape(), type.getElementType());
  auto padded =
      tensor::createPadHighOp(paddedType, source, padding, false, loc, b);
  // Zero-sized slices are immediately bufferized below; guard their copies.
  auto tiled = tensor::bubbleUpPadSlice(b, padded, offsets, sizes,
                                        /*generateZeroSliceGuard=*/false);
  if (failed(tiled))
    return {};
  b.eraseOp(padded);

  linalg::BufferizeToAllocationOptions options;
  Attribute space = b.getI64IntegerAttr(hexagon::VTCM_ADDRESS_SPACE);
  Value tile;
  if (auto generate = dyn_cast<tensor::GenerateOp>(tiled->tiledOps.front())) {
    auto dest = linalg::rewriteInDestinationPassingStyle(b, generate);
    if (failed(dest))
      return {};
    tile = linalg::bufferizeToAllocation(b, options, *dest, space);
    if (!tile)
      return {};
  } else {
    auto pad = cast<tensor::PadOp>(tiled->tiledOps.front());
    auto slice = pad.getSource().getDefiningOp<tensor::ExtractSliceOp>();
    b.setInsertionPoint(pad);
    Value partial, nonempty;
    for (auto [high, count] :
         llvm::zip(pad.getMixedHighPad(), slice.getMixedSizes())) {
      Value shortDim = arith::CmpIOp::create(
          b, loc, arith::CmpIPredicate::ne,
          getValueOrCreateConstantIndexOp(b, loc, high), zero);
      Value positive = arith::CmpIOp::create(
          b, loc, arith::CmpIPredicate::sgt,
          getValueOrCreateConstantIndexOp(b, loc, count), zero);
      partial =
          partial ? arith::OrIOp::create(b, loc, partial, shortDim) : shortDim;
      nonempty = nonempty ? arith::AndIOp::create(b, loc, nonempty, positive)
                          : positive;
    }
    bufferization::BufferizationOptions bufferOptions;
    bufferization::BufferizationState state;
    b.setInsertionPoint(slice);
    if (failed(
            cast<bufferization::BufferizableOpInterface>(slice.getOperation())
                .bufferize(b, bufferOptions, state)))
      return {};
    // bubbleUpPadSlice may leave a cast from a dynamic shape to this tile
    // shape.
    pad.getResult().setType(type);
    tile = linalg::bufferizeToAllocation(b, options, pad, space);

    linalg::FillOp fill;
    bufferization::MaterializeInDestinationOp copy;
    for (Operation *op = tile.getDefiningOp()->getNextNode(); op != point;
         op = op->getNextNode()) {
      if (auto f = dyn_cast<linalg::FillOp>(op))
        fill = f;
      if (auto c = dyn_cast<bufferization::MaterializeInDestinationOp>(op))
        copy = c;
    }
    b.setInsertionPoint(point);
    auto boundary = scf::IfOp::create(b, loc, partial, true);
    if (fill)
      fill->moveBefore(boundary.thenBlock()->getTerminator());
    b.setInsertionPoint(boundary.thenBlock()->getTerminator());
    auto guard = scf::IfOp::create(b, loc, nonempty, false);
    copy->moveBefore(guard.thenBlock()->getTerminator());
    b.setInsertionPoint(copy);
    if (failed(copy.bufferize(b, bufferOptions, state)))
      return {};
    b.setInsertionPointToStart(boundary.elseBlock());
    // Preserve static interior copies for the existing vector/DMA lowering.
    SmallVector<OpFoldResult> strides(type.getRank(), b.getIndexAttr(1));
    Value full = memref::SubViewOp::create(b, loc, snapshot->copy.getSource(),
                                           offsets, sizes, strides);
    memref::CopyOp::create(b, loc, full, tile);
  }
  b.setInsertionPoint(point);
  rollback.release();
  return bufferization::ToTensorOp::create(b, loc, type, tile, true, true);
}

static void eraseUnusedSnapshots(func::FuncOp fn, IRRewriter &b) {
  SmallVector<memref::AllocOp> allocs;
  fn.walk([&](memref::AllocOp op) { allocs.push_back(op); });
  for (auto alloc : allocs) {
    auto s = inputSnapshot(alloc);
    if (!s || llvm::any_of(s->tensors, [](auto t) { return !t->use_empty(); }))
      continue;
    for (auto t : s->tensors)
      b.eraseOp(t);
    b.eraseOp(s->copy);
    if (s->fillGuard)
      b.eraseOp(s->fillGuard);
    else if (s->fill)
      b.eraseOp(s->fill);
    for (auto v : s->views)
      b.eraseOp(v);
    b.eraseOp(alloc);
  }
}

} // namespace

mlir::hexagon::InputStagingElision::InputStagingElision(linalg::GenericOp op)
    : fullLoopRanges(op.getStaticLoopRanges()) {
  // Capture eligibility before tiling introduces temporary consumers.
  for (Value operand : op->getOperands())
    eligibleOperands.push_back(hasSingleUseChain(operand));
}

void mlir::hexagon::InputStagingElision::updateForTiling(
    linalg::TiledLinalgOp &tiledOp) {
  auto op = cast<linalg::GenericOp>(tiledOp.op.getOperation());
  auto tileRanges = op.getStaticLoopRanges();
  for (OpOperand &operand : op->getOpOperands()) {
    unsigned idx = operand.getOperandNumber();
    eligibleOperands[idx] =
        eligibleOperands[idx] &&
        isTiledInputElisionProfitable(op.getMatchingIndexingMap(&operand),
                                      fullLoopRanges, tileRanges);
  }
  tileLoops.assign(tiledOp.loops.begin(), tiledOp.loops.end());
}

Value mlir::hexagon::InputStagingElision::tryCreateTile(
    IRRewriter &rewriter, OpOperand &operand) const {
  if (!eligibleOperands[operand.getOperandNumber()])
    return {};
  return directInputTile(rewriter, operand.get(), tileLoops);
}

void mlir::hexagon::eraseUnusedInputSnapshots(func::FuncOp func,
                                              IRRewriter &b) {
  eraseUnusedSnapshots(func, b);
}
