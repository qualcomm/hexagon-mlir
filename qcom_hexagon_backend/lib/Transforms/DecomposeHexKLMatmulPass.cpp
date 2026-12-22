//===-- DecomposeHexKLMatmulPass.cpp - Decompose hexkl.matmul to micro ops ===//
//
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause.
// For more license information:
//   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
//
//===----------------------------------------------------------------------===//
//
// Patterns to decompose hexkl::MatmulOp into hexkl micro HMX operations.
// This pass implements the tiling strategy from hexkl_matmul_f16f16_f32.
//
//===----------------------------------------------------------------------===//

#include "hexagon/Dialect/HexKL/IR/HexKLDialect.h"
#include "hexagon/Dialect/HexagonMem/IR/HexagonMemDialect.h"
#include "hexagon/Transforms/Transforms.h"
#include "mlir/Analysis/AliasAnalysis.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>

#define DEBUG_TYPE "decompose-hexkl-matmul"

#define DBGS() (llvm::dbgs() << '[' << DEBUG_TYPE << "] ")
#define DBG(X) LLVM_DEBUG(DBGS() << X << "\\n")

using namespace mlir;
using namespace hexagon;

#define GEN_PASS_DEF_DECOMPOSEHEXKLMATMUL
#define GEN_PASS_DEF_PREPAREHEXKLMATMUL
#include "hexagon/Transforms/Passes.h.inc"

namespace {

// In-place scale all f16 elements in vtcm[byteOffI32 .. byteOffI32+4096) by
// scaleFactor. Uses memref.view to reinterpret the i8 VTCM slice as f16.
static void insertF16ScaleLoop(OpBuilder &b, Location loc,
                               Value vtcm,       // memref<?xi8, 1:i32>
                               Value byteOffI32, // i32 byte offset into vtcm
                               float scaleFactor) {
  auto idxTy = b.getIndexType();
  auto i32Ty = b.getI32Type();
  auto f16Ty = b.getF16Type();
  auto vec32F16Ty = VectorType::get({32}, f16Ty);

  Value idx0 = arith::ConstantIndexOp::create(b, loc, 0);
  Value idx1 = arith::ConstantIndexOp::create(b, loc, 1);
  Value idx32 = arith::ConstantIndexOp::create(b, loc, 32);
  // Each VTCM tile is 4096 bytes = 2048 f16 elements.
  Value f16Elems = arith::ConstantIndexOp::create(b, loc, 2048);

  // Cast byte offset (i32) to index for memref.view.
  Value byteOff = arith::IndexCastOp::create(b, loc, idxTy, byteOffI32);

  // View the VTCM slice as a flat f16 buffer (address space 1 preserved).
  auto vtcmF16Ty = MemRefType::get({2048}, f16Ty, MemRefLayoutAttrInterface{},
                                   IntegerAttr::get(i32Ty, 1));
  Value vtcmF16 =
      memref::ViewOp::create(b, loc, vtcmF16Ty, vtcm, byteOff, ValueRange{});

  // Build scale vector.
  APFloat scaleAP((double)scaleFactor);
  bool lossy = false;
  scaleAP.convert(APFloat::IEEEhalf(), APFloat::rmNearestTiesToEven, &lossy);
  Value scaleVal =
      arith::ConstantOp::create(b, loc, FloatAttr::get(f16Ty, scaleAP));
  Value scaleVec = vector::BroadcastOp::create(b, loc, vec32F16Ty, scaleVal);
  Value pad = arith::ConstantOp::create(b, loc, FloatAttr::get(f16Ty, 0.0));

  // Loop: for ii = 0 to 2048 step 32 { subview → read → mulf → write }
  auto subviewTy = MemRefType::get(
      {ShapedType::kDynamic}, f16Ty,
      StridedLayoutAttr::get(b.getContext(), ShapedType::kDynamic,
                             {ShapedType::kDynamic}),
      IntegerAttr::get(i32Ty, 1));

  scf::ForOp::create(
      b, loc, idx0, f16Elems, idx32, ValueRange{},
      [&](OpBuilder &bb, Location loc2, Value ii, ValueRange) {
        Value sub = memref::SubViewOp::create(bb, loc2, subviewTy, vtcmF16,
                                              ValueRange{ii}, ValueRange{idx32},
                                              ValueRange{idx1});
        Value vec = vector::TransferReadOp::create(bb, loc2, vec32F16Ty, sub,
                                                   ValueRange{idx0}, pad);
        Value scaled = arith::MulFOp::create(bb, loc2, vec, scaleVec);
        vector::TransferWriteOp::create(bb, loc2, scaled, sub,
                                        ValueRange{idx0});
        scf::YieldOp::create(bb, loc2);
      });
}

// Scale a 2D f32 output in place after all f16 HMX tiles have been widened.
// Each transfer reads one row in vectors of 32. Transfer operations mask the
// final partial vector, so N does not need to be a multiple of 32. M is
// traversed with a scalar loop and may have any size.
static void insertF32OutputScaleLoop(OpBuilder &b, Location loc, Value output,
                                     float scaleFactor) {
  auto f32Ty = b.getF32Type();
  auto vec32F32Ty = VectorType::get({32}, f32Ty);

  Value idx0 = arith::ConstantIndexOp::create(b, loc, 0);
  Value idx1 = arith::ConstantIndexOp::create(b, loc, 1);
  Value idx32 = arith::ConstantIndexOp::create(b, loc, 32);
  Value dimM = memref::DimOp::create(b, loc, output, idx0);
  Value dimN = memref::DimOp::create(b, loc, output, idx1);

  APFloat scaleAP(scaleFactor);
  Value scaleVal =
      arith::ConstantOp::create(b, loc, FloatAttr::get(f32Ty, scaleAP));
  Value scaleVec = vector::BroadcastOp::create(b, loc, vec32F32Ty, scaleVal);
  Value zero = arith::ConstantOp::create(b, loc, FloatAttr::get(f32Ty, 0.0));

  scf::ForOp::create(
      b, loc, idx0, dimM, idx1, ValueRange{},
      [&](OpBuilder &rowBuilder, Location rowLoc, Value row, ValueRange) {
        scf::ForOp::create(
            rowBuilder, rowLoc, idx0, dimN, idx32, ValueRange{},
            [&](OpBuilder &colBuilder, Location colLoc, Value col, ValueRange) {
              Value values = vector::TransferReadOp::create(
                  colBuilder, colLoc, vec32F32Ty, output, ValueRange{row, col},
                  zero);
              Value scaled =
                  arith::MulFOp::create(colBuilder, colLoc, values, scaleVec);
              vector::TransferWriteOp::create(colBuilder, colLoc, scaled,
                                              output, ValueRange{row, col});
              scf::YieldOp::create(colBuilder, colLoc);
            });
        scf::YieldOp::create(rowBuilder, rowLoc);
      });
}

struct RuntimeReusePlan {
  int64_t mTiles = 0;
  int64_t kTiles = 0;
  int64_t nTiles = 0;
  int64_t panelNTiles = 0;
  int64_t allocationBytes = 0;
};

static Value stripAliasViews(Value value) {
  while (Operation *def = value.getDefiningOp()) {
    if (auto cast = dyn_cast<memref::CastOp>(def))
      value = cast.getSource();
    else if (auto view = dyn_cast<ViewLikeOpInterface>(def))
      value = view.getViewSource();
    else
      break;
  }
  return value;
}

// Bufferized outlined helpers often return an input/output argument unchanged.
// Local alias analysis cannot see through a call result. Resolve it only when
// every return forwards the same entry argument or fresh allocation, possibly
// through views. A shared allocation site can overestimate aliasing between
// different calls, but cannot prove a false separation.
static Value resolveForwardedBuffer(Value value) {
  llvm::SmallDenseSet<Value, 8> visited;
  while (true) {
    value = stripAliasViews(value);
    if (!visited.insert(value).second)
      return value;
    // A newly outlined packed matmul has one private call site. Resolve its
    // arguments through that site rather than assuming noalias on helper args.
    // Multiple callers or recursive calls remain conservative.
    if (auto arg = dyn_cast<BlockArgument>(value)) {
      auto function = dyn_cast<func::FuncOp>(arg.getOwner()->getParentOp());
      if (function && function.isPrivate() && !function.isExternal() &&
          arg.getOwner() == &function.getBody().front()) {
        auto uses =
            SymbolTable::getSymbolUses(function, function->getParentOp());
        func::CallOp onlyCall;
        bool uniqueCall = uses.has_value();
        if (uses)
          for (auto use : *uses) {
            auto call = dyn_cast<func::CallOp>(use.getUser());
            if (!call || onlyCall ||
                call->getParentOfType<func::FuncOp>() == function) {
              uniqueCall = false;
              break;
            }
            onlyCall = call;
          }
        if (uniqueCall && onlyCall) {
          value = onlyCall.getOperand(arg.getArgNumber());
          continue;
        }
      }
    }
    auto result = dyn_cast<OpResult>(value);
    auto call =
        result ? dyn_cast<func::CallOp>(result.getOwner()) : func::CallOp();
    if (!call)
      return value;
    auto callee = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
        call, call.getCalleeAttr());
    if (!callee || callee.isExternal())
      return value;
    Value returnedBase;
    for (auto ret : callee.getBody().getOps<func::ReturnOp>()) {
      Value base = stripAliasViews(ret.getOperand(result.getResultNumber()));
      if (returnedBase && returnedBase != base)
        return value;
      returnedBase = base;
    }
    if (auto arg = dyn_cast_or_null<BlockArgument>(returnedBase)) {
      if (arg.getOwner() != &callee.getBody().front())
        return value;
      value = call.getOperand(arg.getArgNumber());
    } else if (returnedBase && returnedBase.getDefiningOp<memref::AllocOp>()) {
      return returnedBase;
    } else {
      return value;
    }
  }
}

// Build the caller proof at module scope. Nested passes only read this
// snapshot; they must not inspect functions that another worker can rewrite
// concurrently.
struct PreparedHexKLAliasAnalysis {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PreparedHexKLAliasAnalysis)

  llvm::DenseMap<Operation *, std::array<Value, 3>> disjointOperands;

  explicit PreparedHexKLAliasAnalysis(Operation *module) {
    AliasAnalysis aliasAnalysis(module);
    module->walk([&](hexkl::MatmulOp op) {
      Value outputBase = resolveForwardedBuffer(op.getOuts());
      if (aliasAnalysis.alias(resolveForwardedBuffer(op.getLhs()), outputBase)
              .isNo() &&
          aliasAnalysis.alias(resolveForwardedBuffer(op.getRhs()), outputBase)
              .isNo())
        disjointOperands.try_emplace(
            op, std::array<Value, 3>{op.getLhs(), op.getRhs(), op.getOuts()});
    });
  }

  bool provesDisjoint(hexkl::MatmulOp op) const {
    auto it = disjointOperands.find(op);
    return it != disjointOperands.end() &&
           it->second ==
               std::array<Value, 3>{op.getLhs(), op.getRhs(), op.getOuts()};
  }
};

static FailureOr<RuntimeReusePlan> buildRuntimeReusePlan(hexkl::MatmulOp op,
                                                         StringRef schedule,
                                                         uint64_t budgetBytes,
                                                         bool inputsAreDisjoint,
                                                         std::string &reason) {
  auto reject = [&](StringRef message) -> FailureOr<RuntimeReusePlan> {
    reason = message.str();
    return failure();
  };
  auto lhsType = cast<MemRefType>(op.getLhs().getType());
  auto rhsType = cast<MemRefType>(op.getRhs().getType());
  auto resultType = cast<MemRefType>(op.getOuts().getType());
  if (!lhsType.hasStaticShape() || !rhsType.hasStaticShape() ||
      !resultType.hasStaticShape())
    return reject("requires static operand and output shapes");
  if (!lhsType.getLayout().isIdentity() || !rhsType.getLayout().isIdentity() ||
      !resultType.getLayout().isIdentity())
    return reject("requires identity-layout row-major memrefs");
  if (!inputsAreDisjoint)
    return reject("output may alias an input");

  int64_t m = lhsType.getDimSize(0);
  int64_t k = lhsType.getDimSize(1);
  int64_t n = rhsType.getDimSize(1);
  if (m <= 0 || k <= 0 || n <= 0 || m > std::numeric_limits<int32_t>::max() ||
      k > std::numeric_limits<int32_t>::max() ||
      n > std::numeric_limits<int32_t>::max())
    return reject(
        "shape is outside the supported positive i32 dimension range");
  RuntimeReusePlan plan;
  plan.mTiles = (m + 31) / 32;
  plan.kTiles = (k + 31) / 32;
  plan.nTiles = (n + 31) / 32;

  constexpr uint64_t tileBytes = 4096;
  constexpr uint64_t fixedSlots =
      6; // scratch, flat, acc, and 3 reserved slots.
  // Other live VTCM buffers are not accounted for here yet.
  const uint64_t budgetSlots = budgetBytes / tileBytes;
  const uint64_t activationSlots =
      static_cast<uint64_t>(plan.mTiles) * plan.kTiles;
  if (activationSlots > budgetSlots ||
      budgetSlots - activationSlots <= fixedSlots)
    return reject("full activation tiles exceed the conservative VTCM budget");
  const uint64_t availableWeightSlots =
      budgetSlots - activationSlots - fixedSlots;

  if (schedule == "whole-a-single-strip") {
    plan.panelNTiles = 1;
  } else {
    uint64_t maxPanelNTiles = availableWeightSlots / plan.kTiles;
    maxPanelNTiles = std::min<uint64_t>(maxPanelNTiles, plan.nTiles);
    if (maxPanelNTiles < 2)
      return reject("VTCM budget cannot hold a two-column-tile WH panel");
    plan.panelNTiles = static_cast<int64_t>(maxPanelNTiles);
  }

  const uint64_t totalSlots =
      activationSlots + static_cast<uint64_t>(plan.panelNTiles) * plan.kTiles +
      fixedSlots;
  // The positive signed-i64 budget also bounds allocation multiplication.
  if (totalSlots > budgetSlots)
    return reject("planned VTCM allocation exceeds the conservative budget");
  plan.allocationBytes = static_cast<int64_t>(totalSlots * tileBytes);
  if (plan.allocationBytes > std::numeric_limits<int32_t>::max())
    return reject(
        "planned VTCM allocation exceeds the supported i32 offset range");
  return plan;
}

// Insert a loop body with the same builder, then restore its insertion point.
static void emitTileLoop(OpBuilder &b, Location loc, Value lower, Value upper,
                         Value step, function_ref<void(Value)> body) {
  auto loop = scf::ForOp::create(b, loc, lower, upper, step);
  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToStart(loop.getBody());
  body(loop.getInductionVar());
}

// Preserve the logical KxN shape for ABI purposes, but view packed WH storage
// as consecutive 32x32 tiles ordered [N tile][K tile][1024 elements].
static Value packedRhsView(OpBuilder &b, Location loc, hexkl::MatmulOp op) {
  if (!op->hasAttr("rhs_prepacked_wh"))
    return {};
  auto type = cast<MemRefType>(op.getRhs().getType());
  auto flatType = MemRefType::get(
      {type.getDimSize(0) * type.getDimSize(1)}, type.getElementType(),
      MemRefLayoutAttrInterface{}, type.getMemorySpace());
  return memref::ReinterpretCastOp::create(
      b, loc, flatType, op.getRhs(), b.getIndexAttr(0),
      SmallVector<OpFoldResult>{b.getIndexAttr(flatType.getDimSize(0))},
      SmallVector<OpFoldResult>{b.getIndexAttr(1)});
}

static void loadWeightTile(OpBuilder &b, Location loc, Value vtcm,
                           Value byteOffset, Value rhs, Value packedRhs,
                           Value kTile, Value nTile, Value kTiles, Value n) {
  if (!packedRhs) {
    hexkl::MicroHMXRmToWhF16Op::create(b, loc, vtcm, byteOffset, rhs, kTile,
                                       nTile, n);
    return;
  }
  auto idxTy = b.getIndexType();
  Value kt = arith::IndexCastOp::create(b, loc, idxTy, kTile);
  Value nt = arith::IndexCastOp::create(b, loc, idxTy, nTile);
  Value tile = arith::AddIOp::create(
      b, loc, arith::MulIOp::create(b, loc, nt, kTiles), kt);
  Value tileSize = arith::ConstantIndexOp::create(b, loc, 1024);
  Value offset = arith::MulIOp::create(b, loc, tile, tileSize);
  Value src = memref::SubViewOp::create(
      b, loc, packedRhs, SmallVector<OpFoldResult>{offset},
      SmallVector<OpFoldResult>{b.getIndexAttr(1024)},
      SmallVector<OpFoldResult>{b.getIndexAttr(1)});
  auto dstType =
      MemRefType::get({1024}, b.getF16Type(), MemRefLayoutAttrInterface{},
                      b.getI32IntegerAttr(1));
  Value dst = memref::ViewOp::create(
      b, loc, dstType, vtcm,
      arith::IndexCastOp::create(b, loc, idxTy, byteOffset), ValueRange{});
  if (cast<MemRefType>(packedRhs.getType()).getElementType().isF16()) {
    memref::CopyOp::create(b, loc, src, dst);
    return;
  }
  // Match the existing packed-int8 widening. Hoisting this loader before the
  // M loop removes repeated widening without changing the conversion itself.
  Value zero = arith::ConstantIndexOp::create(b, loc, 0);
  Value one = arith::ConstantIndexOp::create(b, loc, 1);
  scf::ForOp::create(
      b, loc, zero, tileSize, one, ValueRange{},
      [&](OpBuilder &body, Location bodyLoc, Value i, ValueRange) {
        Value byte = memref::LoadOp::create(body, bodyLoc, src, ValueRange{i});
        Value integer =
            arith::ExtSIOp::create(body, bodyLoc, body.getI32Type(), byte);
        Value half =
            arith::SIToFPOp::create(body, bodyLoc, body.getF16Type(), integer);
        memref::StoreOp::create(body, bodyLoc, half, dst, ValueRange{i});
        scf::YieldOp::create(body, bodyLoc);
      });
}

static LogicalResult emitRuntimeReuseSchedule(hexkl::MatmulOp op,
                                              PatternRewriter &b,
                                              const RuntimeReusePlan &plan,
                                              float scale) {
  Location loc = op.getLoc();
  Value lhs = op.getLhs();
  Value rhs = op.getRhs();
  Value packedRhs = packedRhsView(b, loc, op);
  Value result = op.getOuts();
  auto resultType = cast<MemRefType>(result.getType());
  bool doScale = scale != 1.0f;
  auto index = [&](int64_t value) -> Value {
    return arith::ConstantIndexOp::create(b, loc, value);
  };
  auto i32 = [&](int64_t value) -> Value {
    return arith::ConstantIntOp::create(b, loc, b.getI32Type(), value);
  };
  auto castI32 = [&](Value value) -> Value {
    return arith::IndexCastOp::create(b, loc, b.getI32Type(), value);
  };
  Value zero = index(0), one = index(1);
  Value mTiles = index(plan.mTiles), kTiles = index(plan.kTiles);
  Value nTiles = index(plan.nTiles), panelWidth = index(plan.panelNTiles);
  Value M = i32(cast<MemRefType>(lhs.getType()).getDimSize(0));
  Value K = i32(cast<MemRefType>(lhs.getType()).getDimSize(1));
  Value N = i32(cast<MemRefType>(rhs.getType()).getDimSize(1));
  Value kTilesI32 = i32(plan.kTiles), tileBytes = i32(4096);
  int64_t weightBaseBytes = plan.mTiles * plan.kTiles * 4096;
  int64_t scratchBaseBytes =
      weightBaseBytes + plan.panelNTiles * plan.kTiles * 4096;
  Value activationBase = i32(0), weightBase = i32(weightBaseBytes);
  Value scratchOffset = i32(scratchBaseBytes);
  Value flatOffset = i32(scratchBaseBytes + 4096);
  Value accOffset = i32(scratchBaseBytes + 8192);
  auto vtcmType =
      MemRefType::get({ShapedType::kDynamic}, b.getI8Type(),
                      MemRefLayoutAttrInterface{}, b.getI32IntegerAttr(1));
  auto vtcmAlloc = hexagonmem::AllocOp::create(b, loc, vtcmType,
                                               index(plan.allocationBytes));
  vtcmAlloc->setAttr("bufferization.manual_deallocation", b.getUnitAttr());
  vtcmAlloc->setAttr("hexkl.runtime_reuse_schedule",
                     b.getStringAttr(plan.panelNTiles == 1
                                         ? "whole-a-single-strip"
                                         : "whole-a-grouped-panels"));
  Value vtcm = vtcmAlloc.getResult();
  hexkl::MicroHMXSetupAccReadF16Op::create(b, loc, vtcm);

  auto offset = [&](Value outerTile, Value kt, Value base) -> Value {
    Value tile = arith::AddIOp::create(
        b, loc, arith::MulIOp::create(b, loc, outerTile, kTilesI32), kt);
    return arith::AddIOp::create(
        b, loc, base, arith::MulIOp::create(b, loc, tile, tileBytes));
  };
  auto forTiles = [&](Value count, function_ref<void(Value)> body) {
    emitTileLoop(b, loc, zero, count, one,
                 [&](Value tile) { body(castI32(tile)); });
  };
  // Both packing and output loops must skip an incomplete final panel's slots.
  auto forPanelColumns = [&](Value panelBase,
                             function_ref<void(Value, Value)> body) {
    emitTileLoop(b, loc, zero, panelWidth, one, [&](Value panelCol) {
      Value col = arith::AddIOp::create(b, loc, panelBase, panelCol);
      Value valid =
          arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ult, col, nTiles);
      auto ifOp = scf::IfOp::create(b, loc, valid, false);
      OpBuilder::InsertionGuard guard(b);
      b.setInsertionPointToStart(&ifOp.getThenRegion().front());
      body(castI32(col), castI32(panelCol));
    });
  };

  // Convert the full activation matrix to AH once. Each WH panel then stays
  // resident while it is consumed by all activation row tiles.
  forTiles(mTiles, [&](Value row) {
    forTiles(kTiles, [&](Value kt) {
      hexkl::MicroHMXCopySubmatrixToF16Op::create(b, loc, vtcm, scratchOffset,
                                                  lhs, row, kt, M, K);
      if (doScale)
        insertF16ScaleLoop(b, loc, vtcm, scratchOffset, 1.0f / scale);
      hexkl::MicroHMXRmToAhF16Op::create(
          b, loc, vtcm, offset(row, kt, activationBase), scratchOffset);
    });
  });
  emitTileLoop(b, loc, zero, nTiles, panelWidth, [&](Value panelBase) {
    // Pack before the M loop. Input storage and the entry ABI do not change.
    forPanelColumns(panelBase, [&](Value col, Value slot) {
      forTiles(kTiles, [&](Value kt) {
        loadWeightTile(b, loc, vtcm, offset(slot, kt, weightBase), rhs,
                       packedRhs, kt, col, kTiles, N);
      });
    });
    forTiles(mTiles, [&](Value row) {
      forPanelColumns(panelBase, [&](Value col, Value slot) {
        hexkl::MicroHMXAccClearF16Op::create(b, loc);
        forTiles(kTiles, [&](Value kt) {
          hexkl::MicroHMXMmF16Op::create(b, loc, vtcm,
                                         offset(row, kt, activationBase),
                                         offset(slot, kt, weightBase));
        });
        hexkl::MicroHMXAccReadF16Op::create(b, loc, vtcm, accOffset);
        hexkl::MicroHMXAhToRmF16Op::create(b, loc, vtcm, flatOffset, accOffset);
        if (doScale && !resultType.getElementType().isF32())
          insertF16ScaleLoop(b, loc, vtcm, flatOffset, scale);
        hexkl::MicroHMXCopyF16ToF32SubmatrixOp::create(b, loc, vtcm, flatOffset,
                                                       result, row, col, M, N);
      });
    });
  });
  if (doScale && resultType.getElementType().isF32())
    insertF32OutputScaleLoop(b, loc, result, scale);
  hexagonmem::DeallocOp::create(b, loc, vtcm);
  b.eraseOp(op);
  return success();
}

struct DecomposeHexKLMatmul final : public OpRewritePattern<hexkl::MatmulOp> {
  std::string runtimeReuseSchedule;
  uint64_t runtimeReuseVtcmBudgetBytes;
  AliasAnalysis *aliasAnalysis;
  llvm::StringMap<float> scaleMap;
  const PreparedHexKLAliasAnalysis *preparedAliases;

  DecomposeHexKLMatmul(MLIRContext *ctx, std::string schedule,
                       uint64_t budgetBytes, AliasAnalysis *aliasAnalysis,
                       const PreparedHexKLAliasAnalysis *preparedAliases,
                       llvm::StringMap<float> scales)
      : OpRewritePattern(ctx), runtimeReuseSchedule(std::move(schedule)),
        runtimeReuseVtcmBudgetBytes(budgetBytes), aliasAnalysis(aliasAnalysis),
        scaleMap(std::move(scales)), preparedAliases(preparedAliases) {}

  LogicalResult matchAndRewrite(hexkl::MatmulOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value lhs = op.getLhs();
    Value rhs = op.getRhs();
    Value result = op.getOuts();

    auto lhsType = cast<MemRefType>(lhs.getType());
    auto rhsType = cast<MemRefType>(rhs.getType());
    auto resultType = cast<MemRefType>(result.getType());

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

      // Validate dimensions match: lhs(M×K) × rhs(K×N) = result(M×N)
      if (K_lhs != K_rhs) {
        return rewriter.notifyMatchFailure(
            op, "inner dimensions mismatch: lhs K != rhs K");
      }
      if (M != M_out || N != N_out) {
        return rewriter.notifyMatchFailure(op, "output dimensions mismatch");
      }
    }

    // Look up per-function activation scale.
    float scale = 1.0f;
    if (!scaleMap.empty()) {
      if (auto funcOp = op->getParentOfType<func::FuncOp>()) {
        auto it = scaleMap.find(funcOp.getSymName());
        if (it != scaleMap.end())
          scale = it->second;
      }
    }
    // A per-site scale survives outlining and cannot be attached to another
    // matmul when function names change. It overrides the name-keyed map.
    if (auto attr = op->getAttrOfType<FloatAttr>("hexkl.activation_scale"))
      scale = static_cast<float>(attr.getValueAsDouble());
    bool doScale = (scale != 1.0f);

    std::string fallbackReason;
    if (runtimeReuseSchedule != "legacy") {
      if (!aliasAnalysis) {
        fallbackReason = "alias analysis is unavailable";
      } else {
        bool inputsAreDisjoint =
            (preparedAliases && preparedAliases->provesDisjoint(op)) ||
            (aliasAnalysis->alias(op.getLhs(), op.getOuts()).isNo() &&
             aliasAnalysis->alias(op.getRhs(), op.getOuts()).isNo());
        auto planOr = buildRuntimeReusePlan(op, runtimeReuseSchedule,
                                            runtimeReuseVtcmBudgetBytes,
                                            inputsAreDisjoint, fallbackReason);
        if (succeeded(planOr))
          return emitRuntimeReuseSchedule(op, rewriter, *planOr, scale);
      }
      op.emitRemark() << "HexKL runtime WH schedule '" << runtimeReuseSchedule
                      << "' fell back to legacy: " << fallbackReason;
    }

    // Create constants
    auto i32Ty = rewriter.getI32Type();

    Value idx0 = arith::ConstantIndexOp::create(rewriter, loc, 0);
    Value idx1 = arith::ConstantIndexOp::create(rewriter, loc, 1);
    Value idx32 = arith::ConstantIndexOp::create(rewriter, loc, 32);
    Value idx31 = arith::ConstantIndexOp::create(rewriter, loc, 31);

    Value i32_0 = arith::ConstantIntOp::create(rewriter, loc, i32Ty, 0);
    Value i32_1 = arith::ConstantIntOp::create(rewriter, loc, i32Ty, 1);
    Value i32_32 = arith::ConstantIntOp::create(rewriter, loc, i32Ty, 32);
    Value i32_4096 = arith::ConstantIntOp::create(rewriter, loc, i32Ty, 4096);
    Value idx4096 = arith::ConstantIndexOp::create(rewriter, loc, 4096);

    // Get dimensions dynamically
    Value dimM = memref::DimOp::create(rewriter, loc, lhs, idx0);
    Value dimK = memref::DimOp::create(rewriter, loc, lhs, idx1);
    Value dimN = memref::DimOp::create(rewriter, loc, rhs, idx1);

    Value M = arith::IndexCastOp::create(rewriter, loc, i32Ty, dimM);
    Value K = arith::IndexCastOp::create(rewriter, loc, i32Ty, dimK);
    Value N = arith::IndexCastOp::create(rewriter, loc, i32Ty, dimN);

    // Calculate numKTiles = (k + 31) / 32
    Value kPlus31 = arith::AddIOp::create(rewriter, loc, dimK, idx31);
    Value kTiles = arith::DivUIOp::create(rewriter, loc, kPlus31, idx32);
    Value kTilesI32 = arith::IndexCastOp::create(rewriter, loc, i32Ty, kTiles);

    // Calculate VTCM size: (numKTiles*2 + 2 + 3) * 4096
    // Layout: [act_tiles | scratch_tiles | flat_out | acc_read | extra]
    Value twoKTiles =
        arith::MulIOp::create(rewriter, loc, kTiles,
                              arith::ConstantIndexOp::create(rewriter, loc, 2));
    Value dataTiles =
        arith::AddIOp::create(rewriter, loc, twoKTiles,
                              arith::ConstantIndexOp::create(rewriter, loc, 2));
    Value vtcmTiles =
        arith::AddIOp::create(rewriter, loc, dataTiles,
                              arith::ConstantIndexOp::create(rewriter, loc, 3));
    Value vtcmBytes = arith::MulIOp::create(rewriter, loc, vtcmTiles, idx4096);

    // Manual VTCM alloc; tag for bufferization and dealloc after outer loop.
    auto vtcmType =
        MemRefType::get({ShapedType::kDynamic}, rewriter.getI8Type(),
                        MemRefLayoutAttrInterface{},
                        IntegerAttr::get(rewriter.getI32Type(), 1));
    auto vtcmAlloc =
        hexagonmem::AllocOp::create(rewriter, loc, vtcmType, vtcmBytes);
    if (!fallbackReason.empty())
      vtcmAlloc->setAttr("hexkl.runtime_reuse_fallback",
                         rewriter.getStringAttr(fallbackReason));
    vtcmAlloc->setAttr("bufferization.manual_deallocation",
                       rewriter.getUnitAttr());
    Value vtcm = vtcmAlloc.getResult();

    // Setup HMX accumulator
    hexkl::MicroHMXSetupAccReadF16Op::create(rewriter, loc, vtcm);

    // Hoist loop-invariant offset calculations
    // weightOffset = numKTiles * 4096 (weight buffer starts after activation
    // tiles)
    Value wOff = arith::MulIOp::create(rewriter, loc, kTilesI32, i32_4096);

    // flatOffset = numKTiles * 4096 (flat output buffer location)
    Value flatOff = wOff;

    // accReadOffset = (numKTiles + 1) * 4096 (accumulator readback location)
    Value kTilesPlus1 = arith::AddIOp::create(rewriter, loc, kTilesI32, i32_1);
    Value accOff = arith::MulIOp::create(rewriter, loc, kTilesPlus1, i32_4096);

    // Outer loop: iterate over rows (M dimension) in 32-row tiles
    Value packedRhs = packedRhsView(rewriter, loc, op);
    auto outerFor = scf::ForOp::create(
        rewriter, loc, idx0, dimM, idx32, ValueRange{},
        [&](OpBuilder &b, Location loc, Value row, ValueRange) {
          Value rowI32 = arith::IndexCastOp::create(b, loc, i32Ty, row);
          Value rowTile = arith::DivUIOp::create(b, loc, rowI32, i32_32);

          // Load and layout activation tiles for this row
          scf::ForOp::create(
              b, loc, idx0, kTiles, idx1, ValueRange{},
              [&](OpBuilder &bb, Location loc, Value ktIdx, ValueRange) {
                Value kt = arith::IndexCastOp::create(bb, loc, i32Ty, ktIdx);

                // scratchOffset = (numKTiles + kTile) * 4096
                Value scrIdx = arith::AddIOp::create(bb, loc, kTilesI32, kt);
                Value scrOff = arith::MulIOp::create(bb, loc, scrIdx, i32_4096);

                // Copy activation tile to scratch
                hexkl::MicroHMXCopySubmatrixToF16Op::create(
                    bb, loc, vtcm, scrOff, lhs, rowTile, kt, M, K);

                if (doScale)
                  insertF16ScaleLoop(bb, loc, vtcm, scrOff, 1.0f / scale);

                // Layout activation from scratch to activation buffer
                Value actOff = arith::MulIOp::create(bb, loc, kt, i32_4096);
                hexkl::MicroHMXRmToAhF16Op::create(bb, loc, vtcm, actOff,
                                                   scrOff);

                scf::YieldOp::create(bb, loc);
              });

          // Inner loop: iterate over columns (N dimension) in 32-col tiles
          scf::ForOp::create(
              b, loc, idx0, dimN, idx32, ValueRange{},
              [&](OpBuilder &bb, Location loc, Value col, ValueRange) {
                Value colI32 = arith::IndexCastOp::create(bb, loc, i32Ty, col);
                Value colTile = arith::DivUIOp::create(bb, loc, colI32, i32_32);

                // Clear accumulator
                hexkl::MicroHMXAccClearF16Op::create(bb, loc);

                // Innermost loop: iterate over K tiles for accumulation
                scf::ForOp::create(
                    bb, loc, idx0, kTiles, idx1, ValueRange{},
                    [&](OpBuilder &bbb, Location loc, Value ktIdx, ValueRange) {
                      Value kt =
                          arith::IndexCastOp::create(bbb, loc, i32Ty, ktIdx);

                      // Load weight tile
                      loadWeightTile(bbb, loc, vtcm, wOff, rhs, packedRhs, kt,
                                     colTile, kTiles, N);

                      // Perform matrix multiplication (accumulates)
                      Value actOff2 =
                          arith::MulIOp::create(bbb, loc, kt, i32_4096);
                      hexkl::MicroHMXMmF16Op::create(bbb, loc, vtcm, actOff2,
                                                     wOff);

                      scf::YieldOp::create(bbb, loc);
                    });

                // Read accumulator
                hexkl::MicroHMXAccReadF16Op::create(bb, loc, vtcm, accOff);

                // Convert from activation layout to flat layout
                hexkl::MicroHMXAhToRmF16Op::create(bb, loc, vtcm, flatOff,
                                                   accOff);

                if (doScale && !resultType.getElementType().isF32())
                  insertF16ScaleLoop(bb, loc, vtcm, flatOff, scale);

                // Copy result to output (f16 -> f32)
                hexkl::MicroHMXCopyF16ToF32SubmatrixOp::create(
                    bb, loc, vtcm, flatOff, result, rowTile, colTile, M, N);

                scf::YieldOp::create(bb, loc);
              });

          scf::YieldOp::create(b, loc);
        });

    // Explicitly deallocate VTCM buffer to avoid relying on ConvertToHexagonmem
    // rewriting of generic memref.dealloc for dynamic VTCM types.
    rewriter.setInsertionPointAfter(outerFor);
    if (doScale && resultType.getElementType().isF32())
      insertF32OutputScaleLoop(rewriter, loc, result, scale);
    hexagonmem::DeallocOp::create(rewriter, loc, vtcm);

    rewriter.eraseOp(op);
    return success();
  }
};

struct DecomposeHexKLMatmulPass
    : public ::impl::DecomposeHexKLMatmulBase<DecomposeHexKLMatmulPass> {
  using ::impl::DecomposeHexKLMatmulBase<
      DecomposeHexKLMatmulPass>::DecomposeHexKLMatmulBase;

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<hexkl::HexKLDialect, hexagonmem::HexagonMemDialect,
                    arith::ArithDialect, scf::SCFDialect, memref::MemRefDialect,
                    vector::VectorDialect, func::FuncDialect>();
  }

  void runOnOperation() override {
    if (runtimeReuseVtcmBudgetBytes <= 0) {
      getOperation()->emitError()
          << "runtime-reuse-vtcm-budget-bytes must be positive";
      return signalPassFailure();
    }
    if (runtimeReuseSchedule != "legacy" &&
        runtimeReuseSchedule != "whole-a-single-strip" &&
        runtimeReuseSchedule != "whole-a-grouped-panels") {
      getOperation()->emitError()
          << "invalid runtime-reuse-schedule '" << runtimeReuseSchedule
          << "' (expected legacy, whole-a-single-strip, or "
             "whole-a-grouped-panels)";
      return signalPassFailure();
    }

    // Load per-function activation scales from JSON file if provided.
    llvm::StringMap<float> scaleMap;
    if (!activationScaleFile.empty()) {
      auto bufOrErr = llvm::MemoryBuffer::getFile(activationScaleFile);
      if (!bufOrErr) {
        getOperation()->emitError()
            << "DecomposeHexKLMatmul: cannot open activation scale file: "
            << activationScaleFile << " — " << bufOrErr.getError().message();
        return signalPassFailure();
      }
      auto parsed = llvm::json::parse((*bufOrErr)->getBuffer());
      if (!parsed) {
        getOperation()->emitError()
            << "DecomposeHexKLMatmul: failed to parse JSON scale file: "
            << activationScaleFile << ": "
            << llvm::toString(parsed.takeError());
        return signalPassFailure();
      }
      auto *obj = parsed->getAsObject();
      if (!obj) {
        getOperation()->emitError(
            "DecomposeHexKLMatmul: activation scales must be a JSON object");
        return signalPassFailure();
      }
      for (auto &[key, val] : *obj) {
        auto number = val.getAsNumber();
        // Match FP32 scale storage and the FP16 reciprocal used by tile
        // scaling.
        constexpr auto rounding = APFloat::rmNearestTiesToEven;
        bool lossy = false;
        APFloat scale(number.value_or(0.0));
        scale.convert(APFloat::IEEEsingle(), rounding, &lossy);
        APFloat inverse(1.0f);
        inverse.divide(scale, rounding);
        inverse.convert(APFloat::IEEEhalf(), rounding, &lossy);
        if (!number || scale.isNegative() || !scale.isFiniteNonZero() ||
            !inverse.isFiniteNonZero()) {
          getOperation()->emitError()
              << "DecomposeHexKLMatmul: invalid activation scale for '"
              << key.str()
              << "' (expected a positive finite FP32 scale with a finite, "
                 "nonzero FP16 reciprocal)";
          return signalPassFailure();
        }
        scaleMap[key] = scale.convertToFloat();
      }
    }

    auto prepared = getCachedParentAnalysis<PreparedHexKLAliasAnalysis>();
    bool hasPackedMatmul = false;
    getOperation()->walk([&](hexkl::MatmulOp op) {
      hasPackedMatmul |= op->hasAttr("rhs_prepacked_wh");
    });
    if (hasPackedMatmul && !prepared) {
      getOperation()->emitError()
          << "run prepare-hexkl-matmul immediately before nested decomposition";
      return signalPassFailure();
    }
    RewritePatternSet patterns(&getContext());
    AliasAnalysis &aliasAnalysis = getAnalysis<AliasAnalysis>();
    patterns.add<DecomposeHexKLMatmul>(
        &getContext(), runtimeReuseSchedule, runtimeReuseVtcmBudgetBytes,
        &aliasAnalysis, prepared ? &prepared->get() : nullptr,
        std::move(scaleMap));
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns)))) {
      return signalPassFailure();
    }
  }
};

struct PrepareHexKLMatmulPass
    : public ::impl::PrepareHexKLMatmulBase<PrepareHexKLMatmulPass> {

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<func::FuncDialect, memref::MemRefDialect,
                    hexkl::HexKLDialect>();
  }

  void runOnOperation() override {
    getAnalysis<PreparedHexKLAliasAnalysis>();
    markAnalysesPreserved<PreparedHexKLAliasAnalysis>();
  }
};

} // namespace

std::unique_ptr<OperationPass<ModuleOp>>
hexagon::createPrepareHexKLMatmulPass() {
  return std::make_unique<PrepareHexKLMatmulPass>();
}

std::unique_ptr<InterfacePass<FunctionOpInterface>>
hexagon::createDecomposeHexKLMatmulPass(
    const DecomposeHexKLMatmulOptions &options) {
  return std::make_unique<DecomposeHexKLMatmulPass>(options);
}
