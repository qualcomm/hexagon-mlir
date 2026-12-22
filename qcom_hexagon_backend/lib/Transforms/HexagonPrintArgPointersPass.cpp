//===- HexagonPrintArgPointersPass.cpp - Print memref arg pointers --------===//
//
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause.
// For more license information:
//   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
//
//===----------------------------------------------------------------------===//
//
// Two debug instrumentation steps, both post-FuncToLLVM:
//
// 1. In every private outlined function (@__outlined_generic_N):
//    Print every !llvm.ptr argument at function entry:
//      [arg-check] @__outlined_generic_5 arg3 0x1234abcd
//
// 2. In the public entry function (@main / @gemma):
//    Print a marker before each:
//      - llvm.call @dealloc_helper   -> "[exec] dealloc_helper\n"
//      - llvm.call @free(ptr)        -> "[exec] free 0x<ptr>\n"
//      - llvm.return                 -> "[exec] llvm.return\n"
//
// Helps identify which cleanup op hangs after a chopped kernel.
//===----------------------------------------------------------------------===//

#include "hexagon/Transforms/Passes.h"

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/SmallVector.h"

using namespace mlir;

namespace {

static LLVM::LLVMFuncOp getOrDeclarePrintfAP(ModuleOp module, OpBuilder &b) {
  if (auto fn = module.lookupSymbol<LLVM::LLVMFuncOp>("printf"))
    return fn;
  auto *ctx = module.getContext();
  auto ptrTy = LLVM::LLVMPointerType::get(ctx);
  auto i32Ty = IntegerType::get(ctx, 32);
  auto fnTy = LLVM::LLVMFunctionType::get(i32Ty, {ptrTy}, /*isVarArg=*/true);
  OpBuilder::InsertionGuard g(b);
  b.setInsertionPointToStart(module.getBody());
  auto fn = LLVM::LLVMFuncOp::create(b, module.getLoc(), "printf", fnTy);
  fn.setLinkage(LLVM::Linkage::External);
  return fn;
}

static Value buildStringPtrAP(ModuleOp module, OpBuilder &b, Location loc,
                              StringRef content) {
  auto *ctx = module.getContext();
  auto ptrTy = LLVM::LLVMPointerType::get(ctx);
  auto i64Ty = IntegerType::get(ctx, 64);
  auto i8Ty = IntegerType::get(ctx, 8);

  // Use a counter-based unique name to avoid collisions when many similar
  // strings are created (e.g. one per arg per function). Name-based dedup
  // truncated at 78 chars caused different strings to share the same global.
  static unsigned strCounter = 0;
  std::string name = ".apstr." + std::to_string(strCounter++);

  auto arrTy = LLVM::LLVMArrayType::get(i8Ty, content.size() + 1);

  {
    llvm::SmallVector<char> bytes(content.begin(), content.end());
    bytes.push_back('\0');
    OpBuilder::InsertionGuard g(b);
    b.setInsertionPointToStart(module.getBody());
    LLVM::GlobalOp::create(
        b, module.getLoc(), arrTy, /*isConstant=*/true, LLVM::Linkage::Private,
        name, b.getStringAttr(StringRef(bytes.data(), bytes.size())));
  }

  Value zero = LLVM::ConstantOp::create(b, loc, i64Ty, b.getI64IntegerAttr(0));
  Value addr = LLVM::AddressOfOp::create(b, loc, ptrTy, name).getResult();
  return LLVM::GEPOp::create(b, loc, ptrTy, arrTy, addr,
                             ValueRange{zero, zero});
}

/// Emit printf(fmtStr) before `insertBefore`.
static void emitPrintf(ModuleOp module, OpBuilder &b, Operation *insertBefore,
                       StringRef fmtStr) {
  auto *ctx = module.getContext();
  auto i32Ty = IntegerType::get(ctx, 32);
  auto ptrTy = LLVM::LLVMPointerType::get(ctx);
  auto printfTy = LLVM::LLVMFunctionType::get(i32Ty, {ptrTy}, true);
  b.setInsertionPoint(insertBefore);
  Value fmtPtr = buildStringPtrAP(module, b, insertBefore->getLoc(), fmtStr);
  auto call = LLVM::CallOp::create(b, insertBefore->getLoc(), TypeRange{i32Ty},
                                   FlatSymbolRefAttr::get(ctx, "printf"),
                                   ValueRange{fmtPtr});
  call->setAttr("var_callee_type", TypeAttr::get(printfTy));
}

/// Emit printf(fmtStr, ptrVal) before `insertBefore`.
static void emitPrintfPtr(ModuleOp module, OpBuilder &b,
                          Operation *insertBefore, StringRef fmtStr,
                          Value ptrVal) {
  auto *ctx = module.getContext();
  auto i32Ty = IntegerType::get(ctx, 32);
  auto i64Ty = IntegerType::get(ctx, 64);
  auto ptrTy = LLVM::LLVMPointerType::get(ctx);
  auto printfTy = LLVM::LLVMFunctionType::get(i32Ty, {ptrTy}, true);
  b.setInsertionPoint(insertBefore);
  Value ptrInt =
      LLVM::PtrToIntOp::create(b, insertBefore->getLoc(), i64Ty, ptrVal);
  Value fmtPtr = buildStringPtrAP(module, b, insertBefore->getLoc(), fmtStr);
  auto call = LLVM::CallOp::create(b, insertBefore->getLoc(), TypeRange{i32Ty},
                                   FlatSymbolRefAttr::get(ctx, "printf"),
                                   ValueRange{fmtPtr, ptrInt});
  call->setAttr("var_callee_type", TypeAttr::get(printfTy));
}

struct HexagonPrintArgPointersPass
    : public PassWrapper<HexagonPrintArgPointersPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(HexagonPrintArgPointersPass)

  StringRef getArgument() const final { return "hexagon-print-arg-pointers"; }
  StringRef getDescription() const final {
    return "Print memref arg pointers at outlined function entry and "
           "dealloc/free/return markers in the entry function "
           "(post-FuncToLLVM)";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<LLVM::LLVMDialect>();
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    OpBuilder builder(module.getContext());

    getOrDeclarePrintfAP(module, builder);

    auto *ctx = module.getContext();
    auto i32Ty = IntegerType::get(ctx, 32);
    auto i64Ty = IntegerType::get(ctx, 64);
    auto ptrTy = LLVM::LLVMPointerType::get(ctx);
    auto printfTy = LLVM::LLVMFunctionType::get(i32Ty, {ptrTy}, true);

    // -----------------------------------------------------------------------
    // Part 1: outlined functions — print every !llvm.ptr arg at entry.
    // -----------------------------------------------------------------------

    // Helper: instrument mapPAToVA_dsp and allocPA_dsp calls in any function.
    // Prints [map-check] slot/fd/nbytes -> va, and [alloc-pa] nTiles/bytes ->
    // fds.
    auto instrumentMapAndAllocCalls = [&](LLVM::LLVMFuncOp fn) {
      SmallVector<LLVM::CallOp> mapCalls, allocCalls;
      fn.walk([&](LLVM::CallOp callOp) {
        auto callee = callOp.getCallee();
        if (!callee)
          return;
        if (*callee == "mapPAToVA_dsp")
          mapCalls.push_back(callOp);
        if (*callee == "allocPA_dsp")
          allocCalls.push_back(callOp);
      });
      // mapPAToVA_dsp(i32 slot, i32 fd, i64 nbytes) -> ptr
      for (LLVM::CallOp callOp : mapCalls) {
        Location mloc = callOp->getLoc();
        if (callOp->getNumOperands() >= 3) {
          builder.setInsertionPoint(callOp);
          Value slot = callOp->getOperand(0);
          Value fd = callOp->getOperand(1);
          Value nbytes = callOp->getOperand(2);
          Value slotExt = LLVM::ZExtOp::create(builder, mloc, i64Ty, slot);
          Value fdExt = LLVM::ZExtOp::create(builder, mloc, i64Ty, fd);
          std::string fmtPre = "[map-check] @" + fn.getName().str() +
                               " slot=%lld fd=%lld nbytes=%lld\n";
          Value fmtPtr = buildStringPtrAP(module, builder, mloc, fmtPre);
          auto c =
              LLVM::CallOp::create(builder, mloc, TypeRange{i32Ty},
                                   FlatSymbolRefAttr::get(ctx, "printf"),
                                   ValueRange{fmtPtr, slotExt, fdExt, nbytes});
          c->setAttr("var_callee_type", TypeAttr::get(printfTy));
        }
        if (callOp->getNumResults() == 1 &&
            isa<LLVM::LLVMPointerType>(callOp->getResult(0).getType())) {
          builder.setInsertionPointAfter(callOp);
          Value va = callOp->getResult(0);
          Value vaInt = LLVM::PtrToIntOp::create(builder, mloc, i64Ty, va);
          std::string fmtPost =
              "[map-check] @" + fn.getName().str() + " -> va=0x%lx\n";
          Value fmtPtr2 = buildStringPtrAP(module, builder, mloc, fmtPost);
          auto c2 = LLVM::CallOp::create(builder, mloc, TypeRange{i32Ty},
                                         FlatSymbolRefAttr::get(ctx, "printf"),
                                         ValueRange{fmtPtr2, vaInt});
          c2->setAttr("var_callee_type", TypeAttr::get(printfTy));
        }
      }
      // allocPA_dsp(i64 nTiles, i64 tileNBytes) -> ptr  (int32_t* fds array)
      for (LLVM::CallOp callOp : allocCalls) {
        Location mloc = callOp->getLoc();
        if (callOp->getNumOperands() >= 2) {
          builder.setInsertionPoint(callOp);
          Value nTiles = callOp->getOperand(0);
          Value tileBytes = callOp->getOperand(1);
          std::string fmtPre = "[alloc-pa] @" + fn.getName().str() +
                               " nTiles=%lld tileBytes=%lld\n";
          Value fmtPtr = buildStringPtrAP(module, builder, mloc, fmtPre);
          auto c = LLVM::CallOp::create(builder, mloc, TypeRange{i32Ty},
                                        FlatSymbolRefAttr::get(ctx, "printf"),
                                        ValueRange{fmtPtr, nTiles, tileBytes});
          c->setAttr("var_callee_type", TypeAttr::get(printfTy));
        }
        if (callOp->getNumResults() == 1 &&
            isa<LLVM::LLVMPointerType>(callOp->getResult(0).getType())) {
          builder.setInsertionPointAfter(callOp);
          Value fdsPtr = callOp->getResult(0);
          Value fdsPtrInt =
              LLVM::PtrToIntOp::create(builder, mloc, i64Ty, fdsPtr);
          std::string fmtPost =
              "[alloc-pa] @" + fn.getName().str() + " -> fds=0x%lx\n";
          Value fmtPtr2 = buildStringPtrAP(module, builder, mloc, fmtPost);
          auto c2 = LLVM::CallOp::create(builder, mloc, TypeRange{i32Ty},
                                         FlatSymbolRefAttr::get(ctx, "printf"),
                                         ValueRange{fmtPtr2, fdsPtrInt});
          c2->setAttr("var_callee_type", TypeAttr::get(printfTy));
        }
      }
    };

    module.walk([&](LLVM::LLVMFuncOp fn) {
      if (fn.isExternal())
        return;

      Block &entry = fn.getBody().front();
      Location loc = fn.getLoc();

      // Print every !llvm.ptr, i32, and i64 argument at function entry.
      SmallVector<std::pair<unsigned, Value>> toInsert;
      unsigned argIdx = 0;
      for (BlockArgument arg : entry.getArguments()) {
        Type ty = arg.getType();
        if (isa<LLVM::LLVMPointerType>(ty) || ty == i32Ty || ty == i64Ty)
          toInsert.push_back({argIdx, arg});
        ++argIdx;
      }
      builder.setInsertionPointToStart(&entry);
      for (auto [idx, argVal] : toInsert) {
        Type ty = argVal.getType();
        Value valToPrint;
        std::string fmt;
        if (isa<LLVM::LLVMPointerType>(ty)) {
          valToPrint = LLVM::PtrToIntOp::create(builder, loc, i64Ty, argVal);
          fmt = "[arg-check] @" + fn.getName().str() + " arg" +
                std::to_string(idx) + " 0x%lx\n";
        } else if (ty == i32Ty) {
          valToPrint = LLVM::ZExtOp::create(builder, loc, i64Ty, argVal);
          fmt = "[arg-check] @" + fn.getName().str() + " arg" +
                std::to_string(idx) + " i32=%lld\n";
        } else { // i64
          valToPrint = argVal;
          fmt = "[arg-check] @" + fn.getName().str() + " arg" +
                std::to_string(idx) + " i64=%lld\n";
        }
        Value fmtPtr = buildStringPtrAP(module, builder, loc, fmt);
        auto call = LLVM::CallOp::create(builder, loc, TypeRange{i32Ty},
                                         FlatSymbolRefAttr::get(ctx, "printf"),
                                         ValueRange{fmtPtr, valToPrint});
        call->setAttr("var_callee_type", TypeAttr::get(printfTy));
      }

      // Print malloc before/after and map_pa_to_va/alloc_pa calls.
      SmallVector<LLVM::CallOp> mallocCalls;
      SmallVector<LLVM::ReturnOp> returnOps;
      fn.walk([&](Operation *op) {
        if (auto callOp = dyn_cast<LLVM::CallOp>(op)) {
          auto callee = callOp.getCallee();
          if (callee && *callee == "malloc" && callOp->getNumResults() == 1 &&
              isa<LLVM::LLVMPointerType>(callOp->getResult(0).getType()))
            mallocCalls.push_back(callOp);
        } else if (auto retOp = dyn_cast<LLVM::ReturnOp>(op)) {
          returnOps.push_back(retOp);
        }
      });
      for (auto [mallocIdx, callOp] : llvm::enumerate(mallocCalls)) {
        Location mloc = callOp->getLoc();
        builder.setInsertionPoint(callOp);
        std::string fmtPre = "[malloc-pre] @" + fn.getName().str() + " #" +
                             std::to_string(mallocIdx) +
                             " malloc(nbytes=%lld)\n";
        Value fmtPtrPre = buildStringPtrAP(module, builder, mloc, fmtPre);
        Value sizeArg =
            callOp->getNumOperands() > 0
                ? callOp->getOperand(0)
                : LLVM::ConstantOp::create(builder, mloc, i64Ty,
                                           builder.getI64IntegerAttr(0));
        Value sizeI64 =
            sizeArg.getType() == i64Ty
                ? sizeArg
                : LLVM::ZExtOp::create(builder, mloc, i64Ty, sizeArg);
        auto cpre = LLVM::CallOp::create(builder, mloc, TypeRange{i32Ty},
                                         FlatSymbolRefAttr::get(ctx, "printf"),
                                         ValueRange{fmtPtrPre, sizeI64});
        cpre->setAttr("var_callee_type", TypeAttr::get(printfTy));
        builder.setInsertionPointAfter(callOp);
        Value ptr = callOp->getResult(0);
        Value ptrInt = LLVM::PtrToIntOp::create(builder, mloc, i64Ty, ptr);
        std::string fmtPost = "[malloc-post] @" + fn.getName().str() + " #" +
                              std::to_string(mallocIdx) + " -> 0x%lx\n";
        Value fmtPtrPost = buildStringPtrAP(module, builder, mloc, fmtPost);
        auto cpost = LLVM::CallOp::create(builder, mloc, TypeRange{i32Ty},
                                          FlatSymbolRefAttr::get(ctx, "printf"),
                                          ValueRange{fmtPtrPost, ptrInt});
        cpost->setAttr("var_callee_type", TypeAttr::get(printfTy));
      }
      instrumentMapAndAllocCalls(fn);
      for (LLVM::ReturnOp retOp : returnOps) {
        builder.setInsertionPoint(retOp);
        Location rloc = retOp->getLoc();
        unsigned retIdx = 0;
        for (Value retVal : retOp.getOperands()) {
          Type retTy = retVal.getType();
          Value ptrToPrint;
          if (isa<LLVM::LLVMPointerType>(retTy)) {
            ptrToPrint = retVal;
          } else if (auto structTy = dyn_cast<LLVM::LLVMStructType>(retTy)) {
            if (!structTy.getBody().empty() &&
                isa<LLVM::LLVMPointerType>(structTy.getBody()[0]))
              ptrToPrint = LLVM::ExtractValueOp::create(
                  builder, rloc, ptrTy, retVal, ArrayRef<long>{0});
          }
          if (ptrToPrint) {
            Value ptrInt =
                LLVM::PtrToIntOp::create(builder, rloc, i64Ty, ptrToPrint);
            std::string fmt = "[ret-check] @" + fn.getName().str() + " ret" +
                              std::to_string(retIdx) + " 0x%lx\n";
            Value fmtPtr = buildStringPtrAP(module, builder, rloc, fmt);
            auto c = LLVM::CallOp::create(builder, rloc, TypeRange{i32Ty},
                                          FlatSymbolRefAttr::get(ctx, "printf"),
                                          ValueRange{fmtPtr, ptrInt});
            c->setAttr("var_callee_type", TypeAttr::get(printfTy));
          }
          ++retIdx;
        }
      }
    });
    // -----------------------------------------------------------------------
    // Find the entry function: prefer @main, then @gemma, else first
    // non-private.
    LLVM::LLVMFuncOp entryFn;
    module.walk([&](LLVM::LLVMFuncOp fn) {
      if (fn.isExternal() || fn.isPrivate())
        return;
      if (fn.getName() == "main" || fn.getName() == "gemma") {
        entryFn = fn;
        return;
      }
      if (!entryFn)
        entryFn = fn;
    });
    if (!entryFn)
      return;

    // Collect ops to instrument (can't modify while walking).
    SmallVector<Operation *> deallocOps, freeOps, returnOps;
    entryFn.walk([&](Operation *op) {
      if (auto call = dyn_cast<LLVM::CallOp>(op)) {
        auto callee = call.getCallee();
        if (callee && *callee == "dealloc_helper")
          deallocOps.push_back(op);
        else if (callee && *callee == "free")
          freeOps.push_back(op);
      } else if (isa<LLVM::ReturnOp>(op)) {
        returnOps.push_back(op);
      }
    });

    for (Operation *op : deallocOps)
      emitPrintf(module, builder, op, "[exec] dealloc_helper\n");

    for (Operation *op : freeOps) {
      Value freePtr = op->getOperand(0);
      emitPrintfPtr(module, builder, op, "[exec] free 0x%lx\n", freePtr);
    }

    for (Operation *op : returnOps)
      emitPrintf(module, builder, op, "[exec] llvm.return\n");

    // Also instrument mapPAToVA_dsp and allocPA_dsp in the entry function.
    instrumentMapAndAllocCalls(entryFn);
  }
};

} // namespace

namespace mlir {
namespace hexagon {

std::unique_ptr<Pass> createHexagonPrintArgPointersPass() {
  return std::make_unique<HexagonPrintArgPointersPass>();
}

} // namespace hexagon
} // namespace mlir
