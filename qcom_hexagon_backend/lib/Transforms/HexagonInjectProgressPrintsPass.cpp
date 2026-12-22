//===- HexagonInjectProgressPrintsPass.cpp - Inject printf progress ------===//
//
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause.
// For more license information:
//   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
//
//===----------------------------------------------------------------------===//
//
// Injects one model-entry marker and direct return timing. The top-level public
// entry function (e.g. @main/@gemma) prints:
//   [progress] <funcname>  dt=0us\n
// once per model invocation. This marker separates the warm-up from the
// measured invocation; outlined functions do not print `[progress]` records.
// The public entry function and every private outlined function
// (@__outlined_generic_N) print this record at return:
//   [kernel-time] <funcname> id=<id> parent=<parent> thread=<ptr>
//       start=<us>us end=<us>us duration=<us>us\n
// and measures the inclusive interval between entry and return. The timer
// starts after the model-entry marker when present and stops before the return
// printf, so a function's own log calls are not part of its duration.
// The per-thread address and absolute timestamps let the host recorder report
// the gap between a selected function's end and its next selected function's
// start on that same thread.
//
// Nesting is recorded explicitly because log order does not recover it once
// threads interleave their output. Each selected function gets a compile-time
// id (walk index + 1; 0 means "no caller"), and a thread-local i32 global
// @__kernel_current holds the id running on this thread. On entry a function
// saves the incoming value to a stack slot and publishes its own id; at each
// return it prints the saved value as `parent=` and restores it.
//
// Run after FuncToLLVM so the IR is in LLVM dialect.
// `printf` and `HAP_perf_get_time_us` are declared extern if not already
// present. String constants are module-level LLVM globals.
//===----------------------------------------------------------------------===//

#include "hexagon/Transforms/Passes.h"

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/SmallString.h"

using namespace mlir;

namespace {

static LLVM::LLVMFuncOp getOrDeclarePrintf(ModuleOp module, OpBuilder &b) {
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

static LLVM::LLVMFuncOp getOrDeclareHapPerfGetTimeUs(ModuleOp module,
                                                     OpBuilder &b) {
  if (auto fn = module.lookupSymbol<LLVM::LLVMFuncOp>("HAP_perf_get_time_us"))
    return fn;
  auto *ctx = module.getContext();
  auto i64Ty = IntegerType::get(ctx, 64);
  auto fnTy = LLVM::LLVMFunctionType::get(i64Ty, {}, /*isVarArg=*/false);
  OpBuilder::InsertionGuard g(b);
  b.setInsertionPointToStart(module.getBody());
  auto fn = LLVM::LLVMFuncOp::create(b, module.getLoc(), "HAP_perf_get_time_us",
                                     fnTy);
  fn.setLinkage(LLVM::Linkage::External);
  return fn;
}

// Id of the selected function currently running on this thread; 0 means none.
static constexpr StringRef kCurrentKernelSym = "__kernel_current";

// Returns (or creates) the thread-local @__kernel_current global (i32, init 0).
// Thread-local so a worker thread sees only its own nesting. Under -fPIC this
// resolves via __tls_get_addr, which libdl.a provides.
static LLVM::GlobalOp getOrCreateCurrentKernelGlobal(ModuleOp module,
                                                     OpBuilder &b) {
  if (auto g = module.lookupSymbol<LLVM::GlobalOp>(kCurrentKernelSym))
    return g;
  auto *ctx = module.getContext();
  auto i32Ty = IntegerType::get(ctx, 32);
  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToStart(module.getBody());
  return LLVM::GlobalOp::create(b, module.getLoc(), i32Ty, /*isConstant=*/false,
                                LLVM::Linkage::Internal, kCurrentKernelSym,
                                b.getIntegerAttr(i32Ty, 0), /*alignment=*/0,
                                /*addrSpace=*/0,
                                /*dsoLocal=*/false, /*thread_local_=*/true);
}

// Returns the address of @__kernel_current for the calling thread. A bare
// addressof would name the template, not the per-thread copy.
static Value buildCurrentKernelAddr(OpBuilder &b, Location loc,
                                    MLIRContext *ctx) {
  auto ptrTy = LLVM::LLVMPointerType::get(ctx);
  Value global =
      LLVM::AddressOfOp::create(b, loc, ptrTy, kCurrentKernelSym).getResult();
  return LLVM::ThreadlocalAddressOp::create(b, loc, ptrTy, global).getRes();
}

static Value buildStringPtr(ModuleOp module, OpBuilder &b, Location loc,
                            StringRef content) {
  auto *ctx = module.getContext();
  auto ptrTy = LLVM::LLVMPointerType::get(ctx);
  auto i64Ty = IntegerType::get(ctx, 64);
  auto i8Ty = IntegerType::get(ctx, 8);

  llvm::SmallString<128> name(".pstr.");
  for (char c : content)
    name += (c == '\n' || !isprint((unsigned char)c)) ? '_' : c;

  auto arrTy = LLVM::LLVMArrayType::get(i8Ty, content.size() + 1);

  if (!module.lookupSymbol(name)) {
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

struct HexagonInjectProgressPrintsPass
    : public PassWrapper<HexagonInjectProgressPrintsPass,
                         OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(HexagonInjectProgressPrintsPass)

  StringRef getArgument() const final {
    return "hexagon-inject-progress-prints";
  }
  StringRef getDescription() const final {
    return "Inject one top-level entry marker and direct inclusive return "
           "durations with HAP_perf_get_time_us (post-FuncToLLVM)";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<LLVM::LLVMDialect>();
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    OpBuilder builder(module.getContext());

    SmallVector<LLVM::LLVMFuncOp> targets;
    LLVM::LLVMFuncOp entryFn;
    module.walk([&](LLVM::LLVMFuncOp fn) {
      if (fn.isExternal())
        return;
      StringRef name = fn.getName();
      if (!fn.isPrivate()) {
        targets.push_back(fn);
        entryFn = fn; // last non-private = entry (typically @main)
      } else if (name.contains("__outlined_generic_") ||
                 name.contains("__merged_outlined_generic_")) {
        targets.push_back(fn);
      }
    });
    if (targets.empty())
      return;

    getOrDeclarePrintf(module, builder);
    getOrDeclareHapPerfGetTimeUs(module, builder);
    getOrCreateCurrentKernelGlobal(module, builder);

    auto *ctx = module.getContext();
    auto i32Ty = IntegerType::get(ctx, 32);
    auto i64Ty = IntegerType::get(ctx, 64);
    auto ptrTy = LLVM::LLVMPointerType::get(ctx);
    auto hapFnTy = LLVM::LLVMFunctionType::get(i64Ty, {}, false);
    auto printfTy =
        LLVM::LLVMFunctionType::get(i32Ty, {ptrTy}, /*isVarArg=*/true);

    for (auto [index, fn] : llvm::enumerate(targets)) {
      Block &entry = fn.getBody().front();
      builder.setInsertionPointToStart(&entry);
      Location loc = fn.getLoc();

      // Ids start at 1 so 0 can mean "no caller" in the thread-local slot.
      int32_t myId = static_cast<int32_t>(index) + 1;

      SmallVector<LLVM::ReturnOp> returnOps;
      fn.walk([&](LLVM::ReturnOp returnOp) { returnOps.push_back(returnOp); });

      // Entry-block slots dominate every return in this invocation. Allocas
      // rather than globals so recursion and repeated calls each recover their
      // own start time and caller.
      Value one = LLVM::ConstantOp::create(builder, loc, i64Ty,
                                           builder.getI64IntegerAttr(1));
      Value startAddr = LLVM::AllocaOp::create(builder, loc, ptrTy, i64Ty, one,
                                               /*alignment=*/8);
      Value savedParentAddr = LLVM::AllocaOp::create(builder, loc, ptrTy, i32Ty,
                                                     one, /*alignment=*/4);

      bool isEntry = (fn == entryFn);
      if (isEntry) {
        Value zero = LLVM::ConstantOp::create(builder, loc, i64Ty,
                                              builder.getI64IntegerAttr(0));
        std::string progressFmt =
            "[progress] " + fn.getName().str() + "  dt=%lluus\n";
        Value progressFmtPtr =
            buildStringPtr(module, builder, loc, progressFmt);
        auto progressCall =
            LLVM::CallOp::create(builder, loc, TypeRange{i32Ty},
                                 FlatSymbolRefAttr::get(ctx, "printf"),
                                 ValueRange{progressFmtPtr, zero});
        progressCall->setAttr("var_callee_type", TypeAttr::get(printfTy));
      }

      // Remember whoever was running on this thread, then publish our own id
      // for any callee to read as its parent.
      Value currentAddr = buildCurrentKernelAddr(builder, loc, ctx);
      Value parentId = LLVM::LoadOp::create(builder, loc, i32Ty, currentAddr);
      LLVM::StoreOp::create(builder, loc, parentId, savedParentAddr);
      Value myIdVal = LLVM::ConstantOp::create(builder, loc, i32Ty,
                                               builder.getI32IntegerAttr(myId));
      LLVM::StoreOp::create(builder, loc, myIdVal, currentAddr);

      // Start after the entry marker so its cost is excluded.
      Value start =
          LLVM::CallOp::create(
              builder, loc, hapFnTy,
              FlatSymbolRefAttr::get(ctx, "HAP_perf_get_time_us"), ValueRange{})
              .getResult();
      LLVM::StoreOp::create(builder, loc, start, startAddr);

      std::string durationFmt = "[kernel-time] " + fn.getName().str() +
                                " id=" + std::to_string(myId) +
                                " parent=%d thread=%p start=%lluus"
                                " end=%lluus duration=%lluus\n";
      for (LLVM::ReturnOp returnOp : returnOps) {
        builder.setInsertionPoint(returnOp);
        Location returnLoc = returnOp.getLoc();
        Value end = LLVM::CallOp::create(
                        builder, returnLoc, hapFnTy,
                        FlatSymbolRefAttr::get(ctx, "HAP_perf_get_time_us"),
                        ValueRange{})
                        .getResult();
        Value startAtReturn =
            LLVM::LoadOp::create(builder, returnLoc, i64Ty, startAddr);
        Value duration =
            LLVM::SubOp::create(builder, returnLoc, end, startAtReturn);
        Value savedParent =
            LLVM::LoadOp::create(builder, returnLoc, i32Ty, savedParentAddr);
        Value durationFmtPtr =
            buildStringPtr(module, builder, returnLoc, durationFmt);
        auto durationCall = LLVM::CallOp::create(
            builder, returnLoc, TypeRange{i32Ty},
            FlatSymbolRefAttr::get(ctx, "printf"),
            ValueRange{durationFmtPtr, savedParent, currentAddr, startAtReturn,
                       end, duration});
        durationCall->setAttr("var_callee_type", TypeAttr::get(printfTy));

        // Hand the slot back to the caller.
        Value currentAddrAtReturn =
            buildCurrentKernelAddr(builder, returnLoc, ctx);
        LLVM::StoreOp::create(builder, returnLoc, savedParent,
                              currentAddrAtReturn);
      }
    }
  }
};

} // namespace

namespace mlir {
namespace hexagon {

std::unique_ptr<Pass> createHexagonInjectProgressPrintsPass() {
  return std::make_unique<HexagonInjectProgressPrintsPass>();
}

} // namespace hexagon
} // namespace mlir
