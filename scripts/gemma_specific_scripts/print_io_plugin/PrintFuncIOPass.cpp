//===- PrintFuncIOPass.cpp - Print linalg generic I/O values (x86) -------===//
//
// Out-of-tree MLIR pass plugin.
//
// Pass name  : --print-func-io
// Pass option: --print-func-io=num-values=<N> (default: 10 first+last values)
//
// Runs AFTER one-shot-bufferize and BEFORE convert-func-to-llvm.
// At that stage all tensors have been lowered to memrefs, and the func/arith/
// memref dialects are still intact.
//
// For every func in the module the pass injects:
//   - At entry: one call to x86_print_memref_values_f32/i32/i8 per memref arg
//     with a statically known shape.
//   - Before every return: one such call per memref return value.
//
// The runtime functions (x86_print_memref_values_f32/i32/i8,
// x86_print_func_banner) are declared as external func.func private and
// implemented in X86PrintRuntimeUtils.c, which must be linked into the final
// executable.
//
// Argument index encoding (same as PrintRuntimeDSP.cc):
//   arg_index >= 0  => "argN"
//   arg_index  < 0  => "ret(-arg_index-1)"  (ret0=-1, ret1=-2, ...)
//
//===----------------------------------------------------------------------===//

#include "PrintFuncIOPass.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Tools/Plugins/PassPlugin.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Compiler.h"

using namespace mlir;

// ─── helpers ─────────────────────────────────────────────────────────────────

static SmallVector<int64_t> computeStrides(ArrayRef<int64_t> shape) {
  SmallVector<int64_t> strides(shape.size());
  int64_t s = 1;
  for (int i = (int)shape.size() - 1; i >= 0; --i) {
    strides[i] = s;
    s *= shape[i];
  }
  return strides;
}

enum class MemRefLayoutStatus { Contiguous, Dynamic, NonContiguous };

static MemRefLayoutStatus getLayoutStatus(MemRefType t) {
  SmallVector<int64_t> strides;
  int64_t offset;
  if (failed(t.getStridesAndOffset(strides, offset)))
    return MemRefLayoutStatus::Dynamic;
  if (offset == ShapedType::kDynamic)
    return MemRefLayoutStatus::Dynamic;
  for (int64_t stride : strides)
    if (stride == ShapedType::kDynamic)
      return MemRefLayoutStatus::Dynamic;
  if (offset != 0 || strides != computeStrides(t.getShape()))
    return MemRefLayoutStatus::NonContiguous;
  return MemRefLayoutStatus::Contiguous;
}

static bool isInstrumentable(MemRefType t, func::FuncOp fn,
                             bool &hasUnsupportedMemref,
                             bool &hasReportedUnsupportedMemref,
                             bool &hasReportedDynamicLayout) {
  Type elem = t.getElementType();
  if (elem.isInteger(16)) {
    if (!hasReportedUnsupportedMemref) {
      mlir::emitError(fn.getLoc())
          << "print-func-io does not support i16 memrefs; i16 printing "
             "support is needed (memref type: "
          << t << ")";
      hasReportedUnsupportedMemref = true;
    }
    hasUnsupportedMemref = true;
    return false;
  }
  if (!t.hasStaticShape() || t.getRank() == 0)
    return false;
  if (!(elem.isF32() || elem.isInteger(32) || elem.isInteger(8) ||
        elem.isInteger(1)))
    return false;
  MemRefLayoutStatus layoutStatus = getLayoutStatus(t);
  if (layoutStatus == MemRefLayoutStatus::Dynamic) {
    if (!hasReportedDynamicLayout) {
      mlir::emitWarning(fn.getLoc())
          << "print-func-io skipped memrefs with dynamic strides or offset; "
             "support for non-contiguous layouts is needed (example type: "
          << t << ")";
      hasReportedDynamicLayout = true;
    }
    return false;
  }
  if (layoutStatus == MemRefLayoutStatus::NonContiguous) {
    if (!hasReportedUnsupportedMemref) {
      mlir::emitError(fn.getLoc())
          << "print-func-io does not support non-contiguous memref layouts; "
             "support is needed (memref type: "
          << t << ")";
      hasReportedUnsupportedMemref = true;
    }
    hasUnsupportedMemref = true;
    return false;
  }
  return true;
}

// Returns the runtime function name for printing a memref of `elemTy`.
// Maps to symbols in X86PrintRuntimeUtils.c.
static StringRef runtimeFnName(Type elemTy) {
  if (elemTy.isF32())
    return "x86_print_memref_values_f32";
  if (elemTy.isInteger(32))
    return "x86_print_memref_values_i32";
  // i8 and i1 are printed through the byte runtime.
  return "x86_print_memref_values_i8";
}

// Ensure the func declaration for `name` exists in the module.
// Signature: (ptr:i64, rank:i64, shape_ptr:i64, strides_ptr:i64,
//             offset:i64, num_values:i64, func_name:i64, arg_idx:i64) -> ()
static void ensureRuntimeDecl(ModuleOp module, OpBuilder &b, StringRef name) {
  if (module.lookupSymbol(name))
    return;
  OpBuilder::InsertionGuard g(b);
  b.setInsertionPointToStart(module.getBody());
  auto i64 = b.getI64Type();
  auto fnTy = b.getFunctionType({i64, i64, i64, i64, i64, i64, i64, i64}, {});
  auto fn = func::FuncOp::create(b, module.getLoc(), name, fnTy);
  fn.setVisibility(SymbolTable::Visibility::Private);
}

// Declare: void x86_print_func_banner(i64 name_ptr, i32 is_entry)
static void ensureBannerDecl(ModuleOp module, OpBuilder &b) {
  StringRef name = "x86_print_func_banner";
  if (module.lookupSymbol(name))
    return;
  OpBuilder::InsertionGuard g(b);
  b.setInsertionPointToStart(module.getBody());
  auto fnTy = b.getFunctionType({b.getI64Type(), b.getI32Type()}, {});
  auto fn = func::FuncOp::create(b, module.getLoc(), name, fnTy);
  fn.setVisibility(SymbolTable::Visibility::Private);
}

// ─── getOrCreate a global constant string, return pointer (as index/i64) ─────
static Value getOrCreateFuncNamePtr(ModuleOp module, OpBuilder &b, Location loc,
                                    StringRef funcName) {
  auto *ctx = module.getContext();
  auto i64Ty = b.getI64Type();
  auto i8Ty = b.getIntegerType(8);

  std::string globalName = "__fn_name_" + funcName.str();
  if (!module.lookupSymbol<LLVM::GlobalOp>(globalName)) {
    OpBuilder::InsertionGuard g(b);
    b.setInsertionPointToStart(module.getBody());
    std::string s = funcName.str() + '\0';
    auto arrTy = LLVM::LLVMArrayType::get(i8Ty, s.size());
    LLVM::GlobalOp::create(b, module.getLoc(), arrTy, /*isConstant=*/true,
                           LLVM::Linkage::Internal, globalName,
                           b.getStringAttr(s));
  }
  // Return as i64 (pointer-as-integer) so we can pass through the func ABI
  // using index types without switching to the LLVM dialect.
  auto ptrVal = LLVM::AddressOfOp::create(
                    b, loc, LLVM::LLVMPointerType::get(ctx), globalName)
                    .getResult();
  auto i64Val = LLVM::PtrToIntOp::create(b, loc, i64Ty, ptrVal);
  return i64Val;
}

// ─── emit the print call for a single memref value ───────────────────────────
static void emitPrintCall(ModuleOp module, OpBuilder &b, Location loc,
                          Value memrefVal, StringRef funcName, int64_t argIndex,
                          int64_t numVals) {
  auto memrefTy = cast<MemRefType>(memrefVal.getType());
  ArrayRef<int64_t> shape = memrefTy.getShape();
  auto strides = computeStrides(shape);
  int64_t rank = memrefTy.getRank();

  Type elem = memrefTy.getElementType();
  ensureRuntimeDecl(module, b, runtimeFnName(elem));

  auto i64Ty = b.getI64Type();
  auto i64PtrTy = LLVM::LLVMPointerType::get(b.getContext());

  // base pointer as i64
  Value baseIdx =
      memref::ExtractAlignedPointerAsIndexOp::create(b, loc, memrefVal);
  Value baseI64 = arith::IndexCastOp::create(b, loc, i64Ty, baseIdx);

  // Allocate flat i64 arrays for shape and strides via llvm.alloca so that
  // GEP-indexed stores land at the correct byte offsets. Using memref::AllocaOp
  // produces a full ranked-memref descriptor struct, making GEP[i] point into
  // the descriptor's ptr fields rather than the values array.
  auto rankConst =
      LLVM::ConstantOp::create(b, loc, i64Ty, b.getI64IntegerAttr(rank));

  Value shapeAlloca = LLVM::AllocaOp::create(b, loc, i64PtrTy, i64Ty, rankConst,
                                             /*alignment=*/8);
  Value strAlloca = LLVM::AllocaOp::create(b, loc, i64PtrTy, i64Ty, rankConst,
                                           /*alignment=*/8);

  for (int64_t i = 0; i < rank; ++i) {
    auto idx = LLVM::ConstantOp::create(b, loc, i64Ty, b.getI64IntegerAttr(i));
    Value sPtr = LLVM::GEPOp::create(b, loc, i64PtrTy, i64Ty, shapeAlloca,
                                     ValueRange{idx});
    LLVM::StoreOp::create(
        b, loc,
        LLVM::ConstantOp::create(b, loc, i64Ty, b.getI64IntegerAttr(shape[i])),
        sPtr);
    Value tPtr = LLVM::GEPOp::create(b, loc, i64PtrTy, i64Ty, strAlloca,
                                     ValueRange{idx});
    LLVM::StoreOp::create(b, loc,
                          LLVM::ConstantOp::create(
                              b, loc, i64Ty, b.getI64IntegerAttr(strides[i])),
                          tPtr);
  }

  Value shapeI64 = LLVM::PtrToIntOp::create(b, loc, i64Ty, shapeAlloca);
  Value strI64 = LLVM::PtrToIntOp::create(b, loc, i64Ty, strAlloca);

  Value rankVal = arith::ConstantOp::create(b, loc, b.getI64IntegerAttr(rank));
  Value offsetVal = arith::ConstantOp::create(b, loc, b.getI64IntegerAttr(0));
  Value numValsVal =
      arith::ConstantOp::create(b, loc, b.getI64IntegerAttr(numVals));
  Value argIdxVal =
      arith::ConstantOp::create(b, loc, b.getI64IntegerAttr(argIndex));
  Value namePtr = getOrCreateFuncNamePtr(module, b, loc, funcName);

  func::CallOp::create(b, loc, TypeRange{}, runtimeFnName(elem),
                       ValueRange{baseI64, rankVal, shapeI64, strI64, offsetVal,
                                  numValsVal, namePtr, argIdxVal});
}

// ─── emit the banner call
// ─────────────────────────────────────────────────────
static void emitBannerCall(ModuleOp module, OpBuilder &b, Location loc,
                           StringRef funcName, bool isEntry) {
  ensureBannerDecl(module, b);
  Value namePtr = getOrCreateFuncNamePtr(module, b, loc, funcName);
  Value flag = arith::ConstantOp::create(
      b, loc, b.getIntegerAttr(b.getI32Type(), isEntry ? 1 : 0));
  func::CallOp::create(b, loc, TypeRange{}, "x86_print_func_banner",
                       ValueRange{namePtr, flag});
}

// ─── the pass ────────────────────────────────────────────────────────────────

struct PrintFuncIOPass
    : public PassWrapper<PrintFuncIOPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PrintFuncIOPass)

  int64_t numValues = 10;

  PrintFuncIOPass() = default;
  PrintFuncIOPass(const PrintFuncIOPass &other) = default;

  LogicalResult initializeOptions(
      StringRef options,
      function_ref<LogicalResult(const Twine &)> errorHandler) override {
    // Parse "num-values=<N>" from the options string.
    // e.g. --print-func-io{num-values=130}
    SmallVector<StringRef, 4> pairs;
    options.split(pairs, ' ');
    for (StringRef kv : pairs) {
      kv = kv.trim();
      if (kv.empty())
        continue;
      auto [key, val] = kv.split('=');
      if (key.trim() == "num-values") {
        int64_t v;
        if (val.trim().getAsInteger(10, v))
          return errorHandler("invalid num-values: " + val);
        numValues = v;
      } else {
        return errorHandler("unknown option: " + key);
      }
    }
    return success();
  }

  std::unique_ptr<mlir::Pass> clonePass() const override {
    return std::make_unique<PrintFuncIOPass>(*this);
  }

  StringRef getArgument() const final { return "print-func-io"; }
  StringRef getDescription() const final {
    return "Inject x86_print_memref_values calls at func entry (args) and "
           "before return (ret values). Runs after OSB, before func-to-llvm. "
           "Link with X86PrintRuntimeUtils.c.";
  }

  void getDependentDialects(DialectRegistry &reg) const override {
    reg.insert<arith::ArithDialect, func::FuncDialect, memref::MemRefDialect,
               LLVM::LLVMDialect>();
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    OpBuilder b(module.getContext());
    bool hasUnsupportedMemref = false;
    bool hasReportedUnsupportedMemref = false;
    bool hasReportedDynamicLayout = false;

    module.walk([&](func::FuncOp fn) {
      if (fn.isDeclaration())
        return;

      Location loc = fn.getLoc();
      StringRef fnName = fn.getName();

      // ── Find instrumentable returns before deciding whether to emit a
      // banner.
      SmallVector<unsigned> retMemrefIdx;
      auto resultTys = fn.getFunctionType().getResults();
      for (unsigned i = 0; i < resultTys.size(); ++i)
        if (auto mTy = dyn_cast<MemRefType>(resultTys[i]))
          if (isInstrumentable(mTy, fn, hasUnsupportedMemref,
                               hasReportedUnsupportedMemref,
                               hasReportedDynamicLayout))
            retMemrefIdx.push_back(i);

      // ── Instrument entry (arguments) ──────────────────────────────────────
      SmallVector<std::pair<int64_t, BlockArgument>> toInstrument;
      int64_t argIdx = 0;
      for (BlockArgument arg : fn.getArguments()) {
        if (auto mTy = dyn_cast<MemRefType>(arg.getType()))
          if (isInstrumentable(mTy, fn, hasUnsupportedMemref,
                               hasReportedUnsupportedMemref,
                               hasReportedDynamicLayout))
            toInstrument.push_back({argIdx, arg});
        ++argIdx;
      }

      if (!toInstrument.empty() || !retMemrefIdx.empty()) {
        Block &entry = fn.getBody().front();
        b.setInsertionPointToStart(&entry);
        emitBannerCall(module, b, loc, fnName, /*isEntry=*/true);
        for (auto [idx, arg] : toInstrument)
          emitPrintCall(module, b, loc, arg, fnName, idx, numValues);
      }

      // ── Instrument before each return (return values) ─────────────────────
      if (!retMemrefIdx.empty()) {
        fn.walk([&](func::ReturnOp ret) {
          b.setInsertionPoint(ret);
          emitBannerCall(module, b, ret.getLoc(), fnName, /*isEntry=*/false);
          for (unsigned i : retMemrefIdx) {
            Value rv = ret.getOperand(i);
            // encode: ret0 = -1, ret1 = -2, …
            int64_t encoded = -static_cast<int64_t>(i + 1);
            emitPrintCall(module, b, ret.getLoc(), rv, fnName, encoded,
                          numValues);
          }
        });
      }
    });

    if (hasUnsupportedMemref)
      signalPassFailure();
  }
};

// ─── plugin entry point ──────────────────────────────────────────────────────

extern "C" __attribute__((visibility("default"))) ::mlir::PassPluginLibraryInfo
mlirGetPassPluginInfo() {
  return {MLIR_PLUGIN_API_VERSION, "PrintFuncIO", "0.1", []() {
            mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> {
              return std::make_unique<PrintFuncIOPass>();
            });
          }};
}

void registerPrintFuncIOPass() {
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> {
    return std::make_unique<PrintFuncIOPass>();
  });
}
