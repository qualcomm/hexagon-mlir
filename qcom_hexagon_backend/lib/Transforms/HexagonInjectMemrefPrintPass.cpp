//===- HexagonInjectMemrefPrintPass.cpp - Inject memref print calls -------===//
//
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause.
// For more license information:
//   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
//
//===----------------------------------------------------------------------===//
//
// Injects runtime calls to print memref values at function entry (for args)
// and before function return (for returned memrefs).
// Runs before FinalizeMemRefToLLVMConversionPass. Only instruments memrefs
// with statically known shapes. For each memref, extracts:
//   - Base pointer (from memref descriptor)
//   - Shape (from static memref type)
//   - Strides (computed from static shape, assuming contiguous layout)
//   - Offset (0 for static memrefs)
//
// Then calls: hexagon_print_memref_values(base_ptr, rank, shape_ptr,
//                                         strides_ptr, offset, num_values,
//                                         element_type_id, func_name,
//                                         arg_index)
//
// arg_index convention: >= 0 for function arguments, < 0 for return values
// (return index i is encoded as -(i+1), so ret0 = -1, ret1 = -2, etc.)
//
//===----------------------------------------------------------------------===//

#include "hexagon/Transforms/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Debug.h"

using namespace mlir;

#define DEBUG_TYPE "hexagon-inject-memref-print"

namespace {

// Compute strides for a contiguous memref layout
static SmallVector<int64_t> computeStrides(ArrayRef<int64_t> shape) {
  SmallVector<int64_t> strides;
  if (shape.empty())
    return strides;

  int64_t stride = 1;
  for (int i = shape.size() - 1; i >= 0; --i) {
    strides.insert(strides.begin(), stride);
    stride *= shape[i];
  }
  return strides;
}

// Returns true if memrefTy is eligible for instrumentation
static bool isInstrumentableMemref(MemRefType memrefTy) {
  if (!memrefTy.hasStaticShape() || memrefTy.getRank() == 0)
    return false;
  return memrefTy.getElementType().isF32() ||
         memrefTy.getElementType().isInteger(32) ||
         memrefTy.getElementType().isInteger(1);
}

struct HexagonInjectMemrefPrintPass
    : public PassWrapper<HexagonInjectMemrefPrintPass,
                         OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(HexagonInjectMemrefPrintPass)

  int64_t numValues = 5;

  HexagonInjectMemrefPrintPass() = default;
  HexagonInjectMemrefPrintPass(int64_t numVals) : numValues(numVals) {}

  StringRef getArgument() const final { return "hexagon-inject-memref-print"; }
  StringRef getDescription() const final {
    return "Inject runtime calls to print memref values at function entry and "
           "before return (before FinalizeMemRefToLLVMConversionPass). Only "
           "instruments memrefs with statically known shapes.";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, memref::MemRefDialect,
                    func::FuncDialect, LLVM::LLVMDialect>();
  }

  // Injects a print call for `memrefVal` at the current builder insertion
  // point. `argIndex` >= 0 for function arguments; for return values use
  // -(returnIndex + 1) so ret0 = -1, ret1 = -2, etc.
  void injectMemrefPrint(OpBuilder &builder, ModuleOp module, func::FuncOp fn,
                         Value memrefVal, int64_t argIndex, Location loc) {
    auto memrefTy = cast<MemRefType>(memrefVal.getType());
    auto shape = memrefTy.getShape();
    auto strides = computeStrides(shape);

    StringRef fnName;
    if (memrefTy.getElementType().isF32())
      fnName = "hexagon_print_memref_values_f32";
    else if (memrefTy.getElementType().isInteger(32))
      fnName = "hexagon_print_memref_values_i32";
    else if (memrefTy.getElementType().isInteger(1))
      fnName = "hexagon_print_memref_values_i1";
    else
      return;

    // Extract base pointer from memref and convert to i32
    auto basePtr =
        memref::ExtractAlignedPointerAsIndexOp::create(builder, loc, memrefVal);
    auto basePtrI32 =
        arith::IndexCastOp::create(builder, loc, builder.getI32Type(), basePtr);

    // Build shape array
    auto shapeMemrefTy =
        MemRefType::get({(int64_t)shape.size()}, builder.getI64Type());
    auto shapeMemref = memref::AllocaOp::create(builder, loc, shapeMemrefTy);
    for (size_t i = 0; i < shape.size(); ++i) {
      auto idx =
          arith::ConstantOp::create(builder, loc, builder.getIndexAttr(i));
      auto val = arith::ConstantOp::create(builder, loc,
                                           builder.getI64IntegerAttr(shape[i]));
      memref::StoreOp::create(builder, loc, val, shapeMemref, ValueRange{idx});
    }
    auto shapePtr = memref::ExtractAlignedPointerAsIndexOp::create(builder, loc,
                                                                   shapeMemref);
    auto shapePtrI32 = arith::IndexCastOp::create(
        builder, loc, builder.getI32Type(), shapePtr);

    // Build strides array
    auto stridesMemrefTy =
        MemRefType::get({(int64_t)strides.size()}, builder.getI64Type());
    auto stridesMemref =
        memref::AllocaOp::create(builder, loc, stridesMemrefTy);
    for (size_t i = 0; i < strides.size(); ++i) {
      auto idx =
          arith::ConstantOp::create(builder, loc, builder.getIndexAttr(i));
      auto val = arith::ConstantOp::create(
          builder, loc, builder.getI64IntegerAttr(strides[i]));
      memref::StoreOp::create(builder, loc, val, stridesMemref,
                              ValueRange{idx});
    }
    auto stridesPtr = memref::ExtractAlignedPointerAsIndexOp::create(
        builder, loc, stridesMemref);
    auto stridesPtrI32 = arith::IndexCastOp::create(
        builder, loc, builder.getI32Type(), stridesPtr);

    auto rankVal = arith::ConstantOp::create(
        builder, loc, builder.getI64IntegerAttr(memrefTy.getRank()));
    auto offsetVal =
        arith::ConstantOp::create(builder, loc, builder.getI64IntegerAttr(0));
    auto numValsVal = arith::ConstantOp::create(
        builder, loc, builder.getI64IntegerAttr(numValues));
    auto argIdxVal = arith::ConstantOp::create(
        builder, loc, builder.getI64IntegerAttr(argIndex));

    std::string globalName = "func_name_" + fn.getName().str();
    auto globalOp = module.lookupSymbol<LLVM::GlobalOp>(globalName);
    auto funcNamePtr = LLVM::AddressOfOp::create(builder, loc, globalOp);

    auto ptrTy = LLVM::LLVMPointerType::get(builder.getContext());
    auto basePtrLLVM =
        LLVM::IntToPtrOp::create(builder, loc, ptrTy, ValueRange{basePtrI32});
    auto shapePtrLLVM =
        LLVM::IntToPtrOp::create(builder, loc, ptrTy, ValueRange{shapePtrI32});
    auto stridesPtrLLVM = LLVM::IntToPtrOp::create(builder, loc, ptrTy,
                                                   ValueRange{stridesPtrI32});

    SmallVector<Value> callOperands = {basePtrLLVM,    rankVal,   shapePtrLLVM,
                                       stridesPtrLLVM, offsetVal, numValsVal,
                                       funcNamePtr,    argIdxVal};
    func::CallOp::create(builder, loc, TypeRange{}, fnName, callOperands);

    llvm::errs() << "    [injected] call " << fnName
                 << " for index=" << argIndex << " with " << numValues
                 << " values\n";
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    OpBuilder builder(module.getContext());

    llvm::errs() << "[HexagonInjectMemrefPrintPass] Processing module\n";

    // Declare type-specific runtime functions at module level
    auto i64Ty = builder.getI64Type();
    auto ptrTy = LLVM::LLVMPointerType::get(builder.getContext());
    SmallVector<Type> argTypes = {ptrTy, i64Ty, ptrTy, ptrTy,
                                  i64Ty, i64Ty, ptrTy, builder.getI64Type()};
    auto fnType = builder.getFunctionType(argTypes, {});

    for (StringRef fnName :
         {"hexagon_print_memref_values_f32", "hexagon_print_memref_values_i32",
          "hexagon_print_memref_values_i1"}) {
      if (!module.lookupSymbol(fnName)) {
        OpBuilder::InsertionGuard g(builder);
        builder.setInsertionPointToStart(module.getBody());
        auto printFn = func::FuncOp::create(module.getLoc(), fnName, fnType);
        printFn.setVisibility(SymbolTable::Visibility::Private);
        builder.insert(printFn);
        llvm::errs() << "  [declared] " << fnName << "\n";
      }
    }

    // Collect all function names that will be instrumented (args or returns)
    SmallVector<StringRef> funcNames;
    module.walk([&](func::FuncOp fn) {
      for (BlockArgument arg : fn.getArguments()) {
        if (auto memrefTy = dyn_cast<MemRefType>(arg.getType()))
          if (isInstrumentableMemref(memrefTy)) {
            funcNames.push_back(fn.getName());
            return;
          }
      }
      for (Type resTy : fn.getFunctionType().getResults()) {
        if (auto memrefTy = dyn_cast<MemRefType>(resTy))
          if (isInstrumentableMemref(memrefTy)) {
            funcNames.push_back(fn.getName());
            return;
          }
      }
    });

    // Create global string constants for all function names at module level
    {
      OpBuilder::InsertionGuard g(builder);
      builder.setInsertionPointToStart(module.getBody());
      for (StringRef funcName : funcNames) {
        std::string globalName = "func_name_" + funcName.str();
        if (!module.lookupSymbol(globalName)) {
          std::string strWithNull = funcName.str() + "\0";
          auto strAttr = builder.getStringAttr(strWithNull);
          auto arrayTy =
              LLVM::LLVMArrayType::get(builder.getI8Type(), strWithNull.size());
          LLVM::GlobalOp::create(builder, module.getLoc(), arrayTy, true,
                                 LLVM::Linkage::Internal, globalName, strAttr);
        }
      }
    }

    // Walk all functions and inject instrumentation
    module.walk([&](func::FuncOp fn) {
      llvm::errs() << "[HexagonInjectMemrefPrintPass] Processing function: "
                   << fn.getName() << "\n";

      // --- Instrument arguments at function entry ---
      SmallVector<std::pair<unsigned, BlockArgument>> memrefArgs;
      unsigned argIdx = 0;
      for (BlockArgument arg : fn.getArguments()) {
        auto memrefTy = dyn_cast<MemRefType>(arg.getType());
        if (!memrefTy) {
          ++argIdx;
          continue;
        }
        if (isInstrumentableMemref(memrefTy)) {
          llvm::errs() << "  [instrument arg] arg" << argIdx << "\n";
          memrefArgs.push_back({argIdx, arg});
        } else {
          llvm::errs() << "  [skip arg] arg" << argIdx << "\n";
        }
        ++argIdx;
      }

      if (!memrefArgs.empty()) {
        Block &entry = fn.getBody().front();
        builder.setInsertionPointToStart(&entry);
        Location loc = fn.getLoc();
        for (auto [idx, memrefArg] : memrefArgs)
          injectMemrefPrint(builder, module, fn, memrefArg, (int64_t)idx, loc);
      }

      // --- Instrument return values before each return op ---
      // Collect eligible return value indices from the function type
      SmallVector<unsigned> returnMemrefIndices;
      auto resultTypes = fn.getFunctionType().getResults();
      for (unsigned i = 0; i < resultTypes.size(); ++i) {
        if (auto memrefTy = dyn_cast<MemRefType>(resultTypes[i]))
          if (isInstrumentableMemref(memrefTy))
            returnMemrefIndices.push_back(i);
      }

      if (!returnMemrefIndices.empty()) {
        fn.walk([&](func::ReturnOp returnOp) {
          builder.setInsertionPoint(returnOp);
          Location loc = returnOp.getLoc();
          for (unsigned i : returnMemrefIndices) {
            Value retVal = returnOp.getOperand(i);
            // Encode return index i as -(i+1) to distinguish from arg indices
            int64_t encodedIndex = -static_cast<int64_t>(i + 1);
            llvm::errs() << "  [instrument ret] ret" << i
                         << " (encoded=" << encodedIndex << ")\n";
            injectMemrefPrint(builder, module, fn, retVal, encodedIndex, loc);
          }
        });
      }

      if (memrefArgs.empty() && returnMemrefIndices.empty())
        llvm::errs() << "  [result] No instrumentable memrefs found\n";
    });
  }
};

} // namespace

namespace mlir {
namespace hexagon {

std::unique_ptr<Pass> createHexagonInjectMemrefPrintPass() {
  return std::make_unique<HexagonInjectMemrefPrintPass>();
}

std::unique_ptr<Pass> createHexagonInjectMemrefPrintPass(int64_t numValues) {
  return std::make_unique<HexagonInjectMemrefPrintPass>(numValues);
}

} // namespace hexagon
} // namespace mlir
