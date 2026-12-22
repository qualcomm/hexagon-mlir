//===- HexagonLWPInstrumentation.cpp - light weight profiler --------------===//
//
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause.
// For more license information:
//   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
//
//===----------------------------------------------------------------------===//
//
// A light weight profiler.
//===----------------------------------------------------------------------===//

#include "hexagon/Common/Common.h"
#include "hexagon/Dialect/HexagonMem/IR/HexagonMemDialect.h"
#include "hexagon/Transforms/OptionsParsing.h"
#include "hexagon/Transforms/Passes.h"
#include "hexagon/Transforms/Transforms.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Interfaces/FunctionImplementation.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/raw_ostream.h"

#include <string>

#define DEBUG_TYPE "hexagon-lwp-instrumentation"

#define DBGS() (llvm::dbgs() << '[' << DEBUG_TYPE << "] ")
#define DBG(X) LLVM_DEBUG(DBGS() << X << "\n")

using namespace std::literals;
using namespace mlir;
using namespace mlir::scf;
using namespace mlir::LLVM;
using namespace hexagon;

#define GEN_PASS_DEF_HEXAGONLWPPASS
#include "hexagon/Transforms/Passes.h.inc"

namespace {
struct HexagonLWPPass : public ::impl::HexagonLWPPassBase<HexagonLWPPass> {

  explicit HexagonLWPPass(const HexagonLWPPassOptions &options)
      : HexagonLWPPassBase(options) {}

  // Compute loop depth (distance to outermost loop)
  static int getLoopDepth(Operation *op) {
    int depth = 0;
    while (auto parent = dyn_cast_or_null<scf::ForOp>(op->getParentOp())) {
      ++depth;
      op = parent;
    }
    return depth;
  }

  // Check if a loop has at least one sibling scf.for loop
  static bool hasSiblingLoop(scf::ForOp forOp) {
    Operation *parentOp = forOp->getParentOp();
    if (!parentOp || parentOp->getNumRegions() == 0)
      return false;

    auto &block = parentOp->getRegion(0).front();
    for (auto &op : block) {
      if (&op != forOp.getOperation() && isa<scf::ForOp>(op))
        return true;
    }
    return false;
  }

  // Dump the location and ops info into a file so they can be postprocessed.
  void printLines(const std::vector<int> &lines, int loopId,
                  const std::vector<std::string> &opNames) const {
    static bool fileInitialized = false;
    const std::string filePath = "/tmp/lwp_infodump.txt";

    // Remove the stale file for fresh start.
    if (!fileInitialized) {
      if (llvm::sys::fs::exists(filePath)) {
        llvm::sys::fs::remove(filePath);
      }
      fileInitialized = true;
    }

    std::error_code EC;
    llvm::raw_fd_ostream fileStream(filePath, EC, llvm::sys::fs::OF_Append);

    if (EC) {
      llvm::errs() << "Error opening file: " << EC.message() << "\n";
      return;
    }

    fileStream << "Location ";
    for (size_t i = 0; i < lines.size(); ++i) {
      fileStream << lines[i];
      if (i != lines.size() - 1)
        fileStream << ", ";
    }

    fileStream << " corresponds to ID " << loopId << " | Collected ops: ";

    if (opNames.empty()) {
      fileStream << "\n";
    } else {
      for (size_t i = 0; i < opNames.size(); ++i) {
        fileStream << opNames[i];
        if (i != opNames.size() - 1)
          fileStream << ", ";
      }
      fileStream << "\n";
    }

    fileStream.flush();
  }

  // Get location info in a list.
  static std::vector<int> collectLoc(Location loc) {
    std::vector<int> lines;
    // FusedLoc can have nested FusedLoc.
    // Recursively get all the relevant locations in lines list.
    std::function<void(Location)> recurse = [&](Location loc) {
      if (auto fusedLoc = dyn_cast<FusedLoc>(loc)) {
        for (Location subLoc : fusedLoc.getLocations())
          recurse(subLoc);
      } else if (auto fileLoc = dyn_cast<FileLineColLoc>(loc)) {
        lines.push_back(fileLoc.getLine());
      }
    };

    recurse(loc);
    return lines;
  }

  // Collect ops of interest.
  std::vector<std::string> collectOps(scf::ForOp forOp) {
    std::vector<std::string> opNames;
    forOp.getBody()->walk([&](Operation *op) {
      // Filter out non-trivial operations
      auto opName = op->getName().getStringRef();

      if (opName == "memref.subview" || opName == "memref.load" ||
          opName == "memref.store" || opName == "vector.insertelement" ||
          opName == "vector.transfer_read" ||
          opName == "vector.transfer_write" || opName == "vector.broadcast" ||
          opName == "vector.extractelement" || opName == "affine.apply" ||
          opName == "cf.assert" || opName == "scf.yield" ||
          opName == "scf.for") {
        return;
      }

      if (auto reductionOp = dyn_cast<mlir::vector::ReductionOp>(op)) {
        auto kind =
            reductionOp.getKind(); // This returns a vector::CombiningKind enum
        std::string formattedName = "vector.reduction<" +
                                    vector::stringifyCombiningKind(kind).str() +
                                    ">";
        opNames.push_back(formattedName);
      } else {
        opNames.push_back(opName.str());
      }
    });

    return opNames;
  }

  // LWP runs before the HexKL lowering pass.  Keep the call-site probes here
  // so they cover both ordinary func.call operations and HexKL operations
  // that become runtime calls later in the pipeline.
  static bool isCallLike(Operation *op) {
    if (isa<func::CallOp, func::CallIndirectOp>(op))
      return true;

    StringRef opName = op->getName().getStringRef();
    return opName.contains("micro_hmx_") || opName.contains("macro_");
  }

  static std::string getCallSiteName(Operation *op) {
    if (auto callee = op->getAttrOfType<FlatSymbolRefAttr>("callee"))
      return "func.call @" + callee.getValue().str();
    return op->getName().getStringRef().str();
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    if (lwpRecordMode != "timestamps" && lwpRecordMode != "aggregate") {
      module.emitError("invalid LWP record mode: ") << lwpRecordMode;
      signalPassFailure();
      return;
    }
    const bool aggregate = lwpRecordMode == "aggregate";
    const std::string handlerName =
        aggregate ? "lwp_aggregate_handler" : "lwp_handler";
    MLIRContext *ctx = &getContext();
    OpBuilder builder(module.getContext());

    auto i8Ty = IntegerType::get(ctx, 8);
    auto strType = LLVM::LLVMArrayType::get(i8Ty, handlerName.size() + 1);
    auto i32Ty = IntegerType::get(ctx, 32);
    auto i8PtrTy = LLVMPointerType::get(ctx);

    // Static so ids stay unique across every module instrumented in this
    // process: lwp_counter is indexed by id and shared, and the infodump is
    // appended to, so two modules restarting from 1 would collide.
    static int increment_loopId = 1;

    // Retrieve an existing LLVM global variable named "handler_name" or
    // create it to store the string "lwp_handler".
    auto getOrCreateHandlerGlobal = [&]() -> LLVM::GlobalOp {
      // The pass runs once per function, so a module with more than one
      // function reaches this after the global already exists.
      if (auto global = module.lookupSymbol<LLVM::GlobalOp>("handler_name"))
        return global;

      OpBuilder::InsertionGuard guard(builder);
      builder.setInsertionPointToStart(module.getBody());
      auto str = builder.getStringAttr(handlerName + '\0');

      auto global = LLVM::GlobalOp::create(builder, module.getLoc(),
                                           /*type=*/strType,
                                           /*isConstant=*/true,
                                           /*linkage=*/LLVM::Linkage::Internal,
                                           /*name=*/"handler_name",
                                           /*value=*/str,
                                           /*alignment=*/0,
                                           /*addrSpace=*/0,
                                           /*dsoLocal=*/false,
                                           /*thread_local=*/false);

      return global;
    };

    // Retrieve or create the LLVM function 'llvm.hexagon.instrprof.custom'.
    auto getOrCreateInstrFunc = [&]() {
      if (!module.lookupSymbol<LLVM::LLVMFuncOp>(
              "llvm.hexagon.instrprof.custom")) {
        OpBuilder::InsertionGuard guard(builder);
        builder.setInsertionPointToStart(module.getBody());
        auto voidTy = LLVM::LLVMVoidType::get(ctx);
        auto funcTy = LLVM::LLVMFunctionType::get(
            voidTy, ArrayRef<Type>{i8PtrTy, i32Ty}, false);
        auto func = LLVM::LLVMFuncOp::create(
            builder, module.getLoc(), "llvm.hexagon.instrprof.custom", funcTy);
      }
    };

    // Create the call to the LLVM intrinsic
    auto emitInstrumentationCall = [&](OpBuilder builder, Location loc,
                                       auto gep, Value id,
                                       bool isExit = false) {
      if (aggregate) {
        auto regionId =
            cast<IntegerAttr>(id.getDefiningOp<LLVM::ConstantOp>().getValue())
                .getInt();
        id = LLVM::ConstantOp::create(
            builder, loc, i32Ty,
            builder.getI32IntegerAttr(regionId * 2 + (isExit ? 1 : 0)));
      }
      auto symbolRef =
          FlatSymbolRefAttr::get(ctx, "llvm.hexagon.instrprof.custom");
      auto instr = LLVM::CallOp::create(builder, loc, TypeRange{}, symbolRef,
                                        ValueRange{gep, id});
    };

    // Get or create pointer to the string data "lwp_handler".
    LLVM::GEPOp globalGEP;
    auto getOrCreateGlobalGEP = [&](OpBuilder builder,
                                    Location loc) -> LLVM::GEPOp {
      if (globalGEP)
        return globalGEP;

      // Get the global variable "handler_name".
      auto global = getOrCreateHandlerGlobal();
      auto addr = LLVM::AddressOfOp::create(builder, loc, global);
      auto zero = LLVM::ConstantOp::create(builder, loc, i32Ty,
                                           builder.getI32IntegerAttr(0));
      globalGEP = LLVM::GEPOp::create(builder, loc, i8PtrTy, strType, addr,
                                      ArrayRef<Value>{zero, zero});
      return globalGEP;
    };

    getOrCreateInstrFunc();

    // getOps() rather than walk(): collect the functions up front so the probes
    // inserted below cannot perturb the traversal.
    SmallVector<func::FuncOp> funcs(module.getOps<func::FuncOp>());

    for (func::FuncOp func : funcs) {
      if (func.isExternal())
        continue;

      // The cached GEP is an operation inside the function it was built for, so
      // it cannot be shared with the next function.
      globalGEP = {};

      // Collect call-like operations before inserting any probes.  The probes
      // themselves are LLVM calls and must never become instrumentation
      // targets.
      std::vector<Operation *> callSites;
      func.walk([&](Operation *op) {
        if (isCallLike(op))
          callSites.push_back(op);
      });

      // === Instrument Functions ===
      {
        Location loc = func.getLoc();
        std::vector<int> lines = collectLoc(loc);
        printLines(lines, increment_loopId, {});

        OpBuilder builder(func.getBody());

        OpBuilder::InsertionGuard guard(builder);
        builder.setInsertionPointToStart(&func.getBody().front());

        auto gep = getOrCreateGlobalGEP(builder, loc);
        auto id = LLVM::ConstantOp::create(
            builder, loc, i32Ty, builder.getI32IntegerAttr(increment_loopId++));

        emitInstrumentationCall(builder, loc, gep, id);

        func.walk([&](func::ReturnOp retOp) {
          builder.setInsertionPoint(retOp);
          emitInstrumentationCall(builder, loc, gep, id, true);
        });
      }

      if (!disableLWPLoop) {
        // === Instrument Loops ===
        func.walk([&](scf::ForOp forOp) {
          int depth = getLoopDepth(forOp);

          bool shouldInstrument =
              (depth == 0) || (depth <= LWPloopDepth && hasSiblingLoop(forOp));

          if (!shouldInstrument)
            return;

          Location loc = forOp.getLoc();
          OpBuilder builder(forOp);

          std::vector<std::string> opNames = collectOps(forOp);
          std::vector<int> lines = collectLoc(loc);

          printLines(lines, increment_loopId, opNames);

          auto gep = getOrCreateGlobalGEP(builder, loc);
          auto id = LLVM::ConstantOp::create(
              builder, loc, i32Ty,
              builder.getI32IntegerAttr(increment_loopId++));

          {
            OpBuilder::InsertionGuard guard(builder);
            builder.setInsertionPoint(forOp);
            emitInstrumentationCall(builder, loc, gep, id);
          }

          {
            OpBuilder::InsertionGuard guard(builder);
            builder.setInsertionPointAfter(forOp);
            emitInstrumentationCall(builder, loc, gep, id, true);
          }
        });
      }

      // === Instrument Call Sites ===
      for (Operation *callSite : callSites) {
        Location loc = callSite->getLoc();
        int callId = increment_loopId++;
        printLines(collectLoc(loc), callId, {getCallSiteName(callSite)});

        OpBuilder callBuilder(callSite);
        auto gep = getOrCreateGlobalGEP(callBuilder, loc);
        auto id = LLVM::ConstantOp::create(
            callBuilder, loc, i32Ty, callBuilder.getI32IntegerAttr(callId));

        {
          OpBuilder::InsertionGuard guard(callBuilder);
          callBuilder.setInsertionPoint(callSite);
          emitInstrumentationCall(callBuilder, loc, gep, id);
        }

        {
          OpBuilder::InsertionGuard guard(callBuilder);
          callBuilder.setInsertionPointAfter(callSite);
          emitInstrumentationCall(callBuilder, loc, gep, id, true);
        }
      }
    }
  }
};
} // namespace

std::unique_ptr<OperationPass<ModuleOp>>
hexagon::createHexagonLWPPass(const HexagonLWPPassOptions &options) {
  return std::make_unique<HexagonLWPPass>(options);
}
