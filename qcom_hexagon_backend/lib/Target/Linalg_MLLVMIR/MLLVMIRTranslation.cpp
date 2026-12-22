//===-- MLLVMIRTranslation.cpp - Linalg to LLVM IR Translation ------------===//
//
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause.
// For more license information:
//   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
//
//===----------------------------------------------------------------------===//
//
// This file implements the Linalg to LLVM IR translation registration for
// Hexagon target.
//===----------------------------------------------------------------------===//

#include "hexagon/Target/Linalg_MLLVMIR/MLLVMIRTranslation.h"

#include "mlir/Conversion/Passes.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Linalg/Passes.h"
#include "mlir/ExecutionEngine/ExecutionEngine.h"
#include "mlir/ExecutionEngine/OptUtils.h"
#include "mlir/IR/Dialect.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Export.h"
#include "mlir/Target/LLVMIR/LLVMTranslationInterface.h"
#include "mlir/Transforms/Passes.h"

#include "hexagon/Conversion/LinalgToLLVM/Common.h"
#include "hexagon/Conversion/LinalgToLLVM/Passes.h"
#include "mlir/InitAllPasses.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/Constants.h"
#include "llvm/IRReader/IRReader.h"
#include "llvm/Linker/Linker.h"
#include "llvm/Support/SourceMgr.h"
#include <dlfcn.h>
#include <filesystem>
#include <iterator>
#include <string>

#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVMPass.h"
#include "mlir/Conversion/MemRefToLLVM/MemRefToLLVM.h"
#include "mlir/Conversion/ReconcileUnrealizedCasts/ReconcileUnrealizedCasts.h"
#include "mlir/Conversion/VectorToLLVM/ConvertVectorToLLVM.h"
#include "mlir/Conversion/VectorToSCF/VectorToSCF.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"

#include "hexagon/Conversion/LinalgToLLVM/LowerConstantsSeparately.h"

void setLinalgToLLVMOptions(
    mlir::hexagon::LinalgToLLVMOptions &options,
    const std::unordered_map<std::string, std::string> &arch_kwargs) {

  // Note: seems very counter-intuitive due to the fact that compare() returns 0
  // when the strings are actually equal, which is why we negate it to convert
  // it to a boolean.
  const std::string TRUE("True");
  options.fusion = !arch_kwargs.at("fusion").compare(TRUE);
  options.fusionAllowRecompute =
      !arch_kwargs.at("fusionAllowRecompute").compare(TRUE);
  options.fusionDoMultiUse = !arch_kwargs.at("fusionDoMultiUse").compare(TRUE);
  {
    auto it2 = arch_kwargs.find("fusionElementwiseOnly");
    options.fusionElementwiseOnly =
        (it2 != arch_kwargs.end()) && !it2->second.compare(TRUE);
  }
  options.enableDoubleBuffering =
      !arch_kwargs.at("enableDoubleBuffering").compare(TRUE);
  options.enableSCFThreading =
      !arch_kwargs.at("enableSCFThreading").compare(TRUE);
  options.enableMultiThreading =
      !arch_kwargs.at("enableMultiThreading").compare(TRUE);
  options.numThreads = std::stoll(arch_kwargs.at("num_threads"));
  options.enableVTCMTiling = !arch_kwargs.at("enableVTCMTiling").compare(TRUE);
  options.enablePromoteTiledSCFLoopToVTCM =
      !arch_kwargs.at("enablePromoteTiledSCFLoopToVTCM").compare(TRUE);
  options.enableVectorAccumulatorForReduction =
      !arch_kwargs.at("enableVectorAccumulatorForReduction").compare(TRUE);
  options.scratch = std::stoll(arch_kwargs.at("scratch"));
  options.enableConvertToHexagonmem =
      !arch_kwargs.at("enableConvertToHexagonmem").compare(TRUE);
  options.enableHexagonmemCopyToDMA =
      !arch_kwargs.at("enableHexagonmemCopyToDMA").compare(TRUE);
  options.enableHexKL = !arch_kwargs.at("enableHexKL").compare(TRUE);
  {
    auto it2 = arch_kwargs.find("relaxFP32MatmulToFP16");
    options.relaxFP32MatmulToFP16 =
        (it2 != arch_kwargs.end()) && !it2->second.compare(TRUE);
  }
  options.hexKLMode = arch_kwargs.at("hexKLMode");
  auto hmxBudgetIt = arch_kwargs.find("hmxVtcmBudgetBytes");
  if (hmxBudgetIt != arch_kwargs.end())
    options.hmxVtcmBudgetBytes = std::stoll(hmxBudgetIt->second);
  auto hmxGroupLimitIt = arch_kwargs.find("hmxN32GroupLimit");
  if (hmxGroupLimitIt != arch_kwargs.end())
    options.hmxN32GroupLimit = std::stoll(hmxGroupLimitIt->second);
  {
    auto it2 = arch_kwargs.find("hexKLActScaleFile");
    if (it2 != arch_kwargs.end())
      options.hexKLActScaleFile = it2->second;
  }
  if (auto it = arch_kwargs.find("hexKLRuntimeReuseSchedule");
      it != arch_kwargs.end())
    options.hexKLRuntimeReuseSchedule = it->second;
  if (auto it = arch_kwargs.find("hexKLRuntimeReuseVtcmBudgetBytes");
      it != arch_kwargs.end())
    options.hexKLRuntimeReuseVtcmBudgetBytes = std::stoll(it->second);
  options.enableCollapseAddressSpace =
      !arch_kwargs.at("enableCollapseAddressSpace").compare(TRUE);
  options.tileSizes = arch_kwargs.at("tileSizes");
  options.lowerConstantsInSeparateSharedObjects =
      !arch_kwargs.at("lowerConstantsInSeparateSharedObjects").compare(TRUE);
  options.enableBufferization =
      !arch_kwargs.at("enableBufferization").compare(TRUE);
  options.enableSeedLayoutConversions =
      !arch_kwargs.at("enableSeedLayoutConversions").compare(TRUE);
  options.enableSplitReduction =
      !arch_kwargs.at("enableSplitReduction").compare(TRUE);
  options.enableConvTiling = !arch_kwargs.at("enableConvTiling").compare(TRUE);
  options.convTileSizes = arch_kwargs.at("convTileSizes");
  options.enableLWP = !arch_kwargs.at("enableLWP").compare(TRUE);
  if (auto recordMode = arch_kwargs.find("lwpRecordMode");
      recordMode != arch_kwargs.end())
    options.lwpRecordMode = recordMode->second;
  options.disableLWPLoop = !arch_kwargs.at("disableLWPLoop").compare(TRUE);
  options.enableVectorization =
      !arch_kwargs.at("enableVectorization").compare(TRUE);
  {
    auto it2 = arch_kwargs.find("disableI1Vectorization");
    options.disableI1Vectorization =
        (it2 != arch_kwargs.end()) && !it2->second.compare(TRUE);
  }
  options.enableFlattenInnerLoops =
      !arch_kwargs.at("enableFlattenInnerLoops").compare(TRUE);
  options.enablePackedGenericVectorization =
      !arch_kwargs.at("enablePackedGenericVectorization").compare(TRUE);
  {
    auto it2 = arch_kwargs.find("enablePackedGenericLoopSplitting");
    options.enablePackedGenericLoopSplitting =
        (it2 == arch_kwargs.end()) || !it2->second.compare(TRUE);
  }
  {
    auto it2 = arch_kwargs.find("enablePackedGenericEagerVectorization");
    options.enablePackedGenericEagerVectorization =
        (it2 != arch_kwargs.end()) && !it2->second.compare(TRUE);
  }
  {
    auto it2 = arch_kwargs.find("vaChunkBytes");
    if (it2 != arch_kwargs.end())
      options.vaChunkBytes = std::stoll(it2->second);
  }
  {
    auto it2 = arch_kwargs.find("simpleExtendVA");
    options.simpleExtendVA =
        (it2 != arch_kwargs.end()) && !it2->second.compare(TRUE);
  }
  options.enableSplitReduceGeneric =
      !arch_kwargs.at("enableSplitReduceGeneric").compare(TRUE);
  options.enableNSPSharding =
      !arch_kwargs.at("enableNSPSharding").compare(TRUE);
  options.shardingAllowCollectives =
      !arch_kwargs.at("shardingAllowCollectives").compare(TRUE);
  auto it = arch_kwargs.find("device_type");
  if (it != arch_kwargs.end()) {
    options.device_type = it->second;
  } else {
    options.device_type = "hexagon"; // default value
  }
  it = arch_kwargs.find("nspCount");
  if (it != arch_kwargs.end()) {
    options.nspCount = std::stoi(it->second);
  } else {
    options.nspCount = 64; // default value
  }
  it = arch_kwargs.find("nspCores");
  if (it != arch_kwargs.end()) {
    options.nspCores = std::stoi(it->second);
  } else {
    options.nspCores = 0; // default value
  }
  it = arch_kwargs.find("nspThreads");
  if (it != arch_kwargs.end()) {
    options.nspThreads = std::stoi(it->second);
  } else {
    options.nspThreads = 0; // default value
  }
  options.enableHVXInlining =
      !arch_kwargs.at("enableHVXInlining").compare(TRUE);
  options.enableSCFLoopUnroll =
      !arch_kwargs.at("enableSCFLoopUnroll").compare(TRUE);
  it = arch_kwargs.find("enableUnrollAndJam");
  options.enableUnrollAndJam =
      (it != arch_kwargs.end()) && !it->second.compare(TRUE);
  it = arch_kwargs.find("unrollAndJamFactor");
  options.unrollAndJamFactor =
      (it != arch_kwargs.end()) ? std::stoll(it->second) : 2;
  options.enableFastExpApprox =
      !arch_kwargs.at("enableFastExpApprox").compare(TRUE);
  options.fastExpApproxDegree =
      static_cast<unsigned>(std::stoi(arch_kwargs.at("fastExpApproxDegree")));
  it = arch_kwargs.find("fastExpApproxMethod");
  options.fastExpApproxMethod =
      (it != arch_kwargs.end()) ? it->second : "polynomial";
  options.enableConversionToFp16 =
      !arch_kwargs.at("enableConversionToFp16").compare(TRUE);
  options.specializeKernelToArgAlignment =
      !arch_kwargs.at("specializeKernelToArgAlignment").compare(TRUE);
  options.enableSetAliasScopes =
      !arch_kwargs.at("enableSetAliasScopes").compare(TRUE);
  options.enableBroadcastedReductionToButterfly =
      !arch_kwargs.at("enableBroadcastedReductionToButterfly").compare(TRUE);
  options.enableCompositeOps =
      !arch_kwargs.at("enableCompositeOps").compare(TRUE);
  {
    auto it2 = arch_kwargs.find("enableFastInverse");
    options.enableFastInverse =
        (it2 == arch_kwargs.end()) || !it2->second.compare(TRUE);
  }
  {
    auto it2 = arch_kwargs.find("outlineLinalgGeneric");
    options.outlineLinalgGeneric =
        (it2 != arch_kwargs.end()) && !it2->second.compare(TRUE);
  }
  {
    auto it2 = arch_kwargs.find("maxScalarizeI1VectorSize");
    options.maxScalarizeI1VectorSize =
        it2 != arch_kwargs.end() ? std::stoll(it2->second) : 128;
  }
  it = arch_kwargs.find("deallocAfterLastUse");
  options.deallocAfterLastUse =
      (it == arch_kwargs.end()) || !it->second.compare(TRUE);
  it = arch_kwargs.find("deallocChunkBytes");
  options.deallocChunkBytes =
      (it != arch_kwargs.end()) ? std::stoll(it->second) : 0;

  // Debug tooling (all optional, off by default).
  auto isTrue = [&](const char *key) {
    auto f = arch_kwargs.find(key);
    return f != arch_kwargs.end() && !f->second.compare(TRUE);
  };
  options.injectProgressPrints = isTrue("injectProgressPrints");
  options.printArgPointers = isTrue("printArgPointers");
  options.injectMemrefPrint = isTrue("injectMemrefPrint");
  it = arch_kwargs.find("memrefPrintNumValues");
  if (it != arch_kwargs.end())
    options.memrefPrintNumValues = std::stoll(it->second);
}

namespace mlir {
namespace hexagon {

mlir::ModuleOp translateLinalgToLLVMMLIR(
    mlir::ModuleOp mod,
    const std::unordered_map<std::string, std::string> &arch_kwargs) {
  mlir::PassManager pm(mod->getContext());
  mlir::registerPassManagerCLOptions();
  if (failed(applyPassManagerCLOptions(pm))) {
    llvm::errs() << "failed to apply pass manager CL options\n";
    return nullptr;
  }

  auto printingFlags = mlir::OpPrintingFlags();
  if (mlir::hexagon::isEnvTrue("MLIR_ELIDE_LARGE_CONST_PRINT")) {
    printingFlags.elideLargeElementsAttrs(1);
    printingFlags.elideLargeResourceString(1);
  } else {
    printingFlags.elideLargeElementsAttrs(16);
  }

  // If the op has a NameLoc location, use it as %prefix
  printingFlags.printNameLocAsPrefix();

  // Print the IR after HexagonLWPPass if enabled for debug purpose
  pm.enableIRPrinting(
      /*shouldPrintBeforePass=*/nullptr,
      /*shouldPrintAfterPass=*/
      [](mlir::Pass *pass, mlir::Operation *) {
        return mlir::hexagon::isEnvTrue("MLIR_ENABLE_DUMP") ||
               llvm::StringRef(pass->getName()).contains("HexagonLWP");
      },
      /*printModuleScope=*/false,
      /*printAfterOnlyOnChange=*/true,
      /*printAfterOnlyOnFailure*/ false, llvm::dbgs(), printingFlags);

  // set your enable/disable individual pass options here
  // or funnel to here.
  LinalgToLLVMOptions options;
  setLinalgToLLVMOptions(options, arch_kwargs);
  pm.addPass(createLinalgToLLVMPass(options));

  if (failed(pm.run(mod))) {
    llvm::errs() << "Linalg to Hexagon Pass execution failed";
    return nullptr;
  }
  return mod;
}

// -------------------------------------------------
// --- Translating to multiple LLVM/MLIR modules ---
// -------------------------------------------------

class CustomPassManager : public mlir::PassManager {
public:
  CustomPassManager(mlir::MLIRContext *context, LinalgToLLVMOptions options)
      : mlir::PassManager(context) {
    addPass(createLinalgToLLVMPass(options));

    // Careful: here we are giving ownership on this pass, so we can't access it
    // ourselves anymore directly
    addPass(std::make_unique<LowerConstantsSeparatelyPass>());
  }

  std::vector<ModuleOp> getProducedModules() const {
    LowerConstantsSeparatelyPass *ptr_lowerConstantsPass;
    auto passes = getPasses();

    // Trick to get the LowerConstantsSeparatelyPass since we had given
    // ownership to it. It's just some plain bureaucracy: finding the pass
    // LowerConstantsSeparatelyPass amongst all the passes that were added to
    // the pass manager
    for (auto &pass : passes) {
      if ((ptr_lowerConstantsPass =
               dynamic_cast<LowerConstantsSeparatelyPass *>(&pass))) {
        // We found the LowerConstantsSeparatelyPass pass in the pass manager
        break;
      }
    }
    if (!ptr_lowerConstantsPass) {
      std::cerr << "Error: pass_lower_constants_separately is null!"
                << std::endl;
      return {};
    }

    // Returning the list of modules the pass LowerConstantsSeparatelyPass has
    // produced
    return ptr_lowerConstantsPass->getProducedModules();
  }
};

std::vector<ModuleOp> translateLinalgToMultipleLLVMMLIRModules(
    ModuleOp mod,
    const std::unordered_map<std::string, std::string> &arch_kwargs) {

  LinalgToLLVMOptions options;
  setLinalgToLLVMOptions(options, arch_kwargs);

  CustomPassManager pm(mod->getContext(), options);
  if (failed(pm.run(mod))) {
    llvm::errs() << "Custom pass manager for producing multiple modules failed";
    return std::vector<ModuleOp>();
  }

  std::vector<ModuleOp> all_modules = pm.getProducedModules();
  // Insert the main module (mutated) at the front of the vector that will be
  // returned
  all_modules.insert(all_modules.begin(), mod);
  return all_modules;
}

} // namespace hexagon
} // namespace mlir
