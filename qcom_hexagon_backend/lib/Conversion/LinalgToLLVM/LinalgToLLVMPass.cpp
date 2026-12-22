//===- LinalgToLLVMPass.cpp - Linalg to LLVM  conversion       ------------===//
//
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause.
// For more license information:
//   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
//
//===----------------------------------------------------------------------===//
//
// This file implements optimization and lowering of MLIR IR to LLVM.
//
//===----------------------------------------------------------------------===//

#include "hexagon/Conversion/DMAToLLVM/Passes.h"
#include "hexagon/Conversion/HexKLToLLVM/Passes.h"
#include "hexagon/Conversion/HexagonMemToLLVM/Passes.h"
#include "hexagon/Conversion/LinalgToLLVM/Common.h"
#include "hexagon/Conversion/LinalgToLLVM/LinalgToLLVM.h"
#include "hexagon/Conversion/LinalgToLLVM/Passes.h"
#include "hexagon/Dialect/Composite/IR/CompositeDialect.h"
#include "hexagon/Dialect/Crouton/IR/CroutonDialect.h"
#include "hexagon/Dialect/HexKL/IR/HexKLDialect.h"
#include "hexagon/Dialect/HexagonMem/IR/HexagonMemDialect.h"
#include "hexagon/Dialect/HexagonTPtr/IR/HexagonTPtrDialect.h"
#include "hexagon/Dialect/TTX/IR/TTXDialect.h"
#include "hexagon/Transforms/Passes.h"

#include "mlir/Conversion/AffineToStandard/AffineToStandard.h"
#include "mlir/Conversion/Passes.h"
#include "mlir/Conversion/PtrToLLVM/PtrToLLVM.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Affine/Transforms/Passes.h"
#include "mlir/Dialect/Arith/Transforms/Passes.h"
#include "mlir/Dialect/Async/IR/Async.h"
#include "mlir/Dialect/Async/Passes.h"
#include "mlir/Dialect/Bufferization/Pipelines/Passes.h"
#include "mlir/Dialect/Bufferization/Transforms/OneShotAnalysis.h"
#include "mlir/Dialect/Bufferization/Transforms/Passes.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/Func/Transforms/Passes.h"
#include "mlir/Dialect/LLVMIR/Transforms/RequestCWrappers.h"
#include "mlir/Dialect/Linalg/Passes.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/Transforms/Passes.h"
#include "mlir/Dialect/Quant/IR/Quant.h"
#include "mlir/Dialect/Quant/Transforms/Passes.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Shard/IR/ShardDialect.h"
#include "mlir/Dialect/Shard/Transforms/Passes.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/Support/Debug.h"
#include "llvm/TargetParser/Triple.h"

#include "hexagon/Conversion/ShardToLLVM/Passes.h"
#include "hexagon/NSP/NSPPasses.h"
#include "hexagon/Transforms/Passes.h"

#define DEBUG_TYPE "linalg-to-llvm"

#define DBGS() (llvm::dbgs() << '[' << DEBUG_TYPE << "] ")
#define DBG(X) LLVM_DEBUG(DBGS() << X << "\n")

using namespace mlir;
using namespace hexagon;

#define GEN_PASS_DEF_LINALGTOLLVM
#include "hexagon/Conversion/LinalgToLLVM/Passes.h.inc"

namespace {

struct LinalgToLLVMPass : public ::impl::LinalgToLLVMBase<LinalgToLLVMPass> {
public:
  explicit LinalgToLLVMPass(const LinalgToLLVMOptions &options)
      : Base(options) {}

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<
        func::FuncDialect, arith::ArithDialect, math::MathDialect,
        linalg::LinalgDialect, affine::AffineDialect, scf::SCFDialect,
        async::AsyncDialect, tensor::TensorDialect, cf::ControlFlowDialect,
        bufferization::BufferizationDialect, vector::VectorDialect,
        memref::MemRefDialect, LLVM::LLVMDialect, crouton::CroutonDialect,
        ttx::TTXDialect, tptr::HexagonTPtrDialect,
        hexagonmem::HexagonMemDialect, hexkl::HexKLDialect, quant::QuantDialect,
        shard::ShardDialect, ptr::PtrDialect, composite::CompositeDialect>();
  }

  void runOnOperation() override {
    auto moduleOp = getOperation();
    MLIRContext *context = moduleOp.getContext();

    StringRef reuseSchedule = hexKLRuntimeReuseSchedule;
    if (reuseSchedule.empty())
      reuseSchedule = enableHexKL && hexKLMode == "micro"
                          ? "whole-a-single-strip"
                          : "legacy";

    if (hexKLRuntimeReuseVtcmBudgetBytes <= 0) {
      moduleOp.emitError()
          << "hexkl-runtime-reuse-vtcm-budget-bytes must be positive";
      return signalPassFailure();
    }

    if (reuseSchedule != "legacy" && (!enableHexKL || hexKLMode != "micro")) {
      moduleOp.emitError()
          << "HexKL runtime reuse requires enable-hexkl=true and "
             "hexkl-mode=micro";
      return signalPassFailure();
    }

    if (fastExpApproxMethod != "polynomial" &&
        fastExpApproxMethod != "schraudolph") {
      moduleOp.emitError() << "fast-exp-approx-method must be 'polynomial' or "
                              "'schraudolph', got '"
                           << fastExpApproxMethod << "'";
      return signalPassFailure();
    }
    // Schraudolph requires the Hexagon routines pass.
    if (enableFastExpApprox && fastExpApproxMethod == "schraudolph" &&
        !enableHexagonRoutines) {
      moduleOp.emitError()
          << "fast-exp-approx-method=schraudolph requires "
             "enable-hexagon-routines, which rewrites llvm.intr.exp";
      return signalPassFailure();
    }

    setTargetTriple(moduleOp);
    setDataLayout(moduleOp);

    auto setIndexBitwidth = [&](auto passOption) {
      passOption.indexBitwidth = 32;
      return passOption;
    };

    auto setFusion = [&](auto passOption) {
      passOption.fusionAllowRecompute = fusionAllowRecompute;
      passOption.fusionDoMultiUse = fusionDoMultiUse;
      passOption.fusionElementwiseOnly = fusionElementwiseOnly;
      return passOption;
    };

    auto setExtendPack = [&](auto passOption) {
      passOption.upperFrontier = extendPackUpperFrontier;
      passOption.lowerFrontier = extendPackLowerFrontier;
      passOption.parallelsOnly = extendPackParallelsOnly;
      passOption.enablePaddedPackPropagation =
          extendPackEnablePaddedPackPropagation;
      return passOption;
    };

    // When double buffering is enabled, the buffer count doubles (ping+pong
    // for each input/output), so halve the VTCM budget so tiles still fit.
    auto getVTCMBudget = [&]() -> int64_t {
      int64_t budget = scratch > 0 ? scratch : 0;
      if (enableDoubleBuffering) {
        int64_t full = budget > 0 ? budget : (int64_t)vtcmSizeInBytes;
        budget = full / 2;
      }
      return budget;
    };

    auto setVTCMTiling = [&](auto passOption) {
      passOption.tileSizes = tileSizes;
      passOption.vtcmBudget = getVTCMBudget();
      return passOption;
    };

    auto setuseInterchangeVector = [&](auto passOption) {
      passOption.useInterchangeVector = useInterchangeVector;
      return passOption;
    };

    auto setOpSlicingFactor = [&](auto passOption) {
      passOption.slicingFactor = slicingFactor;
      return passOption;
    };

    auto setsplitTilingRange = [&](auto passOption) {
      passOption.splitTilingRange = splitTilingRange;
      return passOption;
    };

    auto setenableSplitReduction = [&](auto passOption) {
      passOption.enableSplitReduction = enableSplitReduction;
      return passOption;
    };

    auto setAllowReturnAllocs = [&](auto passOption) {
      passOption.allowReturnAllocsFromLoops = true;
      return passOption;
    };

    auto setBufferizeFunctionBoundaries = [&](auto passOption) {
      passOption.bufferizeFunctionBoundaries = true;
      return passOption;
    };

    auto setLWP = [&](auto passOption) {
      passOption.lwpRecordMode = lwpRecordMode;
      passOption.disableLWPLoop = disableLWPLoop;
      passOption.LWPloopDepth = LWPloopDepth;
      return passOption;
    };

    auto setDeviceType = [&](auto passOption) {
      passOption.device_type = device_type;
      return passOption;
    };

    auto setLLVMAlign = [&](auto passOption) {
      passOption.setMemrefAllocAlignment = setMemrefAllocAlignment;
      return passOption;
    };

    // Set ConvTiling flags
    auto setConvTiling = [&](auto passOption) {
      passOption.convTileSizes = convTileSizes;
      return passOption;
    };

    auto setHexKLMode = [&](auto passOption) {
      // MatmulToHexKL only accepts "micro"/"macro"; the micro-daemon path
      // reuses the "micro" conversion (same hexkl.matmul op) and differs only
      // in the later decompose step.
      passOption.mode =
          (hexKLMode == "micro-daemon") ? std::string("micro") : hexKLMode;
      return passOption;
    };

    auto setEnableCollapseAddressSpace = [&](auto passOption) {
      passOption.enableCollapseAddressSpace = enableCollapseAddressSpace;
      return passOption;
    };

    PassManager pm(&getContext(), moduleOp.getOperationName());

    // Reject packed RHS operands when HexKL is disabled, because the remaining
    // lowering pipeline interprets their bytes as row-major data.
    if (!enableHexKL)
      pm.addPass(createRejectPrepackedWHInputsPass());

    // RequestCWrappersPass adds an attribute to a function if it has a return
    // value which would generate a c-wrapper function during the
    // FuncToLLVMPass. See here for more information:
    // https://mlir.llvm.org/docs/TargetLLVMIR/#c-compatible-wrapper-emission
    //
    // For example given the following function definition:
    // func.func @foobar(%arg0: memref<128x128xf32>)
    // -> memref<128x128xf32>
    //
    // After the RequestCWrappersPass it is converted to,
    // func.func @foobar(%arg0: memref<128x128xf32>)
    // -> memref<128x128xf32> attributes {llvm.emit_c_interface}
    //
    // After FuncToLLVMPass we get an additional function,
    // llvm.func @_mlir_ciface_foobar(%arg0: !llvm.ptr, %arg1: !llvm.ptr)
    // attributes {llvm.emit_c_interface} {
    //   %0 = llvm.load %arg1 : !llvm.ptr -> !llvm.struct<(ptr, ptr, i64,
    //   array<2 x i64>, array<2 x i64>)>
    //   %1 = llvm.extractvalue %0[0] : !llvm.struct<(ptr, ptr, i64, array<2 x
    //   i64>, array<2 x i64>)>
    //   ...
    //   %8 = llvm.call @foobar(%1, %2, %3, %4, %5, %6, %7) : (!llvm.ptr,
    //   !llvm.ptr, i64, i64, i64, i64, i64) -> !llvm.struct<(ptr, ptr, i64,
    //   array<2 x i64>, array<2 x i64>)>
    //
    //   llvm.store %8, %arg0 :
    //   !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>,
    //   !llvm.ptr
    //
    //   llvm.return
    // }
    //
    if (doesFuncReturnValue(moduleOp))
      pm.addNestedPass<func::FuncOp>(LLVM::createLLVMRequestCWrappersPass());

    pm.addNestedPass<func::FuncOp>(createLowerTTXPass());
    pm.addPass(createLowerLibdevicePass());
    pm.addPass(createLowerTritonPrintPass(
        setDeviceType(hexagon::LowerTritonPrintOptions{})));
    pm.addNestedPass<func::FuncOp>(createLowerTPtrPass());
    pm.addNestedPass<func::FuncOp>(createHexagonLowerTmTensorPass());
    pm.addNestedPass<func::FuncOp>(createReduceContractionRankPass());
    pm.addPass(createLinalgFoldUnitExtentDimsPass());
    if (puntBuffer)
      pm.addNestedPass<func::FuncOp>(createHexagonPuntBufferPass());
    if (enableConversionToFp16)
      pm.addNestedPass<func::FuncOp>(createConversionToFp16Pass());
    pm.addPass(createCanonicalizerPass()); // erase unstrung allocs etc.
    pm.addPass(createCSEPass());

    if (enableConversionToFp16)
      pm.addNestedPass<func::FuncOp>(createOptimizeExtfTruncfOpPass());

    // Optimize division to multiplication in linalg.generic
    pm.addNestedPass<func::FuncOp>(createDivToMulOptimizationPass());

    // Identify and replace transcendental functions with their math form
    // so that later pass can easily replace with custom library impl.
    pm.addNestedPass<func::FuncOp>(createSpecializeTranscendentalsPass());

    // Quantization related passes in this block
    // Lower quant.qcast and quant.dcast ops to arith dialect
    pm.addNestedPass<func::FuncOp>(quant::createLowerQuantOps());
    // Convert arith ops to linalg elementwise ops
    pm.addPass(createConvertElementwiseToLinalgPass());
    // Remove quant.scast ops
    pm.addPass(createCSEPass());
    if (enableHexKL) {
      pm.addNestedPass<func::FuncOp>(
          mlir::hexagon::createFoldResourceTransposePass());
      pm.addPass(createSpecializeLinalgMatmulPass());
      if (relaxFP32MatmulToFP16) {
        pm.addNestedPass<func::FuncOp>(
            mlir::hexagon::createRelaxFP32MatmulToFP16Pass());
      }
      pm.addNestedPass<func::FuncOp>(
          mlir::hexagon::createFoldCastsIntoMatmulPass());
      pm.addNestedPass<func::FuncOp>(
          createMatmulToHexKLPass(setHexKLMode(MatmulToHexKLOptions{})));
      // MatmulToHexKL can leave function arguments unused (e.g. the unpacked
      // weights); drop them to lower the VA footprint of private callees.
      pm.addPass(createRemoveDeadValuesPass());
      if (hexKLMode == "macro") {
        pm.addNestedPass<func::FuncOp>(
            hexagon::createPreprocessWeightsForHMXPass());
      }
      pm.addPass(createCanonicalizerPass());
    }

    // enableMatmulToConv and enableSeedLayoutConversions are supposed to be set
    // for unit test only. They are not supposed to run on Full models
    if (enableMatmulToConv && enableSeedLayoutConversions) {
      pm.addNestedPass<func::FuncOp>(createMatmulToConvPass());
      pm.addNestedPass<func::FuncOp>(createSeedLayoutConversionsPass());
      pm.addNestedPass<func::FuncOp>(createHexagonExtendPackPass(
          setExtendPack(HexagonExtendPackOptions{})));
      pm.addPass(createCSEPass());
    }

    // If NSPSharding is enabled, try to run a fusion pass early
    if (enableNSPSharding && fusion) {
      pm.addNestedPass<func::FuncOp>(
          createHexagonFusionPass(setFusion(HexagonFusionOptions{})));
      pm.addPass(createEraseUnusedLinalgOperands());

      pm.addPass(createCanonicalizerPass());
      pm.addPass(createCSEPass());
    }

    // ===== NSP sharding + Localization + Materialization + Lowering =====
    // NOTE: Sharding is performed early (except when vectorization is on) to
    // ensure consistent sharding decisions with the tensor schedule. This
    // placement allows the sharding planner to work with high-level linalg
    // operations before they are transformed by tiling, and vectorization
    // passes.
    if (enableNSPSharding) {
      int64_t numCores = nspCores > 0 ? nspCores : nspCount;
      int64_t numThreads = nspThreads > 0 ? nspThreads : 1;

      // Pre-create shard.grid @nsp before the function-level planner runs in
      // parallel across all functions (same race as in the nsp-shard pipeline).
      pm.addPass(mlir::hexagon::createNSPGridInitPass(numCores, numThreads,
                                                      int64_t{0}));

      pm.addNestedPass<func::FuncOp>(mlir::hexagon::createNSPShardPlannerPass(
          /*nspCores=*/numCores,
          /*nspThreads=*/numThreads,
          /*shardingAllowCollectives=*/shardingAllowCollectives));

      pm.addNestedPass<func::FuncOp>(
          mlir::hexagon::createNSPShardingPropagationPass());

      pm.addPass(createCanonicalizerPass());
      pm.addPass(createCSEPass());

      // Performs the Localization Pass for multi-NSP execution
      pm.addPass(mlir::hexagon::createNSPLocalizePass(
          /*shardingAllowCollectives=*/shardingAllowCollectives));

      // If vectorization is enabled, it postpones Materialization + Lowering
      // until after it.
      if (!enableVectorization) {
        // Performs a minimal bring-up Materialization Pass for multi-NSP
        // execution
        pm.addPass(mlir::hexagon::createNSPMaterializePass());

        pm.addPass(createCanonicalizerPass());
        pm.addPass(createCSEPass());

        // Lowering shard dialect ops produced by NSPSharding
        pm.addPass(mlir::hexagon::createShardToLLVMPass());
      }

      pm.addPass(createCanonicalizerPass());
      pm.addPass(createCSEPass());
    }

    if (enableConvTiling) {
      pm.addNestedPass<func::FuncOp>(
          createConvTilingPass(setConvTiling(ConvTilingOptions{})));
      pm.addPass(createCanonicalizerPass());
    }

    if (enableSeedLayoutConversions) {
      pm.addNestedPass<func::FuncOp>(createPreprocessTiledConv2DPass());
    }

    pm.addNestedPass<func::FuncOp>(createScheduleMatmulForHVXPass());
    pm.addNestedPass<func::FuncOp>(createLinalgGeneralizePass());

    if (returnValueOptimization)
      pm.addNestedPass<func::FuncOp>(createHexagonRVOPass());
    pm.addPass(createCanonicalizerPass()); // erase unstrung re-interprets
    pm.addPass(createCSEPass());

    if (enableSCFThreading) {
      assert(!enableMultiThreading && !enableVTCMTiling && scratch == 0 &&
             "currently scf-threading can be enabled only if"
             " linalg multi-threading and vtcm tiling are off");
      pm.addNestedPass<func::FuncOp>(createFormSCFThreadsPass());
    }

    bool shouldRunFusion = fusion && (!enableNSPSharding || enableVTCMTiling);

    // Recognize composite patterns (e.g. softmax) before fusion as the
    // individual linalg.generic ops are more easily matchable.
    if (enableCompositeOps) {
      pm.addNestedPass<func::FuncOp>(createLinalgToCompositePass());
      pm.addPass(createCanonicalizerPass());
    }

    if (shouldRunFusion) {
      // Aggressively inline private callees before fusion so that large tensor
      // arguments propagate from the entry function directly into
      // linalg.generic ops.
      if (simpleExtendVA)
        pm.addPass(mlir::createInlinerPass());
      pm.addNestedPass<func::FuncOp>(
          createHexagonFusionPass(setFusion(HexagonFusionOptions{})));
    }

    // Outline every linalg.generic into its own noinline func.func
    if (outlineLinalgGeneric)
      pm.addPass(createOutlineLinalgGenericPass());

    pm.addPass(createEraseUnusedLinalgOperands());

    if (enablePromoteTiledSCFLoopToVTCM)
      pm.addNestedPass<func::FuncOp>(createPromoteTiledSCFLoopToVTCMPass());

    pm.addPass(createCanonicalizerPass());
    pm.addPass(createCSEPass());

    if (enableSlicing)
      pm.addPass(createHexagonSlicingPass(
          setOpSlicingFactor(HexagonSlicingOptions{})));

    pm.addNestedPass<func::FuncOp>(createDecomposeTensorConcatPass());
    if (forceHVXCroutonization) {
      pm.addNestedPass<func::FuncOp>(createForceHVXCroutonPass());
      pm.addNestedPass<func::FuncOp>(
          createHexagonExtendPackPass(setExtendPack(HexagonExtendPackOptions{
              .upperFrontier = false,
          })));
    }
    pm.addNestedPass<func::FuncOp>(createLowerPackPass());
    pm.addPass(createCSEPass());

    // VTCMTilingPass must run when scratch > 0 to create the VTCM allocs
    // that MemoryOffsetsPass will replace with views into the scratch buffer.
    // When scratch > 0, pass it as vtcmBudget so tile sizes respect the
    // per-instance budget rather than the hardcoded 2 MB default.
    if (enableVTCMTiling || scratch > 0) {
      pm.addNestedPass<func::FuncOp>(
          createVTCMMaskWideningPass(setVTCMTiling(VTCMMaskWideningOptions{})));
      pm.addNestedPass<func::FuncOp>(
          createVTCMTilingPass(setVTCMTiling(VTCMTilingOptions{})));

      // Tile composites with the same VTCM budget as VTCMTiling.
      if (enableCompositeOps) {
        VTCMTilingCompositeOptions compositeVTCMOpts;
        compositeVTCMOpts.vtcmBudget = getVTCMBudget();
        pm.addNestedPass<func::FuncOp>(
            createVTCMTilingCompositePass(compositeVTCMOpts));
      }
      pm.addPass(createCanonicalizerPass());
    }

    // split linalg.reduce into [parallel,reduce] followed by smaller [reduce].
    if (enableSplitReduceGeneric) {
      pm.addNestedPass<func::FuncOp>(createSplitReduceGenericPass());
    }

    // Outer-loop unroll-and-jam, at linalg level, before vectorization. Jamming
    // the row loop here duplicates the high-level reduction so that the
    // downstream tiling/vectorization/butterfly passes each process the doubled
    // body uniformly, producing independent reduction chains in the final IR.
    if (enableUnrollAndJam) {
      HexagonUnrollAndJamOptions ujOpts;
      ujOpts.unrollJamFactor = unrollAndJamFactor;
      pm.addNestedPass<func::FuncOp>(createHexagonUnrollAndJamPass(ujOpts));
    }

    if (enableMultiThreading) {
      FormVirtualThreadsOptions threadOptions;
      threadOptions.preferredNumThreads = numThreads;
      pm.addNestedPass<func::FuncOp>(
          createFormVirtualThreadsPass(threadOptions));

      if (enableCompositeOps) {
        FormCompositeVirtualThreadsOptions compositeThreadOptions;
        compositeThreadOptions.preferredNumThreads = numThreads;
        pm.addNestedPass<func::FuncOp>(
            createFormCompositeVirtualThreadsPass(compositeThreadOptions));
      }
    }

    // After enableMultiThreading since the cost model of
    // #ops in linalg.generic x tensor sizes is missleading
    // for approximation. In approximation we will replace one
    // op such as math.exp with multiple cheaper ops which will
    // be considered heavier by the cost model
    // Schraudolph is lowered by the Hexagon routines pass.
    if (enableFastExpApprox && fastExpApproxMethod == "polynomial") {
      FastExpApproxOptions expOpts;
      expOpts.degree = fastExpApproxDegree;
      pm.addNestedPass<func::FuncOp>(createFastExpApproxPass(expOpts));
    }

    pm.addPass(removeMLProgramPass());
    pm.addPass(createLinalgFoldUnitExtentDimsPass());
    if (enablePackedGenericVectorization) {
      // General packed-layout vectorization for linalg.generic ops.
      HexagonVectorizePackedGenericOptions opts;
      opts.enablePackedGenericLoopSplitting = enablePackedGenericLoopSplitting;
      opts.enablePackedGenericEagerVectorization =
          enablePackedGenericEagerVectorization;
      pm.addNestedPass<func::FuncOp>(
          createHexagonVectorizePackedGenericPass(opts));
    }

    if (enableVectorization) {
      if (enableFlattenInnerLoops)
        pm.addNestedPass<func::FuncOp>(createHexagonFlattenInnerLoopsPass());
      pm.addPass(
          createHexagonTilingPass(setsplitTilingRange(setuseInterchangeVector(
              setenableSplitReduction(HexagonTilingOptions{})))));
    }

    pm.addPass(createLinalgFoldUnitExtentDimsPass());
    pm.addPass(createCanonicalizerPass());
    pm.addPass(createCSEPass());
    pm.addPass(
        createSmallExponentToMultiplyPass(SmallExponentToMultiplyOptions{}));
    // ===== STEP 1: HOIST SCALAR OPS =====
    // Run before vectorization to expose scalar invariants
    pm.addNestedPass<func::FuncOp>(createHoistScalarOpsPass());
    pm.addPass(createEraseUnusedLinalgOperands());
    pm.addPass(createCSEPass());

    // ===== STEP 1.5: LOOP INVARIANT CODE MOTION =====
    // Move hoisted scalars further up the loop nest
    pm.addNestedPass<func::FuncOp>(createLoopInvariantCodeMotionPass());
    pm.addPass(createCanonicalizerPass());
    pm.addPass(createCSEPass());

    // Run LICM again after canonicalization to catch newly exposed
    // opportunities
    pm.addNestedPass<func::FuncOp>(createLoopInvariantCodeMotionPass());

    // Replace per-tile scalar accumulator with a vector accumulator so that
    // horizontal reductions (one per tile) become cheap elementwise ops with
    // a single final reduction after the inner loop.
    if (enableVectorAccumulatorForReduction)
      pm.addNestedPass<func::FuncOp>(createVectorAccumulatorForReductionPass());
    pm.addPass(createCanonicalizerPass());
    pm.addPass(createCSEPass());

    // ===== STEP 2: VECTORIZATION =====
    // Vectorizer now sees cleaner IR with hoisted scalars
    if (enableVectorization) {
      if (disableI1Vectorization)
        pm.addPass(createDisableI1VectorizationPass());
      pm.addPass(createHexagonVectorizationPass());
    }

    pm.addPass(createRewriteUBPoisonToZeroPass());
    if (maxScalarizeI1VectorSize > 0)
      pm.addPass(
          createScalarizeByteBackedI1TransfersPass(maxScalarizeI1VectorSize));
    pm.addPass(createHexagonVectorLoweringPass());
    pm.addPass(createCanonicalizerPass());

    if (addFastMath) {
      pm.addPass(createHexagonAddFastMathPass());
      pm.addNestedPass<func::FuncOp>(createFoldMulFByZeroPass());
      pm.addPass(createCanonicalizerPass());
    }
    pm.addPass(memref::createResolveShapedTypeResultDimsPass());

    // If vectorization has been enabled, Shard Materialization + Lowering was
    // postponed until here, but before bufferization.
    if (enableNSPSharding && enableVectorization) {
      // Performs the Materialization Pass for multi-NSP execution
      pm.addPass(mlir::hexagon::createNSPMaterializePass());

      pm.addPass(createCanonicalizerPass());
      pm.addPass(createCSEPass());

      // Lowering shard dialect ops produced by NSPSharding
      pm.addPass(mlir::hexagon::createShardToLLVMPass());

      pm.addPass(createCanonicalizerPass());
      pm.addPass(createCSEPass());

      // Materialization writes each tile into a subview of the output, which
      // did not exist when RVO first ran; without restrict, bufferization
      // allocates the tile and copies it out.
      if (returnValueOptimization) {
        pm.addNestedPass<func::FuncOp>(createHexagonRVOPass());
        pm.addPass(createCanonicalizerPass());
        pm.addPass(createCSEPass());
      }
    }

    if (enableBufferization) {
      pm.addPass(bufferization::createEmptyTensorEliminationPass());

      // Erase unnecessary vector-to-tensor writeback in loops before
      // bufferization.
      pm.addNestedPass<func::FuncOp>(createEraseVectorToTensorWritebackPass());

      mlir::bufferization::OneShotBufferizePassOptions passOpts;
      passOpts.bufferizeFunctionBoundaries = true;
      passOpts.allowReturnAllocsFromLoops = true;
      passOpts.bufferAlignment = nativeVectorWidthInBytes;
      // Give every ranked tensor at a func.func boundary a static identity
      // layout instead of the default fully dynamic strided layout, so callers
      // and callees agree on dense row-major, zero-offset buffers.
      passOpts.functionBoundaryTypeConversion =
          mlir::bufferization::LayoutMapOption::IdentityLayoutMap;
      pm.addPass(bufferization::createOneShotBufferizePass(passOpts));
      pm.addPass(createCSEPass());
      pm.addPass(createCanonicalizerPass());

      if (enableDoubleBuffering) {
        // Run CopyCanonicalization before DB-S1 so the spurious TCM→TCM dups
        // and DDR-routed coercions OneShotBufferize introduces are gone.
        pm.addNestedPass<func::FuncOp>(createCopyCanonicalizationPass());
        pm.addPass(createCanonicalizerPass());
        pm.addNestedPass<func::FuncOp>(
            createHexagonDoubleBufferGenericS1Pass());
      }

      pm.addNestedPass<func::FuncOp>(
          createHexagonMaterializeStridedLoadsPass());

      pm.addNestedPass<func::FuncOp>(
          bufferization::createBufferLoopHoistingPass());

      pm.addNestedPass<func::FuncOp>(
          createHexagonHoistLoopInvariantAllocPass());

      pm.addNestedPass<func::FuncOp>(createCopyCanonicalizationPass());
      pm.addPass(createCanonicalizerPass());

      // Run simpleExtendVA before buffer deallocation.
      if (simpleExtendVA)
        pm.addPass(createHexagonSimpleExtendVAPass(vaChunkBytes));

      // Drop memref results that just return a function argument, so the
      // deallocation passes below don't clone pass-through buffers.
      pm.addPass(bufferization::createDropEquivalentBufferResultsPass());

      // The standard buffer deallocation pipeline must still run here when
      // the standalone last-use strategy is disabled. The standalone strategy
      // runs later, after VTCM allocations and DMA copies have been converted
      // to their final dialects.
      if (!deallocAfterLastUse)
        bufferization::buildBufferDeallocationPipeline(
            pm, bufferization::BufferDeallocationPipelineOptions{});

      // GuardedOptimizeAllocationLiveness tightens the deallocation placement
      // produced by buildBufferDeallocationPipeline. It is meaningless (and can
      // move our deallocs) when HexagonDeallocAfterLastUse owns placement, so
      // skip it on that path.
      if (!deallocAfterLastUse)
        pm.addNestedPass<func::FuncOp>(
            createGuardedOptimizeAllocationLivenessPass());

      pm.addPass(createCSEPass());
      if (enableDoubleBuffering) {
        pm.addNestedPass<func::FuncOp>(
            createHexagonDoubleBufferGenericS2Pass());
      }

      // Run butterfly before loop unroll so each scalar still has a single
      // broadcast user; after unroll the fan-out breaks the single-use chain.
      if (enableBroadcastedReductionToButterfly)
        pm.addPass(createBroadcastedReductionToButterflyPass());

      // SCF Loop Unrolling of innermost loop after vectorization.
      if (enableSCFLoopUnroll) {
        pm.addNestedPass<func::FuncOp>(createSCFLoopUnrollPass());
      }

      pm.addNestedPass<func::FuncOp>(createConvertZeroSizeMemrefPass());
      pm.addPass(createConvertBufferizationToMemRefPass());
      if (maxScalarizeI1VectorSize > 0)
        pm.addPass(
            createScalarizeByteBackedI1TransfersPass(maxScalarizeI1VectorSize));
    }

    // Lower composite ops (now in memref form) to vectorized loops.
    if (enableCompositeOps)
      pm.addNestedPass<func::FuncOp>(createLowerCompositePass());

    if (enableConvertToHexagonmem)
      pm.addNestedPass<func::FuncOp>(createConvertToHexagonmemPass());

    // External VTCM scratch mode: inject the `{hexagon.scratch}` arg and
    // replace VTCM allocs with views into the per-instance scratch buffer.
    if (scratch > 0) {
      InsertScratchArgOptions scratchOpts;
      scratchOpts.scratch = scratch;
      pm.addNestedPass<func::FuncOp>(createInsertScratchArgPass(scratchOpts));
    }

    if (enableHexKL) {
      if (hexKLMode == "macro") {
        // Lower to HexKL macro API
        pm.addNestedPass<func::FuncOp>(createLowerHexKLMatmulToMacroPass());
      } else if (hexKLMode == "micro-daemon") {
        // Dedicated-HMX-thread (daemon) model.  Inject the thread-id, VTCM-base
        // and queue args (tail order: thread_id, vtcm_base, queue), then
        // decompose hexkl.matmul into worker layout ops + micro-daemon
        // dispatch/wait instead of the inline accumulator loop.
        pm.addNestedPass<func::FuncOp>(
            mlir::hexagon::createInjectHMXThreadIdArgPass());
        pm.addNestedPass<func::FuncOp>(
            mlir::hexagon::createInjectHMXVtcmBaseArgPass());
        pm.addNestedPass<func::FuncOp>(
            mlir::hexagon::createInjectHMXQueueArgPass());
        mlir::hexagon::DecomposeHexKLMatmulToDaemonOptions daemonOptions;
        daemonOptions.vtcmBudgetBytes = hmxVtcmBudgetBytes;
        daemonOptions.hmxN32GroupLimit = hmxN32GroupLimit;
        pm.addNestedPass<func::FuncOp>(
            mlir::hexagon::createDecomposeHexKLMatmulToDaemonPass(
                daemonOptions));
      } else {
        // Decompose hexkl.matmul to micro ops
        DecomposeHexKLMatmulOptions decomposeOptions;
        decomposeOptions.activationScaleFile = hexKLActScaleFile;
        decomposeOptions.runtimeReuseSchedule = reuseSchedule.str();
        decomposeOptions.runtimeReuseVtcmBudgetBytes =
            hexKLRuntimeReuseVtcmBudgetBytes;
        // Snapshot caller alias proofs before nested passes mutate functions.
        pm.addPass(createPrepareHexKLMatmulPass());
        pm.addNestedPass<func::FuncOp>(
            createDecomposeHexKLMatmulPass(decomposeOptions));
      }
    }
    if (scratch > 0) {
      pm.addNestedPass<func::FuncOp>(createMemoryOffsetsPass());
    }

    // Lower linalg ops with library_call attribute set to custom fns.
    pm.addPass(createHexagonReplaceWithLibraryCallsPass());
    if (enableHexagonmemCopyToDMA)
      pm.addNestedPass<func::FuncOp>(createHexmemCpyToDMAPass());

    // Run last-use placement after ConvertToHexagonmem and DMA insertion so
    // the pass sees hexagonmem.alloc/dealloc and memref.dma_start/wait
    // directly. It then handles VTCM buffers below the DDR threshold, moves
    // existing dialect deallocs, and keeps DMA operands live through wait.
    if (deallocAfterLastUse)
      pm.addPass(createHexagonDeallocAfterLastUsePass(deallocChunkBytes));

    pm.addNestedPass<func::FuncOp>(createStaticAllocToAllocaPass());
    pm.addPass(createCSEPass());
    pm.addPass(createCanonicalizerPass());
    pm.addPass(createConvertLinalgToLoopsPass());
    pm.addNestedPass<func::FuncOp>(createFlattenZeroLoopLinalgPass());

    pm.addNestedPass<func::FuncOp>(createFormAsyncThreadsPass());
    pm.addPass(createAsyncFuncToAsyncRuntimePass());
    pm.addPass(createAsyncToAsyncRuntimePass());

    pm.addNestedPass<func::FuncOp>(createConvertVectorToSCFPass());
    // Hoist stack allocations introduced by ConvertVectorToSCF only.
    pm.addNestedPass<func::FuncOp>(createHexagonHoistLoopInvariantAllocaPass());

    if (enableLWP)
      pm.addPass(
          createHexagonLWPPass(setLWP(mlir::hexagon::HexagonLWPPassOptions{})));

    pm.addPass(createSCFToControlFlowPass());
    pm.addPass(memref::createExpandStridedMetadataPass());
    pm.addPass(createLowerAffinePass());
    pm.addPass(createSCFToControlFlowPass());
    // Expand math ops (roundeven, round, ceil, ...) before lowering to LLVM so
    // they do not become libcalls (e.g. roundevenf) the DSP cannot resolve.
    pm.addNestedPass<func::FuncOp>(createExpandMathOpsPass());
    pm.addPass(createConvertMathToLLVMPass());

    if (expandBoolVec)
      pm.addNestedPass<func::FuncOp>(createExpandBoolVecPass());

    if (enableFastInverse)
      pm.addPass(createFastInversePass());
    pm.addPass(createConvertVectorToLLVMPass());
    pm.addPass(createLegalizeFP8CastsToLLVMCallPass());

    if (specializeKernelToArgAlignment)
      pm.addPass(createLLVMAlignmentPropagationPass(
          setLLVMAlign(mlir::hexagon::LLVMAlignmentPropagationOptions{})));

    if (enableSetAliasScopes)
      pm.addNestedPass<func::FuncOp>(createSetAliasScopesPass());

    pm.addPass(createConvertIndexToLLVMPass(
        setIndexBitwidth(ConvertIndexToLLVMPassOptions{})));

    pm.addPass(createConvertAsyncToLLVMPass());

    // Debug: print static memref values before memref->LLVM finalization.
    if (injectMemrefPrint)
      pm.addPass(createHexagonInjectMemrefPrintPass(memrefPrintNumValues));

    pm.addPass(createConvertFuncToLLVMPass(ConvertFuncToLLVMPassOptions{}));

    pm.addPass(hexagon::createDMAToLLVMPass());
    pm.addPass(hexagonmem::createHexagonMemToLLVMPass(
        setDeviceType(hexagonmem::HexagonMemToLLVMOptions{})));
    pm.addPass(hexkl::createHexKLToLLVMPass());

    pm.addPass(hexagon::createFinalizeMemRefAndCorePtrToLLVMConversionPass(
        setEnableCollapseAddressSpace(
            hexagon::FinalizeMemRefAndCorePtrToLLVMConversionOptions{})));

    if (enableCollapseAddressSpace)
      pm.addPass(createReconcileUnrealizedCastsPass());

    pm.addPass(createArithToLLVMConversionPass());
    pm.addPass(createLegalizeLateFP8CastsToLLVMCallPass());

    pm.addPass(createConvertControlFlowToLLVMPass());

    pm.addPass(createUBToLLVMConversionPass());
    pm.addPass(createCanonicalizerPass());
    pm.addPass(createCSEPass());
    pm.addPass(createReconcileUnrealizedCastsPass());

    // printf-based instrumentation (requires LLVM dialect).
    if (injectProgressPrints)
      pm.addPass(createHexagonInjectProgressPrintsPass());
    if (printArgPointers)
      pm.addPass(createHexagonPrintArgPointersPass());

    if (enableHexagonRoutines) {
      HexagonLLVMEnableHexagonRoutinesOptions routineOpts;
      routineOpts.useSchraudolphExp =
          enableFastExpApprox && fastExpApproxMethod == "schraudolph";
      pm.addPass(createHexagonLLVMEnableHexagonRoutinesPass(routineOpts));
    }

    if (failed(runPipeline(pm, getOperation()))) {
      signalPassFailure();
    }
  }
};

} // namespace

std::unique_ptr<OperationPass<ModuleOp>>
hexagon::createLinalgToLLVMPass(const LinalgToLLVMOptions &options) {
  return std::make_unique<LinalgToLLVMPass>(options);
}
