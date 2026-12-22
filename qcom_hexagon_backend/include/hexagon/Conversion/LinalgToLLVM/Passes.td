//===- Passes.td - Linalg to LLVM conversion passes  -------*- tablegen -*-===//
//
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause.
// For more license information:
//   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
//
//===----------------------------------------------------------------------===//

#ifndef HEXAGON_LINALG_TO_LLVM_CONVERSION_PASSES
#define HEXAGON_LINALG_TO_LLVM_CONVERSION_PASSES

include "mlir/Pass/PassBase.td"

// -- Standalone cleanup used before SCF control-flow lowering --
def FlattenZeroLoopLinalg : Pass<"flatten-zero-loop-linalg", "mlir::func::FuncOp"> {
  let summary = "Flatten side-effect-only zero-loop linalg.generic wrappers";
  let description = [{
    Triton can wrap scalar assertions in zero-loop linalg.generic operations.
    Flattening these wrappers before SCF-to-control-flow conversion prevents
    the conversion from creating invalid multi-block linalg regions.
  }];
  let constructor = "hexagon::createFlattenZeroLoopLinalgPass()";
}

// -- The main linalg-to-llvm pass-pipeline --
def LinalgToLLVM : Pass<"linalg-to-llvm", "mlir::ModuleOp"> {
  let summary = "Convert Linalg to LLVM";
  let constructor = "hexagon::createLinalgToLLVMPass()";
  let options = [
    Option<"puntBuffer", "punt-buffer", "bool",
           /*default=*/"true",
           "Punt input kernel buffer pointer directly to user instead"
           " of making local copy first.">,
    Option<"returnValueOptimization", "rvo", "bool",
           /*default=*/"true",
           "Rewrites the IR so that it is easier for one-shot bufferizer and"
           " eliminate empty-tensor to fold away unnecessary copying from"
           " local buffer to output buffer">,
    Option<"enableMatmulToConv", "enableMatmulToConv", "bool",
            /*default=*/"false",
            "Lower matmul ops to conv ops">,
    Option<"fusion", "fusion", "bool",
           /*default=*/"true",
           "Attempt to fuse linalg generic ops">,
    Option<"fusionAllowRecompute", "far", "bool",
           /*default=*/"false",
           "Allow recomputing values when fusing linalg generic ops">,
    Option<"fusionDoMultiUse", "fdmu", "bool",
           /*default=*/"true",
           "Do multi-use fusion">,
    Option<"fusionElementwiseOnly", "feo", "bool",
           /*default=*/"false",
           "Only fuse into elementwise (all-parallel) consumers; skip fusion "
           "when the consumer has any reduction iterator type">,
    Option<"useInterchangeVector", "use-interchange-vector", "bool",
           /*default=*/"false",
           "Use interchange vector in the HexagonTiling pass"
           " if default inner loop is not conducive for vectorization.">,
    Option<"enableDoubleBuffering", "enable-double-buffering", "bool",
          /*default=*/"false",
          "Enable double buffering optimization">,
    Option<"enableSCFThreading", "enable-scf-threading", "bool",
          /*default=*/"false",
          "Enable scf-level multi-threading">,
    Option<"enableMultiThreading", "enable-multi-threading", "bool",
          /*default=*/"false",
          "Enable asnyc multi-threading">,
    Option<"numThreads", "num-threads", "int64_t",
          /*default=*/"4",
          "Preferred number of virtual threads for async multi-threading">,
    Option<"addFastMath", "add-fastmath", "bool",
           /*default=*/"true",
           "Add Fast Math Flag to HexagonAddFastMath Pass.">,
    Option<"splitTilingRange", "split-tiling-range", "bool",
          /*default=*/"true",
          "Configure HexagonTiling pass to do op splitting, "
          "instead of padding, when dealing with loops "
          "which are not  perfectly tileable.">,
    Option<"enableSplitReduction", "enable-split-reduction", "bool",
           /*default=*/"true",
           "Configure HexagonTiling pass to enable split reduction, "
           " for reduction loops. ">,
    Option<"enableSplitReduceGeneric", "enable-split-reduce-generic", "bool",
           /*default=*/"false",
           "Enable split-reduce-generic to convert linalg.generic [reduce] {..}"
           "into a linalg.generic [reduce, parallel] {..} for vectorization, "
           "followed by a final single reduction.">,
    Option<"enableSlicing", "enable-slicing", "bool",
           /*default=*/"false",
           "Flag to enable/disable operator slicing pass">,
    Option<"slicingFactor", "slicing-factor", "int",
           /*default=*/"1",
           "Operator slicing factor.">,
    Option<"expandBoolVec", "expand-bool-vec", "bool",
           /*default=*/"true",
           "replace ui1_to_fp with select %cond %vec_1s %vec_0s">,
    Option<"enableHexagonRoutines", "enable-hexagon-routines", "bool",
          /*default=*/"true",
          "Replaces LLVM intrisics with vectorized Hexagon routines.">,
    Option<"enableVTCMTiling", "enable-vtcm-tiling", "bool",
          /*default=*/"true",
          "enable lowering linalg-on-tensors (DDR) to tiled-compute on VTCM">,
    Option<"vaChunkBytes", "va-chunk-bytes", "int64_t",
          /*default=*/"1048576",
          "Size threshold in bytes for simpleExtendVA fd-backed mappings "
          "(default 1 MB = 1048576)">,
    Option<"simpleExtendVA", "simple-extend-va", "bool",
          /*default=*/"false",
          "Replace large memref args with i32 fds and insert "
          "map_pa_to_va at first use.">,
    Option<"scratch", "scratch", "int64_t",
          /*default=*/"0",
          "per-instance VTCM scratch size in bytes (0 = disabled). When >0, "
          "enables external VTCM flow: InsertScratchArg injects a "
          "memref<Nxi8,1> {hexagon.scratch} arg, VTCMTilingPass tiles within "
          "this budget, and MemoryOffsetsPass replaces allocs with views.">,
    Option<"tileSizes", "tile-sizes-override", "std::string",
           /*default=*/"",
           "override tile size.">,
    Option<"enableConvertToHexagonmem", "enable-convert-to-hexagonmem", "bool",
          /*default=*/"true",
          "enable conversion from memref to hexagonmem ops">,
    Option<"enableHexagonmemCopyToDMA", "enable-hexagonmem-copy-to-dma", "bool",
          /*default=*/"false",
          "enable conversion from hexagonmem copy to dma ops">,
    Option<"enableHexKL", "enable-hexkl", "bool",
          /*default=*/"false",
          "Enable linalg matmul to hexkl dialect lowering">,
    Option<"relaxFP32MatmulToFP16", "relax-fp32-matmul-to-fp16", "bool",
          /*default=*/"false",
          "When HexKL lowering is enabled, relax fp32 matmul inputs to fp16 "
          "while keeping fp32 accumulation/output.">,
    Option<"hexKLMode", "hexkl-mode", "std::string",
          /*default=*/"\"micro\"",
          "HexKL API mode: 'micro' (default), 'macro', or 'micro-daemon' "
          "(dedicated-HMX-thread model)">,
    Option<"hmxVtcmBudgetBytes", "hmx-vtcm-budget-bytes", "int64_t",
          /*default=*/"524288",
          "Per-worker VTCM budget for the HMX micro-daemon path in bytes">,
    Option<"hmxN32GroupLimit", "hmx-n32-group-limit", "int64_t",
          /*default=*/"0",
          "Maximum N32 tiles per HMX output group (0 selects the largest fit)">,
    Option<"hexKLActScaleFile", "hexkl-act-scale-file", "std::string",
          /*default=*/"\"\"",
          "JSON file mapping function names to activation scale factors for "
          "HexKL micro. Produced by compute_hexkl_scales.py.">,
    Option<"hexKLRuntimeReuseSchedule", "hexkl-runtime-reuse-schedule",
          "std::string", /*default=*/"\"\"",
          "Runtime WH schedule; omitted selects single-strip for HexKL micro, "
          "legacy otherwise">,
    Option<"hexKLRuntimeReuseVtcmBudgetBytes",
          "hexkl-runtime-reuse-vtcm-budget-bytes", "int64_t",
          /*default=*/"8388608",
          "Positive per-matmul VTCM planning budget in bytes for HexKL "
          "runtime WH reuse (default 8 MiB)">,
    Option<"enableCollapseAddressSpace", "enable-collapse-address-space", "bool",
          /*default=*/"true",
          "replace llvm.ptr<1> with llvm.ptr at last stage of convert-to-llvm">,
    Option<"lowerConstantsInSeparateSharedObjects", "lower-constants-in-separate-shared-objects", "bool",
          /*default=*/"false",
          "Lowers the constant tensors separately in their own MLIR modules, which then get compiled independently into their own .o, and then independently into various shared objects (.so)">,
    Option<"enableBufferization", "enable-bufferization", "bool",
          /*default=*/"true",
          "enable bufferization passes; set to false for manual buffer management">,
    Option<"enableSeedLayoutConversions", "enable-seed-layout-conversions", "bool",
          /*default=*/"false",
          "wraps HMX applicable convolutions with layout conversions">,
    Option<"enableConvTiling", "enable-conv-tiling", "bool",
          /*default=*/"false",
          "Tile the Convolution Op">,
    Option<"convTileSizes", "conv-tile-sizes", "std::string",
          /*default=*/"",
          "Provide the tile sizes in the following format: '<dim1>:<tilesize1>, <dim2>:<tilesize2>,...' ">,
    Option<"enableLWP", "enable-lwp", "bool",
           /*default=*/"false",
           "Flag to enable/disable lwp instrumentation">,
    Option<"lwpRecordMode", "lwp-record-mode", "std::string",
           /*default=*/"\"timestamps\"",
           "LWP recording mode: timestamps or aggregate">,
    Option<"enableBroadcastedReductionToButterfly",
           "enable-broadcasted-reduction-to-butterfly", "bool",
           /*default=*/"false",
           "Run the broadcasted-reduction-to-butterfly pass before "
           "SCFToControlFlow (in scf form). Rewrites "
           "vector.reduction + (optional scalar arith/math chain) + "
           "vector.broadcast as an elementwise butterfly reduction with the "
           "scalar chain ops vectorized lane-wise.">,
    Option<"enableCompositeOps", "enable-composite-ops", "bool",
           /*default=*/"false",
           "Recognize composite patterns (e.g. softmax) and replace "
           "with optimized composite ops, then lower to vectorized loops.">,
    Option<"disableLWPLoop", "loop", "bool",
           /*default=*/"false",
           "Turn on or off loop level instrumentation">,
    Option<"LWPloopDepth", "depth", "int",
           /*default=*/"1",
           "Depth level instrumentation">,
    Option<"setMemrefAllocAlignment", "localMemrefAlignment", "bool",
           /*default=*/"false",
           "Set alignment for intermediate tensors to 128 in alignment pass">,
    Option<"specializeKernelToArgAlignment", "specialize-kernel-to-arg-alignment",
           "bool", /*default=*/"false",
           "Run the llvm-alignment-propagation pass assuming 128-byte alignment "
           "on kernel pointer arguments. When false, the pass is omitted.">,
    Option<"enableSetAliasScopes", "enable-set-alias-scopes", "bool",
           /*default=*/"false",
           "Run set-alias-scopes to emit per-access alias_scopes/noalias_scopes "
           "metadata on LLVM memory ops. Enabling assumes distinct function "
           "arguments satisfy the no-alias contract.">,
    Option<"extendPackUpperFrontier", "upper", "bool",
           /*default=*/"true",
           "Look for opportunities to extend linalg.pack frontiers.">,
    Option<"extendPackLowerFrontier", "lower", "bool",
           /*default=*/"true",
           "Look for opportunities to extend linalg.unpack frontiers.">,
    Option<"extendPackParallelsOnly", "parallels-only", "bool",
           /*default=*/"true",
           "Allow un-staging linalg ops that resolve to reduction "
           "generics even when it is possibly to pack those. This impacts "
           "both upper and lower frontier">,
    Option<"extendPackEnablePaddedPackPropagation", "enable-padded-pack-prop",
           "bool", /*default=*/"false",
           "Allow propagation of pack op with padding values without "
           "checking for safety">,
    Option<"device_type", "device-type", "std::string",
	   /*default=*/"\"hexagon\"",
           "Target device type (only hexagon is supported) for backend-specific lowering">,
    Option<"enableVectorization", "enable-vectorization", "bool",
          /*default=*/"true",
          "Enable vectorization for HVX">,
    Option<"disableI1Vectorization", "disable-i1-vectorization", "bool",
          /*default=*/"false",
          "Skip vectorization of linalg ops with i1 tensor operands or "
          "results (avoids <N x i1> vector stores that have no ISel pattern "
          "on Hexagon)">,
    Option<"enableFlattenInnerLoops", "enable-flatten-inner-loops", "bool",
          /*default=*/"true",
          "Combine contiguous inner dimensions to fill HVX vectors">,
    Option<"enablePackedGenericVectorization", "enable-packed-generic-vectorization", "bool",
          /*default=*/"false",
          "Enable vectorization of generic ops in packed layouts">,
    Option<"enablePackedGenericLoopSplitting", "enable-packed-generic-loop-splitting", "bool",
          /*default=*/"true",
          "Enable loop splitting to vectorize Nx32 repacked inputs">,
    Option<"enablePackedGenericEagerVectorization", "enable-packed-generic-eager-vectorization", "bool",
          /*default=*/"false",
          "Eagerly vectorize all operands upfront instead of deferring">,
    Option<"enableConversionToFp16", "enable-conversion-to-fp16", "bool",
          /*default=*/"true",
          "Enables the pass which converts fp64/fp32 operations to fp16">,
    Option<"enableHVXInlining", "enable-hvx-inlining", "bool",
          /*default=*/"false",
          "Enable aggressive inlining after linking runtime modules">,
    Option<"enableSCFLoopUnroll", "enable-scf-loop-unroll", "bool",
          /*default=*/"false",
          "Enable SCF loop unrolling optimization">,
    Option<"enableUnrollAndJam", "enable-unroll-and-jam", "bool",
          /*default=*/"false",
          "Enable outer-loop unroll-and-jam of reduction loops (at linalg "
          "level, before vectorization) to expose independent reduction "
          "chains and improve ILP on the in-order VLIW scheduler.">,
    Option<"unrollAndJamFactor", "unroll-and-jam-factor", "int64_t",
          /*default=*/"2",
          "Factor for the unroll-and-jam pass when enableUnrollAndJam is set.">,
    Option<"enableFastExpApprox", "enable-fast-exp-approx", "bool",
          /*default=*/"false",
          "Replace math.exp / math.exp2 with vectorizable polynomial+IEEE-bit approx">,
    Option<"fastExpApproxDegree", "fast-exp-approx-degree", "unsigned",
           /*default=*/"3",
           "Polynomial degree for the 2^f minimax approx in FastExpApproxPass (1..10)">,
    Option<"fastExpApproxMethod", "fast-exp-approx-method", "std::string",
           /*default=*/"\"polynomial\"",
           "'polynomial' (default) or faster 'schraudolph' for x <= 0.">,
    Option<"forceHVXCroutonization", "force-hvx-croutonization", "bool",
          /*default=*/"false",
          "Force HVX croutonization pass">,
    Option<"enablePromoteTiledSCFLoopToVTCM", "enable-promote-tiled-scf-loop-to-vtcm", "bool",
          /*default=*/"false",
          "Enable promote tiled SCF loop to VTCM pass">,
    Option<"enableVectorAccumulatorForReduction", "enable-vector-accumulator-for-reduction", "bool",
          /*default=*/"false",
          "Enable vector accumulator optimization for reductions">,
    Option<"enableNSPSharding", "enable-nsp-sharding", "bool",
           /*default=*/"false",
           "Enable NSP sharding (planner + propagation + spmdize).">,
    Option<"nspCount", "nsp-count", "int",
           /*default=*/"64",
           "Number of NSP participants to shard across.">,
    Option<"nspCores", "nsp-cores", "int",
           /*default=*/"0",
           "Number of NSP cores to shard across.">,
    Option<"nspThreads", "nsp-threads", "int",
           /*default=*/"0",
           "Number of NSP threads per core to shard across.">,
    Option<"shardingAllowCollectives", "allow-collectives", "bool",
           /*default=*/"false",
           "Allow collectives during NSP sharding (otherwise restrict to distributed loops only).">,
    Option<"enableFastInverse", "enable-fast-inverse", "bool",
           /*default=*/"true",
           "Run FastInversePass (div → Quake_rsqrt multiply). "
           "Set false to keep scalar sfrecipa division for benchmarking.">,
    Option<"outlineLinalgGeneric", "outline-linalg-generic", "bool",
           /*default=*/"false",
           "Outline every linalg.generic into its own noinline func.func to "
           "reduce llvm->obj and obj->so compile time.">,
    Option<"maxScalarizeI1VectorSize",
           "max-scalarize-i1-vector-size", "int64_t",
           /*default=*/"128",
           "Maximum vector size to scalarize for byte-backed i1 transfers.">,
    // dealloc-after-last-use and the standard buffer-deallocation pipeline
    // (buildBufferDeallocationPipeline) are mutually exclusive: when
    // dealloc-after-last-use is true the standard pipeline is skipped entirely,
    // and when it is false HexagonDeallocAfterLastUse is not run.
    Option<"deallocAfterLastUse", "dealloc-after-last-use", "bool",
           /*default=*/"false",
           "Mutually exclusive with buildBufferDeallocationPipeline: when true, "
           "runs HexagonDeallocAfterLastUse and skips the standard pipeline; "
           "when false (default), the standard pipeline runs. "
           "Inserts a memref.dealloc after the interprocedural last use of each "
           "large memref.alloc (threshold = dealloc-chunk-bytes), tracking "
           "through views and pass-through outlined calls. NOTE: only allocs >= "
           "that threshold are freed on this path.">,
    Option<"deallocChunkBytes", "dealloc-chunk-bytes", "int64_t",
           /*default=*/"0",
           "Byte threshold at or above which HexagonDeallocAfterLastUse tracks "
           "and deallocates a memref.alloc (0 = disabled). Only meaningful when "
           "dealloc-after-last-use is true. Independent of va-chunk-bytes (the "
           "VA tile size).">,
    Option<"injectProgressPrints", "inject-progress-prints", "bool",
           /*default=*/"false",
           "Debug: inject printf progress/kernel-time prints at the entry "
           "function and outlined functions.">,
    Option<"printArgPointers", "print-arg-pointers", "bool",
           /*default=*/"false",
           "Debug: print the allocated pointer of each memref arg at entry of "
           "outlined functions via printf.">,
    Option<"injectMemrefPrint", "inject-memref-print", "bool",
           /*default=*/"false",
           "Debug: inject runtime calls printing memref values at function "
           "entry (static-shaped memrefs only).">,
    Option<"memrefPrintNumValues", "memref-print-num-values", "int64_t",
           /*default=*/"5",
           "Number of first/last values printed per memref.">
   ];
}

// --- Supporting passes ---

def FormAsyncThreads : Pass<"form-async-threads", "func::FuncOp"> {
  let summary = "Rewrite scf::forall as async threads";
  let constructor = "hexagon::createFormAsyncThreadsPass()";
}
def FormSCFThreads : Pass<"form-scf-threads", "func::FuncOp"> {
  let summary = "Multi-thread SCF loop";
  let description = [{
    This pass turns scf::for into parallel loops for multi-threading.
    It runs early on in the pipeline and looks for scf:for that is
    over-arching over most of the kernel. The pass will do some
    checks but the onus is currently mostly on the user to guarantee
    parallel conversion correctness.
  }];
  let constructor = "hexagon::createFormSCFThreadsPass()";
}

def FormVirtualThreads : Pass<"form-virtual-threads", "func::FuncOp"> {
  let summary = "Rewrite generics as scf::forall for thread formation"
                 "after further lowering.";
  let constructor = "hexagon::createFormVirtualThreadsPass()";
  let options = [
       Option<"preferredNumThreads", "preferred-num-threads", "int64_t",
              /*default=*/"4",
              "Preferred number of virtual threads to create.">,
       Option<"blockSize", "block-size", "int64_t",
              /*default=*/"0",
              "Block size for testing (user-override)">,
  ];
}

def FormCompositeVirtualThreads
    : Pass<"form-composite-virtual-threads", "func::FuncOp"> {
  let summary = "Tile composite ops to scf::forall for multi-threading";
  let description = [{
    Tiles composite dialect ops (softmax, rms_norm, layer_norm) along their
    parallel (non-reduction) dimensions using TilingInterface, wrapping the
    result in scf.forall.  Must run before bufferization at tensor level.
    FormAsyncThreadsPass later converts the scf.forall to async.execute.
  }];
  let constructor = "hexagon::createFormCompositeVirtualThreadsPass()";
  let options = [
       Option<"preferredNumThreads", "preferred-num-threads", "int64_t",
              /*default=*/"4",
              "Preferred number of virtual threads to create.">,
       Option<"blockSize", "block-size", "int64_t",
              /*default=*/"0",
              "Block size for testing (user-override)">,
  ];
}

def HexmemCpyToDMA :
    InterfacePass<"hexmem-cpy-to-dma", "mlir::FunctionOpInterface"> {
  let summary = "Pass to rewrite hexagonmem.copy and memref.copy ops to memref.dma ops";

  let constructor =
       "hexagon::createHexmemCpyToDMAPass()";
}

def HexagonExtendPack:
    InterfacePass<"extend-pack-frontier", "mlir::FunctionOpInterface"> {
  let summary = "Extend pack and unpack frontier around linalg ops.";

  let options = [
    Option<"upperFrontier", "upper", "bool",
           /*default=*/"true",
           "Look for opportunities to extend linalg.pack frontiers.">,
    Option<"lowerFrontier", "lower", "bool",
           /*default=*/"true",
           "Look for opportunities to extend linalg.unpack frontiers.">,
    Option<"parallelsOnly", "parallels-only", "bool",
           /*default=*/"true",
           "Allow un-staging linalg ops that resolve to reduction "
           "generics even when it is possibly to pack those. This impacts "
           "both upper and lower frontier">,
    Option<"enablePaddedPackPropagation", "enable-padded-pack-prop",
           "bool", /*default=*/"false",
           "Allow propagation of pack op with padding values without "
           "checking for safety">
  ];

  let constructor =
       "hexagon::createHexagonExtendPackPass()";
}

def HexagonFusion :
    InterfacePass<"hexagon-fusion", "mlir::FunctionOpInterface"> {
  let summary = "Pass to fuse linalg generic ops";
  let options = [
    Option<"fusionAllowRecompute", "far", "bool",
           /*default=*/"false",
           "Allow recomputing values when fusing linalg generic ops">,
    Option<"fusionDoMultiUse", "fdmu", "bool",
           /*default=*/"true",
           "Do multi-use fusion">,
    Option<"fusionElementwiseOnly", "feo", "bool",
           /*default=*/"false",
           "Only fuse into elementwise (all-parallel) consumers; skip fusion "
           "when the consumer has any reduction iterator type">
   ];
  let constructor =
       "hexagon::createHexagonFusionPass()";
}

def SplitReduceGeneric : Pass<"split-reduce-generic", "func::FuncOp"> {
  let summary = "Split generic reduction operations for optimization";
  let description = [{
    This pass splits a linalg.generic [reduce] {..}into a
    linalg.generic [reduce, parallel] {..} that can be more effectively
    vectorized. That is followed by a final horizontal reduction.
  }];
  let constructor = "hexagon::createSplitReduceGenericPass()";
}

def EraseVectorToTensorWriteback : Pass<"erase-vector-to-tensor-writeback", "func::FuncOp"> {
  let summary = "Erase unnecessary vector-to-tensor writeback in loops";
  let description = [{
    This pass optimizes IR where vectors are written back to tensors
    and yielded in scf.for loops, only to be immediately read back
    as vectors after the loop. When the tensor has no other uses,
    the loop can directly yield the vector instead.
  }];
  let constructor = "hexagon::createEraseVectorToTensorWritebackPass()";
}

def HexagonSlicing :
    Pass<"hexagon-slicing", "mlir::ModuleOp"> {
  let summary = "Pass to slice ops into K parts, "
                " where K is identified by slicingFactor";
  let options = [
    Option<"slicingFactor", "slicing-factor", "int",
           /*default=*/"1",
           "Operator slicing factor.">
  ];
  let constructor = "hexagon::createHexagonSlicingPass()";
}

def HexagonFlattenInnerLoops :
    Pass<"hexagon-flatten-inner-loops", "func::FuncOp"> {
  let summary = "Combine contiguous inner dimensions to fill vectors when the "
                "innermost loop is too short";
  let constructor = "hexagon::createHexagonFlattenInnerLoopsPass()";
}

def HexagonTiling :
    Pass<"hexagon-tiling", "mlir::ModuleOp"> {
  let summary = "Pass to tile tensor linalg ops. Presently, "
                " just for vectorization.";

  let options = [
    Option<"useInterchangeVector", "use-interchange-vector", "bool",
           /*default=*/"false",
           "Use interchange vector if default inner loop "
           "is not conducive for vectorization.">,
    Option<"splitTilingRange", "split-tiling-range", "bool",
           /*default=*/"true",
           "Split the not perfectly tileable loop into perfectly tileable "
           " and the remainder parts. If set to false, padding is added "
           "to make it a perfectly tileable shape">,
    Option<"enableSplitReduction", "enable-split-reduction", "bool",
           /*default=*/"false",
           "Splits reduction loop to expose more opportunities for "
           "vectorization, ">
   ];

  let constructor = "hexagon::createHexagonTilingPass()";
}

def HexagonVectorization :
    Pass<"hexagon-vectorization", "mlir::ModuleOp"> {
  let summary = "Pass to vectorize tensor linalg ops.";
  let constructor = "hexagon::createHexagonVectorizationPass()";
}

def LowerPack : Pass<"lower-pack", "func::FuncOp"> {
  let summary = "lower linalg.pack to simpler ops";
  let constructor = "hexagon::createLowerPackPass()";
}

def LowerConstantsSeparately : Pass<"lower-constants-separately", "mlir::ModuleOp"> {
  let summary = "Lowers constants separately from the code, possibly in multiple modules if above a certain threshold"; 
  let constructor = "hexagon::createLowerConstantsSeparatelyPass()";
}

def RewriteUBPoisonToZero :
    Pass<"rewrite-ub-poison-to-zero", "mlir::ModuleOp"> {
  let summary = "Pass to rewrite ub poison values to zero.";
  let constructor = "hexagon::createRewriteUBPoisonToZeroPass()";
}

def VTCMMaskWidening :
     InterfacePass<"vtcm-mask-widening", "mlir::FunctionOpInterface"> {
  let summary = "Widen i1 mask operands of VTCM-tiling-selected ops to i8 in place";
  let description = [{
    Walks every linalg.generic with pure tensor semantics and, for any
    operand whose tensor element type is i1, retypes the producer (for outs)
    or inserts a widening cast (for ins) to i8 in place, reconciling every
    consumer (linalg.generic ins/outs, tensor.extract) with a transient
    scalar cast. Must run immediately before VTCMTilingPass so no i1-typed
    operand remains for it to stage.
  }];
  let options = [
    Option<"tileSizes", "tile-size-override", "std::string",
           /*default=*/"",
           "override tile size. Only intended for debugging.">,
    Option<"vtcmBudget", "vtcm-budget", "int64_t",
           /*default=*/"0",
           "per-instance VTCM budget in bytes for tile size computation. "
           "0 = use default (vtcmSizeInBytes = 2 MB).">
  ];
  let constructor = "hexagon::createVTCMMaskWideningPass()";
}

def SpecializeLinalgMatmul :
    Pass<"hexagon-specialize-linalg-matmul", "mlir::ModuleOp"> {
  let summary = "Specialize matching linalg.generics to linalg.matmul";
  let constructor = "hexagon::createSpecializeLinalgMatmulPass()";
}

def VTCMTiling :
     InterfacePass<"vtcm-tiling", "mlir::FunctionOpInterface"> {
  let summary = "Lower linalg-on-tensors (DDR) to tiled-compute on VTCM";
  let options = [
    Option<"tileSizes", "tile-size-override", "std::string",
           /*default=*/"",
           "override tile size. Only intended for debugging.">,
    Option<"vtcmBudget", "vtcm-budget", "int64_t",
           /*default=*/"0",
           "per-instance VTCM budget in bytes for tile size computation. "
           "0 = use default (vtcmSizeInBytes = 2 MB).">
  ];
  let constructor = "hexagon::createVTCMTilingPass()";
}

def ConversionToFp16 :
    InterfacePass<"conversion-to-fp16", "mlir::FunctionOpInterface"> {
  let summary =
        "Pass to convert intermediate fp32 and fp64 operations to fp16 operations";
  let constructor = "hexagon::createConversionToFp16Pass()";
}

def OptimizeExtfTruncfOp :
    InterfacePass<"optimize-extf-truncf-op", "mlir::FunctionOpInterface"> {
  let summary =
        "Pass to optimize IR and remove redundant extf and truncf op";
  let constructor = "hexagon::createOptimizeExtfTruncfOpPass()";
}

def HexagonVectorizePackedGeneric
    : Pass<"hexagon-vectorize-packed-generic", "mlir::func::FuncOp"> {
  let summary = "General-purpose vectorization for linalg.generic ops with packed layouts (32x2)";
  let description = [{
    This pass vectorizes linalg.generic operations operating on packed layouts
    where some inputs/outputs have last 2 dimensions as 32x2. The pass also
    vectorizes element-wise generic ops operating on unpacked tensors with
    static shapes, when the number of elements in the tensor >= 64, and when 
    the number of elements in the last dimension < 64. The pass applies 
    heuristics to maximize vectorization:
    
    1) Prioritize vectorizing loads/stores of tensors with most elements
       (usually inputs and outputs, so last 2 iterators remain intact)
    2) Perform reductions in registers by permuting loops to bring reduction
       dims close together (without changing positions of last 2 iterators)
    3) Vectorize loads/stores of smaller tensors via loop permutations and
       splitting (without changing positions of last 2 iterators)
    4) Use shuffles on loaded values to make them usable in vector computation
    5) Use shuffles to store results back to memory (if necessary)
    6) Flatten element-wise generic ops whose tensors' last dim < 64, and 
       number of elements >=64. These are not handled by the existing
       vectorizer. Restore the shape after vectorization.
    
    The shuffle maps are derived from the affine maps for tensor accesses.
  }];
  let constructor = "hexagon::createHexagonVectorizePackedGenericPass()";
  let options = [
    Option<"enablePackedGenericLoopSplitting", "enable-packed-generic-loop-splitting", "bool",
           /*default=*/"true",
           "Enable loop splitting to vectorize Nx32 repacked inputs">,
    Option<"enablePackedGenericEagerVectorization", "enable-packed-generic-eager-vectorization", "bool",
           /*default=*/"false",
           "Eagerly vectorize all operands upfront instead of deferring">,
  ];
}

def PromoteTiledSCFLoopToVTCM :
    InterfacePass<"promote-tiled-scf-loop-to-vtcm", "mlir::FunctionOpInterface"> {
  let summary = "Promote tiled SCF loop to VTCM";
  let constructor = "hexagon::createPromoteTiledSCFLoopToVTCMPass()";
}

def LinalgToComposite :
    InterfacePass<"linalg-to-composite", "mlir::FunctionOpInterface"> {
  let summary = "Recognize composite patterns in linalg and replace with composite ops";
  let description = [{
    Identifies operation patterns expressed as DAGs of linalg.generic ops and
    replaces them with single composite dialect ops.  Currently supports:

      softmax: max-reduce -> broadcast -> sub -> exp -> sum-reduce -> 1/sum -> broadcast -> mul
               -> composite.softmax

    New recognition patterns are added alongside existing ones.
  }];
  let constructor = "hexagon::createLinalgToCompositePass()";
}

def LowerComposite :
    InterfacePass<"lower-composite", "mlir::FunctionOpInterface"> {
  let summary = "Lower composite dialect ops to vectorized loops";
  let description = [{
    Lowers memref-form composite ops to vectorized scf.for loops targeting
    HVX-width vectors.  Currently supports:

      composite.softmax: three vectorized loops (max-reduce, fused exp+sum,
      normalize) with 2x unrolling.

    New composite op patterns are registered alongside existing ones.
  }];
  let constructor = "hexagon::createLowerCompositePass()";
}

def VTCMTilingComposite :
    InterfacePass<"vtcm-tiling-composite", "mlir::FunctionOpInterface"> {
  let summary = "Tile composite ops and promote operands to VTCM";
  let description = [{
    Tiles composite dialect ops (softmax, rms_norm, layer_norm) along their
    parallel dimensions using TilingInterface and promotes the tiled slices
    to VTCM via bufferization.alloc_tensor with memory_space = 1.

    Small tensors that fit entirely in the VTCM budget are promoted without
    tiling.  Larger tensors are tiled into scf.for loops sized to fit the
    budget, then each slice is copied to VTCM before the composite compute.

    The generated tiling loop is annotated with `tiled_generic` and
    `all_parallel` so that the downstream double-buffering passes (S1/S2)
    can recognise and rewrite it.

    Must run before bufferization (at tensor level), after VTCMTilingPass.
  }];
  let options = [
    Option<"vtcmBudget", "vtcm-budget", "int64_t",
           /*default=*/"0",
           "per-instance VTCM budget in bytes for tile size computation. "
           "0 = use default (vtcmSizeInBytes = 2 MB).">
  ];
  let constructor = "hexagon::createVTCMTilingCompositePass()";
}

#endif
