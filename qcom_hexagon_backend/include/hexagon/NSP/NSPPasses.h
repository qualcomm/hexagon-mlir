//===- NSPPasses.h --------------------------------------------------------===//
//
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause.
// For more license information:
//   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
//
//===----------------------------------------------------------------------===//
//
// Public entry points for the NSP (Network Signal Processor) sharding pipeline.
//
// The NSP pipeline transforms single-core linalg-on-tensor IR into multi-core
// SPMD code that partitions work across a 1-D grid of NSPs. The
// canonical pass sequence is:
//
//   1. Planner        — analyze linalg.generic ops and attach shard dialect
//                       annotations (shard.grid, shard.sharding, shard.shard).
//   2. Propagation    — infer missing shardings across the dataflow graph via
//                       ShardingInterface (forked from upstream Mesh).
//   3. Localize       — rewrite annotated compute into per-participant local
//                       tensor ops + nsp.materialize_tile hand-off ops.
//                       Alternatively, distribute scf.for loops cyclically.
//   4. Materialize    — lower nsp.materialize_tile into memref.subview writes
//                       using shard.process_linear_index for offset
//                       computation.
//
// Key design invariant: after Localize and before Materialize, the IR retains
// pure tensor semantics. This allows standard tiling/vectorization passes to
// run between steps 3 and 4 without awareness of the sharding infrastructure.
//
// After materialization, the ShardToLLVM conversion pass (separate from this
// header) lowers residual shard dialect ops (process_linear_index, all_slice,
// grid, sharding) into arith/tensor using the Hexagon runtime ABI.
//
//===----------------------------------------------------------------------===//

#ifndef QCOM_HEXAGON_BACKEND_NSP_NSPPASSES_H
#define QCOM_HEXAGON_BACKEND_NSP_NSPPASSES_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Pass/Pass.h"
#include <memory>

namespace mlir {
namespace hexagon {

//===----------------------------------------------------------------------===//
// Pass factories
//===----------------------------------------------------------------------===//

/// Create the NSP shard planner pass with default policy (64 Participants, no
/// collectives). Analyzes linalg generic ops within a func.func and attaches
/// shard dialect annotations describing how each tensor operand is partitioned.
std::unique_ptr<mlir::Pass> createNSPShardPlannerPass();

/// Create the planner pass with explicit policy parameters.
/// \param nspCount  Number of participants in the 1-D shard grid.
/// \param shardingAllowCollectives  If true, the planner may select sharding
///        plans that require cross-NSP communication (e-g. all-reduce for
///        reduction dimensions). Currently not implemented downstream.
std::unique_ptr<mlir::Pass>
createNSPShardPlannerPass(int64_t nspCount, bool shardingAllowCollectives);

/// Create the planner pass with an explicit 2-D hardware grid.
/// \param numCores  Number of NSP cores in grid axis 0.
/// \param numThreads  Number of threads per core in grid axis 1.
/// \param shardingAllowCollectives  If true, the planner may select sharding
///        plans that require cross-NSP communication.
std::unique_ptr<mlir::Pass>
createNSPShardPlannerPass(int64_t numCores, int64_t numThreads,
                          bool shardingAllowCollectives);

/// Create the NSP sharding propagation pass. This is a thin wrapper around
/// upstream MLIR's ShardingPropagation that additionally treats
/// bufferization.materialize_in_destination as a hard propagation boundary
/// (preventing sharding from crossing a tensor-memref transition).
std::unique_ptr<mlir::Pass> createNSPShardingPropagationPass();

/// Create the NSP localization pass (default: no collectives).
/// Rewrites shard-annotated linalg.generic ops into local tensor compute and
/// emits nsp.materialize_tile for the destination hand-off. In non-collective
/// mode, also distributes scf.for loops cyclically across participants.
std::unique_ptr<mlir::Pass> createNSPLocalizePass();

/// Create the localization pass with explicit collective policy
std::unique_ptr<mlir::Pass>
createNSPLocalizePass(bool shardingAllowCollectives);

/// Create the NSP materialization pass. Consumes nsp-materialize tile ops
/// and rewrites them into per-participant memref.subview stores, using
/// shard.process_linear_index to compute tile offsets.
std::unique_ptr<mlir::Pass> createNSPMaterializePass();

/// Create a module-level pass that pre-creates the shard.grid @nsp symbol.
///
/// NSPShardPlannerPass is a function-level pass; when threading is enabled,
/// MLIR runs all functions in parallel and the two threads race to insert the
/// same @nsp symbol.  Insert this module-level pass immediately before the
/// planner so the symbol is always created single-threadedly first.
///
/// When `matmulMinMacsPerCore` is positive, the grid may use fewer than
/// `numCores` cores (see selectNSPMatmulCores); the core count is then also
/// recorded as the `nsp.num_cores` module attribute for the launcher.
std::unique_ptr<mlir::Pass>
createNSPGridInitPass(int64_t numCores, int64_t numThreads,
                      int64_t matmulMinMacsPerCore = 0);

/// Return how many of `numCores` cores the matmul-like linalg.generic ops of
/// `module` should be sharded over, keeping at least `minMacsPerCore`
/// multiply-accumulates of the largest matmul per core.  Returns `numCores`
/// when no smaller grid applies.
int64_t selectNSPMatmulCores(mlir::ModuleOp module, int64_t numCores,
                             int64_t numThreads, int64_t minMacsPerCore);

//===----------------------------------------------------------------------===//
// Registration
//===----------------------------------------------------------------------===//

/// Register individual NSP passes with the MLIR pass registry so they are
/// visible to --list-passes and can be invoked standalone (e.g. for lit tests):
///   -nsp-shard-planner, -nsp-sharding-propagation,
///   -nsp-localize, -nsp-materialize
void registerNSPPasses();

/// Register the composite "nsp-shard" pipeline with the MLIR pipeline registry.
/// Invoked as: --pass-pipeline="nsp-shard(nsp-count=64 propagation=true ...)"
void registerNSPPipelines();

/// Register NSP-related dialect extensions (shard, tensor, bufferization, etc.)
/// into the given DialectRegistry. Must be called before context creartion so
/// that ShardingInterface models are available during propagation.
void registerNSPDialectExtensions(mlir::DialectRegistry &registry);

/// Register external ShardingInterface models for ops that participate in shard
/// propagation, but are not part of the shard dialect (e.g., linzlg.geneic,
/// tensor.expand_shape, bufferization.alloc_tensor, memref ops).
void registerNSPShardInterfaceModels(mlir::DialectRegistry &registry);

} // namespace hexagon
} // namespace mlir

#endif // QCOM_HEXAGON_BACKEND_NSP_NSPPASSES_H
