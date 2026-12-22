// NSP Sharding Lit Tests:
//   shard_planner.mlir       - Planner on 1D/2D elementwise + matmul
//   sharding_propagation.mlir - Propagation infers sharding for unannotated ops
//   nsp_pipeline.mlir         - Full nsp-shard pipeline (localize+materialize) on 1D/2D
//   shard_to_llvm.mlir        - Lowers shard ops to arith with Hexagon ABI
//   end_to_end.mlir           - Single-op full flow (plan -> lower)
//   pipeline_stages.mlir      - Chained ops showing each stage (PLAN/PROP/LOCAL/LOWER)

// RUN: linalg-hexagon-opt %s \
// RUN:   --pass-pipeline='builtin.module(func.func(nsp-shard-planner))' \
// RUN:   | FileCheck %s --check-prefix=PLAN
// RUN: linalg-hexagon-opt %s \
// RUN:   --pass-pipeline='builtin.module(func.func(nsp-shard-planner,nsp-sharding-propagation))' \
// RUN:   | FileCheck %s --check-prefix=PROP
// RUN: linalg-hexagon-opt %s \
// RUN:   --pass-pipeline='builtin.module(nsp-shard{nsp-count=4 canonicalize=false})' \
// RUN:   | FileCheck %s --check-prefix=LOCAL
// RUN: linalg-hexagon-opt %s \
// RUN:   --pass-pipeline='builtin.module(nsp-shard{nsp-count=4 canonicalize=false},shard-to-llvm)' \
// RUN:   | FileCheck %s --check-prefix=LOWER

// Two chained elementwise ops: the planner annotates each independently,
// propagation connects them, localize slices to local tiles, shard-to-llvm
// removes all shard ops.

func.func @chained_vadd(%arg0: tensor<64xf32>, %arg1: tensor<64xf32>,
                         %arg2: tensor<64xf32>, %dest: memref<64xf32>,
                         %ntpc: index, %num_cores: index, %reserved0: index,
                         %tid: index, %cid: index, %reserved1: index) {
  %init0 = tensor.empty() : tensor<64xf32>
  %0 = linalg.generic {
    indexing_maps = [affine_map<(d0) -> (d0)>,
                     affine_map<(d0) -> (d0)>,
                     affine_map<(d0) -> (d0)>],
    iterator_types = ["parallel"]
  } ins(%arg0, %arg1 : tensor<64xf32>, tensor<64xf32>)
    outs(%init0 : tensor<64xf32>) {
  ^bb0(%a: f32, %b: f32, %c: f32):
    %add = arith.addf %a, %b : f32
    linalg.yield %add : f32
  } -> tensor<64xf32>
  %init1 = tensor.empty() : tensor<64xf32>
  %1 = linalg.generic {
    indexing_maps = [affine_map<(d0) -> (d0)>,
                     affine_map<(d0) -> (d0)>,
                     affine_map<(d0) -> (d0)>],
    iterator_types = ["parallel"]
  } ins(%0, %arg2 : tensor<64xf32>, tensor<64xf32>)
    outs(%init1 : tensor<64xf32>) {
  ^bb0(%a: f32, %b: f32, %c: f32):
    %add = arith.addf %a, %b : f32
    linalg.yield %add : f32
  } -> tensor<64xf32>
  bufferization.materialize_in_destination %1 in writable %dest
    : (tensor<64xf32>, memref<64xf32>) -> ()
  return
}

// PLAN: shard.grid @nsp
// PLAN-LABEL: func.func @chained_vadd
// PLAN-DAG: shard.shard %arg0 to {{.*}} annotate_for_users
// PLAN-DAG: shard.shard %arg1 to {{.*}} annotate_for_users
// PLAN: linalg.generic
// PLAN: shard.shard %arg2 to {{.*}} annotate_for_users
// PLAN: linalg.generic

// PROP: shard.grid @nsp
// PROP-LABEL: func.func @chained_vadd
// PROP-DAG: shard.shard %arg0 to {{.*}} annotate_for_users
// PROP-DAG: shard.shard %arg1 to {{.*}} annotate_for_users
// PROP: linalg.generic
// PROP: shard.shard %arg2 to {{.*}} annotate_for_users
// PROP: linalg.generic

// LOCAL-LABEL: func.func @chained_vadd
// LOCAL: shard.all_slice %arg0 {{.*}} : tensor<64xf32> -> tensor<16xf32>
// LOCAL: shard.all_slice %arg1 {{.*}} : tensor<64xf32> -> tensor<16xf32>
// LOCAL: linalg.generic {{.*}} ins({{.*}} : tensor<16xf32>, tensor<16xf32>)
// LOCAL: shard.all_slice %arg2 {{.*}} : tensor<64xf32> -> tensor<16xf32>
// LOCAL: linalg.generic {{.*}} ins({{.*}} : tensor<16xf32>, tensor<16xf32>)
// LOCAL: memref.subview {{.*}} [16] [1]
// LOCAL: bufferization.materialize_in_destination

// LOWER-LABEL: func.func @chained_vadd
// LOWER-NOT: shard.
// LOWER-NOT: nsp.
// LOWER: arith.muli %arg8, %arg4
// LOWER: arith.addi
// LOWER: tensor.extract_slice %arg0
// LOWER: tensor.extract_slice %arg1
// LOWER: linalg.generic {{.*}} ins({{.*}} : tensor<16xf32>, tensor<16xf32>)
// LOWER: tensor.extract_slice %arg2
// LOWER: linalg.generic {{.*}} ins({{.*}} : tensor<16xf32>, tensor<16xf32>)
// LOWER: memref.subview %arg3
// LOWER: bufferization.materialize_in_destination
