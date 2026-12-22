// RUN: linalg-hexagon-opt %s \
// RUN:   --pass-pipeline='builtin.module(func.func(nsp-sharding-propagation))' \
// RUN:   | FileCheck %s

// Verify that sharding propagates from annotated operands of the first
// generic through to the unannotated second generic.

module {
  shard.grid @nsp(shape = 4)

  // CHECK-LABEL: func.func @chained_add
  func.func @chained_add(%arg0: tensor<64xf32>, %arg1: tensor<64xf32>,
                          %arg2: tensor<64xf32>) -> tensor<64xf32> {
    %sharding = shard.sharding @nsp split_axes = [[0]] : !shard.sharding
    %s0 = shard.shard %arg0 to %sharding annotate_for_users : tensor<64xf32>
    %s1 = shard.shard %arg1 to %sharding annotate_for_users : tensor<64xf32>
    %init0 = tensor.empty() : tensor<64xf32>
    %s_init0 = shard.shard %init0 to %sharding annotate_for_users : tensor<64xf32>
    %0 = linalg.generic {
      indexing_maps = [affine_map<(d0) -> (d0)>,
                       affine_map<(d0) -> (d0)>,
                       affine_map<(d0) -> (d0)>],
      iterator_types = ["parallel"]
    } ins(%s0, %s1 : tensor<64xf32>, tensor<64xf32>)
      outs(%s_init0 : tensor<64xf32>) {
    ^bb0(%a: f32, %b: f32, %c: f32):
      %add = arith.addf %a, %b : f32
      linalg.yield %add : f32
    } -> tensor<64xf32>

    // Second generic: %arg2 is NOT pre-annotated.
    // Propagation should infer sharding for %arg2 and the output.
    %init1 = tensor.empty() : tensor<64xf32>
    // CHECK: shard.shard %arg2 to
    // CHECK-SAME: annotate_for_users : tensor<64xf32>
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

    // CHECK: shard.shard %{{.*}} to %{{.*}} : tensor<64xf32>
    // CHECK: return
    return %1 : tensor<64xf32>
  }
}
