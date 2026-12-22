// RUN: linalg-hexagon-opt %s --nsp-shard-planner -split-input-file | FileCheck %s

// CHECK: shard.grid @nsp(shape = 16x4)

// CHECK-LABEL: func.func @elementwise_2d
// CHECK: %[[S:.*]] = shard.sharding @nsp split_axes = {{\[}}[0, 1], []] : !shard.sharding
// CHECK: shard.shard %arg0 to %[[S]] annotate_for_users : tensor<128x64xf32>
// CHECK: shard.shard %arg1 to %[[S]] annotate_for_users : tensor<128x64xf32>
// CHECK: linalg.generic
func.func @elementwise_2d(%arg0: tensor<128x64xf32>, %arg1: tensor<128x64xf32>) -> tensor<128x64xf32> {
  %init = tensor.empty() : tensor<128x64xf32>
  %0 = linalg.generic {
    indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                     affine_map<(d0, d1) -> (d0, d1)>,
                     affine_map<(d0, d1) -> (d0, d1)>],
    iterator_types = ["parallel", "parallel"]
  } ins(%arg0, %arg1 : tensor<128x64xf32>, tensor<128x64xf32>)
    outs(%init : tensor<128x64xf32>) {
  ^bb0(%a: f32, %b: f32, %c: f32):
    %add = arith.addf %a, %b : f32
    linalg.yield %add : f32
  } -> tensor<128x64xf32>
  return %0 : tensor<128x64xf32>
}

// -----

// CHECK: shard.grid @nsp(shape = 16x4)

// CHECK-LABEL: func.func @elementwise_1d
// CHECK: %[[S:.*]] = shard.sharding @nsp split_axes = {{\[}}[0, 1]] : !shard.sharding
// CHECK: shard.shard %arg0 to %[[S]] annotate_for_users : tensor<256xf32>
// CHECK: shard.shard %arg1 to %[[S]] annotate_for_users : tensor<256xf32>
func.func @elementwise_1d(%arg0: tensor<256xf32>, %arg1: tensor<256xf32>) -> tensor<256xf32> {
  %init = tensor.empty() : tensor<256xf32>
  %0 = linalg.generic {
    indexing_maps = [affine_map<(d0) -> (d0)>,
                     affine_map<(d0) -> (d0)>,
                     affine_map<(d0) -> (d0)>],
    iterator_types = ["parallel"]
  } ins(%arg0, %arg1 : tensor<256xf32>, tensor<256xf32>)
    outs(%init : tensor<256xf32>) {
  ^bb0(%a: f32, %b: f32, %c: f32):
    %add = arith.addf %a, %b : f32
    linalg.yield %add : f32
  } -> tensor<256xf32>
  return %0 : tensor<256xf32>
}

// -----

// Matmul: reduction dim should not be sharded without collectives.
// The planner should shard along a parallel dim (d0 or d1).

// CHECK: shard.grid @nsp(shape = 16x4)

// CHECK-LABEL: func.func @matmul
// CHECK: %[[S:.*]] = shard.sharding @nsp split_axes = {{\[}}[0], [1]]
// CHECK: shard.shard
// CHECK: linalg.generic
func.func @matmul(%arg0: tensor<512x64xf32>, %arg1: tensor<64x128xf32>) -> tensor<512x128xf32> {
  %init = tensor.empty() : tensor<512x128xf32>
  %0 = linalg.generic {
    indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>,
                     affine_map<(d0, d1, d2) -> (d2, d1)>,
                     affine_map<(d0, d1, d2) -> (d0, d1)>],
    iterator_types = ["parallel", "parallel", "reduction"]
  } ins(%arg0, %arg1 : tensor<512x64xf32>, tensor<64x128xf32>)
    outs(%init : tensor<512x128xf32>) {
  ^bb0(%a: f32, %b: f32, %c: f32):
    %mul = arith.mulf %a, %b : f32
    %add = arith.addf %c, %mul : f32
    linalg.yield %add : f32
  } -> tensor<512x128xf32>
  return %0 : tensor<512x128xf32>
}
