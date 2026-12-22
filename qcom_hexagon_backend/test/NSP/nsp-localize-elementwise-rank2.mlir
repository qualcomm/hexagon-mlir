// RUN: linalg-hexagon-opt %s -nsp-shard-planner -nsp-localize | FileCheck %s

// This test validates the rank-2 identity-map elementwise localization path.
// Input:
//   A global tensor-level elementwise add:
//     C[i, j] = A[i, j] + B[i, j]
//   with a final tensor-to-memref sink:
//     bufferization.materialize_in_destination %C in %out
// Expected NSP localization behavior:
//   - the planner creates shard annotations for a 1-D @nsp grid;
//   - NSPLocalize slices the rank-2 input tensors along dimension 0;
//   - the global tensor<2048x512xf32> computation becomes a local
//     tensor<128x512xf32> computation, because 2048 / 16 = 128;
//   - the final destination write is represented by nsp.materialize_tile;

#map = affine_map<(d0, d1) -> (d0, d1)>
module {
  func.func @vadd_rank2(%arg0: tensor<2048x512xf32>, %arg1: tensor<2048x512xf32>, %arg2: memref<2048x512xf32>) {
    %0 = tensor.empty() : tensor<2048x512xf32>
    %1 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%arg0, %arg1 : tensor<2048x512xf32>, tensor<2048x512xf32>) outs(%0 : tensor<2048x512xf32>) {
    ^bb0(%in: f32, %in_0: f32, %out: f32):
      %2 = arith.addf %in, %in_0 : f32
      linalg.yield %2 : f32
    } -> tensor<2048x512xf32>
    bufferization.materialize_in_destination %1 in restrict writable %arg2 : (tensor<2048x512xf32>, memref<2048x512xf32>) -> ()
    return
  }
}

// CHECK: shard.grid @nsp
// CHECK-SAME: shape = 16x4

// CHECK-LABEL: func.func @vadd_rank2

// The two global rank-2 tensor inputs are converted into shard-local slices.
// CHECK-DAG: %[[A_TILE:.*]] = shard.all_slice %{{.*}}
// CHECK-DAG: %[[B_TILE:.*]] = shard.all_slice %{{.*}}

// The localized output init must be a rank-2 tile:
//   tensor<2048x512xf32> -> tensor<32x512xf32>
// CHECK: %[[LOCAL_INIT:.*]] = tensor.empty() : tensor<32x512xf32>

// The global linalg.generic is replaced by a shard-local linalg.generic that
// consumes the local slices.
// CHECK: %[[LOCAL_RESULT:.*]] = linalg.generic
// CHECK: ins(%[[A_TILE]], %[[B_TILE]]
// CHECK: outs(%[[LOCAL_INIT]]
// CHECK: arith.addf
// CHECK: linalg.yield
// CHECK: -> tensor<32x512xf32>

// Localization must hand the local tile to NSPMaterializePass through nsp.materialize_tile
// CHECK: nsp.materialize_tile %[[LOCAL_RESULT]] : tensor<32x512xf32> into %{{.*}} : memref<2048x512xf32>
// CHECK-SAME: grid @nsp
// CHECK-SAME: split_axis = 0
// CHECK-SAME: tile_shape = [32, 512]

// CHECK-NOT: bufferization.materialize_in_destination

// CHECK: return

