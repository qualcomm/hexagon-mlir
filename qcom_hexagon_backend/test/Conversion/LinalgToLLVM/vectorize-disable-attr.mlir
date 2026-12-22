// RUN: linalg-hexagon-opt -split-input-file %s -hexagon-vectorization | FileCheck %s

#map = affine_map<(d0) -> (d0)>

// An op carrying hexagon.disable_vectorization must be left untouched.

// CHECK-LABEL: func.func @skipped_by_attr
// CHECK-NOT:     vector.transfer_read
// CHECK:         linalg.generic
func.func @skipped_by_attr(%a: tensor<32xf32>, %b: tensor<32xf32>) -> tensor<32xf32> {
  %result = linalg.generic {
      hexagon.disable_vectorization,
      indexing_maps = [#map, #map], iterator_types = ["parallel"]}
      ins(%a : tensor<32xf32>) outs(%b : tensor<32xf32>) {
    ^bb0(%in: f32, %out: f32):
      %r = arith.addf %in, %in : f32
      linalg.yield %r : f32
  } -> tensor<32xf32>
  return %result : tensor<32xf32>
}

// -----

#map = affine_map<(d0) -> (d0)>

// The same op without the attribute still vectorizes.

// CHECK-LABEL: func.func @vectorized_without_attr
// CHECK:         vector.transfer_read {{.*}} : tensor<32xf32>, vector<32xf32>
func.func @vectorized_without_attr(%a: tensor<32xf32>, %b: tensor<32xf32>) -> tensor<32xf32> {
  %result = linalg.generic {
      indexing_maps = [#map, #map], iterator_types = ["parallel"]}
      ins(%a : tensor<32xf32>) outs(%b : tensor<32xf32>) {
    ^bb0(%in: f32, %out: f32):
      %r = arith.addf %in, %in : f32
      linalg.yield %r : f32
  } -> tensor<32xf32>
  return %result : tensor<32xf32>
}
