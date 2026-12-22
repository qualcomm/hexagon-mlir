// RUN: linalg-hexagon-opt %s -pass-pipeline='builtin.module(func.func(hexagon-fusion))' | FileCheck %s --check-prefix=DEFAULT
// RUN: linalg-hexagon-opt %s -pass-pipeline='builtin.module(func.func(hexagon-fusion{feo=true}))' | FileCheck %s --check-prefix=FEO

#map2d = affine_map<(d0, d1) -> (d0, d1)>
#map1d = affine_map<(d0, d1) -> (d0)>
module {
  func.func @reduction_consumer(%lhs: tensor<4x8xf32>, %rhs: tensor<4x8xf32>) -> tensor<4xf32> {
    %empty2d = tensor.empty() : tensor<4x8xf32>
    %producer = linalg.generic {
        indexing_maps = [#map2d, #map2d, #map2d],
        iterator_types = ["parallel", "parallel"]}
        ins(%lhs, %rhs : tensor<4x8xf32>, tensor<4x8xf32>)
        outs(%empty2d : tensor<4x8xf32>) {
    ^bb0(%lhs_elem: f32, %rhs_elem: f32, %unused: f32):
      %sum = arith.addf %lhs_elem, %rhs_elem : f32
      linalg.yield %sum : f32
    } -> tensor<4x8xf32>

    %zero = arith.constant 0.0 : f32
    %empty1d = tensor.empty() : tensor<4xf32>
    %init = linalg.fill ins(%zero : f32) outs(%empty1d : tensor<4xf32>) -> tensor<4xf32>
    %result = linalg.generic {
        indexing_maps = [#map2d, #map1d],
        iterator_types = ["parallel", "reduction"]}
        ins(%producer : tensor<4x8xf32>)
        outs(%init : tensor<4xf32>) {
    ^bb0(%input: f32, %acc: f32):
      %sum = arith.addf %input, %acc : f32
      linalg.yield %sum : f32
    } -> tensor<4xf32>
    return %result : tensor<4xf32>
  }

  func.func @parallel_consumer(%lhs: tensor<4x8xf32>, %rhs: tensor<4x8xf32>, %extra: tensor<4x8xf32>) -> tensor<4x8xf32> {
    %empty = tensor.empty() : tensor<4x8xf32>
    %producer = linalg.generic {
        indexing_maps = [#map2d, #map2d, #map2d],
        iterator_types = ["parallel", "parallel"]}
        ins(%lhs, %rhs : tensor<4x8xf32>, tensor<4x8xf32>)
        outs(%empty : tensor<4x8xf32>) {
    ^bb0(%lhs_elem: f32, %rhs_elem: f32, %unused: f32):
      %sum = arith.addf %lhs_elem, %rhs_elem : f32
      linalg.yield %sum : f32
    } -> tensor<4x8xf32>

    %result = linalg.generic {
        indexing_maps = [#map2d, #map2d, #map2d],
        iterator_types = ["parallel", "parallel"]}
        ins(%producer, %extra : tensor<4x8xf32>, tensor<4x8xf32>)
        outs(%empty : tensor<4x8xf32>) {
    ^bb0(%input: f32, %extra_elem: f32, %unused: f32):
      %sum = arith.addf %input, %extra_elem : f32
      linalg.yield %sum : f32
    } -> tensor<4x8xf32>
    return %result : tensor<4x8xf32>
  }
}

// Default fusion can fuse into a reduction consumer.
// Only the fused consumer generic remains.
// DEFAULT-LABEL: func.func @reduction_consumer
// DEFAULT: linalg.generic
// DEFAULT-NOT: linalg.generic

// Default fusion also fuses into an all-parallel consumer.
// DEFAULT-LABEL: func.func @parallel_consumer
// DEFAULT: linalg.generic
// DEFAULT-NOT: linalg.generic

// With feo=true, keep the producer separate from the reduction consumer.
// Both generics must remain.
// FEO-LABEL: func.func @reduction_consumer
// FEO: linalg.generic
// FEO: linalg.generic
// FEO-NOT: linalg.generic

// With feo=true, fuse into the all-parallel consumer.
// Only the fused consumer generic remains.
// FEO-LABEL: func.func @parallel_consumer
// FEO: linalg.generic
// FEO-NOT: linalg.generic
