// RUN: linalg-hexagon-opt -split-input-file %s \
// RUN:   -pass-pipeline='builtin.module(func.func(vtcm-tiling),canonicalize)' \
// RUN: | FileCheck %s --check-prefix=DEFAULT
// RUN: linalg-hexagon-opt -split-input-file %s \
// RUN:   -pass-pipeline='builtin.module(func.func(vtcm-tiling{tile-size-override=16,16}),canonicalize)' \
// RUN: | FileCheck %s --check-prefix=OVERRIDE

#map = affine_map<(d0, d1) -> (d0, d1)>

module {
  func.func @terminal_elementwise_skips_vtcm(%x: memref<16x16xf32>,
                                             %y: memref<16x16xf32>,
                                             %z: memref<16x16xf32>) {
    %tx = bufferization.to_tensor %x restrict writable
        : memref<16x16xf32> to tensor<16x16xf32>
    %ty = bufferization.to_tensor %y restrict writable
        : memref<16x16xf32> to tensor<16x16xf32>
    %tz = bufferization.to_tensor %z restrict writable
        : memref<16x16xf32> to tensor<16x16xf32>

    %res = linalg.generic {
        indexing_maps = [#map, #map, #map],
        iterator_types = ["parallel", "parallel"]}
        ins(%tx, %ty : tensor<16x16xf32>, tensor<16x16xf32>)
        outs(%tz : tensor<16x16xf32>) {
    ^bb0(%lhs: f32, %rhs: f32, %out: f32):
      %sum = arith.addf %lhs, %rhs : f32
      linalg.yield %sum : f32
    } -> tensor<16x16xf32>

    bufferization.materialize_in_destination %res in writable %z
        : (tensor<16x16xf32>, memref<16x16xf32>) -> ()
    return
  }
}

// DEFAULT-LABEL: func.func @terminal_elementwise_skips_vtcm
// DEFAULT-NOT: bufferization.alloc_tensor
// DEFAULT: linalg.generic
// DEFAULT: bufferization.materialize_in_destination
// DEFAULT-NOT: bufferization.alloc_tensor
// DEFAULT: return

// OVERRIDE-LABEL: func.func @terminal_elementwise_skips_vtcm
// OVERRIDE: bufferization.alloc_tensor() copy(
// OVERRIDE-SAME: {memory_space = 1 : i64} : tensor<16x16xf32>
// OVERRIDE: linalg.generic

// -----

#map = affine_map<(d0, d1) -> (d0, d1)>

module {
  func.func @elementwise_producer_still_stages(%x: memref<16x16xf32>,
                                               %y: memref<16x16xf32>,
                                               %z: memref<16x16xf32>) {
    %tx = bufferization.to_tensor %x restrict writable
        : memref<16x16xf32> to tensor<16x16xf32>
    %ty = bufferization.to_tensor %y restrict writable
        : memref<16x16xf32> to tensor<16x16xf32>
    %tz = bufferization.to_tensor %z restrict writable
        : memref<16x16xf32> to tensor<16x16xf32>
    %empty = tensor.empty() : tensor<16x16xf32>

    %tmp = linalg.generic {
        indexing_maps = [#map, #map, #map],
        iterator_types = ["parallel", "parallel"]}
        ins(%tx, %ty : tensor<16x16xf32>, tensor<16x16xf32>)
        outs(%empty : tensor<16x16xf32>) {
    ^bb0(%lhs: f32, %rhs: f32, %out: f32):
      %sum = arith.addf %lhs, %rhs : f32
      linalg.yield %sum : f32
    } -> tensor<16x16xf32>

    %res = linalg.generic {
        indexing_maps = [#map, #map],
        iterator_types = ["parallel", "parallel"]}
        ins(%tmp : tensor<16x16xf32>)
        outs(%tz : tensor<16x16xf32>) {
    ^bb0(%in: f32, %out: f32):
      %sum = arith.addf %in, %out : f32
      linalg.yield %sum : f32
    } -> tensor<16x16xf32>

    bufferization.materialize_in_destination %res in writable %z
        : (tensor<16x16xf32>, memref<16x16xf32>) -> ()
    return
  }
}

// DEFAULT-LABEL: func.func @elementwise_producer_still_stages
// DEFAULT: bufferization.alloc_tensor() copy(
// DEFAULT-SAME: {memory_space = 1 : i64} : tensor<16x16xf32>
// DEFAULT: linalg.generic

// OVERRIDE-LABEL: func.func @elementwise_producer_still_stages
// OVERRIDE: bufferization.alloc_tensor() copy(
// OVERRIDE-SAME: {memory_space = 1 : i64} : tensor<16x16xf32>
// OVERRIDE: linalg.generic
