// RUN: linalg-hexagon-opt %s -split-input-file -hexagon-flatten-inner-loops | FileCheck %s
// RUN: linalg-hexagon-opt %s -split-input-file -form-virtual-threads="preferred-num-threads=4" -hexagon-flatten-inner-loops -hexagon-tiling -linalg-fold-unit-extent-dims -hexagon-vectorization | FileCheck %s --check-prefix=VECTOR

#map = affine_map<(d0, d1, d2) -> (d0, d1, d2)>

// Flatten 4x8 to 32 and keep the outer parallel dimension.
// CHECK-LABEL: func.func @flatten_trailing
// CHECK:         tensor.collapse_shape {{.*}} {{\[}}[0], [1, 2]] : tensor<4x4x8xf32> into tensor<4x32xf32>
// CHECK:         iterator_types = ["parallel", "parallel"]
// CHECK:         tensor.expand_shape {{.*}} : tensor<4x32xf32> into tensor<4x4x8xf32>
func.func @flatten_trailing(%a: tensor<4x4x8xf32>, %b: tensor<4x4x8xf32>) -> tensor<4x4x8xf32> {
  %0 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel", "parallel"]}
       ins(%a : tensor<4x4x8xf32>) outs(%b : tensor<4x4x8xf32>) {
  ^bb0(%x: f32, %out: f32):
    %1 = arith.addf %x, %out : f32
    linalg.yield %1 : f32
  } -> tensor<4x4x8xf32>
  return %0 : tensor<4x4x8xf32>
}

// -----

#map = affine_map<(d0, d1) -> (d0, d1)>

// Group two i8 rows per vector, retaining the outer loop and thread partitions.
// CHECK-LABEL: func.func @flatten_i8
// CHECK: %[[TWO:.*]] = arith.constant 2 : index
// CHECK: scf.for {{.*}} step %[[TWO]]
// CHECK: tensor.collapse_shape {{.*}} : tensor<2x64xi8> into tensor<128xi8>
// CHECK: arith.addi
// VECTOR-LABEL: func.func @flatten_i8
// VECTOR: scf.forall
// VECTOR: scf.for
// VECTOR: arith.addi {{.*}} : vector<128xi8>
// VECTOR: tensor.parallel_insert_slice
func.func @flatten_i8(%m: memref<1024x64xi8>) -> tensor<1024x64xi8> {
  %a = bufferization.to_tensor %m restrict : memref<1024x64xi8> to tensor<1024x64xi8>
  %one = arith.constant dense<1> : tensor<1024x64xi8>
  %b = tensor.empty() : tensor<1024x64xi8>
  %0 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]}
       ins(%a, %one : tensor<1024x64xi8>, tensor<1024x64xi8>) outs(%b : tensor<1024x64xi8>) {
  ^bb0(%x: i8, %increment: i8, %out: i8):
    %1 = arith.addi %x, %increment : i8
    linalg.yield %1 : i8
  } -> tensor<1024x64xi8>
  return %0 : tensor<1024x64xi8>
}

// -----

#map = affine_map<(d0, d1) -> (d0, d1)>

// The argument layout has gaps between rows: no flattening.
// CHECK-LABEL: func.func @no_flatten_strided_argument
// CHECK-NOT:     tensor.collapse_shape
// CHECK:         linalg.generic {{.*}} outs({{.*}} : tensor<64x8xf32>)
func.func @no_flatten_strided_argument(%a: tensor<64x8xf32> {bufferization.buffer_layout = strided<[16, 1]>}, %b: tensor<64x8xf32>) -> tensor<64x8xf32> {
  %0 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]}
       ins(%a : tensor<64x8xf32>) outs(%b : tensor<64x8xf32>) {
  ^bb0(%x: f32, %out: f32):
    %1 = arith.addf %x, %out : f32
    linalg.yield %1 : f32
  } -> tensor<64x8xf32>
  return %0 : tensor<64x8xf32>
}

// Inner stride 2: no flattening.
// CHECK-LABEL: func.func @no_flatten_inner_stride
// CHECK-NOT:     tensor.collapse_shape
// CHECK:         linalg.generic {{.*}} outs({{.*}} : tensor<64x8xf32>)
func.func @no_flatten_inner_stride(%m: memref<64x8xf32, strided<[16, 2]>>, %b: tensor<64x8xf32>) -> tensor<64x8xf32> {
  %a = bufferization.to_tensor %m restrict : memref<64x8xf32, strided<[16, 2]>> to tensor<64x8xf32>
  %0 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]}
       ins(%a : tensor<64x8xf32>) outs(%b : tensor<64x8xf32>) {
  ^bb0(%x: f32, %out: f32):
    %1 = arith.addf %x, %out : f32
    linalg.yield %1 : f32
  } -> tensor<64x8xf32>
  return %0 : tensor<64x8xf32>
}

// -----

#map = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#mapR = affine_map<(d0, d1, d2) -> (d1, d2)>

// Leave reduction loop nests unchanged, even with a contiguous parallel suffix.
// CHECK-LABEL: func.func @no_flatten_reduction
// CHECK-NOT: tensor.collapse_shape
// CHECK-NOT: scf.for
// CHECK: iterator_types = ["reduction", "parallel", "parallel"]
// CHECK: return
func.func @no_flatten_reduction(%a: tensor<4x4x8xf32>, %b: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %0 = linalg.generic {indexing_maps = [#map, #mapR], iterator_types = ["reduction", "parallel", "parallel"]}
       ins(%a : tensor<4x4x8xf32>) outs(%b : tensor<4x8xf32>) {
  ^bb0(%x: f32, %out: f32):
    %1 = arith.addf %x, %out : f32
    linalg.yield %1 : f32
  } -> tensor<4x8xf32>
  return %0 : tensor<4x8xf32>
}

// -----

#map = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#mapT = affine_map<(d0, d1, d2) -> (d1, d2, d0)>

// d2 is not the innermost dim of the input (strided access): no flattening.
// CHECK-LABEL: func.func @no_flatten_transposed
// CHECK-NOT:     tensor.collapse_shape
// CHECK:         linalg.generic {{.*}} outs({{.*}} : tensor<4x8x8xf32>)
func.func @no_flatten_transposed(%a: tensor<8x8x4xf32>, %b: tensor<4x8x8xf32>) -> tensor<4x8x8xf32> {
  %0 = linalg.generic {indexing_maps = [#mapT, #map], iterator_types = ["parallel", "parallel", "parallel"]}
       ins(%a : tensor<8x8x4xf32>) outs(%b : tensor<4x8x8xf32>) {
  ^bb0(%x: f32, %out: f32):
    %1 = arith.addf %x, %out : f32
    linalg.yield %1 : f32
  } -> tensor<4x8x8xf32>
  return %0 : tensor<4x8x8xf32>
}

// -----

#map = affine_map<(d0, d1) -> (d0, d1)>
#mapC = affine_map<(d0, d1) -> (0, d1)>

// A constant-index map is not a projected permutation: no flattening.
// CHECK-LABEL: func.func @no_flatten_constant_index
// CHECK-NOT:     tensor.collapse_shape
// CHECK:         linalg.generic {{.*}} outs({{.*}} : tensor<64x8xf32>)
func.func @no_flatten_constant_index(%a: tensor<1x8xf32>, %b: tensor<64x8xf32>) -> tensor<64x8xf32> {
  %0 = linalg.generic {indexing_maps = [#mapC, #map], iterator_types = ["parallel", "parallel"]}
       ins(%a : tensor<1x8xf32>) outs(%b : tensor<64x8xf32>) {
  ^bb0(%x: f32, %out: f32):
    %1 = arith.addf %x, %out : f32
    linalg.yield %1 : f32
  } -> tensor<64x8xf32>
  return %0 : tensor<64x8xf32>
}

// -----

// Cutting columns leaves gaps between rows, so the slice cannot be flattened.
// CHECK-LABEL: func.func @no_flatten_column_slice
// CHECK-NOT: tensor.collapse_shape
// CHECK: linalg.copy
// CHECK: return
func.func @no_flatten_column_slice(%a: tensor<64x16xf32>, %b: tensor<64x8xf32>) -> tensor<64x8xf32> {
  %slice = tensor.extract_slice %a[0, 0] [64, 8] [1, 1] : tensor<64x16xf32> to tensor<64x8xf32>
  %result = linalg.copy ins(%slice : tensor<64x8xf32>) outs(%b : tensor<64x8xf32>) -> tensor<64x8xf32>
  return %result : tensor<64x8xf32>
}
