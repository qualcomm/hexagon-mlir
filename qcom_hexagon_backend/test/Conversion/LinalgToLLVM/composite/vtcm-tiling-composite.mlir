// RUN: linalg-hexagon-opt %s -pass-pipeline='builtin.module(func.func(vtcm-tiling-composite{vtcm-budget=262144}))' --split-input-file | FileCheck %s

// Small softmax: footprint = 2 * 32 * 128 * 4 = 32768 < 262144 budget.
// Operands promoted to VTCM without tiling, result copied back to DDR.

// CHECK-LABEL: func.func @softmax_fits_vtcm
// CHECK-NOT:   scf.for
// CHECK:       bufferization.alloc_tensor() {memory_space = 1 : i64} : tensor<32x128xf32>
// CHECK:       bufferization.alloc_tensor() copy(%{{.*}}) {memory_space = 1 : i64} : tensor<32x128xf32>
// CHECK:       composite.softmax axis = 1
// CHECK-SAME:    tensor<32x128xf32>
// CHECK:       bufferization.alloc_tensor() copy(%{{.*}}) {memory_space = 0 : i64} : tensor<32x128xf32>
func.func @softmax_fits_vtcm(%arg0: tensor<32x128xf32>,
                               %arg1: tensor<32x128xf32>) -> tensor<32x128xf32> {
  %0 = composite.softmax axis = 1 %arg0, %arg1
       : tensor<32x128xf32>, tensor<32x128xf32> -> tensor<32x128xf32>
  return %0 : tensor<32x128xf32>
}

// -----

// Large softmax: footprint = 2 * 256 * 512 * 4 = 1048576 > 262144 budget.
// Tiled along parallel dim 0 to 64 (footprint = 2 * 64 * 512 * 4 = 262144).
// Loop annotated with tiled_generic + all_parallel for double buffering.

// CHECK-LABEL: func.func @softmax_needs_tiling
// CHECK:       scf.for
// CHECK:         tensor.extract_slice
// CHECK:         bufferization.alloc_tensor() copy(%{{.*}}) {memory_space = 1 : i64}
// CHECK:         tensor.extract_slice
// CHECK:         bufferization.alloc_tensor({{.*}}) {memory_space = 1 : i64}
// CHECK:         composite.softmax axis = 1
// CHECK:         tensor.insert_slice
// CHECK:       } {all_parallel, tiled_generic}
func.func @softmax_needs_tiling(%arg0: tensor<256x512xf32>,
                                 %arg1: tensor<256x512xf32>) -> tensor<256x512xf32> {
  %0 = composite.softmax axis = 1 %arg0, %arg1
       : tensor<256x512xf32>, tensor<256x512xf32> -> tensor<256x512xf32>
  return %0 : tensor<256x512xf32>
}

// -----

// rms_norm with three operands: input, weights, and init.
// Footprint = 3 * 128 * 256 * 4 = 393216 > 262144 budget.
// Tiles dim 0 to 64 (footprint = 3 * 64 * 256 * 4 = 196608 <= 262144).
// All inputs (input + weights) get copyToVTCM; init gets allocOnVTCM.

// CHECK-LABEL: func.func @rms_norm_tiled
// CHECK:       scf.for
// CHECK:         tensor.extract_slice
// CHECK:         bufferization.alloc_tensor() copy(%{{.*}}) {memory_space = 1 : i64}
// CHECK:         tensor.extract_slice
// CHECK:         bufferization.alloc_tensor() copy(%{{.*}}) {memory_space = 1 : i64}
// CHECK:         tensor.extract_slice
// CHECK:         bufferization.alloc_tensor({{.*}}) {memory_space = 1 : i64}
// CHECK:         composite.rms_norm axis = 1
// CHECK:         tensor.insert_slice
// CHECK:       } {all_parallel, tiled_generic}
func.func @rms_norm_tiled(%input: tensor<128x256xf32>,
                           %weights: tensor<128x256xf32>,
                           %init: tensor<128x256xf32>) -> tensor<128x256xf32> {
  %0 = composite.rms_norm axis = 1 eps = 1.0e-5 norm_size = 2.560000e+02
       %input, %weights, %init
       : tensor<128x256xf32>, tensor<128x256xf32>, tensor<128x256xf32>
       -> tensor<128x256xf32>
  return %0 : tensor<128x256xf32>
}

// -----

// 1D tensor has only the reduction axis — no parallel dim to tile.
// Falls through to the "fits in VTCM" case (footprint = 2 * 256 * 4 = 2048).

// CHECK-LABEL: func.func @softmax_1d_no_tiling
// CHECK-NOT:   scf.for
// CHECK:       bufferization.alloc_tensor() {memory_space = 1 : i64} : tensor<256xf32>
// CHECK:       bufferization.alloc_tensor() copy(%{{.*}}) {memory_space = 1 : i64} : tensor<256xf32>
// CHECK:       composite.softmax axis = 0
// CHECK:       bufferization.alloc_tensor() copy(%{{.*}}) {memory_space = 0 : i64} : tensor<256xf32>
func.func @softmax_1d_no_tiling(%arg0: tensor<256xf32>,
                                 %arg1: tensor<256xf32>) -> tensor<256xf32> {
  %0 = composite.softmax axis = 0 %arg0, %arg1
       : tensor<256xf32>, tensor<256xf32> -> tensor<256xf32>
  return %0 : tensor<256xf32>
}
