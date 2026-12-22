// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause
// RUN: linalg-hexagon-opt %s --split-input-file --pass-pipeline='builtin.module(func.func(vtcm-tiling{tile-size-override=4,4,64},canonicalize))' | FileCheck %s
// RUN: linalg-hexagon-opt %s --split-input-file --pass-pipeline='builtin.module(func.func(vtcm-tiling{tile-size-override=4,4,64},canonicalize),one-shot-bufferize{bufferize-function-boundaries allow-return-allocs-from-loops function-boundary-type-conversion=identity-layout-map})' -o /dev/null

// Copy valid 1-D elements into VTCM tiles and reuse each tile across four rows.
// CHECK-LABEL: func.func @input_1d(
// CHECK-NOT: memref.alloc() : memref<128xf32>
// CHECK: scf.for
// CHECK: memref.alloc() : memref<64xf32, 1>
// CHECK: linalg.fill
// CHECK: memref.copy
// CHECK: to memref<?xf32, {{.*}}1>
// CHECK: } else {
// CHECK: memref.copy {{.*}} to memref<64xf32, 1>
// CHECK: linalg.generic
// CHECK: return
func.func @input_1d(%src: memref<128xf32>, %valid: index) -> tensor<4x128xf32> {
  %padding = arith.constant -3.0 : f32
  %stage = memref.alloc() : memref<128xf32>
  %capacity = arith.constant 128 : index
  %partial = arith.cmpi slt, %valid, %capacity : index
  scf.if %partial {
    linalg.fill ins(%padding : f32) outs(%stage : memref<128xf32>)
  }
  %src_view = memref.subview %src[0] [%valid] [1] : memref<128xf32> to memref<?xf32, strided<[1]>>
  %dst_view = memref.subview %stage[0] [%valid] [1] : memref<128xf32> to memref<?xf32, strided<[1]>>
  memref.copy %src_view, %dst_view : memref<?xf32, strided<[1]>> to memref<?xf32, strided<[1]>>
  %input = bufferization.to_tensor %stage restrict writable : memref<128xf32> to tensor<128xf32>

  %empty = tensor.empty() : tensor<4x128xf32>
  %result = linalg.generic {
    indexing_maps = [affine_map<(i, j) -> (j)>, affine_map<(i, j) -> (i, j)>],
    iterator_types = ["parallel", "parallel"]
  } ins(%input : tensor<128xf32>) outs(%empty : tensor<4x128xf32>) {
  ^bb0(%x: f32, %unused: f32):
    %y = arith.negf %x : f32
    linalg.yield %y : f32
  } -> tensor<4x128xf32>
  return %result : tensor<4x128xf32>
}

// -----
// Keep staging when a later write may change the source before tile reads.
// CHECK-LABEL: func.func @source_mutation(
// CHECK: %[[STAGE:.*]] = memref.alloc() : memref<128xf32>
// CHECK: memref.copy
// CHECK: bufferization.to_tensor %[[STAGE]]
// CHECK: memref.store
// CHECK: scf.for
// CHECK: bufferization.alloc_tensor() copy(
// CHECK: return
func.func @source_mutation(%src: memref<128xf32>, %alias: memref<128xf32>) -> tensor<128xf32> {
  %c0 = arith.constant 0 : index
  %zero = arith.constant 0.0 : f32
  %stage = memref.alloc() : memref<128xf32>
  memref.copy %src, %stage : memref<128xf32> to memref<128xf32>
  %input = bufferization.to_tensor %stage restrict writable : memref<128xf32> to tensor<128xf32>
  memref.store %zero, %alias[%c0] : memref<128xf32>
  %empty = tensor.empty() : tensor<128xf32>
  %result = linalg.generic {
    indexing_maps = [affine_map<(i) -> (i)>, affine_map<(i) -> (i)>],
    iterator_types = ["parallel"]
  } ins(%input : tensor<128xf32>) outs(%empty : tensor<128xf32>) {
  ^bb0(%x: f32, %unused: f32):
    %y = arith.negf %x : f32
    linalg.yield %y : f32
  } -> tensor<128xf32>
  return %result : tensor<128xf32>
}

// -----
// Copy the valid 2-D rectangle directly into VTCM tiles and pad the rest.
// The source may have gaps between rows.
// CHECK-LABEL: func.func @input_2d(
// CHECK-NOT: memref.alloc() : memref<8x64xf32>
// CHECK: scf.for
// CHECK: memref.alloc() : memref<4x64xf32, 1>
// CHECK: linalg.fill
// CHECK: memref.copy
// CHECK: to memref<?x?xf32, {{.*}}1>
// CHECK: } else {
// CHECK: memref.copy {{.*}} to memref<4x64xf32, 1>
// CHECK: linalg.generic
// CHECK: return
func.func @input_2d(%src: memref<8x64xf32, strided<[?, 1], offset: ?>>,
                    %rows: index, %cols: index) -> tensor<8x64xf32> {
  %padding = arith.constant -3.0 : f32
  %stage = memref.alloc() : memref<8x64xf32>
  %c8 = arith.constant 8 : index
  %c64 = arith.constant 64 : index
  %short_rows = arith.cmpi slt, %rows, %c8 : index
  %short_cols = arith.cmpi slt, %cols, %c64 : index
  %partial = arith.ori %short_rows, %short_cols : i1
  scf.if %partial {
    linalg.fill ins(%padding : f32) outs(%stage : memref<8x64xf32>)
  }
  %src_view = memref.subview %src[0, 0] [%rows, %cols] [1, 1] : memref<8x64xf32, strided<[?, 1], offset: ?>> to memref<?x?xf32, strided<[?, 1], offset: ?>>
  %dst_view = memref.subview %stage[0, 0] [%rows, %cols] [1, 1] : memref<8x64xf32> to memref<?x?xf32, strided<[64, 1]>>
  memref.copy %src_view, %dst_view : memref<?x?xf32, strided<[?, 1], offset: ?>> to memref<?x?xf32, strided<[64, 1]>>
  %input = bufferization.to_tensor %stage restrict writable : memref<8x64xf32> to tensor<8x64xf32>
  %empty = tensor.empty() : tensor<8x64xf32>
  %result = linalg.generic {
    indexing_maps = [affine_map<(i, j) -> (i, j)>, affine_map<(i, j) -> (i, j)>],
    iterator_types = ["parallel", "parallel"]
  } ins(%input : tensor<8x64xf32>) outs(%empty : tensor<8x64xf32>) {
  ^bb0(%x: f32, %unused: f32):
    %y = arith.negf %x : f32
    linalg.yield %y : f32
  } -> tensor<8x64xf32>
  return %result : tensor<8x64xf32>
}

// -----
// Copy and pad the reused input once, before the runtime loop.
// CHECK-LABEL: func.func @reuse_input(
// CHECK-SAME: %[[ITERS:[^: ]+]]: index)
// CHECK-NOT: memref.alloc() : memref<4x64xf32>
// CHECK: %[[TILE:.*]] = memref.alloc() : memref<4x64xf32, 1>
// CHECK: linalg.fill
// CHECK: memref.copy
// CHECK: bufferization.to_tensor %[[TILE]]
// CHECK: scf.for {{.*}} to %[[ITERS]]
// CHECK-NOT: memref.copy
// CHECK-NOT: linalg.fill
// CHECK: scf.yield
// CHECK: return
func.func @reuse_input(%src: memref<4x64xf32, strided<[512, 8]>>,
                      %iterations: index) -> tensor<4x64xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %zero = arith.constant 0.0 : f32
  %stage = memref.alloc() : memref<4x64xf32>
  linalg.fill ins(%zero : f32) outs(%stage : memref<4x64xf32>)
  %src_view = memref.subview %src[0, 0] [3, 63] [1, 1] : memref<4x64xf32, strided<[512, 8]>> to memref<3x63xf32, strided<[512, 8]>>
  %dst_view = memref.subview %stage[0, 0] [3, 63] [1, 1] : memref<4x64xf32> to memref<3x63xf32, strided<[64, 1]>>
  memref.copy %src_view, %dst_view : memref<3x63xf32, strided<[512, 8]>> to memref<3x63xf32, strided<[64, 1]>>
  %input = bufferization.to_tensor %stage restrict writable : memref<4x64xf32> to tensor<4x64xf32>
  %empty = tensor.empty() : tensor<4x64xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<4x64xf32>) -> tensor<4x64xf32>
  %result = scf.for %i = %c0 to %iterations step %c1 iter_args(%acc = %init) -> tensor<4x64xf32> {
    %sum = linalg.generic {
      indexing_maps = [affine_map<(i, j) -> (i, j)>, affine_map<(i, j) -> (i, j)>, affine_map<(i, j) -> (i, j)>],
      iterator_types = ["parallel", "parallel"]
    } ins(%input, %acc : tensor<4x64xf32>, tensor<4x64xf32>) outs(%empty : tensor<4x64xf32>) {
    ^bb0(%x: f32, %prev: f32, %unused: f32):
      %next = arith.addf %x, %prev : f32
      linalg.yield %next : f32
    } -> tensor<4x64xf32>
    scf.yield %sum : tensor<4x64xf32>
  }
  return %result : tensor<4x64xf32>
}

// -----
// Keep the packed DDR input when each runtime iteration visits its tiles again.
// CHECK-LABEL: func.func @reuse_tiled_input(
// CHECK-SAME: %[[ITERS:[^: ]+]]: index)
// CHECK: %[[STAGE:.*]] = memref.alloc() : memref<8x64xf32>
// CHECK: memref.copy {{.*}}, %[[STAGE]]
// CHECK: bufferization.to_tensor %[[STAGE]]
// CHECK: scf.for {{.*}} to %[[ITERS]]
// CHECK: tensor.extract_slice
// CHECK: bufferization.alloc_tensor() copy(
// CHECK: linalg.generic
// CHECK: return
func.func @reuse_tiled_input(%src: memref<8x64xf32, strided<[512, 8]>>,
                            %iterations: index) -> tensor<8x64xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %zero = arith.constant 0.0 : f32
  %stage = memref.alloc() : memref<8x64xf32>
  memref.copy %src, %stage : memref<8x64xf32, strided<[512, 8]>> to memref<8x64xf32>
  %input = bufferization.to_tensor %stage restrict writable : memref<8x64xf32> to tensor<8x64xf32>
  %empty = tensor.empty() : tensor<8x64xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<8x64xf32>) -> tensor<8x64xf32>
  %result = scf.for %i = %c0 to %iterations step %c1 iter_args(%acc = %init) -> tensor<8x64xf32> {
    %sum = linalg.generic {
      indexing_maps = [affine_map<(i, j) -> (i, j)>, affine_map<(i, j) -> (i, j)>, affine_map<(i, j) -> (i, j)>],
      iterator_types = ["parallel", "parallel"]
    } ins(%input, %acc : tensor<8x64xf32>, tensor<8x64xf32>) outs(%empty : tensor<8x64xf32>) {
    ^bb0(%x: f32, %prev: f32, %unused: f32):
      %next = arith.addf %x, %prev : f32
      linalg.yield %next : f32
    } -> tensor<8x64xf32>
    scf.yield %sum : tensor<8x64xf32>
  }
  return %result : tensor<8x64xf32>
}

// -----
// Pack a shared input once instead of gathering it separately for each consumer.
// CHECK-LABEL: func.func @shared_input(
// CHECK: %[[STAGE:.*]] = memref.alloc() : memref<4x64xf32>
// CHECK: memref.copy {{.*}}, %[[STAGE]]
// CHECK: %[[INPUT:.*]] = bufferization.to_tensor %[[STAGE]]
// CHECK: bufferization.alloc_tensor() copy(%[[INPUT]])
// CHECK: bufferization.alloc_tensor() copy(%[[INPUT]])
// CHECK: return
func.func @shared_input(%src: memref<4x64xf32, strided<[512, 8]>>) -> (tensor<4x64xf32>, tensor<4x64xf32>) {
  %stage = memref.alloc() : memref<4x64xf32>
  memref.copy %src, %stage : memref<4x64xf32, strided<[512, 8]>> to memref<4x64xf32>
  %input = bufferization.to_tensor %stage restrict writable : memref<4x64xf32> to tensor<4x64xf32>
  %empty = tensor.empty() : tensor<4x64xf32>
  %neg = linalg.generic {
    indexing_maps = [affine_map<(i, j) -> (i, j)>, affine_map<(i, j) -> (i, j)>],
    iterator_types = ["parallel", "parallel"]
  } ins(%input : tensor<4x64xf32>) outs(%empty : tensor<4x64xf32>) {
  ^bb0(%x: f32, %unused: f32):
    %y = arith.negf %x : f32
    linalg.yield %y : f32
  } -> tensor<4x64xf32>
  %square = linalg.generic {
    indexing_maps = [affine_map<(i, j) -> (i, j)>, affine_map<(i, j) -> (i, j)>],
    iterator_types = ["parallel", "parallel"]
  } ins(%input : tensor<4x64xf32>) outs(%empty : tensor<4x64xf32>) {
  ^bb0(%x: f32, %unused: f32):
    %y = arith.mulf %x, %x : f32
    linalg.yield %y : f32
  } -> tensor<4x64xf32>
  return %neg, %square : tensor<4x64xf32>, tensor<4x64xf32>
}

// -----
// Keep staging when broadcasted input tiles are reread for each output group.
// CHECK-LABEL: func.func @broadcast_tiles(
// CHECK: %[[STAGE:.*]] = memref.alloc() : memref<4x128xf32>
// CHECK: memref.copy {{.*}}, %[[STAGE]]
// CHECK: bufferization.to_tensor %[[STAGE]]
// CHECK: scf.for
// CHECK: tensor.extract_slice
// CHECK: bufferization.alloc_tensor() copy(
// CHECK: linalg.generic
// CHECK: return
func.func @broadcast_tiles(%src: memref<4x128xf32, strided<[1024, 8]>>) -> tensor<8x4x128xf32> {
  %stage = memref.alloc() : memref<4x128xf32>
  memref.copy %src, %stage : memref<4x128xf32, strided<[1024, 8]>> to memref<4x128xf32>
  %input = bufferization.to_tensor %stage restrict writable : memref<4x128xf32> to tensor<4x128xf32>
  %empty = tensor.empty() : tensor<8x4x128xf32>
  %result = linalg.generic {
    indexing_maps = [affine_map<(g, i, j) -> (i, j)>, affine_map<(g, i, j) -> (g, i, j)>],
    iterator_types = ["parallel", "parallel", "parallel"]
  } ins(%input : tensor<4x128xf32>) outs(%empty : tensor<8x4x128xf32>) {
  ^bb0(%x: f32, %unused: f32):
    %y = arith.negf %x : f32
    linalg.yield %y : f32
  } -> tensor<8x4x128xf32>
  return %result : tensor<8x4x128xf32>
}

// -----
// An entirely masked input only fills VTCM; it never reads the source.
// CHECK-LABEL: func.func @empty_input(
// CHECK: %[[PAD:.*]] = arith.constant -3.000000e+00 : f32
// CHECK-NOT: memref.alloc() : memref<64xf32>
// CHECK: memref.alloc() : memref<64xf32, 1>
// CHECK-NOT: memref.copy
// CHECK: linalg.yield %[[PAD]]
// CHECK-NOT: memref.copy
// CHECK: return
func.func @empty_input(%src: memref<0xf32>) -> tensor<64xf32> {
  %padding = arith.constant -3.0 : f32
  %stage = memref.alloc() : memref<64xf32>
  linalg.fill ins(%padding : f32) outs(%stage : memref<64xf32>)
  %valid = memref.subview %stage[0] [0] [1] : memref<64xf32> to memref<0xf32, strided<[1]>>
  memref.copy %src, %valid : memref<0xf32> to memref<0xf32, strided<[1]>>
  %input = bufferization.to_tensor %stage restrict writable : memref<64xf32> to tensor<64xf32>
  %empty = tensor.empty() : tensor<64xf32>
  %result = linalg.generic {
    indexing_maps = [affine_map<(i) -> (i)>, affine_map<(i) -> (i)>],
    iterator_types = ["parallel"]
  } ins(%input : tensor<64xf32>) outs(%empty : tensor<64xf32>) {
  ^bb0(%x: f32, %unused: f32):
    %y = arith.negf %x : f32
    linalg.yield %y : f32
  } -> tensor<64xf32>
  return %result : tensor<64xf32>
}

// -----
// A fresh masked load inside each runtime iteration can still bypass staging.
// CHECK-LABEL: func.func @input_loaded_in_loop(
// CHECK: scf.for
// CHECK-NOT: memref.alloc() : memref<8x64xf32>
// CHECK: scf.for
// CHECK: memref.alloc() : memref<4x64xf32, 1>
// CHECK: linalg.fill
// CHECK: memref.copy
// CHECK: linalg.generic
// CHECK: return
func.func @input_loaded_in_loop(%src: memref<?x8x64xf32>, %iterations: index,
                                %rows: index, %cols: index) -> tensor<8x64xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<8x64xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<8x64xf32>) -> tensor<8x64xf32>
  %result = scf.for %i = %c0 to %iterations step %c1 iter_args(%acc = %init) -> tensor<8x64xf32> {
    %stage = memref.alloc() : memref<8x64xf32>
    linalg.fill ins(%zero : f32) outs(%stage : memref<8x64xf32>)
    %src_view = memref.subview %src[%i, 0, 0] [1, %rows, %cols] [1, 1, 1] : memref<?x8x64xf32> to memref<?x?xf32, strided<[64, 1], offset: ?>>
    %dst_view = memref.subview %stage[0, 0] [%rows, %cols] [1, 1] : memref<8x64xf32> to memref<?x?xf32, strided<[64, 1]>>
    memref.copy %src_view, %dst_view : memref<?x?xf32, strided<[64, 1], offset: ?>> to memref<?x?xf32, strided<[64, 1]>>
    %input = bufferization.to_tensor %stage restrict writable : memref<8x64xf32> to tensor<8x64xf32>
    %sum = linalg.generic {
      indexing_maps = [affine_map<(i, j) -> (i, j)>, affine_map<(i, j) -> (i, j)>],
      iterator_types = ["parallel", "parallel"]
    } ins(%input : tensor<8x64xf32>) outs(%acc : tensor<8x64xf32>) {
    ^bb0(%x: f32, %prev: f32):
      %next = arith.addf %x, %prev : f32
      linalg.yield %next : f32
    } -> tensor<8x64xf32>
    scf.yield %sum : tensor<8x64xf32>
  }
  return %result : tensor<8x64xf32>
}
