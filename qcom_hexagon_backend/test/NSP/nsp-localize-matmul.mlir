// RUN: linalg-hexagon-opt %s -nsp-shard-planner -nsp-sharding-propagation -nsp-localize | FileCheck %s
//
// Validate M-only, N-only and 2-D matmul localization on an 8x4 physical NSP
// grid.
// The planner must use minTileExtent = 16. K is never partitioned.
// Each computation has a bufferization.materialize_in_destination sink,
// required by the matmul-specific localization path.
//
// The localized generic must carry the selected output split axis and
// the materialize_tile must use that same axis and local tile shape.
//
module {
  shard.grid @nsp(shape = 8x4)

  // CHECK-LABEL: func.func @m_larger_2048x1024(
  // CHECK: linalg.generic
  // CHECK: nsp.localized
  // CHECK: nsp.materialize_split_axis = 0
  // CHECK: nsp.materialize_tile_shape = array<i64: 256, 256>
  // CHECK: nsp.materialize_tile
  // CHECK-SAME: split_axis = 0
  // CHECK-SAME: tile_shape = [256, 256]
  func.func @m_larger_2048x1024(%a: tensor<2048x512xf16>,
                         %b: tensor<512x1024xf16>,
                         %init: tensor<2048x1024xf16>, %dst: memref<2048x1024xf16>) {
    %result = linalg.generic {
      indexing_maps = [
        affine_map<(i, j, k) -> (i, k)>,
        affine_map<(i, j, k) -> (k, j)>,
        affine_map<(i, j, k) -> (i, j)>
      ],
      iterator_types = ["parallel", "parallel", "reduction"]
    } ins(%a, %b : tensor<2048x512xf16>, tensor<512x1024xf16>)
      outs(%init : tensor<2048x1024xf16>) {
      ^bb0(%lhs: f16, %rhs: f16, %acc: f16):
        %prod = arith.mulf %lhs, %rhs : f16
        %sum = arith.addf %acc, %prod : f16
        linalg.yield %sum : f16
    } -> tensor<2048x1024xf16>
    bufferization.materialize_in_destination %result in restrict writable %dst : (tensor<2048x1024xf16>, memref<2048x1024xf16>) -> ()
    return
  }

  // CHECK-LABEL: func.func @n_larger_1024x2048(
  // CHECK: linalg.generic
  // CHECK: nsp.localized
  // CHECK: nsp.materialize_split_axis = 0
  // CHECK: nsp.materialize_tile_shape = array<i64: 128, 512>
  // CHECK: nsp.materialize_tile
  // CHECK-SAME: split_axis = 0
  // CHECK-SAME: tile_shape = [128, 512]
  func.func @n_larger_1024x2048(%a: tensor<1024x512xf16>,
                         %b: tensor<512x2048xf16>,
                         %init: tensor<1024x2048xf16>, %dst: memref<1024x2048xf16>) {
    %result = linalg.generic {
      indexing_maps = [
        affine_map<(i, j, k) -> (i, k)>,
        affine_map<(i, j, k) -> (k, j)>,
        affine_map<(i, j, k) -> (i, j)>
      ],
      iterator_types = ["parallel", "parallel", "reduction"]
    } ins(%a, %b : tensor<1024x512xf16>, tensor<512x2048xf16>)
      outs(%init : tensor<1024x2048xf16>) {
      ^bb0(%lhs: f16, %rhs: f16, %acc: f16):
        %prod = arith.mulf %lhs, %rhs : f16
        %sum = arith.addf %acc, %prod : f16
        linalg.yield %sum : f16
    } -> tensor<1024x2048xf16>
    bufferization.materialize_in_destination %result in restrict writable %dst : (tensor<1024x2048xf16>, memref<1024x2048xf16>) -> ()
    return
  }

  // CHECK-LABEL: func.func @m_equal_n_1024x1024(
  // CHECK: linalg.generic
  // CHECK: nsp.localized
  // CHECK: nsp.materialize_split_axis = 0
  // CHECK: nsp.materialize_tile_shape = array<i64: 128, 256>
  // CHECK: nsp.materialize_tile
  // CHECK-SAME: split_axis = 0
  // CHECK-SAME: tile_shape = [128, 256]
  func.func @m_equal_n_1024x1024(%a: tensor<1024x512xf16>,
                         %b: tensor<512x1024xf16>,
                         %init: tensor<1024x1024xf16>, %dst: memref<1024x1024xf16>) {
    %result = linalg.generic {
      indexing_maps = [
        affine_map<(i, j, k) -> (i, k)>,
        affine_map<(i, j, k) -> (k, j)>,
        affine_map<(i, j, k) -> (i, j)>
      ],
      iterator_types = ["parallel", "parallel", "reduction"]
    } ins(%a, %b : tensor<1024x512xf16>, tensor<512x1024xf16>)
      outs(%init : tensor<1024x1024xf16>) {
      ^bb0(%lhs: f16, %rhs: f16, %acc: f16):
        %prod = arith.mulf %lhs, %rhs : f16
        %sum = arith.addf %acc, %prod : f16
        linalg.yield %sum : f16
    } -> tensor<1024x1024xf16>
    bufferization.materialize_in_destination %result in restrict writable %dst : (tensor<1024x1024xf16>, memref<1024x1024xf16>) -> ()
    return
  }

  // CHECK-LABEL: func.func @m_small_32x2048(
  // CHECK: linalg.generic
  // CHECK: nsp.localized
  // CHECK: nsp.materialize_split_axis = 1
  // CHECK: nsp.materialize_tile_shape = array<i64: 32, 64>
  // CHECK: nsp.materialize_tile
  // CHECK-SAME: split_axis = 1
  // CHECK-SAME: tile_shape = [32, 64]
  func.func @m_small_32x2048(%a: tensor<32x512xf16>,
                         %b: tensor<512x2048xf16>,
                         %init: tensor<32x2048xf16>, %dst: memref<32x2048xf16>) {
    %result = linalg.generic {
      indexing_maps = [
        affine_map<(i, j, k) -> (i, k)>,
        affine_map<(i, j, k) -> (k, j)>,
        affine_map<(i, j, k) -> (i, j)>
      ],
      iterator_types = ["parallel", "parallel", "reduction"]
    } ins(%a, %b : tensor<32x512xf16>, tensor<512x2048xf16>)
      outs(%init : tensor<32x2048xf16>) {
      ^bb0(%lhs: f16, %rhs: f16, %acc: f16):
        %prod = arith.mulf %lhs, %rhs : f16
        %sum = arith.addf %acc, %prod : f16
        linalg.yield %sum : f16
    } -> tensor<32x2048xf16>
    bufferization.materialize_in_destination %result in restrict writable %dst : (tensor<32x2048xf16>, memref<32x2048xf16>) -> ()
    return
  }

  // CHECK-LABEL: func.func @n_small_2048x32(
  // CHECK: linalg.generic
  // CHECK: nsp.localized
  // CHECK: nsp.materialize_split_axis = 0
  // CHECK: nsp.materialize_tile_shape = array<i64: 64, 32>
  // CHECK: nsp.materialize_tile
  // CHECK-SAME: split_axis = 0
  // CHECK-SAME: tile_shape = [64, 32]
  func.func @n_small_2048x32(%a: tensor<2048x512xf16>,
                         %b: tensor<512x32xf16>,
                         %init: tensor<2048x32xf16>, %dst: memref<2048x32xf16>) {
    %result = linalg.generic {
      indexing_maps = [
        affine_map<(i, j, k) -> (i, k)>,
        affine_map<(i, j, k) -> (k, j)>,
        affine_map<(i, j, k) -> (i, j)>
      ],
      iterator_types = ["parallel", "parallel", "reduction"]
    } ins(%a, %b : tensor<2048x512xf16>, tensor<512x32xf16>)
      outs(%init : tensor<2048x32xf16>) {
      ^bb0(%lhs: f16, %rhs: f16, %acc: f16):
        %prod = arith.mulf %lhs, %rhs : f16
        %sum = arith.addf %acc, %prod : f16
        linalg.yield %sum : f16
    } -> tensor<2048x32xf16>
    bufferization.materialize_in_destination %result in restrict writable %dst : (tensor<2048x32xf16>, memref<2048x32xf16>) -> ()
    return
  }

  // CHECK-LABEL: func.func @min_extent_512x256(
  // CHECK: linalg.generic
  // CHECK: nsp.localized
  // CHECK: nsp.materialize_split_axis = 0
  // CHECK: nsp.materialize_tile_shape = array<i64: 64, 64>
  // CHECK: nsp.materialize_tile
  // CHECK-SAME: split_axis = 0
  // CHECK-SAME: tile_shape = [64, 64]
  func.func @min_extent_512x256(%a: tensor<512x256xf16>,
                         %b: tensor<256x256xf16>,
                         %init: tensor<512x256xf16>, %dst: memref<512x256xf16>) {
    %result = linalg.generic {
      indexing_maps = [
        affine_map<(i, j, k) -> (i, k)>,
        affine_map<(i, j, k) -> (k, j)>,
        affine_map<(i, j, k) -> (i, j)>
      ],
      iterator_types = ["parallel", "parallel", "reduction"]
    } ins(%a, %b : tensor<512x256xf16>, tensor<256x256xf16>)
      outs(%init : tensor<512x256xf16>) {
      ^bb0(%lhs: f16, %rhs: f16, %acc: f16):
        %prod = arith.mulf %lhs, %rhs : f16
        %sum = arith.addf %acc, %prod : f16
        linalg.yield %sum : f16
    } -> tensor<512x256xf16>
    bufferization.materialize_in_destination %result in restrict writable %dst : (tensor<512x256xf16>, memref<512x256xf16>) -> ()
    return
  }

  // 2-D fallback: A rows over cores, B columns over threads and C sliced by
  // rows then columns. split_axis records the first split dimension.
  // CHECK-LABEL: func.func @fallback_2d_256x256(
  // CHECK-DAG: %[[A:.+]] = shard.all_slice %arg0 on @nsp grid_axes = [0] slice_axis = 0 : tensor<256x256xf16> -> tensor<32x256xf16>
  // CHECK-DAG: %[[B:.+]] = shard.all_slice %arg1 on @nsp grid_axes = [1] slice_axis = 1 : tensor<256x256xf16> -> tensor<256x64xf16>
  // CHECK-DAG: %[[C0:.+]] = shard.all_slice %arg2 on @nsp grid_axes = [0] slice_axis = 0 : tensor<256x256xf16> -> tensor<32x256xf16>
  // CHECK-DAG: %[[C:.+]] = shard.all_slice %[[C0]] on @nsp grid_axes = [1] slice_axis = 1 : tensor<32x256xf16> -> tensor<32x64xf16>
  // CHECK: linalg.generic
  // CHECK-SAME: ins(%[[A]], %[[B]] : tensor<32x256xf16>, tensor<256x64xf16>)
  // CHECK-SAME: outs(%[[C]] : tensor<32x64xf16>)
  // CHECK: nsp.localized
  // CHECK: nsp.materialize_split_axis = 0
  // CHECK: nsp.materialize_tile_shape = array<i64: 32, 64>
  // CHECK: nsp.materialize_tile
  // CHECK-SAME: split_axis = 0
  // CHECK-SAME: tile_shape = [32, 64]
  func.func @fallback_2d_256x256(%a: tensor<256x256xf16>,
                         %b: tensor<256x256xf16>,
                         %init: tensor<256x256xf16>, %dst: memref<256x256xf16>) {
    %result = linalg.generic {
      indexing_maps = [
        affine_map<(i, j, k) -> (i, k)>,
        affine_map<(i, j, k) -> (k, j)>,
        affine_map<(i, j, k) -> (i, j)>
      ],
      iterator_types = ["parallel", "parallel", "reduction"]
    } ins(%a, %b : tensor<256x256xf16>, tensor<256x256xf16>)
      outs(%init : tensor<256x256xf16>) {
      ^bb0(%lhs: f16, %rhs: f16, %acc: f16):
        %prod = arith.mulf %lhs, %rhs : f16
        %sum = arith.addf %acc, %prod : f16
        linalg.yield %sum : f16
    } -> tensor<256x256xf16>
    bufferization.materialize_in_destination %result in restrict writable %dst : (tensor<256x256xf16>, memref<256x256xf16>) -> ()
    return
  }
}
