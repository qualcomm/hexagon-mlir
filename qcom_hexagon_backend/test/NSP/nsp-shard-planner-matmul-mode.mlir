// RUN: linalg-hexagon-opt %s -nsp-shard-planner="matmul-shard-mode=m" | FileCheck %s --check-prefix=M
// RUN: linalg-hexagon-opt %s -nsp-shard-planner="matmul-shard-mode=n" | FileCheck %s --check-prefix=N
// RUN: linalg-hexagon-opt %s -nsp-shard-planner="matmul-shard-mode=2d" | FileCheck %s --check-prefix=MN
// RUN: env NSP_MATMUL_SHARD_MODE=2d linalg-hexagon-opt %s -nsp-shard-planner | FileCheck %s --check-prefix=MN
// RUN: linalg-hexagon-opt %s -nsp-shard-planner="matmul-shard-mode=2d" -nsp-sharding-propagation -nsp-localize -nsp-materialize | FileCheck %s --check-prefix=MAT
// RUN: not linalg-hexagon-opt %s -nsp-shard-planner="matmul-shard-mode=k" 2>&1 | FileCheck %s --check-prefix=BAD
//
// Verify the forced matmul partitioning modes on an 8x4 NSP grid
// (minTileExtent = 32, K never partitioned):
//   m  : M over the flattened grid, C[[0, 1], []].
//   n  : N over the flattened grid, C[[], [0, 1]].
//   2d : the larger output dimension over cores (axis 0, extent 8) and the
//        other over threads (axis 1, extent 4); the swapped assignment is
//        tried when the preferred one does not fit.
// A mode that cannot be satisfied leaves the matmul unsharded.
//
// BAD: invalid matmul shard mode 'k'

module {
  shard.grid @nsp(shape = 8x4)

  // M-LABEL: func.func @square_1024x1024(
  // M-DAG: shard.sharding @nsp split_axes = {{\[\[0, 1\], \[\]\]}}
  // M-DAG: shard.sharding @nsp split_axes = {{\[\[\], \[\]\]}}
  // M: linalg.generic
  // N-LABEL: func.func @square_1024x1024(
  // N-DAG: shard.sharding @nsp split_axes = {{\[\[\], \[0, 1\]\]}}
  // N-DAG: shard.sharding @nsp split_axes = {{\[\[\], \[\]\]}}
  // N: linalg.generic
  // MN-LABEL: func.func @square_1024x1024(
  // MN-DAG: shard.sharding @nsp split_axes = {{\[\[0\], \[\]\]}}
  // MN-DAG: shard.sharding @nsp split_axes = {{\[\[\], \[1\]\]}}
  // MN-DAG: shard.sharding @nsp split_axes = {{\[\[0\], \[1\]\]}}
  // MN: linalg.generic
  // MAT-LABEL: func.func @square_1024x1024(
  // MAT-SAME: %[[DST:[a-zA-Z0-9_]+]]: memref<1024x1024xf16>)
  // MAT: shard.process_linear_index
  // MAT: arith.divui
  // MAT: shard.process_linear_index
  // MAT: arith.remui
  // MAT: memref.subview %[[DST]][{{%[a-z0-9_]+}}, {{%[a-z0-9_]+}}] [128, 256] [1, 1]
  func.func @square_1024x1024(%a: tensor<1024x512xf16>,
                              %b: tensor<512x1024xf16>,
                              %init: tensor<1024x1024xf16>,
                              %dst: memref<1024x1024xf16>) {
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

  // Wide output (N larger than M), so in 2-D mode N goes to the cores and M to
  // the threads.
  // M = 256 cannot be split into 32 tiles of at least 32.
  // M-LABEL: func.func @wide_256x1024(
  // M-NOT: shard.sharding
  // M: linalg.generic
  // N-LABEL: func.func @wide_256x1024(
  // N-DAG: shard.sharding @nsp split_axes = {{\[\[\], \[0, 1\]\]}}
  // N: linalg.generic
  // MN-LABEL: func.func @wide_256x1024(
  // MN-DAG: shard.sharding @nsp split_axes = {{\[\[1\], \[\]\]}}
  // MN-DAG: shard.sharding @nsp split_axes = {{\[\[\], \[0\]\]}}
  // MN-DAG: shard.sharding @nsp split_axes = {{\[\[1\], \[0\]\]}}
  // MN: linalg.generic
  // MAT-LABEL: func.func @wide_256x1024(
  // MAT-SAME: %[[DST:[a-zA-Z0-9_]+]]: memref<256x1024xf16>)
  // MAT: %[[LIN0:.+]] = shard.process_linear_index on @nsp : index
  // MAT: %[[THREAD:.+]] = arith.remui %[[LIN0]], %{{.+}} : index
  // MAT: %[[ROW:.+]] = arith.muli %[[THREAD]], %{{.+}} : index
  // MAT: %[[LIN1:.+]] = shard.process_linear_index on @nsp : index
  // MAT: %[[CORE:.+]] = arith.divui %[[LIN1]], %{{.+}} : index
  // MAT: %[[COL:.+]] = arith.muli %[[CORE]], %{{.+}} : index
  // MAT: memref.subview %[[DST]][%[[ROW]], %[[COL]]] [64, 128] [1, 1]
  func.func @wide_256x1024(%a: tensor<256x256xf16>,
                          %b: tensor<256x1024xf16>,
                          %init: tensor<256x1024xf16>,
                          %dst: memref<256x1024xf16>) {
    %result = linalg.generic {
      indexing_maps = [
        affine_map<(i, j, k) -> (i, k)>,
        affine_map<(i, j, k) -> (k, j)>,
        affine_map<(i, j, k) -> (i, j)>
      ],
      iterator_types = ["parallel", "parallel", "reduction"]
    } ins(%a, %b : tensor<256x256xf16>, tensor<256x1024xf16>)
      outs(%init : tensor<256x1024xf16>) {
      ^bb0(%lhs: f16, %rhs: f16, %acc: f16):
        %prod = arith.mulf %lhs, %rhs : f16
        %sum = arith.addf %acc, %prod : f16
        linalg.yield %sum : f16
    } -> tensor<256x1024xf16>
    bufferization.materialize_in_destination %result in restrict writable %dst : (tensor<256x1024xf16>, memref<256x1024xf16>) -> ()
    return
  }

  // N = 32 gives tiles of 8 (over 4 threads) or 4 (over 8 cores): no 2-D plan.
  // MN-LABEL: func.func @narrow_2048x32(
  // MN-NOT: shard.sharding
  // MN: linalg.generic
  func.func @narrow_2048x32(%a: tensor<2048x256xf16>,
                            %b: tensor<256x32xf16>,
                            %init: tensor<2048x32xf16>,
                            %dst: memref<2048x32xf16>) {
    %result = linalg.generic {
      indexing_maps = [
        affine_map<(i, j, k) -> (i, k)>,
        affine_map<(i, j, k) -> (k, j)>,
        affine_map<(i, j, k) -> (i, j)>
      ],
      iterator_types = ["parallel", "parallel", "reduction"]
    } ins(%a, %b : tensor<2048x256xf16>, tensor<256x32xf16>)
      outs(%init : tensor<2048x32xf16>) {
      ^bb0(%lhs: f16, %rhs: f16, %acc: f16):
        %prod = arith.mulf %lhs, %rhs : f16
        %sum = arith.addf %acc, %prod : f16
        linalg.yield %sum : f16
    } -> tensor<2048x32xf16>
    bufferization.materialize_in_destination %result in restrict writable %dst : (tensor<2048x32xf16>, memref<2048x32xf16>) -> ()
    return
  }
}
