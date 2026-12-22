// RUN: linalg-hexagon-opt %s -split-input-file \
// RUN:   --pass-pipeline='builtin.module(nsp-shard{nsp-cores=8 nsp-threads=1 matmul-min-macs-per-core=4194304 canonicalize=false})' \
// RUN:   | FileCheck %s
// RUN: linalg-hexagon-opt %s -split-input-file \
// RUN:   --pass-pipeline='builtin.module(nsp-shard{nsp-cores=8 nsp-threads=1 canonicalize=false})' \
// RUN:   | FileCheck %s --check-prefix=ALL
//
// With matmul-min-macs-per-core, a small matmul is sharded over fewer cores so
// that each core keeps at least that many MACs (2^22 here),
// and the chosen count is recorded as nsp.num_cores for the launcher.  Without
// it, the grid keeps all cores and no attribute is set.

// 2^21 MACs: one core runs the whole matmul.
// CHECK: module attributes {nsp.num_cores = 1 : i64}
// CHECK: shard.grid @nsp(shape = 1x1)
// CHECK-LABEL: func.func @mm_128x128x128(
// CHECK: memref.subview %{{.+}}[%{{.+}}, 0] [128, 128] [1, 1]
// ALL-NOT: nsp.num_cores
// ALL: shard.grid @nsp(shape = 8x1)

func.func @mm_128x128x128(%a: tensor<128x128xf16>, %b: tensor<128x128xf16>,
                              %init: tensor<128x128xf16>,
                              %dst: memref<128x128xf16>) {
  %result = linalg.generic {
    indexing_maps = [
      affine_map<(i, j, k) -> (i, k)>,
      affine_map<(i, j, k) -> (k, j)>,
      affine_map<(i, j, k) -> (i, j)>
    ],
    iterator_types = ["parallel", "parallel", "reduction"]
  } ins(%a, %b : tensor<128x128xf16>, tensor<128x128xf16>)
    outs(%init : tensor<128x128xf16>) {
    ^bb0(%lhs: f16, %rhs: f16, %acc: f16):
      %prod = arith.mulf %lhs, %rhs : f16
      %sum = arith.addf %acc, %prod : f16
      linalg.yield %sum : f16
  } -> tensor<128x128xf16>
  bufferization.materialize_in_destination %result in restrict writable %dst : (tensor<128x128xf16>, memref<128x128xf16>) -> ()
  return
}

// -----

// 2 * 2^22 MACs: two cores of 512 rows.
// CHECK: module attributes {nsp.num_cores = 2 : i64}
// CHECK: shard.grid @nsp(shape = 2x1)
// CHECK-LABEL: func.func @mm_1024x32x256(
// CHECK: memref.subview %{{.+}}[%{{.+}}, 0] [512, 32] [1, 1]

func.func @mm_1024x32x256(%a: tensor<1024x256xf16>, %b: tensor<256x32xf16>,
                              %init: tensor<1024x32xf16>,
                              %dst: memref<1024x32xf16>) {
  %result = linalg.generic {
    indexing_maps = [
      affine_map<(i, j, k) -> (i, k)>,
      affine_map<(i, j, k) -> (k, j)>,
      affine_map<(i, j, k) -> (i, j)>
    ],
    iterator_types = ["parallel", "parallel", "reduction"]
  } ins(%a, %b : tensor<1024x256xf16>, tensor<256x32xf16>)
    outs(%init : tensor<1024x32xf16>) {
    ^bb0(%lhs: f16, %rhs: f16, %acc: f16):
      %prod = arith.mulf %lhs, %rhs : f16
      %sum = arith.addf %acc, %prod : f16
      linalg.yield %sum : f16
  } -> tensor<1024x32xf16>
  bufferization.materialize_in_destination %result in restrict writable %dst : (tensor<1024x32xf16>, memref<1024x32xf16>) -> ()
  return
}

// -----

// 4 * 2^22 MACs: four cores of 64 rows.
// CHECK: module attributes {nsp.num_cores = 4 : i64}
// CHECK: shard.grid @nsp(shape = 4x1)
// CHECK-LABEL: func.func @mm_256x256x256(
// CHECK: memref.subview %{{.+}}[%{{.+}}, 0] [64, 256] [1, 1]

func.func @mm_256x256x256(%a: tensor<256x256xf16>, %b: tensor<256x256xf16>,
                              %init: tensor<256x256xf16>,
                              %dst: memref<256x256xf16>) {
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

// -----

// Exactly 8 * 2^22 MACs: all cores are kept.
// CHECK: module attributes {nsp.num_cores = 8 : i64}
// CHECK: shard.grid @nsp(shape = 8x1)
// CHECK-LABEL: func.func @mm_256x512x256(
// CHECK: memref.subview %{{.+}}[%{{.+}}, 0] [32, 512] [1, 1]

func.func @mm_256x512x256(%a: tensor<256x256xf16>, %b: tensor<256x512xf16>,
                              %init: tensor<256x512xf16>,
                              %dst: memref<256x512xf16>) {
  %result = linalg.generic {
    indexing_maps = [
      affine_map<(i, j, k) -> (i, k)>,
      affine_map<(i, j, k) -> (k, j)>,
      affine_map<(i, j, k) -> (i, j)>
    ],
    iterator_types = ["parallel", "parallel", "reduction"]
  } ins(%a, %b : tensor<256x256xf16>, tensor<256x512xf16>)
    outs(%init : tensor<256x512xf16>) {
    ^bb0(%lhs: f16, %rhs: f16, %acc: f16):
      %prod = arith.mulf %lhs, %rhs : f16
      %sum = arith.addf %acc, %prod : f16
      linalg.yield %sum : f16
  } -> tensor<256x512xf16>
  bufferization.materialize_in_destination %result in restrict writable %dst : (tensor<256x512xf16>, memref<256x512xf16>) -> ()
  return
}
