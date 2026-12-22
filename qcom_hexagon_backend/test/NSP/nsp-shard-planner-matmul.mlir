// RUN: linalg-hexagon-opt %s -nsp-shard-planner | FileCheck %s
//
// Verify matmul-like linalg.generic planning using a 2-D physical NSP grid
// with 32 participants (8 cores x 4 threads) and minTileExtent = 16.
// The K reduction stays local. Among the valid plans the planner prefers,
// in order: tiles that fit the per-worker HMX VTCM budget without K tiling,
// an RHS slice (K x tileN) within the cap, 32-aligned tiles, and the fewest
// N partitions (so M-only wins ties and N is split only when it pays off).
//
// M-only: A[[0,1],[]], B[[],[]], C[[0,1],[]].
// N-only: A[[],[]], B[[],[0,1]], C[[],[0,1]].
// 2-D:    A[[0],[]], B[[],[1]], C[[0],[1]].
//
module {
  shard.grid @nsp(shape = 8x4)

  // CHECK-LABEL: func.func @m_larger_2048x1024(
  // CHECK-DAG: shard.sharding @nsp split_axes = {{\[\[\], \[\]\]}}
  // CHECK-DAG: shard.sharding @nsp split_axes = {{\[\[0, 1\], \[\]\]}}
  // CHECK: linalg.generic
  func.func @m_larger_2048x1024(%a: tensor<2048x256xf16>,
                         %b: tensor<256x1024xf16>,
                         %init: tensor<2048x1024xf16>) -> tensor<2048x1024xf16> {
    %result = linalg.generic {
      indexing_maps = [
        affine_map<(i, j, k) -> (i, k)>,
        affine_map<(i, j, k) -> (k, j)>,
        affine_map<(i, j, k) -> (i, j)>
      ],
      iterator_types = ["parallel", "parallel", "reduction"]
    } ins(%a, %b : tensor<2048x256xf16>, tensor<256x1024xf16>)
      outs(%init : tensor<2048x1024xf16>) {
      ^bb0(%lhs: f16, %rhs: f16, %acc: f16):
        %prod = arith.mulf %lhs, %rhs : f16
        %sum = arith.addf %acc, %prod : f16
        linalg.yield %sum : f16
    } -> tensor<2048x1024xf16>
    return %result : tensor<2048x1024xf16>
  }

  // N-only splits the RHS into 32 parts; 2-D keeps M on cores
  // (1024 / 8 = 128) and only splits N over threads (2048 / 4 = 512).
  // CHECK-LABEL: func.func @n_larger_1024x2048(
  // CHECK-DAG: shard.sharding @nsp split_axes = {{\[\[0\], \[\]\]}}
  // CHECK-DAG: shard.sharding @nsp split_axes = {{\[\[\], \[1\]\]}}
  // CHECK-DAG: shard.sharding @nsp split_axes = {{\[\[0\], \[1\]\]}}
  // CHECK: linalg.generic
  func.func @n_larger_1024x2048(%a: tensor<1024x256xf16>,
                         %b: tensor<256x2048xf16>,
                         %init: tensor<1024x2048xf16>) -> tensor<1024x2048xf16> {
    %result = linalg.generic {
      indexing_maps = [
        affine_map<(i, j, k) -> (i, k)>,
        affine_map<(i, j, k) -> (k, j)>,
        affine_map<(i, j, k) -> (i, j)>
      ],
      iterator_types = ["parallel", "parallel", "reduction"]
    } ins(%a, %b : tensor<1024x256xf16>, tensor<256x2048xf16>)
      outs(%init : tensor<1024x2048xf16>) {
      ^bb0(%lhs: f16, %rhs: f16, %acc: f16):
        %prod = arith.mulf %lhs, %rhs : f16
        %sum = arith.addf %acc, %prod : f16
        linalg.yield %sum : f16
    } -> tensor<1024x2048xf16>
    return %result : tensor<1024x2048xf16>
  }

  // 2-D (128x256 tiles) needs fewer N parts than M-only (32x1024).
  // CHECK-LABEL: func.func @m_equal_n_1024x1024(
  // CHECK-DAG: shard.sharding @nsp split_axes = {{\[\[0\], \[\]\]}}
  // CHECK-DAG: shard.sharding @nsp split_axes = {{\[\[\], \[1\]\]}}
  // CHECK-DAG: shard.sharding @nsp split_axes = {{\[\[0\], \[1\]\]}}
  // CHECK: linalg.generic
  func.func @m_equal_n_1024x1024(%a: tensor<1024x512xf16>,
                         %b: tensor<512x1024xf16>,
                         %init: tensor<1024x1024xf16>) -> tensor<1024x1024xf16> {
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
    return %result : tensor<1024x1024xf16>
  }

  // CHECK-LABEL: func.func @m_small_32x2048(
  // CHECK-DAG: shard.sharding @nsp split_axes = {{\[\[\], \[0, 1\]\]}}
  // CHECK-DAG: shard.sharding @nsp split_axes = {{\[\[\], \[\]\]}}
  // CHECK: linalg.generic
  func.func @m_small_32x2048(%a: tensor<32x512xf16>,
                         %b: tensor<512x2048xf16>,
                         %init: tensor<32x2048xf16>) -> tensor<32x2048xf16> {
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
    return %result : tensor<32x2048xf16>
  }

  // CHECK-LABEL: func.func @n_small_2048x32(
  // CHECK-DAG: shard.sharding @nsp split_axes = {{\[\[\], \[\]\]}}
  // CHECK-DAG: shard.sharding @nsp split_axes = {{\[\[0, 1\], \[\]\]}}
  // CHECK: linalg.generic
  func.func @n_small_2048x32(%a: tensor<2048x512xf16>,
                         %b: tensor<512x32xf16>,
                         %init: tensor<2048x32xf16>) -> tensor<2048x32xf16> {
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
    return %result : tensor<2048x32xf16>
  }

  // Every plan has a misaligned tile (1000 rows); 2-D splits N the least.
  // CHECK-LABEL: func.func @m_larger_but_not_divisible_1000x2048(
  // CHECK-DAG: shard.sharding @nsp split_axes = {{\[\[0\], \[\]\]}}
  // CHECK-DAG: shard.sharding @nsp split_axes = {{\[\[\], \[1\]\]}}
  // CHECK-DAG: shard.sharding @nsp split_axes = {{\[\[0\], \[1\]\]}}
  // CHECK: linalg.generic
  func.func @m_larger_but_not_divisible_1000x2048(%a: tensor<1000x256xf16>,
                         %b: tensor<256x2048xf16>,
                         %init: tensor<1000x2048xf16>) -> tensor<1000x2048xf16> {
    %result = linalg.generic {
      indexing_maps = [
        affine_map<(i, j, k) -> (i, k)>,
        affine_map<(i, j, k) -> (k, j)>,
        affine_map<(i, j, k) -> (i, j)>
      ],
      iterator_types = ["parallel", "parallel", "reduction"]
    } ins(%a, %b : tensor<1000x256xf16>, tensor<256x2048xf16>)
      outs(%init : tensor<1000x2048xf16>) {
      ^bb0(%lhs: f16, %rhs: f16, %acc: f16):
        %prod = arith.mulf %lhs, %rhs : f16
        %sum = arith.addf %acc, %prod : f16
        linalg.yield %sum : f16
    } -> tensor<1000x2048xf16>
    return %result : tensor<1000x2048xf16>
  }

  // M-only gives misaligned 16-row tiles; 2-D gives 64x64.
  // CHECK-LABEL: func.func @min_extent_512x256(
  // CHECK-DAG: shard.sharding @nsp split_axes = {{\[\[0\], \[\]\]}}
  // CHECK-DAG: shard.sharding @nsp split_axes = {{\[\[\], \[1\]\]}}
  // CHECK-DAG: shard.sharding @nsp split_axes = {{\[\[0\], \[1\]\]}}
  // CHECK: linalg.generic
  func.func @min_extent_512x256(%a: tensor<512x256xf16>,
                         %b: tensor<256x256xf16>,
                         %init: tensor<512x256xf16>) -> tensor<512x256xf16> {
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
    return %result : tensor<512x256xf16>
  }

  // Neither 256 / 32 = 8 is a valid 1-D tile; fall back to 2-D:
  // M over cores (256 / 8 = 32) and N over threads (256 / 4 = 64).
  // CHECK-LABEL: func.func @fallback_2d_256x256(
  // CHECK-DAG: shard.sharding @nsp split_axes = {{\[\[0\], \[\]\]}}
  // CHECK-DAG: shard.sharding @nsp split_axes = {{\[\[\], \[1\]\]}}
  // CHECK-DAG: shard.sharding @nsp split_axes = {{\[\[0\], \[1\]\]}}
  // CHECK: linalg.generic
  func.func @fallback_2d_256x256(%a: tensor<256x256xf16>,
                         %b: tensor<256x256xf16>,
                         %init: tensor<256x256xf16>) -> tensor<256x256xf16> {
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
    return %result : tensor<256x256xf16>
  }

  // CHECK-LABEL: func.func @tiny_32x32(
  // CHECK-NOT: shard.sharding
  // CHECK: linalg.generic
  // CHECK-NOT: shard.shard
  func.func @tiny_32x32(%a: tensor<32x64xf16>,
                         %b: tensor<64x32xf16>,
                         %init: tensor<32x32xf16>) -> tensor<32x32xf16> {
    %result = linalg.generic {
      indexing_maps = [
        affine_map<(i, j, k) -> (i, k)>,
        affine_map<(i, j, k) -> (k, j)>,
        affine_map<(i, j, k) -> (i, j)>
      ],
      iterator_types = ["parallel", "parallel", "reduction"]
    } ins(%a, %b : tensor<32x64xf16>, tensor<64x32xf16>)
      outs(%init : tensor<32x32xf16>) {
      ^bb0(%lhs: f16, %rhs: f16, %acc: f16):
        %prod = arith.mulf %lhs, %rhs : f16
        %sum = arith.addf %acc, %prod : f16
        linalg.yield %sum : f16
    } -> tensor<32x32xf16>
    return %result : tensor<32x32xf16>
  }

  // CHECK-LABEL: func.func @preferred_not_divisible_1057x1024(
  // CHECK-DAG: shard.sharding @nsp split_axes = {{\[\[\], \[0, 1\]\]}}
  // CHECK-DAG: shard.sharding @nsp split_axes = {{\[\[\], \[\]\]}}
  // CHECK: linalg.generic
  func.func @preferred_not_divisible_1057x1024(%a: tensor<1057x256xf16>,
                         %b: tensor<256x1024xf16>,
                         %init: tensor<1057x1024xf16>) -> tensor<1057x1024xf16> {
    %result = linalg.generic {
      indexing_maps = [
        affine_map<(i, j, k) -> (i, k)>,
        affine_map<(i, j, k) -> (k, j)>,
        affine_map<(i, j, k) -> (i, j)>
      ],
      iterator_types = ["parallel", "parallel", "reduction"]
    } ins(%a, %b : tensor<1057x256xf16>, tensor<256x1024xf16>)
      outs(%init : tensor<1057x1024xf16>) {
      ^bb0(%lhs: f16, %rhs: f16, %acc: f16):
        %prod = arith.mulf %lhs, %rhs : f16
        %sum = arith.addf %acc, %prod : f16
        linalg.yield %sum : f16
    } -> tensor<1057x1024xf16>
    return %result : tensor<1057x1024xf16>
  }

  // Same 1024x1024 output, growing K. K = 256: M-only (32x1024 tiles) fits
  // the budget and does not split N.
  // CHECK-LABEL: func.func @k_256_1024x1024(
  // CHECK-DAG: shard.sharding @nsp split_axes = {{\[\[\], \[\]\]}}
  // CHECK-DAG: shard.sharding @nsp split_axes = {{\[\[0, 1\], \[\]\]}}
  // CHECK: linalg.generic
  func.func @k_256_1024x1024(%a: tensor<1024x256xf16>,
                         %b: tensor<256x1024xf16>,
                         %init: tensor<1024x1024xf16>) -> tensor<1024x1024xf16> {
    %result = linalg.generic {
      indexing_maps = [
        affine_map<(i, j, k) -> (i, k)>,
        affine_map<(i, j, k) -> (k, j)>,
        affine_map<(i, j, k) -> (i, j)>
      ],
      iterator_types = ["parallel", "parallel", "reduction"]
    } ins(%a, %b : tensor<1024x256xf16>, tensor<256x1024xf16>)
      outs(%init : tensor<1024x1024xf16>) {
      ^bb0(%lhs: f16, %rhs: f16, %acc: f16):
        %prod = arith.mulf %lhs, %rhs : f16
        %sum = arith.addf %acc, %prod : f16
        linalg.yield %sum : f16
    } -> tensor<1024x1024xf16>
    return %result : tensor<1024x1024xf16>
  }

  // K = 1024: the 32x1024 M-only tile exceeds the VTCM budget and the RHS
  // cap; 2-D (128x256) fits both.
  // CHECK-LABEL: func.func @k_1024_1024x1024(
  // CHECK-DAG: shard.sharding @nsp split_axes = {{\[\[0\], \[\]\]}}
  // CHECK-DAG: shard.sharding @nsp split_axes = {{\[\[\], \[1\]\]}}
  // CHECK-DAG: shard.sharding @nsp split_axes = {{\[\[0\], \[1\]\]}}
  // CHECK: linalg.generic
  func.func @k_1024_1024x1024(%a: tensor<1024x1024xf16>,
                         %b: tensor<1024x1024xf16>,
                         %init: tensor<1024x1024xf16>) -> tensor<1024x1024xf16> {
    %result = linalg.generic {
      indexing_maps = [
        affine_map<(i, j, k) -> (i, k)>,
        affine_map<(i, j, k) -> (k, j)>,
        affine_map<(i, j, k) -> (i, j)>
      ],
      iterator_types = ["parallel", "parallel", "reduction"]
    } ins(%a, %b : tensor<1024x1024xf16>, tensor<1024x1024xf16>)
      outs(%init : tensor<1024x1024xf16>) {
      ^bb0(%lhs: f16, %rhs: f16, %acc: f16):
        %prod = arith.mulf %lhs, %rhs : f16
        %sum = arith.addf %acc, %prod : f16
        linalg.yield %sum : f16
    } -> tensor<1024x1024xf16>
    return %result : tensor<1024x1024xf16>
  }

  // K = 4096: every plan needs K tiling; only N-only (1024x32) keeps the RHS
  // slice within the cap.
  // CHECK-LABEL: func.func @k_4096_1024x1024(
  // CHECK-DAG: shard.sharding @nsp split_axes = {{\[\[\], \[0, 1\]\]}}
  // CHECK-DAG: shard.sharding @nsp split_axes = {{\[\[\], \[\]\]}}
  // CHECK: linalg.generic
  func.func @k_4096_1024x1024(%a: tensor<1024x4096xf16>,
                         %b: tensor<4096x1024xf16>,
                         %init: tensor<1024x1024xf16>) -> tensor<1024x1024xf16> {
    %result = linalg.generic {
      indexing_maps = [
        affine_map<(i, j, k) -> (i, k)>,
        affine_map<(i, j, k) -> (k, j)>,
        affine_map<(i, j, k) -> (i, j)>
      ],
      iterator_types = ["parallel", "parallel", "reduction"]
    } ins(%a, %b : tensor<1024x4096xf16>, tensor<4096x1024xf16>)
      outs(%init : tensor<1024x1024xf16>) {
      ^bb0(%lhs: f16, %rhs: f16, %acc: f16):
        %prod = arith.mulf %lhs, %rhs : f16
        %sum = arith.addf %acc, %prod : f16
        linalg.yield %sum : f16
    } -> tensor<1024x1024xf16>
    return %result : tensor<1024x1024xf16>
  }
}
