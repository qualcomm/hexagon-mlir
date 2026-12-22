// RUN: linalg-hexagon-opt %s -transform-interpreter -split-input-file -verify-diagnostics | FileCheck %s

// hexkl.matmul tiles along M only; N and K stay whole.

// CHECK-LABEL: func.func @tile_m_u8i8
// CHECK:       scf.for %[[I:.*]] = %{{.*}} to %c256 step %c64
// CHECK:         %[[L:.*]] = tensor.extract_slice %arg0[%[[I]], 0] [64, 128] [1, 1]
// CHECK:         %[[O:.*]] = tensor.extract_slice %{{.*}}[%[[I]], 0] [64, 64] [1, 1]
// CHECK:         hexkl.matmul ins(%[[L]], %arg1 : tensor<64x128xi8>, tensor<128x64xi8>) outs(%[[O]] : tensor<64x64xi32>) {keep} -> tensor<64x64xi32>
func.func @tile_m_u8i8(%a: tensor<256x128xi8>, %b: tensor<128x64xi8>,
                       %c: tensor<256x64xi32>) -> tensor<256x64xi32> {
  %0 = hexkl.matmul ins(%a, %b : tensor<256x128xi8>, tensor<128x64xi8>)
                    outs(%c : tensor<256x64xi32>) {keep} -> tensor<256x64xi32>
  return %0 : tensor<256x64xi32>
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg: !transform.any_op {transform.readonly}) {
    %op = transform.structured.match ops{["hexkl.matmul"]} in %arg : (!transform.any_op) -> !transform.any_op
    %t, %l = transform.structured.tile_using_for %op tile_sizes [64] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    transform.yield
  }
}

// -----

// CHECK-LABEL: func.func @tile_m_dynamic_k
// CHECK:       scf.for
// CHECK:         hexkl.matmul ins(%{{.*}}, %arg1 : tensor<16x?xf16>, tensor<?x128xf16>) outs(%{{.*}} : tensor<16x128xf32>)
func.func @tile_m_dynamic_k(%a: tensor<64x?xf16>, %b: tensor<?x128xf16>,
                            %c: tensor<64x128xf32>) -> tensor<64x128xf32> {
  %0 = hexkl.matmul ins(%a, %b : tensor<64x?xf16>, tensor<?x128xf16>)
                    outs(%c : tensor<64x128xf32>) -> tensor<64x128xf32>
  return %0 : tensor<64x128xf32>
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg: !transform.any_op {transform.readonly}) {
    %op = transform.structured.match ops{["hexkl.matmul"]} in %arg : (!transform.any_op) -> !transform.any_op
    %t, %l = transform.structured.tile_using_for %op tile_sizes [16] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    transform.yield
  }
}

// -----

// The matmul producer is fused into the M-tiled consumer; full N is taken
// from outs, so a dynamic rhs N still fuses.

// CHECK-LABEL: func.func @fuse_into_consumer
// CHECK:       scf.for
// CHECK:         hexkl.matmul ins(%{{.*}}, %arg1 : tensor<16x256xf16>, tensor<256x?xf16>) outs(%{{.*}} : tensor<16x128xf32>)
// CHECK:         linalg.generic {{.*}} ins(%{{.*}} : tensor<16x128xf32>)
func.func @fuse_into_consumer(%a: tensor<64x256xf16>, %b: tensor<256x?xf16>,
                              %c: tensor<64x128xf32>) -> tensor<64x128xf32> {
  %0 = hexkl.matmul ins(%a, %b : tensor<64x256xf16>, tensor<256x?xf16>)
                    outs(%c : tensor<64x128xf32>) -> tensor<64x128xf32>
  %e = tensor.empty() : tensor<64x128xf32>
  %1 = linalg.generic {indexing_maps = [affine_map<(i, j) -> (i, j)>, affine_map<(i, j) -> (i, j)>],
                       iterator_types = ["parallel", "parallel"]}
      ins(%0 : tensor<64x128xf32>) outs(%e : tensor<64x128xf32>) {
  ^bb0(%x: f32, %y: f32):
    %s = arith.addf %x, %x : f32
    linalg.yield %s : f32
  } -> tensor<64x128xf32>
  return %1 : tensor<64x128xf32>
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg: !transform.any_op {transform.readonly}) {
    %op = transform.structured.match ops{["linalg.generic"]} in %arg : (!transform.any_op) -> !transform.any_op
    %t, %l = transform.structured.fuse %op tile_sizes [16, 0] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    transform.yield
  }
}

// -----

func.func @reject_n_tile(%a: tensor<64x256xf16>, %b: tensor<256x128xf16>,
                         %c: tensor<64x128xf32>) -> tensor<64x128xf32> {
  // expected-error @below {{failed to tile operation}}
  // expected-error @below {{failed to generate tiling loops}}
  %0 = hexkl.matmul ins(%a, %b : tensor<64x256xf16>, tensor<256x128xf16>)
                    outs(%c : tensor<64x128xf32>) -> tensor<64x128xf32>
  return %0 : tensor<64x128xf32>
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg: !transform.any_op {transform.readonly}) {
    %op = transform.structured.match ops{["hexkl.matmul"]} in %arg : (!transform.any_op) -> !transform.any_op
    %t, %l:2 = transform.structured.tile_using_for %op tile_sizes [16, 32] : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op)
    transform.yield
  }
}

// -----

func.func @reject_k_tile(%a: tensor<64x256xf16>, %b: tensor<256x128xf16>,
                         %c: tensor<64x128xf32>) -> tensor<64x128xf32> {
  // expected-error @below {{failed to tile operation}}
  // expected-error @below {{failed to generate tiling loops}}
  %0 = hexkl.matmul ins(%a, %b : tensor<64x256xf16>, tensor<256x128xf16>)
                    outs(%c : tensor<64x128xf32>) -> tensor<64x128xf32>
  return %0 : tensor<64x128xf32>
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg: !transform.any_op {transform.readonly}) {
    %op = transform.structured.match ops{["hexkl.matmul"]} in %arg : (!transform.any_op) -> !transform.any_op
    %t, %l = transform.structured.tile_using_for %op tile_sizes [0, 0, 64] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    transform.yield
  }
}

// -----

func.func @reject_memref(%a: memref<64x256xf16>, %b: memref<256x128xf16>,
                         %c: memref<64x128xf32>) {
  // expected-error @below {{failed to tile operation}}
  // expected-error @below {{failed to generate tiling loops}}
  hexkl.matmul ins(%a, %b : memref<64x256xf16>, memref<256x128xf16>)
               outs(%c : memref<64x128xf32>)
  return
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg: !transform.any_op {transform.readonly}) {
    %op = transform.structured.match ops{["hexkl.matmul"]} in %arg : (!transform.any_op) -> !transform.any_op
    %t, %l = transform.structured.tile_using_for %op tile_sizes [16] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    transform.yield
  }
}
