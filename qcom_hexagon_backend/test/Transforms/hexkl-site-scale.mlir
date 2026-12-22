// RUN: linalg-hexagon-opt %s --pass-pipeline='builtin.module(prepare-hexkl-matmul,func.func(decompose-hexkl-matmul{activation-scale-file=%S/decompose-hexkl-matmul-output-scale.json runtime-reuse-schedule=legacy}))' | FileCheck %s

// The per-site scale overrides the unrelated name-based value 920.326171875.
func.func @__outlined_generic_144(%a: memref<32x32xf16>,
    %b: memref<32x32xf16>, %c: memref<32x32xf32>) {
  hexkl.matmul ins(%a, %b : memref<32x32xf16>, memref<32x32xf16>)
      outs(%c : memref<32x32xf32>) {hexkl.activation_scale = 128.0 : f32}
  return
}
// CHECK-LABEL: func.func @__outlined_generic_144
// CHECK: arith.constant dense<1.280000e+02> : vector<32xf32>
// CHECK: hexkl.micro_hmx_copy_f16_to_f32_submatrix
// CHECK: vector.transfer_read {{.*}} : memref<32x32xf32>, vector<32xf32>
// CHECK: arith.mulf {{.*}} : vector<32xf32>
