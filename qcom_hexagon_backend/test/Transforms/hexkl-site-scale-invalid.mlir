// RUN: linalg-hexagon-opt %s --split-input-file --verify-diagnostics

func.func @non_positive(%a: memref<32x32xf16>, %b: memref<32x32xf16>,
                        %c: memref<32x32xf32>) {
  // expected-error@+1 {{hexkl.activation_scale must be a positive finite FP32-representable float}}
  hexkl.matmul ins(%a, %b : memref<32x32xf16>, memref<32x32xf16>)
      outs(%c : memref<32x32xf32>) {hexkl.activation_scale = 0.0 : f32}
  return
}
// -----
func.func @not_float(%a: memref<32x32xf16>, %b: memref<32x32xf16>,
                     %c: memref<32x32xf32>) {
  // expected-error@+1 {{hexkl.activation_scale must be a positive finite FP32-representable float}}
  hexkl.matmul ins(%a, %b : memref<32x32xf16>, memref<32x32xf16>)
      outs(%c : memref<32x32xf32>) {hexkl.activation_scale = 2 : i32}
  return
}
