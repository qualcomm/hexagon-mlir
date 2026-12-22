// RUN: linalg-hexagon-opt %s -split-input-file -verify-diagnostics

func.func @missing_marker(%a: memref<32x32xf16>, %b: memref<32x32xf16>,
                          %c: memref<32x32xf32>) {
  // expected-error@+1 {{packed layout requires rhs_prepacked_wh}}
  hexkl.matmul ins(%a, %b : memref<32x32xf16>, memref<32x32xf16>) outs(%c : memref<32x32xf32>) {rhs_prepacked_layout = "hexkl_wh"}
  return
}
// -----
func.func @partial_tile(%a: memref<32x33xf16>, %b: memref<33x32xf16>,
                       %c: memref<32x32xf32>) {
  // expected-error@+1 {{prepacked WH RHS requires positive static rank-2 dimensions divisible by 32}}
  hexkl.matmul ins(%a, %b : memref<32x33xf16>, memref<33x32xf16>) outs(%c : memref<32x32xf32>) {rhs_prepacked_wh}
  return
}
// -----
func.func @wrong_layout(%a: memref<32x32xf16>, %b: memref<32x32xi8>,
                        %c: memref<32x32xf32>) {
  // expected-error@+1 {{packed RHS has an unsupported WH layout}}
  hexkl.matmul ins(%a, %b : memref<32x32xf16>, memref<32x32xi8>) outs(%c : memref<32x32xf32>) {rhs_prepacked_wh, rhs_prepacked_layout = "unknown"}
  return
}

// -----
// INT8 storage still requires an explicit layout name.
func.func @missing_i8_layout(%a: memref<32x32xf16>, %b: memref<32x32xi8>,
                            %c: memref<32x32xf32>) {
  // expected-error@+1 {{packed i8 RHS requires hexkl_wh layout}}
  hexkl.matmul ins(%a, %b : memref<32x32xf16>, memref<32x32xi8>) outs(%c : memref<32x32xf32>) {rhs_prepacked_wh}
  return
}
