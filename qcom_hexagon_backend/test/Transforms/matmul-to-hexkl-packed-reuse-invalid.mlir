// RUN: linalg-hexagon-opt %s --split-input-file --verify-diagnostics --pass-pipeline='builtin.module(func.func(matmul-to-hexkl))'

func.func @unsafe_extract(%a: tensor<32x32xf16>, %b: tensor<32x32xf16>)
    -> (tensor<32x32xf32>, f16) {
  %zero = arith.constant 0 : index
  %value = tensor.extract %b[%zero, %zero] : tensor<32x32xf16>
  %out = tensor.empty() : tensor<32x32xf32>
  // expected-error@+1 {{prepacked WH matmul did not lower to HexKL Micro}}
  %r = linalg.matmul {rhs_prepacked_wh, rhs_prepacked_layout = "hexkl_wh"}
      ins(%a, %b : tensor<32x32xf16>, tensor<32x32xf16>)
      outs(%out : tensor<32x32xf32>) -> tensor<32x32xf32>
  return %r, %value : tensor<32x32xf32>, f16
}
// -----
func.func @no_implicit_relaxation(%a: tensor<32x32xf32>, %b: tensor<32x32xi8>) -> tensor<32x32xf32> {
  %out = tensor.empty() : tensor<32x32xf32>
  // expected-error@+1 {{prepacked WH matmul did not lower to HexKL Micro}}
  %r = linalg.matmul {rhs_prepacked_wh, rhs_prepacked_layout = "hexkl_wh"}
      ins(%a, %b : tensor<32x32xf32>, tensor<32x32xi8>)
      outs(%out : tensor<32x32xf32>) -> tensor<32x32xf32>
  return %r : tensor<32x32xf32>
}
// -----
func.func @unmarked_reader(%a: tensor<32x32xf16>, %b: tensor<32x32xf16>)
    -> (tensor<32x32xf32>, tensor<32x32xf32>) {
  %out = tensor.empty() : tensor<32x32xf32>
  // expected-error@+1 {{prepacked WH matmul did not lower to HexKL Micro}}
  %packed = linalg.matmul {rhs_prepacked_wh, rhs_prepacked_layout = "hexkl_wh"}
      ins(%a, %b : tensor<32x32xf16>, tensor<32x32xf16>)
      outs(%out : tensor<32x32xf32>) -> tensor<32x32xf32>
  %row = linalg.matmul ins(%a, %b : tensor<32x32xf16>, tensor<32x32xf16>)
      outs(%out : tensor<32x32xf32>) -> tensor<32x32xf32>
  return %packed, %row : tensor<32x32xf32>, tensor<32x32xf32>
}
