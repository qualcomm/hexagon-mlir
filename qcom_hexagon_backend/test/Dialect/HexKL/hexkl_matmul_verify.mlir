// RUN: linalg-hexagon-opt %s -split-input-file -verify-diagnostics

func.func @rank(%a: tensor<2x64x256xf16>, %b: tensor<256x128xf16>,
                %c: tensor<64x128xf32>) {
  // expected-error @below {{expected lhs, rhs and outs to be rank 2}}
  %0 = hexkl.matmul ins(%a, %b : tensor<2x64x256xf16>, tensor<256x128xf16>)
                    outs(%c : tensor<64x128xf32>) -> tensor<64x128xf32>
  return
}

// -----

func.func @k_mismatch(%a: tensor<64x256xf16>, %b: tensor<128x128xf16>,
                      %c: tensor<64x128xf32>) {
  // expected-error @below {{mismatched K dimension: 256 vs 128}}
  %0 = hexkl.matmul ins(%a, %b : tensor<64x256xf16>, tensor<128x128xf16>)
                    outs(%c : tensor<64x128xf32>) -> tensor<64x128xf32>
  return
}

// -----

func.func @m_mismatch(%a: tensor<64x256xf16>, %b: tensor<256x128xf16>,
                      %c: tensor<32x128xf32>) {
  // expected-error @below {{mismatched M dimension: 64 vs 32}}
  %0 = hexkl.matmul ins(%a, %b : tensor<64x256xf16>, tensor<256x128xf16>)
                    outs(%c : tensor<32x128xf32>) -> tensor<32x128xf32>
  return
}

// -----

func.func @n_mismatch(%a: memref<64x256xf16>, %b: memref<256x128xf16>,
                      %c: memref<64x64xf32>) {
  // expected-error @below {{mismatched N dimension: 128 vs 64}}
  hexkl.matmul ins(%a, %b : memref<64x256xf16>, memref<256x128xf16>)
               outs(%c : memref<64x64xf32>)
  return
}

// -----

func.func @result_mismatch(%a: tensor<64x256xf16>, %b: tensor<256x128xf16>,
                           %c: tensor<64x128xf32>) {
  // expected-error @below {{expected result type to match outs type}}
  %0 = hexkl.matmul ins(%a, %b : tensor<64x256xf16>, tensor<256x128xf16>)
                    outs(%c : tensor<64x128xf32>) -> tensor<64x?xf32>
  return
}

// -----

// Dynamic dims are not checked.
func.func @dynamic_ok(%a: tensor<?x?xf16>, %b: tensor<256x?xf16>,
                      %c: tensor<64x128xf32>) {
  %0 = hexkl.matmul ins(%a, %b : tensor<?x?xf16>, tensor<256x?xf16>)
                    outs(%c : tensor<64x128xf32>) -> tensor<64x128xf32>
  return
}
