// RUN: linalg-hexagon-opt %s -canonicalize | FileCheck %s

// Tensor form has no memory effects (dead one is erased); memref form writes outs.

// CHECK-LABEL: func.func @effects
// CHECK-NOT:   hexkl.matmul{{.*}}tensor
// CHECK:       hexkl.matmul ins(%{{.*}}, %{{.*}} : memref<64x256xf16>, memref<256x128xf16>) outs(%{{.*}} : memref<64x128xf32>)
// CHECK-NEXT:  return
func.func @effects(%a: tensor<64x256xf16>, %b: tensor<256x128xf16>,
                   %c: tensor<64x128xf32>, %ma: memref<64x256xf16>,
                   %mb: memref<256x128xf16>, %mc: memref<64x128xf32>) {
  %0 = hexkl.matmul ins(%a, %b : tensor<64x256xf16>, tensor<256x128xf16>)
                    outs(%c : tensor<64x128xf32>) -> tensor<64x128xf32>
  hexkl.matmul ins(%ma, %mb : memref<64x256xf16>, memref<256x128xf16>)
               outs(%mc : memref<64x128xf32>)
  return
}
