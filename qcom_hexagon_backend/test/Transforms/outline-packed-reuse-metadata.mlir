// RUN: linalg-hexagon-opt %s --split-input-file --pass-pipeline='builtin.module(outline-linalg-generic,func.func(matmul-to-hexkl))' | FileCheck %s --check-prefix=META
// RUN: linalg-hexagon-opt %s --split-input-file --pass-pipeline='builtin.module(outline-linalg-generic)' | FileCheck %s --check-prefix=PACKED

func.func @packed_capture(%a: tensor<32x32xf16>,
    %b: tensor<32x32xf16>)
    -> tensor<1xf32> {
  %out = tensor.empty() : tensor<1xf32>
  %r = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>],
      iterator_types = ["parallel"]} outs(%out : tensor<1xf32>) {
  ^bb0(%unused: f32):
    %mm_out = tensor.empty() : tensor<32x32xf32>
    %mm = linalg.matmul {rhs_prepacked_wh, rhs_prepacked_layout = "hexkl_wh"} ins(%a, %b : tensor<32x32xf16>, tensor<32x32xf16>)
        outs(%mm_out : tensor<32x32xf32>) -> tensor<32x32xf32>
    %zero = arith.constant 0 : index
    %element = tensor.extract %mm[%zero, %zero] : tensor<32x32xf32>
    linalg.yield %element : f32
  } -> tensor<1xf32>
  return %r : tensor<1xf32>
}
// META-LABEL: func.func private @__outlined_generic_0
// META-NOT: hexkl.prepacked.wh
// META: hexkl.matmul
// META-SAME: rhs_prepacked_layout = "hexkl_wh"
// META-NOT: linalg.matmul
// META-LABEL: func.func @packed_capture
// META: call @__outlined_generic_0

// -----

// Two packed weights retain distinct outlined helpers and call bindings.
func.func @main(%a: memref<128x1536xf16>, %b0: memref<1536x2048xi8>,
    %b1: memref<1536x6144xi8>, %out0: memref<128x2048xf32>,
    %out1: memref<128x6144xf32>) {
  hexkl.matmul ins(%a, %b0 : memref<128x1536xf16>, memref<1536x2048xi8>)
      outs(%out0 : memref<128x2048xf32>)
      {rhs_prepacked_wh, rhs_prepacked_layout = "hexkl_wh"}
  hexkl.matmul ins(%a, %b1 : memref<128x1536xf16>, memref<1536x6144xi8>)
      outs(%out1 : memref<128x6144xf32>)
      {rhs_prepacked_wh, rhs_prepacked_layout = "hexkl_wh"}
  return
}

// PACKED-LABEL: func.func private @__outlined_hexkl_0
// PACKED-NOT: hexkl.prepacked.wh
// PACKED-SAME: noinline
// PACKED: hexkl.matmul
// PACKED-SAME: rhs_prepacked_layout = "hexkl_wh"
// PACKED-LABEL: func.func private @__outlined_hexkl_1
// PACKED: hexkl.matmul
// PACKED-LABEL: func.func @main
// PACKED: call @__outlined_hexkl_0
// PACKED: call @__outlined_hexkl_1
