// RUN: split-file %s %t
// RUN: linalg-hexagon-opt %t/producer.mlir --pass-pipeline='builtin.module(func.func(matmul-to-hexkl))' | FileCheck %s --check-prefix=PRODUCER
// RUN: linalg-hexagon-opt %t/producer.mlir --pass-pipeline='builtin.module(func.func(matmul-to-hexkl),one-shot-bufferize{bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map},prepare-hexkl-matmul,func.func(decompose-hexkl-matmul{runtime-reuse-schedule=whole-a-single-strip}))' | FileCheck %s --check-prefix=LOWER
// RUN: linalg-hexagon-opt %t/relax.mlir --pass-pipeline='builtin.module(func.func(relax-fp32-matmul-to-fp16,matmul-to-hexkl))' | FileCheck %s --check-prefix=RELAX
// RUN: linalg-hexagon-opt %t/relax.mlir --linalg-to-llvm='enable-hexkl=true relax-fp32-matmul-to-fp16=true hexkl-runtime-reuse-schedule=whole-a-single-strip' | FileCheck %s --check-prefix=LLVM
// RUN: linalg-hexagon-opt %t/mixed.mlir --pass-pipeline='builtin.module(func.func(relax-fp32-matmul-to-fp16,matmul-to-hexkl))' | FileCheck %s --check-prefix=MIXED

//--- producer.mlir
// LOWER-NOT: hexkl.micro_hmx_rm_to_wh_f16
// LOWER: hexkl.micro_hmx_mm_f16
// LOWER-NOT: hexkl.micro_hmx_rm_to_wh_f16

func.func @packed_f16(%a: tensor<64x64xf16>,
    %b: tensor<64x96xf16>)
    -> tensor<64x96xf32> {
  %out = tensor.empty() : tensor<64x96xf32>
  %r = linalg.matmul {rhs_prepacked_wh, rhs_prepacked_layout = "hexkl_wh"} ins(%a, %b : tensor<64x64xf16>, tensor<64x96xf16>)
      outs(%out : tensor<64x96xf32>) -> tensor<64x96xf32>
  return %r : tensor<64x96xf32>
}
// PRODUCER-LABEL: func.func @packed_f16
// PRODUCER-NOT: linalg.matmul
// PRODUCER: hexkl.matmul
// PRODUCER-SAME: rhs_prepacked_layout = "hexkl_wh"
// PRODUCER-SAME: rhs_prepacked_wh

func.func @packed_i8(%a: tensor<64x64xf16>,
    %b: tensor<64x96xi8>)
    -> tensor<64x96xf32> {
  %out = tensor.empty() : tensor<64x96xf32>
  %r = linalg.matmul {rhs_prepacked_wh, rhs_prepacked_layout = "hexkl_wh"} ins(%a, %b : tensor<64x64xf16>, tensor<64x96xi8>)
      outs(%out : tensor<64x96xf32>) -> tensor<64x96xf32>
  return %r : tensor<64x96xf32>
}
// PRODUCER-LABEL: func.func @packed_i8
// PRODUCER-NOT: linalg.matmul
// PRODUCER: hexkl.matmul
// PRODUCER-SAME: tensor<64x96xi8>
// PRODUCER-SAME: rhs_prepacked_layout = "hexkl_wh"
// PRODUCER-SAME: rhs_prepacked_wh

func.func @packed_cast(%a: tensor<64x64xf16>,
    %b: tensor<64x96xf16>)
    -> tensor<64x96xf32> {
  %dynamic = tensor.cast %b : tensor<64x96xf16> to tensor<?x?xf16>
  %static = tensor.cast %dynamic : tensor<?x?xf16> to tensor<64x96xf16>
  %out = tensor.empty() : tensor<64x96xf32>
  %r = linalg.matmul {rhs_prepacked_wh, rhs_prepacked_layout = "hexkl_wh"} ins(%a, %static : tensor<64x64xf16>, tensor<64x96xf16>)
      outs(%out : tensor<64x96xf32>) -> tensor<64x96xf32>
  return %r : tensor<64x96xf32>
}
// PRODUCER-LABEL: func.func @packed_cast
// PRODUCER-NOT: linalg.matmul
// PRODUCER: hexkl.matmul
// PRODUCER-SAME: rhs_prepacked_layout = "hexkl_wh"

//--- relax.mlir
// LLVM-NOT: @hexkl_micro_hmx_rm_to_wh_f16
// LLVM: llvm.call @hexkl_micro_hmx_mm_f16
// LLVM-NOT: @hexkl_micro_hmx_rm_to_wh_f16

func.func @relax_packed_f16(%a: tensor<64x64xf32>,
    %b: tensor<64x96xf16>)
    -> tensor<64x96xf32> {
  %out = tensor.empty() : tensor<64x96xf32>
  %r = linalg.matmul {rhs_prepacked_wh, rhs_prepacked_layout = "hexkl_wh"} ins(%a, %b : tensor<64x64xf32>, tensor<64x96xf16>)
      outs(%out : tensor<64x96xf32>) -> tensor<64x96xf32>
  return %r : tensor<64x96xf32>
}
// RELAX-LABEL: func.func @relax_packed_f16
// RELAX-SAME: (%[[A:.*]]: tensor<64x64xf32>, %[[B:.*]]: tensor<64x96xf16>
// RELAX: arith.truncf
// RELAX-NOT: arith.truncf
// RELAX: hexkl.matmul ins(%{{.*}}, %[[B]] : tensor<64x64xf16>, tensor<64x96xf16>)
// RELAX-SAME: rhs_prepacked_wh

func.func @relax_packed_i8(%a: tensor<64x64xf32>,
    %b: tensor<64x96xi8>)
    -> tensor<64x96xf32> {
  %out = tensor.empty() : tensor<64x96xf32>
  %r = linalg.matmul {rhs_prepacked_wh, rhs_prepacked_layout = "hexkl_wh"} ins(%a, %b : tensor<64x64xf32>, tensor<64x96xi8>)
      outs(%out : tensor<64x96xf32>) -> tensor<64x96xf32>
  return %r : tensor<64x96xf32>
}
// RELAX-LABEL: func.func @relax_packed_i8
// RELAX-SAME: (%[[A:.*]]: tensor<64x64xf32>, %[[B:.*]]: tensor<64x96xi8>
// RELAX: arith.truncf
// RELAX-NOT: arith.sitofp
// RELAX: hexkl.matmul ins(%{{.*}}, %[[B]] : tensor<64x64xf16>, tensor<64x96xi8>)
// RELAX-SAME: rhs_prepacked_layout = "hexkl_wh"

// Packed reshape adapters use the same relaxed producer path.
func.func @packed_reshape(%a: tensor<32x64xf32>,
    %b: tensor<128x64xi8>)
    -> tensor<32x128xf32> {
  %flat = tensor.collapse_shape %b [[0, 1]] : tensor<128x64xi8> into tensor<8192xi8>
  %rhs = tensor.expand_shape %flat [[0, 1]] output_shape [64, 128]
      : tensor<8192xi8> into tensor<64x128xi8>
  %out = tensor.empty() : tensor<32x128xf32>
  %r = linalg.matmul {rhs_prepacked_wh, rhs_prepacked_layout = "hexkl_wh"}
      ins(%a, %rhs : tensor<32x64xf32>, tensor<64x128xi8>)
      outs(%out : tensor<32x128xf32>) -> tensor<32x128xf32>
  return %r : tensor<32x128xf32>
}
// RELAX-LABEL: func.func @packed_reshape
// RELAX: hexkl.matmul
// RELAX-SAME: tensor<64x128xi8>
// RELAX-SAME: rhs_prepacked_layout = "hexkl_wh"

//--- mixed.mlir
func.func @mixed(%a: tensor<32x32xf32>, %row: tensor<32x32xf32>,
    %packed: tensor<32x32xf16>)
    -> (tensor<32x32xf32>, tensor<32x32xf32>) {
  %out = tensor.empty() : tensor<32x32xf32>
  %row_result = linalg.matmul ins(%a, %row : tensor<32x32xf32>, tensor<32x32xf32>)
      outs(%out : tensor<32x32xf32>) -> tensor<32x32xf32>
  %packed_result = linalg.matmul {rhs_prepacked_wh, rhs_prepacked_layout = "hexkl_wh"} ins(%a, %packed : tensor<32x32xf32>, tensor<32x32xf16>)
      outs(%out : tensor<32x32xf32>) -> tensor<32x32xf32>
  return %row_result, %packed_result : tensor<32x32xf32>, tensor<32x32xf32>
}
// MIXED-LABEL: func.func @mixed
// MIXED: arith.truncf
// MIXED: hexkl.matmul
// MIXED: hexkl.matmul
// MIXED-SAME: rhs_prepacked_wh

// Early unrestricted Micro matching must retain eligible FP16 attention.
func.func @attention(%q: tensor<1x32x32xf16>, %k: tensor<1x32x32xf16>)
    -> tensor<1x32x32xf32> {
  %out = tensor.empty() : tensor<1x32x32xf32>
  %r = linalg.batch_matmul ins(%q, %k : tensor<1x32x32xf16>, tensor<1x32x32xf16>)
      outs(%out : tensor<1x32x32xf32>) -> tensor<1x32x32xf32>
  return %r : tensor<1x32x32xf32>
}
// MIXED-LABEL: func.func @attention
// MIXED-NOT: linalg.batch_matmul
// MIXED: hexkl.matmul
