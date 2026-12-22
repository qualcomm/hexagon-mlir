// RUN: split-file %s %t
// RUN: linalg-hexagon-opt %t/input.mlir --prepare-hexkl-prepacked-inputs='weight-bindings=%t/bindings.json plan-output=%t/plan.json' -o %t/output.mlir
// RUN: FileCheck %s --input-file=%t/output.mlir
// RUN: FileCheck %s --check-prefix=PLAN --input-file=%t/plan.json
// RUN: linalg-hexagon-opt %t/output.mlir --pass-pipeline='builtin.module(func.func(relax-fp32-matmul-to-fp16,matmul-to-hexkl))' | FileCheck %s --check-prefix=LOWER
// RUN: not linalg-hexagon-opt %t/input.mlir --prepare-hexkl-prepacked-inputs 2>&1 | FileCheck %s --check-prefix=REQUIRED
// RUN: not linalg-hexagon-opt %t/input.mlir --prepare-hexkl-prepacked-inputs='weight-bindings=%t/duplicate.json plan-output=%t/bad.json' 2>&1 | FileCheck %s --check-prefix=DUPLICATE
// REQUIRED: weight-bindings and plan-output are required
// DUPLICATE: invalid or duplicate weight identity
//--- bindings.json
{"format":"hexkl_weight_bindings_v1","weights":[
  {"function_symbol":"projection","argument_index":1,"tensor_name":"fp32_weight"},
  {"function_symbol":"quantized","argument_index":1,"tensor_name":"int8_weight"},
  {"function_symbol":"shared","argument_index":1,"tensor_name":"shared_weight"},
  {"function_symbol":"called","argument_index":1,"tensor_name":"called_weight"},
  {"function_symbol":"partial","argument_index":1,"tensor_name":"partial_weight"},
  {"function_symbol":"shared_half","argument_index":1,"tensor_name":"shared_half_weight"},
  {"function_symbol":"shared_int8","argument_index":1,"tensor_name":"shared_int8_weight"},
  {"function_symbol":"unknown_reader","argument_index":1,"tensor_name":"unknown_weight"}
]}
//--- duplicate.json
{"format":"hexkl_weight_bindings_v1","weights":[
  {"function_symbol":"projection","argument_index":1,"tensor_name":"weight"},
  {"function_symbol":"projection","argument_index":1,"tensor_name":"other"}
]}
//--- input.mlir
// Single-use FP32 weights replace their slots. The token argument stays put.
func.func @projection(%a: tensor<32x32xf32>, %w: tensor<64x32xf32>, %token: i32)
    -> tensor<32x64xf32> {
  %eb = tensor.empty() : tensor<32x64xf32>
  %rhs = linalg.transpose ins(%w : tensor<64x32xf32>) outs(%eb : tensor<32x64xf32>) permutation = [1, 0]
  %ec = tensor.empty() : tensor<32x64xf32>
  %r = linalg.matmul ins(%a, %rhs : tensor<32x32xf32>, tensor<32x64xf32>) outs(%ec : tensor<32x64xf32>) -> tensor<32x64xf32>
  return %r : tensor<32x64xf32>
}
// CHECK-LABEL: func.func @projection
// CHECK-SAME: %[[W:[a-zA-Z0-9_]+]]: tensor<32x64xf16>
// CHECK-NOT: hexkl.prepacked.wh
// CHECK-SAME: i32)
// CHECK-NOT: linalg.transpose
// CHECK: linalg.matmul
// CHECK-SAME: rhs_prepacked_layout = "hexkl_wh"
// CHECK-SAME: ins(%{{.*}}, %[[W]]
// LOWER-LABEL: func.func @projection
// LOWER: hexkl.matmul
// LOWER-SAME: rhs_prepacked_wh
// PLAN-DAG: "argument_count": 3
// PLAN-DAG: "stored_dtype": "float16"
// PLAN-DAG: "binding": "replace"

// INT8 keeps its original N,K descriptor. Views expose K,N without a copy.
func.func @quantized(%a: tensor<32x32xf32>, %w: tensor<64x32xi8>)
    -> tensor<32x64xf32> {
  %ef = tensor.empty() : tensor<64x32xf32>
  %cast = linalg.map {arith.sitofp} ins(%w : tensor<64x32xi8>) outs(%ef : tensor<64x32xf32>)
  %eb = tensor.empty() : tensor<32x64xf32>
  %rhs = linalg.transpose ins(%cast : tensor<64x32xf32>) outs(%eb : tensor<32x64xf32>) permutation = [1, 0]
  %ec = tensor.empty() : tensor<32x64xf32>
  %r = linalg.matmul ins(%a, %rhs : tensor<32x32xf32>, tensor<32x64xf32>) outs(%ec : tensor<32x64xf32>) -> tensor<32x64xf32>
  return %r : tensor<32x64xf32>
}
// CHECK-LABEL: func.func @quantized
// CHECK-SAME: %[[W8:[a-zA-Z0-9_]+]]: tensor<64x32xi8>
// CHECK-NOT: hexkl.prepacked.wh
// CHECK-NOT: linalg.map
// CHECK-NOT: linalg.transpose
// CHECK: tensor.collapse_shape %[[W8]]
// CHECK: tensor.expand_shape
// CHECK-SAME: into tensor<32x64xi8>
// CHECK: linalg.matmul
// LOWER-LABEL: func.func @quantized
// LOWER: hexkl.matmul
// LOWER-SAME: rhs_prepacked_layout = "hexkl_wh"
// PLAN-DAG: "stored_dtype": "int8"

func.func @shared(%a: tensor<32x32xf32>, %w: tensor<64x32xf32>) -> f32 {
  %zero = arith.constant 0 : index
  %value = tensor.extract %w[%zero, %zero] : tensor<64x32xf32>
  %eb = tensor.empty() : tensor<32x64xf32>
  %rhs = linalg.transpose ins(%w : tensor<64x32xf32>) outs(%eb : tensor<32x64xf32>) permutation = [1, 0]
  %ec = tensor.empty() : tensor<32x64xf32>
  %r = linalg.matmul ins(%a, %rhs : tensor<32x32xf32>, tensor<32x64xf32>) outs(%ec : tensor<32x64xf32>) -> tensor<32x64xf32>
  return %value : f32
}
// A shared FP32 weight keeps its slot for the other reader; the matmul reads a
// separate packed FP16 argument appended after all existing arguments.
// CHECK-LABEL: func.func @shared
// CHECK-SAME: %{{[a-zA-Z0-9_]+}}: tensor<64x32xf32>, %{{[a-zA-Z0-9_]+}}: tensor<32x64xf16>)
// CHECK: tensor.extract {{.*}} : tensor<64x32xf32>
// CHECK-NOT: linalg.transpose
// CHECK: linalg.matmul
// PLAN-DAG: "binding": "append"
// PLAN-DAG: "packed_tensor_name": "shared_weight.hexkl_wh"
// PLAN-DAG: "source": "appended_packed"
// PLAN-DAG: "reason": "unsupported_shape_or_use"

func.func private @called(%a: tensor<32x32xf32>, %w: tensor<64x32xf32>)
    -> tensor<32x64xf32> {
  %eb = tensor.empty() : tensor<32x64xf32>
  %rhs = linalg.transpose ins(%w : tensor<64x32xf32>) outs(%eb : tensor<32x64xf32>) permutation = [1, 0]
  %ec = tensor.empty() : tensor<32x64xf32>
  %r = linalg.matmul ins(%a, %rhs : tensor<32x32xf32>, tensor<32x64xf32>) outs(%ec : tensor<32x64xf32>) -> tensor<32x64xf32>
  return %r : tensor<32x64xf32>
}
func.func @caller(%a: tensor<32x32xf32>, %w: tensor<64x32xf32>)
    -> tensor<32x64xf32> {
  %r = func.call @called(%a, %w) : (tensor<32x32xf32>, tensor<64x32xf32>) -> tensor<32x64xf32>
  return %r : tensor<32x64xf32>
}
// CHECK-LABEL: func.func private @called
// CHECK-SAME: tensor<64x32xf32>)
// CHECK: linalg.transpose

func.func @partial(%a: tensor<32x31xf32>, %w: tensor<64x31xf32>)
    -> tensor<32x64xf32> {
  %eb = tensor.empty() : tensor<31x64xf32>
  %rhs = linalg.transpose ins(%w : tensor<64x31xf32>) outs(%eb : tensor<31x64xf32>) permutation = [1, 0]
  %ec = tensor.empty() : tensor<32x64xf32>
  %r = linalg.matmul ins(%a, %rhs : tensor<32x31xf32>, tensor<31x64xf32>) outs(%ec : tensor<32x64xf32>) -> tensor<32x64xf32>
  return %r : tensor<32x64xf32>
}
// CHECK-LABEL: func.func @partial
// CHECK-SAME: tensor<64x31xf32>)
// CHECK: linalg.transpose

// Preserve the NK descriptor and read shared FP16 storage through WH indices.
func.func @shared_half(%a: tensor<32x32xf16>, %w: tensor<64x32xf16>, %row: index, %col: index)
    -> (tensor<32x64xf16>, f16) {
  %value = tensor.extract %w[%row, %col] : tensor<64x32xf16>
  %eb = tensor.empty() : tensor<32x64xf16>
  %rhs = linalg.transpose ins(%w : tensor<64x32xf16>) outs(%eb : tensor<32x64xf16>) permutation = [1, 0]
  %ec = tensor.empty() : tensor<32x64xf16>
  %r = linalg.matmul ins(%a, %rhs : tensor<32x32xf16>, tensor<32x64xf16>) outs(%ec : tensor<32x64xf16>) -> tensor<32x64xf16>
  return %r, %value : tensor<32x64xf16>, f16
}
// CHECK-LABEL: func.func @shared_half
// CHECK-SAME: tensor<64x32xf16>
// CHECK-NOT: hexkl.prepacked.wh
// CHECK: tensor.expand_shape{{.*}}into tensor<2x16x32x2xf16>
// CHECK: arith.shrui
// CHECK: arith.shrui
// CHECK: arith.andi
// CHECK: arith.andi
// CHECK: tensor.extract
// CHECK-NOT: linalg.transpose
// CHECK: linalg.matmul
// CHECK-SAME: rhs_prepacked_wh
// LOWER-LABEL: func.func @shared_half
// LOWER: hexkl.matmul
// LOWER-SAME: rhs_prepacked_wh
// PLAN-DAG: "shared_gather": true
// PLAN-DAG: "original_dtype": "float16"

// Only the packed caller changes; a separate RM caller keeps the old helper.
func.func private @take(%w: tensor<64x32xi8>, %row: index, %col: index) -> i8 {
  %v = tensor.extract %w[%row, %col] : tensor<64x32xi8>
  return %v : i8
}
func.func @shared_int8(%a: tensor<32x32xf32>, %w: tensor<64x32xi8>, %row: index, %col: index)
    -> (tensor<32x64xf32>, i8) {
  %value = func.call @take(%w, %row, %col) : (tensor<64x32xi8>, index, index) -> i8
  %ef = tensor.empty() : tensor<64x32xf32>
  %cast = linalg.map {arith.sitofp} ins(%w : tensor<64x32xi8>) outs(%ef : tensor<64x32xf32>)
  %eb = tensor.empty() : tensor<32x64xf32>
  %rhs = linalg.transpose ins(%cast : tensor<64x32xf32>) outs(%eb : tensor<32x64xf32>) permutation = [1, 0]
  %ec = tensor.empty() : tensor<32x64xf32>
  %r = linalg.matmul ins(%a, %rhs : tensor<32x32xf32>, tensor<32x64xf32>) outs(%ec : tensor<32x64xf32>) -> tensor<32x64xf32>
  return %r, %value : tensor<32x64xf32>, i8
}
func.func @rm_reader(%w: tensor<64x32xi8>, %row: index, %col: index) -> i8 {
  %v = func.call @take(%w, %row, %col) : (tensor<64x32xi8>, index, index) -> i8
  return %v : i8
}
// CHECK-LABEL: func.func private @take(
// CHECK-NOT: tensor.expand_shape
// CHECK: tensor.extract
// CHECK-LABEL: func.func @shared_int8
// CHECK-SAME: tensor<64x32xi8>
// CHECK-NOT: hexkl.prepacked.wh
// CHECK: call @take_hexkl_wh
// CHECK-NOT: linalg.map
// CHECK-NOT: linalg.transpose
// CHECK: linalg.matmul
// CHECK-SAME: rhs_prepacked_layout = "hexkl_wh"
// CHECK-LABEL: func.func @rm_reader
// CHECK: call @take(
// LOWER-LABEL: func.func @shared_int8
// LOWER: hexkl.matmul
// LOWER-SAME: rhs_prepacked_layout = "hexkl_wh"

func.func @unknown_reader(%a: tensor<32x32xf16>, %w: tensor<64x32xf16>)
    -> (tensor<32x64xf16>, tensor<64x32xf16>) {
  %eb = tensor.empty() : tensor<32x64xf16>
  %rhs = linalg.transpose ins(%w : tensor<64x32xf16>) outs(%eb : tensor<32x64xf16>) permutation = [1, 0]
  %ec = tensor.empty() : tensor<32x64xf16>
  %r = linalg.matmul ins(%a, %rhs : tensor<32x32xf16>, tensor<32x64xf16>) outs(%ec : tensor<32x64xf16>) -> tensor<32x64xf16>
  return %r, %w : tensor<32x64xf16>, tensor<64x32xf16>
}
// CHECK-LABEL: func.func @unknown_reader
// CHECK-SAME: tensor<64x32xf16>)
// CHECK: linalg.transpose
// CHECK-LABEL: func.func private @take_hexkl_wh
// CHECK: tensor.expand_shape{{.*}}into tensor<2x16x32x2xi8>
// CHECK: arith.shrui
// CHECK: arith.andi
// CHECK: tensor.extract
