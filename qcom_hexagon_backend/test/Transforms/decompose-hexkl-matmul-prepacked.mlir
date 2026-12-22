// RUN: split-file %s %t
// RUN: linalg-hexagon-opt %t/aliases.mlir --pass-pipeline='builtin.module(prepare-hexkl-matmul,func.func(decompose-hexkl-matmul{runtime-reuse-schedule=whole-a-single-strip}))' | FileCheck %s --check-prefix=ALIAS
// RUN: linalg-hexagon-opt %t/aliases.mlir --mlir-disable-threading --pass-pipeline='builtin.module(prepare-hexkl-matmul,func.func(decompose-hexkl-matmul{runtime-reuse-schedule=whole-a-single-strip}))' | FileCheck %s --check-prefix=ALIAS
// RUN: not linalg-hexagon-opt %t/aliases.mlir --pass-pipeline='builtin.module(func.func(decompose-hexkl-matmul))' 2>&1 | FileCheck %s --check-prefix=UNPREPARED
// RUN: linalg-hexagon-opt %t/tiles.mlir --pass-pipeline='builtin.module(prepare-hexkl-matmul,func.func(decompose-hexkl-matmul{runtime-reuse-schedule=whole-a-single-strip}))' | FileCheck %s --check-prefix=REUSE
// RUN: linalg-hexagon-opt %t/tiles.mlir --pass-pipeline='builtin.module(prepare-hexkl-matmul,func.func(decompose-hexkl-matmul{runtime-reuse-schedule=whole-a-grouped-panels}))' | FileCheck %s --check-prefix=REUSE
// RUN: linalg-hexagon-opt %t/tiles.mlir --pass-pipeline='builtin.module(prepare-hexkl-matmul,func.func(decompose-hexkl-matmul{runtime-reuse-schedule=legacy}))' | FileCheck %s --check-prefix=LEGACY

//--- aliases.mlir
// UNPREPARED: run prepare-hexkl-matmul immediately before nested decomposition

func.func private @forward(%a: memref<64x64xf16>) -> memref<64x64xf16> {
  %flat = memref.collapse_shape %a [[0, 1]] : memref<64x64xf16> into memref<4096xf16>
  %view = memref.expand_shape %flat [[0, 1]] output_shape [64, 64]
      : memref<4096xf16> into memref<64x64xf16>
  return %view : memref<64x64xf16>
}

func.func @forwarded_distinct(%b: memref<64x96xf16>) {
  %a = memref.alloc() : memref<64x64xf16>
  %forwarded = call @forward(%a) : (memref<64x64xf16>) -> memref<64x64xf16>
  %c = memref.alloc() : memref<64x96xf32>
  hexkl.matmul ins(%forwarded, %b : memref<64x64xf16>, memref<64x96xf16>)
      outs(%c : memref<64x96xf32>) {rhs_prepacked_wh}
  return
}
// ALIAS-LABEL: func.func @forwarded_distinct
// ALIAS: hexkl.runtime_reuse_schedule = "whole-a-single-strip"

func.func private @fresh() -> memref<64x64xf16> {
  %a = memref.alloc() : memref<64x64xf16>
  return %a : memref<64x64xf16>
}
func.func @returned_fresh_allocation(%b: memref<64x96xf16>) {
  %a = call @fresh() : () -> memref<64x64xf16>
  %c = memref.alloc() : memref<64x96xf32>
  hexkl.matmul ins(%a, %b : memref<64x64xf16>, memref<64x96xf16>)
      outs(%c : memref<64x96xf32>) {rhs_prepacked_wh}
  return
}
// ALIAS-LABEL: func.func @returned_fresh_allocation
// ALIAS: hexkl.runtime_reuse_schedule = "whole-a-single-strip"

func.func private @forward_rhs(%b: memref<64x96xf16>) -> memref<64x96xf16> {
  return %b : memref<64x96xf16>
}

func.func @forwarded_actual_alias() {
  %zero = arith.constant 0 : index
  %a = memref.alloc() : memref<64x64xf16>
  %storage = memref.alloc() : memref<24576xi8>
  %b = memref.view %storage[%zero][] : memref<24576xi8> to memref<64x96xf16>
  %c = memref.view %storage[%zero][] : memref<24576xi8> to memref<64x96xf32>
  %forwarded = call @forward_rhs(%b) : (memref<64x96xf16>) -> memref<64x96xf16>
  hexkl.matmul ins(%a, %forwarded : memref<64x64xf16>, memref<64x96xf16>)
      outs(%c : memref<64x96xf32>) {rhs_prepacked_wh}
  return
}
// ALIAS-LABEL: func.func @forwarded_actual_alias
// ALIAS: hexkl.runtime_reuse_fallback = "output may alias an input"

func.func private @unknown(memref<64x64xf16>) -> memref<64x64xf16>
func.func @unknown_call_result(%a: memref<64x64xf16>, %b: memref<64x96xf16>) {
  %forwarded = call @unknown(%a) : (memref<64x64xf16>) -> memref<64x64xf16>
  %c = memref.alloc() : memref<64x96xf32>
  hexkl.matmul ins(%forwarded, %b : memref<64x64xf16>, memref<64x96xf16>)
      outs(%c : memref<64x96xf32>) {rhs_prepacked_wh}
  return
}
// ALIAS-LABEL: func.func @unknown_call_result
// ALIAS: hexkl.runtime_reuse_fallback = "output may alias an input"

func.func private @different_returns(%choose: i1, %a: memref<64x64xf16>,
                                    %b: memref<64x64xf16>) -> memref<64x64xf16> {
  cf.cond_br %choose, ^left, ^right
^left:
  return %a : memref<64x64xf16>
^right:
  return %b : memref<64x64xf16>
}
func.func @ambiguous_forwarding(%choose: i1, %a: memref<64x64xf16>,
                              %other: memref<64x64xf16>, %b: memref<64x96xf16>) {
  %forwarded = call @different_returns(%choose, %a, %other)
      : (i1, memref<64x64xf16>, memref<64x64xf16>) -> memref<64x64xf16>
  %c = memref.alloc() : memref<64x96xf32>
  hexkl.matmul ins(%forwarded, %b : memref<64x64xf16>, memref<64x96xf16>)
      outs(%c : memref<64x96xf32>) {rhs_prepacked_wh}
  return
}
// ALIAS-LABEL: func.func @ambiguous_forwarding
// ALIAS: hexkl.runtime_reuse_fallback = "output may alias an input"

func.func private @single(%a: memref<32x32xf16>, %b: memref<32x32xf16>,
                         %out: memref<32x32xf32>) {
  hexkl.matmul ins(%a, %b : memref<32x32xf16>, memref<32x32xf16>)
      outs(%out : memref<32x32xf32>)
  return
}
// ALIAS-LABEL: func.func private @single
// ALIAS: hexkl.runtime_reuse_schedule = "whole-a-single-strip"

func.func @single_caller(%a: memref<32x32xf16>, %b: memref<32x32xf16>) {
  %out = memref.alloc() : memref<32x32xf32>
  call @single(%a, %b, %out) : (memref<32x32xf16>, memref<32x32xf16>, memref<32x32xf32>) -> ()
  memref.dealloc %out : memref<32x32xf32>
  return
}

func.func private @multiple(%a: memref<32x32xf16>, %b: memref<32x32xf16>,
                           %out: memref<32x32xf32>) {
  hexkl.matmul ins(%a, %b : memref<32x32xf16>, memref<32x32xf16>)
      outs(%out : memref<32x32xf32>)
  return
}
// ALIAS-LABEL: func.func private @multiple
// ALIAS-NOT: hexkl.runtime_reuse_schedule
// ALIAS: return

func.func @multiple_callers(%a: memref<32x32xf16>, %b: memref<32x32xf16>,
                          %out: memref<32x32xf32>) {
  call @multiple(%a, %b, %out) : (memref<32x32xf16>, memref<32x32xf16>, memref<32x32xf32>) -> ()
  call @multiple(%a, %b, %out) : (memref<32x32xf16>, memref<32x32xf16>, memref<32x32xf32>) -> ()
  return
}

//--- tiles.mlir
// Distinct allocations prove that reordering cannot overwrite an input.
func.func @packed_f16() {
  %a = memref.alloc() : memref<64x64xf16>
  %b = memref.alloc() : memref<64x96xf16>
  %c = memref.alloc() : memref<64x96xf32>
  hexkl.matmul ins(%a, %b : memref<64x64xf16>, memref<64x96xf16>)
               outs(%c : memref<64x96xf32>) {rhs_prepacked_wh}
  return
}
// REUSE-LABEL: func.func @packed_f16
// REUSE: hexkl.runtime_reuse_schedule
// REUSE: memref.copy
// REUSE-NOT: hexkl.micro_hmx_rm_to_wh_f16
// REUSE: hexkl.micro_hmx_mm_f16
// LEGACY-LABEL: func.func @packed_f16
// LEGACY-NOT: hexkl.runtime_reuse_schedule
// LEGACY: memref.copy
// LEGACY-NOT: hexkl.micro_hmx_rm_to_wh_f16
// LEGACY: hexkl.micro_hmx_mm_f16

func.func @packed_i8() {
  %a = memref.alloc() : memref<64x64xf16>
  %b = memref.alloc() : memref<64x96xi8>
  %c = memref.alloc() : memref<64x96xf32>
  hexkl.matmul ins(%a, %b : memref<64x64xf16>, memref<64x96xi8>)
               outs(%c : memref<64x96xf32>) {
                 rhs_prepacked_wh, rhs_prepacked_layout = "hexkl_wh"
               }
  return
}
// REUSE-LABEL: func.func @packed_i8
// REUSE: hexkl.runtime_reuse_schedule
// REUSE: arith.extsi
// REUSE: arith.sitofp
// REUSE-NOT: hexkl.micro_hmx_rm_to_wh_f16
// REUSE: hexkl.micro_hmx_mm_f16
// LEGACY-LABEL: func.func @packed_i8
// LEGACY-NOT: hexkl.runtime_reuse_schedule
// LEGACY: arith.extsi
// LEGACY: arith.sitofp
// LEGACY-NOT: hexkl.micro_hmx_rm_to_wh_f16
// LEGACY: hexkl.micro_hmx_mm_f16

// A conservative alias fallback must still load WH, never repack it.
func.func @packed_alias_fallback(%a: memref<64x64xf16>,
                                %b: memref<64x96xf16>,
                                %c: memref<64x96xf32>) {
  hexkl.matmul ins(%a, %b : memref<64x64xf16>, memref<64x96xf16>)
               outs(%c : memref<64x96xf32>) {rhs_prepacked_wh}
  return
}
// REUSE-LABEL: func.func @packed_alias_fallback
// REUSE: hexkl.runtime_reuse_fallback = "output may alias an input"
// REUSE: memref.copy
// REUSE-NOT: hexkl.micro_hmx_rm_to_wh_f16
// REUSE: hexkl.micro_hmx_mm_f16
