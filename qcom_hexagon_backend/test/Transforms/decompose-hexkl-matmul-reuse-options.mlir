// RUN: linalg-hexagon-opt %s --pass-pipeline='builtin.module(func.func(decompose-hexkl-matmul))' | FileCheck %s --check-prefix=DEFAULT
// RUN: linalg-hexagon-opt %s --pass-pipeline='builtin.module(func.func(decompose-hexkl-matmul{runtime-reuse-schedule=legacy}))' | FileCheck %s --check-prefix=LEGACY
// RUN: linalg-hexagon-opt %s --pass-pipeline='builtin.module(func.func(decompose-hexkl-matmul{runtime-reuse-schedule=whole-a-single-strip}))' | FileCheck %s --check-prefixes=SINGLE,DYNAMIC,STRIDED,ALIAS,BUDGET
// RUN: linalg-hexagon-opt %s --pass-pipeline='builtin.module(func.func(decompose-hexkl-matmul{runtime-reuse-schedule=whole-a-grouped-panels}))' | FileCheck %s --check-prefix=GROUPED
// RUN: linalg-hexagon-opt %s --pass-pipeline='builtin.module(func.func(decompose-hexkl-matmul{runtime-reuse-schedule=whole-a-grouped-panels runtime-reuse-vtcm-budget-bytes=57344}))' | FileCheck %s --check-prefix=REDUCED
// RUN: linalg-hexagon-opt %s --pass-pipeline='builtin.module(func.func(decompose-hexkl-matmul{runtime-reuse-schedule=whole-a-grouped-panels runtime-reuse-vtcm-budget-bytes=49152}))' | FileCheck %s --check-prefix=TOO_SMALL
// RUN: not linalg-hexagon-opt %s --pass-pipeline='builtin.module(func.func(decompose-hexkl-matmul{runtime-reuse-vtcm-budget-bytes=0}))' 2>&1 | FileCheck %s --check-prefix=INVALID

// INVALID: runtime-reuse-vtcm-budget-bytes must be positive

func.func @static_allocs() {
  %lhs = memref.alloc() : memref<64x64xf16>
  %rhs = memref.alloc() : memref<64x96xf16>
  %out = memref.alloc() : memref<64x96xf32>
  hexkl.matmul ins(%lhs, %rhs : memref<64x64xf16>, memref<64x96xf16>)
               outs(%out : memref<64x96xf32>)
  return
}

// DEFAULT-LABEL: func.func @static_allocs
// DEFAULT: hexagonmem.alloc{{.*}}hexkl.runtime_reuse_schedule = "whole-a-single-strip"
// LEGACY-LABEL: func.func @static_allocs
// LEGACY-NOT: hexkl.runtime_reuse_schedule
// SINGLE-LABEL: func.func @static_allocs
// SINGLE: hexagonmem.alloc{{.*}}hexkl.runtime_reuse_schedule = "whole-a-single-strip"
// SINGLE: hexkl.micro_hmx_rm_to_wh_f16
// SINGLE: hexkl.micro_hmx_mm_f16
// GROUPED-LABEL: func.func @static_allocs
// GROUPED: arith.constant 65536 : index
// GROUPED: hexagonmem.alloc{{.*}}hexkl.runtime_reuse_schedule = "whole-a-grouped-panels"
// REDUCED-LABEL: func.func @static_allocs
// REDUCED: arith.constant 57344 : index
// Two strips per panel leave a one-strip tail in this three-strip matrix.
// REDUCED: arith.cmpi ult
// REDUCED: hexkl.micro_hmx_rm_to_wh_f16
// REDUCED: arith.cmpi ult
// REDUCED: hexkl.micro_hmx_mm_f16
// TOO_SMALL-LABEL: func.func @static_allocs
// TOO_SMALL: hexagonmem.alloc{{.*}}hexkl.runtime_reuse_fallback = "VTCM budget cannot hold a two-column-tile WH panel"

func.func @dynamic_args(%lhs: memref<?x?xf16>, %rhs: memref<?x?xf16>,
                        %out: memref<?x?xf32>) {
  hexkl.matmul ins(%lhs, %rhs : memref<?x?xf16>, memref<?x?xf16>)
               outs(%out : memref<?x?xf32>)
  return
}
// DYNAMIC-LABEL: func.func @dynamic_args
// DYNAMIC: hexagonmem.alloc{{.*}}hexkl.runtime_reuse_fallback = "requires static operand and output shapes"

func.func @strided_output(%lhs: memref<32x32xf16>, %rhs: memref<32x32xf16>,
                          %out: memref<32x32xf32, strided<[64, 1]>>) {
  hexkl.matmul ins(%lhs, %rhs : memref<32x32xf16>, memref<32x32xf16>)
               outs(%out : memref<32x32xf32, strided<[64, 1]>>)
  return
}
// STRIDED-LABEL: func.func @strided_output
// STRIDED: hexagonmem.alloc{{.*}}hexkl.runtime_reuse_fallback = "requires identity-layout row-major memrefs"

func.func @possibly_aliasing_args(%lhs: memref<64x64xf16>, %rhs: memref<64x96xf16>,
                                  %out: memref<64x96xf32>) {
  hexkl.matmul ins(%lhs, %rhs : memref<64x64xf16>, memref<64x96xf16>)
               outs(%out : memref<64x96xf32>)
  return
}
// ALIAS-LABEL: func.func @possibly_aliasing_args
// ALIAS: hexagonmem.alloc{{.*}}hexkl.runtime_reuse_fallback = "output may alias an input"

func.func @over_vtcm_budget() {
  %lhs = memref.alloc() : memref<1024x4096xf16>
  %rhs = memref.alloc() : memref<4096x32xf16>
  %out = memref.alloc() : memref<1024x32xf32>
  hexkl.matmul ins(%lhs, %rhs : memref<1024x4096xf16>, memref<4096x32xf16>)
               outs(%out : memref<1024x32xf32>)
  return
}
// BUDGET-LABEL: func.func @over_vtcm_budget
// BUDGET: hexagonmem.alloc{{.*}}hexkl.runtime_reuse_fallback = "full activation tiles exceed the conservative VTCM budget"
