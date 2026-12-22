// RUN: linalg-hexagon-opt %s --pass-pipeline='builtin.module(func.func(decompose-hexkl-matmul{activation-scale-file=%S/decompose-hexkl-matmul-output-scale.json}))' | FileCheck %s
// RUN: linalg-hexagon-opt %s --pass-pipeline='builtin.module(func.func(decompose-hexkl-matmul{activation-scale-file=%S/decompose-hexkl-matmul-output-scale.json runtime-reuse-schedule=whole-a-grouped-panels}))' | FileCheck %s

// Distinct allocations permit reuse. Include partial M/N tiles and more than
// one N tile. Input scaling precedes AH packing; output restoration follows
// FP32 widening on both default single-strip and grouped schedules.
func.func @__outlined_generic_144() {
  %a = memref.alloc() : memref<33x64xf16>
  %b = memref.alloc() : memref<64x35xf16>
  %c = memref.alloc() : memref<33x35xf32>
  hexkl.matmul ins(%a, %b : memref<33x64xf16>, memref<64x35xf16>)
               outs(%c : memref<33x35xf32>)
  return
}

// CHECK-LABEL: func.func @__outlined_generic_144
// CHECK: hexagonmem.alloc{{.*}}hexkl.runtime_reuse_schedule
// CHECK: hexkl.micro_hmx_copy_submatrix_to_f16
// CHECK: arith.mulf {{.*}} : vector<32xf16>
// CHECK: hexkl.micro_hmx_rm_to_ah_f16
// CHECK: hexkl.micro_hmx_mm_f16
// CHECK: hexkl.micro_hmx_ah_to_rm_f16
// CHECK-NOT: arith.mulf
// CHECK: hexkl.micro_hmx_copy_f16_to_f32_submatrix
// CHECK: arith.mulf {{.*}} : vector<32xf32>
// CHECK: hexagonmem.dealloc
// CHECK: return
