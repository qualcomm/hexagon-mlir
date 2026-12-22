// RUN: linalg-hexagon-opt %s --pass-pipeline='builtin.module(func.func(decompose-hexkl-matmul{activation-scale-file=%S/decompose-hexkl-matmul-output-scale.json}))' | FileCheck %s --check-prefix=SCALED
// RUN: linalg-hexagon-opt %s --pass-pipeline='builtin.module(func.func(decompose-hexkl-matmul))' | FileCheck %s --check-prefix=UNSCALED
// RUN: not linalg-hexagon-opt %s --pass-pipeline='builtin.module(func.func(decompose-hexkl-matmul{activation-scale-file=%s}))' 2>&1 | FileCheck %s --check-prefix=INVALID

// INVALID: error: DecomposeHexKLMatmul: failed to parse JSON scale file:

// The calibrated FP32 output must be copied from the f16 HMX tile before the
// scale is applied. M=33, N=35 checks non-multiple-of-32 output tails.
func.func @__outlined_generic_144(%lhs: memref<33x64xf16>,
                                  %rhs: memref<64x35xf16>,
                                  %out: memref<33x35xf32>) {
  hexkl.matmul ins(%lhs, %rhs : memref<33x64xf16>, memref<64x35xf16>)
               outs(%out : memref<33x35xf32>)
  return
}

func.func @unscaled(%lhs: memref<33x64xf16>,
                    %rhs: memref<64x35xf16>,
                    %out: memref<33x35xf32>) {
  hexkl.matmul ins(%lhs, %rhs : memref<33x64xf16>, memref<64x35xf16>)
               outs(%out : memref<33x35xf32>)
  return
}

// SCALED-LABEL: func.func @__outlined_generic_144
// SCALED:       hexkl.micro_hmx_copy_submatrix_to_f16
// SCALED:       vector.transfer_read {{.*}} : {{.*}}, vector<32xf16>
// SCALED:       arith.mulf {{.*}} : vector<32xf16>
// SCALED:       vector.transfer_write {{.*}} : vector<32xf16>, {{.*}}
// SCALED:       hexkl.micro_hmx_rm_to_ah_f16
// SCALED:       hexkl.micro_hmx_ah_to_rm_f16
// SCALED-NOT:   vector.transfer_read
// SCALED:       hexkl.micro_hmx_copy_f16_to_f32_submatrix
// SCALED:       vector.transfer_read {{.*}} : memref<33x35xf32>, vector<32xf32>
// SCALED:       arith.mulf {{.*}} : vector<32xf32>
// SCALED:       vector.transfer_write {{.*}} : vector<32xf32>, memref<33x35xf32>
// SCALED:       hexagonmem.dealloc
// SCALED:       return

// A scale-1 entry is a no-op, even when a scale file is present.
// SCALED-LABEL: func.func @unscaled
// SCALED-NOT:   vector.transfer_read
// SCALED:       hexagonmem.dealloc
// SCALED:       return

// UNSCALED-LABEL: func.func @__outlined_generic_144
// UNSCALED:       hexkl.micro_hmx_ah_to_rm_f16
// UNSCALED:       hexkl.micro_hmx_copy_f16_to_f32_submatrix
// UNSCALED-NOT:   vector.transfer_read
// UNSCALED:       hexagonmem.dealloc
// UNSCALED:       return
