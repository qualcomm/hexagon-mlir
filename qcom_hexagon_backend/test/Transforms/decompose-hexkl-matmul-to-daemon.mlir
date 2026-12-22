// RUN: linalg-hexagon-opt %s -split-input-file \
// RUN:   --pass-pipeline='builtin.module(func.func(inject-hmx-thread-id-arg,inject-hmx-vtcm-base-arg,inject-hmx-queue-arg,decompose-hexkl-matmul-to-daemon))' \
// RUN:   | FileCheck %s
// RUN: linalg-hexagon-opt %s -split-input-file \
// RUN:   --pass-pipeline='builtin.module(func.func(inject-hmx-thread-id-arg,inject-hmx-vtcm-base-arg,inject-hmx-queue-arg,decompose-hexkl-matmul-to-daemon))' \
// RUN:   | FileCheck %s --check-prefix=NOACC
// RUN: linalg-hexagon-opt %s -split-input-file \
// RUN:   --pass-pipeline='builtin.module(func.func(inject-hmx-thread-id-arg,inject-hmx-vtcm-base-arg,inject-hmx-queue-arg,decompose-hexkl-matmul-to-daemon{hmx-vtcm-budget-bytes=262144}))' \
// RUN:   | FileCheck %s --check-prefix=BUDGET256
// RUN: linalg-hexagon-opt %s -split-input-file \
// RUN:   --pass-pipeline='builtin.module(func.func(inject-hmx-thread-id-arg,inject-hmx-vtcm-base-arg,inject-hmx-queue-arg,decompose-hexkl-matmul-to-daemon{hmx-n32-group-limit=4}))' \
// RUN:   | FileCheck %s --check-prefix=GROUP4
// RUN: linalg-hexagon-opt %s -split-input-file \
// RUN:   --pass-pipeline='builtin.module(func.func(inject-hmx-thread-id-arg,inject-hmx-vtcm-base-arg,inject-hmx-queue-arg,decompose-hexkl-matmul-to-daemon{hmx-n32-group-limit=1}))' \
// RUN:   | FileCheck %s --check-prefix=F16N
// RUN: linalg-hexagon-opt %s -split-input-file \
// RUN:   --pass-pipeline='builtin.module(func.func(inject-hmx-thread-id-arg,inject-hmx-vtcm-base-arg,inject-hmx-queue-arg,decompose-hexkl-matmul-to-daemon{hmx-vtcm-budget-bytes=262144}))' \
// RUN:   | FileCheck %s --check-prefix=F16KN
// RUN: linalg-hexagon-opt %s -split-input-file \
// RUN:   --pass-pipeline='builtin.module(func.func(inject-hmx-thread-id-arg,inject-hmx-vtcm-base-arg,inject-hmx-queue-arg,decompose-hexkl-matmul-to-daemon))' \
// RUN:   | FileCheck %s --check-prefix=F16OUT

// decompose-hexkl-matmul-to-daemon lowers hexkl.matmul into WORKER-side layout
// ops plus hexkl.micro_hmx_dispatch (one K=32 job) and one per-output-tile
// hexkl.micro_hmx_wait_idle.  The single HMX daemon thread owns the
// accumulator, so the worker IR must NOT contain setup_acc_read / acc_clear /
// mm / acc_read, and must NOT allocate VTCM: it uses the injected global VTCM
// base instead.  The three inject passes run first so the func tail is
// [..., %tid: i32, %vtcm: memref<?xi8, 1>, %queue: !llvm.ptr] with the matching
// hexkl_hmx.vtcm_base_arg / hexkl_hmx.{thread_id,queue}_arg func attrs the pass
// reads.  Exact VTCM offset values are validated by the end-to-end numeric diff
// against hexKLMode="micro"; here we lock the op sequence, nesting, and types.

// -----

// Static single tile (32x32x32), kTiles == 1.
func.func @test_single_tile(%lhs: memref<32x32xf16>,
                            %rhs: memref<32x32xf16>,
                            %out: memref<32x32xf32>) {
  hexkl.matmul ins(%lhs, %rhs : memref<32x32xf16>, memref<32x32xf16>)
               outs(%out : memref<32x32xf32>)
  return
}

// CHECK-LABEL: func.func @test_single_tile
// Injected trailing args: thread-id (i32), VTCM base (memref), HMX queue (ptr).
// CHECK-SAME:  i32
// CHECK-SAME:  memref<?xi8, 1 : i32>
// CHECK-SAME:  !llvm.ptr
// Static F16 planning keeps full K and N resident here and uses the configured
// per-worker budget. Activation preparation fuses DDR loading with AH layout.
// CHECK-DAG:   arith.constant 2048 : i32
// CHECK-DAG:   arith.constant 524288 : i32
// Full-K weight preparation precedes M-row activation preparation.
// CHECK:       hexkl.micro_hmx_rm_to_wh_f16
// CHECK:       hexkl.pack_activation_k_f16
// CHECK:             hexkl.micro_hmx_dispatch({{.*}}) : !llvm.ptr, i32, i32, i32, i32, i32, i1, i1 {job_kind = "f16"}
// The output is converted and stored after the N-output group completes.
// CHECK:       hexkl.micro_hmx_wait_idle({{.*}}) : !llvm.ptr, i32
// CHECK:       hexkl.unpack_accumulator_f16_to_f32
// CHECK-NOT:   hexkl.micro_hmx_ah_to_rm_f16
// CHECK-NOT:   hexkl.micro_hmx_copy_f16_to_f32_submatrix
// CHECK-LABEL: func.func @test_f16_result
// CHECK:       hexkl.micro_hmx_ah_to_rm_f16
// CHECK:       hexkl.copy_f16_tile

// Worker never touches the HMX accumulator and never allocates VTCM.
// NOACC-LABEL: func.func @test_single_tile
// NOACC-NOT:   hexagonmem.alloc
// NOACC-NOT:   hexkl.micro_hmx_setup_acc_read_f16
// NOACC-NOT:   hexkl.micro_hmx_acc_clear_f16
// NOACC-NOT:   hexkl.micro_hmx_mm_f16
// NOACC-NOT:   hexkl.micro_hmx_acc_read_f16

// F16OUT-LABEL: func.func @test_f16_result
// F16OUT:       hexkl.copy_f16_tile

func.func @test_f16_result(%lhs: memref<32x32xf16>,
                            %rhs: memref<32x32xf16>,
                            %out: memref<32x32xf16>) {
  hexkl.matmul ins(%lhs, %rhs : memref<32x32xf16>, memref<32x32xf16>)
               outs(%out : memref<32x32xf16>)
  return
}

// -----

// Five K32 tiles are packed as one complete activation stripe.
func.func @test_f16_five_k32_tiles(%lhs: memref<32x160xf16>,
                                   %rhs: memref<160x32xf16>,
                                  %out: memref<32x32xf32>) {
  hexkl.matmul ins(%lhs, %rhs : memref<32x160xf16>, memref<160x32xf16>)
               outs(%out : memref<32x32xf32>)
  return
}

// CHECK-LABEL: func.func @test_f16_five_k32_tiles
// CHECK-DAG:     arith.constant 5 : i32
// CHECK-COUNT-1: hexkl.pack_activation_k_f16

// -----

func.func @test_f16_nstreamed(%lhs: memref<64x128xf16>,
                              %rhs: memref<128x64xf16>,
                              %out: memref<64x64xf32>) {
  hexkl.matmul ins(%lhs, %rhs : memref<64x128xf16>, memref<128x64xf16>)
               outs(%out : memref<64x64xf32>)
  return
}

// F16N-LABEL: func.func @test_f16_nstreamed
// F16N:       hexkl.micro_hmx_rm_to_wh_f16
// F16N:       hexkl.pack_activation_k_f16
// F16N:       hexkl.micro_hmx_dispatch({{.*}}) : !llvm.ptr, i32, i32, i32, i32, i32, i1, i1 {job_kind = "f16"}
// F16N:       hexkl.micro_hmx_wait_idle
// F16N:       hexkl.unpack_accumulator_f16_to_f32

// -----

func.func @test_f16_kn_streamed(%lhs: memref<32x4096xf16>,
                                %rhs: memref<4096x64xf16>,
                                %out: memref<32x64xf32>) {
  hexkl.matmul ins(%lhs, %rhs : memref<32x4096xf16>, memref<4096x64xf16>)
               outs(%out : memref<32x64xf32>)
  return
}

// F16KN-LABEL: func.func @test_f16_kn_streamed
// F16KN:       hexkl.pack_activation_k_f16
// F16KN:       hexkl.micro_hmx_rm_to_wh_f16
// F16KN:       hexkl.micro_hmx_dispatch({{.*}}) : !llvm.ptr, i32, i32, i32, i32, i32, i1, i1 {job_kind = "f16"}
// F16KN:       hexkl.micro_hmx_wait_idle
// F16KN:       hexkl.unpack_accumulator_f16_to_f32

// -----

// Fully dynamic shapes: pass must still emit dispatch/wait_idle, no accumulator.
func.func @test_dynamic(%lhs: memref<?x?xf16>,
                        %rhs: memref<?x?xf16>,
                        %out: memref<?x?xf32>) {
  hexkl.matmul ins(%lhs, %rhs : memref<?x?xf16>, memref<?x?xf16>)
               outs(%out : memref<?x?xf32>)
  return
}

// CHECK-LABEL: func.func @test_dynamic
// CHECK-SAME:  i32
// CHECK-SAME:  memref<?xi8, 1 : i32>
// CHECK-SAME:  !llvm.ptr
// Dynamic f16 keeps the legacy ring layout inside the 512 KiB worker
// slice; the ring index is still kt & 7 (a mask, not a mod).
// CHECK-DAG:   arith.constant 7 : i32
// CHECK-DAG:   arith.constant 524288 : i32
// CHECK:       arith.andi %{{.*}}, %c7_i32
// CHECK:       hexkl.micro_hmx_dispatch({{.*}}) : !llvm.ptr, i32, i32, i32, i32, i32, i1, i1 {job_kind = "f16"}
// CHECK:       hexkl.micro_hmx_wait_idle({{.*}}) : !llvm.ptr, i32
// CHECK:       hexkl.unpack_accumulator_f16_to_f32

// NOACC-LABEL: func.func @test_dynamic
// NOACC-NOT:   hexkl.micro_hmx_setup_acc_read_f16
// NOACC-NOT:   hexkl.micro_hmx_acc_clear_f16
// NOACC-NOT:   hexkl.micro_hmx_mm_f16
// NOACC-NOT:   hexkl.micro_hmx_acc_read_f16

// -----

// Static deep-K (32x256x32), kTiles == 8. Full K remains resident, with the
// consecutive K32 tiles issued as one deep-mode daemon job.
func.func @test_deep_k(%lhs: memref<32x256xf16>,
                       %rhs: memref<256x32xf16>,
                       %out: memref<32x32xf32>) {
  hexkl.matmul ins(%lhs, %rhs : memref<32x256xf16>, memref<256x32xf16>)
               outs(%out : memref<32x32xf32>)
  return
}

// CHECK-LABEL: func.func @test_deep_k
// CHECK-SAME:  i32
// CHECK-SAME:  memref<?xi8, 1 : i32>
// CHECK-SAME:  !llvm.ptr
// Full K is packed by one activation helper call before deep-mode dispatch.
// CHECK:       hexkl.micro_hmx_rm_to_wh_f16
// CHECK:       hexkl.pack_activation_k_f16({{.*}}, %c0_i32, %c8_i32, %c32_i32, %c256_i32)
// CHECK:       hexkl.micro_hmx_dispatch({{.*}}) : !llvm.ptr, i32, i32, i32, i32, i32, i1, i1 {job_kind = "f16"}
// CHECK:       hexkl.micro_hmx_wait_idle({{.*}}) : !llvm.ptr, i32

// NOACC-LABEL: func.func @test_deep_k
// NOACC-NOT:   hexagonmem.alloc
// NOACC-NOT:   hexkl.micro_hmx_setup_acc_read_f16
// NOACC-NOT:   hexkl.micro_hmx_acc_clear_f16
// NOACC-NOT:   hexkl.micro_hmx_mm_f16
// NOACC-NOT:   hexkl.micro_hmx_acc_read_f16

// -----

// Full K and full N fit: the pass prepares activation K tiles once per M tile,
// prepares the complete weight panel, and reuses both across the four N32
// output tiles. M=128 is split into two physical 64-row work tiles.
func.func @test_u8i8_full_resident(%lhs: memref<128x256xi8>,
                                   %rhs: memref<256x128xi8>,
                                   %out: memref<128x128xi32>) {
  hexkl.matmul ins(%lhs, %rhs : memref<128x256xi8>, memref<256x128xi8>)
               outs(%out : memref<128x128xi32>)
  return
}

// CHECK-LABEL: func.func @test_u8i8_full_resident
// CHECK-SAME: hexkl_hmx.vtcm_per_instance_bytes = 524288 : i64
// CHECK-DAG:   arith.constant 64 : index
// All four N32 x eight K32 weights are prepared before the M loop.
// CHECK:       hexkl.pack_weight_kn_i8
// CHECK:       scf.for %{{.*}} = %{{.*}} to %{{.*}} step %c64 {
// Activation preparation is one call for the complete K stripe.
// CHECK:         hexkl.pack_activation_k_u8
// Single panel: no outer N-panel loop.
// CHECK:         scf.for %{{.*}} = %c0 to %c4 step %c1 {
// CHECK:           hexkl.micro_hmx_dispatch
// CHECK:           hexkl.micro_hmx_wait_idle
// CHECK:           hexkl.unpack_accumulator_n_i32
// U8I8-LABEL: func.func @test_u8i8_full_resident
// U8I8:       hexkl.pack_activation_k_u8({{.*}}, %c256_i32)
// NOACC-LABEL: func.func @test_u8i8_full_resident
// NOACC-NOT:   hexagonmem.alloc
// NOACC-NOT:   hexkl.micro_hmx_acc_clear_int32
// NOACC-NOT:   hexkl.micro_hmx_mm_u8i8
// NOACC-NOT:   hexkl.micro_hmx_rm_to_ah
// NOACC-NOT:   hexkl.micro_hmx_ah_to_rm

// When full activation K does not fit, stream the largest whole-tile K window.
// K=12288 gives 384 physical K tiles, processed in six 64-tile K windows.
// Retain the widest fitting 38-N32 output panel and store it after the K sweep.
func.func @test_u8i8_window_k(%lhs: memref<64x12288xi8>,
                              %rhs: memref<12288x1536xi8>,
                              %out: memref<64x1536xi32>) {
  hexkl.matmul ins(%lhs, %rhs : memref<64x12288xi8>, memref<12288x1536xi8>)
               outs(%out : memref<64x1536xi32>)
  return
}

// CHECK-LABEL: func.func @test_u8i8_window_k
// CHECK-SAME: hexkl_hmx.vtcm_per_instance_bytes = 524288 : i64
// CHECK:       scf.for %{{.*}} = %{{.*}} to %c64 step %c64 {
// CHECK:         scf.for %{{.*}} = %c0 to %c2 step %c1 {
// CHECK:           scf.for %{{.*}} = %c0 to %{{.*}} step %c1 {
// CHECK:             scf.for %{{.*}} = %c0 to %c384 step %c64 {
// CHECK:           arith.minui
// CHECK:           hexkl.pack_activation_k_u8
// CHECK:           hexkl.pack_weight_kn_i8
// CHECK:           hexkl.micro_hmx_dispatch
// CHECK:           hexkl.micro_hmx_wait_idle
// CHECK:         }
// CHECK:         hexkl.unpack_accumulator_n_i32
// U8I8-LABEL: func.func @test_u8i8_window_k
// U8I8:       scf.for %{{.*}} = %c0 to %c384 step %c64 {
// U8I8:         hexkl.pack_activation_k_u8({{.*}}, %c12288_i32)
// NOACC-LABEL: func.func @test_u8i8_window_k
// NOACC-NOT:   hexagonmem.alloc
// NOACC-NOT:   hexkl.micro_hmx_acc_clear_int32
// NOACC-NOT:   hexkl.micro_hmx_mm_u8i8

// 180 K32 tiles require three deep dispatches; the last window contains 52.
// Keep both N32 outputs in the group while each owns the accumulator through K.
func.func @test_u8i8_partial_k_window(%lhs: memref<64x5760xi8>,
                                     %rhs: memref<5760x64xi8>,
                                     %out: memref<64x64xi32>) {
  hexkl.matmul ins(%lhs, %rhs : memref<64x5760xi8>, memref<5760x64xi8>)
               outs(%out : memref<64x64xi32>)
  return
}

// CHECK-LABEL: func.func @test_u8i8_partial_k_window
// CHECK:       scf.for %{{.*}} = %c0 to %c180 step %c64 {
// CHECK:         arith.minui
// CHECK:         hexkl.pack_activation_k_u8
// CHECK:         hexkl.pack_weight_kn_i8
// CHECK:         hexkl.micro_hmx_dispatch
// CHECK:         hexkl.micro_hmx_wait_idle
// CHECK:       hexkl.unpack_accumulator_n_i32
// U8I8-LABEL: func.func @test_u8i8_partial_k_window
// U8I8:       hexkl.pack_activation_k_u8({{.*}}, %c5760_i32)
// NOACC-LABEL: func.func @test_u8i8_partial_k_window
// NOACC-NOT:   hexagonmem.alloc
// NOACC-NOT:   hexkl.micro_hmx_acc_clear_int32
// NOACC-NOT:   hexkl.micro_hmx_mm_u8i8

// Full K fits and the complete five-tile N output fits the budget. Convert the
// full 64x160 result after all five N32 jobs complete.
func.func @test_u8i8_reduce_n(%lhs: memref<128x1536xi8>,
                              %rhs: memref<1536x160xi8>,
                              %out: memref<128x160xi32>) {
  hexkl.matmul ins(%lhs, %rhs : memref<128x1536xi8>, memref<1536x160xi8>)
               outs(%out : memref<128x160xi32>)
  return
}

// CHECK-LABEL: func.func @test_u8i8_reduce_n
// All five weight tiles are prepared across K before M tiling.
// CHECK:       hexkl.pack_weight_kn_i8
// CHECK:       scf.for %{{.*}} = %{{.*}} to %c128 step %c64 {
// CHECK:         hexkl.pack_activation_k_u8
// Single panel: the tile loop directly dispatches all five N32 tiles.
// CHECK:           scf.for %{{.*}} = %c0 to %c5 step %c1 {
// CHECK:           hexkl.micro_hmx_dispatch
// CHECK:           hexkl.micro_hmx_wait_idle
// CHECK:         hexkl.unpack_accumulator_n_i32({{.*}}%c5_i32
// NOACC-LABEL: func.func @test_u8i8_reduce_n
// NOACC-NOT:   hexagonmem.alloc
// NOACC-NOT:   hexkl.micro_hmx_acc_clear_int32
// NOACC-NOT:   hexkl.micro_hmx_mm_u8i8

// All KxN weights and the complete output tile fit the 512 KiB budget. Retain
// all 16 N32 accumulator tiles per M64 chunk, then convert once.
func.func @test_u8i8_full_weights(%lhs: memref<2048x256xi8>,
                                 %rhs: memref<256x512xi8>,
                                 %out: memref<2048x512xi32>) {
  hexkl.matmul ins(%lhs, %rhs : memref<2048x256xi8>, memref<256x512xi8>)
               outs(%out : memref<2048x512xi32>)
  return
}

// CHECK-LABEL: func.func @test_u8i8_full_weights
// All 16 N32 x 8 K32 weight tiles are prepared before the M loop.
// CHECK:       hexkl.pack_weight_kn_i8
// CHECK:       scf.for %{{.*}} = %c0 to %c2048 step %c64
// CHECK:         hexkl.pack_activation_k_u8
// Full N is one panel; all 16 N32 tiles dispatch before conversion.
// Single panel: no outer N-panel loop; the tile loop dispatches full N.
// CHECK:         scf.for %{{.*}} = %c0 to %c16 step %c1 {
// CHECK:           hexkl.micro_hmx_dispatch
// CHECK:         hexkl.micro_hmx_wait_idle
// CHECK:         hexkl.unpack_accumulator_n_i32({{.*}}%c16_i32
// NOACC-LABEL: func.func @test_u8i8_full_weights
// NOACC-NOT:   hexagonmem.alloc
// NOACC-NOT:   hexkl.micro_hmx_acc_clear_int32
// NOACC-NOT:   hexkl.micro_hmx_mm_u8i8

// Keep full K resident and retain the largest group whose complete weight set
// and output stripe both fit. The 48 N32 tiles form nine groups of five and a
// final group of three; each group's weights are prepared once before M tiling.
func.func @test_u8i8_panel_weights_resident(%lhs: memref<128x2048xi8>,
                                           %rhs: memref<2048x1536xi8>,
                                           %out: memref<128x1536xi32>) {
  hexkl.matmul ins(%lhs, %rhs : memref<128x2048xi8>, memref<2048x1536xi8>)
               outs(%out : memref<128x1536xi32>)
  return
}

// CHECK-LABEL: func.func @test_u8i8_panel_weights_resident
// The outer 10-group loop stages up to five N32 weight tiles before the M loop.
// CHECK:       scf.for %{{.*}} = %c0 to %c10 step %c1 {
// CHECK:         [[GROUP_START:%.*]] = arith.muli %{{.*}}, %c5 : index
// CHECK:         [[GROUP_REMAINING:%.*]] = arith.subi %c48, [[GROUP_START]] : index
// CHECK:         [[GROUP_TILES:%.*]] = arith.minui [[GROUP_REMAINING]], %c5 : index
// CHECK:         hexkl.pack_weight_kn_i8
// CHECK:         scf.for %{{.*}} = %{{.*}} to %c128 step %c64 {
// CHECK:           hexkl.pack_activation_k_u8
// CHECK:           scf.for %{{.*}} = %c0 to [[GROUP_TILES]] step %c1 {
// CHECK:             hexkl.micro_hmx_dispatch
// CHECK:             hexkl.micro_hmx_wait_idle
// CHECK:           arith.index_cast [[GROUP_TILES]] : index to i32
// CHECK:           hexkl.unpack_accumulator_n_i32
// NOACC-LABEL: func.func @test_u8i8_panel_weights_resident
// NOACC-NOT:   hexagonmem.alloc
// NOACC-NOT:   hexkl.micro_hmx_acc_clear_int32
// NOACC-NOT:   hexkl.micro_hmx_mm_u8i8

// A 256 KiB compile-time budget changes both the selected N-group width and
// the per-worker slice stride consumed by generated worker offsets.
// BUDGET256-LABEL: func.func @test_u8i8_window_k
// BUDGET256-SAME: hexkl_hmx.vtcm_per_instance_bytes = 262144 : i64
// Full 64-tile K windows remain, while the output group shrinks to eight tiles.
// BUDGET256:       scf.for %{{.*}} = %c0 to %c6 step %c1 {
// BUDGET256:         scf.for %{{.*}} = %c0 to %c8 step %c1 {
// BUDGET256:           scf.for %{{.*}} = %c0 to %c384 step %c64 {
// BUDGET256:             hexkl.micro_hmx_dispatch
// BUDGET256-LABEL: func.func @test_u8i8_full_weights
// BUDGET256-SAME: hexkl_hmx.vtcm_per_instance_bytes = 262144 : i64
// BUDGET256:       scf.for %{{.*}} = %c0 to %c2 step %c1 {
// BUDGET256:         arith.minui
// BUDGET256:         hexkl.pack_weight_kn_i8
// BUDGET256:         scf.for %{{.*}} = %{{.*}} to %c2048 step %c64 {
// BUDGET256:           hexkl.micro_hmx_dispatch
// A group limit can force smaller N groups without changing the 512 KiB budget.
// GROUP4-LABEL: func.func @test_u8i8_full_weights
// GROUP4-SAME: hexkl_hmx.vtcm_per_instance_bytes = 524288 : i64
// GROUP4:       scf.for %{{.*}} = %c0 to %c4 step %c1 {
// GROUP4:         hexkl.pack_weight_kn_i8
// GROUP4:         scf.for %{{.*}} = %{{.*}} to %c2048 step %c64 {
// GROUP4:           hexkl.micro_hmx_dispatch
