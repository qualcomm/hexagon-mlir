// RUN: linalg-hexagon-opt %s -hexkl-to-llvm | FileCheck %s

// U8I8 data movement remains in IR; HMX execution is owned by the daemon.
func.func @u8i8_data_movement(%hmx: memref<?xi8, 1>,
                              %act: memref<64x32xi8>,
                              %act_window: memref<64x256xi8>,
                              %wgt: memref<32x32xi8>,
                              %out: memref<64x32xi32>) {
  %c0 = arith.constant 0 : i32
  %rows = arith.constant 64 : i32
  %act_cols = arith.constant 32 : i32
  %wgt_cols = arith.constant 32 : i32
  %act_off = arith.constant 0 : i32
  %wgt_off = arith.constant 2048 : i32
  %out_off = arith.constant 4096 : i32
  %one = arith.constant 1 : i32
  %k_tile_start = arith.constant 2 : i32
  %k_tile_count = arith.constant 4 : i32
  %window_cols = arith.constant 256 : i32

  // CHECK-LABEL: func.func @u8i8_data_movement
  // CHECK: llvm.call @hexkl_micro_hmx_copy_submatrix_to_8b_activation_hvx({{.*}}) : (!llvm.ptr, i32, !llvm.ptr, i32, i32, i32, i32) -> ()
  hexkl.micro_hmx_copy_submatrix_to_8b_activation(%hmx, %act_off, %act, %c0, %c0, %rows, %act_cols)
      : memref<?xi8, 1>, i32, memref<64x32xi8>, i32, i32, i32, i32
  // CHECK: llvm.call @hexkl_pack_activation_k_u8({{.*}}) : (!llvm.ptr, i32, !llvm.ptr, i32, i32, i32, i32) -> ()
  hexkl.pack_activation_k_u8(
      %hmx, %act_off, %act_window, %c0, %k_tile_start, %k_tile_count,
      %window_cols)
      : memref<?xi8, 1>, i32, memref<64x256xi8>, i32, i32, i32, i32
  // CHECK: llvm.call @hexkl_micro_hmx_rm_to_wh_i8({{.*}}) : (!llvm.ptr, i32, !llvm.ptr, i32, i32, i32) -> ()
  hexkl.micro_hmx_rm_to_wh_i8(%hmx, %wgt_off, %wgt, %c0, %c0, %wgt_cols)
      : memref<?xi8, 1>, i32, memref<32x32xi8>, i32, i32, i32
  // CHECK: llvm.call @hexkl_pack_weight_kn_i8({{.*}}) : (!llvm.ptr, !llvm.ptr, i32, i32, i32) -> ()
  hexkl.pack_weight_kn_i8(
      %hmx, %wgt_off, %wgt, %c0, %c0, %one, %one)
      : memref<?xi8, 1>, i32, memref<32x32xi8>, i32, i32, i32, i32

  // CHECK: llvm.call @hexkl_micro_hmx_copy_32b_to_submatrix_hvx({{.*}}) : (!llvm.ptr, i32, !llvm.ptr, i32, i32, i32, i32) -> ()
  hexkl.micro_hmx_copy_32b_to_submatrix(%hmx, %out_off, %out, %c0, %c0, %rows, %act_cols)
      : memref<?xi8, 1>, i32, memref<64x32xi32>, i32, i32, i32, i32
  return
}
