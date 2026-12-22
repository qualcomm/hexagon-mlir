//===- HexKLExternalFnNames.cpp - HexKL external function names  ----------===//
//
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause.
// For more license information:
//   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
//
//===----------------------------------------------------------------------===//

#include "hexagon/Conversion/HexKLToLLVM/HexKLExternalFnNames.h"

using namespace mlir;

std::string hexkl::getMatmulMicroFnName() {
  static const std::string matmulMicroFnName = "hexkl_matmul_f16f16_f32";
  return matmulMicroFnName;
}

std::string hexkl::getHmxConfigSizeFnName() {
  static const std::string fnName = "hexkl_micro_hmx_config_size";
  return fnName;
}

std::string hexkl::getHmxSetupAccReadF16FnName() {
  static const std::string fnName = "hexkl_micro_hmx_setup_acc_read_f16";
  return fnName;
}

std::string hexkl::getHmxAccClearF16FnName() {
  static const std::string fnName = "hexkl_micro_hmx_acc_clear_f16";
  return fnName;
}

std::string hexkl::getHmxAccReadF16FnName() {
  static const std::string fnName = "hexkl_micro_hmx_acc_read_f16";
  return fnName;
}

std::string hexkl::getHmxCopySubmatrixToF16FnName() {
  static const std::string fnName = "hexkl_micro_hmx_copy_submatrix_to_f16";
  return fnName;
}

std::string hexkl::getHmxRmToAhF16FnName() {
  static const std::string fnName = "hexkl_micro_hmx_rm_to_ah_f16";
  return fnName;
}

std::string hexkl::getPackActivationKF16FnName() {
  static const std::string fnName = "hexkl_pack_activation_k_f16";
  return fnName;
}

std::string hexkl::getHmxRmToWhF16FnName() {
  static const std::string fnName = "hexkl_micro_hmx_rm_to_wh_f16";
  return fnName;
}

std::string hexkl::getHmxMmF16FnName() {
  static const std::string fnName = "hexkl_micro_hmx_mm_f16";
  return fnName;
}

std::string hexkl::getHmxAhToRmF16FnName() {
  static const std::string fnName = "hexkl_micro_hmx_ah_to_rm_f16";
  return fnName;
}

std::string hexkl::getHmxCopyF16ToF32SubmatrixFnName() {
  static const std::string fnName = "hexkl_micro_hmx_copy_f16_to_f32_submatrix";
  return fnName;
}

std::string hexkl::getCopyF16TileFnName() {
  static const std::string fnName = "hexkl_copy_f16_tile";
  return fnName;
}

std::string hexkl::getUnpackAccumulatorF16ToF32FnName() {
  static const std::string fnName = "hexkl_unpack_accumulator_f16_to_f32";
  return fnName;
}

std::string hexkl::getHmxCopySubmatrixTo8bActivationFnName() {
  static const std::string fnName =
      "hexkl_micro_hmx_copy_submatrix_to_8b_activation_hvx";
  return fnName;
}

std::string hexkl::getPackActivationKU8FnName() {
  static const std::string fnName = "hexkl_pack_activation_k_u8";
  return fnName;
}

std::string hexkl::getHmxRmToWhI8FnName() {
  static const std::string fnName = "hexkl_micro_hmx_rm_to_wh_i8";
  return fnName;
}

std::string hexkl::getPackWeightKNI8FnName() {
  static const std::string fnName = "hexkl_pack_weight_kn_i8";
  return fnName;
}

std::string hexkl::getHmxCopy32bToSubmatrixFnName() {
  static const std::string fnName = "hexkl_micro_hmx_copy_32b_to_submatrix_hvx";
  return fnName;
}

std::string hexkl::getUnpackAccumulatorNI32FnName() {
  static const std::string fnName = "hexkl_unpack_accumulator_n_i32";
  return fnName;
}

std::string hexkl::getHmxMicroDispatchFnName() {
  static const std::string fnName = "hmx_micro_dispatch";
  return fnName;
}

std::string hexkl::getHmxMicroWaitIdleFnName() {
  static const std::string fnName = "hmx_micro_wait_idle";
  return fnName;
}

std::string hexkl::getMacroInitializeFnName() {
  static const std::string fnName = "hexkl_macro_initialize";
  return fnName;
}

std::string hexkl::getMacroFinalizeFnName() {
  static const std::string fnName = "hexkl_macro_finalize";
  return fnName;
}

std::string hexkl::getMacroLockHmxFnName() {
  static const std::string fnName = "hexkl_macro_lock_hmx";
  return fnName;
}

std::string hexkl::getMacroUnlockHmxFnName() {
  static const std::string fnName = "hexkl_macro_unlock_hmx";
  return fnName;
}

std::string hexkl::getMacroRmToAhF16InplaceFnName() {
  static const std::string fnName = "hexkl_macro_f16_rm_to_f16_ah_inplace";
  return fnName;
}

std::string hexkl::getMacroAhToRmF16InplaceFnName() {
  static const std::string fnName = "hexkl_macro_f16_ah_to_f16_rm_inplace";
  return fnName;
}

std::string hexkl::getMacroMmF16FnName() {
  static const std::string fnName = "hexkl_macro_mm_f16";
  return fnName;
}

std::string hexkl::getQurtMemCacheCleanFnName() {
  static const std::string fnName = "qurt_mem_cache_clean";
  return fnName;
}
