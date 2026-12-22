//===- HexKLExternalFnNames.h - Get runtime names for hexkl ops -----------===//
//
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause.
// For more license information:
//   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
//
//===----------------------------------------------------------------------===//
#ifndef HEXAGON_CONVERSION_HEXKLTOLLVM_HEXKLEXTERNALFNNAMES_H
#define HEXAGON_CONVERSION_HEXKLTOLLVM_HEXKLEXTERNALFNNAMES_H

#include <string>

namespace mlir {
namespace hexkl {

std::string getMatmulMicroFnName();
std::string getHmxConfigSizeFnName();
std::string getHmxSetupAccReadF16FnName();
std::string getHmxAccClearF16FnName();
std::string getHmxAccReadF16FnName();
std::string getHmxCopySubmatrixToF16FnName();
std::string getHmxRmToAhF16FnName();
std::string getPackActivationKF16FnName();
std::string getHmxRmToWhF16FnName();
std::string getHmxMmF16FnName();
std::string getHmxAhToRmF16FnName();
std::string getHmxCopyF16ToF32SubmatrixFnName();
std::string getCopyF16TileFnName();
std::string getUnpackAccumulatorF16ToF32FnName();

// HMX quantized data-movement micro ops.
std::string getHmxCopySubmatrixTo8bActivationFnName();
std::string getPackActivationKU8FnName();
std::string getHmxRmToWhI8FnName();
std::string getPackWeightKNI8FnName();
std::string getHmxCopy32bToSubmatrixFnName();
std::string getUnpackAccumulatorNI32FnName();

// HMX micro daemon queue API (bin/runtime/HMXMicroDaemon)
std::string getHmxMicroDispatchFnName();
std::string getHmxMicroWaitIdleFnName();

// HexKL macro runtime entry points
std::string getMacroInitializeFnName();
std::string getMacroFinalizeFnName();
std::string getMacroLockHmxFnName();
std::string getMacroUnlockHmxFnName();
std::string getMacroRmToAhF16InplaceFnName();
std::string getMacroAhToRmF16InplaceFnName();
std::string getMacroMmF16FnName();
std::string getQurtMemCacheCleanFnName();

} // namespace hexkl
} // namespace mlir

#endif // HEXAGON_CONVERSION_HEXKLTOLLVM_HEXKLEXTERNALFNNAMES_H
