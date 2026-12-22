//===- VTCMTilingOptions.h - tiling for vtcm options ----------------------===//
//
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause.
// For more license information:
//   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
//
//===----------------------------------------------------------------------===//

#ifndef HEXAGON_CONVERSION_HEXAGON_LINALG_TO_LLVM_VTCMTILINGOPTIONS_H
#define HEXAGON_CONVERSION_HEXAGON_LINALG_TO_LLVM_VTCMTILINGOPTIONS_H
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/IR/Operation.h"
#include <optional>

namespace mlir {
namespace hexagon {

// Given a linalg op and (optionally) user defined tile sizes, returns tiling
// options (if valid) for the vtcm constraints.
// vtcmBudget: per-instance VTCM budget in bytes. Defaults to vtcmSizeInBytes
// (2 MB) when 0 is passed.
FailureOr<linalg::LinalgTilingOptions>
getVTCMTilingOptions(linalg::LinalgOp op,
                     std::optional<SmallVector<int64_t>> userProvidedTileSizes,
                     SmallVector<bool> &fullTensorOperands,
                     int64_t vtcmBudget = 0);

/// Returns true when a pure elementwise generic only flows to known terminal
/// output uses through recognized tensor-forwarding operations. Unknown uses
/// and downstream computation return false so those producers remain staged.
bool isTerminalElementwiseGeneric(linalg::GenericOp op);

SmallVector<int64_t> getInitialTileSize(linalg::LinalgOp);
std::optional<SmallVector<int64_t>>
determineTileSizes(linalg::LinalgOp, int64_t vtcmBudget = 0,
                   SmallVector<int64_t> tilingDims = {});
} // namespace hexagon
} // namespace mlir

#endif // HEXAGON_CONVERSION_HEXAGON_LINALG_TO_LLVM_VTCMTILINGOPTIONS_H
