//===- ElideTiledInputStaging.h - Input staging elision -------------===//
//
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause.
//
//===----------------------------------------------------------------------===//

#ifndef HEXAGON_TRANSFORMS_ELIDETILEDINPUTSTAGING_H
#define HEXAGON_TRANSFORMS_ELIDETILEDINPUTSTAGING_H

#include "llvm/ADT/SmallVector.h"
#include <cstdint>

namespace mlir {
class IRRewriter;
class OpOperand;
class Operation;
class Value;
namespace func {
class FuncOp;
} // namespace func
namespace linalg {
class GenericOp;
struct TiledLinalgOp;
} // namespace linalg
namespace hexagon {

/// Track staging elision eligibility while a generic is prefetched and tiled.
class InputStagingElision {
public:
  explicit InputStagingElision(linalg::GenericOp op);
  void updateForTiling(linalg::TiledLinalgOp &tiledOp);
  Value tryCreateTile(IRRewriter &rewriter, OpOperand &operand) const;

private:
  llvm::SmallVector<bool> eligibleOperands;
  llvm::SmallVector<int64_t> fullLoopRanges;
  llvm::SmallVector<Operation *> tileLoops;
};

void eraseUnusedInputSnapshots(func::FuncOp func, IRRewriter &rewriter);

} // namespace hexagon
} // namespace mlir

#endif // HEXAGON_TRANSFORMS_ELIDETILEDINPUTSTAGING_H
