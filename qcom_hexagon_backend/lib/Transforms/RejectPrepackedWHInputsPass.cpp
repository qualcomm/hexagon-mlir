//===-- RejectPrepackedWHInputsPass.cpp - Guard row-major lowering --------===//
//
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause.
// For more license information:
//   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
//
//===----------------------------------------------------------------------===//

#include "hexagon/Transforms/Transforms.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"

using namespace mlir;

namespace {
struct RejectPrepackedWHInputsPass
    : PassWrapper<RejectPrepackedWHInputsPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(RejectPrepackedWHInputsPass)

  StringRef getArgument() const override {
    return "reject-prepacked-wh-inputs";
  }
  StringRef getDescription() const override {
    return "Reject prepacked WH inputs before non-HexKL row-major lowering";
  }

  void runOnOperation() override {
    WalkResult result = getOperation().walk([](linalg::MatmulOp op) {
      if (!op->hasAttr("rhs_prepacked_wh") &&
          !op->hasAttr("rhs_prepacked_layout"))
        return WalkResult::advance();

      op.emitError("prepacked WH inputs require HexKL lowering");
      return WalkResult::interrupt();
    });
    if (result.wasInterrupted())
      signalPassFailure();
  }
};
} // namespace

std::unique_ptr<OperationPass<ModuleOp>>
mlir::hexagon::createRejectPrepackedWHInputsPass() {
  return std::make_unique<RejectPrepackedWHInputsPass>();
}
