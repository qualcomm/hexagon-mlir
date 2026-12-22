//===- DisableI1VectorizationPass.cpp - Mark i1 linalg ops ----------===//
//
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause.
// For more license information:
//   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
//
//===----------------------------------------------------------------------===//
//
// Walk all linalg ops and attach `hexagon.disable_vectorization` to any op
// that has at least one tensor operand or result whose element type is i1.
// The vectorization pass checks this attribute and skips such ops.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Pass/Pass.h"

namespace {

static bool hasI1TensorOperandOrResult(mlir::linalg::LinalgOp op) {
  auto isI1Tensor = [](mlir::Type type) {
    auto tensor = mlir::dyn_cast<mlir::RankedTensorType>(type);
    return tensor && tensor.getElementType().isInteger(1);
  };

  for (mlir::Value operand : op->getOperands())
    if (isI1Tensor(operand.getType()))
      return true;

  for (mlir::Type resultType : op->getResultTypes())
    if (isI1Tensor(resultType))
      return true;

  return false;
}

struct DisableI1VectorizationPass
    : public mlir::PassWrapper<DisableI1VectorizationPass,
                               mlir::OperationPass<mlir::ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(DisableI1VectorizationPass)

  mlir::StringRef getArgument() const final {
    return "disable-i1-vectorization";
  }

  mlir::StringRef getDescription() const final {
    return "Mark linalg ops with i1 tensor operands/results to skip "
           "vectorization";
  }

  void getDependentDialects(mlir::DialectRegistry &registry) const override {
    registry.insert<mlir::linalg::LinalgDialect>();
  }

  void runOnOperation() override {
    mlir::ModuleOp moduleOp = getOperation();
    moduleOp.walk([&](mlir::linalg::LinalgOp op) {
      if (hasI1TensorOperandOrResult(op))
        op->setAttr("hexagon.disable_vectorization",
                    mlir::UnitAttr::get(op->getContext()));
    });
  }
};

} // namespace

namespace mlir {
namespace hexagon {

std::unique_ptr<Pass> createDisableI1VectorizationPass() {
  return std::make_unique<DisableI1VectorizationPass>();
}

} // namespace hexagon
} // namespace mlir
