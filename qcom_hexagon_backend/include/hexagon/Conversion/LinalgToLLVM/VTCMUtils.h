//===- VTCMUtils.h - VTCM tensor promotion helpers -----------------------===//
//
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause.
// For more license information:
//   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
//
//===----------------------------------------------------------------------===//
//
// Shared helpers for promoting tensors between DDR and VTCM memory spaces
// via bufferization.alloc_tensor.  Used by VTCMTiling, PromoteCompositeToVTCM,
// and related passes.
//
//===----------------------------------------------------------------------===//

#ifndef HEXAGON_CONVERSION_LINALGTOLLVM_VTCMUTILS_H
#define HEXAGON_CONVERSION_LINALGTOLLVM_VTCMUTILS_H

#include "hexagon/Common/Common.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Builders.h"

namespace mlir {
namespace hexagon {

/// Allocate a tensor on the specified memory space without copying.
/// Used for write-only outputs to avoid an unnecessary DDR read.
inline Value allocOnMemorySpace(IRRewriter &rewriter, Value rankedTensor,
                                Location loc, unsigned memorySpace) {
  auto sourceType = ::llvm::cast<RankedTensorType>(rankedTensor.getType());
  // Insert after rankedTensor's def so tensor.dim ops don't break dominance
  // when rankedTensor lives inside a loop body.
  rewriter.setInsertionPointAfterValue(rankedTensor);
  SmallVector<Value> dynamicSizes;
  for (auto [dim, size] : llvm::enumerate(sourceType.getShape()))
    if (ShapedType::isDynamic(size))
      dynamicSizes.push_back(
          tensor::DimOp::create(rewriter, loc, rankedTensor, dim));
  auto allocOp = bufferization::AllocTensorOp::create(rewriter, loc, sourceType,
                                                      dynamicSizes);
  allocOp.setMemorySpaceAttr(
      rewriter.getIntegerAttr(rewriter.getI64Type(), memorySpace));
  return allocOp.getResult();
}

/// Allocate a fresh tensor on VTCM without copying content.
inline Value allocOnVTCM(IRRewriter &rewriter, Value rankedTensor,
                         Location loc) {
  return allocOnMemorySpace(rewriter, rankedTensor, loc, VTCM_ADDRESS_SPACE);
}

/// Copy a tensor to the specified memory space.  For a static-shaped
/// tensor.empty() the copy operand is dropped (contents are undef by
/// definition) so OneShotBufferize will not emit an unnecessary DDR alloc +
/// memref.copy for the source.
inline Value copyToMemorySpace(IRRewriter &rewriter, Value rankedTensor,
                               Location loc, unsigned memorySpace) {
  SmallVector<Value> dynamicSizes;
  auto sourceType = ::llvm::cast<RankedTensorType>(rankedTensor.getType());

  rewriter.setInsertionPointAfterValue(rankedTensor);
  bool isStaticEmpty = rankedTensor.getDefiningOp<tensor::EmptyOp>() &&
                       sourceType.hasStaticShape();
  Value copySource = isStaticEmpty ? Value{} : rankedTensor;
  auto copyOp = bufferization::AllocTensorOp::create(rewriter, loc, sourceType,
                                                     dynamicSizes, copySource);
  copyOp.setMemorySpaceAttr(
      rewriter.getIntegerAttr(rewriter.getI64Type(), memorySpace));
  return copyOp.getResult();
}

/// Copy a tensor to DDR.
inline Value copyToDDR(IRRewriter &rewriter, Value rankedTensor, Location loc) {
  return copyToMemorySpace(rewriter, rankedTensor, loc,
                           DEFAULT_DDR_ADDRESS_SPACE);
}

/// Copy a tensor to VTCM.
inline Value copyToVTCM(IRRewriter &rewriter, Value rankedTensor,
                        Location loc) {
  return copyToMemorySpace(rewriter, rankedTensor, loc, VTCM_ADDRESS_SPACE);
}

} // namespace hexagon
} // namespace mlir

#endif // HEXAGON_CONVERSION_LINALGTOLLVM_VTCMUTILS_H
