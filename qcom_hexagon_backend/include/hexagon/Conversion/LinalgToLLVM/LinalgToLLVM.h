//===- LinalgToLLVM.h - Some of the passes involved in lowering -----------===//
//
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause.
// For more license information:
//   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
//
//===----------------------------------------------------------------------===//

#ifndef HEXAGON_CONVERSION_LINALGTOLLVM_LINALGTOLLVM_H
#define HEXAGON_CONVERSION_LINALGTOLLVM_LINALGTOLLVM_H
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Interfaces/FunctionImplementation.h"
#include "mlir/Pass/Pass.h"

namespace mlir {
namespace hexagon {
#define GEN_PASS_DECL
#include "hexagon/Conversion/LinalgToLLVM/Passes.h.inc"

std::unique_ptr<OperationPass<func::FuncOp>> createFormSCFThreadsPass();
std::unique_ptr<OperationPass<func::FuncOp>> createFlattenZeroLoopLinalgPass();
std::unique_ptr<OperationPass<func::FuncOp>> createFormAsyncThreadsPass();
std::unique_ptr<OperationPass<func::FuncOp>> createFormVirtualThreadsPass(
    const FormVirtualThreadsOptions &options = FormVirtualThreadsOptions());

std::unique_ptr<OperationPass<func::FuncOp>>
createFormCompositeVirtualThreadsPass(
    const FormCompositeVirtualThreadsOptions &options =
        FormCompositeVirtualThreadsOptions());

std::unique_ptr<InterfacePass<FunctionOpInterface>> createHexagonExtendPackPass(
    const HexagonExtendPackOptions &options = HexagonExtendPackOptions());

std::unique_ptr<InterfacePass<FunctionOpInterface>> createHexagonFusionPass(
    const HexagonFusionOptions &options = HexagonFusionOptions());

std::unique_ptr<OperationPass<ModuleOp>> createHexagonSlicingPass(
    const HexagonSlicingOptions &options = HexagonSlicingOptions());

std::unique_ptr<OperationPass<func::FuncOp>>
createHexagonFlattenInnerLoopsPass();

std::unique_ptr<OperationPass<ModuleOp>> createHexagonTilingPass(
    const HexagonTilingOptions &options = HexagonTilingOptions());

std::unique_ptr<OperationPass<ModuleOp>> createHexagonVectorizationPass();

std::unique_ptr<InterfacePass<FunctionOpInterface>> createHexmemCpyToDMAPass();

std::unique_ptr<OperationPass<ModuleOp>> createLinalgToLLVMPass(
    const LinalgToLLVMOptions &options = LinalgToLLVMOptions());

std::unique_ptr<OperationPass<ModuleOp>> createSpecializeLinalgMatmulPass();

std::unique_ptr<OperationPass<ModuleOp>> createLowerConstantsSeparatelyPass();

std::unique_ptr<OperationPass<func::FuncOp>> createLowerPackPass();

std::unique_ptr<OperationPass<func::FuncOp>> createSplitReduceGenericPass();

std::unique_ptr<OperationPass<func::FuncOp>>
createEraseVectorToTensorWritebackPass();

std::unique_ptr<OperationPass<ModuleOp>> createRewriteUBPoisonToZeroPass();

std::unique_ptr<InterfacePass<FunctionOpInterface>> createVTCMMaskWideningPass(
    const VTCMMaskWideningOptions &options = VTCMMaskWideningOptions());

std::unique_ptr<InterfacePass<FunctionOpInterface>>
createVTCMTilingPass(const VTCMTilingOptions &options = VTCMTilingOptions());

std::unique_ptr<InterfacePass<FunctionOpInterface>>
createConversionToFp16Pass();

std::unique_ptr<InterfacePass<FunctionOpInterface>>
createOptimizeExtfTruncfOpPass();

std::unique_ptr<OperationPass<func::FuncOp>>
createHexagonVectorizePackedGenericPass(
    const HexagonVectorizePackedGenericOptions &options =
        HexagonVectorizePackedGenericOptions());

std::unique_ptr<InterfacePass<FunctionOpInterface>>
createPromoteTiledSCFLoopToVTCMPass();

std::unique_ptr<InterfacePass<FunctionOpInterface>>
createVTCMTilingCompositePass(
    const VTCMTilingCompositeOptions &options = VTCMTilingCompositeOptions());

std::unique_ptr<InterfacePass<FunctionOpInterface>>
createLinalgToCompositePass();

std::unique_ptr<InterfacePass<FunctionOpInterface>> createLowerCompositePass();

} // namespace hexagon
} // namespace mlir

#endif //  HEXAGON_CONVERSION_LINALGTOLLVM_LINALGTOLLVM_H
