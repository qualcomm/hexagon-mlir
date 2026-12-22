add_mlir_library(HexagonNSPTransforms
  NSPLocalizePass.cpp
  NSPMaterializePass.cpp
  NSPPasses.cpp
  NSPShardInterfaceModels.cpp
  NSPShardPlanner.cpp
  NSPShardingPropagationPass.cpp

  ADDITIONAL_HEADER_DIRS
    ${PROJECT_SOURCE_DIR}/include/hexagon/NSP
    ${PROJECT_SOURCE_DIR}/include/hexagon/Dialect/NSP/IR

  DEPENDS
    NSPTableGen
    HexagonBackendTableGen
    # MLIRNSPDialectIncGen
    # MLIRNSPOpsIncGen

  LINK_LIBS PUBLIC
    MLIRAffineDialect
    MLIRArithDialect
    MLIRBufferizationDialect
    MLIRFuncDialect
    MLIRIR
    MLIRLinalgDialect
    MLIRLinalgTransforms
    MLIRMathDialect
    MLIRMemRefDialect
    MLIRNSP
    MLIRPass
    MLIRSCFDialect
    MLIRShardDialect
    MLIRShardTransforms
    MLIRTensorDialect
    MLIRTransformUtils
    MLIRTransforms
    Transforms
)
