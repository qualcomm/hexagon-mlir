add_mlir_dialect_library(HexKLTransforms
  BufferizableOpInterfaceImpl.cpp

  DEPENDS
  HexagonBackendTableGen
)
