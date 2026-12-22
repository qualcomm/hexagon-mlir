add_mlir_dialect_library(CompositeTransforms
  BufferizableOpInterfaceImpl.cpp

  DEPENDS
  CompositeTableGen

  LINK_LIBS PUBLIC
  MLIRBufferizationDialect
  MLIRComposite
  MLIRIR
)
