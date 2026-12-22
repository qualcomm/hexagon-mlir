add_mlir_dialect_library(MLIRComposite
  CompositeDialect.cpp
  CompositeOps.cpp

  DEPENDS
  CompositeTableGen

  LINK_LIBS PUBLIC
  MLIRArithDialect
  MLIRIR
  MLIRTensorDialect
  MLIRTilingInterface
)
