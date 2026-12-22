add_mlir_dialect_library(MLIRNSP
  NSPOps.cpp
  NSPDialect.cpp

  DEPENDS
  NSPTableGen

  LINK_LIBS PUBLIC
  MLIRArithDialect
  MLIRBufferizationDialect
  MLIRIR
  MLIRMemRefDialect
  MLIRShardDialect
  MLIRSupport
)
