set(LLVM_TARGET_DEFINITIONS NSPDialect.td)
mlir_tablegen(NSPDialect.h.inc -gen-dialect-decls -dialect=nsp)
mlir_tablegen(NSPDialect.cpp.inc -gen-dialect-defs -dialect=nsp)

set(LLVM_TARGET_DEFINITIONS NSPOps.td)
mlir_tablegen(NSPOps.h.inc -gen-op-decls)
mlir_tablegen(NSPOps.cpp.inc -gen-op-defs)

add_public_tablegen_target(NSPTableGen)
