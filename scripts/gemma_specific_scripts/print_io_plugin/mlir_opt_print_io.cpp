//===- mlir_opt_print_io.cpp - mlir-opt + print-func-io pass driver -------===//
//
// A thin mlir-opt replacement that includes the --print-func-io pass.
//
// Equivalent to:
//   mlir-opt --load-pass-plugin=PrintFuncIOPlugin.so --print-func-io ...
// but without the shared-library / static-binary incompatibility.
//
// Build via CMakeLists.txt: produces mlir_opt_print_io binary.
//
//===----------------------------------------------------------------------===//

#include "PrintFuncIOPass.h"

#include "mlir/IR/MLIRContext.h"
#include "mlir/InitAllDialects.h"
#include "mlir/InitAllPasses.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"

int main(int argc, char **argv) {
  mlir::registerAllPasses();

  // Register our out-of-tree pass.
  registerPrintFuncIOPass();

  mlir::DialectRegistry registry;
  mlir::registerAllDialects(registry);
  return mlir::asMainReturnCode(
      mlir::MlirOptMain(argc, argv, "mlir-opt + print-func-io\n", registry));
}
