//===- PrintFuncIOPass.h --------------------------------------------------===//
#pragma once
namespace mlir {
class Pass;
}
#include <memory>

// Register the pass into the global pass registry.
void registerPrintFuncIOPass();
