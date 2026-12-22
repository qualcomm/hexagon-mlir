//===- NSPOps.h -----------------------------------------------------------===//
//
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause.
// For more license information:
//   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
//
//===----------------------------------------------------------------------===//
//
// Private NSP operations used by the Hexagon NSP pipeline.
//
//===----------------------------------------------------------------------===//

#ifndef HEXAGON_DIALECT_NSP_IR_NSP_OPS_H
#define HEXAGON_DIALECT_NSP_IR_NSP_OPS_H

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "hexagon/Dialect/NSP/IR/NSPDialect.h"

#define GET_OP_CLASSES
#include "hexagon/Dialect/NSP/IR/NSPOps.h.inc"

#endif // HEXAGON_DIALECT_NSP_IR_NSP_OPS_H
