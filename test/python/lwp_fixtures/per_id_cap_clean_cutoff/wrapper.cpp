//===- wrapper.cpp
//---------------------------------------------------------===//
//
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause.
// For more license information:
// https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
//
//===----------------------------------------------------------------------===//

#include "prof_utils.h"

extern "C" void lwp_cap_kernel();

int main() {
  // The production limit is 4,096 hooks. Each invocation has an entry and an
  // exit hook, so the last two calls are a clean, unrecorded suffix.
  for (int invocation = 0; invocation < 2050; ++invocation)
    lwp_cap_kernel();

  return WriteLWPOutput("/data/local/tmp/lwp.json") ? 0 : 1;
}
