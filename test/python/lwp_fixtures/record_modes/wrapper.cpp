//===- wrapper.cpp
//---------------------------------------------------------===//
//
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause.
// For more license information:
//   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
//
//===----------------------------------------------------------------------===//

#include "prof_utils.h"
#include <cstdint>

#ifndef LWP_TEST_INVOCATIONS
#define LWP_TEST_INVOCATIONS 3
#endif

extern "C" int32_t lwp_record_mode_kernel(int32_t value);

int main() {
  int32_t value = 0;
  for (int invocation = 0; invocation < LWP_TEST_INVOCATIONS; ++invocation)
    value = lwp_record_mode_kernel(value);

  if (value != 2 * LWP_TEST_INVOCATIONS)
    return 1;

  return WriteLWPOutput("/data/local/tmp/lwp.json") ? 0 : 1;
}
