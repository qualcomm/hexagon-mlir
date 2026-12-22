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

#include <cstdint>

extern "C" void lwp_nested_parent(int32_t count);

int main() {
  // The child call-site reaches the production 4,096-hook cap during the
  // second parent visit. Its final saved invocation is paired, but one more
  // invocation in that same parent visit is fully dropped.
  lwp_nested_parent(2047);
  lwp_nested_parent(2);

  return WriteLWPOutput("/data/local/tmp/lwp.json") ? 0 : 1;
}
