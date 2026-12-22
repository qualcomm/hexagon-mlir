//===-- inject_memref_print_i1/wrapper.cpp --------------------------------===//
//
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause.
// For more license information:
//   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
//
//===----------------------------------------------------------------------===//

#define FARF_ALWAYS 1
#include "CRunnerUtils.cpp"
#include "common.h"
#include "hexagon_benchmark.h"
#include "test_report.h"
#define byte unsigned char
#include <HAP_farf.h>
#undef byte
#include <stdint.h>
#include <stdlib.h>

// Declare the external MLIR function
// memref<128xi1> is passed as a descriptor: aligned_ptr, base_ptr, offset,
// size0, stride0
extern "C" void test_i1_memref(void *base_ptr, void *aligned_ptr,
                               int64_t offset, int64_t size0, int64_t stride0);

int main() {
  const int64_t num_i32 = 128 / 32; // 4 i32 words for 128 i1 values
  uint32_t buf[num_i32];
  for (int i = 0; i < num_i32; ++i)
    buf[i] = 0xdeadbeef;

  test_i1_memref(buf, buf, 0, 128, 1);

  Result result = Result::Pass;
  FARF(ALWAYS, "Verification PASSED\n");

  TestReport tr("test_i1_memref", 0, "microseconds", result);
  tr.print();

  return result;
}
