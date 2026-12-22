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

extern "C" void lwp_buffer_kernel_01();
extern "C" void lwp_buffer_kernel_02();
extern "C" void lwp_buffer_kernel_03();
extern "C" void lwp_buffer_kernel_04();
extern "C" void lwp_buffer_kernel_05();
extern "C" void lwp_buffer_kernel_06();
extern "C" void lwp_buffer_kernel_07();
extern "C" void lwp_buffer_kernel_08();
extern "C" void lwp_buffer_kernel_09();
extern "C" void lwp_buffer_kernel_10();
extern "C" void lwp_buffer_kernel_11();
extern "C" void lwp_buffer_kernel_12();
extern "C" void lwp_buffer_kernel_13();
extern "C" void lwp_buffer_kernel_14();
extern "C" void lwp_buffer_kernel_15();
extern "C" void lwp_buffer_kernel_16();
extern "C" void lwp_buffer_kernel_17();
extern "C" void lwp_buffer_kernel_18();
extern "C" void lwp_buffer_kernel_19();
extern "C" void lwp_buffer_kernel_20();
extern "C" void lwp_buffer_kernel_21();
extern "C" void lwp_buffer_kernel_22();
extern "C" void lwp_buffer_kernel_23();
extern "C" void lwp_buffer_kernel_24();
extern "C" void lwp_buffer_kernel_25();
extern "C" void lwp_buffer_kernel_26();
extern "C" void lwp_buffer_kernel_27();
extern "C" void lwp_buffer_kernel_28();
extern "C" void lwp_buffer_kernel_29();
extern "C" void lwp_buffer_kernel_30();
extern "C" void lwp_buffer_kernel_31();
extern "C" void lwp_buffer_kernel_32();
extern "C" void lwp_buffer_kernel_33();
extern "C" void lwp_buffer_kernel_34();
extern "C" void lwp_buffer_kernel_35();
extern "C" void lwp_buffer_kernel_36();
extern "C" void lwp_buffer_kernel_37();
extern "C" void lwp_buffer_kernel_38();
extern "C" void lwp_buffer_kernel_39();
extern "C" void lwp_buffer_kernel_40();
extern "C" void lwp_buffer_kernel_41();
extern "C" void lwp_buffer_kernel_42();
extern "C" void lwp_buffer_kernel_43();
extern "C" void lwp_buffer_kernel_44();
extern "C" void lwp_buffer_kernel_45();
extern "C" void lwp_buffer_kernel_46();
extern "C" void lwp_buffer_kernel_47();
extern "C" void lwp_buffer_kernel_48();
extern "C" void lwp_buffer_kernel_49();
extern "C" void lwp_buffer_kernel_50();
extern "C" void lwp_buffer_kernel_51();

int main() {
  // The production shared buffer holds 200,000 hooks. Fifty functions each
  // contribute entry and exit hooks, keeping every individual ID below the
  // 4,096-hook per-ID cap while naturally overflowing the shared buffer.
  for (int invocation = 0; invocation < 2001; ++invocation) {
    lwp_buffer_kernel_01();
    lwp_buffer_kernel_02();
    lwp_buffer_kernel_03();
    lwp_buffer_kernel_04();
    lwp_buffer_kernel_05();
    lwp_buffer_kernel_06();
    lwp_buffer_kernel_07();
    lwp_buffer_kernel_08();
    lwp_buffer_kernel_09();
    lwp_buffer_kernel_10();
    lwp_buffer_kernel_11();
    lwp_buffer_kernel_12();
    lwp_buffer_kernel_13();
    lwp_buffer_kernel_14();
    lwp_buffer_kernel_15();
    lwp_buffer_kernel_16();
    lwp_buffer_kernel_17();
    lwp_buffer_kernel_18();
    lwp_buffer_kernel_19();
    lwp_buffer_kernel_20();
    lwp_buffer_kernel_21();
    lwp_buffer_kernel_22();
    lwp_buffer_kernel_23();
    lwp_buffer_kernel_24();
    lwp_buffer_kernel_25();
    lwp_buffer_kernel_26();
    lwp_buffer_kernel_27();
    lwp_buffer_kernel_28();
    lwp_buffer_kernel_29();
    lwp_buffer_kernel_30();
    lwp_buffer_kernel_31();
    lwp_buffer_kernel_32();
    lwp_buffer_kernel_33();
    lwp_buffer_kernel_34();
    lwp_buffer_kernel_35();
    lwp_buffer_kernel_36();
    lwp_buffer_kernel_37();
    lwp_buffer_kernel_38();
    lwp_buffer_kernel_39();
    lwp_buffer_kernel_40();
    lwp_buffer_kernel_41();
    lwp_buffer_kernel_42();
    lwp_buffer_kernel_43();
    lwp_buffer_kernel_44();
    lwp_buffer_kernel_45();
    lwp_buffer_kernel_46();
    lwp_buffer_kernel_47();
    lwp_buffer_kernel_48();
    lwp_buffer_kernel_49();
    lwp_buffer_kernel_50();
  }

  // Runs only after the shared buffer is full, so neither hook is saved.
  lwp_buffer_kernel_51();

  return WriteLWPOutput("/data/local/tmp/lwp.json") ? 0 : 1;
}
