//===-- fast_inverse_subnormal/wrapper.cpp --------------------------------===//
//
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause.
// For more license information:
//   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
//
//===----------------------------------------------------------------------===//
//
// Validates FastInversePass (DivToQuakeAndSquaringAndMult +
// buildRuntimeSignTransfer) for subnormal and tiny-normal dividends with
// both positive and negative divisors.
//
// Before buildRuntimeSignTransfer, FastInversePass would bail out when the
// divisor sign could not be proven statically, leaving the division as a
// scalar sfrecipa sequence.  buildRuntimeSignTransfer lets it always emit
// the vectorized Quake_rsqrt path with a bit-level sign copy.
//
// Dividends (N/2 positive subnormals, N/2 positive tiny normals):
//   even slots: true subnormals   (biased_exp=0,  0x00000001..)
//   odd  slots: tiny normals      (biased_exp=7,  0x03800001..)
//
// Divisors cycle through {+1, -1, +2, -2, +0.5, -0.5, +4, -4}.
// All divisor values are loaded from a runtime tensor so their sign is
// unknown to the compiler — the Unknown-sign branch of buildRuntimeSignTransfer
// is exercised for every element.
//
// Checks:
//   1. Sign correctness: sign(result) == sign(divisor)
//      (all dividends are positive, so result sign == divisor sign)
//   2. No Inf / NaN in any result.
//   3. Magnitude sanity: |result| <= |dividend| * 10 (loose upper bound —
//      rules out the wild-reciprocal garbage seen before the fix).
//===----------------------------------------------------------------------===//

#include <cmath>
#include <cstdint>
#include <cstring>
#define FARF_ALWAYS 1
#include "CRunnerUtils.cpp"
#include "common.h"
#include "hexagon_benchmark.h"
#include "tensor.h"
#include "test_report.h"
#include <HAP_farf.h>
#include <stdio.h>
#include <stdlib.h>

static const int N = 1024;

extern "C" void
fast_inverse_subnormal_mlir(int64_t, MemRefDescriptor<float, 1> *, // dividend
                            int64_t, MemRefDescriptor<float, 1> *, // divisor
                            int64_t, MemRefDescriptor<float, 1> *, // output
                            int, int, int, int, int, int);

static float bits_to_float(uint32_t b) {
  float f;
  memcpy(&f, &b, 4);
  return f;
}
static uint32_t float_to_bits(float f) {
  uint32_t b;
  memcpy(&b, &f, 4);
  return b;
}
static bool is_nan_or_inf(float f) {
  uint32_t b = float_to_bits(f);
  return (b & 0x7f800000u) == 0x7f800000u; // biased_exp == 255
}

int main() {
  Tensor<float, 1> T_dividend({{N}, {1}, 128}, MemType::HEAP);
  Tensor<float, 1> T_divisor({{N}, {1}, 128}, MemType::HEAP);
  Tensor<float, 1> T_out({{N}, {1}, 128}, MemType::HEAP);
  MemRefDescriptor<float, 1> *dt_dividend = T_dividend.toMemRefDesc();
  MemRefDescriptor<float, 1> *dt_divisor = T_divisor.toMemRefDesc();
  MemRefDescriptor<float, 1> *dt_out = T_out.toMemRefDesc();

  float *dividend = dt_dividend->allocated;
  float *divisor = dt_divisor->allocated;

  // Dividends: positive subnormals (even) and tiny normals biased_exp=7 (odd).
  for (int i = 0; i < N; ++i) {
    if (i % 2 == 0)
      dividend[i] = bits_to_float(static_cast<uint32_t>(1 + i / 2));
    else
      dividend[i] = bits_to_float(0x03800000u + static_cast<uint32_t>(i));
  }

  // Divisors: mix of positive and negative power-of-2 values loaded at runtime
  // so the compiler cannot prove their sign — triggers
  // buildRuntimeSignTransfer.
  static const float kDivisors[] = {1.0f, -1.0f, 2.0f, -2.0f,
                                    0.5f, -0.5f, 4.0f, -4.0f};
  for (int i = 0; i < N; ++i)
    divisor[i] = kDivisors[i % 8];

  uint64_t avg_cycles = benchmark_time_us(1, [&]() {
    fast_inverse_subnormal_mlir(1, dt_dividend, 1, dt_divisor, 1, dt_out, 0, 0,
                                0, 0, 0, 0);
  });

  Result result = Result::Pass;
  int mismatch_count = 0;

  for (int i = 0; i < N; ++i) {
    float got = dt_out->allocated[i];
    float div = divisor[i];
    float num = dividend[i];

    // Check 1: no NaN or Inf.
    if (is_nan_or_inf(got)) {
      if (mismatch_count < 5)
        FARF(ALWAYS, "[%d] NaN/Inf: dividend=0x%08x divisor=%.1f got=0x%08x\n",
             i, float_to_bits(num), (double)div, float_to_bits(got));
      ++mismatch_count;
      result = Result::Fail;
      continue;
    }

    // Check 2: sign(result) == sign(divisor).
    // All dividends are positive, so result sign == divisor sign.
    uint32_t got_sign = float_to_bits(got) & 0x80000000u;
    uint32_t div_sign = float_to_bits(div) & 0x80000000u;
    // Special case: if result rounds to ±0, any sign is acceptable.
    bool result_is_zero = (float_to_bits(got) & 0x7fffffffu) == 0;
    if (!result_is_zero && got_sign != div_sign) {
      if (mismatch_count < 5)
        FARF(ALWAYS,
             "[%d] Wrong sign: dividend=0x%08x divisor=%.1f "
             "expected sign=%s got=0x%08x\n",
             i, float_to_bits(num), (double)div,
             (div_sign ? "negative" : "positive"), float_to_bits(got));
      ++mismatch_count;
      result = Result::Fail;
      continue;
    }

    // Check 3: |result| <= |dividend| * 10.
    // Quake_rsqrt(q*q) approximates 1/|q|, so |result| ≈ |num/q|.
    // For any divisor >= 0.5 this means |result| <= |num| * 2.
    // We use 10x as a very loose bound to catch wild-reciprocal garbage
    // (which blew up by factors of 2^20+ before the fix).
    float abs_got = got >= 0.0f ? got : -got;
    float abs_num = num >= 0.0f ? num : -num;
    if (abs_got > abs_num * 10.0f) {
      if (mismatch_count < 5)
        FARF(ALWAYS,
             "[%d] Magnitude too large: dividend=0x%08x divisor=%.1f "
             "got=0x%08x (%.6e > %.6e * 10)\n",
             i, float_to_bits(num), (double)div, float_to_bits(got),
             (double)abs_got, (double)abs_num);
      ++mismatch_count;
      result = Result::Fail;
    }
  }

  if (mismatch_count > 5)
    FARF(ALWAYS, "... and %d more mismatches\n", mismatch_count - 5);

  if (result == Result::Pass)
    FARF(ALWAYS,
         "Verification PASSED: all %d results have correct sign and "
         "finite magnitude\n",
         N);
  else
    FARF(ALWAYS, "Verification FAILED: %d/%d mismatches\n", mismatch_count, N);

  TestReport tr("fast_inverse_subnormal_mlir", avg_cycles, "microseconds",
                result);
  tr.save();

  return result;
}
