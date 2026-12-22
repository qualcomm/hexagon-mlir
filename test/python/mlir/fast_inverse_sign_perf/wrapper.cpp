//===-- fast_inverse_sign_perf/wrapper.cpp --------------------------------===//
//
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause.
// For more license information:
//   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
//
//===----------------------------------------------------------------------===//
//
// Measures the cycle overhead of buildRuntimeSignTransfer in FastInversePass
// by comparing two kernels that differ only in sign provability:
//
//   known_sign:   divisor wrapped in math.absf → inferSign proves Positive →
//                 FastInversePass emits num * Quake_rsqrt(q*q) (no sign ops)
//
//   unknown_sign: raw divisor tensor → inferSign returns Unknown →
//                 FastInversePass emits num * signTransfer(Quake_rsqrt(q*q),q)
//                 (3 extra vector bitwise ops per element: and, and, or)
//
// Both kernels receive the same positive-only divisors at runtime so their
// arithmetic results are identical — correctness is cross-checked as a sanity
// guard.  The wrapper reports individual timings and the overhead ratio.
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

static const int N = 65536;
static const int WARMUP = 5; // cache warm-up iterations before timing
static const int RUNS = 200; // timed iterations (averaged)

extern "C" void
fast_inverse_known_sign_mlir(int64_t, MemRefDescriptor<float, 1> *, int64_t,
                             MemRefDescriptor<float, 1> *, int64_t,
                             MemRefDescriptor<float, 1> *, int, int, int, int,
                             int, int);

extern "C" void
fast_inverse_unknown_sign_mlir(int64_t, MemRefDescriptor<float, 1> *, int64_t,
                               MemRefDescriptor<float, 1> *, int64_t,
                               MemRefDescriptor<float, 1> *, int, int, int, int,
                               int, int);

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

int main() {
  Tensor<float, 1> T_div({{N}, {1}, 128}, MemType::HEAP);
  Tensor<float, 1> T_den({{N}, {1}, 128}, MemType::HEAP);
  Tensor<float, 1> T_out_known({{N}, {1}, 128}, MemType::HEAP);
  Tensor<float, 1> T_out_unknown({{N}, {1}, 128}, MemType::HEAP);

  MemRefDescriptor<float, 1> *dt_div = T_div.toMemRefDesc();
  MemRefDescriptor<float, 1> *dt_den = T_den.toMemRefDesc();
  MemRefDescriptor<float, 1> *dt_out_known = T_out_known.toMemRefDesc();
  MemRefDescriptor<float, 1> *dt_out_unknown = T_out_unknown.toMemRefDesc();

  // Mix of subnormals and tiny normals (the interesting inputs).
  for (int i = 0; i < N; ++i) {
    if (i % 2 == 0)
      dt_div->allocated[i] = bits_to_float(static_cast<uint32_t>(1 + i / 2));
    else
      dt_div->allocated[i] =
          bits_to_float(0x03800000u + static_cast<uint32_t>(i));
  }
  // Positive-only divisors: both kernels produce identical results so we can
  // verify the unknown-sign path against the known-sign reference.
  static const float kDivisors[] = {1.0f,   2.0f, 0.5f, 3.14159f,
                                    100.0f, 0.1f, 7.0f, 1024.0f};
  for (int i = 0; i < N; ++i)
    dt_den->allocated[i] = kDivisors[i % 8];

  // Warm up both kernels to bring inputs/outputs into cache.
  for (int w = 0; w < WARMUP; ++w) {
    fast_inverse_known_sign_mlir(1, dt_div, 1, dt_den, 1, dt_out_known, 0, 0, 0,
                                 0, 0, 0);
    fast_inverse_unknown_sign_mlir(1, dt_div, 1, dt_den, 1, dt_out_unknown, 0,
                                   0, 0, 0, 0, 0);
  }

  // Time known-sign kernel.
  uint64_t cycles_known = benchmark_time_us(RUNS, [&]() {
    fast_inverse_known_sign_mlir(1, dt_div, 1, dt_den, 1, dt_out_known, 0, 0, 0,
                                 0, 0, 0);
  });

  // Time unknown-sign kernel.
  uint64_t cycles_unknown = benchmark_time_us(RUNS, [&]() {
    fast_inverse_unknown_sign_mlir(1, dt_div, 1, dt_den, 1, dt_out_unknown, 0,
                                   0, 0, 0, 0, 0);
  });

  FARF(ALWAYS, "known_sign   (no  sign transfer): %llu us/iter\n",
       (unsigned long long)cycles_known);
  FARF(ALWAYS, "unknown_sign (with sign transfer): %llu us/iter\n",
       (unsigned long long)cycles_unknown);

  // Compute overhead as percentage.
  int overhead_pct =
      (cycles_unknown > cycles_known)
          ? (int)(100 * (cycles_unknown - cycles_known) / (cycles_known + 1))
          : 0;
  FARF(ALWAYS, "sign-transfer overhead: %d%%\n", overhead_pct);

  // Sanity: both outputs should be bit-identical (same positive divisors).
  Result result = Result::Pass;
  int mismatches = 0;
  for (int i = 0; i < N; ++i) {
    uint32_t a = float_to_bits(dt_out_known->allocated[i]);
    uint32_t b = float_to_bits(dt_out_unknown->allocated[i]);
    // Allow 1 ULP difference (Quake_rsqrt path is identical; the sign-transfer
    // ops on a positive value are a no-op bit-wise, so results should match).
    uint32_t diff = (a > b) ? (a - b) : (b - a);
    if (diff > 1) {
      if (mismatches < 3)
        FARF(ALWAYS, "[%d] known=0x%08x unknown=0x%08x diff=%u ULP\n", i, a, b,
             diff);
      ++mismatches;
      result = Result::Fail;
    }
  }
  if (mismatches)
    FARF(ALWAYS, "Correctness: %d/%d mismatches\n", mismatches, N);
  else
    FARF(ALWAYS, "Correctness: PASS (outputs match)\n");

  TestReport tr("fast_inverse_sign_perf", cycles_unknown, "microseconds",
                result);
  tr.save();

  return result;
}
