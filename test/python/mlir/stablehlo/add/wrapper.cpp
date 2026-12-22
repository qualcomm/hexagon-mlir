#include <array>
#include <cmath>
#include <cstdint>

#define FARF_ALWAYS 1
#include <HAP_farf.h>

#include "common.h"
#include "hexagon_benchmark.h"
#include "tensor.h"
#include "test_report.h"

constexpr int kRows = 8;
constexpr int kColumns = 16;
constexpr int kElements = kRows * kColumns;
constexpr float kTolerance = 1.0e-6f;

// The C interface writes the returned tensor descriptor through its first
// argument; tensor inputs are passed as MemRefDescriptor pointers.
extern "C" void _mlir_ciface_elementwise_add(MemRefDescriptor<float, 2> *,
                                             MemRefDescriptor<float, 2> *,
                                             MemRefDescriptor<float, 2> *);

static float lhs_value(int index);
static float rhs_value(int index);
static void initialize_inputs(MemRefDescriptor<float, 2> &lhs,
                              MemRefDescriptor<float, 2> &rhs);
static std::array<float, kElements>
compute_expected(const MemRefDescriptor<float, 2> &lhs,
                 const MemRefDescriptor<float, 2> &rhs);
static bool check_result(const MemRefDescriptor<float, 2> &result,
                         const std::array<float, kElements> &expected);

int main() {
  // Tensor structs control data storage. The fields are:
  //
  //     {{dimensions, strides, alignment}, storage type}
  //
  // These tensors are row-major and 128-byte aligned. MemType::HEAP
  // makes each Tensor allocate and own its backing buffer.
  Tensor<float, 2> lhs({{kRows, kColumns}, {kColumns, 1}, 128}, MemType::HEAP);
  Tensor<float, 2> rhs({{kRows, kColumns}, {kColumns, 1}, 128}, MemType::HEAP);

  // The lowered stableHLO kernel expects MemRefDescriptor pointers for I/O.
  // This format exposes each Tensor's raw/aligned pointers, offsets,
  // dimensions, and strides.
  MemRefDescriptor<float, 2> *lhs_desc = lhs.toMemRefDesc();
  MemRefDescriptor<float, 2> *rhs_desc = rhs.toMemRefDesc();
  MemRefDescriptor<float, 2> result{};

  // Initialize the input buffers.
  initialize_inputs(*lhs_desc, *rhs_desc);

  // Call the compiled kernel.
  const uint64_t elapsed_us = benchmark_time_us(
      1, [&]() { _mlir_ciface_elementwise_add(&result, lhs_desc, rhs_desc); });

  // Compute the expected output. Then, verify the real output against it.
  const auto expected = compute_expected(*lhs_desc, *rhs_desc);
  const bool passed = check_result(result, expected);

  // TestReport records the kernel result and timing; save() writes it to
  // /data/local/tmp/perf.txt for the launcher to collect.
  TestReport report("stablehlo_elementwise_add", elapsed_us, "us",
                    passed ? Result::Pass : Result::Fail);
  report.save();
  return passed ? 0 : 1;
}

static float lhs_value(int index) {
  return static_cast<float>((index * 5) % 17 - 8) * 0.25f;
}

static float rhs_value(int index) {
  return static_cast<float>((index * 7) % 13 - 6) * 0.5f;
}

static void initialize_inputs(MemRefDescriptor<float, 2> &lhs,
                              MemRefDescriptor<float, 2> &rhs) {
  for (int index = 0; index < kElements; ++index) {
    lhs.allocated[index] = lhs_value(index);
    rhs.allocated[index] = rhs_value(index);
  }
}

static std::array<float, kElements>
compute_expected(const MemRefDescriptor<float, 2> &lhs,
                 const MemRefDescriptor<float, 2> &rhs) {
  std::array<float, kElements> expected{};
  for (int row = 0; row < kRows; ++row) {
    for (int column = 0; column < kColumns; ++column) {
      const int index = row * kColumns + column;
      const int64_t lhs_index =
          lhs.offset + row * lhs.strides[0] + column * lhs.strides[1];
      const int64_t rhs_index =
          rhs.offset + row * rhs.strides[0] + column * rhs.strides[1];
      expected[index] = lhs.aligned[lhs_index] + rhs.aligned[rhs_index];
    }
  }
  return expected;
}

static bool check_result(const MemRefDescriptor<float, 2> &result,
                         const std::array<float, kElements> &expected) {
  if (result.sizes[0] != kRows || result.sizes[1] != kColumns) {
    FARF(ALWAYS, "Unexpected add result shape");
    return false;
  }

  for (int row = 0; row < kRows; ++row) {
    for (int column = 0; column < kColumns; ++column) {
      const int index = row * kColumns + column;
      const int64_t output_index =
          result.offset + row * result.strides[0] + column * result.strides[1];
      const float actual = result.aligned[output_index];
      if (!std::isfinite(actual) ||
          std::fabs(actual - expected[index]) > kTolerance) {
        FARF(ALWAYS, "Add mismatch at [%d,%d]: expected=%f actual=%f", row,
             column, expected[index], actual);
        return false;
      }
    }
  }
  return true;
}
