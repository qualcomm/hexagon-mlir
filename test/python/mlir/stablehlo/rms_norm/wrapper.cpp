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
constexpr int kColumns = 32;
constexpr int kElements = kRows * kColumns;
constexpr float kEpsilon = 1.0e-5f;
constexpr float kTolerance = 2.0e-5f;

// The C interface returns a memref descriptor via the first pointer argument;
// the input descriptor follows it.
extern "C" void _mlir_ciface_rms_norm(MemRefDescriptor<float, 2> *,
                                      MemRefDescriptor<float, 2> *);

static float input_value(int row, int column);
static void initialize_input(MemRefDescriptor<float, 2> &input);
static std::array<float, kElements>
compute_expected(const MemRefDescriptor<float, 2> &input);
static bool check_result(const MemRefDescriptor<float, 2> &result,
                         const std::array<float, kElements> &expected);

int main() {
  // Tensor structs control data storage. The fields are:
  //
  //     {{dimensions, strides, alignment}, storage type}
  //
  // This tensor is row-major and 128-byte aligned. MemType::HEAP
  // makes the Tensor allocate and own its backing buffer.
  Tensor<float, 2> input({{kRows, kColumns}, {kColumns, 1}, 128},
                         MemType::HEAP);

  // The lowered stableHLO kernel expects MemRefDescriptor pointers for I/O.
  // This format exposes each Tensor's raw/aligned pointers, offsets,
  // dimensions, and strides.
  MemRefDescriptor<float, 2> *input_desc = input.toMemRefDesc();
  MemRefDescriptor<float, 2> result{};

  // Initialize the input buffer.
  initialize_input(*input_desc);

  // Call the compiled kernel.
  const uint64_t elapsed_us = benchmark_time_us(
      1, [&]() { _mlir_ciface_rms_norm(&result, input_desc); });

  // Compute the expected output. Then, verify the real output against it.
  const auto expected = compute_expected(*input_desc);
  const bool passed = check_result(result, expected);

  // TestReport records the kernel result and timing; save() writes it to
  // /data/local/tmp/perf.txt for the launcher to collect.
  TestReport report("stablehlo_rms_norm", elapsed_us, "us",
                    passed ? Result::Pass : Result::Fail);
  report.save();
  return passed ? 0 : 1;
}

static float input_value(int row, int column) {
  return static_cast<float>((row * 11 + column * 7) % 23 - 11) * 0.125f;
}

static void initialize_input(MemRefDescriptor<float, 2> &input) {
  for (int row = 0; row < kRows; ++row)
    for (int column = 0; column < kColumns; ++column)
      input.allocated[row * kColumns + column] = input_value(row, column);
}

static std::array<float, kElements>
compute_expected(const MemRefDescriptor<float, 2> &input) {
  std::array<float, kElements> expected{};
  for (int row = 0; row < kRows; ++row) {
    float mean_square = 0.0f;
    for (int column = 0; column < kColumns; ++column) {
      const int64_t input_index =
          input.offset + row * input.strides[0] + column * input.strides[1];
      const float value = input.aligned[input_index];
      mean_square += value * value / kColumns;
    }
    const float rms = std::sqrt(mean_square + kEpsilon);

    for (int column = 0; column < kColumns; ++column) {
      const int index = row * kColumns + column;
      const int64_t input_index =
          input.offset + row * input.strides[0] + column * input.strides[1];
      expected[index] = input.aligned[input_index] / rms;
    }
  }
  return expected;
}

static bool check_result(const MemRefDescriptor<float, 2> &result,
                         const std::array<float, kElements> &expected) {
  if (result.sizes[0] != kRows || result.sizes[1] != kColumns) {
    FARF(ALWAYS, "Unexpected RMS norm result shape");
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
        FARF(ALWAYS, "RMS norm mismatch at [%d,%d]: expected=%f actual=%f", row,
             column, expected[index], actual);
        return false;
      }
    }
  }
  return true;
}
