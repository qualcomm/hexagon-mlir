#include <cstdint>

#define FARF_ALWAYS 1
#include "CRunnerUtils.cpp"
#include "HAP_farf.h"
#include "common.h"
#include "hexagon_benchmark.h"
#include "tensor.h"
#include "test_report.h"

constexpr int kLanes = 8;
constexpr uint8_t kExpected[kLanes] = {1, 0, 1, 0, 0, 1, 0, 1};

extern "C" void
byte_backed_i1_transfer_write(int64_t, MemRefDescriptor<bool, 1> *, int64_t,
                              MemRefDescriptor<bool, 1> *, int64_t,
                              MemRefDescriptor<uint8_t, 1> *);

int main() {
  Tensor<bool, 1> source({{kLanes}, {1}, 128}, MemType::HEAP);
  Tensor<bool, 1> destination({{kLanes}, {1}, 128}, MemType::HEAP);
  Tensor<uint8_t, 1> output({{kLanes}, {1}, 128}, MemType::HEAP);
  auto *source_desc = source.toMemRefDesc();
  auto *destination_desc = destination.toMemRefDesc();
  auto *output_desc = output.toMemRefDesc();

  auto *source_bytes = reinterpret_cast<uint8_t *>(source_desc->allocated);
  auto *destination_bytes =
      reinterpret_cast<uint8_t *>(destination_desc->allocated);
  for (int lane = 0; lane < kLanes; ++lane) {
    source_bytes[lane] = kExpected[lane];
    destination_bytes[lane] = 1;
    output_desc->allocated[lane] = 0xA5;
  }

  uint64_t elapsed = benchmark_time_us(1, [&]() {
    byte_backed_i1_transfer_write(1, source_desc, 1, destination_desc, 1,
                                  output_desc);
  });

  bool passed = true;
  for (int lane = 0; lane < kLanes; ++lane) {
    const uint8_t stored_byte = destination_bytes[lane];
    const uint8_t reread_value = output_desc->allocated[lane];
    FARF(ALWAYS, "lane=%d stored=%u reread=%u expected=%u", lane,
         static_cast<unsigned>(stored_byte),
         static_cast<unsigned>(reread_value),
         static_cast<unsigned>(kExpected[lane]));
    passed &= stored_byte == kExpected[lane] && reread_value == kExpected[lane];
  }

  TestReport report("byte_backed_i1_transfer_write", elapsed, "microseconds",
                    passed ? Result::Pass : Result::Fail);
  report.save();
  return passed ? 0 : 1;
}
