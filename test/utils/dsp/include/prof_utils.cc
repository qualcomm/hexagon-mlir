//===- prof_utils.cc ------------------------------------------------------===//
//
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause.
// For more license information:
//   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
//
//===----------------------------------------------------------------------===//

#include "prof_utils.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <sstream>

// Handler will instrument 1000 unique ID
#define LWP_COUNTER_SIZE 1000 // Can adjust the number of instrumented loops

// Per-ID cap on recorded hooks; a start and an end hook each cost one record.
// Once an ID reaches this many records lwp_handler stops recording it, so a
// region entered more than LWP_MAX_RECORDS / 2 times keeps only its earliest
// visits. Such an ID covers less wall time than a less frequently entered
// parent, and subtracting the two then reports the difference as unaccounted
// cycles. Raise this when profiling deeply nested loops.
#define LWP_MAX_RECORDS 4096

// Total records the shared buffer holds across all IDs. LWP_MAX_RECORDS is
// deliberately not multiplied in here: lwp_handler range-checks every write
// against lwp_buffer_size, so a few hot IDs cannot overrun the buffer, they
// just stop being recorded. Each record takes 3 words.
#define LWP_BUFFER_RECORDS 200000
#define LWP_BUFFER_SIZE (LWP_BUFFER_RECORDS * 3)

// Global profiling data

// The ID is used to index into the buffer.
// This buffer will track how many times an individual region is called.
__attribute__((visibility("hidden")))
uint32_t lwp_counter[LWP_COUNTER_SIZE] = {0};
// Instrumented data will be stored in this buffer.
__attribute__((visibility("hidden"))) uint32_t lwp_buffer[LWP_BUFFER_SIZE];
__attribute__((visibility("hidden"))) uint32_t lwp_buffer_size =
    LWP_BUFFER_SIZE;
__attribute__((visibility("hidden"))) uint32_t lwp_buffer_count = 0;
// Per-ID record cap read by lwp_handler. Kept in memory rather than as an
// immediate in the handler so it can be retuned without hitting the compare
// instruction's immediate field width.
__attribute__((visibility("hidden"))) uint32_t lwp_max_records =
    LWP_MAX_RECORDS;

// Write profiling data to a JSON file
extern "C" bool WriteLWPOutput(const std::string &out_json) {
  // Offsets are words; one saved hook occupies three words.
  if (lwp_buffer_size > LWP_BUFFER_SIZE || lwp_buffer_size % 3 != 0 ||
      lwp_buffer_count > lwp_buffer_size || lwp_buffer_count % 3 != 0) {
    return false;
  }

  const uint64_t saved_hooks = lwp_buffer_count / 3;
  uint64_t eligible_attempts = 0;
  uint64_t dropped_per_id_total = 0;

  for (size_t id = 0; id < LWP_COUNTER_SIZE; ++id) {
    const uint64_t attempts = lwp_counter[id];

    // The handler checks this limit before checking buffer space.
    eligible_attempts += std::min<uint64_t>(attempts, lwp_max_records);

    if (attempts > lwp_max_records)
      dropped_per_id_total += attempts - lwp_max_records;
  }

  if (eligible_attempts < saved_hooks)
    return false; // Counters and saved records disagree.

  const uint64_t dropped_global_hooks = eligible_attempts - saved_hooks;
  const bool capture_complete =
      dropped_global_hooks == 0 && dropped_per_id_total == 0;

  std::ostringstream s;
  s << "{\n  \"entries\": [\n";

  for (size_t i = 0; i < lwp_buffer_count; i += 3) {
    const uint64_t cycles =
        (static_cast<uint64_t>(lwp_buffer[i + 2]) << 32) | lwp_buffer[i + 1];

    s << "    {\n"
      << "      \"id\": " << lwp_buffer[i] << ",\n"
      << "      \"cyc\": " << cycles << "\n"
      << "    }";

    if (i + 3 < lwp_buffer_count)
      s << ",";
    s << "\n";
  }

  s << "  ],\n"
    << "  \"metadata\": {\n"
    << "    \"lwp\": {\n"
    << "      \"max_records_per_id\": " << lwp_max_records << ",\n"
    << "      \"buffer_capacity_records\": " << lwp_buffer_size / 3 << ",\n"
    << "      \"saved_hooks\": " << saved_hooks << ",\n"
    << "      \"dropped_global_hooks\": " << dropped_global_hooks
    << ",\n"
    // Retain the field expected by the existing global-buffer test.
    << "      \"buffer_full\": "
    << (dropped_global_hooks > 0 ? "true" : "false") << ",\n"
    << "      \"capture_complete\": " << (capture_complete ? "true" : "false")
    << ",\n";

  s << "      \"attempted_hooks\": {";
  bool first = true;

  for (size_t id = 0; id < LWP_COUNTER_SIZE; ++id) {
    if (lwp_counter[id] == 0)
      continue;

    if (!first)
      s << ",";

    s << "\n        \"" << id << "\": " << lwp_counter[id];
    first = false;
  }

  if (!first)
    s << "\n";
  s << "      },\n";

  s << "      \"dropped_per_id_hooks\": {";
  first = true;

  for (size_t id = 0; id < LWP_COUNTER_SIZE; ++id) {
    const uint64_t attempts = lwp_counter[id];
    if (attempts <= lwp_max_records)
      continue;

    if (!first)
      s << ",";

    s << "\n        \"" << id << "\": " << attempts - lwp_max_records;
    first = false;
  }

  if (!first)
    s << "\n";

  s << "      }\n"
    << "    }\n"
    << "  }\n"
    << "}\n";

  std::ofstream out(out_json);
  if (!out.is_open())
    return false;

  out << s.str();
  return out.good();
}
