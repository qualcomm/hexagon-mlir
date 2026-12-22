#include "lwp_aggregate.h"
#include "prof_utils.h"
#include <fstream>
#include <sstream>

extern "C" {
__attribute__((visibility("hidden")))
uint64_t lwp_aggregate_totals[LWP_AGGREGATE_REGION_CAPACITY] = {};
__attribute__((visibility("hidden")))
uint64_t lwp_aggregate_counts[LWP_AGGREGATE_REGION_CAPACITY] = {};
__attribute__((visibility("hidden")))
uint32_t lwp_aggregate_parents[LWP_AGGREGATE_REGION_CAPACITY]
                              [LWP_AGGREGATE_PARENT_WORDS] = {};
__attribute__((visibility("hidden")))
LWPAggregateFrame lwp_aggregate_stack[LWP_AGGREGATE_STACK_CAPACITY] = {};
__attribute__((visibility("hidden"))) uint32_t lwp_aggregate_depth = 0;
__attribute__((visibility("hidden"))) uint32_t lwp_aggregate_error = 0;
}

extern "C" bool WriteLWPOutput(const std::string &out_json) {
  std::ostringstream output;
  output << "{\n  \"entries\": [\n";
  size_t saved_regions = 0;
  for (size_t id = 0; id < LWP_AGGREGATE_REGION_CAPACITY; ++id) {
    if (lwp_aggregate_counts[id] == 0)
      continue;
    if (saved_regions != 0)
      output << ",\n";
    output << "    {\"id\": " << id
           << ", \"total_cyc\": " << lwp_aggregate_totals[id]
           << ", \"count\": " << lwp_aggregate_counts[id]
           << ", \"parent_ids\": [";
    bool first_parent = true;
    for (size_t parent_id = 0; parent_id < LWP_AGGREGATE_REGION_CAPACITY;
         ++parent_id) {
      if ((lwp_aggregate_parents[id][parent_id / 32] &
           (uint32_t{1} << (parent_id % 32))) == 0)
        continue;
      if (!first_parent)
        output << ", ";
      output << parent_id;
      first_parent = false;
    }
    output << "]}";
    ++saved_regions;
  }
  const bool capture_complete =
      lwp_aggregate_error == 0 && lwp_aggregate_depth == 0;
  output << "\n  ],\n  \"metadata\": {\n    \"lwp\": {\n"
         << "      \"record_format\": \"aggregate_cycles_v1\",\n"
         << "      \"region_capacity\": " << LWP_AGGREGATE_REGION_CAPACITY
         << ",\n"
         << "      \"stack_capacity\": " << LWP_AGGREGATE_STACK_CAPACITY
         << ",\n"
         << "      \"saved_regions\": " << saved_regions << ",\n"
         << "      \"active_regions\": " << lwp_aggregate_depth << ",\n"
         << "      \"recorder_error\": "
         << (lwp_aggregate_error != 0 ? "true" : "false") << ",\n"
         << "      \"capture_complete\": "
         << (capture_complete ? "true" : "false") << "\n"
         << "    }\n  }\n}\n";
  std::ofstream output_file(out_json);
  if (!output_file.is_open())
    return false;
  output_file << output.str();
  return output_file.good();
}
