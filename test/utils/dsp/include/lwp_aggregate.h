#ifndef LWP_AGGREGATE_H
#define LWP_AGGREGATE_H

#define LWP_AGGREGATE_REGION_CAPACITY 1000
#define LWP_AGGREGATE_STACK_CAPACITY 1024
#define LWP_AGGREGATE_PARENT_WORDS ((LWP_AGGREGATE_REGION_CAPACITY + 31) / 32)

#ifndef __ASSEMBLER__
#include <cstddef>
#include <cstdint>

struct LWPAggregateFrame {
  uint64_t start_cyc;
  uint32_t id;
  uint32_t reserved;
};

static_assert(sizeof(LWPAggregateFrame) == 16);
static_assert(offsetof(LWPAggregateFrame, id) == 8);

extern "C" {
extern uint64_t lwp_aggregate_totals[LWP_AGGREGATE_REGION_CAPACITY];
extern uint64_t lwp_aggregate_counts[LWP_AGGREGATE_REGION_CAPACITY];
extern uint32_t lwp_aggregate_parents[LWP_AGGREGATE_REGION_CAPACITY]
                                     [LWP_AGGREGATE_PARENT_WORDS];
extern LWPAggregateFrame lwp_aggregate_stack[LWP_AGGREGATE_STACK_CAPACITY];
extern uint32_t lwp_aggregate_depth;
extern uint32_t lwp_aggregate_error;
}
#endif

#endif
