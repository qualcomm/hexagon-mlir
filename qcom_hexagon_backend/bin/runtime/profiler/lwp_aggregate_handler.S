#include "lwp_aggregate.h"

.text
.globl lwp_aggregate_handler
.falign
.type lwp_aggregate_handler,@function
.hidden lwp_aggregate_totals
.hidden lwp_aggregate_counts
.hidden lwp_aggregate_parents
.hidden lwp_aggregate_stack
.hidden lwp_aggregate_depth
.hidden lwp_aggregate_error

lwp_aggregate_handler:
  {
    allocframe(#48)
    memd(r29+#-16) = r5:4
    r5 = p3:0
  }
  {
    memd(r29+#16) = r3:2
    memd(r29+#8) = r1:0
  }
  {
    memw(r29+#0) = r5
    r3:2 = C15:14
  }
  {
    p0 = tstbit(r0,#0)
    r0 = lsr(r0,#1)
  }
  {
    if (p0) jump .Laggregate_exit
    r1 = add(pc,##lwp_aggregate_depth@PCREL)
  }
  {
    r4 = memw(r1+#0)
  }
  {
    p0 = cmp.eq(r4,#-1)
    if (p0.new) jump:nt .Laggregate_error
    r5 = add(r4,#1)
  }
  {
    memw(r1+#0) = r5
    r5 = #LWP_AGGREGATE_STACK_CAPACITY
  }
  {
    p0 = cmp.gtu(r5,r4)
    if (!p0.new) jump:nt .Laggregate_error
    r5 = add(pc,##lwp_aggregate_stack@PCREL)
  }
  {
    r5 = addasl(r5,r4,#4)
  }
  {
    memd(r5+#0) = r3:2
    memw(r5+#8) = r0
    r1 = #LWP_AGGREGATE_REGION_CAPACITY
  }
  {
    p0 = cmp.gtu(r1,r0)
    if (!p0.new) jump:nt .Laggregate_error
  }
  {
    jump .Laggregate_restore
  }

.Laggregate_exit:
  {
    r1 = add(pc,##lwp_aggregate_depth@PCREL)
  }
  {
    r4 = memw(r1+#0)
  }
  {
    p0 = cmp.eq(r4,#0)
    if (p0.new) jump:nt .Laggregate_error
    r4 = add(r4,#-1)
  }
  {
    memw(r1+#0) = r4
    r5 = #LWP_AGGREGATE_STACK_CAPACITY
  }
  {
    p0 = cmp.gtu(r5,r4)
    if (!p0.new) jump:nt .Laggregate_error
    r5 = add(pc,##lwp_aggregate_stack@PCREL)
  }
  {
    r5 = addasl(r5,r4,#4)
  }
  {
    r1 = memw(r5+#8)
    r4 = #LWP_AGGREGATE_REGION_CAPACITY
  }
  {
    p0 = cmp.eq(r1,r0)
    if (!p0.new) jump:nt .Laggregate_error
  }
  {
    p0 = cmp.gtu(r4,r0)
    if (!p0.new) jump:nt .Laggregate_error
    r4 = r0
  }
  {
    r1:0 = memd(r5+#0)
  }
  {
    r3:2 = sub(r3:2,r1:0)
    r5 = add(pc,##lwp_aggregate_totals@PCREL)
  }
  {
    r5 = addasl(r5,r4,#3)
  }
  {
    r1:0 = memd(r5+#0)
  }
  {
    r3:2 = add(r3:2,r1:0)
  }
  {
    p0 = cmp.gtu(r1,r3)
    if (p0.new) jump:nt .Laggregate_error
  }
  {
    p0 = cmp.eq(r1,r3)
    p1 = cmp.gtu(r0,r2)
  }
  {
    p0 = and(p0,p1)
    if (p0.new) jump:nt .Laggregate_error
  }
  {
    memd(r29+#32) = r3:2
    r5 = add(pc,##lwp_aggregate_counts@PCREL)
  }
  {
    r5 = addasl(r5,r4,#3)
  }
  {
    r1:0 = memd(r5+#0)
    r3:2 = combine(#0,#1)
  }
  {
    r3:2 = add(r3:2,r1:0)
  }
  {
    p0 = cmp.eq(r2,#0)
    p1 = cmp.eq(r3,#0)
  }
  {
    p0 = and(p0,p1)
    if (p0.new) jump:nt .Laggregate_error
  }
  {
    memd(r5+#0) = r3:2
    r5 = add(pc,##lwp_aggregate_totals@PCREL)
  }
  {
    r5 = addasl(r5,r4,#3)
    r3:2 = memd(r29+#32)
  }
  {
    memd(r5+#0) = r3:2
    r1 = add(pc,##lwp_aggregate_depth@PCREL)
  }
  {
    r2 = memw(r1+#0)
  }
  {
    p0 = cmp.eq(r2,#0)
    if (p0.new) jump:nt .Laggregate_restore
    r2 = add(r2,#-1)
  }
  {
    r5 = add(pc,##lwp_aggregate_stack@PCREL)
  }
  {
    r5 = addasl(r5,r2,#4)
  }
  {
    r0 = memw(r5+#8)
    r1 = #LWP_AGGREGATE_REGION_CAPACITY
  }
  {
    p0 = cmp.gtu(r1,r0)
    if (!p0.new) jump:nt .Laggregate_error
  }
  {
    r1 = lsr(r0,#5)
    r2 = and(r0,#31)
    r3 = mpyi(r4,#LWP_AGGREGATE_PARENT_WORDS)
  }
  {
    r3 = add(r3,r1)
    r5 = add(pc,##lwp_aggregate_parents@PCREL)
  }
  {
    r5 = addasl(r5,r3,#2)
  }
  {
    r1 = memw(r5+#0)
  }
  {
    r0 = setbit(r1,r2)
  }
  {
    memw(r5+#0) = r0
    jump .Laggregate_restore
  }

.Laggregate_error:
  {
    r5 = add(pc,##lwp_aggregate_error@PCREL)
  }
  {
    memw(r5+#0) = #1
  }

.Laggregate_restore:
  {
    r1 = memw(r29+#0)
    r5:4 = memd(r29+#40)
  }
  {
    r3:2 = memd(r29+#16)
    p3:0 = r1
  }
  {
    r1:0 = memd(r29+#8)
    dealloc_return
  }
.Laggregate_end:
.size lwp_aggregate_handler, .Laggregate_end-lwp_aggregate_handler
