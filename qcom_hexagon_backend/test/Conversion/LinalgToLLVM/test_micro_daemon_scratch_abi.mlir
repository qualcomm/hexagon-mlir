// RUN: linalg-hexagon-opt %s -split-input-file \
// RUN:   --pass-pipeline='builtin.module(func.func(insert-scratch-arg{scratch=65536},inject-hmx-thread-id-arg,inject-hmx-vtcm-base-arg,inject-hmx-queue-arg,decompose-hexkl-matmul-to-daemon,memory-offsets))' \
// RUN:   | FileCheck %s

// This test locks the ABI composition for the HMX micro-daemon + VTCM scratch
// flow.  Two independent arg-injection mechanisms must coexist on the same func:
//
//   * insert-scratch-arg inserts the HVX {hexagon.scratch} memref at
//     getNumArguments()-6, i.e. BEFORE the 6 trailing grid/pid i32s.
//   * inject-hmx-{thread-id,vtcm-base,queue}-arg APPEND thread_id/vtcm_base/queue
//     at the tail, AFTER grid/pid.
//
// Because the two insertion points are disjoint, decompose-hexkl-matmul-to-daemon
// still finds thread_id/vtcm_base/queue at positions n-3/n-2/n-1, and
// memory-offsets services the worker-side HVX alloc out of the {hexagon.scratch}
// buffer (keyed on the attr + static shape) while ignoring the daemon's dynamic
// vtcm_base memref.

// A worker func that does BOTH: an HVX-side VTCM staging buffer (alloc/copy) and
// an HMX matmul.  scratch=65536 (a 2048-aligned HVX budget) drives the scratch
// arg; the hexkl.matmul drives the daemon decomposition.
func.func @daemon_hvx_scratch(%lhs: memref<32x32xf16>,
                              %rhs: memref<32x32xf16>,
                              %out: memref<32x32xf32>,
                              %hvx_in: memref<64xf32>,
                              %hvx_out: memref<64xf32>,
                              %num_programs_x: i32, %num_programs_y: i32,
                              %num_programs_z: i32,
                              %pid_x: i32, %pid_y: i32, %pid_z: i32) {
  // HVX worker compute staged through a VTCM (address space 1) buffer.
  %v = memref.alloc() : memref<64xf32, 1>
  memref.copy %hvx_in, %v : memref<64xf32> to memref<64xf32, 1>
  memref.copy %v, %hvx_out : memref<64xf32, 1> to memref<64xf32>
  memref.dealloc %v : memref<64xf32, 1>
  // HMX matmul, lowered by the daemon path to dispatch/wait_idle.
  hexkl.matmul ins(%lhs, %rhs : memref<32x32xf16>, memref<32x32xf16>)
               outs(%out : memref<32x32xf32>)
  return
}

// CHECK-LABEL: func.func @daemon_hvx_scratch(
// The original triton operands are preserved up front.
// CHECK-SAME:  memref<32x32xf16>
// CHECK-SAME:  memref<64xf32>
// The HVX {hexagon.scratch} arg is inserted BEFORE the 6 grid/pid i32s.
// CHECK-SAME:  memref<65536xi8, 1{{.*}}> {hexagon.scratch}
// CHECK-SAME:  i32
// The daemon tail (thread_id i32, vtcm_base memref<?xi8,1>, queue !llvm.ptr) is
// appended AFTER grid/pid.  Matching vtcm_base/queue only after the scratch arg
// and the i32s proves the two insertion points do not collide.
// CHECK-SAME:  memref<?xi8, 1{{.*}}>
// CHECK-SAME:  !llvm.ptr

// The worker HVX alloc is serviced from the {hexagon.scratch} buffer as a view;
// no VTCM alloc survives (the daemon path itself never allocates VTCM either).
// CHECK:       memref.view
// CHECK-NOT:   memref.alloc

// The hexkl.matmul was decomposed into the daemon dispatch/wait_idle protocol,
// so the worker submits K=32 jobs and never touches the HMX accumulator.
// CHECK:       hexkl.micro_hmx_dispatch
// CHECK:       hexkl.micro_hmx_wait_idle
