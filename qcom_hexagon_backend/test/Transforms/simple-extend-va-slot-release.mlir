// Test for HexagonSimpleExtendVAPass slot lifetime management.
//
// Two large buffers (%arg0, %arg1, 2x512x768xf32 = 3 MiB each) are passed to
// a private callee, one call each. With a 1 MiB chunk size, each buffer is
// replaced by an i32 FD argument and mapped via hexagonmem.map_pa_to_va into
// a VA slot just before its call.
//
// The test checks that:
//   1. %arg0 is mapped into slot 0 and used by the first call.
//   2. Slot 0 is released (releaseSlot_dsp) right after the last use of the
//      mapped %arg0, i.e. after the first call.
//   3. %arg1 is then mapped into the freed slot 0 (slot reuse), rather than
//      taking a new slot, and used by the second call.
//   4. The remaining slots are released by releaseAllSlots_dsp before return.
//
// RUN: linalg-hexagon-opt -hexagon-simple-extend-va='chunk-bytes=1048576' %s \
// RUN:   | FileCheck %s

func.func private @consume(
    %arg0: memref<2x512x768xf32, strided<[?, ?, ?], offset: ?>>) {
  return
}

// CHECK-LABEL: func.func public @main
// CHECK-SAME: ([[FD0:%.+]]: i32, [[FD1:%.+]]: i32)
func.func public @main(
    %arg0: memref<2x512x768xf32, strided<[?, ?, ?], offset: ?>>,
    %arg1: memref<2x512x768xf32, strided<[?, ?, ?], offset: ?>>) {
  call @consume(%arg0)
      : (memref<2x512x768xf32, strided<[?, ?, ?], offset: ?>>) -> ()
  call @consume(%arg1)
      : (memref<2x512x768xf32, strided<[?, ?, ?], offset: ?>>) -> ()
  return
}

// CHECK: [[S0:%.+]] = arith.constant 0 : i32
// CHECK: [[M0:%.+]] = hexagonmem.map_pa_to_va [[S0]], [[FD0]] : memref<2x512x768xf32>
// CHECK: [[C0:%.+]] = memref.cast [[M0]]
// CHECK: call @consume([[C0]])
// CHECK: [[R0:%.+]] = arith.constant 0 : i32
// CHECK-NEXT: call @releaseSlot_dsp([[R0]]) : (i32) -> ()
// CHECK: [[S1:%.+]] = arith.constant 0 : i32
// CHECK: [[M1:%.+]] = hexagonmem.map_pa_to_va [[S1]], [[FD1]] : memref<2x512x768xf32>
// CHECK: [[C1:%.+]] = memref.cast [[M1]]
// CHECK: call @consume([[C1]])
// CHECK-NEXT: call @releaseAllSlots_dsp() : () -> ()
// CHECK-NEXT: return
