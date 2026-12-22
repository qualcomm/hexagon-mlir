// Tests for HexagonSimpleExtendVAPass.
//
// RUN: linalg-hexagon-opt -split-input-file %s -hexagon-simple-extend-va='chunk-bytes=1048576' | FileCheck %s

// ===----------------------------------------------------------------------===
// Test: large arg flows through subview before call to outlined callee.
// The subview reduces the arg to a small slice - callee receives small memref
// (not i32), while the main function gets map_pa_to_va for the large arg.
// ===----------------------------------------------------------------------===

// CHECK-LABEL: func.func private @test_callee_small_arg(
// Callee args are small - no transformation.
// CHECK-SAME:    %[[A0:.*]]: memref<256x768xf32
// CHECK-NOT:  hexagonmem.map_pa_to_va

// CHECK-LABEL: func.func public @test_large_arg_via_subview(
// Large arg becomes i32.
// CHECK-SAME:    %[[FD:[a-z0-9_]+]]: i32,
// The large arg is mapped (slot 0, FD arg) inside the loop body, before use.
// CHECK:     scf.for %[[IV:.*]] =
// CHECK:       %[[SLOT:.*]] = arith.constant 0 : i32
// CHECK:       %[[MAP:.*]] = hexagonmem.map_pa_to_va %[[SLOT]], %[[FD]] : memref<3072x768xf32>
// CHECK:       %[[VA:.*]] = memref.cast %[[MAP]] : memref<3072x768xf32> to memref<3072x768xf32, strided<[?, ?], offset: ?>>
// The subview slices the VA with the loop IV as row offset, yielding 256x768.
// CHECK:       %[[SUB:.*]] = memref.subview %[[VA]][%[[IV]], 0] [256, 768] [1, 1]
// CHECK-SAME:    : memref<3072x768xf32, strided<[?, ?], offset: ?>> to memref<256x768xf32, strided<[?, ?], offset: ?>>
// Callee called with the subview (memref<256x768xf32>), not the i32.
// CHECK:       call @test_callee_small_arg(%[[SUB]], {{.*}})
// All slots are released before the function returns.
// CHECK:     call @releaseAllSlots_dsp() : () -> ()
// CHECK-NEXT: return

func.func private @test_callee_small_arg(
    %arg0: memref<256x768xf32, strided<[?, ?], offset: ?>>,
    %arg1: memref<2x256xf32, strided<[?, ?], offset: ?>>) -> memref<2x256xf32, strided<[?, ?], offset: ?>> {
  return %arg1 : memref<2x256xf32, strided<[?, ?], offset: ?>>
}

func.func public @test_large_arg_via_subview(
    %arg218: memref<3072x768xf32, strided<[?, ?], offset: ?>>,
    %arg_out: memref<2x3072xf32>) {
  %c0 = arith.constant 0 : index
  %c256 = arith.constant 256 : index
  %c3072 = arith.constant 3072 : index
  scf.for %iv = %c0 to %c3072 step %c256 {
    %subview = memref.subview %arg218[%iv, 0] [256, 768] [1, 1]
        : memref<3072x768xf32, strided<[?, ?], offset: ?>>
        to memref<256x768xf32, strided<[?, ?], offset: ?>>
    %sub_out = memref.subview %arg_out[0, %iv] [2, 256] [1, 1]
        : memref<2x3072xf32> to memref<2x256xf32, strided<[3072, 1], offset: ?>>
    %cast_out = memref.cast %sub_out
        : memref<2x256xf32, strided<[3072, 1], offset: ?>> to memref<2x256xf32, strided<[?, ?], offset: ?>>
    %result = func.call @test_callee_small_arg(%subview, %cast_out)
        : (memref<256x768xf32, strided<[?, ?], offset: ?>>,
           memref<2x256xf32, strided<[?, ?], offset: ?>>) -> memref<2x256xf32, strided<[?, ?], offset: ?>>
  }
  return
}
