// A returned output remains live across the next private call. The second
// call also introduces a different large buffer, so slot assignment must not
// reuse the first call's slot while its result is still used.
//
// RUN: linalg-hexagon-opt -hexagon-simple-extend-va='chunk-bytes=1048576' %s \
// RUN:   | FileCheck %s

func.func private @return_input(
    %arg0: memref<2x512x768xf32, strided<[?, ?, ?], offset: ?>>)
    -> memref<2x512x768xf32, strided<[?, ?, ?], offset: ?>> {
  return %arg0 : memref<2x512x768xf32, strided<[?, ?, ?], offset: ?>>
}

func.func private @consume_two(
    %arg0: memref<2x512x768xf32, strided<[?, ?, ?], offset: ?>>,
    %arg1: memref<2x512x768xf32, strided<[?, ?, ?], offset: ?>>) {
  return
}

// CHECK-LABEL: func.func public @main
// CHECK-SAME: ([[FD0:%.+]]: i32, [[FD1:%.+]]: i32)
func.func public @main(
    %arg0: memref<2x512x768xf32, strided<[?, ?, ?], offset: ?>>,
    %arg1: memref<2x512x768xf32, strided<[?, ?, ?], offset: ?>>) {
  %cast0 = memref.cast %arg0
      : memref<2x512x768xf32, strided<[?, ?, ?], offset: ?>>
      to memref<2x512x768xf32, strided<[?, ?, ?], offset: ?>>
  %result = func.call @return_input(%cast0)
      : (memref<2x512x768xf32, strided<[?, ?, ?], offset: ?>>)
      -> memref<2x512x768xf32, strided<[?, ?, ?], offset: ?>>
  %cast1 = memref.cast %result
      : memref<2x512x768xf32, strided<[?, ?, ?], offset: ?>>
      to memref<2x512x768xf32, strided<[?, ?, ?], offset: ?>>
  func.call @consume_two(%arg1, %cast1)
      : (memref<2x512x768xf32, strided<[?, ?, ?], offset: ?>>,
         memref<2x512x768xf32, strided<[?, ?, ?], offset: ?>>) -> ()
  return
}

// The returned %result keeps FD0 on slot 0. FD1 must receive a different slot.
// CHECK: [[VA0:%.+]] = hexagonmem.map_pa_to_va {{.*}}, [[FD0]] : memref<2x512x768xf32>
// CHECK: call @return_input
// CHECK: [[VA1:%.+]] = hexagonmem.map_pa_to_va {{.*}}, [[FD1]] : memref<2x512x768xf32>
// CHECK: [[FD1CAST:%.+]] = memref.cast [[VA1]]
// CHECK: call @consume_two([[FD1CAST]], {{.*}})
