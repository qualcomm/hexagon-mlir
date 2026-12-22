// Verifier tests for hexagonmem.map_pa_to_va: the mapped size in bytes is
// computed at compile time, so the result memref must have a static shape and
// an integer or float element type. Violations are reported at verification
// time rather than late during lowering to LLVM.
//
// RUN: linalg-hexagon-opt -split-input-file -verify-diagnostics %s

func.func @dynamic_shape(%slot: i32, %fd: i32) {
  // expected-error @+1 {{requires a statically shaped result memref}}
  %0 = hexagonmem.map_pa_to_va %slot, %fd : memref<?x1024xf32>
  return
}

// -----

func.func @non_scalar_element(%slot: i32, %fd: i32) {
  // expected-error @+1 {{requires an integer or float element type}}
  %0 = hexagonmem.map_pa_to_va %slot, %fd : memref<16xindex>
  return
}
