// RUN: linalg-hexagon-opt %s -linalg-to-llvm="dealloc-after-last-use=false" -split-input-file | FileCheck %s
//
// Buffer lifetimes across outlined (private) calls. A pass-through callee must
// not clone its argument, and the buffer is freed after its last use.

module {
  // Pass-through callee: returns its second argument.
  func.func private @merged(%a: memref<6x512x512xf32>,
                            %c: memref<6x512x512xf32>)
      -> memref<6x512x512xf32> {
    return %c : memref<6x512x512xf32>
  }

  // Callee returning fresh allocations.
  func.func private @outlined_12(%in: memref<2x3x512x512xf32>)
      -> (memref<2x3x512x512xf32>, memref<2x3x512x512xf32>) {
    %a = memref.alloc() : memref<2x3x512x512xf32>
    %b = memref.alloc() : memref<2x3x512x512xf32>
    return %a, %b : memref<2x3x512x512xf32>, memref<2x3x512x512xf32>
  }

  func.func @main(%x: memref<6x512x512xf32>) {
    %c0 = arith.constant 0 : index
    %cst = arith.constant 0.0 : f32
    %buf = memref.alloc() {alignment = 128 : i64} : memref<6x512x512xf32>
    memref.store %cst, %buf[%c0, %c0, %c0] : memref<6x512x512xf32>
    %p = call @merged(%x, %buf)
        : (memref<6x512x512xf32>, memref<6x512x512xf32>)
        -> memref<6x512x512xf32>
    %e = memref.expand_shape %p [[0, 1], [2], [3]] output_shape [2, 3, 512, 512]
        : memref<6x512x512xf32> into memref<2x3x512x512xf32>
    %r:2 = call @outlined_12(%e)
        : (memref<2x3x512x512xf32>)
        -> (memref<2x3x512x512xf32>, memref<2x3x512x512xf32>)
    return
  }
}

// The pass-through result is dropped: no clone inside @merged.
// CHECK-LABEL: llvm.func @merged(
// CHECK-NOT:   llvm.call @malloc
// CHECK:       llvm.return
// CHECK-NEXT:  }

// The buffer goes straight into both calls. It and both callee results are
// freed after the last call, behind a runtime ownership check
// (dealloc_helper), since the callee results may alias the buffer.
// CHECK-LABEL: llvm.func @main(
// CHECK:       %[[BUF:.+]] = llvm.call @malloc
// CHECK:       llvm.call @merged({{.*}}, %[[BUF]],
// CHECK:       %[[RES:.+]] = llvm.call @outlined_12(%[[BUF]],
// CHECK:       %[[R0:.+]] = llvm.extractvalue %[[RES]][0, 0]
// CHECK:       %[[R1:.+]] = llvm.extractvalue %[[RES]][1, 0]
// CHECK:       llvm.call @dealloc_helper
// CHECK:       llvm.call @free(%[[BUF]])
// CHECK:       llvm.call @free(%[[R0]])
// CHECK:       llvm.call @free(%[[R1]])
// CHECK:       llvm.return

// -----

// Escaping buffer: returned by a public function, never freed.
module {
  func.func @escapes() -> memref<6x512x512xf32> {
    %alloc = memref.alloc() {alignment = 128 : i64} : memref<6x512x512xf32>
    return %alloc : memref<6x512x512xf32>
  }
}

// CHECK-LABEL: llvm.func @escapes(
// CHECK:       llvm.call @malloc
// CHECK-NOT:   llvm.call @free
// CHECK:       llvm.return

// -----

// Buffer yielded from scf.if: freed after its use outside the if.
module {
  func.func @scf_if_yield(%cond: i1, %src: memref<1024xf32>,
                          %dst: memref<1024xf32>) {
    %result = scf.if %cond -> (memref<1024xf32>) {
      %buf = memref.alloc() : memref<1024xf32>
      memref.copy %src, %buf : memref<1024xf32> to memref<1024xf32>
      scf.yield %buf : memref<1024xf32>
    } else {
      %buf2 = memref.alloc() : memref<1024xf32>
      scf.yield %buf2 : memref<1024xf32>
    }
    memref.copy %result, %dst : memref<1024xf32> to memref<1024xf32>
    return
  }
}

// CHECK-LABEL: llvm.func @scf_if_yield(
// CHECK-NOT:   llvm.call @free
// CHECK:       "llvm.intr.memcpy"
// CHECK:       llvm.call @free
// CHECK:       llvm.return
