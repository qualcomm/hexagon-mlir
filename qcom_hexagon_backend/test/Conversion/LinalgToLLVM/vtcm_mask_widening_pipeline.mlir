// RUN: linalg-hexagon-opt -split-input-file %s \
// RUN:     -pass-pipeline='builtin.module(func.func(vtcm-mask-widening,vtcm-tiling),canonicalize, \
// RUN:         one-shot-bufferize,func.func(buffer-loop-hoisting),canonicalize,buffer-deallocation-pipeline)' \
// RUN: | FileCheck %s
//
// End-to-end check that VTCMMaskWideningPass and VTCMTilingPass both skip a
// terminal pure-elementwise i1-mask consumer. Its operands remain i1 and no
// intermediate i8 buffer is introduced, regardless of tensor size.

// -----

// Small terminal mask consumer.

#map = affine_map<(d0, d1) -> (d0, d1)>
module {
func.func @i1_mask_prefetched(%mask: memref<128x256xi1>, %x: memref<128x256xf32>, %z: memref<128x256xf32>) {
   %tmask = bufferization.to_tensor %mask restrict writable : memref<128x256xi1> to tensor<128x256xi1>
   %tx = bufferization.to_tensor %x restrict writable : memref<128x256xf32> to tensor<128x256xf32>
   %tz = bufferization.to_tensor %z restrict writable : memref<128x256xf32> to tensor<128x256xf32>

   %t3 = linalg.generic {
           indexing_maps = [#map, #map, #map],
           iterator_types = ["parallel", "parallel"]}
           ins(%tmask, %tx : tensor<128x256xi1>, tensor<128x256xf32>)
           outs(%tz : tensor<128x256xf32>) {
   ^bb0(%m: i1, %in: f32, %out: f32):
     %c0 = arith.constant 0.0 : f32
     %s = arith.select %m, %in, %c0 : f32
     linalg.yield %s : f32
   } -> tensor<128x256xf32>

   bufferization.materialize_in_destination %t3 in writable %z
      : (tensor<128x256xf32>, memref<128x256xf32>) -> ()
   return
 }
}

// CHECK-LABEL: @i1_mask_prefetched
// CHECK-NOT: memref<128x256xi8>
// CHECK-NOT: arith.extui
// CHECK-NOT: arith.trunci
// CHECK: linalg.generic
// CHECK-SAME: ins(%{{.*}} : memref<128x256xi1>, memref<128x256xf32>)
// CHECK: ^bb0(%{{.+}}: i1,
// CHECK: arith.select

// -----

// A pure-elementwise mask producer with a non-terminal result is still
// widened and staged. Its terminal consumer reads the widened DDR mask and
// truncates it only inside the generic body.

#map = affine_map<(d0, d1) -> (d0, d1)>
module {
func.func @i1_mask_producer_staged(%x: memref<128x256xf32>, %y: memref<128x256xf32>, %z: memref<128x256xf32>) {
   %tx = bufferization.to_tensor %x restrict writable : memref<128x256xf32> to tensor<128x256xf32>
   %ty = bufferization.to_tensor %y restrict writable : memref<128x256xf32> to tensor<128x256xf32>
   %tz = bufferization.to_tensor %z restrict writable : memref<128x256xf32> to tensor<128x256xf32>
   %mask_init = tensor.empty() : tensor<128x256xi1>

   %mask = linalg.generic {
           indexing_maps = [#map, #map, #map],
           iterator_types = ["parallel", "parallel"]}
           ins(%tx, %ty : tensor<128x256xf32>, tensor<128x256xf32>)
           outs(%mask_init : tensor<128x256xi1>) {
   ^bb0(%lhs: f32, %rhs: f32, %out: i1):
     %cmp = arith.cmpf ogt, %lhs, %rhs : f32
     linalg.yield %cmp : i1
   } -> tensor<128x256xi1>

   %result = linalg.generic {
           indexing_maps = [#map, #map, #map],
           iterator_types = ["parallel", "parallel"]}
           ins(%mask, %tx : tensor<128x256xi1>, tensor<128x256xf32>)
           outs(%tz : tensor<128x256xf32>) {
   ^bb0(%m: i1, %in: f32, %out: f32):
     %zero = arith.constant 0.0 : f32
     %selected = arith.select %m, %in, %zero : f32
     linalg.yield %selected : f32
   } -> tensor<128x256xf32>

   bufferization.materialize_in_destination %result in writable %z
      : (tensor<128x256xf32>, memref<128x256xf32>) -> ()
   return
 }
}

// CHECK-LABEL: @i1_mask_producer_staged
// CHECK: %[[MASK_VTCM:.+]] = memref.alloc() {alignment = 64 : i64} : memref<128x256xi8, 1>
// CHECK: linalg.generic
// CHECK-SAME: outs(%[[MASK_VTCM]] : memref<128x256xi8, 1>)
// CHECK: arith.extui
// CHECK: %[[MASK_DDR:.+]] = memref.alloc() {alignment = 64 : i64} : memref<128x256xi8>
// CHECK: memref.copy %[[MASK_VTCM]], %[[MASK_DDR]]
// CHECK: linalg.generic
// CHECK-SAME: ins(%[[MASK_DDR]]
// CHECK: ^bb0(%[[MASK_ARG:.+]]: i8,
// CHECK: %[[TRUNC:.+]] = arith.trunci %[[MASK_ARG]] : i8 to i1
// CHECK: arith.select %[[TRUNC]]

// -----

// Large terminal mask consumer.

#map = affine_map<(d0, d1) -> (d0, d1)>
module {
func.func @i1_mask_tiled(%mask: memref<4096x8192xi1>, %x: memref<4096x8192xf32>, %z: memref<4096x8192xf32>) {
   %tmask = bufferization.to_tensor %mask restrict writable : memref<4096x8192xi1> to tensor<4096x8192xi1>
   %tx = bufferization.to_tensor %x restrict writable : memref<4096x8192xf32> to tensor<4096x8192xf32>
   %tz = bufferization.to_tensor %z restrict writable : memref<4096x8192xf32> to tensor<4096x8192xf32>

   %t3 = linalg.generic {
           indexing_maps = [#map, #map, #map],
           iterator_types = ["parallel", "parallel"]}
           ins(%tmask, %tx : tensor<4096x8192xi1>, tensor<4096x8192xf32>)
           outs(%tz : tensor<4096x8192xf32>) {
   ^bb0(%m: i1, %in: f32, %out: f32):
     %c0 = arith.constant 0.0 : f32
     %s = arith.select %m, %in, %c0 : f32
     linalg.yield %s : f32
   } -> tensor<4096x8192xf32>

   bufferization.materialize_in_destination %t3 in writable %z
      : (tensor<4096x8192xf32>, memref<4096x8192xf32>) -> ()
   return
 }
}

// CHECK-LABEL: @i1_mask_tiled
// CHECK-NOT: memref<4096x8192xi8>
// CHECK-NOT: arith.extui
// CHECK-NOT: arith.trunci
// CHECK-NOT: scf.for
// CHECK: linalg.generic
// CHECK-SAME: ins(%{{.*}} : memref<4096x8192xi1>, memref<4096x8192xf32>)
// CHECK: ^bb0(%{{.+}}: i1,
// CHECK: arith.select
