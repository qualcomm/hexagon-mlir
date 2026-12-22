// RUN: linalg-hexagon-opt %s \
// RUN:   --pass-pipeline='builtin.module(nsp-shard{nsp-count=4 canonicalize=false},shard-to-llvm)' \
// RUN:   | FileCheck %s

// End-to-end: linalg.generic -> shard planning -> localize -> materialize -> lower shard ops.
// After shard-to-llvm no shard/nsp ops should remain.

// CHECK-LABEL: func.func @vadd
// CHECK-NOT: shard.
// CHECK-NOT: nsp.
// CHECK: %[[MUL:.*]] = arith.muli %arg7, %arg3 : index
// CHECK: %[[IDX:.*]] = arith.addi %[[MUL]], %arg6 : index
// CHECK: %[[OFF:.*]] = arith.muli %[[IDX]], %{{.*}} : index
// CHECK: tensor.extract_slice %arg0[%[[OFF]]] [16] [1]
// CHECK: tensor.extract_slice %arg1
// CHECK: linalg.generic
// CHECK-SAME: ins({{.*}} : tensor<16xf32>, tensor<16xf32>)
// CHECK: memref.subview %arg2
// CHECK: bufferization.materialize_in_destination
func.func @vadd(%arg0: tensor<64xf32>, %arg1: tensor<64xf32>, %dest: memref<64xf32>,
                %ntpc: index, %num_cores: index, %reserved0: index,
                %tid: index, %cid: index, %reserved1: index) {
  %init = tensor.empty() : tensor<64xf32>
  %0 = linalg.generic {
    indexing_maps = [affine_map<(d0) -> (d0)>,
                     affine_map<(d0) -> (d0)>,
                     affine_map<(d0) -> (d0)>],
    iterator_types = ["parallel"]
  } ins(%arg0, %arg1 : tensor<64xf32>, tensor<64xf32>)
    outs(%init : tensor<64xf32>) {
  ^bb0(%a: f32, %b: f32, %c: f32):
    %add = arith.addf %a, %b : f32
    linalg.yield %add : f32
  } -> tensor<64xf32>
  bufferization.materialize_in_destination %0 in writable %dest
    : (tensor<64xf32>, memref<64xf32>) -> ()
  return
}
