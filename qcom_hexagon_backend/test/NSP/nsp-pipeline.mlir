// RUN: linalg-hexagon-opt %s \
// RUN:   --pass-pipeline='builtin.module(nsp-shard{nsp-count=4 canonicalize=false})' \
// RUN:   | FileCheck %s

// CHECK: shard.grid @nsp

// CHECK-LABEL: func.func @vadd_1d
// CHECK-DAG: shard.all_slice %arg0 on @nsp grid_axes = [0, 1] slice_axis = 0 : tensor<128xf32> -> tensor<32xf32>
// CHECK-DAG: shard.all_slice %arg1 on @nsp grid_axes = [0, 1] slice_axis = 0 : tensor<128xf32> -> tensor<32xf32>
// CHECK: linalg.generic
// CHECK-SAME: ins({{.*}} : tensor<32xf32>, tensor<32xf32>)
// CHECK-SAME: outs({{.*}} : tensor<32xf32>)
// CHECK: shard.process_linear_index on @nsp : index
// CHECK: memref.subview %arg2[{{.*}}] [32] [1]
// CHECK: bufferization.materialize_in_destination
func.func @vadd_1d(%arg0: tensor<128xf32>, %arg1: tensor<128xf32>, %dest: memref<128xf32>) {
  %init = tensor.empty() : tensor<128xf32>
  %0 = linalg.generic {
    indexing_maps = [affine_map<(d0) -> (d0)>,
                     affine_map<(d0) -> (d0)>,
                     affine_map<(d0) -> (d0)>],
    iterator_types = ["parallel"]
  } ins(%arg0, %arg1 : tensor<128xf32>, tensor<128xf32>)
    outs(%init : tensor<128xf32>) {
  ^bb0(%a: f32, %b: f32, %c: f32):
    %add = arith.addf %a, %b : f32
    linalg.yield %add : f32
  } -> tensor<128xf32>
  bufferization.materialize_in_destination %0 in writable %dest
    : (tensor<128xf32>, memref<128xf32>) -> ()
  return
}

// CHECK-LABEL: func.func @vadd_2d
// CHECK: shard.all_slice {{.*}} slice_axis = 0 : tensor<128x32xf32> -> tensor<32x32xf32>
// CHECK: linalg.generic
// CHECK-SAME: ins({{.*}} : tensor<32x32xf32>, tensor<32x32xf32>)
// CHECK: memref.subview %arg2[{{.*}}, 0] [32, 32] [1, 1]
func.func @vadd_2d(%arg0: tensor<128x32xf32>, %arg1: tensor<128x32xf32>, %dest: memref<128x32xf32>) {
  %init = tensor.empty() : tensor<128x32xf32>
  %0 = linalg.generic {
    indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                     affine_map<(d0, d1) -> (d0, d1)>,
                     affine_map<(d0, d1) -> (d0, d1)>],
    iterator_types = ["parallel", "parallel"]
  } ins(%arg0, %arg1 : tensor<128x32xf32>, tensor<128x32xf32>)
    outs(%init : tensor<128x32xf32>) {
  ^bb0(%a: f32, %b: f32, %c: f32):
    %add = arith.addf %a, %b : f32
    linalg.yield %add : f32
  } -> tensor<128x32xf32>
  bufferization.materialize_in_destination %0 in writable %dest
    : (tensor<128x32xf32>, memref<128x32xf32>) -> ()
  return
}
