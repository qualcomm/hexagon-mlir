// RUN: linalg-hexagon-opt %s -nsp-shard-planner -nsp-localize | FileCheck %s

// Tests that NSPLocalizePass accepts a tensor.extract_slice with a single
// dynamic size as a valid wrapper around bufferization.materialize_in_destination.
//
// Input pattern: 
//   result = linalg.generic {cos} ins(%src : tensor<256xf32>) -> tensor<256xf32>
//   partial = tensor.extract_slice result[0][%valid_count][1]
//   bufferization.materialize_in_destination %partial in %dest_sub
//
// The extract_slice has static zero offset, static unit stride, and exactly one
// dynamic size (%valid_count) on the split axis.  This is the partial-tile guard.
//
// NSPLocalize must:
//   1. traverse the extract_slice to identify the NSP write sink;
//   2. capture %valid_count (the single dynamic size) as the partial-tile guard;
//   3. localize the linalg.generic to the 4-element local tile (256 / 64 NSPs);
//   4. emit nsp.materialize_tile with valid_count = %valid_count instead of
//      rebuilding the extract_slice over the local tile.
//
// The test uses a 16x4 NSP grid (64 total shards), so each shard processes
// 256 / 64 = 4 elements.

module {
  func.func @cos_partial_tile(
      %src: tensor<256xf32>,
      %dest: memref<256xf32, strided<[1], offset: ?>>,
      %valid_count: index) {
    %init = tensor.empty() : tensor<256xf32>
    %result = linalg.generic {
      indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
      iterator_types = ["parallel"]
    } ins(%src : tensor<256xf32>) outs(%init : tensor<256xf32>) {
    ^bb0(%in: f32, %out: f32):
      %val = math.cos %in : f32
      linalg.yield %val : f32
    } -> tensor<256xf32>
    %dest_sub = memref.subview %dest[0] [%valid_count] [1]
        : memref<256xf32, strided<[1], offset: ?>>
        to memref<?xf32, strided<[1], offset: ?>>
    %partial = tensor.extract_slice %result[0] [%valid_count] [1]
        : tensor<256xf32> to tensor<?xf32>
    bufferization.materialize_in_destination %partial in writable %dest_sub
        : (tensor<?xf32>, memref<?xf32, strided<[1], offset: ?>>) -> ()
    return
  }
}

// CHECK: shard.grid @nsp
// CHECK-SAME: shape = 16x4

// CHECK-LABEL: func.func @cos_partial_tile(
// CHECK-SAME: %[[SRC:.*]]: tensor<256xf32>
// CHECK-SAME: %[[DEST:.*]]: memref<256xf32, strided<[1], offset: ?>>
// CHECK-SAME: %[[VC:.*]]: index

// The 256-element input tensor is sliced into the 4-element local tile
// (256 elements / 64 NSPs = 4 elements per NSP).
// CHECK: %[[IN_TILE:.*]] = shard.all_slice %[[SRC]] on @nsp
// CHECK-SAME: slice_axis = 0
// CHECK-SAME: tensor<256xf32> -> tensor<4xf32>

// The output init must match the local tile shape.
// CHECK: %[[LOCAL_INIT:.*]] = tensor.empty() : tensor<4xf32>

// The localized generic operates on the 4-element local tile.
// The entire linalg.generic header is printed on one line in the order:
//   linalg.generic {...} ins(...) outs(...) attrs = {nsp.localized ...}
// CHECK-SAME lines must follow that left-to-right order.
// CHECK: %[[LOCAL_RESULT:.*]] = linalg.generic
// CHECK-SAME: ins(%[[IN_TILE]]
// CHECK-SAME: outs(%[[LOCAL_INIT]]
// CHECK-SAME: nsp.localized
// CHECK: math.cos
// CHECK: -> tensor<4xf32>

// NSPLocalize must forward %valid_count (the dynamic size captured from the
// extract_slice wrapper) as the valid_count of the materialize_tile op.
// Without this, each NSP would incorrectly write a full 4-element tile even
// for the boundary tile that only has partial valid data.
// The dest passed to materialize_tile is the memref.subview of %dest, which
// has the dynamic type memref<?xf32, strided<[1], offset: ?>>.
// CHECK: nsp.materialize_tile %[[LOCAL_RESULT]] : tensor<4xf32>
// CHECK-SAME: into %{{.*}} : memref<?xf32, strided<[1], offset: ?>>
// CHECK-SAME: grid @nsp
// CHECK-SAME: split_axis = 0
// CHECK-SAME: tile_shape = [4]
// CHECK-SAME: valid_count = %[[VC]]

// The extract_slice and materialize_in_destination must be consumed by the
// localize pass; they must not appear in the localized output.
// CHECK-NOT: bufferization.materialize_in_destination
// CHECK-NOT: tensor.extract_slice %[[LOCAL_RESULT]]
