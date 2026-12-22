// RUN: linalg-hexagon-opt %s -nsp-materialize | FileCheck %s

// Tests the partial-tile guard path in NSPMaterializePass.
//
// When nsp.materialize_tile carries a valid_count operand, the materializer
// must compute each NSP's actual number of valid output elements instead of
// blindly writing a full tile.  For participant p (0-based, linearized across
// the 16x4 grid), the local valid count is:
//
//   local_valid = max(0, min(tile_size, valid_count - p * tile_size))
//
// The test uses a 16x4 grid (64 NSPs) and a 4-element local tile produced by
// splitting tensor<256xf32> across all 64 participants.
//
// The pfcc kernel writes only the first 192 of 256 elements, so the last
// 16 participants (p = 48..63) receive local_valid = 0, the participants at
// the boundary (p = 47) may receive 0 < local_valid < 4, and the rest write
// a full 4 elements.
//
// Expected NSPMaterialize behavior:
//   - detect the valid_count operand on nsp.materialize_tile;
//   - compute the participant's linear index (shard.process_linear_index);
//   - derive local_offset  = pid * tile_size;
//   - derive local_valid   = max(0, min(tile_size, valid_count - local_offset));
//   - slice the source tile to [0 : local_valid];
//   - build the destination subview at [local_offset : local_offset + local_valid];
//   - emit bufferization.materialize_in_destination for the partial write;
//   - erase the nsp.materialize_tile op.

module {
  shard.grid @nsp(shape = 16x4)

  func.func @materialize_partial_tile(
      %tile: tensor<4xf32>,
      %dest: memref<256xf32, strided<[1], offset: ?>>,
      %valid_count: index,
      %ntpc: i32,
      %num_cores: i32,
      %reserved0: i32,
      %tid: i32,
      %cid: i32,
      %reserved1: i32) {
    nsp.materialize_tile %tile : tensor<4xf32>
        into %dest : memref<256xf32, strided<[1], offset: ?>>
        grid @nsp
        split_axis = 0
        tile_shape = [4]
        valid_count = %valid_count
    return
  }
}

// CHECK-LABEL: func.func @materialize_partial_tile(
// CHECK-SAME: %[[TILE:.*]]: tensor<4xf32>
// CHECK-SAME: %[[DEST:.*]]: memref<256xf32, strided<[1], offset: ?>>
// CHECK-SAME: %[[VC:.*]]: index

// The materializer emits shard.process_linear_index and then decomposes the
// 2-D grid (16x4) into per-axis indices via divui / remui before computing
// the flat participant offset.  Match only the structurally important ops and
// use %{{.*}} for intermediate SSA names.
// CHECK: %[[PID:.*]] = shard.process_linear_index on @nsp : index
// CHECK: arith.divui %[[PID]], %{{.*}} : index
// CHECK: arith.remui %[[PID]], %{{.*}} : index

// The combined linear index is scaled by tile_size (4) to yield local_offset.
// Two muli ops are emitted: the first combines the per-axis indices back into
// a flat index, the second scales that index by tile_size.  Anchor on the
// subi that subtracts from valid_count to identify the correct local_offset.
// CHECK: arith.muli
// CHECK: %[[LOCAL_OFFSET:.*]] = arith.muli

// local_valid = max(0, min(tile_size, valid_count - local_offset))
// CHECK: %[[REMAINING:.*]] = arith.subi %[[VC]], %[[LOCAL_OFFSET]] : index
// CHECK: %[[CLAMPED:.*]] = arith.minsi %{{.*}}, %[[REMAINING]] : index
// CHECK: %[[LOCAL_VALID:.*]] = arith.maxsi %{{.*}}, %[[CLAMPED]] : index

// Slice the source tile to [0 : local_valid].
// CHECK: %[[SRC_SLICE:.*]] = tensor.extract_slice %[[TILE]][0] [%[[LOCAL_VALID]]] [1]
// CHECK-SAME: tensor<4xf32> to tensor<?xf32>

// Build the destination subview at [local_offset : local_offset + local_valid].
// CHECK: %[[DST_SUB:.*]] = memref.subview %[[DEST]][%{{.*}}] [%[[LOCAL_VALID]]] [1]
// CHECK-SAME: memref<256xf32, strided<[1], offset: ?>> to memref<?xf32

// Emit the partial write.
// CHECK: bufferization.materialize_in_destination %[[SRC_SLICE]] in writable %[[DST_SUB]]
// CHECK-SAME: (tensor<?xf32>, memref<?xf32

// The temporary op must be consumed.
// CHECK-NOT: nsp.materialize_tile
