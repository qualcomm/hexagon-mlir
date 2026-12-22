// RUN: linalg-hexagon-opt %s -nsp-shard-planner | FileCheck %s --check-prefix=PLANNER
// RUN: linalg-hexagon-opt %s -nsp-shard-planner -nsp-localize | FileCheck %s --check-prefix=LOCALIZE

// This test validates the scatter-store path of the NSP sharding pipeline.
//
// Input:
//   A Triton-style pointwise kernel with a non-linear scatter store:
//     out[x0 + 64*x2 + 2048*x1] = in0[idx] + in1[idx]
//   where x0 = idx % 64, x1 = (idx // 64) % 3, x2 = idx // 192.
//   This is the RoPE (Rotary Position Embedding) reindex pattern produced by
//   torch.compile / Triton inductor for triton_poi_fused_add_6.
//
//   The linalg.generic has:
//     - two tensor<256xf32> inputs (ins-only)
//     - no DPS outs, no tensor result
//     - a body that computes global scatter index via integer arithmetic and
//       writes the result with memref.store inside scf.if
//
// Expected NSP sharding behavior:
//   Planner (nsp-shard-planner):
//     - detects the ins-only + memref.store pattern as a scatter generic
//     - annotates with nsp.scatter_shard, nsp.scatter_num_shards = 64,
//       nsp.scatter_grid = "nsp"
//     - does NOT emit shard.shard (avoids sharding-propagation on memref ops)
//
//   Localizer (nsp-localize):
//     - slices each tensor<256xf32> input into tensor<4xf32> per NSP
//       (256 / 64 = 4)
//     - emits shard.process_linear_index and computes nspOffset = procIdx * 4
//     - adjusts the external i32 tile base (%0 = arg7 * XBLOCK) to
//       (%0 + nspOffset) in the cloned body
//     - rebuilds the linalg.generic with local inputs and nsp.localized attr
//     - erases the original scatter generic

#map = affine_map<(d0) -> (d0)>

module {
  func.func @triton_poi_fused_add_scatter(
      %arg0: memref<*xf32>,
      %arg1: memref<*xf32>,
      %arg2: memref<*xf32>,
      %arg3: i32,
      %arg4: i32,
      %arg5: i32,
      %arg6: i32,
      %arg7: i32 {tt.divisibility = 16 : i32},
      %arg8: i32,
      %arg9: i32) {

    %c2048_i32 = arith.constant 2048 : i32
    %c192_i32  = arith.constant 192  : i32
    %c6144_i32 = arith.constant 6144 : i32
    %c6144     = arith.constant 6144 : index
    %c256_i32  = arith.constant 256  : i32
    %c256      = arith.constant 256  : index
    %c64_i32   = arith.constant 64   : i32
    %c3_i32    = arith.constant 3    : i32

    // %0 = program_id * XBLOCK  (global tile base, i32)
    %0 = arith.muli %arg7, %c256_i32 : i32
    %1 = arith.index_cast %0 : i32 to index

    // Load in0[base : base+256] into a flat alloc, then wrap as tensor.
    %reinterpret_cast = memref.reinterpret_cast %arg0 to
        offset: [%1], sizes: [256], strides: [1]
        : memref<*xf32> to memref<256xf32, strided<[1], offset: ?>>
    %2  = arith.addi %1, %c256 : index
    %3  = arith.minsi %2, %c6144 : index
    %4  = arith.maxsi %3, %1 : index
    %5  = arith.subi %4, %1 : index
    %alloc   = memref.alloc() : memref<256xf32>
    %sv0     = memref.subview %reinterpret_cast[0][%5][1]
               : memref<256xf32, strided<[1], offset: ?>> to
                 memref<?xf32, strided<[1], offset: ?>>
    %sv0_dst = memref.subview %alloc[0][%5][1]
               : memref<256xf32> to memref<?xf32, strided<[1]>>
    memref.copy %sv0, %sv0_dst
               : memref<?xf32, strided<[1], offset: ?>> to
                 memref<?xf32, strided<[1]>>
    %in0 = bufferization.to_tensor %alloc restrict writable
           : memref<256xf32> to tensor<256xf32>

    // Load in1[base : base+256] similarly.
    %reinterpret_cast_1 = memref.reinterpret_cast %arg1 to
        offset: [%1], sizes: [256], strides: [1]
        : memref<*xf32> to memref<256xf32, strided<[1], offset: ?>>
    %alloc_2 = memref.alloc() : memref<256xf32>
    %sv1     = memref.subview %reinterpret_cast_1[0][%5][1]
               : memref<256xf32, strided<[1], offset: ?>> to
                 memref<?xf32, strided<[1], offset: ?>>
    %sv1_dst = memref.subview %alloc_2[0][%5][1]
               : memref<256xf32> to memref<?xf32, strided<[1]>>
    memref.copy %sv1, %sv1_dst
               : memref<?xf32, strided<[1], offset: ?>> to
                 memref<?xf32, strided<[1]>>
    %in1 = bufferization.to_tensor %alloc_2 restrict writable
           : memref<256xf32> to tensor<256xf32>

    %cast = memref.cast %arg2 : memref<*xf32> to memref<?xf32>

    // Scatter-store generic: ins-only, no outs, non-linear reindex.
    //   out[x0 + 64*x2 + 2048*x1] = in0[idx] + in1[idx]
    linalg.generic {
      indexing_maps = [#map, #map],
      iterator_types = ["parallel"]
    } ins(%in0, %in1 : tensor<256xf32>, tensor<256xf32>) {
    ^bb0(%in: f32, %in_1: f32):
      %idx_index = linalg.index 0 : index
      %idx_i32   = arith.index_cast %idx_index : index to i32
      %global    = arith.addi %0, %idx_i32 : i32        // base + lane

      %x0        = arith.remsi %global, %c64_i32  : i32  // global % 64
      %div64     = arith.divsi %global, %c64_i32  : i32  // global / 64
      %x1        = arith.remsi %div64,  %c3_i32   : i32  // (global/64) % 3
      %x2        = arith.divsi %global, %c192_i32 : i32  // global / 192

      %part0     = arith.muli %x2, %c64_i32   : i32      // 64 * x2
      %part1     = arith.muli %x1, %c2048_i32 : i32      // 2048 * x1
      %scatter   = arith.addi %x0, %part0 : i32
      %scatter2  = arith.addi %scatter, %part1 : i32

      %inbounds  = arith.cmpi slt, %global, %c6144_i32 : i32
      %result    = arith.addf %in, %in_1 : f32

      scf.if %inbounds {
        %dst_idx = arith.index_cast %scatter2 : i32 to index
        memref.store %result, %cast[%dst_idx] : memref<?xf32>
      }
      linalg.yield
    }
    return
  }
}

// ---------------------------------------------------------------------------
// PLANNER checks: scatter generic is annotated with nsp.scatter_shard attrs.
// ---------------------------------------------------------------------------

// PLANNER: shard.grid @nsp
// PLANNER-SAME: shape = 16x4

// PLANNER-LABEL: func.func @triton_poi_fused_add_scatter

// PLANNER: linalg.generic
// PLANNER-SAME: nsp.scatter_grid = "nsp"
// PLANNER-SAME: nsp.scatter_num_shards = 64
// PLANNER-SAME: nsp.scatter_shard

// No shard.shard must be emitted (would break sharding-propagation on memrefs).
// PLANNER-NOT: shard.shard

// ---------------------------------------------------------------------------
// LOCALIZE checks: scatter generic is replaced by a shard-local one.
// ---------------------------------------------------------------------------

// LOCALIZE: shard.grid @nsp
// LOCALIZE-SAME: shape = 16x4

// LOCALIZE-LABEL: func.func @triton_poi_fused_add_scatter

// Each tensor<256xf32> input is sliced into tensor<4xf32> (256 / 64 = 4).
// LOCALIZE-DAG: %[[IN0_LOCAL:.*]] = shard.all_slice %{{.*}} on @nsp grid_axes = [0, 1] slice_axis = 0 : tensor<256xf32> -> tensor<4xf32>
// LOCALIZE-DAG: %[[IN1_LOCAL:.*]] = shard.all_slice %{{.*}} on @nsp grid_axes = [0, 1] slice_axis = 0 : tensor<256xf32> -> tensor<4xf32>

// Per-NSP offset: procIdx * 4.
// LOCALIZE: %[[PROC:.*]] = shard.process_linear_index on @nsp : index
// LOCALIZE: %[[PROC32:.*]] = arith.index_cast %[[PROC]] : index to i32
// LOCALIZE: %[[OFFSET:.*]] = arith.muli %[[PROC32]], %{{.*}} : i32

// Adjusted base = original_base + nspOffset.
// LOCALIZE: %[[ADJ_BASE:.*]] = arith.addi %{{.*}}, %[[OFFSET]] : i32

// New local scatter generic consumes sliced inputs with nsp.localized marker.
// LOCALIZE: linalg.generic
// LOCALIZE-SAME: ins(%[[IN0_LOCAL]], %[[IN1_LOCAL]] : tensor<4xf32>, tensor<4xf32>)
// LOCALIZE-SAME: nsp.localized

// Adjusted base feeds the global index arithmetic inside the body.
// LOCALIZE: arith.addi %[[ADJ_BASE]], %{{.*}} : i32

// Original scatter generic is erased: no nsp.scatter_shard must remain.
// LOCALIZE-NOT: nsp.scatter_shard

// LOCALIZE: return
