# HMX Daemon Matmul Decomposition: Design and Roadmap

**Status:** This is the high-level design for `DecomposeHexKLMatmulToDaemonPass`
and its future enhancements. The current tree includes static VTCM-aware
planning for u8i8 and FP16, uses the existing micro-daemon job ABI, and has an
FP16 DDR-to-AH activation packer. Transform coverage exists in MLIR tests; full
runtime correctness and performance signoff should be tracked separately from
implementation status.

## Scope

This document describes the pass that lowers `hexkl.matmul` operations to
compiler-generated VTCM preparation, HMX micro jobs, and output handling
serviced by the dedicated HMX daemon. It covers both supported paths:

- **u8i8:** signed int8 operands with int32 accumulation/output; the HMX path
  uses unsigned activations and signed weights with the backend's correction
  logic.
- **FP16:** f16 operands and HMX accumulation, with either f16 or f32 output.

This is distinct from `DecomposeHexKLMatmulPass`, which emits inline HMX
operations on the caller's thread rather than dispatching work to the daemon.

## Design Summary

The decomposition pass assigns each matmul a VTCM execution plan, then emits
loops that prepare activation and weight tiles, dispatch HMX work, and
convert/store completed results. The daemon owns HMX execution and the physical
accumulator; compiler-generated worker code owns staging, VTCM offsets, queue
submission, and result placement.

The design has four core rules:

1. **Plan VTCM before emitting the loops.** The selected plan determines whether
   the matmul keeps the full K/N working set resident, streams N output groups,
   or streams K windows.
2. **Keep the existing micro-job ABI.** A job covers one N32 output tile and one
   or more consecutive K32 tiles. The `n_blocks` field selects single-K or
   deep-K execution; a job does not represent a multi-N macro operation.
3. **Respect one physical HMX accumulator.** A given N32 output tile owns the
   accumulator from its first K dispatch through its final readout. K-split jobs
   remain on the same lane; another job must not clear or reuse the accumulator
   in between.
4. **Separate data layout work from HMX work.** HVX/runtime helpers prepare HMX
   activation/weight layouts and unpack results; the daemon runs the HMX
   operations.

Deep-K dispatch reduces queue traffic: instead of submitting one job for every
K32 tile, the compiler groups consecutive tiles up to the addon's deep-mode
limit. The current limits are 64 K tiles for u8i8 and 32 for FP16.

## Tile Geometry and Data Paths

The HMX tile geometry and per-tile VTCM storage differ by operand type:

- **u8i8:** Physical tile 64 × 32 × 32; activation 2,048 B; weight 1,024 B;
  accumulator readout 8,192 B (int32).
- **FP16:** Physical tile 32 × 32 × 32; activation 2,048 B; weight 2,048 B;
  accumulator readout 2,048 B (f16).

All tiles in a dispatched HMX operation are physical tiles. The VTCM planner
currently handles complete tiles; padding and partial-tile HMX execution are not
generally supported.

### u8i8 path

- Activation preparation converts DDR row-major data to the HMX activation
  layout. Weight preparation converts row-major int8 tiles to weight-horizontal
  layout.
- The daemon clears the int32 accumulator when beginning an output tile,
  performs one or more K32 products, and reads the completed accumulator back.
- Accumulator readout uses four 8-bit activation-layout planes, which HVX
  reorders into int32 output tiles. Adjacent N32 tiles can be unpacked/stored
  together when the selected output group allows it.

### FP16 path

- **Activation preparation is implemented:** `hexkl.pack_activation_k_f16` reads
  a DDR activation stripe using its row stride and packs consecutive K32 tiles
  directly into VTCM activation-horizontal layout. It processes adjacent tiles
  in pairs and handles an odd final tile separately. This avoids the former
  flat-VTCM-tile followed by VTCM-to-VTCM conversion sequence.
- Weight preparation continues to use the FP16 row-major-to-weight-horizontal
  helper. The daemon dispatches f16 jobs using the existing `job_kind = "f16"`
  path and the 32-K-tile deep-mode limit.
- For **f32 output**, `hexkl.unpack_accumulator_f16_to_f32` unpacks the f16
  accumulator tile, widens it, and writes the selected row-major output tile.
- For **f16 output**, the path reads the accumulator into VTCM, converts
  activation-horizontal layout to flat row-major layout, then copies the tile to
  the DDR output with `hexkl.copy_f16_tile`.

The FP16 planner, static-tile emission, activation pack operation, and output
paths are present in the current implementation. The transform tests exercise
full-output, N-streamed, K/N-streamed, deep-K, dynamic fallback, and both output
types. These compiler tests do not by themselves establish device-level
numerical or performance signoff.

## VTCM Budget and Planner

The planner uses a compile-time-configured **per-worker** budget. The default is
512 KiB. The resolved value must be the same in pass planning and launcher
reservation; otherwise, the generated offsets and actual allocation can
disagree. The daemon's HMX configuration block is a separate allocation reserved
once for the daemon (currently 16 KiB), not once per worker or queued job.

For a matmul with `kTiles = K / 32` and `nTiles = N / 32`, the planner accounts
for activation staging, weight staging, retained output-group tiles, conversion
scratch, alignment, and any other worker-owned region. The byte sizes listed
above are used for the relevant data type.

The planner selects among three strategies:

- **FullOutputStripe:** Keep the full-K activation panel, all weights, and the
  output stripe resident when they fit. HMX still processes one N32 accumulator
  tile at a time; the larger output group is a staging/retention choice, not
  parallel accumulator capacity.
- **NStreamed:** Keep full K resident but process N in the widest output groups
  that fit. Reuse activation preparation across groups/stripes where the emitted
  schedule permits it.
- **KNStreamed:** When full-K residency does not fit, select a K window that
  fits, then process compatible N groups. The worker stages each window
  contiguously before dispatching it and waits before reusing that storage in
  the current non-pipelined schedule.

`hmxN32GroupLimit = 0` allows the planner to choose the largest group that fits.
A positive value caps the group width; it does not force an allocation that
exceeds the budget. The final output group may contain fewer whole N32 tiles
than the reserved maximum width. This flag is here mostly to explore different
tiles sizes to find profitable configuration.

Planning is local to one matmul today. It does not perform graph-wide allocation
or account for all cross-operation live tensors; upstream VTCM reservation and
fusion decisions remain separate concerns.

## Current Shape and Scheduling Behavior

- **Static, full-tile u8i8:** Uses the VTCM-aware planner. The static u8i8 path
  rejects shapes whose physical M/K/N tile requirements are not met; partial
  physical tiles are not silently padded.
- **Static, full-tile FP16:** Uses the FP16 VTCM-aware planner. Dynamic FP16
  shapes and static shapes with unsupported physical tails use the legacy ring
  lowering.
- **Worker parallelism:** The decomposition emits one matmul's tiled work for a
  worker. The launcher runs worker copies with distinct thread IDs; the pass
  does not split one `hexkl.matmul` into independent M-stripe workers.
- **Queue/accumulator ownership:** `clear_acc` is set only on the first K chunk
  and `write_out` only on the final chunk. The daemon keeps servicing a lane
  while its accumulator has a partial K result, preventing another worker from
  clobbering that accumulator.

## Implemented Foundation

The current design and implementation include:

- A per-worker VTCM budget and three static planner strategies for u8i8 and
  full-tile FP16.
- Existing micro jobs with deep-K batching; no multi-N macro-job ABI is
  required.
- Static FP16 activation packing directly from DDR to AH layout.
- FP16-to-f32 direct unpack/widen/store and FP16-to-f16 layout-convert/copy
  paths.
- Legacy ring lowering retained for dynamic shapes and the documented fallback
  cases.

Key implementation and test locations:

- `qcom_hexagon_backend/lib/Transforms/DecomposeHexKLMatmulToDaemonPass.cpp`
- `qcom_hexagon_backend/bin/runtime/HMXMicroDaemon/HMXMicroDaemon.cc`
- `qcom_hexagon_backend/bin/runtime/HVXLayoutTransformFunctions.cpp`
- `qcom_hexagon_backend/test/Transforms/decompose-hexkl-matmul-to-daemon.mlir`
- `qcom_hexagon_backend/test/Conversion/HexKLToLLVM/micro_ops_lowering.mlir`
