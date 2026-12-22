# HexagonVectorizePackedGenericPass

## Overview

This pass vectorizes `linalg.generic` ops for Hexagon HVX, targeting tensors in
a **packed `[32, 2]` layout** — the canonical HVX layout where the innermost two
dimensions form a 128-byte vector register holding 64 f16 lanes (32 pairs).

The pass implements five key heuristics (stated in the source header):

1. **Prioritize loads/stores of the largest tensors** — identify "primary"
   packed tensors and use them as the vector lane template.
2. **Perform reductions in registers** — permute loop order to place reduction
   dims as the tightest inner loops so that a vector accumulator stays in a
   register across all reduction iterations, avoiding spills.
3. **Vectorize smaller tensor loads via loop permutations and splitting** — for
   `Nx32` inputs, split the relevant loop dim so that two 32-element halves can
   be loaded as one 64-lane vector, then unroll the split inner trip.
4. **Use shuffles on loaded values** — deinterleave, duplicate halves, or
   create alternating patterns to match the packed `[32,2]` interleaved layout.
5. **Use shuffles for stores** — deinterleave the 64-lane result vector into
   even/odd 32-lane halves for scalar reduction output.

Two rewrite patterns are registered:

| Pattern | Scope |
|---------|-------|
| `VectorizePackedGenericPattern` | Packed inputs/outputs (parallel or reduction) |
| `VectorizeUnpackedGenericPattern` | All-parallel, unpacked, statically shaped f16 tensors divisible by 64 |

---

## Worked Examples (Before / After IR)

### Example 1: `test_reduction_sum_of_squares` — Reduction in Registers

**Computation:** `output[b,po,pi,lane] = sum over r of (input[b,r,po,pi,lane]^2)`

This example showcases **heuristic 2** (reduction in registers via loop
permutation). The reduction dim `d1` (size 24) and the packed-outer reduction
dim `d4` (size 32) are placed as the innermost loops. The vector accumulator
lives in a register through all 24 iterations.

**Before** (`tensor<2x24x8x2x32x2xf16>` → `tensor<2x8x2x2xf16>`):

```mlir
func.func @test_reduction_sum_of_squares(%arg0: tensor<2x24x8x2x32x2xf16>)
    -> tensor<2x8x2x2xf16> {
  %cst = arith.constant 0.000000e+00 : f16
  %0 = tensor.empty() : tensor<2x8x2x2xf16>
  %1 = linalg.fill ins(%cst : f16) outs(%0 : tensor<2x8x2x2xf16>) -> tensor<2x8x2x2xf16>
  %2 = linalg.generic {
      indexing_maps = [affine_map<(d0,d1,d2,d3,d4,d5) -> (d0,d1,d2,d3,d4,d5)>,
                       affine_map<(d0,d1,d2,d3,d4,d5) -> (d0,d2,d3,d5)>],
      iterator_types = ["parallel","reduction","parallel","parallel","reduction","parallel"]}
      ins(%arg0 : tensor<2x24x8x2x32x2xf16>)
      outs(%1 : tensor<2x8x2x2xf16>) {
  ^bb0(%in: f16, %out: f16):
    %3 = arith.mulf %in, %in : f16    // square
    %4 = arith.addf %3, %out : f16    // accumulate
    linalg.yield %4 : f16
  } -> tensor<2x8x2x2xf16>
  return %2 : tensor<2x8x2x2xf16>
}
```

**After:**

```mlir
func.func @test_reduction_sum_of_squares(%arg0: tensor<2x24x8x2x32x2xf16>)
    -> tensor<2x8x2x2xf16> {
  %cst = arith.constant dense<0.000000e+00> : vector<64xf16>   // identity accumulator
  ...
  // Collapse packed tail [32,2] -> [64]
  %collapsed = tensor.collapse_shape %arg0 [[0],[1],[2],[3],[4,5]]
               : tensor<2x24x8x2x32x2xf16> into tensor<2x24x8x2x64xf16>

  // Outer parallel loops: batch(2), packedOuter(8), packedInner(2)
  scf.for %batch = 0 to 2 {
    scf.for %po = 0 to 8 {
      scf.for %pi = 0 to 2 {
        // *** Reduction loop — tightest inner, accumulator stays in register ***
        %acc = scf.for %r = 0 to 24 iter_args(%vecAcc = %cst) -> vector<64xf16> {
          %v = vector.transfer_read %collapsed[%batch, %r, %po, %pi, 0]
               {in_bounds = [true]} : tensor<2x24x8x2x64xf16>, vector<64xf16>
          %sq  = arith.mulf %v, %v : vector<64xf16>
          %sum = arith.addf %sq, %vecAcc : vector<64xf16>
          scf.yield %sum : vector<64xf16>
        }

        // Unroll packed-inner: deinterleave even/odd 32 lanes, reduce to scalar
        %even = vector.shuffle %acc, %acc [0,2,4,...,62] : vector<64xf16>   // 32 even lanes
        %s0   = vector.reduction <add>, %even : vector<32xf16> into f16
        tensor.insert %s0 into output[%batch, %po, %pi, 0]

        %odd  = vector.shuffle %acc, %acc [1,3,5,...,63] : vector<64xf16>   // 32 odd lanes
        %s1   = vector.reduction <add>, %odd : vector<32xf16> into f16
        tensor.insert %s1 into output[%batch, %po, %pi, 1]
      }
    }
  }
  return output
}
```

**Key points:**
- The loop permutation places the reduction dim `d1` as the innermost loop.
  The packed outer dim `d4` (size 32) is NOT emitted as a loop — it is folded
  into the 64-lane vector via the `[32,2]->[64]` collapse.
- The `vector<64xf16>` accumulator lives in a single HVX register for all 24
  iterations — no memory traffic for the accumulator.
- After the reduction loop, even lanes (packedInner=0 results) and odd lanes
  (packedInner=1 results) are extracted by deinterleaving, then each 32-lane
  half is reduced to a scalar via `vector.reduction <add>`.

---

### Example 2: `layer_norm` — Split Unrolling with Nx32 Repacking

**Computation:** `output = (input * rsqrt(variance/256 + eps)) * scale + bias`

This example showcases **heuristic 3** (split-loop vectorization of Nx32 inputs)
and **heuristic 4** (shuffle-based data reorganization).

**Before** (`tensor<2x24x8x2x32x2xf16>` → `tensor<2x24x8x2x32x2xf16>`):

```mlir
func.func @layer_norm(
    %arg0: tensor<2x24x8x2x32x2xf16>,   // input (packed 32x2)
    %arg1: tensor<2x8x2x2xf16>,          // variance (scalar per position)
    %arg2: tensor<24x32xf16>,            // scale  (Nx32 layout)
    %arg3: tensor<24x32xf16>             // bias   (Nx32 layout)
) -> tensor<2x24x8x2x32x2xf16> {
  ...
  linalg.generic {
      indexing_maps = [#identity6D,
                       #map(d0,d2,d3,d5),    // variance: scalar per output pos
                       #map(d1,d4),           // scale: indexed by [row, packedOuter]
                       #map(d1,d4),           // bias: same
                       #identity6D],
      iterator_types = ["parallel" x 6]}
  ^bb0(%in, %var, %scale, %bias, %out):
    %0 = divf %var, 256.0
    %1 = addf %0, eps
    %2 = rsqrt %1
    %3 = mulf %in, %2        // normalize
    %4 = mulf %3, %scale     // scale
    %5 = addf %4, %bias      // bias
    yield %5
  }
}
```

**After:**

```mlir
func.func @layer_norm(%arg0, %arg1, %arg2, %arg3) -> tensor<2x24x8x2x32x2xf16> {
  // Collapse packed tensors: [..,32,2] -> [..,64]
  %collapsed_input  = tensor.collapse_shape %arg0 ... into tensor<2x24x8x2x64xf16>
  %collapsed_output = tensor.collapse_shape %empty ... into tensor<2x24x8x2x64xf16>

  // Repack Nx32 scale: [24,32] -> [12,2,32] -> [12,64]
  %repacked_scale = tensor.expand_shape %arg2 [[0,1],[2]] -> tensor<12x2x32xf16>
                  |> tensor.collapse_shape [[0],[1,2]] -> tensor<12x64xf16>
  // Repack Nx32 bias: same
  %repacked_bias  = ... -> tensor<12x64xf16>

  // Loop nest: batch(2), po(8), pi(2), split_outer(12)
  scf.for %batch = 0 to 2 {
    scf.for %po = 0 to 8 {
      scf.for %pi = 0 to 2 {
        scf.for %split = 0 to 12 {    // was 0..24, now 0..12 (split by 2)
          // Preload repacked scale & bias (shared across even/odd unrolled iterations)
          %scale_vec = transfer_read %repacked_scale[%split, 0] : vector<64xf16>
          %even_scale = shuffle %scale_vec [0,0,1,1,...,31,31]   // lower 32, each lane duplicated
          %odd_scale  = shuffle %scale_vec [32,32,...,63,63]     // upper 32, each lane duplicated
          %bias_vec   = transfer_read %repacked_bias[%split, 0] : vector<64xf16>
          %even_bias  = shuffle %bias_vec [0,0,1,1,...,31,31]
          %odd_bias   = shuffle %bias_vec [32,32,...,63,63]

          // --- Unrolled iteration 0 (even row = split*2) ---
          %row_even = %split * 2
          // Variance: scalar pair via tensor.extract at [...,0] and [...,1]
          %var0 = tensor.extract %arg1[%batch, %po, %pi, 0]
          %var1 = tensor.extract %arg1[%batch, %po, %pi, 1]
          // Scalar computation: rsqrt((var/256)+eps) for each packed-inner lane
          %rs0 = rsqrt(divf(%var0, 256) + eps)
          %rs1 = rsqrt(divf(%var1, 256) + eps)
          // Interleave into alternating vec64: [rs0,rs1,rs0,rs1,...] matching [32,2] layout
          %rsqrt_vec = broadcast(%rs0)->vec32 | broadcast(%rs1)->vec32
                     |> shuffle [0,32,1,33,...,31,63]  // alternating
          // Load packed input
          %in_vec = transfer_read %collapsed_input[%batch, %row_even, %po, %pi, 0]
          // Compute: input * rsqrt * scale + bias — all vector<64xf16>
          %norm   = mulf %in_vec, %rsqrt_vec
          %scaled = mulf %norm, %even_scale
          %result = addf %scaled, %even_bias
          transfer_write %result -> output[%batch, %row_even, %po, %pi, 0]

          // --- Unrolled iteration 1 (odd row = split*2 + 1) ---
          %row_odd = %split * 2 + 1
          // Same pattern with %odd_scale, %odd_bias
          ...
        }
      }
    }
  }
  // Expand result back: [..,64] -> [..,32,2]
  %result = tensor.expand_shape %out ... into tensor<2x24x8x2x32x2xf16>
  return %result
}
```

**Key points:**
- **Nx32 repacking**: `[24,32]` → `[12,64]` merges two consecutive rows of 32
  into one 64-element vector, enabling a single HVX load for two rows.
- **Split loop**: the dim-1 loop (originally 0..24) becomes 0..12. The split
  factor is 2, and the loop body is unrolled twice (even row, odd row).
- **Preloading**: the repacked scale/bias vectors are loaded once per split
  iteration. The lower 32 lanes (even row's data) and upper 32 lanes (odd
  row's data) are separated via `vector.shuffle` with duplication masks
  `[0,0,1,1,...,31,31]` and `[32,32,...,63,63]` — each lane is duplicated to
  its adjacent position to match the `[32,2]` interleaved layout.
- **Scalar pair computation**: the variance is invariant across the packed
  dimensions (indexed by `(d0,d2,d3,d5)`), so it is extracted as a scalar pair
  (even/odd for `packedInner=0` and `=1`), rsqrt is computed as scalar, then
  the two scalars are broadcast and shuffled into alternating layout
  `[rs0,rs1,rs0,rs1,...]` to match the vector layout.
- **Three-pass body loading**: (1) scalars first → clone scalar ops like
  `divf/addf/rsqrt`, (2) repacked inputs → clone ops needing them, (3) packed
  inputs → clone remaining vector ops. This minimizes the amount of data that
  must live in vector form.

---

## Tensor Layout Conventions

### Packed `[32, 2]` layout

A tensor has a **packed layout** when its last two dimensions are exactly `[32, 2]`
(detected by `TensorInfo::hasPackedLayout`). This corresponds to 64 f16 values
stored as 32 interleaved pairs, filling one 128-byte HVX vector register.

The `canVectorizeAs64` predicate additionally requires `rank >= 2` (i.e. the
tensor has at least the two packed-tail dims plus potentially outer dims).

In the 64-lane vector, element `i` corresponds to:
- `packedOuter = i / 2` (which of the 32 pairs)
- `packedInner = i % 2` (which lane within the pair)

This interleaving means that after a `transfer_read` of the collapsed `[64]`
tensor, even-indexed lanes (0,2,4,...,62) correspond to `packedInner=0` and
odd-indexed lanes (1,3,5,...,63) correspond to `packedInner=1`.

### Nx32 repacked layout

Some inputs arrive with shape `[..., N, 32]` where `N` is even and the
second-to-last dim's indexing map result equals the `packedOuterDim` loop
dimension. Detected by `isNx32PackedOuterAccess`:

- Not packed itself (no `[32,2]` tail).
- Rank ≥ 2, last dim is 32, second-to-last dim `prev` is even.
- The last map result references `packedOuterDim` (the dimension that maps to
  the 32-wide packed outer axis).
- The second-to-last map result is an `AffineDimExpr` (a direct loop dim).

These tensors are repacked at runtime: `[..., N, 32]` → `[..., N/2, 2, 32]` →
`[..., N/2, 64]`, allowing a single 64-lane vector load to fetch two
consecutive rows.

---

## Analysis: `VectorizationStrategy`

### `analyze()`

Entry point that:
1. Classifies iterators into `parallelDims` and `reductionDims`.
2. Collects `TensorInfo` for all inputs and outputs.
3. Calls `identifyPrimaryTensors`.
4. Calls `identifySplitCandidates`.
5. Calls `computeLoopPermutation`.
6. Calls `computeInversePermutation`.

### `identifyPrimaryTensors`

Finds the packed tensors (inputs or outputs) with the maximum number of
elements. These drive the vectorization — their indexing maps determine how loop
IVs map to vector load indices. Multiple tensors can be "primary" if they share
the same element count and packed layout.

Inputs are stored as non-negative indices, outputs as negative indices (encoded
as `-(outputIndex + 1)`).

### `identifySplitCandidates`

For each non-packed input of rank ≥ 2:
- If the last dim is 32 → `splitFactor = 2` (two rows of 32 fill one 64-vec).
- If the last dim is 2 → `splitFactor = 32` (32 pairs of 2 fill one 64-vec).

Records a `SplitPlan{inputIndex, loopDim, splitFactor}` if:
- The `loopDim` (the second-to-last map result) is not one of the last two dims
  (not part of the packed tail).
- The output extent along that dim is evenly divisible by the split factor.

### `computeLoopPermutation` — Critical for In-Register Reduction

The loop permutation determines execution order and is the mechanism behind
**heuristic 2** (reduction in registers). The permutation is computed as:

1. The last two positions are always the packed tail dims (unchanged).
2. Position `numLoops - 3` (just outside packed tail) is reserved for the best
   split candidate's loop dim (if one exists).
3. All other dims are sorted with a stable comparator:
   - Non-split dims come before split dims.
   - Among non-split dims: non-reduction before reduction.
   - Stability preserves the original relative order within each class.

**Effect on reductions:** Reduction dims end up as the innermost loops (just
above the packed tail which is folded into the vector). This means the vector
accumulator for a reduction is initialized once, iterated over all reduction
trip counts in tight inner loops, and only then deinterleaved/reduced to
scalar — maximizing register reuse.

**Effect on splits:** The split dim is placed at position `numLoops - 3`, making
it the loop just outside the unrolled packed tail, enabling the preload +
unroll strategy for Nx32 inputs.

### `computeInversePermutation`

Simply computes `inversePermutation[loopPermutation[i]] = i`, used at code-gen
time to recover original loop IVs from the permuted loop nest IVs.

### `supportsNonPackedAccess`

For each non-packed input/output, validates that it can be handled by one of:
- **Scalar**: uses neither `packedOuterDim` nor `packedInnerDim` (or is rank-0).
- **Packed-inner pair**: uses only `packedInnerDim` (size 2) — accessed as
  two scalar extracts at indices `c0` and `c1`.
- **Nx32 repacked**: passes `isNx32PackedOuterAccess` check.

If an operand uses `packedOuterDim` in a way that doesn't match the Nx32
pattern, vectorization is rejected.

### `canVectorize`

Overall legality gate:
- Primary tensors identified.
- `numLoops >= 2`.
- Last iterator is parallel (the `packedInnerDim` is never a loop — it's
  unrolled or folded into the 64-lane vector).
- Second-to-last iterator is parallel or reduction.
- All inputs and outputs pass `supportsNonPackedAccess`.

---

## Code Generation: `VectorizePackedGenericPattern`

### Entry point: `matchAndRewrite`

1. Requires pure tensor semantics.
2. Runs `VectorizationStrategy::analyze()` and `canVectorize()`.
3. If reduction dims present and output is non-packed →
   `vectorizePackedReductionToScalarOutput`.
4. If reduction dims present and output is packed → reject (not supported).
5. Otherwise (all-parallel, packed output) → `vectorizeOp`.

---

### Path A: All-Parallel Packed — `vectorizeOp`

High-level flow:

```
1. Collapse output [..,32,2] -> [..,64]
2. collapseOrRepackInputs (each input: collapse / repack / keep)
3. Compute loop bounds applying loopPermutation:
   - For each permuted dim, look up original dim's extent
   - If the dim is the split dim, divide extent by splitFactor
4. scf.buildLoopNest (carries collapsed output tensor)
5. Loop body:
   a. If no split plan: emitVectorBody
   b. If split plan: preloadRepackedInputs, then emitUnrolledSplitBody
6. Expand result [..,64] -> [..,32,2]
7. Replace original op
```

#### `collapseOrRepackInputs`

For each input:
- **Packed** (`hasPackedLayout`): `tensor.collapse_shape [..,32,2] -> [..,64]`.
- **Nx32 repacked** (`isNx32PackedOuterAccess`): expand `[..,N,32]` →
  `[..,N/2,2,32]` then collapse `[..,N/2,2,32]` → `[..,N/2,64]`. Records
  `RepackedNx32Info{tensor, rowLoopDim}`.
- **Other**: unchanged (will be loaded as scalar).

#### `emitVectorBody`

Core per-iteration code generation. Takes the permuted loop IVs and:

1. **Reconstructs original IVs**: `originalIVs[loopPermutation[i]] = permutedIVs[i]`.

2. **Pass 1 — scalar inputs** (`loadScalarInput`):
   - For non-packed, non-repacked inputs:
     - If it uses `packedOuterDim` → fail.
     - If it uses `packedInnerDim` → extract pair `(even=extract[..,c0], odd=extract[..,c1])`.
     - Otherwise → extract single scalar.
   - Clone all body ops whose operands are now available (`cloneReadyBodyOps`-style logic).

3. **Pass 2 — repacked Nx32 inputs** (`loadRepackedInputs`):
   - If preloaded (from `preloadRepackedInputs`), use the preloaded vector directly.
   - Otherwise: compute `rowOuter = row / 2`, `rowInner = row % 2`, read
     `vector<64xf16>` from repacked tensor at `[.., rowOuter, 0]`, then
     `selectLowerOrUpper32` based on `rowInner != 0`, then
     `duplicateLowerOrUpperHalf64` to broadcast the 32 lanes to all 64 positions.
   - Clone newly-ready body ops.

4. **Pass 3 — packed inputs** (`loadPackedInputs`):
   - Read `vector<64xf16>` from collapsed tensor at `[.., c0]` using indices
     built by `buildCollapsedInputIndices`.
   - If the input's indexing map has a non-trivial permutation relative to the
     primary tensor, apply a `vector.shuffle` (`createShuffleForMap`) to
     rearrange lanes.
   - Clone all remaining body ops (by now all operands must be available).

5. **Materialize and write**: `materializeVector` on the yield operand, then
   `vector.transfer_write` to the collapsed output tensor.

The three-pass design ensures that scalar computations are done first (cheaper,
don't consume vector registers), followed by the heavyweight vector ops.

#### `cloneOpWithRepresentations`

When cloning a body op, this function picks the cheapest representation:

1. **Scalar path**: if all operands have a `scalar` representation, clone as a
   scalar op. Result stored as `scalar` in `ValueRep`.
2. **Pair path**: if all operands have `even`/`odd` representations, clone the
   op twice (once for even, once for odd). Result stored as `even`/`odd`.
3. **Vector path**: materialize all operands as `vector<64xf16>` and clone as
   a vector op. Result stored as `vector`.

This minimizes vector register pressure by keeping scalar-only dataflows in
scalar registers.

#### `preloadRepackedInputs`

Called when a split plan is active, before the unrolled body. For each repacked
input:
- Compute `repackedIdx` from the permuted IVs (same logic as `emitVectorBody`
  but using the split-outer IV).
- `transfer_read` the full `vector<64xf16>` from the repacked tensor.
- Split into `evenHalf` = lower 32 lanes duplicated to 64 (`createDuplicateHalfMask64(false)`).
- Split into `oddHalf` = upper 32 lanes duplicated to 64 (`createDuplicateHalfMask64(true)`).

These are passed to `emitUnrolledSplitBody` so both unrolled iterations can
reuse the single load.

#### `emitUnrolledSplitBody`

For `splitInner` in `[0, splitFactor)`:
1. Compute adjusted IV: `adjustedIV = outerIV * splitFactor + splitInner`.
2. Route the correct preloaded half (`evenHalf` for `splitInner=0`, `oddHalf`
   for `splitInner=1` when `splitFactor=2`).
3. Call `emitVectorBody` with the adjusted IVs.

---

### Path B: Reduction to Scalar — `vectorizePackedReductionToScalarOutput`

Handles the case where a packed input is reduced to a non-packed (scalar) output,
e.g. sum-of-squares.

**Key insight**: The `packedOuterDim` (size 32) is NOT emitted as an explicit
reduction loop. Instead, it is folded into the 64-lane vector (via the
`[32,2]->[64]` collapse), and after the reduction loop, the 64 lanes are
deinterleaved into even/odd halves and each half is reduced to a scalar. This
effectively performs the packed-outer reduction as a `vector.reduction` — much
cheaper than 32 scalar loop iterations.

High-level flow:

```
1. Validate: single non-packed output, f16, combiningKind detected from yield
2. Remove packedOuterDim from reductionDims (handled by deinterleave+reduce)
3. Build ReductionContext
4. collapsePackedInputs (collapse [..,32,2] -> [..,64])
5. buildOuterLoops (scf.for over parallel output dims, carries output tensor)
     buildReductionBody:
       a. Initialize vecAcc = identity vector (0 for add, 1 for mul, etc.)
       b. buildRedLoops (recursive scf.for over remaining reduction dims)
            - Load primary packed input as vec64
            - Load other packed inputs as vec64
            - Load non-packed inputs as scalar, broadcast to vec64
            - Map output block arg -> vecAcc
            - cloneReadyBodyOps (fixed-point until all cloned)
            - Return materialized yield value as new vecAcc
       c. Deinterleave even lanes [0,2,...,62] -> vector<32xf16>
          vector.reduction <combiningKind> -> scalar
          tensor.insert into output[.., 0]
       d. Deinterleave odd lanes [1,3,...,63] -> vector<32xf16>
          vector.reduction <combiningKind> -> scalar
          tensor.insert into output[.., 1]
6. Replace original op
```

#### `buildRedLoops` (recursive)

- **Recursive case** (`redIdx < numRedDims`): emit `scf.for` from `c0` to
  `redLoopExtents[redIdx]` step `c1`, carrying `vecAcc` as iter-arg. Recurse
  with `redIdx + 1`.
- **Base case** (`redIdx == numRedDims`): all reduction loops are now emitted;
  this is the innermost body:
  1. Load primary input: `buildCollapsedInputIndices` + `transfer_read`.
  2. Load other packed inputs similarly.
  3. Load non-packed inputs as scalars, `vector.broadcast` to `vector<64xf16>`.
  4. Map output block arg to current `vecAcc`.
  5. `cloneReadyBodyOps`: repeatedly iterate body ops, clone those whose
     operands are all mapped, until fixed-point.
  6. `materializeVector` on the yield operand → new `vecAcc`.

#### `buildOuterLoops` (recursive)

Emits nested `scf.for` over `outLoopDims`, each carrying the output tensor as
iter-arg. The base case calls `buildReductionBody`.

#### `buildOutLoopDimsAndExtents`

Extracts the parallel output dimensions from the output tensor's indexing map.
Validates that the last result references `packedInnerDim` (which is unrolled,
not looped) and removes it from the loop dims.

#### `cloneReadyBodyOps`

Fixed-point iteration: repeatedly scans all body ops and clones those whose
operands are all available in `valueMap`. Stops when a full pass clones nothing
new. This handles arbitrary op order in the `linalg.generic` body without
requiring topological sorting.

#### `createIdentityVector`

Creates the identity accumulator for the reduction kind:
- `ADD` → `dense<0.0>`
- `MUL` → `dense<1.0>`
- `MAXIMUMF` → `dense<-inf>`
- `MINIMUMF` → `dense<+inf>`

---

## Code Generation: `VectorizeUnpackedGenericPattern`

Handles all-parallel `linalg.generic` ops on **unpacked** tensors where the
element count is a multiple of the HVX lane width.

### Preconditions

- All iterators are parallel.
- All indexing maps are identity.
- All operands have the same static shape.
- Element type is f16.
- `numElements >= 64` and `numElements % 64 == 0`.
- Trailing dimension < 64 (otherwise the existing MLIR vectorizer handles it).

### Code generation

```
1. Flatten all tensors to 1D via tensor.collapse_shape
2. scf.for iv = 0 to numElements step 64:
     for each input:
       vector.transfer_read flatIn[iv], padding=poison, {in_bounds=[true]}
     clone body ops via IRMapping (scalar type -> vector<64xf16> type)
     vector.transfer_write result -> flatOut[iv]
3. Expand output back to original shape
4. Replace op
```

Body ops are cloned with `builder.clone` + `IRMapping`. Each cloned op's result
type is changed to `vector<64xf16>`, promoting scalar arithmetic to element-wise
vector arithmetic. For operands defined outside the body (constants, function
args), a `vector.broadcast` or `vector.splat` is inserted to match the vector
type.

---

## Shuffle / Lane Manipulation Helpers

These implement the data reorganization needed to bridge between the interleaved
`[32, 2]` packed layout and contiguous vector operations.

| Helper | Mask/Operation | Purpose |
|--------|---------------|---------|
| `createDeinterleaveMask(64, even=true)` | `[0,2,4,...,62]` | Extract even-indexed lanes (packedInner=0) |
| `createDeinterleaveMask(64, even=false)` | `[1,3,5,...,63]` | Extract odd-indexed lanes (packedInner=1) |
| `createHalfMask(64, upper=false)` | `[0,1,...,31]` | Select lower 32 lanes |
| `createHalfMask(64, upper=true)` | `[32,33,...,63]` | Select upper 32 lanes |
| `selectLowerOrUpper32` | runtime `arith.select` on half masks | Dynamic lower/upper selection |
| `createDuplicateHalfMask64(upper=false)` | `[0,0,1,1,...,31,31]` | Duplicate each lower lane to fill 64 |
| `createDuplicateHalfMask64(upper=true)` | `[32,32,33,33,...,63,63]` | Duplicate each upper lane to fill 64 |
| `duplicateLowerOrUpperHalf64` | runtime select between above | Dynamic duplicate for split unroll |
| `createInterleaveMask(32)` | `[0,32,1,33,...,31,63]` | Interleave two vec32 into vec64 |
| `createAlternateMask(64)` | `[0,32,0,32,...,0,32]` | Broadcast scalar pair alternating |
| `createDuplicateMask(64)` | `[0,0,0,...,0]` | Splat single lane to all 64 |
| `createAlternatingPairVector` | broadcast+shuffle | Build vec64 from even/odd scalar pair matching [32,2] layout |

---

## `ValueRep`: Multi-Representation Value Tracking

`ValueRep` tracks a value in up to four forms simultaneously:

| Field | Meaning |
|-------|---------|
| `scalar` | Single scalar `Value` (e.g. a constant or loop-invariant) |
| `even` | Scalar for `packedInner=0` lane |
| `odd` | Scalar for `packedInner=1` lane |
| `vector` | Full `vector<64xf16>` |

### `materializeVector`

Converts any available representation to `vector<64xf16>`:
- `vector` → return directly.
- `scalar` → `vector.broadcast` to 64 lanes.
- `even`/`odd` pair → `createAlternatingPairVector` (broadcast each to vec32,
  then interleave into alternating vec64).

Priority: vector > scalar > pair (scalar broadcast is cheaper than pair shuffle).

### `cloneOpWithRepresentations`

Drives the per-op cloning strategy. For each body op:

1. Check if ALL operands have scalar form → clone as scalar op.
2. Check if ALL operands have even/odd pair form → clone op twice (even inputs →
   even result, odd inputs → odd result).
3. Otherwise → materialize all operands as vectors → clone as vector op.

This greedy strategy ensures that scalar chains (like `rsqrt(divf(var, 256) + eps)`)
remain scalar until the point where they must interact with vector data, at which
point they are broadcast/shuffled into vector form.

---

## `VectorizeContext` Struct

Holds all state for the all-parallel packed code generation:

| Field | Description |
|-------|-------------|
| `op` | The `linalg.generic` being vectorized |
| `strategy` | The computed `VectorizationStrategy` |
| `outputType` | The packed output's `RankedTensorType` |
| `rank` | Rank of the primary/output tensor |
| `c0`, `c1` | `arith.constant 0/1 : index` |
| `collapsedInputs[]` | Collapsed/repacked/original input tensors |
| `isInputPacked[]` | Whether each input was collapsed as packed |
| `repackedInputs[]` | Optional `RepackedNx32Info` for each input |

---

## `ReductionContext` Struct

Holds all state for the reduction-to-scalar code generation:

| Field | Description |
|-------|-------------|
| `op` | The `linalg.generic` |
| `strategy` | The `VectorizationStrategy` |
| `loc` | Source location for created ops |
| `elementType` | Element type (f16) |
| `vec64Ty` | `vector<64xf16>` type |
| `kind` | `vector::CombiningKind` (ADD, MUL, etc.) |
| `c0`, `c1` | Index constants |
| `primaryInputIdx` | Index of the primary tensor |
| `outLoopDims[]` | Parallel dims for outer loops |
| `outLoopExtents[]` | Trip counts for outer loops |
| `redDims[]` | Reduction dims (minus packedOuter) |
| `redLoopExtents[]` | Trip counts for reduction loops |
| `collapsedInputs[]` | Collapsed input tensors |
| `collapsedInputPermMaps[]` | Permutation maps for collapsed inputs |

---

## Pass Registration

`HexagonVectorizePackedGenericPass` is a `func::FuncOp` pass that:
1. Creates a `RewritePatternSet`.
2. Inserts `VectorizePackedGenericPattern` and `VectorizeUnpackedGenericPattern`.
3. Runs `applyPatternsGreedily`.

No analysis passes are required. The patterns are independent — each
`linalg.generic` matches at most one pattern.
