# External VTCM Scratch Design

## Status

This document describes the current external VTCM scratch design implemented in the Hexagon backend.

It is intended as a developer reference for:

- how Triton options enable the flow,
- how the compiler pipeline transforms IR,
- how the wrapper allocates and passes VTCM scratch,
- how multithreaded/SPMD launch uses per-instance slices,
- what the major operating modes are,
- and what limitations still exist.

This document focuses on the landed design, not older experiments unless they help explain why the current design exists.

---

## 1. Problem Statement

Many Triton kernels benefit from using VTCM for tiled working sets instead of repeatedly using DDR-backed buffers. Historically, kernels could create VTCM buffers internally with `hexagonmem.alloc`, but that model has limitations:

1. the compiler cannot easily coordinate all allocations against a single explicit per-instance budget,
2. runtime ownership of VTCM is implicit,
3. multithreaded/SPMD execution needs each program instance to use a disjoint VTCM region,
4. and it is difficult to reason about total VTCM usage across the wrapper and the kernel ABI.

The external scratch design makes VTCM usage explicit:

- the wrapper allocates VTCM,
- each kernel instance receives a statically typed scratch slice,
- the compiler rewrites eligible VTCM allocs into views into that slice,
- and compile-time checks verify that the required allocation plan fits inside the declared scratch budget.

---

## 2. Design Goals

The design has the following goals:

1. **Make VTCM usage explicit in the ABI**  
   The kernel should be able to receive a dedicated scratch argument instead of relying only on internal allocs.

2. **Enable compile-time planning**  
   Once scratch is a statically sized memref argument, the compiler can validate that all replaced VTCM allocs fit in the available bytes.

3. **Support SPMD/multithreaded launch**  
   If multiple program instances execute, each must receive a distinct slice of the overall VTCM allocation.

4. **Preserve a fallback mode**  
   If no external scratch argument is present, the backend should still be able to collapse eligible VTCM allocs into a single internal allocation.

5. **Keep the transformation simple**  
   The current memory planner uses a static linear layout with alignment, without lifetime analysis.

---

## 3. High-Level Flow

The end-to-end flow is:

1. Triton/launcher options set a per-instance `scratch` size.
2. The Linalg-to-LLVM pipeline sees `scratch > 0` and enables the external scratch flow.
3. `InsertScratchArgPass` adds a function argument:
   `memref<Nxi8, 1> {hexagon.scratch}`
4. `MemoryOffsetsPass` finds eligible VTCM allocs and replaces them with `memref.view` operations into that scratch argument.
5. The wrapper allocates **total scratch = per-instance scratch × number of launched program instances**.
6. In multithreaded/SPMD mode, each closure gets its own non-overlapping slice.
7. The kernel executes using views into wrapper-owned VTCM.

### Data Flow Diagram

```text
Python/Triton options
    |
    |  scratch = N bytes per instance
    v
MLLVMIRTranslation
    |
    v
LinalgToLLVMPass pipeline
    |
    |-- VTCMTilingPass      (tiles within per-instance budget)
    |-- InsertScratchArg    (adds memref<Nxi8,1> {hexagon.scratch})
    `-- MemoryOffsetsPass   (allocs -> memref.view into scratch)
    |
    v
Object code + metadata(scratch=N)
    |
    v
driver.py / launcher
    |
    |-- allocate total VTCM = N * prod(grid)
    |-- construct per-instance descriptors/slices
    `-- call wrapper/kernel ABI
    |
    v
Hexagon execution
```

---

## 4. Modes of Operation

The implementation intentionally supports two compiler-side modes and two runtime calling shapes.

### 4.1 Compiler Modes

#### Mode A: External scratch mode

Enabled when `scratch > 0`.

- `InsertScratchArgPass` injects `memref<Nxi8, 1> {hexagon.scratch}`.
- `MemoryOffsetsPass` uses that argument as the backing buffer.
- Eligible VTCM allocs are replaced by `memref.view` operations.
- The pass validates that the required bytes fit within `N`.

This is the main feature described in this document.

#### Mode B: Fallback/internal mode

Used when no `hexagon.scratch` argument is present.

- `MemoryOffsetsPass` still collects eligible VTCM allocs.
- Instead of using an argument, it creates one internal `hexagonmem.alloc` at function entry.
- Original allocs are rewritten as views into that internal buffer.

This mode preserves the memory-collapsing behavior even without wrapper-managed external scratch.

### 4.2 Runtime Calling Shapes

The wrapper has two calling forms for the scratch argument:

#### Direct memref-descriptor form

Used when `output_profs` is empty.

The ABI passes the VTCM scratch as flattened memref descriptor fields:

- allocated pointer
- aligned pointer
- offset
- size
- stride

#### Wrapped input-struct form

Used when `output_profs` is non-empty.

The ABI passes a `void *` which points to a wrapper-side `FuncInput<int8_t, 1>` structure containing the scratch descriptor.

This asymmetry already exists in the wrapper calling convention and external scratch follows that convention.

#### Why 5 fields and not a single struct pointer

The scratch buffer is a **ranked, static-size** memref (`memref<Nxi8, 1>`). When
`ConvertMemRefToLLVM` lowers a ranked memref to LLVM IR, it **unpacks** the descriptor
into 5 individual scalar arguments passed directly in registers/stack slots:

```
memref<Nxi8, 1>  →  (int8_t* allocated, int8_t* aligned, int64_t offset,
                      int64_t sizes[0], int64_t strides[0])
```

This is the standard MLIR calling convention for ranked memrefs, defined in
`mlir/lib/Conversion/MemRefToLLVM/`. The compiled `.so` expects exactly these 5
scalars at fixed argument positions — the wrapper has no choice but to match them.

This is different from tensor inputs, which are **unranked** memrefs (`memref<*xf32>`).
Unranked memrefs lower to a `{i64 rank, void* descriptor}` struct passed as a single
pointer, because the rank is unknown at compile time and must be heap-allocated.

| Arg type | MLIR type | LLVM lowering | Wrapper passes |
|----------|-----------|---------------|----------------|
| Tensor | `memref<*xf32>` (unranked) | pointer to `{rank, descriptor}` struct | single `void*` |
| VTCM scratch | `memref<Nxi8, 1>` (ranked, static) | 5 unpacked scalars | 5 separate args |
| Scalar | `i32` | `i32` | direct value |

The scratch buffer uses a ranked memref deliberately: the static size `N` is what
allows `MemoryOffsetsPass` to validate at compile time that all kernel allocations
fit within the declared budget. Switching to an unranked memref would collapse the
5 fields into a single pointer but would lose the static size information that makes
compile-time validation possible.

The wrapper is a **runtime caller** of a **compiler-generated callee**. The callee's
signature is fixed by `ConvertMemRefToLLVM`. The wrapper must match it independently —
not because it understands the compiler pipeline, but because both sides must agree on
the same ABI contract.

---

## 5. Flow from Triton to the Final Product

This section answers the practical question: **where does the feature start, and how does it propagate to the final executable behavior?**

### 5.1 Python options

In `qcom_hexagon_backend/backend/hexagon_options.py`:

- `enableVTCMTiling` controls whether tiling into VTCM is enabled,
- `scratch` is the per-instance external VTCM scratch size in bytes.

Important point:

- `scratch = 0` means external scratch is disabled,
- `scratch > 0` enables the external scratch flow.

### 5.2 Translation into pipeline options

In `MLLVMIRTranslation.cpp`, the backend reads:

- `enableVTCMTiling`
- `scratch`

from `arch_kwargs`.

These become pass pipeline options.

### 5.3 Pass pipeline construction

In `LinalgToLLVM/LinalgToLLVMPass.cpp`, the pipeline runs in the following order:

- `VTCMTilingPass` runs when `enableVTCMTiling || scratch > 0`.
- `FormVirtualThreadsPass` runs when `enableMultiThreading` is true. This pass tiles `linalg.generic` ops into `scf.forall` loops for intra-kernel async DMA pipelining. It is **not** related to SPMD grid-level threading.
- Several other lowering passes run (bufferization, vectorization, etc.).
- `ConvertToHexagonmemPass` runs when `enableConvertToHexagonmem` is true.
- When `scratch > 0`, the pipeline also runs (after the above):
  - `InsertScratchArgPass`
  - `MemoryOffsetsPass`

So the external scratch feature is not just a runtime option; it changes the IR pipeline.

### 5.4 Metadata propagation to runtime

The compile-time `scratch` value is stored into metadata and later recovered by `driver.py` and passed into the launcher.

This ensures runtime and compile-time agree on the scratch contract.

### 5.5 Wrapper code generation

In `triton_hexagon_launcher.py`, the wrapper generator:

- computes total VTCM allocation size,
- allocates VTCM via the Hexagon resource API,
- constructs memref descriptors or wrapper structs,
- slices the allocation per program instance,
- invokes the compiled kernel ABI,
- and releases the VTCM resource at cleanup.

### 5.6 Final product

The final product is a compiled kernel plus wrapper such that:

- the compiler assumes a statically sized per-instance scratch buffer,
- the wrapper owns the actual VTCM allocation,
- and each program instance uses a disjoint region of that allocation.

---

## 6. Pass-Level Design

### 6.1 `InsertScratchArgPass`

This pass inserts a scratch argument before the trailing Triton program-info ABI pack.

The inserted type is:

```mlir
memref<Nxi8, 1> {hexagon.scratch}
```

Where:

- `N` is the per-instance scratch budget in bytes,
- address space `1` is VTCM,
- and the `hexagon.scratch` attribute marks the argument as the external backing store.

Why `i8`?

- The scratch buffer is an untyped byte buffer.
- `MemoryOffsetsPass` creates typed `memref.view` operations into it.
- Using bytes makes offset calculation straightforward and keeps the ABI simple.

**Alignment requirement**: The pass requires `scratch % 2048 == 0`. If the scratch size is not aligned to the VTCM alignment boundary (2048 bytes), the pass emits an error and fails.

**Idempotency**: The pass is idempotent. If a `hexagon.scratch` argument is already present in the function signature, the pass skips injection.

### 6.2 `MemoryOffsetsPass`

This pass is the core memory planner.

It collects eligible allocations in VTCM address space and replaces them with byte-offset views into a shared backing buffer.

#### Eligible allocations

The pass currently rewrites:

- `memref.alloc`
- `hexagonmem.alloc`

when all of the following are true:

- the memref is in VTCM address space (`space 1`),
- the memref has an identity layout,
- the shape is fully static,
- and the element type is an integer or float type whose bit width is a multiple of 8 (sub-byte types such as `i1` and `i4` are explicitly excluded).

Dynamic allocations and non-identity layout memrefs are intentionally left unchanged.

#### Internal data collected per alloc

For each eligible alloc, the pass records:

- the original operation,
- the memref type,
- the static size in bytes,
- and source location.

#### Layout algorithm

The layout algorithm is intentionally simple:

1. walk allocs in program order,
2. align the current offset,
3. place the alloc,
4. advance by its size,
5. repeat.

This gives a deterministic flat offset assignment.

#### External mode behavior

If a function argument has the `hexagon.scratch` attribute and type `memref<Nxi8,1>` in space 1:

- that argument becomes the shared backing buffer,
- all computed offsets must fit inside `N`,
- otherwise the pass emits an error and fails.

#### Fallback mode behavior

If no scratch arg is present:

- the pass creates one `hexagonmem.alloc` at function entry,
- sized to the exact `totalRequiredSize` bytes.
- If `totalRequiredSize` exceeds the fallback budget cap, the pass emits a hard error and fails — it does not silently cap the allocation to the budget size.

#### Rewriting strategy

Each replaced allocation becomes roughly:

```mlir
%offset = arith.constant <byte_offset> : index
%view = memref.view %scratch[%offset][] : memref<Nxi8, 1> to memref<... , 1>
```

All users are redirected to `%view`.

If the original alloc had a corresponding `memref.dealloc`, that dealloc is erased only for allocs that were actually replaced.

---

## 7. IR Example

### 7.1 Before external scratch rewriting

Example shape of IR in internal allocation mode:

```mlir
%buf0 = hexagonmem.alloc() : memref<131072xf32, 1>
%buf1 = hexagonmem.alloc() : memref<131072xf32, 1>
%buf2 = hexagonmem.alloc() : memref<131072xf32, 1>
```

Each allocation exists independently in VTCM.

### 7.2 After external scratch rewriting

The function receives a scratch argument:

```mlir
func.func @kernel(..., %scratch: memref<2097152xi8, 1> {hexagon.scratch}, ...)
```

And the allocations become views:

```mlir
%c0 = arith.constant 0 : index
%v0 = memref.view %scratch[%c0][] : memref<2097152xi8, 1> to memref<131072xf32, 1>

%c524288 = arith.constant 524288 : index
%v1 = memref.view %scratch[%c524288][] : memref<2097152xi8, 1> to memref<131072xf32, 1>

%c1048576 = arith.constant 1048576 : index
%v2 = memref.view %scratch[%c1048576][] : memref<2097152xi8, 1> to memref<131072xf32, 1>
```

This is the central transformation of the feature.

---

## 8. Wrapper Allocation and Ownership

This is one of the most important parts of the design.

### 8.1 Why the wrapper allocates VTCM

The wrapper allocates VTCM because it is the runtime component that knows:

- how many program instances will launch,
- how much total VTCM is required across all instances,
- and how to acquire/release the device resource.

The compiler only reasons about **per-instance** scratch size. The wrapper turns that into a **total runtime allocation**.

### 8.2 Total allocation formula

The wrapper computes:

```text
total_vtcm_bytes = per_instance_scratch_bytes * max(prod(grid), 1)
```

Where:

- `per_instance_scratch_bytes` comes from compile-time `scratch`, aligned down to 2048 bytes,
- `max(prod(grid), 1)` is the number of launched program instances (minimum 1 to handle degenerate grids).

The wrapper aligns per-instance scratch down to the VTCM alignment boundary and enforces an upper bound on total requested VTCM.

### 8.3 Runtime API usage

The wrapper uses the Hexagon compute-resource API to:

1. request VTCM bytes,
2. acquire a VTCM context,
3. retrieve the base pointer,
4. pass slices of that allocation to the kernel,
5. and release the resource on cleanup.

### 8.4 Ownership model

Ownership is simple:

- **wrapper owns the physical allocation**,
- **kernel receives only a typed slice/view**,
- **compiler plans offsets within one instance's slice**.

This separation is intentional and keeps runtime resource management outside the IR.

---

## 9. Multithreading, SPMD, and Closure Data Structure

This section explains how the wrapper supports multiple program instances and the threading flags involved.

### 9.1 What controls VTCM slicing

Three distinct concepts govern threading and dispatch in this codebase:

1. **Compiler-side `enableMultiThreading`**: Controls **only** whether `FormVirtualThreadsPass` runs. This pass tiles `linalg.generic` ops into `scf.forall` loops for intra-kernel async DMA pipelining. It has **nothing to do with** whether the closure struct, VTCM slicing, or qurt thread spawning is generated.

2. **Runtime-side `enableThreadedDispatch`**: Controls whether the wrapper calls `tm.exec()` (real qurt hardware threads) or `tm.exec_serial()` (serial `for` loop). Completely independent of `enableMultiThreading`. **Automatically set to `True` when `scratch > 0` and `grid > 1`** by `parse_options()`.

3. **Wrapper-side `multithreading_enabled`**: Set to `prod(grid) > 1` — always True whenever grid > 1, **completely independent of both flags above**. This controls whether the closure struct, `ThreadManager`, and VTCM slicing are generated.

External scratch becomes more interesting when more than one program instance exists.

With only one instance, the wrapper can allocate one scratch buffer and pass it directly.

With multiple instances, two additional requirements appear:

1. each active thread must use a different slice of VTCM,
2. and the wrapper must preserve that thread-to-slice association as work is launched.

The existing SPMD infrastructure already has the mechanism for per-instance launch state: the **closure array**. This is activated whenever `grid > 1`, regardless of any flag.

When `scratch > 0`, `parse_options()` automatically configures:
- `enableConvertToHexagonmem=False` — prevents VTCMPool conflict with external allocation
- `enableHexagonmemCopyToDMA=False` — prevents DMA/thread runtime conflict
- `enableThreadedDispatch=True` (for `grid > 1`) — enables real qurt hardware threads

This means users only need to set `scratch` and `grid` — no manual flag configuration required.

### 9.2 Closure data structure

The wrapper builds a closure struct containing the arguments needed by one program instance.

For tensor inputs, the closure stores:
- `int64_t t{idx}Rank` — the rank as an integer,
- `MemRefDescriptor<dtype, rank> *t{idx}MemRef` — a **pointer** to a MemRefDescriptor (not by value).

For scalar inputs, the closure stores the scalar value directly.

When scratch is enabled, the closure also stores VTCM state:

- either a `MemRefDescriptor<int8_t, 1>` **by value**,
- or a `void *` wrapper pointer,

depending on which ABI form is being used.

Why store the scratch memref descriptor **by value**?

Because each closure must own its own slice description. If the closure stored a pointer to one shared descriptor, all active threads would alias the same region, which would be incorrect.

### 9.3 Per-thread slicing

For thread `tid`, the wrapper computes:

```text
thread_base = vtcmBase + tid * vtcmPerInstanceBytes
```

That base becomes the backing pointer stored in the closure's scratch descriptor.

So all compiler-computed offsets are **relative to the active thread's slice**, not the global VTCM allocation. When `prod(grid) > num_threads`, the same thread reuses this slice for multiple program IDs sequentially.

### 9.4 Multithread helper / exec path

The launch path is:

1. allocate total VTCM,
2. build one closure per active thread,
3. assign each closure its own scratch slice,
4. pass closure data to the helper,
5. helper unpacks closure fields into the kernel ABI,
6. if `enableThreadedDispatch=True` (automatically set when `scratch > 0` and `grid > 1`): `tm.exec()` spawns real qurt hardware threads (one per active thread); otherwise `tm.exec_serial()` runs a plain `for` loop with no qurt threads.

This is the crucial connection between external scratch and SPMD execution.

### 9.5 Why the current design uses wrapper slicing instead of pid-indexing in the pass

An alternative experimental idea was to keep one large shared scratch buffer and make the IR compute offsets using `pid_x`/program-id information.

That design was not chosen as the current implementation because wrapper-side slicing is simpler:

- the pass remains purely static,
- per-instance aliasing is resolved outside the IR,
- and existing closure-based launch infrastructure already models per-instance state cleanly.

---

## 10. Why `grid > 1` Activates the Closure-Based VTCM Slicing Path

This deserves an explicit answer because it can be confusing.

The VTCM slicing and closure infrastructure are activated whenever `prod(grid) > 1`. This is **not** controlled by any flag.

There are three distinct threading concepts in this codebase:

1. **`enableMultiThreading`** — compiler-only flag. Controls `FormVirtualThreadsPass` (intra-kernel async DMA pipelining via `scf.forall`). Has no effect on qurt thread spawning or VTCM slicing.
2. **`enableThreadedDispatch`** — wrapper-only flag. Controls `tm.exec()` (real qurt threads) vs `tm.exec_serial()` (serial loop). **Automatically set to `True` by `parse_options()` when `scratch > 0` and `grid > 1`.**
3. **`multithreading_enabled`** — internal wrapper flag. Set to `prod(grid) > 1`. Controls whether the closure struct, `ThreadManager`, and VTCM slicing are generated. Always true for `grid > 1`, regardless of any user flag.

So for external scratch with `grid > 1`:
- The closure struct, `ThreadManager`, and VTCM slicing are **always** generated.
- `enableThreadedDispatch` is **automatically set to `True`** by `parse_options()` when `scratch > 0`, so instances run in parallel via `tm.exec()` — real qurt hardware threads, each with its own VTCM slice.
- Users do not need to set any flags manually. Just set `scratch > 0` and `grid > 1`.

### Decision Guide

| Goal | What to set |
|------|-------------|
| SPMD with external VTCM scratch | `scratch > 0`, `grid > 1` — everything else is auto-configured |
| Intra-kernel async DMA pipelining | `enableMultiThreading=True` |
| Parallel dispatch without DMA pipelining | `enableThreadedDispatch=True` (advanced use only) |
| Serial dispatch for debugging | `enableThreadedDispatch=False` (default) |

**Key takeaway**: For external VTCM scratch, just set `scratch > 0`. `parse_options()` automatically disables conflicting flags and enables parallel dispatch.

---

## 11. Correctness Properties

The current design relies on the following correctness properties:

1. **Per-instance budgeting**  
   The compiler validates only one instance's scratch usage against the static argument size `N`.

2. **Disjoint runtime slices**  
   The wrapper ensures instance `i` and instance `j` use different regions of the global allocation.

3. **Static offsets**  
   Within one instance, the compiler assigns deterministic aligned offsets.

4. **Selective dealloc removal**  
   Only deallocs for replaced allocs are erased.

5. **Dynamic alloc preservation**  
   Dynamic-shape and unsupported allocs are left unchanged.

---

## 12. Current Limitations

The implementation is intentionally conservative.

### 12.1 No lifetime analysis

All eligible buffers are laid out simultaneously.

This can overestimate required VTCM because buffers with non-overlapping lifetimes could theoretically share the same space.

### 12.2 One alignment policy

The same alignment is used for:

- base placement,
- and inter-buffer padding.

This is simple but may waste memory. A future split-alignment model could reduce padding.

### 12.3 Only static, identity-layout buffers are rewritten

This keeps the transformation safe and simple but excludes some potential cases.

### 12.4 Total runtime VTCM pressure still depends on grid

Even if one instance fits in `N` bytes, the wrapper still requests:

```text
N * prod(grid)
```

So large grids can exceed runtime VTCM limits even when the compile-time per-instance plan is valid.

### 12.5 Multithreaded sharing policy is slice-based, not reuse-based

The current design partitions VTCM by instance. It does not yet attempt more advanced sequential reuse or lifetime-based cross-instance packing.

---

## 13. Testing Strategy

The implementation is covered at two levels.

### 13.1 MLIR pass tests

`test_memory_offsets.mlir` covers cases such as:

- fallback mode,
- external scratch mode,
- single-allocation cases,
- mixed `memref.alloc` and `hexagonmem.alloc`,
- invalid scratch argument type,
- dynamic alloc preservation,
- overflow failure,
- zero-sized scratch failure,
- fallback budget failure,
- non-identity layout preservation.

### 13.2 Python end-to-end tests

`test_vec_add.py` exercises runtime integration, including scratch-enabled execution.

This ensures the wrapper and pipeline agree on the ABI and the overall flow works end-to-end.

---

## 14. Summary

The external VTCM scratch design introduces an explicit contract between compiler and runtime:

- compile time decides how much VTCM one instance needs,
- IR is rewritten to use views into one byte-addressable scratch buffer,
- runtime allocates the real VTCM resource,
- multithreaded/SPMD launch assigns one slice per active thread,
- and the kernel executes against wrapper-owned VTCM instead of ad hoc independent allocs.

This design keeps the compiler-side transformation static and deterministic, while using the wrapper and closure/exec infrastructure to handle the runtime realities of instance count, resource acquisition, and per-instance partitioning.

---

## 15. Experiment Results

This section records the experiment matrix used to validate the external VTCM scratch feature.

All experiments use the same workload: element-wise vector addition over `TOTAL_ELEMENTS = 131072` f32 values. This kernel has minimal scratch reuse, so it primarily validates plumbing correctness and measures overhead, not the full benefit of VTCM tiling on a compute-bound kernel.

### 15.1 Configuration matrix

| Label | Description | Kernel | Grid | VTCM Tiling | Convert | DMA | Scratch | MT |
|-------|-------------|--------|------|-------------|---------|-----|---------|----|
| A | DDR only | no_pid | 1 | off | off | off | 0 | off |
| B | VTCM tiling, no scratch | no_pid | 1 | on | on | off | 0 | off |
| C | VTCM tiling + DMA, no scratch | no_pid | 1 | on | on | on | 0 | off |
| D | VTCM tiling, scratch, grid=1 | no_pid | 1 | on | off | off | varies | off |
| F | PID grid=2, scratch | pid | 2 | on | off | off | varies | off |
| H | PID grid=4, scratch | pid | 4 | on | off | off | varies | off |

Notes:
- `Convert` = `enableConvertToHexagonmem`. Automatically disabled for D/F/H when `scratch > 0` by `parse_options()`.
- `DMA` = `enableHexagonmemCopyToDMA`. Automatically disabled for D/F/H when `scratch > 0` by `parse_options()`.
- `MT` = `enableMultiThreading`. Controls **only** `FormVirtualThreadsPass` (intra-kernel async DMA pipelining). Does **not** control qurt thread spawning.
- `ThreadManager` and VTCM slicing are **always** generated when `grid > 1`, regardless of `MT`. Parallel qurt dispatch (`tm.exec()`) is automatically enabled when `scratch > 0` and `grid > 1` via `enableThreadedDispatch`.
- `Scratch` = per-thread VTCM budget in bytes, aligned down to 2048. Total VTCM allocated = `scratch * min(prod(grid), num_threads)`.

### 15.2 Single-run results across scratch sizes

Device: Qualcomm Hexagon v75 (hyd-lablnx176 / 5e67a03f).

| Label | Total scratch | Per-instance scratch | Perf (us) |
|-------|---------------|----------------------|-----------|
| A | 0 | 0 | 3,245 |
| B | 0 | 0 | 24,207 |
| C | 0 | 0 | 11,658 |
| D | 2 MiB | 2 MiB | 8,401 |
| D | 4 MiB | 4 MiB | 8,963 |
| D | 8 MiB | 8 MiB | 8,754 |
| F | 2 MiB | 1 MiB | 12,825 |
| F | 4 MiB | 2 MiB | 13,097 |
| F | 8 MiB | 4 MiB | 12,505 |
| H | 2 MiB | 512 KiB | 9,522 |
| H | 4 MiB | 1 MiB | 9,790 |
| H | 8 MiB | 2 MiB | 9,427 |

### 15.3 Repeated measurements (10 iterations, 8 MiB total scratch)

| Label | Grid | Mean (us) | Stdev (us) | Min (us) | Max (us) |
|-------|------|-----------|------------|----------|----------|
| D | 1 | 8,685 | 155 | 8,459 | 8,963 |
| F | 2 | 12,668 | 282 | 12,266 | 13,097 |
| H | 4 | 9,543 | 186 | 9,247 | 9,790 |

### 15.4 Interpretation

**A vs B vs C**: Config A (DDR only, no VTCM tiling) is the fastest at 3.2 ms because vec_add is a simple streaming kernel that does not benefit from VTCM tiling. Configs B and C add VTCM tiling overhead (24 ms and 12 ms respectively). DMA conversion (C) helps compared to pure tiling (B) but both are slower than DDR-only for this workload.

**D (single-instance scratch)**: Adding external scratch with tiling but without convert/DMA gives ~8.7 ms. This is faster than B/C because it avoids hexagonmem conversion overhead, but slower than A because the tiling + scratch plumbing still adds cost for a kernel that doesn't need it.

**F vs H (multithreaded pid-aware)**: F (grid=2) is ~12.7 ms and H (grid=4) is ~9.5 ms. H is faster than F because more threads process the same total work. However, both are slower than D (single-instance) because the thread management overhead (closure construction, qurt thread spawn/join) exceeds the parallelism benefit for this small, simple workload.

**Scratch size sensitivity**: Within each config (D, F, H), varying total scratch from 2 MiB to 8 MiB has minimal effect on performance. This is expected because vec_add's working set is small relative to any of these budgets.

**Key takeaway**: These results validate that the external scratch plumbing works correctly end-to-end, including pid-aware multithreaded execution with VTCM slicing. The performance characteristics are consistent with expectations for a streaming kernel that does not materially benefit from VTCM tiling. Kernels with significant data reuse (e.g., matmul, convolution) are expected to show stronger benefits from VTCM scratch.

### 15.5 What the generated wrapper confirms

The dumped wrappers (saved under `HEXAGON_MLIR_DUMP_DIR`) confirm the intended runtime flow:

- **D (grid=1)**: Direct-call path. One `MemRefDescriptor<int8_t,1>` passed to the kernel. No `ThreadManager`. `enableThreadedDispatch` is automatically disabled by the safety gate for `grid=1`.
- **F (grid=2)**: `ThreadManager<Closure> tm(2)`. Two closures, each with `vtcmBase + tid * vtcmPerInstanceBytes`. `tm.exec()` is called (real qurt threads) because `scratch > 0` automatically sets `enableThreadedDispatch=True` via `parse_options()`.
- **H (grid=4)**: `ThreadManager<Closure> tm(4)`. Four closures, each with a distinct VTCM slice. `tm.exec()` is called (real qurt threads) for the same reason. If `prod(grid) > num_threads`, the wrapper creates `num_threads` closures instead and each thread loops over multiple program IDs.

This confirms that `grid > 1` produces the closure-based VTCM slicing path, and `scratch > 0` automatically enables parallel qurt dispatch without any manual flag configuration.

### 15.6 Test files

- `test/python/triton/test_vec_add.py` — pid-aware Triton test with constant total problem size across grids (1, 2, 4), featuring scratch parametrization. When `scratch > 0`, `parse_options()` automatically configures all required flags — no manual flag overrides needed in the test.

---

## 16. Source Map

For developers reading code alongside this document, the key implementation files are:

- `qcom_hexagon_backend/backend/hexagon_options.py`
- `qcom_hexagon_backend/backend/driver.py`
- `qcom_hexagon_backend/backend/triton_hexagon_launcher.py`
- `qcom_hexagon_backend/lib/Target/Linalg_MLLVMIR/MLLVMIRTranslation.cpp`
- `qcom_hexagon_backend/lib/Conversion/LinalgToLLVM/LinalgToLLVMPass.cpp`
- `qcom_hexagon_backend/lib/Transforms/InsertScratchArgPass.cpp`
- `qcom_hexagon_backend/lib/Transforms/MemoryOffsetsPass.cpp`
- `qcom_hexagon_backend/test/Conversion/LinalgToLLVM/test_memory_offsets.mlir`
- `test/python/triton/test_vec_add.py`
