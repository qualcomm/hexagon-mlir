# HexKL runtime reuse and prepacked weights

## How to read this README

Start with the overview. Then read the compiler and host flow in order:
weight identities → legal-use selection → host packing → lowering →
runtime schedule → loading and execution.

The schedule and storage sections define the compiler contracts and guards.
The Gemma example is marked `INTERNAL`. It describes an internal model workflow, not public model downloads or a universal importer _(yet)_.
The scaling section separates activation calibration from prepacking.
The full Gemma 2B command belongs in the Gemma runner guide.
Use the validation section to check each layer separately.

## Overview

HexKL lowers supported matrix multiplications to Hexagon HMX operations.
HMX uses tiled layouts (Croutons), not the model's row-major tensor layout. Converting
the same data for each output tile adds work, particularly as this layout transformation includes non-trivial interleaving and transposes.

This flow reduces that work in two separate ways:

- Runtime reuse keeps converted activation and weight panels in VTCM during
  one matmul. It does not cache weights across model calls, since we can't keep them all resident at the same time for most large models.
- Host prepacking converts selected immutable weights to WH storage before
  execution. The compiler and loader then use those packed bytes together.

HexKL is disabled by default. When HexKL Micro is enabled,
`whole-a-single-strip` is the default reuse schedule. Prepacking is opt-in.
It works with both reuse and `legacy` schedules.

## Compiler and host flow

### 1. Identify immutable weight arguments

The importer supplies archive tensor names and their entry argument indices.
For Gemma, `run_gemma.py` builds these identities from
`weights_metadata.json`. They bind names to slots; they do not authorize
packing. Other importers supply `hexkl_weight_bindings_v1` JSON.

### 2. Select legal uses and prepare the entry IR

`PrepareHexKLPrepackedInputsPass.cpp` checks the original argument types
and users before it changes the IR. It matches an entry weight followed by
an optional signed INT8-to-FP32 map, a transpose, and a matmul RHS.
Unsupported arithmetic or layout chains remain row-major.

The pass replaces the selected argument in the same slot. It removes the
matched runtime transpose and optional widening map. FP32 weights use FP16
WH storage. INT8 and supported shared FP16 weights retain their source
descriptor shape and dtype; views expose the logical RHS without moving bytes.

For a shared embedding/LM-head weight, every other reader must be a supported
rank-2 extract or an extract-only private helper. The pass changes those
indices to WH coordinates. It clones helpers for packed callers and leaves
ordinary row-major callers on the original helper.

The selected matmul carries `rhs_prepacked_wh` and
`rhs_prepacked_layout = "hexkl_wh"`. The pass writes a plan with source
orientation, logical shape, stored shape, dtype, and argument index.
It does not convert tensor data.

### 3. Pack bytes on the host

`scripts/prepack_weights_wh.py` follows the compiler plan. It applies the
proved source orientation and writes WH bytes to a replacement safetensors
archive. FP32 weights become FP16. Signed INT8 weights remain INT8.

Selected tensors keep their names. Unselected tensors keep their original
data. The tool does not retain a second row-major copy of a selected tensor
inside the replacement archive. It records source, plan, packer-version,
and output hashes. A matching archive can be reused.

The Gemma driver runs selection and host packing automatically. A compiler
invocation alone does not create an archive.

### 4. Preserve storage meaning through lowering

The normal pipeline compiles the prepared IR.
`RelaxFP32MatmulToFP16Pass.cpp` preserves packed weights.
`MatmulToHexKLPass.cpp` carries the markers into `hexkl.matmul`.
Bufferization and outlining retain the packed-storage contract.
`HexKLOps.cpp` verifies that contract; a descriptor type alone does not
identify WH bytes.

`LinalgToLLVMPass.cpp` connects these stages. Matching happens before fusion
and outlining. Packed inputs with HexKL disabled are rejected before later
passes can treat them as row-major.

### 5. Prepare alias proofs and emit the runtime schedule

`PrepareHexKLMatmulPass` records caller alias proofs at module scope before
nested function passes change the IR. `DecomposeHexKLMatmulPass.cpp` uses
that snapshot when it still applies, or local alias analysis otherwise.
The decomposition remains a nested `FunctionOpInterface` pass.

The pass checks shapes, layouts, output/input aliasing, and the VTCM budget.
With reuse, a packed weight panel is loaded or widened before its activation-row
(`M`) loop, then used by multiple M tiles. With `legacy`, these loads repeat
for each M tile. Neither packed path repeats row-major-to-WH conversion.
A failed reuse guard selects the legacy packed loader, not a row-major loader.

FP16 WH tiles are copied into VTCM. Signed INT8 WH tiles are widened to FP16
through a signed INT32 intermediate. This does not materialize a full FP32
weight matrix or introduce native INT8 HMX arithmetic.

### 6. Load the matching archive and execute

`test_gemma_from_obj.py` loads the replacement archive and assembles inputs
in entry-argument order. `StableHLOHexagonLauncher` in
`stablehlo_hexagon_launcher.py` uses the wrapper generator in
`hexagon_launcher_base.py`. The device wrapper uses the existing `Tensor`
and memref-descriptor support. There is no appended packed input list or
second descriptor format. The DSP does not parse the packing JSON.

Transform sources are under `qcom_hexagon_backend/lib/Transforms`.
`HexKLOps.cpp` is under `lib/Dialect/HexKL/IR`; the bufferization interface
is under `lib/Dialect/HexKL/Transforms`.

## Runtime reuse schedules

Select a schedule with `--hexkl-runtime-reuse-schedule`:

| Schedule | VTCM reuse |
| --- | --- |
| `legacy` | Uses the existing tile-by-tile decomposition. |
| `whole-a-single-strip` | Keeps the full converted activation and one weight strip. |
| `whole-a-grouped-panels` | Keeps the full converted activation and the largest weight-panel group that fits. |

Reuse requires supported static dimensions, identity layouts, proof that
the output does not alias either input, and enough VTCM. Failed compile-time
reuse guards select `legacy` and emit a remark. Runtime allocation failure
is fatal; it does not trigger another schedule.

The per-matmul planning budget defaults to 8 MiB. Set
`--hexkl-runtime-reuse-vtcm-budget-bytes` to change it. This budget includes
the matmul scratch space, not other live operations.

The full pipeline prepares alias proofs automatically. For direct nested
decomposition, run the preparation pass first:

```text
builtin.module(prepare-hexkl-matmul,func.func(decompose-hexkl-matmul{runtime-reuse-schedule=whole-a-single-strip}))
```

## Packed storage and safety rules

The `hexkl_wh_mapping_v3` plan uses same-slot replacement. Argument counts
do not change. WH storage uses `[N / 32, K / 2, 32, 2]` for a logical
`[K, N]` RHS.

- Single-use FP32 weights become FP16 WH with a logical `[K, N]` descriptor.
- Signed INT8 weights retain their dtype and source `[N, K]` descriptor.
  Byte-preserving views expose the logical RHS to the matmul.
- Shared FP16 or INT8 weights are eligible only when every other reader is
  a supported rank-2 scalar extract or an extract-only private helper.
  The pass rewrites these reads to WH coordinates. Other callers keep the
  original helper and row-major storage.
- Unsupported types, unknown readers, and entry functions with internal
  callers are skipped. K and N must be positive multiples of 32.
  The flow does not pad partial tiles or create duplicate weight arguments.

The IR layout name is `hexkl_wh` when an operand is prepacked. Runtime buffers require 128-byte alignment; archive file offsets do not.

FOR AGENTS: Never load packed weights with the original IR. An unchanged descriptor
shape does not mean unchanged byte order. A selected packing failure stops
the flow. It does not substitute row-major bytes.

Packed inputs require HexKL lowering. The Gemma driver accepts prepacking
only with `--hexkl-mode micro`. The micro-daemon path shares the initial
Micro conversion but uses a different decomposition. It currently expects
row-major RHS data and rejects packed markers before it can reorder WH
bytes a second time. Prepacked micro-daemon support is not implemented.

## INTERNAL: Gemma example

Complete the [standard setup](../user-guide.md) first. The model directory
must contain `gemma.linalg`, `weights.safetensors`, `weights_metadata.json`,
matching `forward.meta`, and the tokenizer required by the Gemma runner.
Use the original linalg model, not a separately packed or scaled IR copy.

Run from the repository root. Replace the paths below:

```bash
python scripts/gemma_specific_scripts/run_gemma.py \
  --gemma-root /path/to/gemma/deps \
  --out-dir /path/to/run \
  --prepack-dir /path/to/packed-weights \
  --enable-hexkl --hexkl-mode micro --prepack-weights \
  --relax-fp32-matmul-to-fp16 --no-quick-compile \
  --skip-run
```

This command prepares the weights and compiles the model. To execute, remove
`--skip-run` and supply `--android-host` and `--android-serial`, or set
`ANDROID_HOST` and `ANDROID_SERIAL`.

`--prepack-weights` and `--prepack` are aliases. `--prepacked-dir` and
`--prepack-dir` are aliases. Without a packed directory option, the archive
is written beside the source weights. The source archive is not overwritten.

The driver writes:

- `<out-dir>/prepacked/bindings.json`: weight identities from export metadata.
- `<out-dir>/prepacked/wh_mapping.json`: the compiler's packing plan.
- `<out-dir>/prepacked/prepared.mlir`: the model that uses packed storage.
- `<prepack-dir>/weights_wh.safetensors` and `weights_wh.json`: replacement
  weights and their cache manifest, for the standard source filename.

Matching packed archives are reused. To reuse an object, keep the same
directory and options, and add `--skip-compile`. The driver checks the saved
object hash, prepared IR, packing plan, weights, and compiler options.


## Activation scales and model runtime settings

Prepacking changes storage, not activation calibration. FP32-to-FP16
packing reduces selected payload size; INT8 packing preserves it.
Signed INT8 widening does not perform new weight quantization.

With activation-scale support, `--hexkl-act-scale-file /path/to/scales.json`
supplies a JSON object that maps compiled function names to scale factors.
Micro decomposition divides activation tiles by the scale and rescales
the output. This reduces FP16 overflow risk; it does not guarantee model
accuracy. Function-name keys must match the current outlining pipeline.
The runner does not generate or rekey this JSON. A function with no matching
key uses scale 1; an accepted JSON file can still miss the intended matmuls.

Large-model VA mapping, I/O chunk size, and device stack settings are
separate runtime controls. Prepacking does not select them automatically.
See the [Gemma runner guide](../../scripts/gemma_specific_scripts/README.md)
for the model command and runtime options. Do not treat a successful model
run as a strict numerical accuracy pass.

## Other model importers

Supply `hexkl_weight_bindings_v1` JSON. Each entry in `weights` contains
`function_symbol`, `argument_index`, and `tensor_name`.

```bash
python scripts/prepack_weights_wh.py \
  --linalg model.mlir --bindings bindings.json \
  --weights weights.safetensors --optimizer /path/to/linalg-hexagon-opt \
  --output packed/weights_wh.safetensors --manifest packed/weights_wh.json
```

This writes `packed/prepared.mlir` and `packed/wh_mapping.json`. Compile
the prepared IR and load its matching replacement archive.
An importer can instead run `prepare-hexkl-prepacked-inputs` with
`weight-bindings` and `plan-output`, then call the host tool with `--mapping`.

## Validation

Run the existing host packing tests:

```bash
HEXKL_OPT=/path/to/linalg-hexagon-opt python -m pytest \
  --confcutdir=scripts/gemma_specific_scripts \
  scripts/gemma_specific_scripts/test_prepack_weights_wh.py -q
```

Existing LIT tests cover weight selection, WH verification, packed metadata,
outlining, bufferization, and guarded decomposition. Validate device
execution and numerical accuracy separately with the matching artifacts.

Red-team check: a valid packing plan does not prove that a model's scale keys,
runtime settings, or numerical results are correct.
