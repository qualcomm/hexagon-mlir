# x86 Function I/O Instrumentation

Print the first and last N values of every memref argument and return value
for each function, on x86, by lowering `after_outlining.mlir` to a native
executable via an out-of-tree MLIR pass.

---

## Overview

The feature consists of three parts:

1. **`--print-func-io` pass** — an out-of-tree MLIR pass that instruments
   every function at the source level (after one-shot-bufferize, before
   convert-func-to-llvm). It injects calls to the runtime print functions at
   function entry (for arguments) and before each return (for return values).

2. **`mlir_opt_print_io` binary** — a statically-linked drop-in for `mlir-opt`
   that has the pass registered. Required because the upstream `mlir-opt` is a
   static binary and cannot load plugin `.so` files.

3. **`libX86PrintRuntimeUtils.a` / `X86PrintRuntimeUtils.c`** — the runtime
   library that implements the print functions. Must be linked into the final
   kernel executable.

---

## Files

All files live under:
```
scripts/gemma_specific_scripts/
├── test_gemma_x86.py           # pytest driver; X86Executor class
├── conftest.py                  # pytest options for the x86 runner
├── compute_hexkl_scales.py      # run.log -> HexKL activation scales JSON
└── print_io_plugin/
    ├── CMakeLists.txt           # builds mlir_opt_print_io + libX86PrintRuntimeUtils.a
    ├── PrintFuncIOPass.h        # header: registerPrintFuncIOPass() declaration
    ├── PrintFuncIOPass.cpp      # the --print-func-io MLIR pass
    ├── mlir_opt_print_io.cpp    # thin driver main() that registers the pass
    ├── X86PrintRuntimeUtils.c   # runtime: x86_print_memref_values_f32/i32/i8, banner
    └── build/                   # compiled artifacts (after cmake + make)
        ├── mlir_opt_print_io
        └── libX86PrintRuntimeUtils.a
```

The `build/` directory is not in source control — it must be produced by the
build step below.

---

## Build (one-time)

From the repository root, source `scripts/set_local_env.sh` so `HEXAGON_MLIR_ROOT`,
`TRITON_ROOT` and `LLVM_DIR` (the LLVM install created by
`scripts/build_hexagon_mlir.sh`) are set:

```bash
source scripts/set_local_env.sh

cmake -S "$HEXAGON_MLIR_ROOT/scripts/gemma_specific_scripts/print_io_plugin" \
  -B "$HEXAGON_MLIR_ROOT/scripts/gemma_specific_scripts/print_io_plugin/build" \
  -DLLVM_DIR="$LLVM_DIR" \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_CXX_COMPILER="$LLVM_DIR/bin/clang++" \
  -DCMAKE_C_COMPILER="$LLVM_DIR/bin/clang"

cmake --build "$HEXAGON_MLIR_ROOT/scripts/gemma_specific_scripts/print_io_plugin/build" \
  --target mlir_opt_print_io X86PrintRuntimeUtils --parallel 4
```

Produces:
- `build/mlir_opt_print_io` — used instead of `mlir-opt` when `--print-func-io` is requested
- `build/libX86PrintRuntimeUtils.a` — linked into the final kernel executable

---

## How the pass works

The pass (`--print-func-io`) runs in the MLIR pipeline **after
`--one-shot-bufferize` and before `--convert-func-to-llvm`**. At that point:

- All tensors have been lowered to memrefs.
- The `__outlined_generic_*` private functions from `after_outlining.mlir`
  are intact as separate function bodies (OSB bufferizes across boundaries
  but keeps the function structure).
- Memref shapes are statically known, so shape/stride arrays can be emitted
  as compile-time constants.

For every non-declaration function the pass injects:
1. A `x86_print_func_banner` call at entry (prints `>>>> @name ENTRY`).
2. One `x86_print_memref_values_f32`, `_i32` or `_i8` call per memref argument
   with a statically known shape.
3. A `x86_print_func_banner` call before each return (prints `<<<< @name EXIT`).
4. One print call per memref return value.

Contiguous, zero-offset `f32`, `i32`, `i8`, and `i1` memrefs are instrumented.
Rank-0 or dynamically-shaped memrefs are skipped. The pass rejects `i16`
memrefs and statically non-contiguous layouts with diagnostics because support
is needed before these values can be sampled safely. Memrefs with dynamic
strides or offset are skipped with a warning because contiguity cannot be
verified.

The runtime function signatures (all arguments are `i64` to pass cleanly
through the func ABI without LLVM-dialect involvement):

```c
// func_name and the ptr/shape/stride arrays arrive as pointer-as-integer (i64).
void x86_print_func_banner(int64_t name_ptr_as_i64, int32_t is_entry);
void x86_print_memref_values_f32(int64_t base_ptr, int64_t rank,
                                  int64_t shape_ptr, int64_t strides_ptr,
                                  int64_t offset, int64_t num_values,
                                  int64_t name_ptr, int64_t arg_index);
void x86_print_memref_values_i32(...);  // same signature
void x86_print_memref_values_i8(...);   // same signature
```

Arg-index encoding (same as `PrintRuntimeDSP.cc`):
- `arg_index >= 0` → printed as `argN`
- `arg_index < 0` → printed as `ret(-arg_index-1)` (so `−1` → `ret0`, `−2` → `ret1`, …)

---

## Running via pytest

The runner is `test_gemma_x86.py`. Run it from this directory (or pass its
path) with a Python environment that has torch, numpy, safetensors and
transformers, and with the conda `lib` directory on `LD_LIBRARY_PATH`:

```bash
cd scripts/gemma_specific_scripts

python -m pytest test_gemma_x86.py::test_gemma_x86 \
  --linalg        <after_outlining.mlir> \
  --weights       <model>.weights.safetensors \
  --metadata      <model>.weights_metadata.json \
  --tokenizer-dir <fast_model_dir> \
  --x86-out-dir   /tmp/gemma_x86_io_run \
  --x86-run-log   /tmp/gemma_x86_io_run/run.log \
  --inject-io-print \
  --inject-io-print-num-values 10 \
  -s -x
```

The input must already be outlined (`after_outlining.mlir`); the runner does
not outline `linalg.generic` ops itself.

`--inject-io-print` is the key flag. Without it, the pipeline uses the standard
`mlir-opt` and no instrumentation is injected. `--inject-io-print-num-values N`
sets how many values are printed at the start and at the end of each memref
(default 10). `--x86-num-output-values N` sets how many output values the
wrapper prints after execution (default 8).

`scripts/set_local_env.sh` exports `LLVM_DIR`, the LLVM install built by
`scripts/build_hexagon_mlir.sh`. The runner requires `LLVM_DIR` to be set and
compiles with Clang `-O0`.

The `PRINT_IO_PLUGIN_BUILD` environment variable overrides the default plugin
build path (`print_io_plugin/build/` relative to the script). Useful if the
build was done in a non-default location:

```bash
PRINT_IO_PLUGIN_BUILD=/tmp/my_build \
  python -m pytest ...
```

---

## Generating HexKL activation scales

`compute_hexkl_scales.py` turns the printed function outputs into the JSON file
that `run_gemma.py` takes through `--hexkl-act-scale-file`. The single-run
`test_gemma_x86` test writes `hexkl_scales.json` to its output directory after
a successful run with `--inject-io-print`.

1. Run the instrumented x86 pipeline above on the same `after_outlining.mlir`
   that will be compiled for Hexagon, printing enough values per memref for a
   useful maximum, and keep the log:

   ```bash
   python -m pytest test_gemma_x86.py::test_gemma_x86 \
     --linalg <after_outlining.mlir> --weights ... --metadata ... \
     --tokenizer-dir ... \
     --inject-io-print --inject-io-print-num-values 130 \
     --x86-num-output-values 130 \
     --x86-out-dir /tmp/gemma_x86_io_run \
     -s -x 2>&1 | tee /tmp/gemma_x86_io_run/run.log
   ```

2. Compute the scales from the log:

   ```bash
   python compute_hexkl_scales.py /tmp/gemma_x86_io_run/run.log hexkl_scales.json
   test -s hexkl_scales.json
   ```

   For every `@__outlined_generic_N` whose `ret0` is `f32`, the script takes
   the maximum absolute value among the printed first/last values and writes
   `scale = max_abs / 512`. Functions with a non-`f32` return, or with
   `scale <= 1`, are omitted (a missing key means scale 1).

3. Pass `--hexkl-act-scale-file hexkl_scales.json` to `run_gemma.py`.

The scales are only estimates from the printed values (the first and last N of
each output), not from every element. The keys are outlined function names, so
the log and the Hexagon compile must use the same outlining output.

---

## Output format

Each function produces a block like:

```
[x86-io] >>>> @__outlined_generic_5 ENTRY
[x86-io] @__outlined_generic_5 arg0 ptr=0x7f3c... rank=2 offset=0
[x86-io] @__outlined_generic_5 arg0 shape=[1024,1152]
[x86-io] @__outlined_generic_5 arg0 strides=[1152,1]
[x86-io] @__outlined_generic_5 arg0 first 10 (f32): -0.0013 0.00329 ...
[x86-io] @__outlined_generic_5 arg0 last 10 (f32): 0.00207 -0.00677 ...
[x86-io] @__outlined_generic_5 arg1 ptr=0x7f3c... rank=2 offset=0
...
[x86-io] <<<< @__outlined_generic_5 EXIT
[x86-io] @__outlined_generic_5 ret0 ptr=0x7f3c... rank=2 offset=0
[x86-io] @__outlined_generic_5 ret0 shape=[1024,768]
[x86-io] @__outlined_generic_5 ret0 first 10 (f32): 0.124 ...
```

The f32 runtime prints decimal `%g` values, as shown above.

The number of values is set with `--inject-io-print-num-values` (pass option
`--print-func-io=num-values=N`; default 10).

---

## Rebuilding after source changes

The pass source lives entirely in `print_io_plugin/` and has no dependency on
`qcom_hexagon_backend`. After editing `PrintFuncIOPass.cpp` or
`X86PrintRuntimeUtils.c`:

```bash
cd print_io_plugin/build && make -j$(nproc) mlir_opt_print_io X86PrintRuntimeUtils
```

No changes to `qcom_hexagon_backend` are required.
