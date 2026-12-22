# Generating HexKL Scales

HMX matmuls run only in FP16, Int16, or Int8. For some large models, matmuls
that were originally FP32 have weights or activations whose values exceed the
FP16 range (about 65504), so relaxing them with `--relax-fp32-matmul-to-fp16`
overflows. HexKL activation scales address this by scaling the matmul inputs
into range. Many models, including Gemma2 2B, do not need them.

This flow reuses the `GEMMA2_*` variables and the `RUN_GEMMA_ARGS` array from
the [Gemma2 2B section](torch_checkpoint_workflow.md#4-large-model-support-and-demo-on-gemma2-2b-llm);
it applies to any exported model.

## 1. Compile only, with IR dump

Run the compile once without executing, so the outlined Linalg snapshot is produced:

```bash
python "$HEXAGON_MLIR_ROOT/scripts/gemma_specific_scripts/run_gemma.py" \
  "${RUN_GEMMA_ARGS[@]}" --dump-ir --skip-run
```

## 2. Extract the outlined Linalg

```bash
python "$HEXAGON_MLIR_ROOT/scripts/gemma_specific_scripts/extract_snippet.py" \
  "$GEMMA2_RUN/compile_irdump.mlir" \
  --output-dir "$GEMMA2_OUT"
```

This writes `after_outlining.mlir` to `$GEMMA2_OUT`.

## 3. Capture value ranges on x86

Build the print-I/O pass against the LLVM install in `LLVM_DIR`
(exported by `source scripts/set_local_env.sh`), then run the x86 capture from the
`stablehlo-env` Python environment:

```bash
cmake -S "$HEXAGON_MLIR_ROOT/scripts/gemma_specific_scripts/print_io_plugin" \
  -B "$HEXAGON_MLIR_ROOT/scripts/gemma_specific_scripts/print_io_plugin/build" \
  -DLLVM_DIR="$LLVM_DIR" \
  -DCMAKE_CXX_COMPILER="$LLVM_DIR/bin/clang++" \
  -DCMAKE_C_COMPILER="$LLVM_DIR/bin/clang"
cmake --build "$HEXAGON_MLIR_ROOT/scripts/gemma_specific_scripts/print_io_plugin/build" \
  --target mlir_opt_print_io X86PrintRuntimeUtils --parallel 4

conda activate stablehlo-env
python -m pytest "$HEXAGON_MLIR_ROOT/scripts/gemma_specific_scripts/test_gemma_x86.py::test_gemma_x86" \
  --linalg "$GEMMA2_OUT/after_outlining.mlir" \
  --weights "$GEMMA2_OUT/weights.safetensors" \
  --metadata "$GEMMA2_OUT/weights_metadata.json" \
  --tokenizer-dir "$GEMMA2_CHECKPOINT" \
  --x86-out-dir "$GEMMA2_RUN/x86_io" \
  --x86-run-log "$GEMMA2_RUN/x86_io/run.log" \
  --inject-io-print \
  --inject-io-print-num-values 130 \
  -s -x

test -s "$GEMMA2_RUN/x86_io/hexkl_scales.json"
```

The x86 runner uses Clang `-O0`, generates `hexkl_scales.json` in its output
directory, and needs no additional optimization setting.
The print-I/O pass supports contiguous, zero-offset `f32`, `i32`, `i8`, and
`i1` memrefs; it rejects `i16` and statically non-contiguous layouts until
support is added. It skips memrefs whose strides or offset are dynamic and
prints a warning because contiguity cannot be verified.

## 4. Compile and run with the scales

Run the same command as step 1, without `--skip-run` and with the scales file:

```bash
python "$HEXAGON_MLIR_ROOT/scripts/gemma_specific_scripts/run_gemma.py" \
  "${RUN_GEMMA_ARGS[@]}" \
  --hexkl-act-scale-file "$GEMMA2_RUN/x86_io/hexkl_scales.json"
```
