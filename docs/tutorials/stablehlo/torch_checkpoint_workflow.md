# Torch to StableHLO to Hexagon-MLIR Workflow

This workflow:
1. Exports a Hugging Face PyTorch model checkpoint through Torch-XLA to StableHLO
2. Lowers StableHLO to Linalg via jaxlib passes
3. Packs model weights into a safetensors bundle
4. Compiles the linalg module to an object file with hexagon-mlir
5. Executes the object file on your Qualcomm Hexagon NPU

```text
PyTorch checkpoint -> torch.export -> StableHLO -> Linalg -> Hexagon object -> device
```

This tutorial covers the `gemma3_300M` selection: an embedding model (not a
causal language model) whose export produces a 768-dimensional embedding after
masked mean pooling, two dense projection layers, and L2 normalization.

## Before you start

Complete [StableHLO setup](setup.md).

## Gemma3 300M Embedding Model

Download the Gemma3 300M checkpoint via the Hugging Face API to `$HEXAGON_MLIR_ROOT/gemma3_300M`

> **Note:** Before running `hf download`, you need a Hugging Face account, an access token (generated in your
> account settings), and approved permission to access the gated model. Request access
> [here](https://huggingface.co/google/embeddinggemma-300m). After that, authenticate with `hf auth login`.

```bash
curl -LsSf https://hf.co/cli/install.sh | bash
hf download google/embeddinggemma-300m --local-dir $HEXAGON_MLIR_ROOT/gemma3_300M
```

The example command uses a batch of two so the device test can compare two embeddings.
The prompts passed to the device runner include the checkpoint's query prefix; the exporter reads that
prefix from `config_sentence_transformers.json` itself.

```bash
export GEMMA3_CHECKPOINT="$HEXAGON_MLIR_ROOT/gemma3_300M"
# Set up work directory where produced linalg model (OUTPUT) is dropped as well as (RUN) directory where linalg->hexagon obj is dropped in addition to execution results
export WORK_DIR="$PWD/work"
export GEMMA3_OUT="$WORK_DIR/output_gemma3_300M"
export GEMMA3_RUN="$WORK_DIR/run_gemma3_300M"
export GEMMA3_PROMPTS='task: search result | query: What is the capital of France?,task: search result | query: What is the capital of Italy?'

python \
  "$HEXAGON_MLIR_ROOT/scripts/gemma_specific_scripts/gemma_torch_xla_export/driver.py" \
  --model gemma3_300M \
  --checkpoint-path "$GEMMA3_CHECKPOINT" \
  --output-dir "$GEMMA3_OUT" \
  --mode prefill \
  --no-kv-cache \
  --context-length 128 \
  --batch-size 2 \
  --prompt "What is the capital of France?"

python "$HEXAGON_MLIR_ROOT/scripts/gemma_specific_scripts/gemma_torch_xla_export/make_weights_safetensors.py" \
  --data-dir "$GEMMA3_OUT/data" \
  --forward-meta "$GEMMA3_OUT/functions/forward.meta" \
  --weights "$GEMMA3_OUT/weights.safetensors" \
  --weights-metadata "$GEMMA3_OUT/weights_metadata.json"

python "$HEXAGON_MLIR_ROOT/scripts/gemma_specific_scripts/run_gemma.py" \
  --linalg "$GEMMA3_OUT/linalg.mlir" \
  --weights "$GEMMA3_OUT/weights.safetensors" \
  --metadata "$GEMMA3_OUT/weights_metadata.json" \
  --tokenizer-dir "$GEMMA3_CHECKPOINT" \
  --prompts "$GEMMA3_PROMPTS" \
  --simple-extend-va \
  --out-dir "$GEMMA3_RUN"
```

The device test detects the `[batch, 768]` Linalg result as "embedding mode",
tokenizes the two prompts, runs the graph on device, and reports the cosine
similarity. Keep `--batch-size` equal to the number of comma-separated prompts.
For a single embedding, use batch size 1 and one prompt.

### With HexKL and Multithreading

To improve performance, enable HexKL kernels, multithreading, and FP32-to-FP16
relaxation. FP32 matmul relaxation lowers FP32 matrix multiplications to FP16,
which HexKL can accelerate at the cost of reduced numerical precision.

```bash
python "$HEXAGON_MLIR_ROOT/scripts/gemma_specific_scripts/run_gemma.py" \
  --linalg "$GEMMA3_OUT/linalg.mlir" \
  --weights "$GEMMA3_OUT/weights.safetensors" \
  --metadata "$GEMMA3_OUT/weights_metadata.json" \
  --tokenizer-dir "$GEMMA3_CHECKPOINT" \
  --prompts "$GEMMA3_PROMPTS" \
  --simple-extend-va \
  --out-dir "$GEMMA3_RUN" \
  --enable-hexkl \
  --relax-fp32-matmul-to-fp16 \
  --enable-multi-threading
```

## 4. Large Model Support and Demo on Gemma2 2B LLM

The goal of this section is to describe the features needed to run large
language models at the edge with the StableHLO flow, using Gemma2 2B
(`gemma2_2b_it`) as the demo. Unlike the 300M embedding model above, this is a
causal language model with billions of weights, so it needs address-space
remapping, weight prepacking, matmul reuse scheduling, and multithreading to
compile and run well.

### Export Gemma2 2B to Linalg

The export steps are identical to the Gemma3 300M ones above apart from the
model name and paths, so they are wrapped in a small shell function. Download
the checkpoint first (`hf download google/gemma-2-2b-it --local-dir "$HEXAGON_MLIR_ROOT/gemma-2-2b-it"`;
the model is gated, see the note above).

```bash
export_gemma_to_linalg() { # <model> <checkpoint> <out-dir>
  python "$HEXAGON_MLIR_ROOT/scripts/gemma_specific_scripts/gemma_torch_xla_export/driver.py" \
    --model "$1" --checkpoint-path "$2" --output-dir "$3" \
    --mode prefill --no-kv-cache --context-length 128 --batch-size 2 \
    --prompt "What is the capital of France?"
  python "$HEXAGON_MLIR_ROOT/scripts/gemma_specific_scripts/gemma_torch_xla_export/make_weights_safetensors.py" \
    --data-dir "$3/data" \
    --forward-meta "$3/functions/forward.meta" \
    --weights "$3/weights.safetensors" \
    --weights-metadata "$3/weights_metadata.json"
}

export GEMMA2_CHECKPOINT="$HEXAGON_MLIR_ROOT/gemma-2-2b-it"
export GEMMA2_OUT="$WORK_DIR/output_gemma_2_2b_it"
export GEMMA2_RUN="$WORK_DIR/run_gemma_2_2b_it"
export_gemma_to_linalg gemma2_2b_it "$GEMMA2_CHECKPOINT" "$GEMMA2_OUT"
```

### Compile and run on device

```bash
export SIMPLE_EXTEND_VA=True
export HEXAGON_OUTLINE_LINALG_GENERIC=1

RUN_GEMMA_ARGS=(
  --gemma-root "$GEMMA2_OUT"
  --linalg "$GEMMA2_OUT/linalg.mlir"
  --weights "$GEMMA2_OUT/weights.safetensors"
  --metadata "$GEMMA2_OUT/weights_metadata.json"
  --tokenizer-dir "$GEMMA2_CHECKPOINT"
  --out-dir "$GEMMA2_RUN"
  --simple-extend-va
  --disable-i1-vectorization
  --enable-multi-threading
  --num-threads 6
  --fusion-elementwise-only
  --chunk-bytes 1048576
  --va-min-size-for-fd 1048576
  --enable-hexkl
  --hexkl-mode micro
  --relax-fp32-matmul-to-fp16
  --prepack-weights
  --prepack-dir "$GEMMA2_RUN/weights"
  --hexkl-runtime-reuse-schedule whole-a-single-strip
  --hexkl-runtime-reuse-vtcm-budget-bytes 8384512
)

python "$HEXAGON_MLIR_ROOT/scripts/gemma_specific_scripts/run_gemma.py" "${RUN_GEMMA_ARGS[@]}"
```

This command uses many flags, explained in the sections below. The key ones are:
- **Address space:** `--simple-extend-va` and `--va-min-size-for-fd` support models larger than the DSP's 32-bit address space by remapping buffers.
- **Matmul performance:** `--prepack-weights` and the `--hexkl-runtime-reuse-*` flags.
- **Accuracy:** `--relax-fp32-matmul-to-fp16` and, when needed, `--hexkl-act-scale-file`.

### Large address space: `--simple-extend-va` and `--va-min-size-for-fd`

The DSP has a 32-bit virtual address space, which a multi-gigabyte model
exceeds. `--simple-extend-va` (with `SIMPLE_EXTEND_VA=True`) enables a simple
file-descriptor-based path that maps large buffers into the DSP address space
on demand. `--va-min-size-for-fd` sets the minimum buffer size (default 1 MB)
that uses this fd-based path; smaller buffers are passed normally.
`--chunk-bytes` sets the VA/vMem chunk size used at compile and run time.

### Multithreading: `--enable-multi-threading` and `--num-threads`

`--enable-multi-threading` splits `linalg.generic` kernels (the non-matmul ops
such as element-wise ops, reductions, and normalizations) across hardware
threads, accelerating them. `--num-threads` sets the thread count.

### Compile-time options

`--fusion-elementwise-only` restricts fusion to element-wise ops,
`--disable-i1-vectorization` skips vectorizing ops with `i1` operands (which
Hexagon cannot select as `<N x i1>` stores), and `HEXAGON_OUTLINE_LINALG_GENERIC=1`
outlines each `linalg.generic` into its own function to reduce object-generation time.

### HexKL: `--enable-hexkl` and related flags

`--enable-hexkl` lowers matmuls to HexKL (the HMX matrix-multiply kernel
library) and links it in. The related flags are:

- `--hexkl-mode micro` selects the HexKL runtime mode (`micro`, `macro`, or `micro-daemon`).
- `--relax-fp32-matmul-to-fp16` relaxes FP32 matmul inputs to FP16, since HMX only computes in FP16, Int16, and Int8. This trades some precision for HMX acceleration. It is sometimes not enough: if the dynamic range of a matmul's weights and activations is too large for FP16, the results overflow or lose accuracy. In that case, the HexKL activation-scale feature (`--hexkl-act-scale-file`) is needed; see [Generating HexKL scales](hexkl_scales.md). Gemma2 2B does not need it, but some large models do.
- `--prepack-weights` and `--prepack-dir` rearrange weights ahead of time into the layout the HMX matmul consumes, so no repacking happens at run time. The packed weights are stored in `--prepack-dir`.
- `--hexkl-runtime-reuse-schedule` (`legacy`, `whole-a-single-strip`, `whole-a-grouped-panels`) chooses how matmul operands are reused in VTCM across tiles, and `--hexkl-runtime-reuse-vtcm-budget-bytes` caps the per-matmul VTCM used for that reuse (it is not the device capacity).

## 5. How HVX and HMX Are Used

The compiler maps every op in the model to one of three execution paths:
HVX vector instructions (most ops), HVX runtime library calls (transcendentals),
or the HMX matrix-multiply engine (matmuls). The IR dump at
`compile_irdump.mlir` (produced by passing `--dump-ir` to `run_gemma.py`)
shows each of these paths in the same file.

### HVX: element-wise ops map 1-to-1 to vector instructions

Arithmetic ops on HVX-width vectors (32 × f32 = 128 bytes = one HVX register)
lower directly to a single HVX instruction via LLVM's Hexagon back-end.  No
library call, no loop — one MLIR op becomes one assembly instruction:

```mlir
// After vectorization (from compile_irdump.mlir):
%15 = arith.addf %9, %14  : vector<64xf32>   // → V6_vadd_sf  (two HVX regs)
%16 = arith.mulf %7, %11  : vector<64xf32>   // → V6_vmpy_sf
%17 = arith.mulf %16, %15 : vector<64xf32>   // → V6_vmpy_sf
%18 = arith.truncf %17    : vector<64xf32> to vector<64xf16>  // → V6_vpackl
```

In LLVM IR the same values appear as `llvm.fadd`, `llvm.fmul`, etc. on
`vector<32xf32>` (one physical HVX register); LLVM then selects the
corresponding `V6_vadd_sf` / `V6_vmpy_sf` / `V6_vmpyhss` instructions.
Loads and stores are similarly direct:

```mlir
%34 = llvm.load %ptr {alignment = 4} : !llvm.ptr -> vector<64xf32>
      llvm.store %result, %out {alignment = 4} : vector<64xf32>, !llvm.ptr
```

### HVX runtime libraries: transcendentals

A handful of ops have no single HVX instruction.  `math.exp`, `math.tanh`,
`math.rsqrt`, `math.sqrt`, `llvm.intr.pow`, `llvm.intr.cos`, and
`llvm.intr.sin` are lowered to calls into HVX-vectorized runtime libraries
(`_hexagon_runtime_*__vf` or `qhmath_*`).  These libraries are written with
HVX intrinsics directly and process a full vector per call.

Softmax attention in Gemma (from `compile_irdump.mlir`):

```mlir
// math.exp on tensor<2x3x128x128xf32>:
%mapped_139 = linalg.map { math.exp }
    ins(%mapped_138 : tensor<2x3x128x128xf32>)
   outs(%95        : tensor<2x3x128x128xf32>)
```

After full lowering this becomes:

```mlir
// LLVM IR — vectorized loop body, 32 floats per call:
%49 = llvm.fsub %43, %48 {fastmathFlags = #llvm.fastmath<reassoc>} : vector<32xf32>
%50 = llvm.bitcast %49 : vector<32xf32> to vector<32xi32>
%51 = llvm.call @_hexagon_runtime_exp__vf(%50) : (vector<32xi32>) -> vector<32xi32>
%52 = llvm.bitcast %51 : vector<32xi32> to vector<32xf32>
```

GeLU activation uses `math.tanh` (from the same dump):

```mlir
%mapped_203 = linalg.map { math.tanh }
    ins(%mapped_202 : tensor<2x128x1152xf32>)
   outs(%145        : tensor<2x128x1152xf32>)
```

Which lowers to:

```mlir
%59 = llvm.call @_hexagon_runtime_tanh__vf(%58) : (vector<32xi32>) -> vector<32xi32>
```

RMS-norm uses `math.rsqrt`; scalar fallback uses `qhmath_rsqrt_f`:

```mlir
%mapped_28 = linalg.map { math.rsqrt }
    ins(%mapped_27 : tensor<2x128x1xf32>)
   outs(%10        : tensor<2x128x1xf32>)
// ... lowers to:
%35 = llvm.call @qhmath_rsqrt_f(%34) : (f32) -> f32
```

The `_hexagon_runtime_*__vf` functions are part of the hexagon runtime (see
`qcom_hexagon_backend/bin/runtime/`); `qhmath_*` functions come from the
Hexagon SDK's scalar math library.

### HMX: matmuls via the HexKL micro API

The model's projection layers are `linalg.matmul` ops.  When
`--enable-hexkl --relax-fp32-matmul-to-fp16` is active, the compiler first
relaxes FP32 inputs to FP16, then converts each `linalg.matmul` to a single
`hexkl.matmul` op:

```mlir
// After RelaxFP32MatmulToFP16 + MatmulToHexKL (from compile_irdump.mlir):
%13 = hexkl.matmul
    ins(%9, %11 : tensor<256x768xf16>, tensor<768x768xf16>)
   outs(%12     : tensor<256x768xf32>) -> tensor<256x768xf32>

%32 = hexkl.matmul
    ins(%28, %30 : tensor<256x768xf16>, tensor<768x256xf16>)
   outs(%31      : tensor<256x256xf32>) -> tensor<256x256xf32>
```

`DecomposeHexKLMatmulPass` then tiles each `hexkl.matmul` into a tiled loop
nest that calls the HMX micro API — a low-level API that programs the HMX
accumulator directly:

```mlir
// Tiled LLVM IR emitted by DecomposeHexKLMatmulPass (compile_irdump.mlir):

// 1. Copy activation tile to VTCM and convert to AH (activation-halved) layout
llvm.call @hexkl_micro_hmx_copy_submatrix_to_f16(...)
llvm.call @hexkl_micro_hmx_rm_to_ah_f16(%act_vtcm, %act_offset, %k_offset)

// 2. Per K-tile: clear accumulator, load weight tile to WH layout, run mm
llvm.call @hexkl_micro_hmx_acc_clear_f16()
llvm.call @hexkl_micro_hmx_rm_to_wh_f16(%wgt_vtcm, %c98304_i32, %wgt_src,
                                          %wgt_offset, %k_offset, %c768_i32)
llvm.call @hexkl_micro_hmx_mm_f16(%acc_ptr, %tile_offset, %c98304_i32)

// 3. After K-loop: read accumulator and convert result back to row-major FP32
llvm.call @hexkl_micro_hmx_acc_read_f16(%acc_buf, %read_offset, %c102400_i32)
llvm.call @hexkl_micro_hmx_ah_to_rm_f16(%out_vtcm, %c98304_i32, %c102400_i32)
```

The sequence is: load activations → load weights → `acc_clear` → `mm` (one
K-tile per call) → `acc_read` → write result.  Every step runs on the HMX
engine inside the DSP core.

### Summary

| Op class | IR example | Lowering |
|---|---|---|
| `arith.addf`, `arith.mulf` on `vector<32xf32>` | `%15 = arith.addf %9, %14 : vector<64xf32>` | Single HVX instruction (`V6_vadd_sf`) |
| `math.exp`, `math.tanh` on tensors | `linalg.map { math.exp } ins(tensor<2x3x128x128xf32>)` | `@_hexagon_runtime_exp__vf` / `@_hexagon_runtime_tanh__vf` (HVX intrinsic library) |
| `math.rsqrt` scalar residual | `linalg.map { math.rsqrt } ins(tensor<2x128x1xf32>)` | `@qhmath_rsqrt_f` (Hexagon SDK scalar math) |
| `linalg.matmul` with `--enable-hexkl` | `hexkl.matmul ins(tensor<256x768xf16>, tensor<768x768xf16>)` | HMX micro API: `acc_clear` → `rm_to_wh` → `mm` → `acc_read` |

## Outputs

The export directory contains `stablehlo.mlir`, `linalg.mlir`,
`functions/forward.meta`, exported parameter arrays under `data/`, and constants
under `constants/`. The weight-packing step creates `weights.safetensors` and
`weights_metadata.json`; `run_gemma.py` writes the object, logs, and execution
artifacts to the selected run directory.
