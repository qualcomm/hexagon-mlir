#!/usr/bin/env bash
# Compile and run gemma-2-2b-it (exported by export_gemma_2_2b.sh) on Hexagon.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HEXAGON_MLIR_ROOT="${HEXAGON_MLIR_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"

# Output of export_gemma_2_2b.sh (linalg.mlir, weights, metadata, functions/forward.meta)
EXPORT_DIR="${EXPORT_DIR:-$HEXAGON_MLIR_ROOT/work/output_gemma_2_2b_it}"
# Tokenizer comes from the HF checkpoint
TOKENIZER_DIR="${TOKENIZER_DIR:-$HEXAGON_MLIR_ROOT/gemma-2-2b-it}"
#WORK_DIR="${WORK_DIR:-$HEXAGON_MLIR_ROOT/work/exp_1_gemma_2_2b_it}"
#WORK_DIR="${WORK_DIR:-$HEXAGON_MLIR_ROOT/work/exp_2_gemma_2_2b_it_feo}"
WORK_DIR="${WORK_DIR:-$HEXAGON_MLIR_ROOT/work/exp_2_gemma_2_2b_it_hexkl}"
LOG_FILE="$WORK_DIR/run.log"

export SIMPLE_EXTEND_VA=True
export HEXAGON_OUTLINE_LINALG_GENERIC=1

mkdir -p "$WORK_DIR"
python "$SCRIPT_DIR/run_gemma.py" \
  --gemma-root "$EXPORT_DIR" \
  --linalg "$EXPORT_DIR/linalg.mlir" \
  --weights "$EXPORT_DIR/weights.safetensors" \
  --metadata "$EXPORT_DIR/weights_metadata.json" \
  --tokenizer-dir "$TOKENIZER_DIR" \
  --out-dir "$WORK_DIR" \
  --dump-ir \
  --simple-extend-va \
  --disable-i1-vectorization \
  --enable-multi-threading \
  --num-threads 6 \
  --fusion-elementwise-only \
  --chunk-bytes 1048576 \
  --va-min-size-for-fd 1048576 \
  --enable-hexkl \
  --hexkl-mode micro \
  --relax-fp32-matmul-to-fp16 \
  --prepack-weights \
  --prepack-dir "$WORK_DIR/weights" \
  --hexkl-runtime-reuse-schedule whole-a-single-strip \
  --hexkl-runtime-reuse-vtcm-budget-bytes 8384512 \
  "$@" 2>&1 | tee "$LOG_FILE"
  
#--inject-progress-prints \
