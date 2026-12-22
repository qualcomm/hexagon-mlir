"""
Run the Gemma model on x86 via the MLIR lowering pipeline.

This is the x86 counterpart of the Gemma StableHLO test.  Instead of
compiling for Hexagon and executing on device, it lowers the linalg MLIR
to native x86, links a C++ wrapper, and runs locally.

Steps:
  1. Parse the linalg .mlir file.
  2. Lower: linalg → loops → LLVM dialect (mlir-opt).
  3. Translate to LLVM IR (mlir-translate --mlir-to-llvmir).
  4. Compile + link with a generated C++ wrapper (clang++).
  5. Run the resulting binary locally and decode the output.

Configuration via env vars or pytest CLI flags:
  X86_OUT_DIR         Directory for artifacts (compiled objects, logs).
                      Default: /tmp/gemma_x86_<timestamp>
  X86_IR_DUMP_DIR     Directory to write per-stage MLIR/LLVM dumps.
                      Not written when unset.
  X86_RUN_LOG         Path for the execution log.
                      Default: <X86_OUT_DIR>/run.log
  GEMMA_LINALG       Path to the linalg .mlir file.
  GEMMA_WEIGHTS      Path to the .safetensors file.
  GEMMA_METADATA     Path to the .weights_metadata.json file.
  GEMMA_TOKENIZER_DIR  Path to the tokenizer directory.
  GEMMA_PROMPTS      Comma-separated prompts for embedding mode.
                      Default: "dog,cat"

pytest options (added to conftest.py):
  --x86-out-dir DIR   Override X86_OUT_DIR.
  --x86-ir-dump-dir DIR  Override X86_IR_DUMP_DIR.
  --x86-run-log FILE  Override X86_RUN_LOG.
  --inject-io-print   Capture memref I/O; the single-run test also writes scales JSON.
  --compile-only      Stop after compilation; do not run the binary.
"""

from pathlib import Path
from typing import Optional
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import torch

# ──────────────────────────────────────────────────────────────────────────────
# Module-level defaults (mirrors the Gemma StableHLO test structure)
# ──────────────────────────────────────────────────────────────────────────────

DROP_DIR = Path(".")
LINALG_FILE = Path(__file__).parent / "gemma_2b.linalg.mlir"
WEIGHTS_FILE = DROP_DIR / "gemma_2b.weights.safetensors"
METADATA_FILE = DROP_DIR / "gemma_2b.weights_metadata.json"
TOKENIZER_DIR = Path(os.environ.get("TOKENIZER_DIR", str(DROP_DIR / "fast_model_dir")))

SEQ_LEN = 128
BATCH_SIZE = 1

# ──────────────────────────────────────────────────────────────────────────────
# Helpers (copied from the Gemma StableHLO test)
# ──────────────────────────────────────────────────────────────────────────────


def _infer_seq_shape(linalg_path: Path):
    global SEQ_LEN, BATCH_SIZE
    try:
        text = linalg_path.read_text(errors="replace")
        m = re.search(r"tensor<(\d+)x(\d+)xi32>", text)
        if m:
            BATCH_SIZE = int(m.group(1))
            SEQ_LEN = int(m.group(2))
    except OSError:
        pass


_infer_seq_shape(LINALG_FILE)


def _infer_return_shape(linalg_path: Path):
    try:
        text = linalg_path.read_text(errors="replace")
    except OSError:
        return None
    for line in text.splitlines():
        if "func.func public @main" not in line:
            continue
        m = re.search(r"->\s*\(?\s*tensor<([0-9x]+)x(?:f32|i32|f16|bf16)>", line)
        if not m:
            return None
        return [int(d) for d in m.group(1).split("x")]
    return None


def _load_weights() -> list:
    import safetensors.torch

    weights = Path(os.environ.get("GEMMA_WEIGHTS", str(WEIGHTS_FILE)))
    metadata = Path(os.environ.get("GEMMA_METADATA", str(METADATA_FILE)))
    meta = json.loads(metadata.read_text())
    names = meta["names"]
    kept = meta["kept_var_idx"]
    N = len(names)
    sd = safetensors.torch.load_file(str(weights), device="cpu")
    return [sd[names[kept[i]]] for i in range(len(kept)) if kept[i] < N]


def _build_inputs(input_ids_1d: list) -> list:
    inputs = _load_weights()
    seq = input_ids_1d[-SEQ_LEN:]
    pad_len = SEQ_LEN - len(seq)
    padded_ids = [0] * pad_len + seq
    mask = [0] * pad_len + [1] * len(seq)
    ids_row = torch.tensor([padded_ids], dtype=torch.int32)
    msk_row = torch.tensor([mask], dtype=torch.int32)
    inputs.append(ids_row.expand(BATCH_SIZE, -1).contiguous())
    inputs.append(msk_row.expand(BATCH_SIZE, -1).contiguous())
    return inputs


def _build_embedding_inputs(prompts: list) -> list:
    from transformers import AutoTokenizer

    inputs = _load_weights()
    tokenizer = AutoTokenizer.from_pretrained(str(TOKENIZER_DIR))
    enc = tokenizer(
        prompts,
        return_tensors="pt",
        padding="max_length",
        max_length=SEQ_LEN,
        truncation=True,
    )
    ids = enc["input_ids"].to(torch.int32)
    mask = enc["attention_mask"].to(torch.int32)
    n = ids.shape[0]
    if n < BATCH_SIZE:
        pad = BATCH_SIZE - n
        ids = torch.cat([ids, torch.zeros(pad, SEQ_LEN, dtype=torch.int32)], 0)
        mask = torch.cat([mask, torch.zeros(pad, SEQ_LEN, dtype=torch.int32)], 0)
    elif n > BATCH_SIZE:
        ids, mask = ids[:BATCH_SIZE], mask[:BATCH_SIZE]
    inputs.extend([ids.contiguous(), mask.contiguous()])
    return inputs


# ──────────────────────────────────────────────────────────────────────────────
# LLVM toolchain resolution
# ──────────────────────────────────────────────────────────────────────────────


def _resolve_llvm_dir() -> Path:
    override = os.environ.get("LLVM_DIR")
    if override:
        llvm_dir = Path(override).expanduser()
        if llvm_dir.is_dir():
            return llvm_dir
        raise RuntimeError(f"LLVM_DIR does not name a directory: {llvm_dir}")

    raise RuntimeError(
        "LLVM_DIR is not set. Run `source scripts/set_local_env.sh` or set "
        "LLVM_DIR to the LLVM install used to build hexagon-mlir."
    )


# ──────────────────────────────────────────────────────────────────────────────
# x86 Executor
# ──────────────────────────────────────────────────────────────────────────────


class X86Executor:
    """
    Compile a linalg MLIR module to x86 and run it locally.

    This replaces HexagonExecutor for x86 debugging and golden scale capture.

    Parameters
    ----------
    out_dir       Directory for build artifacts.
    ir_dump_dir   If set, per-stage IR dumps are written here.
    run_log       If set, execution stdout/stderr is tee'd to this file.
    inject_io_print  If True, adds --x86-print-func-io to the mlir-opt pipeline.
    llvm_dir      Override the LLVM tools directory.
    """

    def __init__(
        self,
        out_dir: Path,
        ir_dump_dir: Optional[Path] = None,
        run_log: Optional[Path] = None,
        inject_io_print: bool = False,
        io_print_num_values: int = 10,
        llvm_dir: Optional[Path] = None,
        plugin_build_dir: Optional[Path] = None,
    ):
        self.out_dir = Path(out_dir)
        self.ir_dump_dir = Path(ir_dump_dir) if ir_dump_dir else None
        self.run_log = Path(run_log) if run_log else None
        self.inject_io_print = inject_io_print
        self.io_print_num_values = io_print_num_values
        self.llvm_dir = Path(llvm_dir) if llvm_dir else _resolve_llvm_dir()

        self.out_dir.mkdir(parents=True, exist_ok=True)
        if self.ir_dump_dir:
            self.ir_dump_dir.mkdir(parents=True, exist_ok=True)

        self.mlir_opt = self.llvm_dir / "bin" / "mlir-opt"
        self.mlir_translate = self.llvm_dir / "bin" / "mlir-translate"
        self.clangxx = self.llvm_dir / "bin" / "clang++"
        self.llc = self.llvm_dir / "bin" / "llc"
        self.mlir_include = self.llvm_dir / "include"
        self.mlir_lib = self.llvm_dir / "lib"

        # print_io plugin: mlir_opt_print_io driver + libX86PrintRuntimeUtils.a
        _script_dir = Path(__file__).parent
        _default_plugin_build = _script_dir / "print_io_plugin" / "build"
        self.plugin_build_dir = (
            Path(plugin_build_dir)
            if plugin_build_dir
            else Path(
                os.environ.get("PRINT_IO_PLUGIN_BUILD", str(_default_plugin_build))
            )
        )
        self.mlir_opt_print_io = self.plugin_build_dir / "mlir_opt_print_io"
        self.runtime_lib = self.plugin_build_dir / "libX86PrintRuntimeUtils.a"

        # Paths produced during compilation
        self.llvm_dialect_mlir: Optional[Path] = None
        self.llvm_ir: Optional[Path] = None
        self.executable: Optional[Path] = None

        # Paths produced during compilation
        self.llvm_dialect_mlir: Optional[Path] = None
        self.llvm_ir: Optional[Path] = None
        self.executable: Optional[Path] = None

    def _run(self, cmd: list, desc: str, log_fh=None) -> str:
        """Run a subprocess, tee stdout+stderr to log_fh, return combined output."""
        print(f"==> {desc}", flush=True)
        result = subprocess.run(cmd, capture_output=True, text=True)
        out = result.stdout + result.stderr
        if log_fh:
            log_fh.write(f"\n--- {desc} ---\n")
            log_fh.write(f"CMD: {' '.join(str(c) for c in cmd)}\n")
            log_fh.write(out)
        if result.returncode != 0:
            print(out, flush=True)
            raise RuntimeError(f"{desc} failed (exit {result.returncode}).\n{out}")
        return out

    def compile(self, linalg_path: Path, stem: str = "gemma_x86") -> Path:
        """
        Lower linalg_path to a native x86 executable.

        Returns the path to the compiled LLVM IR file.
        """
        log_fh = None
        compile_log = self.out_dir / f"{stem}_compile.log"
        log_fh = open(compile_log, "w", buffering=1)
        log_fh.write(
            f"X86Executor compile started: {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
        )
        log_fh.write(f"  linalg : {linalg_path}\n")
        log_fh.write(f"  out_dir: {self.out_dir}\n")
        log_fh.write(f"  llvm   : {self.llvm_dir}\n\n")

        try:
            # ── Stage 0: pre-process MLIR ──────────────────────────────────────
            # Strip hexagon target triple and inject llvm.emit_c_interface so
            # convert-func-to-llvm emits _mlir_ciface_<name> entry points.
            preprocessed = self.out_dir / f"{stem}_preprocessed.mlir"
            text = linalg_path.read_text()
            # Strip MLIR pipeline dump header (present in after_outlining.mlir
            # and any file saved mid-pipeline with MLIR_ENABLE_DUMP).
            # Format: // -----// IR Dump After ... //----- //
            text = re.sub(
                r"^//\s*-+//[^\n]*//-+\s*//\s*\n?", "", text, flags=re.MULTILINE
            )
            text = re.sub(r',\s*llvm\.target_triple\s*=\s*"hexagon"', "", text)
            text = re.sub(r'llvm\.target_triple\s*=\s*"hexagon"\s*,\s*', "", text)
            text = re.sub(r'llvm\.target_triple\s*=\s*"hexagon"', "", text)

            # Add llvm.emit_c_interface to public func declarations.
            # The linalg file's @main signature is a single very long line.
            # We match the opening of each public func line and append the attribute.
            # Strategy: if there's a "func.func public @name" line that ends with
            # ") {" or ") attributes {...} {", inject into the attributes block.
            def _add_emit_c_iface_line(line):
                if "func.func public @" not in line:
                    return line
                if "llvm.emit_c_interface" in line:
                    return line
                # Lines end with ") {" for no-attr or ") attributes {...} {" with attr
                # Insert into existing attributes block if present
                attr_m = re.search(r"attributes\s*\{", line)
                if attr_m:
                    pos = attr_m.end()
                    return line[:pos] + "llvm.emit_c_interface, " + line[pos:]
                # No attributes block — insert one before the final " {"
                # The line ends with the body-opening brace; find it
                if line.rstrip().endswith("{"):
                    stripped = line.rstrip()
                    # Remove trailing ' {'
                    base = stripped[:-1].rstrip()
                    return base + " attributes {llvm.emit_c_interface} {\n"
                return line

            text = "\n".join(_add_emit_c_iface_line(l) for l in text.splitlines())
            preprocessed.write_text(text)
            log_fh.write(f"Pre-processed: {preprocessed}\n\n")

            # ── Stage 1: linalg/tensor → LLVM dialect ─────────────────────────
            # --print-func-io is inserted after OSB and before convert-func-to-llvm.
            # It requires mlir_opt_print_io (our custom driver) instead of mlir-opt.
            # Note: --lower-affine runs twice: once before expand-strided-metadata
            # and once after (expand-strided-metadata produces new affine.apply ops).
            llvm_mlir = self.out_dir / f"{stem}_llvm_dialect.mlir"
            passes = [
                "--one-shot-bufferize=bufferize-function-boundaries=true"
                " allow-return-allocs-from-loops=true",
                "--convert-linalg-to-loops",
                "--lower-affine",
                "--convert-scf-to-cf",
                "--expand-strided-metadata",
                "--lower-affine",
            ]
            if self.inject_io_print:
                passes.append(f"--print-func-io=num-values={self.io_print_num_values}")
            passes += [
                "--convert-cf-to-llvm",
                "--convert-math-to-llvm",
                "--convert-arith-to-llvm",
                "--convert-func-to-llvm",
                "--finalize-memref-to-llvm",
                "--reconcile-unrealized-casts",
            ]

            # Use mlir_opt_print_io when the print-func-io pass is requested.
            if self.inject_io_print:
                if not self.mlir_opt_print_io.exists():
                    raise RuntimeError(
                        f"mlir_opt_print_io not found at {self.mlir_opt_print_io}.\n"
                        f"Build it with: cd print_io_plugin && mkdir build && cd build && "
                        f"cmake .. -DLLVM_DIR={self.llvm_dir} && make mlir_opt_print_io"
                    )
                opt_bin = self.mlir_opt_print_io
            else:
                opt_bin = self.mlir_opt

            self._run(
                [str(opt_bin)] + passes + [str(preprocessed), "-o", str(llvm_mlir)],
                "Lowering to LLVM dialect",
                log_fh,
            )
            self.llvm_dialect_mlir = llvm_mlir
            if self.ir_dump_dir:
                import shutil

                shutil.copy(
                    llvm_mlir, self.ir_dump_dir / f"{stem}_01_llvm_dialect.mlir"
                )

            # ── Stage 2: LLVM dialect → LLVM IR (.ll) ─────────────────────────
            llvm_ir = self.out_dir / f"{stem}.ll"
            self._run(
                [
                    str(self.mlir_translate),
                    "--mlir-to-llvmir",
                    str(llvm_mlir),
                    "-o",
                    str(llvm_ir),
                ],
                "Translating to LLVM IR",
                log_fh,
            )
            # ── Stage 2b: rename @main to @mlir_kernel_main to avoid linker clash ──
            # The kernel's LLVM IR defines @main (the MLIR function name).
            # _mlir_ciface_main calls @main internally, so we rename @main -> @mlir_kernel_main
            # while preserving the @_mlir_ciface_main wrapper.
            import shutil

            llvm_ir_renamed = self.out_dir / f"{stem}_renamed.ll"
            ir_text = llvm_ir.read_text()
            # Replace '@main(' and '@main ' (calls/refs) but not '@_mlir_ciface_main'
            ir_text = re.sub(
                r"(?<!ciface_)@main(?=[(\s,])", "@mlir_kernel_main", ir_text
            )
            llvm_ir_renamed.write_text(ir_text)
            llvm_ir = llvm_ir_renamed

            self.llvm_ir = llvm_ir
            if self.ir_dump_dir:
                shutil.copy(llvm_ir, self.ir_dump_dir / f"{stem}_02.ll")

            print(f"    OK: {llvm_mlir}", flush=True)
            print(f"    OK: {llvm_ir}", flush=True)

        finally:
            if log_fh:
                log_fh.close()

        print(f"    Compile log: {compile_log}", flush=True)
        return llvm_ir

    def compile_with_wrapper(
        self,
        linalg_path: Path,
        wrapper_cpp: Path,
        extra_sources: list = None,
        stem: str = "gemma_x86",
    ) -> Path:
        """
        Compile the kernel and link with a C++ wrapper to produce an executable.

        Returns the path to the executable.
        """
        llvm_ir = self.compile(linalg_path, stem=stem)
        exe = self.out_dir / f"{stem}_exec"

        compile_log = self.out_dir / f"{stem}_link.log"
        log_fh = open(compile_log, "w", buffering=1)
        try:
            cmd = [
                str(self.clangxx),
                "-O0",
                "-std=c++17",
                f"-I{self.mlir_include}",
                str(wrapper_cpp),
            ]
            if extra_sources:
                cmd += [str(s) for s in extra_sources]
            cmd += [
                str(llvm_ir),
                f"-L{self.mlir_lib}",
                "-lmlir_c_runner_utils",
                f"-Wl,-rpath,{self.mlir_lib}",
            ]
            # Link the I/O print runtime when the kernel was instrumented.
            if self.inject_io_print and self.runtime_lib.exists():
                cmd.append(str(self.runtime_lib))
            cmd += ["-o", str(exe)]
            self._run(cmd, "Compiling executable", log_fh)
        finally:
            log_fh.close()

        self.executable = exe
        print(f"==> Executable: {exe}", flush=True)
        return exe

    def run(self, exe: Optional[Path] = None, extra_env: dict = None) -> str:
        """
        Run the compiled executable locally.

        Returns the stdout+stderr output as a string.
        """
        exe = exe or self.executable
        if exe is None:
            raise RuntimeError(
                "No executable compiled yet; call compile_with_wrapper first."
            )

        env = dict(os.environ)
        if extra_env:
            env.update(extra_env)

        import resource

        print(f"==> Running: {exe}", flush=True)
        # Increase stack size to 256MB to handle kernels with large call frames
        stack_limit = 256 * 1024 * 1024

        def _set_stack():
            resource.setrlimit(
                resource.RLIMIT_STACK, (stack_limit, resource.RLIM_INFINITY)
            )

        if self.run_log:
            # Stream directly to the log file to avoid buffering gigabytes of
            # print-io output in memory (triggered with large --inject-io-print-num-values).
            self.run_log.parent.mkdir(parents=True, exist_ok=True)
            with open(self.run_log, "w") as log_fh:
                log_fh.write(f"Run started: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                log_fh.write(f"  exe: {exe}\n\n")
                log_fh.flush()
                result = subprocess.run(
                    [str(exe)],
                    stdout=log_fh,
                    stderr=log_fh,
                    env=env,
                    cwd=str(exe.parent),
                    preexec_fn=_set_stack,
                )
            if result.returncode != 0:
                raise RuntimeError(
                    f"Execution failed (exit {result.returncode}). "
                    f"See {self.run_log}"
                )
            return ""
        else:
            result = subprocess.run(
                [str(exe)],
                capture_output=True,
                text=True,
                env=env,
                cwd=str(exe.parent),
                preexec_fn=_set_stack,
            )
            output = result.stdout + result.stderr
            print(output, flush=True)
            if result.returncode != 0:
                raise RuntimeError(
                    f"Execution failed (exit {result.returncode}).\n{output}"
                )
            return output


# ──────────────────────────────────────────────────────────────────────────────
# Wrapper generator
# ──────────────────────────────────────────────────────────────────────────────


def _dtype_to_cpp(dtype_str: str) -> str:
    """Map numpy dtype string to C++ type for StridedMemRefType."""
    return {
        "float32": "float",
        "int32": "int32_t",
        "int8": "int8_t",
        "int16": "int16_t",
        "int64": "int64_t",
    }.get(dtype_str, "float")


def _generate_x86_wrapper(
    inputs: list,
    out_dir: Path,
    func_name: str,
    return_shape: list,
    stem: str = "wrapper_x86",
    num_output_values: int = 8,
) -> Path:
    """
    Generate a C++ main() wrapper for the x86 kernel.

    Writes each input tensor to a .raw file and a manifest.json, then
    generates a C++ wrapper that allocates StridedMemRefType descriptors
    matching the exact dtype and rank of each MLIR @main argument.

    Rank-0 tensors (scalar weights lowered as tensor<f32>) are handled
    specially: StridedMemRefType<T,0> has no sizes[] or strides[] arrays.
    """
    import numpy as np

    # ── Write input .raw files and build manifest ──────────────────────────────
    manifest = []
    for i, t in enumerate(inputs):
        raw_path = out_dir / f"input_{i}.raw"
        arr = t.contiguous().numpy()
        arr.tofile(str(raw_path))
        dtype_str = str(arr.dtype)  # e.g. "float32", "int8"
        manifest.append(
            {
                "idx": i,
                "path": str(raw_path),
                "dtype": dtype_str,
                "shape": list(t.shape),
                "rank": len(t.shape),
                "nelems": int(t.numel()),
                "nbytes": int(t.numel() * t.element_size()),
            }
        )

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    # ── Compute output info ────────────────────────────────────────────────────
    out_rank = len(return_shape) if return_shape else 2
    out_dims = return_shape if return_shape else [1, 1]
    out_nelems = 1
    for d in out_dims:
        out_nelems *= d
    out_dims_csv = ", ".join(str(d) for d in out_dims)
    out_strides = _compute_strides(out_dims)

    # ── Build extern "C" prototype ─────────────────────────────────────────────
    # MLIR C interface ABI: output descriptor is FIRST, then inputs.
    proto_params = [f"  StridedMemRefType<float, {out_rank}> *"]
    for entry in manifest:
        cpp_ty = _dtype_to_cpp(entry["dtype"])
        proto_params.append(f"  StridedMemRefType<{cpp_ty}, {entry['rank']}> *")
    proto_str = ",\n".join(proto_params)

    # ── Build per-input allocation + load block ────────────────────────────────
    alloc_lines = []
    call_args = []
    free_lines = []
    for entry in manifest:
        i = entry["idx"]
        rank = entry["rank"]
        nelems = entry["nelems"]
        nbytes = entry["nbytes"]
        dtype = entry["dtype"]
        shape = entry["shape"]
        cpp_ty = _dtype_to_cpp(dtype)

        # aligned_alloc requires size to be a multiple of alignment.
        # Round up the descriptor struct size to the next multiple of 128.
        desc_size = f"((sizeof(StridedMemRefType<{cpp_ty}, {rank}>) + 127) & ~127ULL)"
        alloc_nbytes_expr = f"(({max(nbytes, 8)}ULL + 127) & ~127ULL)"

        alloc_lines += [
            f"  // input {i}: {shape} {dtype}",
            f"  {{",
            f"    StridedMemRefType<{cpp_ty}, {rank}> *d = "
            f"(StridedMemRefType<{cpp_ty}, {rank}>*)aligned_alloc(128, {desc_size});",
            f"    d->basePtr = ({cpp_ty}*)aligned_alloc(128, {alloc_nbytes_expr});",
            f"    d->data    = d->basePtr;",
            f"    d->offset  = 0;",
        ]
        # rank-0: no sizes[] or strides[] fields in the struct
        if rank > 0:
            strides = _compute_strides(shape)
            for j, dim in enumerate(shape):
                alloc_lines.append(f"    d->sizes[{j}] = {dim};")
            for j, st in enumerate(strides):
                alloc_lines.append(f"    d->strides[{j}] = {st};")
        alloc_lines += [
            f'    FILE *fp = fopen("{entry["path"]}", "rb");',
            f'    if (!fp) {{ fprintf(stderr, "ERROR: cannot open {entry["path"]}\\n"); return 1; }}',
            f"    fread(d->basePtr, 1, {nbytes}, fp);",
            f"    fclose(fp);",
            f"    ptrs[{i}] = (void*)d;",
            f"  }}",
        ]
        call_args.append(f"(StridedMemRefType<{cpp_ty}, {rank}>*)ptrs[{i}]")
        free_lines += [
            f"  free(((StridedMemRefType<{cpp_ty}, {rank}>*)ptrs[{i}])->basePtr);",
            f"  free(ptrs[{i}]);",
        ]

    alloc_block = "\n".join(alloc_lines)
    free_block = "\n".join(free_lines)
    call_block = (
        f"  _mlir_ciface_{func_name}(\n      "
        + ",\n      ".join(["&out_desc"] + call_args)
        + ");"
    )

    src = f"""\
//===-- {stem}.cpp -- auto-generated x86 wrapper -------------------------===//
// Auto-generated by test_gemma_x86.py — do not edit.
//===----------------------------------------------------------------------===//
#include "mlir/ExecutionEngine/CRunnerUtils.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

extern "C" void _mlir_ciface_{func_name}(
{proto_str});

int main() {{
  void *ptrs[{len(inputs)}];

{alloc_block}

  // Output descriptor
  StridedMemRefType<float, {out_rank}> out_desc;
  out_desc.basePtr = (float*)aligned_alloc(128, (({out_nelems} * sizeof(float) + 127) & ~127ULL));
  out_desc.data    = out_desc.basePtr;
  out_desc.offset  = 0;
"""
    for j, d in enumerate(out_dims):
        src += f"  out_desc.sizes[{j}]   = {d};\n"
    for j, s in enumerate(out_strides):
        src += f"  out_desc.strides[{j}] = {s};\n"
    src += f"  memset(out_desc.basePtr, 0, {out_nelems} * sizeof(float));\n"
    src += f"\n{call_block}\n\n"
    src += f"""\
  // Print first {num_output_values} output values
  printf("Output shape: [{out_dims_csv}]\\n");
  int64_t n_show = {out_nelems} < {num_output_values} ? {out_nelems} : {num_output_values};
  printf("First %lld values:", (long long)n_show);
  for (int64_t i = 0; i < n_show; ++i)
    printf(" %g", (double)out_desc.data[i]);
  printf("\\n");

  // Save output
  FILE *fp_out = fopen("output.raw", "wb");
  if (fp_out) {{
    fwrite(out_desc.data, sizeof(float), {out_nelems}, fp_out);
    fclose(fp_out);
    printf("output.raw written ({out_nelems} floats)\\n");
  }}

  free(out_desc.basePtr);
{free_block}
  return 0;
}}
"""

    wrapper_path = out_dir / f"{stem}.cpp"
    wrapper_path.write_text(src)
    return wrapper_path


def _compute_strides(dims: list) -> list:
    strides = []
    s = 1
    for d in reversed(dims):
        strides.append(s)
        s *= d
    return list(reversed(strides))


# ──────────────────────────────────────────────────────────────────────────────
# Main test function
# ──────────────────────────────────────────────────────────────────────────────


def test_gemma_x86(
    compile_only,
    base_dir_for_artifacts,
    inputs_dir,
    linalg_file,
    weights_file,
    metadata_file,
    tokenizer_dir,
    x86_out_dir,
    x86_ir_dump_dir,
    x86_run_log,
    x86_inject_io_print,
    x86_io_print_num_values,
    x86_num_output_values,
):
    """
    x86 counterpart of the Gemma StableHLO test.

    Compiles the linalg MLIR to a native x86 binary and runs it locally.
    No Hexagon device required.
    """
    import pytest

    global LINALG_FILE, WEIGHTS_FILE, METADATA_FILE, TOKENIZER_DIR, SEQ_LEN, BATCH_SIZE

    # ── Resolve paths ──────────────────────────────────────────────────────────
    if linalg_file is not None:
        LINALG_FILE = Path(linalg_file)
        _infer_seq_shape(LINALG_FILE)
        _linalg_dir = LINALG_FILE.parent
        _sf_candidates = list(_linalg_dir.glob("*.safetensors"))
        WEIGHTS_FILE = (
            _sf_candidates[0] if _sf_candidates else _linalg_dir / WEIGHTS_FILE.name
        )
        _meta_candidates = list(_linalg_dir.glob("*.weights_metadata.json"))
        METADATA_FILE = (
            _meta_candidates[0]
            if _meta_candidates
            else _linalg_dir / METADATA_FILE.name
        )
        _tok_dir = _linalg_dir / "fast_model_dir"
        if _tok_dir.is_dir():
            TOKENIZER_DIR = _tok_dir
    if weights_file:
        WEIGHTS_FILE = Path(weights_file)
    if metadata_file:
        METADATA_FILE = Path(metadata_file)
    if tokenizer_dir:
        TOKENIZER_DIR = Path(tokenizer_dir)

    # ── Output dirs ────────────────────────────────────────────────────────────
    _out_dir = Path(
        x86_out_dir
        or os.environ.get("X86_OUT_DIR", "")
        or base_dir_for_artifacts
        or tempfile.mkdtemp(prefix="gemma_x86_")
    )
    _out_dir.mkdir(parents=True, exist_ok=True)

    _ir_dump_dir = None
    _ir_env = x86_ir_dump_dir or os.environ.get("X86_IR_DUMP_DIR", "")
    if _ir_env:
        _ir_dump_dir = Path(_ir_env)

    _run_log = None
    _log_env = x86_run_log or os.environ.get("X86_RUN_LOG", "")
    if _log_env:
        _run_log = Path(_log_env)
    else:
        _run_log = _out_dir / "run.log"

    # ── Determine run mode ─────────────────────────────────────────────────────
    _ret_shape = _infer_return_shape(LINALG_FILE)
    embedding_mode = (
        _ret_shape is not None and len(_ret_shape) == 2 and _ret_shape[-1] == 768
    )

    if embedding_mode:
        print(f"==> MODE: EMBEDDING (return shape {_ret_shape})", flush=True)
    else:
        print(f"==> MODE: LLM LOGITS (return shape {_ret_shape})", flush=True)

    prompts = [
        p.strip()
        for p in os.environ.get("GEMMA_PROMPTS", "dog,cat").split(",")
        if p.strip()
    ]

    # ── Load inputs ───────────────────────────────────────────────────────────
    _has_manifest = bool(inputs_dir) and (Path(inputs_dir) / "manifest.json").exists()
    if _has_manifest:
        _idir = Path(inputs_dir)
        _manifest = json.loads((_idir / "manifest.json").read_text())
        inputs = []
        for i, entry in enumerate(_manifest):
            raw = (_idir / f"_mlir_ciface_main_t{i}.raw").read_bytes()
            dtype = getattr(torch, entry["dtype"])
            t = torch.frombuffer(bytearray(raw), dtype=dtype).reshape(entry["shape"])
            inputs.append(t)
        print(f"Loaded {len(inputs)} inputs from {inputs_dir}", flush=True)
    elif embedding_mode:
        print(f"Loading weights and building embedding inputs for: {prompts}")
        inputs = _build_embedding_inputs(prompts)
    else:
        print("Loading weights and building inputs...")
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(TOKENIZER_DIR))
        prompt = (
            "<|turn>user\n" "What is the capital of France?<turn|>\n" "<|turn>model\n"
        )
        token_ids = tokenizer.encode(prompt)
        inputs = _build_inputs(token_ids)

    print(f"  {len(inputs)} inputs loaded", flush=True)

    # ── Create executor and compile ────────────────────────────────────────────
    executor = X86Executor(
        out_dir=_out_dir,
        ir_dump_dir=_ir_dump_dir,
        run_log=_run_log,
        inject_io_print=x86_inject_io_print,
        io_print_num_values=x86_io_print_num_values,
    )

    # Generate the C++ wrapper
    wrapper_cpp = _generate_x86_wrapper(
        inputs=inputs,
        out_dir=_out_dir,
        func_name="main",
        return_shape=_ret_shape
        or ([BATCH_SIZE, SEQ_LEN, 262144] if not embedding_mode else [BATCH_SIZE, 768]),
        stem="wrapper_x86",
        num_output_values=x86_num_output_values,
    )
    print(f"==> Generated wrapper: {wrapper_cpp}", flush=True)

    exe = executor.compile_with_wrapper(
        linalg_path=LINALG_FILE,
        wrapper_cpp=wrapper_cpp,
        stem="gemma_x86",
    )
    print(f"==> Compiled: {exe}", flush=True)

    if compile_only:
        print("Compile-only mode. Done.")
        return

    # ── Run ────────────────────────────────────────────────────────────────────
    print("==> Running on x86...", flush=True)
    output = executor.run()

    if x86_inject_io_print:
        scales_json = _out_dir / "hexkl_scales.json"
        scales_script = Path(__file__).with_name("compute_hexkl_scales.py")
        subprocess.run(
            [sys.executable, str(scales_script), str(_run_log), str(scales_json)],
            check=True,
        )
        if not scales_json.is_file():
            raise AssertionError(f"HexKL scales JSON was not generated: {scales_json}")
        print(f"Generated HexKL scales JSON: {scales_json}", flush=True)

    # ── Decode ────────────────────────────────────────────────────────────────
    output_raw = _out_dir / "output.raw"
    if embedding_mode:
        import numpy as np

        embeddings = np.fromfile(str(output_raw), dtype=np.float32)
        embeddings = embeddings.reshape([BATCH_SIZE, 768])
        print(f"Output Embedding Shape: {embeddings.shape}", flush=True)

        valid = prompts[: embeddings.shape[0]]
        for i, p in enumerate(valid):
            print(f'\nPrompt [{i}]: "{p}"')
            print(f"Embedding Sample (first 5): {embeddings[i, :5]}")

        if len(valid) >= 2:
            print("\n--- Semantic Similarity Check ---")
            for i in range(len(valid)):
                for j in range(i + 1, len(valid)):
                    e1, e2 = embeddings[i], embeddings[j]
                    n1, n2 = np.linalg.norm(e1), np.linalg.norm(e2)
                    if n1 > 0 and n2 > 0:
                        sim = float(np.dot(e1, e2) / (n1 * n2))
                        print(
                            f'Cosine similarity "{valid[i]}" / "{valid[j]}": {sim:.4f}'
                        )

        print("PASSED")
        return

    import numpy as np

    logits = np.fromfile(str(output_raw), dtype=np.float32)
    _n_vocab = _ret_shape[2] if (_ret_shape and len(_ret_shape) == 3) else 262144
    expected_logits = BATCH_SIZE * SEQ_LEN * _n_vocab
    if logits.size != expected_logits:
        print(f"WARN: expected {expected_logits} logit floats, got {logits.size}")
    else:
        logits = logits.reshape([BATCH_SIZE, SEQ_LEN, _n_vocab])
        last = logits[0, -1, :]
        nxt = int(last.argmax())
        print(f"Logits shape: {logits.shape}, max: {last.max():.4f}")
        print(f"Next predicted token id: {nxt}")
        if not _has_manifest:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(str(TOKENIZER_DIR))
            token = tok.decode([nxt])
            print(f"Next predicted token: {token!r}  (id={nxt})")

    print("PASSED")


# ──────────────────────────────────────────────────────────────────────────────
# Autoregressive (token-by-token) test
# ──────────────────────────────────────────────────────────────────────────────


def _update_input_raws(out_dir: Path, inputs: list, token_ids: list) -> None:
    """Overwrite the last two .raw files (input_ids, attention_mask) in out_dir."""
    seq = token_ids[-SEQ_LEN:]
    pad_len = SEQ_LEN - len(seq)
    padded_ids = [0] * pad_len + seq
    mask = [0] * pad_len + [1] * len(seq)

    ids_tensor = (
        torch.tensor([padded_ids], dtype=torch.int32)
        .expand(BATCH_SIZE, -1)
        .contiguous()
    )
    msk_tensor = (
        torch.tensor([mask], dtype=torch.int32).expand(BATCH_SIZE, -1).contiguous()
    )

    # The last two inputs are always ids and mask (appended in _build_inputs).
    last_two_idx = [len(inputs) - 2, len(inputs) - 1]
    for idx, tensor in zip(last_two_idx, [ids_tensor, msk_tensor]):
        raw_path = out_dir / f"input_{idx}.raw"
        tensor.numpy().tofile(str(raw_path))


def test_gemma_x86_autoregressive(
    compile_only,
    base_dir_for_artifacts,
    inputs_dir,
    linalg_file,
    weights_file,
    metadata_file,
    tokenizer_dir,
    x86_out_dir,
    x86_ir_dump_dir,
    x86_run_log,
    x86_inject_io_print,
    x86_io_print_num_values,
    max_new_tokens,
    x86_num_output_values,
):
    """
    Autoregressive text generation on x86.

    Compiles once, then loops: each iteration overwrites the input_ids and
    attention_mask .raw files, re-runs the binary, picks argmax of the last
    logit position, appends it to the context, and stops at EOS or
    max_new_tokens.
    """
    import numpy as np

    global LINALG_FILE, WEIGHTS_FILE, METADATA_FILE, TOKENIZER_DIR, SEQ_LEN, BATCH_SIZE

    # ── Resolve paths (mirrors test_gemma_x86) ────────────────────────────────
    if linalg_file is not None:
        LINALG_FILE = Path(linalg_file)
        _infer_seq_shape(LINALG_FILE)
        _linalg_dir = LINALG_FILE.parent
        _sf_candidates = list(_linalg_dir.glob("*.safetensors"))
        WEIGHTS_FILE = (
            _sf_candidates[0] if _sf_candidates else _linalg_dir / WEIGHTS_FILE.name
        )
        _meta_candidates = list(_linalg_dir.glob("*.weights_metadata.json"))
        METADATA_FILE = (
            _meta_candidates[0]
            if _meta_candidates
            else _linalg_dir / METADATA_FILE.name
        )
        _tok_dir = _linalg_dir / "fast_model_dir"
        if _tok_dir.is_dir():
            TOKENIZER_DIR = _tok_dir
    if weights_file:
        WEIGHTS_FILE = Path(weights_file)
    if metadata_file:
        METADATA_FILE = Path(metadata_file)
    if tokenizer_dir:
        TOKENIZER_DIR = Path(tokenizer_dir)

    _out_dir = Path(
        x86_out_dir
        or os.environ.get("X86_OUT_DIR", "")
        or base_dir_for_artifacts
        or tempfile.mkdtemp(prefix="gemma_x86_ar_")
    )
    _out_dir.mkdir(parents=True, exist_ok=True)

    _ir_dump_dir = None
    _ir_env = x86_ir_dump_dir or os.environ.get("X86_IR_DUMP_DIR", "")
    if _ir_env:
        _ir_dump_dir = Path(_ir_env)

    _run_log_path = Path(
        x86_run_log or os.environ.get("X86_RUN_LOG", "") or _out_dir / "run.log"
    )
    _max_new_tokens = int(max_new_tokens or os.environ.get("MAX_NEW_TOKENS", "50"))

    _ret_shape = _infer_return_shape(LINALG_FILE)
    _n_vocab = _ret_shape[2] if (_ret_shape and len(_ret_shape) == 3) else 262144

    # ── Tokenize prompt ────────────────────────────────────────────────────────
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(TOKENIZER_DIR))
    prompt = "<|turn>user\n" "What is the capital of France?<turn|>\n" "<|turn>model\n"
    token_ids = list(tokenizer.encode(prompt))
    print(f"==> Prompt token count: {len(token_ids)}", flush=True)

    # ── Build initial inputs and write .raw files ──────────────────────────────
    inputs = _build_inputs(token_ids)
    print(f"  {len(inputs)} inputs loaded", flush=True)

    # ── Compile once ──────────────────────────────────────────────────────────
    executor = X86Executor(
        out_dir=_out_dir,
        ir_dump_dir=_ir_dump_dir,
        run_log=_run_log_path,
        inject_io_print=x86_inject_io_print,
        io_print_num_values=x86_io_print_num_values,
    )

    wrapper_cpp = _generate_x86_wrapper(
        inputs=inputs,
        out_dir=_out_dir,
        func_name="main",
        return_shape=_ret_shape or [BATCH_SIZE, SEQ_LEN, _n_vocab],
        stem="wrapper_x86_ar",
        num_output_values=x86_num_output_values,
    )
    print(f"==> Generated wrapper: {wrapper_cpp}", flush=True)

    exe = executor.compile_with_wrapper(
        linalg_path=LINALG_FILE,
        wrapper_cpp=wrapper_cpp,
        stem="gemma_x86_ar",
    )
    print(f"==> Compiled: {exe}", flush=True)

    if compile_only:
        print("Compile-only mode. Done.")
        return

    # ── Autoregressive generation loop ────────────────────────────────────────
    eos_token_id = tokenizer.eos_token_id
    generated_ids = []
    output_raw = _out_dir / "output.raw"

    print(
        f"==> Starting autoregressive generation (max_new_tokens={_max_new_tokens}, "
        f"eos={eos_token_id})",
        flush=True,
    )

    for step in range(_max_new_tokens):
        # Overwrite input_ids and attention_mask .raw files for this step
        _update_input_raws(_out_dir, inputs, token_ids)

        print(
            f"==> Step {step + 1}/{_max_new_tokens}  ctx_len={len(token_ids)}",
            flush=True,
        )
        executor.run(exe)

        logits = np.fromfile(str(output_raw), dtype=np.float32)
        expected = BATCH_SIZE * SEQ_LEN * _n_vocab
        if logits.size != expected:
            raise RuntimeError(
                f"Step {step}: unexpected logit count {logits.size}, expected {expected}"
            )
        logits = logits.reshape([BATCH_SIZE, SEQ_LEN, _n_vocab])
        last = logits[0, -1, :]
        next_id = int(last.argmax())
        next_token = tokenizer.decode([next_id])
        print(f"    next token id={next_id}  text={next_token!r}", flush=True)

        generated_ids.append(next_id)
        token_ids.append(next_id)

        if eos_token_id is not None and next_id == eos_token_id:
            print("==> EOS reached.", flush=True)
            break

    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    print(f"\n==> Generated text:\n{generated_text}\n", flush=True)
    print("PASSED")
