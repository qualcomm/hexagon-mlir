#!/usr/bin/env python3
"""
Single entry point for building and running a GemmaV4 model on Hexagon.

Given a ``--gemma-root`` this script derives model dependencies, wires up
compile/exec arguments via a shared options file, then:

    1. compiles the linalg .mlir into a kernel .o   (compile_xmb.py)
    2. captures device logcat and runs the kernel via pytest
       (test_gemma_from_obj.py --from-obj)

Typical use when the device is already configured::

    ./run_gemma.py --gemma-root /path/to/gemma/model/deps

All other args have a usable default that can be edited for debug.
Run ``./run_gemma.py --help`` for the list.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
import resource
import subprocess
import sys
import textwrap
from pathlib import Path

from gemma_options import GemmaOptions
from record_perf import record_run
from sweep import resolve_sweep_args, run_parameter_sweep

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR.parent))


class _GemmaHelpFormatter(argparse.RawDescriptionHelpFormatter):
    """Preserve intentional option-help line breaks without losing wrapping."""

    def _split_lines(self, text, width):
        lines = []
        for line in text.splitlines():
            if not line:
                lines.append("")
                continue
            lines.extend(
                textwrap.wrap(
                    line,
                    width,
                    break_long_words=False,
                    break_on_hyphens=False,
                )
            )
        return lines


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="run_gemma.py",
        usage="%(prog)s --gemma-root GEMMA_ROOT [options]",
        description="Compile and run Gemma on Hexagon.",
        formatter_class=_GemmaHelpFormatter,
        epilog=(
            "Standard run:\n"
            "  run_gemma.py --gemma-root <path>\n"
            "\n"
            "--gemma-root is the only required argument for a standard run. "
            "It may also be set with GEMMA_ROOT."
        ),
    )

    GemmaOptions.add_setup_arguments(p)
    GemmaOptions.add_optimization_arguments(p)
    GemmaOptions.add_debug_arguments(p)
    GemmaOptions.add_execution_arguments(p)
    GemmaOptions.add_sweep_arguments(p)
    p.add_argument(
        "--prepack",
        "--prepack-weights",
        action="store_true",
        help=(
            "Select and pack immutable RHS weights with the compiler "
            "before compilation."
        ),
    )
    p.add_argument(
        "--prepack-dir",
        "--prepacked-dir",
        type=Path,
        help="Packed archive directory; defaults to the source weights directory.",
    )

    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = resolve_sweep_args(p, p.parse_args(raw_argv), raw_argv)

    # In --chop-debug mode the linalg is a synthetic stub derived from the .o's
    # .return_type sidecar, so --gemma-root/--linalg are not required.
    if (
        not args.chop_debug
        and args.gemma_root is None
        and (args.linalg is None or args.weights is None)
    ):
        p.error("--gemma-root is required (or pass --linalg/--weights/... explicitly)")

    if not args.skip_run and not args.device_pool:
        if not args.android_host:
            p.error(
                "--android-host is required "
                "(pass it directly or set the ANDROID_HOST environment variable)"
            )
        if not args.android_serial:
            p.error(
                "--android-serial is required "
                "(pass it directly or set the ANDROID_SERIAL environment variable)"
            )
    return args


def resolve_paths(args: argparse.Namespace) -> argparse.Namespace:
    """Fill in every path default relative to --gemma-root."""
    root = args.gemma_root

    if args.out_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.out_dir = Path("/tmp") / f"gemma_{timestamp}"

    if root is not None:
        args.linalg = args.linalg or root / "gemma.linalg"
        args.weights = args.weights or root / "weights.safetensors"
        args.metadata = args.metadata or root / "weights_metadata.json"
        args.tokenizer_dir = args.tokenizer_dir or root / "tokenizer"

    args.obj = args.obj or args.out_dir / "gemma_kernel.o"
    args.inputs_dir = args.inputs_dir or args.out_dir

    # --chop-debug synthesizes a stub linalg from the .o's sidecar (done in
    # run_on_device), and the stub run only needs the return signature, so the
    # weights/metadata/tokenizer paths are not required.
    required = ("linalg", "weights", "metadata", "tokenizer_dir")
    if args.chop_debug:
        required = ()
    missing = [n for n in required if getattr(args, n) is None]
    if missing:
        raise SystemExit(
            "Could not resolve: "
            + ", ".join(missing)
            + " (pass them explicitly or set --gemma-root)"
        )
    return args


def _apply_driver_overrides(options: GemmaOptions) -> GemmaOptions:
    """Apply fixed driver policy after command-line parsing."""
    # Keep driver-specific overrides here so they are visible before the
    # shared options are handed to compile_xmb.py and pytest.
    return options


def _weight_bindings(args) -> list[dict]:
    """Map @main argument indices to safetensors names.

    Prefer ``functions/forward.meta`` ``input_locations``: constants and runtime
    inputs are interleaved with the parameters, so argument index != weight
    ordinal. Fall back to the legacy ``kept_var_idx`` ordering without it.
    """
    forward_meta = args.linalg.parent / "functions" / "forward.meta"
    if forward_meta.is_file():
        locations = json.loads(forward_meta.read_text())["input_locations"]
        return [
            {
                "function_symbol": "main",
                "argument_index": index,
                "tensor_name": location["name"],
            }
            for index, location in enumerate(locations)
            if location["type_"] == "parameter"
        ]
    metadata = json.loads(args.metadata.read_text())
    names = metadata["names"]
    return [
        {
            "function_symbol": "main",
            "argument_index": index,
            "tensor_name": names[original],
        }
        for index, original in enumerate(metadata["kept_var_idx"])
        if 0 <= original < len(names)
    ]


def _prepare_packed_inputs(args, options):
    """Keep compiler selection and host byte packing in their existing owners."""
    from prepack_weights_wh import pack, prepare_inputs, sha256_file

    if not options.enable_hexkl or options.hexkl_mode != "micro":
        raise ValueError("--prepack requires --enable-hexkl and HexKL Micro")
    if args.chop_debug or args.no_inputs:
        raise ValueError("--prepack requires a full model and real weight inputs")
    work = args.out_dir / "prepacked"
    work.mkdir(parents=True, exist_ok=True)
    # Gemma export metadata supplies identities; selection stays in the compiler.
    weights = _weight_bindings(args)
    bindings = work / "bindings.json"
    bindings.write_text(
        json.dumps({"format": "hexkl_weight_bindings_v1", "weights": weights}, indent=2)
        + "\n"
    )
    plan, prepared = work / "wh_mapping.json", work / "prepared.mlir"
    directory = args.prepack_dir or args.weights.parent
    archive = directory / f"{args.weights.stem}_wh.safetensors"
    optimizer = os.environ.get("HEXKL_OPT")
    if not optimizer:
        from triton._C import libtriton

        binary = (
            Path(libtriton.__file__).resolve().parent
            / "third_party/qcom_hexagon_backend/bin/linalg-hexagon-opt"
        )
        optimizer = str(binary) if binary.is_file() else "linalg-hexagon-opt"
    prepare_inputs(
        args.linalg, bindings, plan, optimizer=optimizer, prepared_ir=prepared
    )
    report = pack(args.weights, archive, archive.with_suffix(".json"), plan)
    signature = {
        "prepared_ir_sha256": sha256_file(prepared),
        "plan_sha256": sha256_file(plan),
        "source_weights_sha256": report["source_sha256"],
        "packed_weights_sha256": report["output_sha256"],
        "compiler_options": options.compiler_options(),
        "llvm_args": options.effective_hexagon_llvm_args(),
    }
    if args.skip_compile:
        stamp = args.obj.with_suffix(".prepacked.json")
        expected = dict(signature, object_sha256=sha256_file(args.obj))
        if not stamp.is_file() or json.loads(stamp.read_text()) != expected:
            raise ValueError("Packed build changed; rerun without --skip-compile")
    args.linalg, args.weights = prepared, archive
    args.packed_plan = plan
    print(f"=== Using compiler-selected packed weights: {archive} ===", flush=True)
    return signature


def run_compile(
    args: argparse.Namespace,
    gemma_options_path: Path,
    gemma_options: GemmaOptions,
) -> None:
    print(f"=== Compiling {args.linalg} -> {args.obj} ===", flush=True)
    env = os.environ.copy()
    env["GEMMA_OUT_DIR"] = str(args.out_dir)
    env["GEMMA_OBJ_PATH"] = str(args.obj)
    env["CHOP_AFTER_CALL"] = args.chop_after_call
    env["CHOP_OCCURRENCE"] = str(args.chop_occurrence)
    env["MLIR_ENABLE_DUMP"] = "1" if args.dump_ir else "0"
    # Keep LLVM backend flags in the compile artifact's options and child env.
    # This makes cache keys and reruns reproducible.
    env["HEXAGON_LLVM_ARGS"] = gemma_options.effective_hexagon_llvm_args()

    subprocess.run(
        [
            sys.executable,
            str(SCRIPT_DIR / "compile_xmb.py"),
            "--linalg",
            str(args.linalg),
            "--gemma-options",
            str(gemma_options_path),
        ],
        env=env,
        check=True,
    )


def _read_sidecar(obj: Path, suffix: str) -> str | None:
    """Read a ``<obj-stem>.<suffix>`` sidecar written at compile time."""
    sidecar = obj.with_suffix("." + suffix)
    if sidecar.is_file():
        return sidecar.read_text().strip()
    return None


def _chop_debug_linalg(obj: Path) -> Path:
    """Return a stub linalg for debugging a chopped .o.

    The stub exposes just ``@main`` returning the chop target's return type,
    which is all test_gemma_from_obj.py needs for the return signature. The
    return type is read from the ``.return_type`` sidecar written by
    compile_xmb.py; if absent, an existing ``.linalg_stub.mlir`` is reused.
    """
    stub = obj.with_suffix(".linalg_stub.mlir")
    ret_type = _read_sidecar(obj, "return_type")
    if ret_type:
        stub.write_text(
            f"func.func public @main() -> {ret_type} {{\n"
            f"  %0 = tensor.empty() : {ret_type}\n"
            f"  return %0 : {ret_type}\n"
            f"}}\n"
        )
        print(f"--- Auto-generated chop stub: {ret_type} -> {stub} ---", flush=True)
        return stub
    if stub.is_file():
        print(f"--- Using chop stub linalg: {stub} ---", flush=True)
        return stub
    raise SystemExit(
        f"--chop-debug: no .return_type sidecar next to {obj} and no existing "
        f"{stub}; recompile with --chop-after-call or pass --linalg explicitly."
    )


def _adb_base(args: argparse.Namespace) -> list[str]:
    return ["adb", "-H", args.android_host, "-s", args.android_serial]


def _device_setup(args: argparse.Namespace) -> None:
    """Disable the FastRPC watchdog and enable Hexagon logcat (all levels)."""
    print("--- Device setup ---", flush=True)
    subprocess.run(
        _adb_base(args)
        + ["shell", "setprop", "vendor.fastrpc.process.rpctimeout", "0"],
        check=True,
    )
    # farf goes in /data/local/tmp (vendor partition is read-only after reboot).
    subprocess.run(
        _adb_base(args)
        + [
            "shell",
            "mkdir -p /data/local/tmp && echo 0x1f > "
            "/data/local/tmp/run_main_on_hexagon.farf",
        ],
        check=False,
    )


def _start_logcat_capture(args: argparse.Namespace, logcat_file: Path):
    """Capture logcat continuously without draining the device ring buffer."""
    logcat_file.parent.mkdir(parents=True, exist_ok=True)
    adb = _adb_base(args)
    subprocess.run(
        adb + ["logcat", "-c"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )

    output = logcat_file.open("wb")
    try:
        process = subprocess.Popen(
            adb + ["logcat"], stdout=output, stderr=subprocess.DEVNULL
        )
    except OSError as error:
        output.close()
        print(f"[logcat] unable to start live capture: {error}", flush=True)
        return None
    return process, output


def _stop_logcat_capture(capture) -> None:
    if capture is None:
        return
    process, output = capture
    try:
        if process.poll() is None:
            process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
    finally:
        output.close()
        Path(output.name).touch()


def run_on_device(
    args: argparse.Namespace,
    gemma_options_path: Path,
    gemma_options: GemmaOptions,
) -> None:
    print(f"=== Running {args.obj} on device ===", flush=True)

    # ---- chop-debug: synthesize a stub linalg from the .o's sidecar --------
    if args.chop_debug and args.linalg is None:
        args.linalg = _chop_debug_linalg(args.obj)

    # ---- env consumed by test_gemma_from_obj.py ----------------------------
    env = os.environ.copy()
    env["ANDROID_HOST"] = args.android_host  # validated non-empty in parse_args
    env["ANDROID_SERIAL"] = args.android_serial
    env["GEMMA_OBJ"] = str(args.obj)
    env["GEMMA_LINALG"] = str(args.linalg)
    env["GEMMA_PROMPTS"] = args.prompts
    env["GEMMA_NO_INPUTS"] = "1" if args.no_inputs else "0"
    env["HEXAGON_RIBBON_STACK_SIZE"] = str(gemma_options.ribbon_stack_bytes)
    # These are absent in --chop-debug mode (the stub run needs no real data).
    if getattr(args, "packed_plan", None) is not None:
        env["GEMMA_PACKED_PLAN"] = str(args.packed_plan)
    if args.weights is not None:
        env["GEMMA_WEIGHTS"] = str(args.weights)
    if args.metadata is not None:
        env["GEMMA_METADATA"] = str(args.metadata)
    if args.tokenizer_dir is not None:
        env["TOKENIZER_DIR"] = str(args.tokenizer_dir)
    # Use the active python's bundled libstdc++ (often newer than system).
    _py_lib = Path(sys.executable).resolve().parent.parent / "lib"
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        [str(_py_lib)]
        + ([env["LD_LIBRARY_PATH"]] if env.get("LD_LIBRARY_PATH") else [])
    )

    if args.use_existing_device_dir:
        listing = subprocess.run(
            _adb_base(args) + ["shell", "ls -d /data/local/tmp/main-* 2>/dev/null"],
            capture_output=True,
            text=True,
            check=False,
        )
        existing = sorted(
            line.strip() for line in listing.stdout.splitlines() if line.strip()
        )
        if existing:
            env["GEMMA_EXISTING_DEVICE_DIR"] = existing[-1].split("/")[-1]
            print(f"--- Reusing existing device dir: {existing[-1]} ---", flush=True)
        else:
            print(
                "--- --use-existing-device-dir: no main-* dir on device; "
                "pushing fresh ---",
                flush=True,
            )

    # Clear stale device artifacts before pushing model inputs, unless the
    # inputs of an earlier run are being reused.
    if "GEMMA_EXISTING_DEVICE_DIR" not in env:
        print("--- Cleaning /data/local/tmp on device ---", flush=True)
        subprocess.run(
            _adb_base(args) + ["shell", "rm -rf /data/local/tmp/*"], check=True
        )

    # ---- process stack + device setup ---------------------------------------
    resource.setrlimit(
        resource.RLIMIT_STACK,
        (gemma_options.ribbon_stack_bytes, resource.RLIM_INFINITY),
    )
    _device_setup(args)
    # ---- build pytest args (mirrors the old run_from_obj.sh flags) ---------
    pytest_args = [
        "--from-obj",
        "--linalg",
        str(args.linalg),
        "--output-dir",
        str(args.out_dir),
        "--gemma-options",
        str(gemma_options_path),
    ]
    # Optional data paths — omitted in --chop-debug mode (stub run needs none).
    if args.metadata is not None:
        pytest_args += ["--metadata", str(args.metadata)]
    if args.weights is not None:
        pytest_args += ["--weights", str(args.weights)]
    if args.tokenizer_dir is not None:
        pytest_args += ["--tokenizer-dir", str(args.tokenizer_dir)]
    if not args.no_inputs:
        pytest_args += ["--inputs-dir", str(args.inputs_dir)]

    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "-sv",
        "--rootdir",
        str(SCRIPT_DIR),
        "-p",
        "no:cacheprovider",
        str(SCRIPT_DIR / "test_gemma_from_obj.py"),
        *pytest_args,
    ]

    print("--- Running test_gemma_from_obj.py (--from-obj) ---", flush=True)
    logcat_capture = _start_logcat_capture(args, args.out_dir / "logcat.txt")
    try:
        subprocess.run(cmd, env=env, check=True)
    finally:
        _stop_logcat_capture(logcat_capture)


def main(argv=None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(raw_argv)
    args = resolve_paths(args)
    if args.sweep_json is not None:
        return run_parameter_sweep(args, raw_argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    gemma_options = _apply_driver_overrides(GemmaOptions.from_args(args))
    if args.prepack_dir is not None and not args.prepack:
        raise ValueError("--prepack-dir requires --prepack")
    signature = _prepare_packed_inputs(args, gemma_options) if args.prepack else None
    if args.skip_compile and not args.prepack:
        stamp = args.obj.with_suffix(".prepacked.json")
        if stamp.is_file():
            from prepack_weights_wh import sha256_file

            if json.loads(stamp.read_text())["object_sha256"] == sha256_file(args.obj):
                raise ValueError(
                    "This object requires --prepack for its packed input contract"
                )
    gemma_options_path = args.out_dir / "gemma_options.json"
    gemma_options.write(gemma_options_path)

    if not args.skip_compile:
        run_compile(args, gemma_options_path, gemma_options)
        if signature is not None:
            from prepack_weights_wh import sha256_file

            args.obj.with_suffix(".prepacked.json").write_text(
                json.dumps(
                    dict(signature, object_sha256=sha256_file(args.obj)), indent=2
                )
                + "\n"
            )
    else:
        print(f"=== Skipping compile, reusing {args.obj} ===", flush=True)

    if not args.skip_run:
        try:
            run_on_device(args, gemma_options_path, gemma_options)
        finally:
            # Recorded even when the run fails: the logcat from a multi-hour
            # run is worth keeping regardless of how it ended. An exception
            # raised here would replace whatever ended the run -- including a
            # SystemExit from the executor -- so recording failures are caught
            # and reported instead of propagating out of the finally block.
            if args.record_perf or args.record_perf_dir is not None:
                try:
                    record_run(
                        out_dir=args.out_dir,
                        csv_dir=args.record_perf_dir,
                        options=gemma_options,
                        repo=SCRIPT_DIR.parent.parent,
                        gemma_root=args.gemma_root,
                        linalg=args.linalg,
                        obj=args.obj,
                        prompts=args.prompts,
                        comment=args.record_perf_comment,
                    )
                except Exception as exc:
                    print(
                        f"[record-perf] recording failed: "
                        f"{type(exc).__name__}: {exc}",
                        flush=True,
                    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
