import os
import pytest


def pytest_addoption(parser):
    parser.addoption("--file_name", action="store", help="Save linalg IR to the file")
    parser.addoption(
        "--compile-only", action="store_true", help="Exit after compile step"
    )
    parser.addoption("--builder", action="store", help="Enter the builder running")
    parser.addoption(
        "--output-dir",
        type=str,
        help="Specify the output directory for the build artifacts subdirectory",
    )
    parser.addoption(
        "--enablelwp", action="store_true", help="Enable lightweight profiling"
    )
    parser.addoption(
        "--from-llvm",
        action="store_true",
        default=False,
        help="Start from a pre-lowered LLVM IR file instead of linalg MLIR",
    )
    parser.addoption(
        "--llvm-opt-level",
        type=int,
        default=3,
        help="LLVM optimization level for --from-llvm path (0-3, default 3)",
    )
    parser.addoption(
        "--stage",
        type=str,
        default=None,
        choices=["linalg2llvm", "llvm2obj", "llvm2so", "linalg2so"],
        help="Run a single compile stage on the single-layer module "
        "(linalg2llvm | llvm2obj | llvm2so | linalg2so), compile-only, with timing",
    )
    parser.addoption(
        "--from-obj",
        action="store_true",
        default=False,
        help="Start from a pre-compiled .o file; do obj->so link and optionally execute",
    )
    parser.addoption(
        "--from-so",
        action="store_true",
        default=False,
        help="Execute a .so already staged on device (skip all adb push). "
        "Set GEMMA_DEVICE_DIR to the on-device path and GEMMA_LOCAL_DIR to the "
        "local run directory where input .raw files and the .so live.",
    )
    parser.addoption(
        "--inputs-dir",
        type=str,
        default=None,
        help="Directory containing pre-generated _mlir_ciface_main_t{i}.raw files "
        "and manifest.json (from generate_inputs.py). When set, skips tokenizer "
        "and weight loading in --from-obj mode.",
    )
    parser.addoption(
        "--linalg", type=str, default=None, help="Path to the linalg .mlir file."
    )
    parser.addoption(
        "--weights",
        type=str,
        default=None,
        help="Path to the .safetensors weights file.",
    )
    parser.addoption(
        "--metadata",
        type=str,
        default=None,
        help="Path to the .weights_metadata.json file.",
    )
    parser.addoption(
        "--tokenizer-dir",
        type=str,
        default=None,
        help="Path to the tokenizer directory (fast_model_dir).",
    )
    parser.addoption(
        "--gemma-options",
        type=str,
        default=None,
        help="JSON file containing top-level Gemma options.",
    )

    # ── x86 executor options ──────────────────────────────────────────────────
    parser.addoption(
        "--x86-out-dir",
        type=str,
        default=None,
        help="Output directory for x86 build artifacts.",
    )
    parser.addoption(
        "--x86-ir-dump-dir",
        type=str,
        default=None,
        help="Directory to write per-stage IR dumps (x86 lowering).",
    )
    parser.addoption(
        "--x86-run-log", type=str, default=None, help="Path for the x86 execution log."
    )
    parser.addoption(
        "--inject-io-print",
        action="store_true",
        default=False,
        help="Inject --print-func-io pass during x86 lowering.",
    )
    parser.addoption(
        "--inject-io-print-num-values",
        type=int,
        default=10,
        help="Number of values to print at start/end of each memref (default 10).",
    )
    parser.addoption(
        "--max-new-tokens",
        type=int,
        default=50,
        help="Maximum number of new tokens to generate in autoregressive mode (default 50).",
    )
    parser.addoption(
        "--x86-num-output-values",
        type=int,
        default=8,
        help="Number of output values to print after execution (default 8).",
    )


@pytest.fixture
def file_name(request):
    return request.config.getoption("--file_name")


@pytest.fixture
def compile_only(request):
    return request.config.getoption("--compile-only")


@pytest.fixture
def builder(request):
    return request.config.getoption("--builder")


@pytest.fixture
def base_dir_for_artifacts(request):
    return request.config.getoption("--output-dir")


@pytest.fixture
def enablelwp(request):
    return request.config.getoption("--enablelwp")


@pytest.fixture
def from_llvm(request):
    return request.config.getoption("--from-llvm")


@pytest.fixture
def llvm_opt_level(request):
    return request.config.getoption("--llvm-opt-level")


@pytest.fixture
def stage(request):
    return request.config.getoption("--stage")


@pytest.fixture
def from_obj(request):
    return request.config.getoption("--from-obj")


@pytest.fixture
def from_so(request):
    return request.config.getoption("--from-so")


@pytest.fixture
def inputs_dir(request):
    return request.config.getoption("--inputs-dir")


@pytest.fixture
def linalg_file(request):
    return request.config.getoption("--linalg")


@pytest.fixture
def weights_file(request):
    v = request.config.getoption("--weights")
    if v is None:
        v = os.environ.get("GEMMA_WEIGHTS")
    return v


@pytest.fixture
def metadata_file(request):
    v = request.config.getoption("--metadata")
    if v is None:
        v = os.environ.get("GEMMA_METADATA")
    return v


@pytest.fixture
def tokenizer_dir(request):
    v = request.config.getoption("--tokenizer-dir")
    if v is None:
        v = os.environ.get("TOKENIZER_DIR")
    return v


@pytest.fixture
def gemma_options_file(request):
    return request.config.getoption("--gemma-options")


def _opt_or_env(request, option: str, env: str):
    v = request.config.getoption(option)
    return os.environ.get(env) if v is None else v


# ── x86 executor fixtures ─────────────────────────────────────────────────────


@pytest.fixture
def x86_out_dir(request):
    return _opt_or_env(request, "--x86-out-dir", "X86_OUT_DIR")


@pytest.fixture
def x86_ir_dump_dir(request):
    return _opt_or_env(request, "--x86-ir-dump-dir", "X86_IR_DUMP_DIR")


@pytest.fixture
def x86_run_log(request):
    return _opt_or_env(request, "--x86-run-log", "X86_RUN_LOG")


@pytest.fixture
def x86_inject_io_print(request):
    return request.config.getoption("--inject-io-print")


@pytest.fixture
def x86_io_print_num_values(request):
    return request.config.getoption("--inject-io-print-num-values")


@pytest.fixture
def x86_num_output_values(request):
    return request.config.getoption("--x86-num-output-values")


@pytest.fixture
def max_new_tokens(request):
    return request.config.getoption("--max-new-tokens")
