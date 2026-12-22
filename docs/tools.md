# Tools

A collection of Python scripts for running tests, analyzing benchmark traces, and inspecting compiler output.

## Table of Contents

- [Installation](#installation)
  - [Virtual Environment](#virtual-environment)
  - [Conda Environment](#conda-environment)
  - [Dependencies](#dependencies)
- [run](#run) — Run pytest inside a Docker container
- [tracetool](#tracetool) — Analyze and compare profile traces
  - [analyze](#analyze) — Summarize elapsed time and grid config for trace files
  - [status](#status) — Show pass/fail outcomes from test log files
  - [compare](#compare) — Compare elapsed times across two directories
  - [rename](#rename) — Strip profiling suffixes from trace file names
  - [ops](#ops) — Analyze Triton, extern, and eager-fallback operations in Inductor output
  - [dump](#dump) — Extract a specific compiler pass from a log file
  - [passdiff](#passdiff) — Diff a compiler pass between two log files

---

## Installation

### Virtual Environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### Conda Environment

```bash
conda create -n hexagon-tools python=3.12
conda activate hexagon-tools
pip install -e ".[dev]"
```

### Dependencies

Dependencies are declared in `pyproject.toml` and installed automatically by `pip install -e ".[dev]"`.

---

## run

Runs pytest test suites inside the Docker container, wiring up the necessary mounts, environment variables, and device mappings automatically.

**Usage:**

```
run [OPTIONS] [TESTSPEC ...]
```

Unless the paths are supplied on the command line, an environment file in the current
directory (or passed via `--env-file`) should provide at least:

```
PYTORCH=/path/to/pytorch
PYTORCH_BUILD_TOOLS=/path/to/pytorch_build_tools
```

**Options:**

| Flag | Description |
|---|---|
| `-n`, `--dry-run` | Print the docker command without executing it |
| `-d`, `--dump-mlir` | Set `MLIR_ENABLE_DUMP=1` to dump MLIR at each pass |
| `-f`, `--last-failed` | Rerun only previously failed tests (`--last-failed`) |
| `--exception-summary` | Print a grouped summary of exception types at the very end of the run, after the short test summary |
| `-v`, `--verbose` | Increase verbosity (`-vv` for INFO, `-vvv` for DEBUG) |
| `-l`, `--log-level` | Set `HEXAGON_MLIR_LOGS` inside the container (`debug`, `info`, `warning`, or `error`) |
| `-D`, `--debug-only` | Set `TRITON_LLVM_DEBUG_ONLY` to comma-separated debug targets |
| `-c`, `--cores` | Number of cores. Range: 1–16. Omit to let the container default apply |
| `-t`, `--threads` | Number of threads per core. Range: 1–5. Omit to let the container default apply |
| `-o`, `--output` | Output path passed as `PYTEST_OUTPUT` |
| `-P`, `--pytest-args` | Extra arguments forwarded to pytest |
| `-m`, `--pytest-marker` | Pytest marker expression (e.g. `block and f32`) |
| `-k`, `--pytest-expr` | Pytest expression (e.g. `layer_norm`) |
| `--skip-passed` | Deselect all tests that previously passed (uses pytest cache) |
| `--skip-failed` | Skip all tests that previously failed, showing the exception name in the skip message |
| `--skip-failed-with` EXCEPTIONS | Skip tests that previously failed with one of the given comma-separated exception names |
| `--skip-failed-except` EXCEPTIONS | Skip all previously failed tests except those with one of the given comma-separated exception names |
| `--skip-first` N | Skip the first N tests (>= 1) after `--skip-passed`/`--skip-failed` have been applied |
| `--stop-after` N | Stop the session after N tests have finished (>= 1) |
| `--maxfail` N | Stop after N test failures (>= 1) |
| `-e`, `--env` | Extra `KEY=VALUE` environment variables for the container (repeatable) |
| `--mount` | Extra volume mount, specified as `SRC` or `SRC:DST` (repeatable) |
| `-q`, `--device` | Device index to map (default: 0) |
| `-i`, `--image` | Docker image to use (overrides `--pyver`) |
| `--skip-checks` | Skip path existence checks (downgrade errors to warnings) |
| `--pytorch` | Path to PyTorch (overrides `PYTORCH` in env-file) |
| `--pytorch-build-tools` | Path to pytorch_build_tools directory (overrides `PYTORCH_BUILD_TOOLS` in env-file) |
| `-E`, `--env-file` | Path to a `.env` file (default: `.env` in current directory). Can be repeated to merge multiple files |
| `--pyver` | Python version for Docker image selection: `3.10`, `3.11`, `3.12` (default: `3.12`) |

Pytest-targeting options (`--last-failed`, `--exception-summary`, `--output`, `--pytest-marker`, `--pytest-expr`, `--maxfail`, `--skip-*`, `--stop-after`) emit a warning when provided without a testspec, since they have no effect when no tests are run.

**Examples:**

```bash
# Run all tests in a test file
run tests/test_layer_norm.py

# Run a specific test
run tests/test_layer_norm.py::test_layer_norm_f32

# Filter by pytest expression, dump MLIR, use 14 cores and 4 threads
run -k layer_norm -d -c 14 -t 4 tests/

# Dry run to inspect the generated docker command
run -n tests/test_layer_norm.py

# Run an arbitrary command inside the container (no testspec)
run -- python -c "import torch; print(torch.__version__)"

# Merge two env files
run -E .env -E .env.local tests/test_layer_norm.py
```

Later `--env-file` files override values from earlier files. `--env` values override
values from the environment files. `--mount SRC[:DST]` adds an additional Docker
volume; when `DST` is omitted, the source path is used as the destination. If no
testspec is supplied, `run -- COMMAND ...` executes an arbitrary command in the
container; with neither a testspec nor a command, the image's default command is
used. If both a testspec and arguments after `--` are supplied, the extra arguments
are ignored.

---

## tracetool

A collection of subcommands for working with benchmark trace files (`.json`),
test log files (`.log`), and PyTorch Inductor `output_code.py` artifacts.

**Usage:**

```
tracetool <subcommand> [OPTIONS] ...
```

Common flags available on all subcommands:

| Flag | Description |
|---|---|
| `-v`, `--verbose` | Increase verbosity (`-vv` for INFO, `-vvv` for DEBUG) |

---

### analyze

Reads one or more profile trace files and displays wall time, computation
time, grid configuration (cores × threads), and execution kind (`Triton` or
`Eager`).

**Usage:**

```
tracetool analyze [OPTIONS] PATHS...
```

**Options:**

| Flag | Description |
|---|---|
| `-r`, `--recursive` | Recursively search for `.json` files in subdirectories |
| `-s`, `--sort` | Sort files alphabetically before processing |
| `-F`, `--filter` REGEX | Keep only files whose name matches the regex; with `--kernels`, match kernel names. Repeatable; all patterns must match |
| `-f`, `--format` | Output format: `rich` (default), `table` (plain text), or `csv` |
| `--kernels` | Show per-kernel timings instead of one row per trace |
| `-Q`, `--query` QUERY | Apply a pandas query to the kernel timings DataFrame (only applies with `--kernels`) |
| `--export` | Export each trace's event or kernel DataFrame as a pickle in the current directory |

**Examples:**

```bash
# Analyze all traces in a directory
tracetool analyze out/flags_3/

# Analyze recursively and sort, output as CSV
tracetool analyze -r -s -f csv out/

# Filter to layer_norm traces only
tracetool analyze -F layer_norm out/flags_3/

# Analyze a single file
tracetool analyze out/flags_3/layer_norm_f32_14c_4t.json
```

With `--kernels`, the command prints per-kernel timing rows instead of one row per
trace. `-Q/--query` applies a pandas query to the kernel DataFrame (and therefore
only has an effect with `--kernels`); `-F/--filter` then matches kernel names in
this mode. `--export` writes each trace's event or kernel DataFrame as a pickle in
the current directory (`<trace>-events.pkl` or `<trace>-kernels.pkl`) instead of
displaying it. `-v` adds control time and overhead to trace output, or overhead to
kernel output. Times in the human-readable tables are milliseconds for trace rows
and microseconds for kernel rows; CSV values are in the trace's native microsecond
units.

**Table output:**

```
  File                              Wall[ms]  Kernels[ms]  Grid    Kind
 ───────────────────────────────────────────────────────────────────────
  layer_norm_f32_14c_4t            1.234     1.100        14C/4T  Eager
  rms_norm_f32_14c_4t              0.987     0.900        14C/4T  Triton
```

---

### status

Reads pytest `.log` files and displays the pass/fail/skip outcome of each test.

**Usage:**

```
tracetool status [OPTIONS] PATHS...
```

**Options:**

| Flag | Description |
|---|---|
| `-r`, `--recursive` | Recursively search for `.log` files in subdirectories |
| `-F`, `--filter` REGEX | Keep only tests whose name matches the regex. Repeatable; all patterns must match |
| `-O`, `--outcome` | Filter by outcome: `passed`, `failed`, or `skipped` (case-insensitive) |
| `-s`, `--sort` | Sort tests alphabetically before displaying |
| `-f`, `--format` | Output format: `rich` (default), `table` (plain text), `csv`, or `short` |
| `-c`, `--columns` | Comma-separated list of columns to show (default: `outcome,nodeid,error`). Available: `outcome`, `nodeid`, `elapsed`, `testfile`, `error`, `message`, `logfile`, `location`, `context`, `passes` |
| `--edit` | Open the collected log files in `$EDITOR`. Fails if `$EDITOR` is not set |

**Examples:**

```bash
# Show status of all tests in a directory
tracetool status out/flags_3/

# Show only failed tests
tracetool status -O failed out/flags_3/

# Show failed tests with error location and source context
tracetool status -O failed -c outcome,nodeid,error,location,context out/flags_3/

# Show failed layer_norm tests with log file paths
tracetool status -F layer_norm -O failed -c outcome,nodeid,error,logfile out/flags_3/

# Show test file, node id and error only
tracetool status -c testfile,nodeid,error out/flags_3/

# Recursive search, CSV output
tracetool status -r -f csv out/

# Show a one-line summary
tracetool status -f short out/flags_3/
```

**Short format output (`-f short`):**

```
Total   :   120
Passed  :    98 ( 81.67%)
Skipped :    12 ( 10.00%)
Failed  :    10 (  8.33%)
```

**Table output (default columns):**

```
  OUTCOME   NODEID                                        ERROR
 ──────────────────────────────────────────────────────────────────────
  PASSED    test_layer_norm_f32_14c_4t                    -
  FAILED    test_block_layer_norm_f32_14c_4t[f16]         AssertionError
  SKIPPED   test_rms_norm_f32_14c_4t                      -
```

The `elapsed` column shows per-test wall time in seconds (e.g. `1.23s`); it is omitted from the default columns but can be added with `-c outcome,nodeid,elapsed,error`.

`nodeid` is the test name portion after the `::` separator; use `testfile,nodeid`
together to show the complete test location. `location` is formatted as
`filename:line`, and `context` contains the source context recorded in the log.
The `passes` column counts MLIR pass dumps found in the log. `--edit` opens the
collected logs with `$EDITOR` (read-only for editors that support the relevant
option) and does not display a table; it fails if `$EDITOR` is unset.

The `rich` format appends a summary caption below the table:

```
Total: 120 / Passed: 98 / Skipped: 12 / Failed: 10
```

---

### compare

Compares elapsed times of trace files across two directories and shows a per-file speedup. Speedup is computed as `lhs / rhs`, so values > 1 mean `rhs` is faster.

When only one directory is given, files are split automatically by their `_eager` / `_triton` suffix and compared against each other.

**Usage:**

```
tracetool compare [OPTIONS] LHS [RHS]
```

**Options:**

| Flag | Description |
|---|---|
| `-f`, `--format` | Output format: `rich` (default), `table` (plain text), or `csv` |
| `-F`, `--filter` REGEX | Keep only files whose name matches the regex. Repeatable; all patterns must match |
| `-m`, `--margin` FLOAT | Neutral band around `1.0`; speedup within `[1-m, 1+m]` is shown without color (default: `0.02`) |
| `-b`, `--both` | Only show files present in both sides |
| `--fail-on-slowdown` | Exit with a non-zero code if any slowdown is detected |

**Examples:**

```bash
# Compare two directories
tracetool compare out/flags_3/ out/flags_4/

# Compare eager vs triton within a single directory
tracetool compare out/flags_3/

# Show only files present in both, filter to rms_norm
tracetool compare -b -F rms_norm out/flags_3/ out/flags_4/

# Widen the neutral margin to 5%, export as CSV
tracetool compare -m 0.05 -f csv out/flags_3/ out/flags_4/
```

**Table output (two directories):**

```
  File                         flags_3    flags_4   Speedup
 ──────────────────────────────────────────────────────────
  layer_norm_f32_14c_4t        1.234ms    0.987ms    1.25x
  rms_norm_f32_14c_4t          0.876ms    0.901ms    0.97x
```

Speedup is colored green when > `1 + margin` and red when < `1 - margin`.
Files missing from one side are still shown unless `--both` is used; their speedup
is displayed as `-`. `--fail-on-slowdown` returns a non-zero status when any row is
missing a side or has a speedup below `1 - margin`.

**Table output (single directory, eager vs triton):**

```
  File                   Eager     Triton   Speedup
 ──────────────────────────────────────────────────
  layer_norm_f32_14c_4t  1.234ms   0.987ms   1.25x
```

---

### rename

Strips the profiling suffix matching `_eager:<device>_<timestamp>_0.json` from
trace filenames, and optionally moves log files into a `logs/` subdirectory. For
traces whose base name ends in `_triton`, it also reads the matching
`test_<trace-base-without-_triton>.log` file in the same directory. `C-Exec` event names ending in `kernel_<hash>` are changed to
`C-Exec_<KERNEL_NAME>`, using the kernel names recorded by `Executing kernel: ...`
log messages. Other trace types are not modified. A warning is emitted if the log
file is missing or contains no matching kernel messages.

**Usage:**

```
tracetool rename [OPTIONS] PATHS...
```

**Options:**

| Flag | Description |
|---|---|
| `-r`, `--recursive` | Recursively search for files in subdirectories |
| `-n`, `--dry-run` | Print what would be renamed without making changes |
| `-l`, `--logs` | Also move `.log` files into a `logs/` subdirectory |

**Examples:**

```bash
# Preview what would be renamed
tracetool rename -n out/flags_3/

# Rename all trace files in a directory
tracetool rename out/flags_3/

# Rename traces and move logs, recursively
tracetool rename -r -l out/
```

---

### ops

Analyzes PyTorch Inductor `output_code.py` files to identify Triton kernels and
the ATen operations associated with them, plus extern (ATen) kernels and eager
fallback operations. A directory is searched recursively for files below
`torch_compile_debug/**/output_code.py`.

**Usage:**

```
tracetool ops [OPTIONS] PATHS...
```

**Options:**

| Flag | Description |
|---|---|
| `-v`, `--verbose` | Increase verbosity; show each Triton kernel and its launch count instead of only the aggregate operation list |
| `-f`, `--format` | Output format: `rich` (default), `table` (plain text), or `short` |

Each path may be an individual `output_code.py` file or a directory. The `table`
and `rich` formats show results grouped by input path and file. The `short` format
prints the union of Triton, extern (ATen), and eager-fallback operation names
across all inputs. Operation counts are shown for extern and fallback operations.

**Examples:**

```bash
# Analyze all Inductor artifacts below a debug directory
tracetool ops torch_compile_debug/

# Inspect one generated output file in detail
tracetool ops -v -f table torch_compile_debug/.../output_code.py

# Print aggregate operation names
tracetool ops -f short torch_compile_debug/
```

---

### dump

Extracts the IR output of a specific compiler pass from a log file produced with `MLIR_ENABLE_DUMP=1`.

**Usage:**

```
tracetool dump [OPTIONS] PASS_NAME PATH
```

**Options:**

| Flag | Description |
|---|---|
| `-o`, `--output` FILE | Write the result to a file instead of stdout |
| `-e`, `--exact` | Match the pass name exactly (case-insensitive) instead of as a substring |

**Examples:**

```bash
# Dump the first pass containing "vectorize"
tracetool dump vectorize test.log

# Exact match and write to file
tracetool dump -e ConvertTritonToTritonGPU -o pass.mlir test.log
```

---

### passdiff

Diffs the output of a specific compiler pass between two log files, with ANSI color highlighting when writing to a terminal.

**Usage:**

```
tracetool passdiff [OPTIONS] PASS_NAME LHS RHS
```

**Options:**

| Flag | Description |
|---|---|
| `-e`, `--exact` | Match the pass name exactly (case-insensitive) instead of as a substring |

**Examples:**

```bash
# Diff the "vectorize" pass between two runs
tracetool passdiff vectorize before.log after.log

# Exact match, pipe to less for scrolling
tracetool passdiff -e ConvertTritonToTritonGPU before.log after.log | less -R
```
