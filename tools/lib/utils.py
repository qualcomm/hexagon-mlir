# ===- utils.py -------------------------------------------------------------===
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause.
# For more license information:
#   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
#
# ===------------------------------------------------------------------------===

import logging
import os
import re
from argparse import ArgumentParser, ArgumentTypeError, Namespace
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any, NamedTuple

from .result import Err, Ok, Result, safe

log = logging.getLogger(__name__)

# ===------------------------------------------------------------------------===
# GLOBALS
# ===------------------------------------------------------------------------===

RE_EXCEPTION_LINE = re.compile(r"^\s+Exception:\s*(?P<name>.+)$")
RE_MESSAGE_LINE = re.compile(r"^\s+Message:\s*(?P<message>.+)$")
RE_LOCATION_LINE = re.compile(r"^\s+Location:\s*(?P<location>.+)$")
RE_CONTEXT_LINE = re.compile(r"^\s+Context:\s*(?P<context>.+)$")
RE_ELAPSED_LINE = re.compile(r"^\s+Elapsed:\s*(?P<elapsed>.+)$")
RE_MLIR_MARKER = re.compile(
    r"^// -----// IR Dump After (?P<class>\S+) \((?P<flag>[^)]+)\) //----- //$"
)
RE_TRITON_KERNEL = re.compile(r"async_compile\.triton\('([A-Za-z_0-9]+)'")
RE_ATEN_OPS = re.compile(r"Original ATen: \[([^\]]*)\]")
RE_EXTERN_OP = re.compile(r"extern_kernels\.([a-z_0-9]+)")
RE_FALLBACK_OP = re.compile(r"torch\.ops\.aten\.([a-z_0-9]+\.[a-zA-Z_]+)\(")

# ===------------------------------------------------------------------------===
# EXCEPTIONS
# ===------------------------------------------------------------------------===


class LogError(Exception):
    pass


class CompareError(Exception):
    pass


@safe(exceptions=LogError)
def _construct_log_file(path: str | Path):
    return LogFile(path)


def _log_log_file_error(error: Exception) -> None:
    log.warning(error)
    log.debug(
        "Traceback:",
        exc_info=(type(error), error, error.__traceback__),
    )


# ===------------------------------------------------------------------------===
# LOG FILE DUMP
# ===------------------------------------------------------------------------===


class PassEntry(NamedTuple):
    class_name: str
    flag_name: str
    ir: str


class LogFileDump:
    """Lazy accessor for MLIR pass dumps embedded in a log file."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._entries: list[PassEntry] | None = None

    def _load(self) -> None:
        if self._entries is not None:
            return
        self._entries = []
        with self._path.open(mode="r") as f:
            for line in f:
                if m := RE_MLIR_MARKER.match(line.rstrip()):
                    ir_lines = [line]
                    for line in f:
                        if line.strip() == "":
                            break
                        ir_lines.append(line)
                    self._entries.append(
                        PassEntry(
                            class_name=m.group("class"),
                            flag_name=m.group("flag"),
                            ir="".join(ir_lines).strip(),
                        )
                    )

    @property
    def present(self) -> bool:
        """True if any MLIR dump is present in this log file."""
        self._load()
        return bool(self._entries)

    @property
    def passes(self) -> list[PassEntry]:
        """All pass entries found in the dump."""
        self._load()
        return list(self._entries)

    def find(self, pass_name: str, *, exact: bool = False) -> Result[str, str]:
        """Return the IR for the first pass matching by class or flag name."""
        self._load()
        needle = pass_name.lower()
        for entry in self._entries:
            if exact:
                if pass_name in (entry.class_name, entry.flag_name):
                    return Ok(entry.ir)
            else:
                if (
                    needle in entry.class_name.lower()
                    or needle in entry.flag_name.lower()
                ):
                    return Ok(entry.ir)
        return Err(f"Pass '{pass_name}' not found")


# ===------------------------------------------------------------------------===
# LOG FILE
# ===------------------------------------------------------------------------===


@dataclass
class LogFile:
    path: Path
    nodeid: str
    outcome: str
    exception: str | None
    message: str | None
    location: str | None
    context: str | None
    elapsed: float | None

    def __init__(self, path: str | Path) -> None:
        path = Path(path)
        try:
            with path.open(mode="r") as f:
                lines = f.readlines()
        except FileNotFoundError:
            raise LogError(f"File not found: {path}")

        if len(lines) < 2:
            raise LogError(f"Not a log file: {path}")

        try:
            outcome, nodeid = lines[1].strip().split(":", 1)
        except ValueError:
            raise LogError(f"Failed to parse outcome and node id: {path}")

        exception = None
        message = None
        location = None
        context = None
        elapsed = None
        # Scan the header block (lines between the two "===" separators).
        for line in lines[2:]:
            if line.startswith("="):
                break
            if m := RE_EXCEPTION_LINE.match(line):
                exception = m.group("name")
            elif m := RE_MESSAGE_LINE.match(line):
                message = m.group("message")
            elif m := RE_LOCATION_LINE.match(line):
                location = m.group("location")
            elif m := RE_CONTEXT_LINE.match(line):
                context = m.group("context")
            elif m := RE_ELAPSED_LINE.match(line):
                try:
                    elapsed = float(m.group("elapsed"))
                except ValueError:
                    pass

        self.exception = exception
        self.message = message
        self.location = location
        self.context = context
        self.elapsed = elapsed
        self.outcome = outcome.strip()
        self.nodeid = nodeid.strip()
        self.path = path

    @cached_property
    def test_file(self) -> str | None:
        return self.nodeid.split("::", 1)[0]

    @cached_property
    def test_id(self) -> str | None:
        return self.nodeid.split("::", 1)[1]

    @cached_property
    def dump(self) -> LogFileDump:
        return LogFileDump(self.path)

    @staticmethod
    def load(path: str | Path) -> Result["LogFile", str]:
        return _construct_log_file(path).inspect_err(_log_log_file_error).map_err(str)


# ===------------------------------------------------------------------------===
# KERNEL ANALYSIS
# ===------------------------------------------------------------------------===


@dataclass
class InductorTritonKernel:
    name: str
    launches: int
    ops: list[str]


@dataclass
class InductorKernelAnalysis:
    path: Path
    kernels: list[InductorTritonKernel]
    all_ops: list[str]
    extern_ops: list[tuple[str, int]]
    fallback_ops: list[tuple[str, int]]

    def __init__(self, path: Path) -> None:
        self.path = path
        lines = path.read_text(errors="replace").splitlines()
        kernels: dict[str, list[str]] = {}

        for i, line in enumerate(lines):
            m = RE_TRITON_KERNEL.search(line)
            if not m:
                continue
            name = m.group(1)
            ops = None
            for j in range(i, max(0, i - 200), -1):
                a = RE_ATEN_OPS.search(lines[j])
                if a:
                    ops = [o.strip() for o in a.group(1).split(",") if o.strip()]
                    break
            if name not in kernels:
                kernels[name] = ops or []

        all_ops: set[str] = set()
        self.kernels = []
        for name, ops in kernels.items():
            launches = sum(1 for line in lines if f"{name}.run(" in line)
            self.kernels.append(
                InductorTritonKernel(name=name, launches=launches, ops=ops)
            )
            all_ops.update(ops)
        self.all_ops = sorted(all_ops)

        text = "\n".join(lines)
        extern_counts: dict[str, int] = {}
        for m in RE_EXTERN_OP.finditer(text):
            extern_counts[m.group(1)] = extern_counts.get(m.group(1), 0) + 1
        self.extern_ops = sorted(extern_counts.items(), key=lambda x: -x[1])

        fallback_counts: dict[str, int] = {}
        for m in RE_FALLBACK_OP.finditer(text):
            fallback_counts[m.group(1)] = fallback_counts.get(m.group(1), 0) + 1
        self.fallback_ops = sorted(fallback_counts.items(), key=lambda x: -x[1])


# ===------------------------------------------------------------------------===
# UTILITY FUNCTIONS
# ===------------------------------------------------------------------------===


def int_range(lo: int, hi: int | None = None) -> Callable[[str], int]:
    def parse(value: str) -> int:
        n = int(value)
        if n < lo or (hi is not None and n > hi):
            bound = f"{lo}-{hi}" if hi is not None else f">= {lo}"
            raise ArgumentTypeError(f"must be {bound}, got {n}")
        return n

    return parse


def float_range(lo: float, hi: float | None = None) -> Callable[[str], float]:
    def parse(value: str) -> float:
        n = float(value)
        if n < lo or (hi is not None and n > hi):
            bound = f"{lo}-{hi}" if hi is not None else f">= {lo}"
            raise ArgumentTypeError(f"must be {bound}, got {n}")
        return n

    return parse


def key_value(value: str) -> tuple[str, str]:
    if "=" not in value:
        raise ArgumentTypeError(f"expected KEY=VALUE, got {value!r}")
    key, _, val = value.partition("=")
    if not key:
        raise ArgumentTypeError(f"key must not be empty, got {value!r}")
    return key, val


def mount_spec(value: str) -> tuple[Path, Path]:
    src, _, dst = value.partition(":")
    if not src:
        raise ArgumentTypeError(f"source path must not be empty, got {value!r}")
    return Path(src), Path(dst) if dst else Path(src)


def parse_args(cli: ArgumentParser, argv: list[str]) -> Namespace:
    if "--" in argv:
        idx = argv.index("--")
        argv, extra = argv[:idx], argv[idx + 1 :]
    else:
        extra = []
    args = cli.parse_args(argv)
    args.extra = extra
    return args


def parse_env(path: str | Path) -> dict[str, str]:
    if not (path := Path(path)).exists():
        return {}

    try:
        from dotenv import dotenv_values

        return dict(dotenv_values(path))
    except ImportError:
        pass

    result = {}

    def expand(value: str) -> str:
        def resolve(m: re.Match) -> str:
            name = m.group(1) or m.group(2)
            return result.get(name, os.environ.get(name, ""))

        return re.sub(r"\$\{([^}]+)\}|\$([A-Za-z_][A-Za-z0-9_]*)", resolve, value)

    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        line = line.removeprefix("export ")
        key, _, value = line.partition("=")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
            value = value[1:-1]
        result[key.strip()] = expand(value)
    return result


def get_arg_or_env(
    name: str,
    args: Namespace,
    dotenv: dict,
    default=None,
    *,
    allow_global: bool = True,
) -> Any | None:
    name = name.upper()
    if (value := getattr(args, name.lower())) is not None:
        log.debug(f"Variable {name} found in command-line: {value}")
        return value
    if (value := dotenv.get(name)) is not None:
        log.debug(f"Variable {name} found in env-file: {value}")
        return value
    if allow_global and (value := os.environ.get(name)) is not None:
        log.debug(f"Variable {name} found in global env: {value}")
        return value
    log.debug(f"Variable {name} not found, using default: {default}.")
    return default
