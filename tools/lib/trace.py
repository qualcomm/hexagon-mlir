# ===- lib/trace.py ---------------------------------------------------------===
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause.
# For more license information:
#   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
#
# ===------------------------------------------------------------------------===

import json
import logging
import re
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

import pandas as pd

from .result import Result, safe

log = logging.getLogger(__name__)

# ===------------------------------------------------------------------------===
# GLOBALS
# ===------------------------------------------------------------------------===

RE_OPERATOR = re.compile(r"^C-Exec_(?P<name>.+)_aten::")

# ===------------------------------------------------------------------------===
# FUNCTIONS
# ===------------------------------------------------------------------------===


def _load_trace(path: Path) -> tuple[dict, pd.DataFrame]:
    with path.open(mode="r") as f:
        data = json.load(f)

    if "traceEvents" not in data or len(events := data["traceEvents"]) == 0:
        raise TraceError(f"File has no trace events: {path}")

    df = pd.DataFrame.from_records(events)

    def get_process_name(args) -> str:
        if (name := args["name"]) == "0_Host":
            return "Host"

        return re.sub(
            r"^0_(\w+)_(\d+)$",
            lambda m: f"{m.group(1)} {m.group(2).rjust(2)}",
            name,
        )

    # Create a mapping from pid (int) to process name (str)
    pid_to_name = df.query("ph == 'M' and name == 'process_name'")
    pid_to_name = pid_to_name.set_index("pid", drop=True).sort_index()
    pid_to_name = pid_to_name["args"].map(get_process_name)

    # Add new column `process_name` using the new mapping
    df["device"] = df["pid"].map(pid_to_name)

    # Sanitize DataFrame
    df = (
        df.drop(
            columns=[
                "cat",
                "id",
                "args",
            ]
        )
        .sort_values("ts")
        .reset_index(drop=True)
    )

    # Fix column types
    df["tid"] = df["tid"].fillna(-1).astype(int)
    df["ts"] = df["ts"].astype(float)
    # Normalize timestamps
    df["ts"] = df["ts"] - df["ts"].min()

    return data, df


def _analyze_elapsed(events: pd.DataFrame) -> float:
    # Timestamps of the beginning (B) of all C-Prep events.
    b_ts = events.query("ph == 'B' and name == 'C-Prep'")["ts"]
    # Timestamp of the end (E) of all C-PartialClean events.
    e_ts = events.query("ph == 'E' and name == 'C-PartialClean'")["ts"]
    # Total elapsed time is from the earliest C-Prep to the latest C-PartialClean
    return e_ts.max() - b_ts.min()


def _analyze_grid(events: pd.DataFrame) -> tuple[int, int]:
    # Get all unique process ids excluding the host (pid=0)
    pids = set(events["pid"].unique())
    pids.discard(0)
    # Get all unique thread ids from NSPs (pid!=0)
    # Discard control threads (4, 5) and placeholders (-1)
    tids = set(events.query("pid != 0")["tid"].unique())
    tids.discard(-1)
    tids.discard(4)
    tids.discard(5)
    return len(pids), len(tids)


def _analyze_kinds(events: pd.DataFrame) -> set[str]:
    # Get all C-Exec events
    cexecs = events.query("name.str.startswith('C-Exec')")
    # Extract the operator name using a regex
    operators = cexecs["name"].str.extract(RE_OPERATOR)["name"]
    # Return all unique operator names
    return set(operators.unique())


def _analyze_kernels_per_pid(events: pd.DataFrame) -> pd.DataFrame:
    pid = int(events.name)

    # Select only events on the control thread (tid=5)
    events = events.query("tid == 5").reset_index(drop=True)

    begin_mask = events["ph"] == "B"
    end_mask = events["ph"] == "E"
    cprep_mask = events["name"] == "C-Prep"
    cclean_mask = events["name"] == "C-PartialClean"
    cexec_mask = events["name"].str.startswith("C-Exec")

    # Filter C-Prep, C-PartialClean, and C-Exec events
    b_prep = events[begin_mask & cprep_mask].reset_index(drop=True)
    e_prep = events[end_mask & cprep_mask].reset_index(drop=True)
    b_clean = events[begin_mask & cclean_mask].reset_index(drop=True)
    e_clean = events[end_mask & cclean_mask].reset_index(drop=True)
    b_exec = events[begin_mask & cexec_mask].reset_index(drop=True)
    e_exec = events[end_mask & cexec_mask].reset_index(drop=True)

    assert (
        len(b_prep) == len(e_clean) == len(b_exec) == len(e_exec)
    ), "trace file has unbalanced number of events"

    # Sanitize kernel names
    b_exec["name"] = (
        b_exec["name"]
        .str.replace(r"^.*Op\d+_", "", regex=True)
        .str.replace("^IntraDeviceCopy_", "", regex=True)
        .str.replace("^[a-f0-9]{8}_", "", regex=True)
    )

    kernels = pd.DataFrame(
        {
            "name": b_exec["name"],
            "pid": pid,
            "nsp": pid - 1,
            "elapsed_wall": e_clean["ts"] - b_prep["ts"],
            "elapsed_kernel": e_exec["ts"] - b_exec["ts"],
            "elapsed_prep": e_prep["ts"] - b_prep["ts"],
            "elapsed_clean": e_clean["ts"] - b_clean["ts"],
            "ts_b_prep": b_prep["ts"],
            "ts_e_prep": e_prep["ts"],
            "ts_b_exec": b_exec["ts"],
            "ts_e_exec": e_exec["ts"],
            "ts_b_clean": b_clean["ts"],
            "ts_e_clean": e_clean["ts"],
        }
    )

    # Additional columns
    kernels["elapsed_control"] = kernels["elapsed_prep"] + kernels["elapsed_clean"]
    kernels["overhead"] = 1 - kernels["elapsed_kernel"] / kernels["elapsed_wall"]
    kernels["utilization"] = 1 - kernels["overhead"]

    return kernels


def _analyze_kernels(events: pd.DataFrame) -> pd.DataFrame:
    return (
        events.groupby("pid")
        .apply(_analyze_kernels_per_pid)
        .sort_values("ts_b_prep")
        .reset_index(drop=True)
    )


def _analyze_elapsed_by_pid(kernels: pd.DataFrame) -> pd.Series:
    by_pid = kernels.groupby("pid")
    return by_pid["ts_e_clean"].max() - by_pid["ts_b_prep"].min()


def _analyze_computation_by_pid(kernels: pd.DataFrame) -> pd.Series:
    return kernels.groupby("pid")["elapsed_kernel"].sum()


def _analyze_control_by_pid(kernels: pd.DataFrame) -> pd.Series:
    return kernels.groupby("pid")["elapsed_control"].sum()


# ===------------------------------------------------------------------------===
# EXCEPTIONS
# ===------------------------------------------------------------------------===


class TraceError(Exception):
    pass


@safe(exceptions=TraceError)
def _construct_trace_file(path: str | Path):
    return TraceFile(path)


def _log_trace_load_error(error: Exception) -> None:
    log.warning(error)
    log.debug(
        "Traceback:",
        exc_info=(type(error), error, error.__traceback__),
    )


# ===------------------------------------------------------------------------===
# TRACE FILE
# ===------------------------------------------------------------------------===


@dataclass
class TraceFile:
    path: Path
    data: Any
    df: pd.DataFrame

    @staticmethod
    def load(path: str | Path) -> Result["TraceFile", str]:
        return (
            _construct_trace_file(path).inspect_err(_log_trace_load_error).map_err(str)
        )

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

        try:
            data, df = _load_trace(self.path)
            self.data = data
            self.df = df
        except FileNotFoundError:
            raise TraceError(f"File not found: {path}")
        except json.JSONDecodeError as e:
            raise TraceError(f"File failed to parse as JSON: {path}") from e
        except AssertionError as e:
            raise TraceError(f"Parse failed: {e}: {path}") from e

    @cached_property
    def kernels(self) -> pd.DataFrame:
        """Compute analysis per kernel."""
        return _analyze_kernels(self.df)

    @cached_property
    def elapsed_by_pid(self) -> pd.Series:
        """Total elapsed time per-NSP."""
        return _analyze_elapsed_by_pid(self.kernels)

    @cached_property
    def elapsed(self) -> float:
        """Total elapsed time across all NSPs."""
        return _analyze_elapsed(self.df)

    @cached_property
    def computation_by_pid(self) -> pd.Series:
        """Time spent on computation per-NSP."""
        return _analyze_computation_by_pid(self.kernels)

    @cached_property
    def computation(self) -> float:
        """Mean time spent on computation across all NSPs."""
        return self.computation_by_pid.mean()

    @cached_property
    def control_by_pid(self) -> pd.Series:
        """Time spent on control per-NSP."""
        return _analyze_control_by_pid(self.kernels)

    @cached_property
    def control(self) -> float:
        """Mean time spent on control across all NSPs."""
        return self.control_by_pid.mean()

    @cached_property
    def overhead_by_pid(self) -> pd.Series:
        """Overhead percentage per-NSP."""
        return 1 - self.computation_by_pid / self.elapsed_by_pid

    @cached_property
    def overhead(self) -> float:
        """Overhead across entire execution."""
        computation = self.computation_by_pid.sum()
        control = self.control_by_pid.sum()
        wall = self.elapsed_by_pid.sum()
        return 1 - (computation + control) / wall

    @cached_property
    def grid(self) -> tuple[int, int]:
        return _analyze_grid(self.df)

    @cached_property
    def cores(self) -> int:
        return self.grid[0]

    @cached_property
    def threads(self) -> int:
        return self.grid[1]

    @cached_property
    def opkinds(self) -> set[str]:
        return _analyze_kinds(self.df)

    @cached_property
    def kind(self) -> str:
        return "Triton" if "CustomOp" in self.opkinds else "Eager"

    def __repr__(self):
        return f"TraceFile({self.path})"


# ===------------------------------------------------------------------------===
# TRACE COMPARISON
# ===------------------------------------------------------------------------===


@dataclass
class TraceComparison:
    name: str
    lhs: TraceFile | None
    rhs: TraceFile | None

    @property
    def speedup(self) -> float | None:
        if self.lhs is not None and self.rhs and self.rhs.elapsed:
            return self.lhs.elapsed / self.rhs.elapsed
        return None

    def is_slowdown(self, margin: float = 0.01) -> bool:
        if (speedup := self.speedup) is None:
            return True
        return speedup < (1.0 - margin)
