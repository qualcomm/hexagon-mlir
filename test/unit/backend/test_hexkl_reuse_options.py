# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause.
"""Check compile-only reuse options without the SDK or a device."""

import ast
from dataclasses import replace
from math import prod
import os
from pathlib import Path
from types import SimpleNamespace
import warnings

import pytest

BACKEND = Path(__file__).resolve().parents[3] / "qcom_hexagon_backend/backend"


def definition(file, name, namespace=None):
    tree = ast.parse((BACKEND / file).read_text())
    node = next(
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name
    )
    scope = dict(globals(), **(namespace or {}))
    exec(compile(ast.Module(body=[node], type_ignores=[]), file, "exec"), scope)
    return scope[name]


def options_class():
    tree = ast.parse((BACKEND / "hexagon_options.py").read_text())
    tree.body = [
        n for n in tree.body if not isinstance(n, ast.ImportFrom) or not n.level
    ]
    scope = dict(
        __name__=__name__,
        knobs=SimpleNamespace(hexagon=SimpleNamespace(arch_version="81", llvm_args="")),
    )
    exec(compile(tree, "hexagon_options.py", "exec"), scope)
    return scope["HexagonOptions"]


HexagonOptions = options_class()
normalize_lwp_record_mode = definition(
    "hexagon_options.py", "normalize_lwp_record_mode"
)


def test_compile_schedule_stays_in_cache_key():
    options = HexagonOptions()
    assert not options.enableHexKL and options.hexKLRuntimeReuseSchedule == ""
    schedules = ("", "legacy", "whole-a-single-strip", "whole-a-grouped-panels")
    assert (
        len({replace(options, hexKLRuntimeReuseSchedule=s).hash() for s in schedules})
        == 4
    )


@pytest.mark.parametrize("schedule", [None, "legacy", "whole-a-grouped-panels"])
def test_launcher_ignores_compile_only_schedule(tmp_path, schedule):
    class Captured(Exception):
        pass

    def wrapper(*args):
        options = args[-1]
        assert "hexKLRuntimeReuseSchedule" not in options
        assert options["enableHexKL"] and options["hexKLMode"] == "micro"
        assert options["num_threads"] == 1
        raise Captured()

    execute = definition(
        "triton_hexagon_launcher.py",
        "_exec_kernel",
        {
            "Tensor": object,
            "profile_triton_inputs": lambda *args: [],
            "create_timestamped_folder": lambda name: tmp_path,
            "_fs_name": lambda name: name,
            "HexagonExecutor": lambda **kwargs: None,
            "TritonHexagonWrapperGenerator": wrapper,
        },
    )
    runtime_options = {"num_threads": 1}
    if schedule is not None:
        runtime_options["hexKLRuntimeReuseSchedule"] = schedule
    with pytest.raises(Captured):
        execute(
            None,
            b"object",
            1,
            "kernel",
            [],
            [],
            (1, 1, 1),
            compiled_enable_hexkl=True,
            compiled_hexkl_mode="micro",
            runtime_options=runtime_options,
        )
