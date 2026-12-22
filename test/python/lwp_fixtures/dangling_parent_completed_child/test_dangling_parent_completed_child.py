# ===- test_dangling_parent_completed_child.py -----------------------------===
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause.
# For more license information:
# https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
#
# ===------------------------------------------------------------------------===

import csv
import importlib.util
from pathlib import Path

import pytest


FIXTURE_DIRECTORY = Path(__file__).parent
PROCESS_LWP_PATH = FIXTURE_DIRECTORY.parent.parent / "process_lwp.py"


def load_process_lwp():
    spec = importlib.util.spec_from_file_location(
        "process_lwp_dangling_parent", PROCESS_LWP_PATH
    )
    process_lwp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(process_lwp)
    return process_lwp


def test_completed_child_under_dangling_parent_is_unscaled(tmp_path, capsys):
    process_lwp = load_process_lwp()
    summary, cap, dangling, unscaled = process_lwp.process_json(
        FIXTURE_DIRECTORY / "lwp.json"
    )
    locations, ops = process_lwp.process_dump_file(
        FIXTURE_DIRECTORY / "lwp_infodump.txt"
    )

    assert cap is None
    assert dangling == [1]
    assert unscaled == [2]
    assert summary[2]["parent_ids"] == [1]
    assert summary[2]["scoped_contexts"][(1, 2)]["seeded"] is False
    assert summary[2]["inclusive"] is None
    assert summary[2]["exclusive"] is None
    assert summary[2]["calls"] is None

    process_lwp.report_coverage(summary, cap, dangling, locations)
    assert "start hook(s) never closed (ids [1])" in capsys.readouterr().out

    csv_path = tmp_path / "lwp_output.csv"
    process_lwp.write_to_csv(summary, locations, ops, path=str(csv_path))
    with csv_path.open(newline="") as csvfile:
        row = next(csv.DictReader(csvfile))

    assert row["line_num"] == "[20]"
    assert row["ops"] == "['scf.for']"
    assert "partially_unscaled" not in row
    assert row["inclusive_pcycles"] == "-"
    assert row["exclusive_pcycles"] == "-"


def test_interleaved_entries_raise_value_error():
    process_lwp = load_process_lwp()
    entries = [
        {"id": 1, "cyc": 0},
        {"id": 2, "cyc": 1},
        {"id": 1, "cyc": 2},
    ]

    with pytest.raises(ValueError, match="Interleaved loop detected"):
        process_lwp.analyze(entries)
