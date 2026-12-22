# ===- test_lwp_record_modes.py --------------------------------------------===
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause.
# For more license information:
#   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
#
# ===------------------------------------------------------------------------===

import csv
import importlib.util
import shutil
import sys
from collections import Counter
from pathlib import Path

import pytest

FIXTURE_DIRECTORY = Path(__file__).parent
PROCESS_LWP_PATH = FIXTURE_DIRECTORY.parent.parent / "process_lwp.py"

KERNEL = "lwp_record_mode_kernel"
INVOCATIONS = 3
UNIQUE_REGIONS = 4
REGION_VISITS_PER_INVOCATION = 5
REGION_LOCATIONS = {
    "callee": 1001,
    "kernel": 1002,
    "first_call": 1003,
    "second_call": 1004,
}


def load_process_lwp():
    spec = importlib.util.spec_from_file_location(
        "process_lwp_record_modes", PROCESS_LWP_PATH
    )
    process_lwp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(process_lwp)
    return process_lwp


def test_default_mode_records_timestamps(tmp_path):
    capture_path, capture = run_fixture(tmp_path, INVOCATIONS)
    entries = capture["entries"]

    assert (
        len(entries) == INVOCATIONS * REGION_VISITS_PER_INVOCATION * 2
    ), "Default mode must keep a start and end timestamp for every region."
    assert all("cyc" in entry for entry in entries)
    assert capture["metadata"]["lwp"]["saved_hooks"] == len(entries)
    assert capture["metadata"]["lwp"]["capture_complete"] is True

    process_lwp = load_process_lwp()
    summary, _, dangling, _ = process_lwp.process_json(str(capture_path))

    assert dangling == []
    assert profile_shape(summary) == [(3, 0, 2), (3, 1, 1), (3, 1, 1), (6, 2, 0)]
    assert Counter(entry["id"] for entry in entries) == {
        entry_id: 2 * values["iter_count"] for entry_id, values in summary.items()
    }
    region_ids = identify_regions(process_lwp, capture_path, set(summary))
    assert summary[region_ids["callee"]]["iter_count"] == INVOCATIONS * 2
    assert set(summary[region_ids["callee"]]["parent_ids"]) == {
        region_ids["first_call"],
        region_ids["second_call"],
    }


def test_aggregate_mode_accumulates_shared_region_without_growing_output(tmp_path):
    process_lwp = load_process_lwp()

    for invocations in (INVOCATIONS, INVOCATIONS * 2):
        run_directory = tmp_path / f"aggregate_{invocations}"
        capture_path, capture = run_fixture(
            run_directory, invocations, {"lwpRecordMode": "aggregate"}
        )
        entries = capture["entries"]

        assert len(entries) == UNIQUE_REGIONS, (
            "Aggregate output must contain one row per region ID, not one "
            "row per invocation or caller context."
        )
        assert len({entry["id"] for entry in entries}) == UNIQUE_REGIONS
        entries_by_id = {entry["id"]: entry for entry in entries}
        region_ids = identify_regions(process_lwp, capture_path, set(entries_by_id))
        expected_parents = {
            region_ids["kernel"]: [],
            region_ids["first_call"]: [region_ids["kernel"]],
            region_ids["second_call"]: [region_ids["kernel"]],
            region_ids["callee"]: sorted(
                [region_ids["first_call"], region_ids["second_call"]]
            ),
        }
        assert {
            entry_id: entry["parent_ids"] for entry_id, entry in entries_by_id.items()
        } == expected_parents
        assert (
            entries_by_id[region_ids["callee"]]["count"] == invocations * 2
        ), "The shared callee must accumulate visits from both call-sites."
        for region in ("kernel", "first_call", "second_call"):
            assert entries_by_id[region_ids[region]]["count"] == invocations
        assert sum(entry["count"] for entry in entries) == (
            invocations * REGION_VISITS_PER_INVOCATION
        )
        assert all(entry["total_cyc"] > 0 for entry in entries)
        assert all(
            "cyc" not in entry and "elapsed_cyc" not in entry for entry in entries
        )
        assert all("parent_id" not in entry for entry in entries)
        assert capture["metadata"]["lwp"]["record_format"] == "aggregate_cycles_v1"
        assert capture["metadata"]["lwp"]["capture_complete"] is True
        call_site_cycles = sum(
            entries_by_id[region_ids[region]]["total_cyc"]
            for region in ("first_call", "second_call")
        )
        assert entries_by_id[region_ids["kernel"]]["total_cyc"] >= call_site_cycles
        assert call_site_cycles >= entries_by_id[region_ids["callee"]]["total_cyc"]

        summary, _, dangling, _ = process_lwp.process_json(str(capture_path))

        assert dangling == []
        assert set(summary) == {entry["id"] for entry in entries}
        for entry in entries:
            values = summary[entry["id"]]
            assert values["pcycles"] == entry["total_cyc"]
            assert values["parent_ids"] == expected_parents[entry["id"]]
            assert values["iter_count"] == entry["count"]
            assert values["avg_pcycles"] == pytest.approx(
                entry["total_cyc"] / entry["count"]
            )
            assert values["pcycles"] / values["iter_count"] == pytest.approx(
                entry["total_cyc"] / entry["count"]
            )

        csv_path = run_directory / "aggregate.csv"
        process_lwp.write_to_csv(summary, {}, {}, path=str(csv_path))
        with csv_path.open(newline="") as csv_file:
            rows = {int(row["ID"]): row for row in csv.DictReader(csv_file)}
        assert set(rows) == set(entries_by_id)
        for entry_id, parent_ids in expected_parents.items():
            assert None not in rows[entry_id]
            assert rows[entry_id]["parent-id"] == (
                ", ".join(str(parent_id) for parent_id in parent_ids) or "-"
            )


def run_fixture(run_directory, invocations, option_overrides=None):
    sys.path.insert(0, str(FIXTURE_DIRECTORY.parent))
    from runtime_fixture import run_lwp_fixture

    fixture_directory = run_directory / "fixture"
    output_directory = run_directory / "output"
    fixture_directory.mkdir(parents=True)
    output_directory.mkdir()
    shutil.copyfile(FIXTURE_DIRECTORY / "input.mlir", fixture_directory / "input.mlir")
    wrapper = (FIXTURE_DIRECTORY / "wrapper.cpp").read_text()
    (fixture_directory / "wrapper.cpp").write_text(
        f"#define LWP_TEST_INVOCATIONS {invocations}\n" + wrapper
    )
    infodump = Path("/tmp/lwp_infodump.txt")
    infodump.unlink(missing_ok=True)
    capture_path, capture = run_lwp_fixture(
        fixture_directory, output_directory, KERNEL, option_overrides
    )
    assert infodump.is_file(), "Instrumentation must emit region-location metadata."
    shutil.copyfile(infodump, capture_path.parent / "lwp_infodump.txt")
    return capture_path, capture


def identify_regions(process_lwp, capture_path, captured_ids):
    locations, _ = process_lwp.process_dump_file(
        str(capture_path.parent / "lwp_infodump.txt")
    )
    region_ids = {}
    for region, location in REGION_LOCATIONS.items():
        matches = [
            entry_id
            for entry_id in captured_ids
            if location in locations.get(entry_id, [])
        ]
        assert (
            len(matches) == 1
        ), f"Expected one captured ID for {region}, got {matches}"
        region_ids[region] = matches[0]
    assert len(set(region_ids.values())) == UNIQUE_REGIONS
    return region_ids


def profile_shape(summary):
    return sorted(
        (
            values["iter_count"],
            len(values["parent_ids"]),
            len(values["child_ids"]),
        )
        for values in summary.values()
    )
