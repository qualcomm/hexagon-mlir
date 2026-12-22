# ===- test_lwp_record_mode_postprocessing.py -----------------------------===
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause.
# For more license information:
#   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
#
# ===------------------------------------------------------------------------===

import csv
import importlib.util
import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import pytest


FIXTURE_DIRECTORY = Path(__file__).parent
PROCESS_LWP_PATH = FIXTURE_DIRECTORY.parent.parent / "process_lwp.py"


def load_process_lwp():
    spec = importlib.util.spec_from_file_location(
        "process_lwp_record_mode_postprocessing", PROCESS_LWP_PATH
    )
    process_lwp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(process_lwp)
    return process_lwp


def test_aggregate_totals_counts_and_averages_match_legacy_inclusive_measurements(
    tmp_path,
):
    process_lwp = load_process_lwp()

    timestamp_summary, _, timestamp_dangling, _ = process_lwp.process_json(
        str(FIXTURE_DIRECTORY / "timestamp_lwp.json")
    )
    assert timestamp_dangling == []
    expected = {
        1: (50, 2, 25.0),
        2: (22, 4, 5.5),
        3: (12, 2, 6.0),
        4: (18, 2, 9.0),
    }
    assert inclusive_totals(timestamp_summary) == expected
    assert timestamp_summary[2]["parent_ids"] == [3, 4]
    expected_parents = {
        entry_id: values["parent_ids"] for entry_id, values in timestamp_summary.items()
    }

    capture = json.loads((FIXTURE_DIRECTORY / "lwp.json").read_text())
    assert len(capture["entries"]) == 4
    assert len({entry["id"] for entry in capture["entries"]}) == 4
    assert all("parent_id" not in entry for entry in capture["entries"])
    assert {
        entry["id"]: entry["parent_ids"] for entry in capture["entries"]
    } == expected_parents
    assert {
        entry["id"]: (
            entry["total_cyc"],
            entry["count"],
            entry["total_cyc"] / entry["count"],
        )
        for entry in capture["entries"]
    } == expected

    aggregate_summary, _, aggregate_dangling, _ = process_lwp.process_json(
        str(FIXTURE_DIRECTORY / "lwp.json")
    )

    assert aggregate_dangling == []
    assert inclusive_totals(aggregate_summary) == expected
    assert inclusive_totals(aggregate_summary) == inclusive_totals(timestamp_summary)
    for entry_id, (_, _, average) in expected.items():
        values = aggregate_summary[entry_id]
        assert values["avg_pcycles"] == pytest.approx(average)
        assert values["inclusive"] == timestamp_summary[entry_id]["pcycles"]
        assert values["exclusive"] is None
        assert values["parent_ids"] == expected_parents[entry_id]
        assert "child_ids" not in values

    csv_path = tmp_path / "aggregate.csv"
    process_lwp.write_to_csv(aggregate_summary, {}, {}, path=str(csv_path))
    with csv_path.open(newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        assert "parent-id" in reader.fieldnames
        assert "parent_cov" not in reader.fieldnames
        rows = {int(row["ID"]): row for row in reader}
    for entry_id, (total, count, average) in expected.items():
        row = rows[entry_id]
        assert int(row["pcycles"]) == total
        assert int(row["iter_count"]) == count
        assert float(row["avg_pcycles"]) == pytest.approx(average)
        assert int(row["inclusive_pcycles"]) == total
        assert row["exclusive_pcycles"] == "-"
        assert row["capture_complete"] == "yes"
        assert None not in row
        assert row["parent-id"] == (
            ", ".join(str(parent_id) for parent_id in expected_parents[entry_id]) or "-"
        )
    assert rows[2]["parent-id"] == "3, 4"

    timestamp_csv_path = tmp_path / "timestamps.csv"
    process_lwp.write_to_csv(timestamp_summary, {}, {}, path=str(timestamp_csv_path))
    with timestamp_csv_path.open(newline="") as csv_file:
        timestamp_rows = {int(row["ID"]): row for row in csv.DictReader(csv_file)}
    assert timestamp_rows[2]["parent-id"] == "3, 4"
    assert timestamp_rows[1]["parent-id"] == "-"
    assert timestamp_rows[3]["parent-id"] == "1"

    legacy_capture = json.loads(json.dumps(capture))
    for entry in legacy_capture["entries"]:
        entry.pop("parent_ids")
    legacy_path = tmp_path / "legacy.json"
    legacy_path.write_text(json.dumps(legacy_capture))
    legacy_summary, _, _, _ = process_lwp.process_json(str(legacy_path))
    assert inclusive_totals(legacy_summary) == expected
    assert all(values["parent_ids"] is None for values in legacy_summary.values())
    assert all(values["exclusive"] is None for values in legacy_summary.values())
    legacy_csv_path = tmp_path / "legacy.csv"
    process_lwp.write_to_csv(legacy_summary, {}, {}, path=str(legacy_csv_path))
    with legacy_csv_path.open(newline="") as csv_file:
        assert all(row["parent-id"] == "-" for row in csv.DictReader(csv_file))

    normalized_capture = json.loads(json.dumps(capture))
    normalized_capture["entries"][1]["parent_ids"] = [4, 3, 4]
    normalized_summary, _, _, _ = process_lwp.analyze_capture(
        normalized_capture["entries"], normalized_capture["metadata"]["lwp"]
    )
    assert normalized_summary[2]["parent_ids"] == [3, 4]
    for invalid_parents in (None, "3, 4", [True], [-1], [3.0]):
        invalid_capture = json.loads(json.dumps(capture))
        invalid_capture["entries"][1]["parent_ids"] = invalid_parents
        with pytest.raises(ValueError, match="parent_ids"):
            process_lwp.analyze_capture(
                invalid_capture["entries"], invalid_capture["metadata"]["lwp"]
            )

    output = StringIO()
    with redirect_stdout(output):
        process_lwp.report_aggregate(aggregate_summary, {}, {})
    assert "Average cycles" in output.getvalue()
    assert "exclusive timings are unavailable" in output.getvalue()

    capture["metadata"]["lwp"]["capture_complete"] = False
    incomplete_path = tmp_path / "incomplete.json"
    incomplete_path.write_text(json.dumps(capture))
    incomplete_summary, _, _, _ = process_lwp.process_json(str(incomplete_path))
    assert inclusive_totals(incomplete_summary) == expected
    assert {
        entry_id: values["parent_ids"]
        for entry_id, values in incomplete_summary.items()
    } == expected_parents
    assert all(
        values["capture_complete"] is False for values in incomplete_summary.values()
    )
    with redirect_stdout(output):
        assert process_lwp.report_recorder_status(capture["metadata"]["lwp"], 4) is True
    assert "aggregate LWP capture is incomplete" in output.getvalue()


def inclusive_totals(summary):
    return {
        entry_id: (
            values["pcycles"],
            values["iter_count"],
            values["pcycles"] / values["iter_count"],
        )
        for entry_id, values in summary.items()
    }
