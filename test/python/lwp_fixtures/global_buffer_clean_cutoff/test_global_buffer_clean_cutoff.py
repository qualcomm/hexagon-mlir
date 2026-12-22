# ===- test_global_buffer_clean_cutoff.py ----------------------------------===
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause.
# For more license information:
# https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
#
# ===------------------------------------------------------------------------===

import csv
import importlib.util
import sys
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))
from runtime_fixture import run_lwp_fixture


FIXTURE_DIRECTORY = Path(__file__).parent
PROCESS_LWP_PATH = FIXTURE_DIRECTORY.parent.parent / "process_lwp.py"


def load_process_lwp():
    spec = importlib.util.spec_from_file_location(
        "process_lwp_global_buffer", PROCESS_LWP_PATH
    )
    process_lwp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(process_lwp)
    return process_lwp


def test_shared_buffer_clean_cutoff_reaches_postprocessor(tmp_path):
    """Run the actual handler through a clean shared-buffer cutoff.

    The wrapper leaves the production limits intact. It calls 50 instrumented
    functions 2,001 times, producing 200,100 hooks across 50 IDs. The shared
    200,000-hook buffer then fills with a clean 100-hook suffix dropped. A 51st
    function runs afterward, so both of its hooks are dropped and it appears
    only in recorder metadata. This requires the handler's boundary check and
    JSON metadata to report the overflow explicitly.
    """
    capture_path, capture = run_lwp_fixture(
        FIXTURE_DIRECTORY, tmp_path, "lwp_global_buffer_clean_cutoff"
    )

    assert "metadata" in capture, (
        "LWP JSON omits recorder metadata. A clean shared-buffer cutoff has "
        "no dangling hooks or coverage gap, so process_lwp.py cannot detect "
        "the dropped hooks without it."
    )
    assert "lwp" in capture["metadata"], (
        "LWP JSON metadata must describe recorder limits and shared-buffer " "overflow."
    )
    metadata = capture["metadata"]["lwp"]
    assert (
        metadata["max_records_per_id"] == 4096
    ), "This fixture must remain below the per-ID cap."
    assert (
        metadata["buffer_capacity_records"] == 200000
    ), "WriteLWPOutput must export the active shared-buffer record capacity."
    assert metadata["buffer_full"] is True, (
        "The handler must record that later hooks were rejected by the full "
        "shared buffer."
    )
    assert len(capture["entries"]) == 200000, (
        "The shared buffer must accept its 200,000th record before rejecting "
        "later hooks."
    )

    attempted_hooks = metadata["attempted_hooks"]
    assert sum(attempted_hooks.values()) == 200102, (
        "The handler must export every attempted hook, including the 102 "
        "rejected after the buffer fills."
    )
    assert max(attempted_hooks.values()) == 4002, (
        "Every ID must stay below the per-ID cap; this test exercises only "
        "shared-buffer truncation."
    )
    saved_ids = {entry["id"] for entry in capture["entries"]}
    metadata_only_ids = {
        int(entry_id) for entry_id in attempted_hooks if int(entry_id) not in saved_ids
    }
    assert len(metadata_only_ids) == 1
    metadata_only_id = metadata_only_ids.pop()
    assert attempted_hooks[str(metadata_only_id)] == 2

    process_lwp = load_process_lwp()
    summary, cap, dangling, unscaled = process_lwp.process_json(str(capture_path))
    assert cap == 4096
    assert dangling == []
    assert set(summary) == saved_ids | {metadata_only_id}
    assert metadata_only_id in unscaled

    saved_values = [summary[entry_id] for entry_id in saved_ids]
    assert all(values["attempted_hooks"] == 4002 for values in saved_values)
    assert all(values["dropped_hooks"] == 2 for values in saved_values)
    assert all(values["dropped_per_id_hooks"] == 0 for values in saved_values)
    assert all(values["dropped_buffer_hooks"] == 2 for values in saved_values)
    assert all(values["at_cap"] is False for values in saved_values)
    assert all(values["recorder_truncated"] is True for values in saved_values)
    assert all(values["buffer_dropped_hooks"] == 102 for values in saved_values)
    assert all(values["capture_complete"] is False for values in saved_values)

    metadata_only = summary[metadata_only_id]
    assert metadata_only["hooks"] == 0
    assert metadata_only["iter_count"] == 0
    assert metadata_only["pcycles"] == 0
    assert metadata_only["attempted_hooks"] == 2
    assert metadata_only["dropped_hooks"] == 2
    assert metadata_only["dropped_per_id_hooks"] == 0
    assert metadata_only["dropped_buffer_hooks"] == 2
    assert metadata_only["recorder_truncated"] is True
    assert metadata_only["inclusive"] is None
    assert metadata_only["exclusive"] is None

    infodump = tmp_path / "lwp_infodump.txt"
    infodump.write_text("")
    csv_path = tmp_path / "lwp_output.csv"
    output = StringIO()
    with redirect_stdout(output):
        process_lwp.report_recorder_status(metadata, len(capture["entries"]))
        process_lwp.report_coverage(summary, cap, dangling, {}, metadata)
    process_lwp.write_to_csv(summary, {}, {}, path=str(csv_path))

    assert (
        "WARNING: shared LWP buffer filled; capture is incomplete." in output.getvalue()
    ), "process_lwp.py must report a recorder-confirmed shared-buffer cutoff."
    assert "Recorder per-ID hook cap: 4096; no ID exceeded it." in output.getvalue(), (
        "The coverage report must distinguish shared-buffer loss from a "
        "per-ID cap cutoff."
    )

    with csv_path.open(newline="") as csvfile:
        rows = list(csv.DictReader(csvfile))

    rows_by_id = {int(row["ID"]): row for row in rows}
    assert set(rows_by_id) == saved_ids | {metadata_only_id}

    saved_rows = [rows_by_id[entry_id] for entry_id in saved_ids]
    assert all(row["attempted_hooks"] == "4002" for row in saved_rows)
    assert all(row["dropped_hooks"] == "2" for row in saved_rows)
    assert all(row["recorder_truncated"] == "yes" for row in saved_rows)
    assert all(row["buffer_dropped_hooks"] == "102" for row in saved_rows)
    assert all(row["capture_complete"] == "no" for row in saved_rows)

    metadata_only_row = rows_by_id[metadata_only_id]
    assert metadata_only_row["hooks"] == "0"
    assert metadata_only_row["iter_count"] == "0"
    assert metadata_only_row["pcycles"] == "0"
    assert metadata_only_row["attempted_hooks"] == "2"
    assert metadata_only_row["dropped_hooks"] == "2"
    assert metadata_only_row["recorder_truncated"] == "yes"
    assert metadata_only_row["buffer_dropped_hooks"] == "102"
    assert metadata_only_row["capture_complete"] == "no"
    assert metadata_only_row["inclusive_pcycles"] == "-"
    assert metadata_only_row["exclusive_pcycles"] == "-"
