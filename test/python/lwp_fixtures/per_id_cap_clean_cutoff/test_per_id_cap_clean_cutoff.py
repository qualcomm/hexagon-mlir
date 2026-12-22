# ===- test_per_id_cap_clean_cutoff.py -------------------------------------===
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
        "process_lwp_per_id_cap", PROCESS_LWP_PATH
    )
    process_lwp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(process_lwp)
    return process_lwp


def test_per_id_cap_clean_cutoff_reaches_postprocessor(tmp_path):
    """Run the actual handler past its per-ID cap and require an incomplete report.

    The wrapper uses the production 4,096-hook cap and invokes the instrumented
    function 2,050 times. The first 2,048 invocations form a clean JSON prefix;
    the next two are dropped by lwp_handler, so structural pairing alone cannot
    identify the loss.
    """
    capture_path, capture = run_lwp_fixture(
        FIXTURE_DIRECTORY, tmp_path, "lwp_per_id_cap_clean_cutoff"
    )

    assert "metadata" in capture, (
        "LWP JSON omits recorder metadata. A clean prefix at the per-ID cap "
        "has no dangling hooks or coverage gap, so process_lwp.py cannot "
        "detect the four dropped hooks without it."
    )
    assert (
        "lwp" in capture["metadata"]
    ), "LWP JSON metadata must describe recorder limits and dropped hooks."
    metadata = capture["metadata"]["lwp"]
    assert (
        metadata["max_records_per_id"] == 4096
    ), "WriteLWPOutput must export the active per-ID hook cap."
    assert (
        metadata["buffer_full"] is False
    ), "This fixture must exercise only the per-ID cap, not buffer overflow."
    assert (
        len(capture["entries"]) == 4096
    ), "The per-ID cap must retain exactly 2,048 complete function calls."

    entry_id = str(capture["entries"][0]["id"])
    assert metadata["attempted_hooks"][entry_id] == 4100, (
        "The handler must export all 4,100 attempted hooks, including four "
        "dropped after the 4,096-hook cap."
    )

    process_lwp = load_process_lwp()
    summary, cap, dangling, unscaled = process_lwp.process_json(str(capture_path))
    values = summary[int(entry_id)]
    assert cap == 4096
    assert dangling == []
    assert unscaled == []
    assert values["hooks"] == 4096
    assert values["attempted_hooks"] == 4100
    assert values["dropped_hooks"] == 4
    assert values["dropped_per_id_hooks"] == 4
    assert values["dropped_buffer_hooks"] == 0
    assert values["at_cap"] is True
    assert values["recorder_truncated"] is True
    assert values["truncated"] is False, (
        "A clean cutoff has no structural parent-coverage gap; recorder loss "
        "must remain distinct from structural truncation."
    )
    assert values["scoped_instances"] == 2048, (
        "Reaching the cap after a complete exit hook must not discard the "
        "last fully recorded visit."
    )

    infodump = tmp_path / "lwp_infodump.txt"
    infodump.write_text("")
    csv_path = tmp_path / "lwp_output.csv"
    output = StringIO()
    with redirect_stdout(output):
        process_lwp.report_recorder_status(metadata, len(capture["entries"]))
        process_lwp.report_coverage(summary, cap, dangling, {}, metadata)
    process_lwp.write_to_csv(summary, {}, {}, path=str(csv_path))

    assert "Dropped hooks: ID 1: 4." in output.getvalue(), (
        "process_lwp.py must report the clean per-ID-cap cutoff from JSON " "metadata."
    )
    assert "Recorder per-ID hook cap: 4096." in output.getvalue(), (
        "The coverage report must treat the exported cap as recorder fact, "
        "not as an inference from saved entries."
    )

    with csv_path.open(newline="") as csvfile:
        row = next(csv.DictReader(csvfile))

    assert row["attempted_hooks"] == "4100"
    assert row["dropped_hooks"] == "4"
    assert row["recorder_truncated"] == "yes"
    assert row["buffer_dropped_hooks"] == "0"
    assert row["capture_complete"] == "no"
