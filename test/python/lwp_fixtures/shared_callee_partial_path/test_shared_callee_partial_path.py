"""Regression for path-local scaling of a shared region with partial capture.

Fixture topology:
    ID 1 -> ID 3 -> ID 4 -> ID 5   (two complete visits, first)
    ID 1 -> ID 2 -> ID 4 -> ID 5   (four visits, last two ID-4/5
                                    hook pairs intentionally omitted)

Each ID-4 visit takes 100 cycles. ID 5 takes 90 cycles via ID 3, but
10 cycles via ID 2. The fixture simulates partial capture; it does NOT
claim to reproduce the device's 4096-hook cap.
"""

import csv
import sys
from pathlib import Path

import pytest

FIXTURE_DIR = Path(__file__).resolve().parent
# Expected location: test/python/lwp_fixtures/shared_callee_partial_path/
sys.path.insert(0, str(FIXTURE_DIR.parents[1]))
from process_lwp import process_json, process_dump_file, write_to_csv  # noqa: E402


def test_shared_callee_partial_path(tmp_path):
    summary, cap, dangling, unscaled = process_json(FIXTURE_DIR / "lwp.json")
    locations, ops = process_dump_file(FIXTURE_DIR / "lwp_infodump.txt")

    assert cap is None  # This small fixture does not establish a real cap.
    assert dangling == []
    assert unscaled == []
    assert summary[4]["parent_ids"] == [2, 3]
    assert summary[4]["cov_per_parent"] == {2: (2, 4), 3: (2, 2)}
    assert summary[4]["truncated"] is True
    assert summary[2]["scoped_instances"] == 1
    assert summary[3]["scoped_instances"] == 2

    # The parents' contributions are combined: ID 4 has six 100-cycle visits.
    assert summary[4]["inclusive"] == pytest.approx(600)
    assert summary[4]["calls"] == pytest.approx(6)

    # ID 5 must retain the incoming-parent context of its ID-4 visit. The
    # complete ID-3 path contributes 2 * 90 cycles. The partially captured
    # ID-2 path records 2 * 10 cycles but represents four visits, contributing
    # 4 * 10 cycles after path-local scaling.
    assert summary[4]["scoped_pcycles"] == 400
    assert summary[4]["scoped_children"][5] == 200
    assert summary[5]["inclusive"] == pytest.approx(220)
    assert summary[4]["exclusive"] == pytest.approx(380)

    assert locations[4] == [40]
    assert ops[4] == ["func.func @shared_helper"]

    csv_path = tmp_path / "lwp_output.csv"
    write_to_csv(summary, locations, ops, path=str(csv_path))
    with csv_path.open(newline="") as f:
        rows = {int(row["ID"]): row for row in csv.DictReader(f)}
    assert set(rows) == {1, 2, 3, 4, 5}
    assert rows[4]["parent-id"] == "2, 3"
    assert None not in rows[4]
    assert rows[4]["parent_cov"] == "4/6"
    assert rows[4]["inclusive_pcycles"] == "600"
    assert rows[4]["exclusive_pcycles"] == "380"
    assert rows[5]["inclusive_pcycles"] == "220"
