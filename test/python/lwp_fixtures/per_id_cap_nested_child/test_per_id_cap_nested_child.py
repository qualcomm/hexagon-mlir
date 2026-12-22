# ===- test_per_id_cap_nested_child.py -------------------------------------===
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause.
# For more license information:
# https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
#
# ===------------------------------------------------------------------------===

import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))
from runtime_fixture import run_lwp_fixture


FIXTURE_DIRECTORY = Path(__file__).parent
PROCESS_LWP_PATH = FIXTURE_DIRECTORY.parent.parent / "process_lwp.py"


def load_process_lwp():
    spec = importlib.util.spec_from_file_location(
        "process_lwp_per_id_cap_nested_child", PROCESS_LWP_PATH
    )
    process_lwp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(process_lwp)
    return process_lwp


def test_capped_child_excludes_its_last_parent_visit(tmp_path):
    """Exclude a parent visit with a paired final child call plus dropped work.

    Parent visit 1 contains 2,047 child calls. Parent visit 2 saves one child
    call to reach the 4,096-hook per-ID cap, then loses one more complete child
    call. The saved final call is paired, but visit 2 is still incomplete and
    must not contribute to scoped parent self time.
    """
    capture_path, capture = run_lwp_fixture(
        FIXTURE_DIRECTORY,
        tmp_path,
        "lwp_nested_parent",
        {"disableLWPLoop": True},
    )

    metadata = capture["metadata"]["lwp"]
    assert metadata["max_records_per_id"] == 4096
    assert metadata["buffer_full"] is False

    process_lwp = load_process_lwp()
    summary, cap, dangling, unscaled = process_lwp.process_json(str(capture_path))

    assert cap == 4096
    assert dangling == []
    assert unscaled == []

    parent_ids = [
        entry_id
        for entry_id, values in summary.items()
        if not values["parent_ids"] and values["iter_count"] == 2
    ]
    assert len(parent_ids) == 1
    parent_id = parent_ids[0]

    assert len(summary[parent_id]["child_ids"]) == 1
    child_id = summary[parent_id]["child_ids"][0]
    child = summary[child_id]

    assert child["attempted_hooks"] == 4098
    assert child["dropped_per_id_hooks"] == 2
    assert child["dropped_buffer_hooks"] == 0
    assert child["at_cap"] is True

    assert summary[parent_id]["total_instances"] == 2
    assert summary[parent_id]["scoped_instances"] == 1
