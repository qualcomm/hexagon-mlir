import importlib.util
import json
from pathlib import Path


FIXTURE_DIRECTORY = Path(__file__).parent
PROCESS_LWP_PATH = FIXTURE_DIRECTORY.parent.parent / "process_lwp.py"


def load_process_lwp():
    spec = importlib.util.spec_from_file_location(
        "process_lwp_per_parent", PROCESS_LWP_PATH
    )
    process_lwp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(process_lwp)
    return process_lwp


def test_coverage_is_recorded_separately_for_each_parent(capsys):
    process_lwp = load_process_lwp()
    capture = json.loads((FIXTURE_DIRECTORY / "lwp.json").read_text())

    summary, cap, dangling, unscaled = process_lwp.analyze(capture["entries"])
    callee = summary[4]

    assert cap is None
    assert dangling == []
    assert unscaled == [2]
    assert callee["parent_id"] is None
    assert callee["parent_ids"] == [2, 3]
    assert callee["cov_per_parent"] == {2: (1, 2), 3: (1, 1)}
    assert callee["truncated"] is True
    assert callee["pcycles"] == 20
    assert callee["inclusive"] == 10.0
    assert callee["exclusive"] == 4.0
    assert callee["calls"] == 1.0
    assert callee["partially_unscaled"] is True
    assert 4 not in process_lwp.rank_exclusive(summary)

    process_lwp.report_coverage(
        summary, cap, dangling, {entry_id: [] for entry_id in summary}
    )
    assert "ID 4 has unscalable path(s): 1 -> 2 -> 4" in capsys.readouterr().out

    process_lwp.report_hot_spots(summary, {}, {})
    assert "ID 4 under 2, 3" in capsys.readouterr().out
