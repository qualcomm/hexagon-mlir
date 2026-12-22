import importlib.util
import json
from pathlib import Path


FIXTURE_DIRECTORY = Path(__file__).parent
PROCESS_LWP_PATH = FIXTURE_DIRECTORY.parent.parent / "process_lwp.py"


def load_process_lwp():
    spec = importlib.util.spec_from_file_location(
        "process_lwp_single_parent", PROCESS_LWP_PATH
    )
    process_lwp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(process_lwp)
    return process_lwp


def test_single_parent_keeps_scalar_parent_compatibility():
    process_lwp = load_process_lwp()
    capture = json.loads((FIXTURE_DIRECTORY / "lwp.json").read_text())

    summary, cap, dangling, unscaled = process_lwp.analyze(capture["entries"])
    locations, operations = process_lwp.process_dump_file(
        str(FIXTURE_DIRECTORY / "lwp_infodump.txt")
    )
    callee = summary[4]

    assert cap is None
    assert dangling == []
    assert unscaled == []
    assert callee["parent_id"] == 2
    assert callee["parent_ids"] == [2]
    assert callee["cov_per_parent"] == {2: (1, 1)}
    assert callee["pcycles"] == 15
    assert callee["iter_count"] == 1
    assert callee["inclusive"] == 15.0
    assert callee["exclusive"] == 15.0
    assert callee["calls"] == 1.0
    assert locations[4] == [40]
    assert operations[4] == ["vector.store"]
