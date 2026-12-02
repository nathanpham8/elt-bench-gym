import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from elt_rlvr.tasks import REPO, TaskError, load_local_task


@pytest.fixture
def copy(tmp_path):
    shutil.copytree(REPO / "tasks/wall_fasteners", tmp_path / "tasks/wall_fasteners")
    return tmp_path / "tasks"


def test_loads_wall_fasteners():
    t = load_local_task("wall_fasteners")
    assert set(t.models) == {"wall_system_market", "fastener_type_opportunity"}
    assert t.source_rows == {"wall_systems": 8, "wall_products": 18, "fastener_requirements": 30, "fasteners": 16}
    assert [len(t.expected(m)) for m in t.models] == [8, 5]


def test_workspace_holds_only_agent_files(tmp_path):
    load_local_task("wall_fasteners").write_workspace(tmp_path / "ws")
    got = {p.relative_to(tmp_path / "ws").as_posix() for p in (tmp_path / "ws").rglob("*") if p.is_file()}
    assert got == {"config.yaml", "data_model.yaml", "schemas/wall_systems.csv", "schemas/wall_products.csv",
                   "schemas/fastener_requirements.csv", "schemas/fasteners.csv"}


def test_answers_never_in_workspace(tmp_path):
    t = load_local_task("wall_fasteners")
    t.write_workspace(tmp_path / "ws")
    seen = b"".join(p.read_bytes() for p in (tmp_path / "ws").rglob("*") if p.is_file())
    for f in [*(REPO / "tasks/wall_fasteners/grader").rglob("*"), *(REPO / "tasks/wall_fasteners/solution").rglob("*")]:
        if f.is_file():
            for line in f.read_bytes().splitlines():
                if len(line) >= 25:  # long enough that a chance match means a leak
                    assert line.strip() not in seen, (f, line)


def test_unlisted_file_is_left_out(copy, tmp_path):
    (copy / "wall_fasteners/agent/notes.txt").write_text("x")
    load_local_task("wall_fasteners", copy).write_workspace(tmp_path / "ws")
    assert not (tmp_path / "ws/notes.txt").exists()


def test_symlink_is_refused(copy):
    (copy / "wall_fasteners/agent/schemas/key.csv").symlink_to(copy / "wall_fasteners/grader/gt_duckdb/wall_system_market.csv")
    with pytest.raises(TaskError, match="symlink"):
        load_local_task("wall_fasteners", copy)


@pytest.mark.parametrize("old,new,msg", [('["system_id"]', "[]", "no sort key"), ('["system_id"]', '["nope"]', "not in the expected output")])
def test_bad_sort_key_is_refused(copy, old, new, msg):
    f = copy / "wall_fasteners/grader/sort_key.json"
    assert old in f.read_text()
    f.write_text(f.read_text().replace(old, new))
    with pytest.raises(TaskError, match=msg):
        load_local_task("wall_fasteners", copy)


def test_missing_expected_and_column_mismatch_are_refused(copy):
    gt = copy / "wall_fasteners/grader/gt_duckdb/wall_system_market.csv"
    text = gt.read_text()
    gt.write_text(text.replace("open_demand_pct", "open_pct", 1))
    with pytest.raises(TaskError, match="disagree on columns"):
        load_local_task("wall_fasteners", copy)
    gt.unlink()
    with pytest.raises(TaskError, match="no expected output"):
        load_local_task("wall_fasteners", copy)


def test_names_match_ignoring_case(copy):
    g = copy / "wall_fasteners/grader"
    y = copy / "wall_fasteners/agent/data_model.yaml"
    y.write_text(y.read_text().replace("name: wall_system_market", "name: Wall_system_market"))
    (g / "gt_duckdb/wall_system_market.csv").rename(g / "gt_duckdb/Wall_System_Market.csv")
    (g / "sort_key.json").write_text((g / "sort_key.json").read_text().replace('"wall_system_market"', '"WALL_SYSTEM_MARKET"'))
    t = load_local_task("wall_fasteners", copy)
    assert t.sort_keys["Wall_system_market"] == ("system_id",) and len(t.expected("Wall_system_market")) == 8


def test_two_answer_files_differing_in_case_are_refused(copy):
    d = copy / "wall_fasteners/grader/gt_duckdb"
    shutil.copy(d / "wall_system_market.csv", d / "Wall_System_Market.csv")
    with pytest.raises(TaskError, match="two answer file entries"):
        load_local_task("wall_fasteners", copy)


@pytest.mark.parametrize("item", ["config.yaml", "data_model.yaml", "schemas"])
def test_missing_agent_file_is_refused(copy, item):
    p = copy / "wall_fasteners/agent" / item
    shutil.rmtree(p) if p.is_dir() else p.unlink()
    with pytest.raises(TaskError, match="missing agent file"):
        load_local_task("wall_fasteners", copy)
