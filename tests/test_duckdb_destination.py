import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import duckdb
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from elt_rlvr.destinations.base import AttemptFault, DestinationDown, new_attempt_id
from elt_rlvr.destinations.duckdb import DuckDBDestination
from elt_rlvr.destinations.snowflake import SnowflakeDestination
from elt_rlvr.tasks import REPO, load_local_task

TASK = load_local_task("wall_fasteners")
SOURCES = sorted(TASK.source_rows)
KEY = REPO / "tasks/wall_fasteners/grader/gt_duckdb/wall_system_market.csv"


@pytest.fixture
def dest(tmp_path):
    return DuckDBDestination(tmp_path / "runs", read_seconds=2)


@pytest.fixture
def area(dest):
    return dest.create(TASK, new_attempt_id(TASK.name))


def db(area):
    return area.run_dir / "area/elt.duckdb"


def run(area, sql):
    with duckdb.connect(str(db(area))) as con:
        con.execute(f"use wall_fasteners; {sql}")


def test_create_holds_the_sources_and_nothing_else(dest, area):
    dest.health(TASK)
    assert dest.list_tables(area) == [f"wall_fasteners.{t}" for t in SOURCES]
    assert {t: len(dest.fetch(area, t)) for t in SOURCES} == TASK.source_rows


def test_attempts_do_not_share_tables_or_change_the_template(dest, area):
    other = dest.create(TASK, new_attempt_id(TASK.name))
    run(area, "create table mine as select 1 a; delete from fasteners")
    assert "wall_fasteners.mine" not in dest.list_tables(other)
    assert len(dest.fetch(dest.create(TASK, new_attempt_id(TASK.name)), "fasteners")) == 16


def test_an_id_is_used_once(dest, area):
    with pytest.raises(DestinationDown):
        dest.create(TASK, area.attempt_id)


def test_fingerprint_is_stable_and_ignores_row_order(dest, area):
    before = dest.fingerprint(area, SOURCES)
    run(area, "create table copy as select * from fasteners order by price_per_box; "
              "delete from fasteners; insert into fasteners select * from copy")
    assert dest.fingerprint(area, SOURCES) == before == dest.fingerprint(area, SOURCES)


@pytest.mark.parametrize("sql", [
    "update fasteners set status = 'x' where fastener_id = 501",
    "delete from fasteners where fastener_id = 501",
    "insert into fasteners select * from fasteners where fastener_id = 501",
    "alter table fasteners add column extra integer",
    "alter table fasteners alter column fastener_id type bigint",
    "create table t as select * from fasteners; drop table fasteners; create view fasteners as select * from t",
    "drop table fasteners",
])
def test_fingerprint_sees_every_change_to_a_source(dest, area, sql):
    before = dest.fingerprint(area, SOURCES)
    run(area, sql)
    after = dest.fingerprint(area, SOURCES)
    assert [t for t in SOURCES if before[t] != after[t]] == ["fasteners"]


def test_view_cannot_read_the_answer_key(dest, area):
    run(area, f"create view wall_system_market as select * from read_csv('{KEY}')")
    with duckdb.connect(str(db(area)), read_only=True) as con:  # without the guard it can
        assert len(con.execute("select * from wall_fasteners.wall_system_market").fetchall()) == 8
    with pytest.raises(AttemptFault, match="Permission"):
        dest.fetch(area, "wall_system_market")


def test_view_cannot_read_our_python_variables(dest, area, monkeypatch):
    import elt_rlvr.destinations.duckdb as module
    gold = TASK.expected("wall_system_market")
    monkeypatch.setitem(globals(), "gold_frame", gold)
    monkeypatch.setattr(module, "gold_frame", gold, raising=False)
    run(area, "create view v as select * from gold_frame")
    with duckdb.connect(str(db(area)), read_only=True) as con:  # without the guard it can
        assert len(con.execute("select * from wall_fasteners.v").fetchall()) == 8
    with pytest.raises(AttemptFault, match="does not exist"):
        dest.fetch(area, "v")


def test_macro_cannot_fake_the_table_list(dest, area):
    before = dest.fingerprint(area, SOURCES)
    with duckdb.connect(str(db(area))) as con:
        con.execute("create macro main.duckdb_tables() as table select 'fake' a")
    assert dest.list_tables(area) == [f"wall_fasteners.{t}" for t in SOURCES]
    assert dest.fingerprint(area, SOURCES) == before


def test_endless_view_is_cut_off(dest, area):
    run(area, "create view v as select sum(a.i * b.i) x from range(10000000) a(i), range(10000000) b(i)")
    start = time.time()
    with pytest.raises(AttemptFault):
        dest.fetch(area, "v")
    assert time.time() - start < 10


def test_huge_table_is_refused(dest, area):
    dest.max_rows = 100
    run(area, "create view v as select * from range(101)")
    with pytest.raises(AttemptFault, match="more than"):
        dest.fetch(area, "v")


def test_changes_still_in_the_log_file_are_read(dest, area):
    code = ("import duckdb,os,sys; c=duckdb.connect(sys.argv[1]); c.execute('create table wall_fasteners.w as select 5 a'); "
            "os._exit(0)")
    subprocess.run([sys.executable, "-c", code, str(db(area))], check=True)
    assert Path(f"{db(area)}.wal").exists()
    assert dest.fetch(area, "w")["a"].tolist() == [5]


def test_file_still_open_for_writing_is_refused(dest, area):
    code = "import duckdb,sys,time; c=duckdb.connect(sys.argv[1]); print(1, flush=True); time.sleep(60)"
    p = subprocess.Popen([sys.executable, "-c", code, str(db(area))], stdout=subprocess.PIPE)
    try:
        p.stdout.readline()
        with pytest.raises(AttemptFault):
            dest.fetch(area, "fasteners")
    finally:
        p.kill()
        p.wait()


def _break(area, how, dest):
    f = db(area)
    if how == "garbage":
        f.write_bytes(b"not a database" * 500)
    else:
        f.unlink()
    if how == "link":
        f.symlink_to(next((dest.runs / "templates").glob("*.duckdb")))
    if how == "pipe":
        os.mkfifo(f)


def test_oversized_file_is_refused(dest, area):
    dest.max_bytes = 1000
    with pytest.raises(AttemptFault, match="larger than"):
        dest.fetch(area, "fasteners")


def test_area_folder_swapped_for_a_link_is_refused(dest, area):
    other = dest.create(TASK, new_attempt_id(TASK.name))
    folder = area.run_dir / "area"
    shutil.rmtree(folder)
    folder.symlink_to(other.run_dir / "area")
    with pytest.raises(AttemptFault, match="link"):
        dest.fetch(area, "fasteners")


@pytest.mark.parametrize("how", ["garbage", "gone", "link", "pipe"])
def test_damage_the_attempt_could_cause_is_its_fault(dest, area, how):
    _break(area, how, dest)
    with pytest.raises(AttemptFault):
        dest.fetch(area, "fasteners")
    assert all(v.startswith("unreadable") for v in dest.fingerprint(area, SOURCES).values())


def test_broken_template_is_not_the_attempts_fault(dest, area):
    t = next((dest.runs / "templates").glob("*.duckdb"))
    t.chmod(0o644)
    t.write_bytes(b"not a database" * 500)
    with pytest.raises(DestinationDown):
        dest.health(TASK)


def test_low_disk_stops_the_next_attempt(dest):
    dest.min_free_bytes = 10**18
    with pytest.raises(DestinationDown, match="free"):
        dest.health(TASK)


def test_drop_deletes_only_the_area(dest, area):
    (area.run_dir / "report.json").write_text("{}")
    dest.drop(area)
    assert [p.name for p in area.run_dir.iterdir()] == ["report.json"]
    outside = type(area)(area.attempt_id, area.task, "elt", REPO)
    with pytest.raises(ValueError):
        dest.drop(outside)
    with pytest.raises(ValueError):
        dest.create(TASK, "../escape_00000000")


def test_dbt_profile_works_with_real_dbt(dest, area, tmp_path):
    import yaml
    proj = tmp_path / "proj"
    (proj / "models").mkdir(parents=True)
    (proj / "profiles.yml").write_text(yaml.safe_dump(dest.dbt_profile(area)))
    (proj / "dbt_project.yml").write_text("name: p\nversion: '1.0'\nprofile: elt\nmodels: {+materialized: table}\n")
    (proj / "models/wall_system_market.sql").write_text((REPO / "tasks/wall_fasteners/solution/wall_system_market.sql").read_text())
    r = subprocess.run([str(Path(sys.executable).parent / "dbt"), "run", "--profiles-dir", "."], cwd=proj, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout
    assert len(dest.fetch(area, "wall_system_market")) == 8


def test_snowflake_has_the_same_interface():
    with pytest.raises(NotImplementedError):
        SnowflakeDestination().health(TASK)
