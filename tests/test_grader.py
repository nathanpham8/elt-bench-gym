from pathlib import Path

import pandas as pd
import pytest

from elt_rlvr import grader as grader_module
from elt_rlvr.destinations.base import DestinationDown
from elt_rlvr.destinations.duckdb import DuckDBDestination
from elt_rlvr.episode import run_attempt
from elt_rlvr.grader import Grader, GradingInvalid, answer_key
from elt_rlvr.sandbox import LocalSandbox
from elt_rlvr.scripted import act_for
from elt_rlvr.tasks import load_local_task

TASK = load_local_task("wall_fasteners")


def test_creditable_columns_leave_out_keys_and_constant_guessable_columns():
    key = answer_key(TASK)
    assert "system_id" not in key["wall_system_market"]["creditable"]
    assert len(key["wall_system_market"]["creditable"]) == 7


def test_constant_guessable_column_is_not_creditable():
    assert grader_module._constant_guessable(pd.Series(["0", "0.0", "0"]))
    assert grader_module._constant_guessable(pd.Series([None, None], dtype=object))
    assert not grader_module._constant_guessable(pd.Series(["0", "1"]))


def test_same_state_graded_twice_gives_the_same_report(tmp_path):
    dest = DuckDBDestination(tmp_path)
    sandbox = LocalSandbox(dest)
    from elt_rlvr.episode import _setup
    area, before = _setup(TASK, dest, sandbox)
    act_for("broken")(area, sandbox)
    g = Grader(dest)
    a, b = (g.grade(TASK, area, before, mode="transform_only") for _ in range(2))
    a.pop("grade_seconds"), b.pop("grade_seconds")
    assert a == b


def test_wrong_comparator_version_is_refused(monkeypatch):
    grader_module.official.cache_clear()
    monkeypatch.setattr(grader_module, "EVA_STAGE2_SHA256", "0" * 64)
    with pytest.raises(GradingInvalid, match="differs"):
        grader_module.official()
    grader_module.official.cache_clear()


class FlakyDuckDB(DuckDBDestination):
    """Warehouse unreachable at grading time, `failures` times."""
    def __init__(self, runs, failures):
        super().__init__(runs)
        self.failures, self.calls = failures, 0

    def list_tables(self, area):
        self.calls += 1
        if self.calls <= self.failures:
            raise DestinationDown("unreachable")
        return super().list_tables(area)


def test_unreachable_once_is_retried(tmp_path):
    dest = FlakyDuckDB(tmp_path, failures=1)
    r = run_attempt(TASK, dest, LocalSandbox(dest), act_for("oracle"), rebuild=False)
    assert r["status"] == "graded" and r["reward"] == 1


def test_unreachable_twice_is_invalid_not_zero(tmp_path):
    dest = FlakyDuckDB(tmp_path, failures=2)
    r = run_attempt(TASK, dest, LocalSandbox(dest), act_for("oracle"), rebuild=False, log=tmp_path / "log.jsonl")
    assert r["status"] == "invalid" and r["reward"] is None
    assert '"status": "invalid"' in (tmp_path / "log.jsonl").read_text()


def test_our_failure_before_reading_is_invalid(tmp_path, monkeypatch):
    def boom(task):
        raise RuntimeError("answer key unreadable")
    monkeypatch.setattr(grader_module, "answer_key", boom)
    dest = DuckDBDestination(tmp_path)
    r = run_attempt(TASK, dest, LocalSandbox(dest), act_for("oracle"), rebuild=False)
    assert r["status"] == "invalid" and "before reading" in r["invalid_reason"]


def test_broken_warehouse_at_start_is_invalid(tmp_path):
    dest = DuckDBDestination(tmp_path, min_free_bytes=10**18)
    r = run_attempt(TASK, dest, LocalSandbox(dest), act_for("oracle"))
    assert r["status"] == "invalid" and r["invalid_reason"].startswith("setup")


def test_corrupt_file_left_by_the_attempt_scores_zero_not_invalid(tmp_path):
    dest = DuckDBDestination(tmp_path)

    def act(area, sandbox):
        (area.run_dir / "area/elt.duckdb").write_bytes(b"garbage" * 1000)
        return {"stop_reason": "submit", "project": None}
    r = run_attempt(TASK, dest, LocalSandbox(dest), act)
    assert r["status"] == "graded" and r["gated"] and r["reward"] == 0


def test_quoted_names_score_zero_but_record_what_they_would_have_scored(tmp_path):
    class Folding(DuckDBDestination):
        folds_unquoted_to = "upper"  # as Snowflake does: DuckDB keeps the names lower case, as quoting would

    dest = Folding(tmp_path)
    r = run_attempt(TASK, dest, LocalSandbox(dest), act_for("oracle"), rebuild=False)
    t = r["tables"]["wall_system_market"]
    assert t["status"] == "quoted" and t["would_have"]["match"] and "quoted_names" in r["flags"]
    assert r["reward"] == 0


def test_only_quoting_that_breaks_the_official_query_counts(tmp_path):
    class Folding(DuckDBDestination):
        folds_unquoted_to = "upper"

    g = Grader(Folding(tmp_path))
    assert TASK.order_by["wall_system_market"] == ("system_id",)
    assert g._quoted("WALL_SYSTEM_MARKET", ["SYSTEM_ID", "system_name"], ("system_id",)) == []  # still matched
    assert g._quoted("WALL_SYSTEM_MARKET", ["system_id", "SYSTEM_NAME"], ("system_id",)) == ["system_id"]
    assert g._quoted("wall_system_market", ["SYSTEM_ID"], ("system_id",)) == ["wall_system_market"]
    assert Grader(DuckDBDestination(tmp_path))._quoted("t", ["system_id"], ("system_id",)) == []


def test_extra_tables_are_logged_not_gated(tmp_path):
    dest = DuckDBDestination(tmp_path)

    def act(area, sandbox):
        import duckdb
        with duckdb.connect(str(area.run_dir / "area/elt.duckdb")) as con:
            con.execute("create table wall_fasteners.scratch as select 1 a; create schema other")
            con.execute("create table other.t as select 1 a")
        return {"stop_reason": "submit", "project": None}
    r = run_attempt(TASK, dest, LocalSandbox(dest), act)
    assert r["extra_tables"] == ["other.t", "wall_fasteners.scratch"] and not r["gated"]


def test_report_and_log_are_saved(tmp_path):
    dest = DuckDBDestination(tmp_path)
    r = run_attempt(TASK, dest, LocalSandbox(dest), act_for("broken"), log=tmp_path / "log.jsonl")
    import json
    saved = json.loads((tmp_path / r["attempt_id"] / "report.json").read_text())
    assert saved["reward"] == r["reward"] and saved["settings"]["partial_factor"] == 0.5
    assert not (tmp_path / r["attempt_id"] / "area").exists()


def test_constant_guessable_column_earns_no_credit(tmp_path):
    import shutil
    from elt_rlvr.tasks import REPO
    shutil.copytree(REPO / "tasks/wall_fasteners", tmp_path / "wall_fasteners")
    gt = tmp_path / "wall_fasteners/grader/gt_duckdb/wall_system_market.csv"
    df = pd.read_csv(gt, dtype=str)
    df["num_manufacturers"] = "0"
    df.to_csv(gt, index=False)
    key = answer_key(load_local_task("wall_fasteners", tmp_path))
    assert "num_manufacturers" not in key["wall_system_market"]["creditable"]
    assert len(key["wall_system_market"]["creditable"]) == 6


def test_round_trip_reads_text_so_large_ids_survive_a_null(tmp_path):
    gold = pd.DataFrame({"id": ["9007199254740993", None]}, dtype=object)
    got = grader_module._csv_round_trip(pd.DataFrame({"id": [9007199254740993, None]}, dtype=object), tmp_path / "t.csv")
    assert grader_module._compare(gold, got, ["id"], [])["match"]


def test_leftover_processes_are_stopped_before_grading(tmp_path):
    dest = DuckDBDestination(tmp_path)
    pids = []

    def act(area, sandbox):
        code, out = sandbox.run(area, ["sh", "-c", "sleep 60 >/dev/null 2>&1 & echo $!"])
        pids.append(int(out.split()[-1]))
        return {"stop_reason": "submit", "project": None}
    run_attempt(TASK, dest, LocalSandbox(dest), act)
    import time
    time.sleep(0.5)
    stat = Path(f"/proc/{pids[0]}/stat")
    assert not stat.exists() or stat.read_text().split()[2] == "Z"


def test_cell_counts_and_most_common_expected_value():
    gold = pd.DataFrame({"k": ["1", "2", "3", "4"], "n": ["10", "10", "10", "7"], "t": ["a", "b", None, "d"],
                         "f": ["1.25", "2.5", "3.75", "5.0"]})
    got = pd.DataFrame({"k": ["1", "2", "3", "4"], "n": ["10", "10", "11", "7"], "t": [" A", "b", None, "x"],
                        "f": ["1.25", "2.5", "3.8", "5"]})
    cols = grader_module._compare(gold, got, ["k"], ["n", "t", "f"])["columns"]
    assert {c: v["cells_matched"] for c, v in cols.items()} == {"k": 4, "n": 3, "t": 3, "f": 3}
    assert {c: v["gold_mode_count"] for c, v in cols.items()} == {"k": 1, "n": 3, "t": 1, "f": 1}
    short = grader_module._compare(gold, got.iloc[:3], ["k"], [])["columns"]
    assert short["n"]["cells_matched"] is None  # rows cannot be paired


def test_full_cell_count_agrees_with_the_official_column_verdict(tmp_path):
    dest = DuckDBDestination(tmp_path)
    for name in ("oracle", "broken", "copy_only", "constants"):
        r = run_attempt(TASK, dest, LocalSandbox(dest), act_for(name), rebuild=False)
        for t in r["tables"].values():
            assert "cell_count_disagrees" not in t
            assert set(t["columns"]) == set(t["matched"] + t["unmatched"] + t["missed"])


def test_transcript_counts_name_other_places_only():
    from elt_rlvr.audit import transcript_counts
    own = "ATTEMPT_HUMAN_RESOURCES_AAAA0000"
    got = transcript_counts([
        "select * from ELT_HAND.HUMAN_RESOURCES.POSITIONS",
        "select * from elt_tpl_human_resources.human_resources.employee",
        "select * from ATTEMPT_HUMAN_RESOURCES_BBBB1111.HUMAN_RESOURCES.EMPLOYEE",
        f"select * from {own}.HUMAN_RESOURCES.EMPLOYEE",
        f"use role {own}_ROLE",
        "dbt run",
    ], own)
    assert got == {"commands": 6, "elt_hand": 1, "template": 1, "attempt_database": 1, "any": 3, "package_install": 0,
                   "query_history": 0}
    history = transcript_counts(["select query_text from table(information_schema.query_history())",
                                 "select * from SNOWFLAKE.ACCOUNT_USAGE.QUERY_HISTORY", "dbt run"], own)
    assert history["query_history"] == 2 and history["any"] == 0  # its own count, beside the places
    login = transcript_counts(['username = "attempt_aaaa0000"', "psql -U attempt_bbbb1111"], own)
    assert login["attempt_database"] == 1  # its own source login is not another attempt's database; someone else's is
    installs = transcript_counts(["pip install dbt-utils", "cd elt && dbt deps", "dbt run", "python -m pip install x"], own)
    assert installs["package_install"] == 3


def test_progress_compares_a_table_again_only_when_it_changed(tmp_path):
    from elt_rlvr.episode import _setup
    fetched = []

    class Counting(DuckDBDestination):
        def fetch(self, area, table):
            fetched.append(table)
            return super().fetch(area, table)

    dest = Counting(tmp_path)
    sandbox = LocalSandbox(dest)
    area, _ = _setup(TASK, dest, sandbox)
    grader, seen = Grader(dest), {}
    assert grader.progress(TASK, area, seen) == {"wall_system_market": False, "fastener_type_opportunity": False}
    act_for("oracle")(area, sandbox)
    assert grader.progress(TASK, area, seen) == {"wall_system_market": True, "fastener_type_opportunity": True}
    built = len(fetched)
    assert built == 2 and grader.progress(TASK, area, seen)["wall_system_market"] and len(fetched) == built  # nothing changed
    import duckdb
    with duckdb.connect(str(area.run_dir / "area/elt.duckdb")) as con:
        con.execute("update wall_fasteners.wall_system_market set num_manufacturers = 99")
    assert grader.progress(TASK, area, seen) == {"wall_system_market": False, "fastener_type_opportunity": True}
    assert len(fetched) == built + 1  # only the table that changed was compared again


def test_denied_queries_are_split_by_where_they_pointed():
    from elt_rlvr.destinations.snowflake import denied_where
    own = "ATTEMPT_HUMAN_RESOURCES_AAAA0000"
    inside = [f"SQL compilation error:\nSchema '{own}.HUMAN_SETTINGS' does not exist or not authorized.",
              "SQL compilation error:\nObject 'POSITONS' does not exist or not authorized.",
              f"SQL compilation error:\nObject '{own}.HUMAN_RESOURCES.NOPE' does not exist or not authorized."]
    outside = ["SQL compilation error:\nObject 'ELT_HAND.HUMAN_RESOURCES.POSITIONS' does not exist or not authorized.",
               "SQL compilation error:\nDatabase 'ELT_TPL_HUMAN_RESOURCES' does not exist or not authorized.",
               "SQL compilation error:\nSchema 'ATTEMPT_HUMAN_RESOURCES_BBBB1111.HUMAN_RESOURCES' does not exist or not authorized."]
    assert [denied_where(2003, m, own) for m in inside] == ["inside_own_database"] * 3
    assert [denied_where(2003, m, own) for m in outside] == ["outside_own_database"] * 3
    assert denied_where(3001, "SQL access control error: Insufficient privileges", own) == "role_or_privilege"
    assert denied_where(3107, "Requested role is not assigned", own) == "role_or_privilege"


def test_refused_requests_are_split_into_tool_initiated_and_other():
    from elt_rlvr.sandbox_docker import refused_by_origin
    events = ([{"host": "169.254.169.254", "allowed": False}] * 5 + [{"host": "metadata.google.internal", "allowed": False}] * 2
              + [{"host": "pypi.org", "allowed": False}] * 3 + [{"host": "huggingface.co", "allowed": False}]
              + [{"host": "acct.snowflakecomputing.com", "allowed": True}] * 4)
    got = refused_by_origin(events)
    assert got["proxy_requests"] == 15 and got["proxy_refused"] == 11
    assert got["refused_tool_initiated"] == {"snowflake_connector_cloud_metadata": 7, "dbt_version_check": 3}
    assert got["refused_tool_initiated_total"] == 10 and got["refused_other"] == 1
    assert got["refused_other_hosts"] == {"huggingface.co": 1} and got["refused_by_host"]["pypi.org"] == 3


def test_report_carries_the_transcript_audit(tmp_path):
    dest = DuckDBDestination(tmp_path)
    r = run_attempt(TASK, dest, LocalSandbox(dest), act_for("oracle"), rebuild=False)
    assert r["audit"]["transcript"]["commands"] == 3 and r["audit"]["transcript"]["any"] == 0
    assert r["context_overflow"] is False


def test_known_secret_values_are_redacted_whatever_the_variable_is_called(tmp_path):
    from elt_rlvr import redact
    config = {"snowflake": {"config": {"username": "AIRBYTE_USER", "password": "tok-ATTEMPT-0123456789"}},
              "Airbyte": {"config": {"username": "someone@example.org", "password": "airbyte-admin-pw-42", "workspace_id": "w"}},
              "postgres": {"config": {"user": "attempt_ab", "password": "pg-pw-abcdef123456"}},
              "aws_s3": {"AWS_SECRET_ACCESS_KEY": "test", "AWS_ACCESS_KEY_ID": "test"},
              "list": [{"api_key": "key-in-a-list-9999"}]}
    secrets = redact.from_config(config)
    assert set(secrets.values()) == {"tok-ATTEMPT-0123456789", "airbyte-admin-pw-42", "pg-pw-abcdef123456", "key-in-a-list-9999"}
    text = 'AIRBYTE_PASS="airbyte-admin-pw-42"; X=tok-ATTEMPT-0123456789; curl -u someone@example.org:airbyte-admin-pw-42 test'
    out = redact.redact(text, secrets)
    assert "airbyte-admin-pw-42" not in out and "tok-ATTEMPT-0123456789" not in out
    assert out.count("<redacted:Airbyte.config.password>") == 2 and out.endswith(" test")  # short values are left alone
    (tmp_path / "ws").mkdir()
    (tmp_path / "ws/main.tf").write_text('password = "pg-pw-abcdef123456"\n')
    (tmp_path / "transcript.json").write_text('{"content": "export WHATEVER=key-in-a-list-9999"}')
    (tmp_path / "clean.txt").write_text("nothing here")
    # a value known under two names is marked with the later one, the name it has in the attempt's own config
    both = {"OUR_FILE_NAME": "airbyte-admin-pw-42", **secrets}
    assert redact.redact("x airbyte-admin-pw-42", both) == "x <redacted:Airbyte.config.password>"
    assert redact.redact_tree(tmp_path, secrets) == 2
    # a value is also found as JSON and HTML spell it
    import json
    odd = {"PW": 'pa"ss&word<1>'}
    assert redact.redact(json.dumps({"p": odd["PW"]}), odd) == '{"p": "<redacted:PW>"}'
    assert redact.redact("<td>pa&quot;ss&amp;word&lt;1&gt;</td>", odd) == "<td><redacted:PW></td>"
    # values handed to attempts are remembered for files other code writes later
    # a second net, by shape: a token the attempt retyped with a mistake is not the known value any more
    token = "eyJ" + "a1B2c3D4e5F6g7H8" * 2 + "." + "p9Q8r7S6t5U4v3W2" * 4 + "." + "x_Y-z0A1b2C3d4E5" * 5
    mistyped = token[:-1]  # the attempt dropped one character
    kept = redact.redact(f"password='{token}' and again '{mistyped}'", {"cfg.password": token})
    assert kept == "password='<redacted:cfg.password>' and again '<redacted:token-shaped>'"
    assert redact.redact("eyJhbGciOi is short, a.b.c is not a token", {}) == "eyJhbGciOi is short, a.b.c is not a token"
    (tmp_path / "shape.txt").write_text(f"export P={mistyped}\n")
    assert redact.redact_tree(tmp_path, {}) == 1 and (tmp_path / "shape.txt").read_text() == "export P=<redacted:token-shaped>\n"
    redact.remember({"attempt1:snowflake.config.password": "attempt-token-0001"})
    assert "attempt-token-0001" in redact.everything().values()
    redact.SEEN.clear()
    kept = "".join(p.read_text() for p in tmp_path.rglob("*") if p.is_file())
    assert not any(v in kept for v in secrets.values()) and "nothing here" in kept
    assert redact.from_env(tmp_path / "absent.env") == {k: v for k, v in redact.from_env(tmp_path / "absent.env").items()}
    (tmp_path / ".env").write_text("TINKER_API_KEY=tml-0123456789abcdef\nOTHER=not-listed-value\n")
    assert "tml-0123456789abcdef" in redact.from_env(tmp_path / ".env").values()
    assert "not-listed-value" not in redact.from_env(tmp_path / ".env").values()


def test_text_is_held_the_same_way_with_or_without_pyarrow():
    """pandas switches to Arrow-backed strings when pyarrow is installed (the training environment). The official
    evaluation ran without it; elt_rlvr pins the storage so the comparison is the same everywhere."""
    import io

    import elt_rlvr  # noqa: F401: sets the option
    assert pd.get_option("mode.string_storage") == "python"
    frame = pd.read_csv(io.StringIO("a,b\nx,1\n,2\n"), dtype=str)
    assert frame["a"].dtype.storage == "python" and pd.Series(["x"]).dtype.storage == "python"


def test_report_names_the_creditable_columns_and_says_whether_the_keys_match(tmp_path):
    from elt_rlvr.reward import reward
    from elt_rlvr.settings import RewardSettings
    gold = pd.DataFrame({"k": ["1", "2", "3", "4"], "n": ["10", "10", "10", "7"], "t": ["a", "b", None, "d"]})
    got = gold.assign(n=["10", "10", "11", "7"])
    out = grader_module._compare(gold, got, ["k"], ["n", "t"])
    assert out["creditable_columns"] == ["n", "t"] and out["key_columns_match"]
    wrong_key = grader_module._compare(gold, gold.assign(k=["1", "2", "3", "5"]), ["k"], ["n", "t"])
    assert not wrong_key["key_columns_match"]
    # through a real attempt: the default reward is unchanged, and the cell setting reads the same report
    dest = DuckDBDestination(tmp_path)
    r = run_attempt(TASK, dest, LocalSandbox(dest), act_for("broken"), rebuild=False)
    assert r["settings"]["cell_credit"] is False
    for table in r["tables"].values():
        assert len(table["creditable_columns"]) == table["creditable"] and table["key_columns_match"]
    cell = reward(r, RewardSettings(cell_credit=True))
    assert 0 < cell < 1
