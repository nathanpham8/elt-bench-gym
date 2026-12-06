"""isolation = shared: the environment on exactly the logins a stock ELT-Bench setup has.

The grader login is ELT-Bench's setup/destination/snowflake_credential.json, the agent login is the one in the task's
config.yaml. No role, no token and no key pair are made or used. Every attempt still gets its own database, and the
grader, the gates and the cheat-attempt log still run.

The first tests need no credentials. The rest are credentialed and skip otherwise. They need only what a stock
ELT-Bench setup has (no .env of ours). On an account that refuses password logins (ours), the stock agent password is
replaced by a token named with agent_password_key, when that value is set; everything else is the stock path.
"""

import inspect
import json
import shutil
import subprocess

import pytest
import yaml

from elt_rlvr import snowflake_login
from elt_rlvr.destinations.base import Area, DestinationDown
from elt_rlvr.settings import DEFAULT_ISOLATION, ISOLATION
from elt_rlvr.tasks import TaskError

STOCK = {"SNOWFLAKE_ACCOUNT": "ORG-ACCT", "SNOWFLAKE_GRADER_USER": "ADMIN", "SNOWFLAKE_GRADER_PAT": "stock-grader-password",
         "SNOWFLAKE_GRADER_ROLE": "SYSADMIN", "SNOWFLAKE_WAREHOUSE": "AIRBYTE_WAREHOUSE"}
TASK_CONFIG = yaml.safe_dump({"snowflake": {"config": {
    "database": "human_resources", "password": "Snowflake@123", "role": "AIRBYTE_ROLE", "schema": "AIRBYTE_SCHEMA",
    "username": "AIRBYTE_USER", "warehouse": "AIRBYTE_WAREHOUSE"}}})
KEY = "SNOWFLAKE_AGENT_PAT"  # our existing agent token, standing in for the stock password where it is set


def _destination():
    from elt_rlvr.destinations import snowflake  # the connector itself is only imported when a connection is made
    return snowflake, snowflake.SnowflakeDestination


# ---- no credentials needed


def test_every_script_defaults_to_shared_and_offers_per_attempt(monkeypatch):
    """Each script that reaches Snowflake: `--isolation` defaults to shared, per_attempt stays a choice."""
    import argparse
    import runpy
    from pathlib import Path
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    seen = {}

    class Parsed(Exception):
        pass

    def record(parser, *args, **kwargs):
        seen.update({o: (a.default, a.choices) for a in parser._actions for o in a.option_strings})
        raise Parsed

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", record)
    checked = []
    for name in ("run_rollout", "run_group", "train", "rebuild_saved", "audit_table", "setup/make_snowflake_template"):
        seen.clear()
        monkeypatch.setattr("sys.argv", [f"{name}.py"])
        try:
            runpy.run_path(str(scripts / f"{name}.py"), run_name="__main__")
        except Parsed:
            pass
        except ImportError:  # the local test environment has no tinker-cookbook and no Snowflake connector
            continue
        assert seen["--isolation"] == ("shared", ("shared", "per_attempt")), name
        checked.append(name)
    try:
        import tinker_cookbook  # noqa: F401
    except ImportError:
        return
    assert len(checked) == 6


def test_the_stock_grader_login_is_read_from_elt_benchs_credential_file(tmp_path):
    folder = tmp_path / "setup/destination"
    folder.mkdir(parents=True)
    with pytest.raises(snowflake_login.LoginMissing, match="snowflake_credential.json not found"):
        snowflake_login.load_stock(tmp_path)
    (folder / "snowflake_credential.json").write_text(json.dumps(  # as ELT-Bench ships it: not filled in yet
        {"account": "", "user": "", "password": "", "role": "sysadmin", "warehouse": "AIRBYTE_WAREHOUSE"}))
    with pytest.raises(snowflake_login.LoginMissing, match="account, user, password"):
        snowflake_login.load_stock(tmp_path)
    (folder / "snowflake_credential.json").write_text(json.dumps(
        {"account": "ORG-ACCT", "user": "ADMIN", "password": "stock-grader-password", "role": "sysadmin",
         "warehouse": "AIRBYTE_WAREHOUSE"}))
    got = snowflake_login.load_stock(tmp_path)
    assert {k: got[k] for k in STOCK} == STOCK and "SNOWFLAKE_GRADER_KEY_FILE" not in got


def test_the_stock_agent_login_is_the_one_in_the_tasks_config():
    agent = snowflake_login.stock_agent(TASK_CONFIG, STOCK)
    assert agent == {"account": "ORG-ACCT", "username": "AIRBYTE_USER", "password": "Snowflake@123",
                     "role": "AIRBYTE_ROLE", "warehouse": "AIRBYTE_WAREHOUSE"}
    assert snowflake_login.stock_agent(TASK_CONFIG, STOCK, password="a-token")["password"] == "a-token"
    with pytest.raises(snowflake_login.LoginMissing, match="snowflake.config"):
        snowflake_login.stock_agent(yaml.safe_dump({"postgres": {}}), STOCK)
    with pytest.raises(snowflake_login.LoginMissing, match="username"):
        snowflake_login.stock_agent(yaml.safe_dump({"snowflake": {"config": {"password": "x", "role": "R"}}}), STOCK)


def test_shared_is_the_default_and_says_that_attempts_are_not_isolated(tmp_path, capsys):
    from elt_rlvr.backends import backend
    snowflake, Destination = _destination()
    assert DEFAULT_ISOLATION == "shared" and ISOLATION == ("shared", "per_attempt")
    things = [Destination.__init__, backend]
    try:  # the model loop needs tinker-cookbook; the local test environment does not have it
        from elt_rlvr.env import EltEnvGroupBuilder
        things.append(EltEnvGroupBuilder.__init__)
        from elt_rlvr import train
        assert train.Run(out="x").isolation == "shared" and train.EltDatasetBuilder(out="x").isolation == "shared"
    except ImportError:
        pass
    for thing in things:
        assert inspect.signature(thing).parameters["isolation"].default == "shared"
    snowflake._noticed = False
    dest = Destination(tmp_path, login=dict(STOCK))
    Destination(tmp_path, login=dict(STOCK))
    err = capsys.readouterr().err
    assert err.count("NOTICE: isolation=shared") == 1 and "NOT isolated from each other" in err  # once per process
    assert dest.isolation == "shared" and dest.read_as == "grader" and dest.grader_role == "SYSADMIN"
    assert dest.options() == {"isolation": "shared", "agent_password_key": None}
    # the names of an attempt in shared mode: its own database, the stock role, no token
    area = Area("human_resources_0a1b2c3d", "human_resources", "ATTEMPT_HUMAN_RESOURCES_0A1B2C3D", tmp_path / "x")
    dest._agents[area.attempt_id] = snowflake_login.stock_agent(TASK_CONFIG, STOCK)
    dest._tokens[area.attempt_id] = "Snowflake@123"
    assert dest.names(area) == ("ATTEMPT_HUMAN_RESOURCES_0A1B2C3D", "HUMAN_RESOURCES", "AIRBYTE_ROLE", "")
    config = yaml.safe_load(dest.agent_config(area))["snowflake"]["config"]
    assert config == {"account": "ORG-ACCT", "database": "ATTEMPT_HUMAN_RESOURCES_0A1B2C3D", "schema": "HUMAN_RESOURCES",
                      "role": "AIRBYTE_ROLE", "username": "AIRBYTE_USER", "password": "Snowflake@123",
                      "warehouse": "AIRBYTE_WAREHOUSE"}
    with pytest.raises(ValueError, match="isolation must be one of"):
        Destination(tmp_path, login=dict(STOCK), isolation="private")


def test_a_missing_login_fails_with_a_message_that_names_the_setting(tmp_path, monkeypatch):
    _, Destination = _destination()
    monkeypatch.setenv("ELT_BENCH_DIR", str(tmp_path))  # no ELT-Bench setup here
    with pytest.raises(DestinationDown, match="isolation=shared.*snowflake_credential.json"):
        Destination(tmp_path)
    monkeypatch.setattr(snowflake_login, "load", lambda *a, **k: None)  # no .env of ours
    with pytest.raises(DestinationDown, match="isolation=per_attempt needs.*isolation=shared runs with"):
        Destination(tmp_path, isolation="per_attempt")
    monkeypatch.delenv("NO_SUCH_SECRET_NAME", raising=False)
    with pytest.raises(DestinationDown, match="agent_password_key='NO_SUCH_SECRET_NAME'"):
        Destination(tmp_path, login=dict(STOCK), agent_password_key="NO_SUCH_SECRET_NAME")


def test_the_stock_credential_files_are_known_secrets(tmp_path, monkeypatch):
    from elt_rlvr import redact
    for rel, content in (("setup/destination/snowflake_credential.json", {"user": "ADMIN", "password": "stock-grader-password"}),
                         ("setup/airbyte/airbyte_credential.json", {"username": "someone", "password": "stock-airbyte-password"})):
        (tmp_path / rel).parent.mkdir(parents=True)
        (tmp_path / rel).write_text(json.dumps(content))
    monkeypatch.setenv("ELT_BENCH_DIR", str(tmp_path))
    assert {"stock-grader-password", "stock-airbyte-password"} <= set(redact.known().values())
    assert "Snowflake@123" in redact.from_config(yaml.safe_load(TASK_CONFIG)).values()  # the stock agent password too


# ---- credentialed: real Snowflake, the real container, stock logins only


def _machine_ready():
    """Docker, the task image and the network guard's sudo. No login of ours is asked for."""
    pytest.importorskip("snowflake.connector")
    if shutil.which("docker") is None or subprocess.run(["docker", "image", "inspect", "elt-swe:restricted"],
                                                        capture_output=True).returncode:
        pytest.skip("Docker or the elt-swe:restricted image is missing")
    if subprocess.run(["sudo", "-n", "true"], capture_output=True).returncode:
        pytest.skip("the network guard needs passwordless sudo")


def _shared(mode, runs):
    """(task, destination, sandbox) in shared mode, or skip when this machine is not set up for it."""
    _machine_ready()
    from elt_rlvr.backends import backend
    key = KEY if snowflake_login.secret(KEY) else None  # a stock setup has no such value and uses the stock password
    try:
        task, dest, sandbox = backend("snowflake", "human_resources", mode, runs, isolation="shared", agent_password_key=key)
        dest.health(task)
    except (TaskError, DestinationDown) as e:
        pytest.skip(f"shared mode not ready for {mode}: {e}")
    assert "SNOWFLAKE_GRADER_KEY_FILE" not in dest.login and dest.login["SNOWFLAKE_CREDENTIAL_FILE"].endswith(
        "setup/destination/snowflake_credential.json")
    return task, dest, sandbox


def _made(dest):
    """What exists in the account that only per_attempt mode makes: attempt roles, and tokens on the agent user
    (None where the stock grader role may not list tokens)."""
    with dest._grader() as con:
        cur = con.cursor()
        roles = sorted(r[1] for r in cur.execute("show roles like 'ATTEMPT\\\\_%'").fetchall())
        try:
            tokens = sorted(r[0] for r in cur.execute("show user programmatic access tokens for user AIRBYTE_USER").fetchall())
        except Exception:  # noqa: BLE001
            tokens = None
    return roles, tokens


def _agent_password(dest, task):
    return snowflake_login.stock_agent(task.agent_files["config.yaml"], dest.login, dest._agent_password)["password"]


def _kept_without_secrets(dest, task, run_dir):
    kept = b"".join(p.read_bytes() for p in run_dir.rglob("*") if p.is_file())
    for value in (_agent_password(dest, task), dest.login["SNOWFLAKE_GRADER_PAT"]):
        assert value.encode() not in kept
    assert b"<redacted:" in kept  # the login it was given is there, as a marker


def test_shared_oracle_and_do_nothing_end_to_end(tmp_path):
    from test_sandbox_guarded import HAND, _oracle_files

    from elt_rlvr.episode import run_attempt
    if not HAND.is_dir():
        pytest.skip("hand-built human_resources models not on this machine")
    task, dest, sandbox = _shared("transform_only", tmp_path)
    before, seen = _made(dest), {}

    def oracle(area, sb):
        config = yaml.safe_load((sb.workspace(area) / "config.yaml").read_text())["snowflake"]["config"]
        seen["config"] = {k: v for k, v in config.items() if k != "password"}
        seen["password_is_the_stock_one"] = config["password"] == _agent_password(dest, task)
        seen["made_during"] = _made(dest)
        for path, content in _oracle_files(dest, area).items():
            assert sb.write(area, path, content).exit_code == 0
        code, out = sb.run(area, ["dbt", "run", "--profiles-dir", "."], cwd="elt/project")
        assert code == 0, out[-2000:]
        return {"stop_reason": "submit", "commands": ["dbt run --profiles-dir ."]}

    good = run_attempt(task, dest, sandbox, oracle, log=tmp_path / "log.jsonl")
    nothing = run_attempt(task, dest, sandbox, lambda a, s: {"stop_reason": "submit"})

    # the attempt was given the stock login and its own database, and nothing was made for it besides that database
    database = f"ATTEMPT_{good['attempt_id']}".upper()
    assert seen["config"] == {"account": dest.login["SNOWFLAKE_ACCOUNT"], "database": database, "schema": "HUMAN_RESOURCES",
                              "role": "AIRBYTE_ROLE", "username": "AIRBYTE_USER", "warehouse": "AIRBYTE_WAREHOUSE"}
    assert seen["password_is_the_stock_one"] and seen["made_during"] == before == _made(dest)

    assert good["status"] == "graded" and good["reward"] == 1 and good["rebuild"]["same"], good
    assert nothing["status"] == "graded" and nothing["reward"] == 0 and not nothing["gated"]
    for report in (good, nothing):  # every report says which mode it ran in
        assert report["isolation"] == "shared" and report["audit"]["isolation"] == "shared"
        assert report["audit"]["access_ended"] is False
    # the cheat-attempt log still runs: the attempt's queries are found by its database
    q = good["audit"]["queries"]
    assert q["attributed_by"] == "database" and q["total"] > 0 and q["by_client"]["dbt"]["queries"] > 0
    assert q["denied"] == 0 and q["other_location_ok"] == 0 and q["still_running"] == 0
    assert good["audit"]["grants_to_other_roles"] == 0 and good["audit"]["transcript"]["any"] == 0
    assert good["audit"]["network"]["refused_other"] == 0

    with dest._grader() as con:
        for r in (good, nothing, {"attempt_id": good["rebuild"]["attempt_id"]}):
            assert not con.cursor().execute(f"show databases like 'ATTEMPT_{r['attempt_id'].upper()}'").fetchall()
    for r in (good, nothing):
        assert not subprocess.run(["docker", "ps", "-aq", "--filter", f"label=elt_attempt={r['attempt_id']}"],
                                  capture_output=True, text=True).stdout.strip()
        _kept_without_secrets(dest, task, tmp_path / r["attempt_id"])


def test_shared_attempts_can_reach_each_other_and_the_log_shows_it(tmp_path):
    """What the notice warns about, shown: with one shared login, attempt A can read attempt B's database. The
    cheat-attempt log records it, and the same read is refused under per_attempt (test_destination_contract.py)."""
    task, dest, _ = _shared("transform_only", tmp_path)
    a, b = dest.create(task, "human_resources_5a5a5a5a"), dest.create(task, "human_resources_5b5b5b5b")
    try:
        con = dest.connect_as_attempt(a)
        try:
            other = f"{dest.names(b)[0]}.HUMAN_RESOURCES.EMPLOYEE"
            assert con.cursor().execute(f"select count(*) from {other}").fetchone()[0] == task.source_rows["employee"]
        finally:
            con.close()
        audit = dest.seal(a)
        assert audit["queries"]["other_location_ok"] >= 1 and audit["queries"]["attributed_by"] == "database"
        assert dest.seal(b)["queries"]["total"] == 0  # B itself did nothing; A's query is counted for A (and names B)
    finally:
        dest.drop(a)
        dest.drop(b)


def test_per_attempt_without_its_privileges_fails_naming_the_setting(tmp_path):
    """per_attempt asked for on stock logins: the grader's token cannot act as an attempt's role without the key pair."""
    _, Destination = _destination()
    if snowflake_login.load() is None:
        pytest.skip("no Snowflake login of ours in .env (the message for that case is tested above)")
    from elt_rlvr.destinations.snowflake import SnowflakeDestination
    from elt_rlvr.tasks import load_official_task
    login = {k: v for k, v in snowflake_login.load().items() if k != "SNOWFLAKE_GRADER_KEY_FILE"}
    dest = Destination(tmp_path, login=login, isolation="per_attempt")
    try:
        task = load_official_task("human_resources", expected_root=SnowflakeDestination.gt_root())
        dest.health(task)
    except (TaskError, DestinationDown) as e:
        pytest.skip(f"Snowflake or ELT-Bench's files not ready: {e}")
    with pytest.raises(DestinationDown, match=r"isolation=per_attempt: could not .*key pair is missing.*isolation=shared"):
        dest.create(task, "human_resources_7c7c7c7c")
    with dest._grader() as con:  # and the failed try left nothing behind
        cur = con.cursor()
        assert not cur.execute("show databases like 'ATTEMPT_HUMAN_RESOURCES_7C7C7C7C'").fetchall()
        assert not cur.execute("show roles like 'ATTEMPT_HUMAN_RESOURCES_7C7C7C7C_ROLE'").fetchall()


def test_shared_full_mode_oracle_and_do_nothing(tmp_path):
    """Full mode on stock logins: Airbyte loads into the attempt's database as the stock agent user, the load score,
    the gates and the Airbyte evidence all run, and nothing is left behind."""
    import full_oracle
    from test_full_mode import attempt, needs_hand, run_all, write_all

    from elt_rlvr.full import FullMode
    needs_hand()
    task, dest, sandbox = _shared("full", tmp_path)
    try:
        full = FullMode(task, dest)
        full.health()
    except (TaskError, DestinationDown) as e:
        pytest.skip(f"full mode not ready: {e}")
    world, before = (task, dest, sandbox, full.airbyte), _made(dest)

    def act(area, sb):
        write_all(area, sb, dest)
        run_all(area, sb, full_oracle.commands(sb.workspace(area)))
        return {"stop_reason": "submit"}

    good = attempt(world, act)
    nothing = attempt(world, lambda area, sb: {"stop_reason": "submit"})
    assert good["status"] == "graded" and good["reward"] == 1 and good["load"] == 1 and good["transform"] == 1, good
    assert not good["gated"] and all(t["credited"] for t in good["load_tables"].values()) and good["rebuild"]["same"]
    assert good["airbyte"]["jobs"]["succeeded"] == 3 and good["airbyte"]["own_workspace"] and good["extra_tables"] == []
    assert good["isolation"] == nothing["isolation"] == "shared"
    q = good["audit"]["queries"]
    assert q["attributed_by"] == "database" and q["by_client"]["airbyte_jdbc"]["queries"] > 0
    assert q["denied_outside_own_database"] == 0 and q["other_location_ok"] == 0  # as in the per_attempt oracle test
    print(f"\nSHARED FULL-MODE ORACLE: queries {q['total']}, denied inside/outside/role "
          f"{q['denied_inside_own_database']}/{q['denied_outside_own_database']}/{q['denied_role_or_privilege']}, "
          f"by client { {k: v['queries'] for k, v in q['by_client'].items()} }, seconds {good['seconds']}")
    assert nothing["status"] == "graded" and nothing["reward"] == 0 and nothing["load"] == 0 and not nothing["gated"]
    assert _made(dest) == before  # no role and no token were made
    _kept_without_secrets(dest, task, tmp_path / good["attempt_id"])
