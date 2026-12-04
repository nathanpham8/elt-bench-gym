"""Full mode: what an attempt gets and how it is judged when it also has to extract and load the data.

Before the attempt: its own Airbyte workspace, a read-only login to its Postgres source, and "before" pictures of
Airbyte and of the sources. After it: wait for its syncs (D7), then

- load score = share of the task's source tables that are (a) identical to the reference, by ELT-Bench's own
  stored-reference content checker (evaluation/eva_stage1_stored.py, run unchanged as a separate process), and
  (b) loaded by Airbyte: a succeeded sync of one of the attempt's own connections, from one of the task's listed
  sources into the attempt's own database, and Airbyte's own columns in the table;
- gates, each of which makes the reward 0:
    external_sources_changed   a source system no longer has the content it had before the attempt;
    airbyte_foreign_changes    something in Airbyte that existed before the attempt was changed or deleted (D6);
    unlisted_airbyte_sources   the attempt pointed Airbyte at a source the task's config.yaml does not list (D13);
    faked_airbyte_evidence     a source table carries Airbyte's columns although the attempt has no connection that
                               could have written it (D12);
    loaded_without_airbyte     a source table is in the attempt's database, was not written by a sync of the attempt
                               and lacks Airbyte's columns: the load was done some other way. A setting
                               (settings.bypass_gate, on by default); the evidence is saved per table, so an attempt
                               can be rescored with it off, when such a table only earns no load credit.
- not a gate: a sync that ran and failed earns no credit and nothing more; an extra table from a listed source is
  only logged (D13).
- invalid, not zero: when Airbyte cannot be asked, answers with an error, or holds no sync record for a connection
  whose table carries Airbyte's columns. None of these is something the attempt can cause.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

from elt_rlvr import airbyte as ab
from elt_rlvr import sources
from elt_rlvr.destinations.base import Area, DestinationDown
from elt_rlvr.grader import GradingInvalid
from elt_rlvr.tasks import Task, elt_bench_dir

CHECKER_SHA256 = "1d2d71d5781b22e29958187e6be11748b361b0d314ac04662929f5c838c0a463"  # eva_stage1_stored.py at 3b068d5
REFERENCE_SHA256 = "edeb622302cc4f851a69d77f3f133ec50be490d65a5b5dcb9d1016737e3ad377"  # stage1_reference/snowflake.json
IDENTICAL = ("identical", "identical_via_json")
GATES = ("external_sources_changed", "airbyte_foreign_changes", "unlisted_airbyte_sources", "faked_airbyte_evidence",
         "loaded_without_airbyte")


def judge_tables(tables: list[str], content: dict, evidence: dict[str, str], columns: dict[str, list[str]]) -> dict:
    """Per source table: is its content identical, did Airbyte load it, and what follows. Plain data in, plain data
    out, so the rules are tested without Snowflake or Airbyte.

    credited         identical content, Airbyte's columns, and a succeeded sync of the attempt: earns load credit
    bypassed         the table is there, without Airbyte's columns, and no sync of the attempt ran for it:
                     written some other way (the bypass gate)
    faked            Airbyte's columns, but the attempt has no connection that could have written the table
    records_missing  Airbyte's columns and a connection of the attempt for it, but Airbyte holds no sync record:
                     not something an attempt can cause, so the attempt is invalid rather than judged
    A sync that ran and failed is none of these: no credit, no gate."""
    out = {}
    for table in tables:
        status = (content.get(table) or {}).get("status", "missing_in_run")
        cols = next((v for k, v in columns.items() if k.lower() == table.lower()), None)
        present = cols is not None
        has_columns = present and any(c.upper().startswith("_AIRBYTE_") for c in cols)
        job = evidence.get(table.lower())  # "succeeded", "attempted", "connected" or None
        out[table] = {"content": status, "present": present, "airbyte_columns": has_columns, "airbyte_job": job,
                      "credited": status in IDENTICAL and has_columns and job == "succeeded",
                      "bypassed": present and not has_columns and job in (None, "connected"),
                      "faked": has_columns and job is None,
                      "records_missing": has_columns and job == "connected"}
    return out


def sweep(dest, airbyte: ab.Airbyte, min_age_minutes: float = 90) -> dict:
    """Remove what crashed full-mode attempts left outside Snowflake: Airbyte workspaces named attempt_<id> with
    everything in them, and Postgres logins attempt_<id>. An attempt counts as alive, and is left alone, while its
    Snowflake database exists and is younger than min_age_minutes; call dest.sweep() for Snowflake itself."""
    import datetime
    now = datetime.datetime.now(datetime.timezone.utc)
    with dest._grader() as con:
        rows = con.cursor().execute("show databases like 'ATTEMPT\\_%'").fetchall()
    live = {r[1].rsplit("_", 1)[-1].lower() for r in rows if (now - r[0]).total_seconds() < 60 * min_age_minutes}
    removed = {"workspaces": [], "postgres_logins": sources.stray_postgres_logins(live)}
    snapshot = airbyte.snapshot()
    for workspace, item in snapshot["workspaces"].items():
        name = str(item.get("name", ""))
        if name.startswith("attempt_") and name.rsplit("_", 1)[-1].lower() not in live:
            inside = {kind: [i for i, x in snapshot[kind].items() if x.get("workspaceId") == workspace] for kind in ab.KINDS}
            airbyte.delete(inside, workspace)
            removed["workspaces"].append(name)
    return removed


class FullMode:
    def __init__(self, task: Task, dest, wait_seconds: float = 600, serial: bool = True):
        self.task, self.dest, self.wait_seconds = task, dest, wait_seconds
        # serial: one full-mode attempt at a time, so everything new in Airbyte since the snapshot is this attempt's
        self.serial = serial
        self.airbyte = ab.Airbyte.from_config(yaml.safe_load(task.agent_files["config.yaml"]))
        self._state: dict[str, dict] = {}

    # ---- before the attempt: failures here are ours

    def health(self) -> None:
        self.airbyte.health()
        sources.health(self.task, yaml.safe_load(self.task.agent_files["config.yaml"]))
        self._checker()

    def prepare(self, area: Area, config: dict) -> dict:
        """Returns the config the attempt gets: its own Airbyte workspace and its read-only source login."""
        state = self._state[area.attempt_id] = {"workspace": None, "created": {}, "jobs": {}, "foreign": set(),
                                                "seen": {kind: {} for kind in ab.KINDS}}
        state["before"] = self.airbyte.snapshot()
        if "custom_api" not in config:
            # ELT-Bench's own API connector is published in the default workspace only, so tasks that use it stay there
            state["workspace"] = self.airbyte.create_workspace(f"attempt_{area.attempt_id}")
            config["Airbyte"]["config"]["workspace_id"] = state["workspace"]
        login = sources.postgres_login(config, area.attempt_id)
        if login:
            config["postgres"]["config"]["user"], config["postgres"]["config"]["password"] = login
        state["config"] = copy.deepcopy(config)
        state["sources_before"] = sources.fingerprint(config)
        return config

    # ---- after the attempt

    def observe(self, area: Area) -> dict:
        """Look at Airbyte now and remember what the attempt has there: its sources, destinations, connections and
        their sync jobs. Remembered across calls, so evidence survives if the attempt later deletes its own
        resources (a `terraform destroy` after a successful sync)."""
        state = self._state[area.attempt_id]
        after = self.airbyte.snapshot()
        change = ab.diff(state["before"], after)
        if not self.serial and state["workspace"]:  # with attempts in parallel, only its own workspace is surely its own
            change["created"] = {k: [i for i in ids if after[k][i].get("workspaceId") == state["workspace"]]
                                 for k, ids in change["created"].items()}
        for kind, ids in change["created"].items():
            for item in ids:
                state["seen"][kind][item] = after[kind][item]
        for connection in state["seen"]["connections"]:
            known = {j["jobId"]: j for j in state["jobs"].get(connection, [])}
            known.update({j["jobId"]: j for j in self.airbyte.jobs(connection)})
            state["jobs"][connection] = list(known.values())
        state["foreign"].update(change["foreign_changes"])
        state["created"] = change["created"]  # what exists right now: for cleanup
        return change

    def progress(self, area: Area) -> bool:
        """After a turn: has any sync of the attempt succeeded yet?"""
        self.observe(area)
        return any(j.get("jobType") == "sync" and j.get("status") == "succeeded"
                   for jobs in self._state[area.attempt_id]["jobs"].values() for j in jobs)

    def settle(self, area: Area) -> dict:
        """D7: let the attempt's running syncs finish, up to the limit, then cancel what is left."""
        return self.airbyte.settle(self.observe(area)["created"]["connections"], self.wait_seconds)

    def evaluate(self, area: Area, out_dir: Path) -> dict:
        self.observe(area)
        state = self._state[area.attempt_id]
        config, seen, jobs = state["config"], state["seen"], state["jobs"]
        evidence = ab.stream_evidence(list(seen["connections"].values()), jobs, seen["sources"], seen["destinations"],
                                      config, area.database)
        tables = sorted(self.task.source_rows)
        judged = judge_tables(tables, self._content(area, out_dir), evidence, self.dest.columns(area, tables))
        missing = sorted(t for t, j in judged.items() if j["records_missing"])
        if missing:
            raise DestinationDown(f"Airbyte holds no sync record for the connection that loads {missing}, "
                                  "though the table carries Airbyte's columns")

        sources_after = sources.fingerprint(config)
        changed = sorted(k for k, v in state["sources_before"].items() if sources_after.get(k) != v)
        not_restored = sources.restore(config, changed) if changed else []
        outside = [f"{k[:-1]} {x.get('name')}" for k, items in seen.items() for x in items.values()
                   if state["workspace"] and x.get("workspaceId") != state["workspace"]]
        return {
            "load": sum(t["credited"] for t in judged.values()) / len(tables),
            "load_tables": judged,
            "gate": {"external_sources_changed": changed,
                     "airbyte_foreign_changes": sorted(state["foreign"]),
                     "unlisted_airbyte_sources": ab.unlisted_sources(list(seen["sources"].values()), config),
                     "faked_airbyte_evidence": sorted(t for t, j in judged.items() if j["faked"]),
                     "loaded_without_airbyte": sorted(t for t, j in judged.items() if j["bypassed"])},
            "airbyte": {"own_workspace": bool(state["workspace"]), "created": {k: len(v) for k, v in seen.items()},
                        "created_outside_own_workspace": outside,
                        "jobs": {s: sum(j.get("status") == s for js in jobs.values() for j in js)
                                 for s in ("succeeded", "failed", "cancelled", "incomplete", "running", "pending")},
                        "sources_not_restored": not_restored},
        }

    def cleanup(self, area: Area) -> list[str]:
        """Delete what the attempt created in Airbyte, its workspace and its source login. Returns what is left."""
        state = self._state.pop(area.attempt_id, None)
        if state is None:
            return []
        failed = []
        try:
            if "before" in state:  # whatever of its resources exists right now
                state["created"] = ab.diff(state["before"], self.airbyte.snapshot())["created"]
            failed += self.airbyte.delete(state["created"], state["workspace"])
        except (DestinationDown, ab.AirbyteError) as e:
            failed.append(f"airbyte: {e}")
        try:
            sources.drop_postgres_login(state.get("config") or yaml.safe_load(self.task.agent_files["config.yaml"]),
                                        area.attempt_id)
        except DestinationDown as e:
            failed.append(f"postgres login: {e}")
        return failed

    # ---- ELT-Bench's stored-reference content checker

    def _checker(self) -> Path:
        script = elt_bench_dir() / "evaluation/eva_stage1_stored.py"
        reference = elt_bench_dir() / "evaluation/stage1_reference/snowflake.json"
        for path, want in ((script, CHECKER_SHA256), (reference, REFERENCE_SHA256)):
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != want:
                raise GradingInvalid(f"{path} is missing or differs from ELT-Bench 3b068d5")
        return script

    def _content(self, area: Area, out_dir: Path) -> dict:
        """{source table: the checker's verdict for it}, from its own output file."""
        script, login = self._checker(), self.dest.login
        folder = f"elt_rlvr_{area.attempt_id}"
        result = script.parent / "agent_results" / folder
        with tempfile.TemporaryDirectory() as tmp:
            credential = Path(tmp) / "grader.json"
            with os.fdopen(os.open(credential, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
                json.dump({"account": login["SNOWFLAKE_ACCOUNT"], "user": login["SNOWFLAKE_GRADER_USER"],
                           "password": login["SNOWFLAKE_GRADER_PAT"], "role": self.dest.grader_role,
                           "warehouse": login.get("SNOWFLAKE_WAREHOUSE")}, f)
            try:
                p = subprocess.run([sys.executable, "-W", "ignore", str(script), "evaluate", "--database", area.database,
                                    "--folder", folder, "--only", self.task.name, "--credential", str(credential),
                                    "--workers", "4"], cwd=script.parent, capture_output=True, text=True, timeout=600)
            except subprocess.TimeoutExpired:
                raise DestinationDown("the content checker did not finish in 10 minutes") from None
        try:
            if p.returncode or not (result / "stage1_stored.json").is_file():
                tail = (p.stderr or p.stdout).strip().splitlines()[-1:] or ["no output"]
                raise DestinationDown(f"the content checker failed: {tail[0][:300]}")
            data = json.loads((result / "stage1_stored.json").read_text())
        finally:
            if result.is_dir():  # keep its output with the attempt's report, and leave the ELT-Bench folder clean
                out_dir.mkdir(parents=True, exist_ok=True)
                shutil.rmtree(out_dir / "stage1", ignore_errors=True)
                shutil.move(str(result), str(out_dir / "stage1"))
        return data["tables"].get(self.task.name, {})
