"""Prompts, network allow-list and full-mode task files. Needs only the ELT-Bench clone: no credentials, no cookbook."""

import json
import shutil
from pathlib import Path

import pytest

from elt_rlvr import prompts
from elt_rlvr.network import build_policy
from elt_rlvr.tasks import REPO, FULL_ALLOWED, TaskError, load_official_task


class Snowflake:  # the two things prompts need from a destination, without a login
    display_name = "Snowflake"

    def adapt_prompt(self, text):
        from elt_rlvr.elt_bench import common
        return common("warehouse").adapt_prompt(text, "snowflake")


def test_the_committed_list_of_prompt_changes_matches_the_code():
    assert (REPO / "docs/prompt_changes.md").read_text() == prompts.changes_markdown()


@pytest.mark.parametrize("mode", ["transform_only", "full"])
def test_prompts_name_our_tools_and_keep_the_rest_of_elt_bench(mode):
    system = prompts.system_prompt(mode, Snowflake(), "elt-attempt-x", "elt-swe:restricted", "elt-docker_elt_network")
    user = prompts.user_prompt(mode, Snowflake(), "human_resources")
    for tool in ("bash", "write_file", "submit"):
        assert f"  - {tool}: " in system
    assert "Glob / Grep" not in system and "{" not in system and "  - Bash:" not in system
    assert "RESULT:" not in user and user.rstrip().endswith("call the `submit` tool.")
    assert "the model API" not in system and "restricted to the task's declared services" in system
    assert "Databricks" not in system + user and "Snowflake" in system  # ELT-Bench's own adapt_prompt
    assert "`human_resources`" in user and "/workspace/config.yaml" in user
    assert "elt-attempt-x" in system and "elt-swe " in system and "`elt-docker_elt_network`" in system
    if mode == "full":
        assert "Trigger All Sync Jobs" in user and "Stage 1" in user
    else:
        assert "Airbyte" not in user and "reload the source tables" in user
    without_guard = prompts.system_prompt(mode, Snowflake(), "x", "none", None)
    assert "Network access is restricted" not in without_guard


def test_a_changed_original_is_refused_not_passed_through(monkeypatch):
    real = prompts._originals()
    monkeypatch.setattr(prompts, "_originals", lambda: {**real, "task_full": real["task_full"].replace("RESULT:", "OUTCOME:")})
    with pytest.raises(TaskError, match="no longer has the shape"):
        prompts.user_prompt("full", Snowflake(), "x")
    monkeypatch.setattr(prompts, "_originals", lambda: {**real, "system_full": real["system_full"].replace("  - Bash: ", "  - Shell: ")})
    with pytest.raises(TaskError, match="no longer has the shape"):
        prompts.system_prompt("full", Snowflake(), "c", "i", None)


CONFIG = {"Airbyte": {"config": {"server_url": "http://airbyte-abctl-control-plane:80/api/public/v1/"}},
          "postgres": {"config": {"host": "elt-postgres", "port": 5432}},
          "aws_s3": {"AWS_ENDPOINT_URL": "http://elt-localstack:4566"},
          "flat_files": [{"path": "https://drive.google.com/uc?export=download&id=x"}],
          "snowflake": {"config": {}}}
WAREHOUSE = [("acct.snowflakecomputing.com", 443), ("ocsp.snowflakecomputing.com", 80)]


def test_transform_only_allows_the_warehouse_and_nothing_else():
    p = build_policy(CONFIG, "transform_only", WAREHOUSE)
    assert p.http_endpoints == sorted(WAREHOUSE) and p.direct_tcp_endpoints == []


def test_full_mode_adds_listed_services_but_no_flat_file_host_and_no_model_api():
    p = build_policy(CONFIG, "full", WAREHOUSE)
    assert set(p.http_endpoints) == {*WAREHOUSE, ("airbyte-abctl-control-plane", 80), ("elt-localstack", 4566)}
    assert p.direct_tcp_endpoints == [("elt-postgres", 5432)]
    assert not [h for h, _ in p.http_endpoints if "google" in h or "anthropic" in h or "openai" in h or "tinker" in h]


def test_full_mode_task_files_leave_out_the_credential_file(tmp_path):
    """A stand-in ELT-Bench tree built from our own task, with a credential file placed where ELT-Bench generates one."""
    wf, name = REPO / "tasks/wall_fasteners", "wall_fasteners"
    root = tmp_path / "bench"
    task_dir, inputs = root / "elt-bench/snowflake" / name, root / "inputs" / name
    task_dir.mkdir(parents=True)
    (inputs / "documentation").mkdir(parents=True)
    (inputs / "elt").mkdir()
    shutil.copytree(wf / "agent/schemas", inputs / "schemas")
    shutil.copy(wf / "agent/data_model.yaml", inputs / "data_model.yaml")
    (inputs / "config.yaml").write_text("snowflake:\n  config:\n    database: x\nAirbyte:\n  config:\n    username: someone\n")
    (inputs / "documentation/connection.md").write_text("doc")
    (inputs / "elt/main.tf").write_text("terraform {}")
    (inputs / "elt/terraform.tfstate").write_text("{}")  # not on the allow-list
    (inputs / "check_job_status.py").write_text("print(1)")
    (inputs / "snowflake_credential.json").write_text(json.dumps({"password": "GRADER-SECRET"}))
    (root / "evaluation/sql").mkdir(parents=True)
    shutil.copytree(wf / "grader/sql" / name, root / "evaluation/sql" / name)
    shutil.copy(wf / "grader/sort_key.json", root / "evaluation/sort_key.json")
    shutil.copy(wf / "grader/table.json", root / "evaluation/table.json")
    shutil.copytree(wf / "grader/gt_duckdb", root / "ground_truth/gt_snowflake" / name)
    task = load_official_task(name, root=root, mode="full")
    assert sorted(task.agent_files) == sorted([
        "check_job_status.py", "config.yaml", "data_model.yaml", "documentation/connection.md", "elt/main.tf",
        *(f"schemas/{f.name}" for f in (wf / "agent/schemas").iterdir())])
    assert b"GRADER-SECRET" not in b"".join(task.agent_files.values())
    assert set(FULL_ALLOWED) >= {"documentation", "elt/main.tf", "check_job_status.py"}
    shutil.rmtree(root / "inputs")
    with pytest.raises(TaskError, match="generated inputs"):
        load_official_task(name, root=root, mode="full")
