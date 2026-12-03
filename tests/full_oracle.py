"""A scripted full-mode attempt on human_resources, built from the hand-made Terraform and dbt files in ~/work/hand.

Those files are an official-task solution and never enter this repository: they are read at run time, and the tests
that use them skip when they are absent. Only the substitutions needed to point them at one attempt's own area are
here: the Airbyte address inside the Docker network, the attempt's workspace, database, role and token, and its
read-only Postgres login.
"""

import json
import re
from pathlib import Path

import yaml

HAND = Path.home() / "work/hand/human_resources"
TERRAFORM = HAND / "elt/main.tf"
MODELS = HAND / "dbt/models"


def available() -> bool:
    return TERRAFORM.is_file() and MODELS.is_dir()


def _block(text: str, resource: str, changes: dict[str, str]) -> str:
    """Within one Terraform resource block, set `key = "value"` fields."""
    start = text.index(f'resource "{resource}"')
    end = text.index("\nresource ", start + 1) if "\nresource " in text[start + 1:] else len(text)
    block = text[start:end]
    for key, value in changes.items():
        block, n = re.subn(rf'(\n\s*{key}\s*=\s*)"[^"]*"', lambda m: f'{m.group(1)}"{value}"', block, count=1)
        assert n == 1, (resource, key)
    return text[:start] + block + text[end:]


def files(workspace: Path, dbt_profile: dict) -> dict[str, str]:
    """{path under /workspace: content} for the whole pipeline of one attempt."""
    config = yaml.safe_load((workspace / "config.yaml").read_text())
    air, pg, sf = config["Airbyte"]["config"], config["postgres"]["config"], config["snowflake"]["config"]
    tf = TERRAFORM.read_text()
    tf, n = re.subn(r'server_url\s*=\s*"[^"]*"', f'server_url = "{air["server_url"]}"', tf, count=1)
    assert n == 1
    tf = _block(tf, "airbyte_source_postgres", {"username": pg["user"], "password": pg["password"]})
    tf = _block(tf, "airbyte_destination_snowflake", {"database": sf["database"], "role": sf["role"], "schema": sf["schema"]})
    tfvars = "".join(f'{k} = {json.dumps(v)}\n' for k, v in {
        "airbyte_username": air["username"], "airbyte_password": air["password"], "workspace_id": air["workspace_id"],
        "snowflake_pat": sf["password"]}.items())
    project = json.dumps({"name": "attempt", "version": "1.0", "profile": "elt", "models": {"attempt": {"+materialized": "table"}}})
    out = {"elt/main.tf": tf, "elt/terraform.tfvars": tfvars, "elt/sync.py": SYNC,
           "elt/project/dbt_project.yml": project, "elt/project/profiles.yml": json.dumps(dbt_profile)}
    out.update({f"elt/project/models/{f.name}": f.read_text() for f in sorted(MODELS.glob("*.sql"))})
    return out


# trigger one sync per connection in the Terraform state (what ELT-Bench's trigger_job.md describes)
SYNC = '''import base64, json, sys, urllib.request, yaml
c = yaml.safe_load(open("/workspace/config.yaml"))["Airbyte"]["config"]
auth = "Basic " + base64.b64encode(f"{c['username']}:{c['password']}".encode()).decode()
state = json.load(open("/workspace/elt/terraform.tfstate"))
for r in state["resources"]:
    if r["type"] == "airbyte_connection":
        cid = r["instances"][0]["attributes"]["connection_id"]
        req = urllib.request.Request(c["server_url"] + "jobs", method="POST", data=json.dumps({"jobType": "sync", "connectionId": cid}).encode(),
                                     headers={"Authorization": auth, "content-type": "application/json", "accept": "application/json"})
        print(r["name"], json.loads(urllib.request.urlopen(req, timeout=60).read()).get("status"))
'''


def commands(workspace: Path, wait: bool = True) -> list[str]:
    """The shell commands of the pipeline, in order."""
    air = yaml.safe_load((workspace / "config.yaml").read_text())["Airbyte"]["config"]
    server = air["server_url"].split("://", 1)[1].split("/", 1)[0]
    out = ["cd /workspace/elt && terraform init -input=false -no-color 2>&1 | tail -5",
           "cd /workspace/elt && terraform apply -auto-approve -input=false -no-color 2>&1 | tail -15",
           "python /workspace/elt/sync.py"]
    if wait:
        out += [f"python /workspace/check_job_status.py --server {server} --username '{air['username']}' --password '{air['password']}'",
                "cd /workspace/elt/project && dbt run --profiles-dir . 2>&1 | tail -12"]
    return out
