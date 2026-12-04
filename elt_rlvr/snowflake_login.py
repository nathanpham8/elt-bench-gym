"""Snowflake logins. Values are never printed or logged.

Two sets, one per isolation mode (elt_rlvr.settings.ISOLATION):
- per_attempt: our own logins from .env (or the environment), plus the grader's key file. `load`.
- shared: exactly what a stock ELT-Bench setup has. The grader login is setup/destination/snowflake_credential.json
  (`load_stock`); the agent login is the snowflake section of the task's own config.yaml (`stock_agent`).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import yaml

from elt_rlvr.tasks import REPO, elt_bench_dir

STOCK_CREDENTIAL = "setup/destination/snowflake_credential.json"

KEY_FILE = REPO / ".secrets/elt_grader_rsa.p8"  # grader's key-pair login; owner-only, gitignored, never printed
KEYS = ("SNOWFLAKE_ACCOUNT", "SNOWFLAKE_WAREHOUSE", "SNOWFLAKE_AGENT_USER", "SNOWFLAKE_GRADER_USER",
        "SNOWFLAKE_GRADER_PAT")


def load(path=REPO / ".env") -> dict[str, str] | None:
    """The values we need, or None if any is missing (credentialed tests then skip)."""
    found = {k: os.environ[k] for k in KEYS if os.environ.get(k)}
    if os.path.exists(path):
        for line in open(path):
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.strip().split("=", 1)
                found.setdefault(k, v.strip().strip('"').strip("'"))
    if not all(found.get(k) for k in KEYS):
        return None
    key = Path(found.get("SNOWFLAKE_GRADER_KEY_FILE") or KEY_FILE)
    if key.is_file():
        found["SNOWFLAKE_GRADER_KEY_FILE"] = str(key)
    return found


class LoginMissing(Exception):
    """A login this isolation mode needs is not there. The message says what is missing and where it belongs."""


def secret(key: str, path=REPO / ".env") -> str | None:
    """One value by name, from the environment or .env. Lets a caller name a secret without ever holding it."""
    if os.environ.get(key):
        return os.environ[key]
    if os.path.exists(path):
        for line in open(path):
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.strip().split("=", 1)
                if k == key:
                    return v.strip().strip('"').strip("'") or None
    return None


def load_stock(root: Path | None = None) -> dict[str, str]:
    """The grader login of a stock ELT-Bench setup, under the same names `load` uses."""
    path = Path(root or elt_bench_dir()) / STOCK_CREDENTIAL
    if not path.is_file():
        raise LoginMissing(f"{path} not found: fill it in as ELT-Bench's setup describes (ELT_BENCH_DIR names the clone)")
    try:
        c = json.loads(path.read_text())
    except ValueError:
        raise LoginMissing(f"{path} is not valid JSON") from None
    missing = [k for k in ("account", "user", "password") if not c.get(k) or str(c[k]).startswith("<")]
    if missing:
        raise LoginMissing(f"{path} has no value for: {', '.join(missing)}")
    out = {"SNOWFLAKE_ACCOUNT": str(c["account"]), "SNOWFLAKE_GRADER_USER": str(c["user"]),
           "SNOWFLAKE_GRADER_PAT": str(c["password"]), "SNOWFLAKE_GRADER_ROLE": str(c.get("role") or "SYSADMIN").upper(),
           "SNOWFLAKE_CREDENTIAL_FILE": str(path)}
    if c.get("warehouse"):
        out["SNOWFLAKE_WAREHOUSE"] = str(c["warehouse"])
    return out


def stock_agent(task_config: bytes | str, grader: dict[str, str], password: str | None = None) -> dict[str, str]:
    """The agent login stock ELT-Bench gives every attempt: the snowflake section of the task's config.yaml.
    The account comes from the credential file when the task file has none (ELT-Bench's write_config.py fills it in
    the same way). `password`, if given, replaces the one in the file: for accounts that refuse password logins."""
    try:
        c = (yaml.safe_load(task_config) or {})["snowflake"]["config"]
    except (KeyError, TypeError, yaml.YAMLError):
        raise LoginMissing("the task's config.yaml has no snowflake.config section") from None
    out = {"account": str(c.get("account") or grader["SNOWFLAKE_ACCOUNT"]), "username": c.get("username") or c.get("user"),
           "password": password or c.get("password"), "role": c.get("role"),
           "warehouse": c.get("warehouse") or grader.get("SNOWFLAKE_WAREHOUSE")}
    missing = [k for k, v in out.items() if not v or str(v).startswith("<")]
    if missing:
        raise LoginMissing(f"the task's config.yaml has no snowflake value for: {', '.join(missing)}")
    return {k: str(v) for k, v in out.items()}
