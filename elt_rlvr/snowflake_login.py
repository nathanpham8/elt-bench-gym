"""Snowflake logins from .env (or the environment). Values are never printed or logged."""

from __future__ import annotations

import os
from pathlib import Path

from elt_rlvr.tasks import REPO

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
