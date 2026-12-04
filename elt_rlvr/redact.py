"""Redaction by value. Known secret values are replaced wherever they appear, whatever the variable is called.

A second net, by shape: a model that retypes its warehouse token can mistype it, and the mistyped copy is no longer
the known value (seen on 2026-12-04: 3 of 16 attempts). Whatever still looks like such a token after the values are
replaced (three base64url parts, the first starting with "eyJ") is replaced too.

Known secrets: the values in .env (both Snowflake tokens, the Tinker key), and every password, token, secret or key
in the config.yaml an attempt is given (its own Snowflake token, the Airbyte password, its source login).
The attempt itself must see the real values while it runs; what we print or keep afterwards must not hold them.
"""

from __future__ import annotations

import html
import json
import os
import re
from pathlib import Path

from elt_rlvr.tasks import REPO, elt_bench_dir

ENV_KEYS = ("SNOWFLAKE_AGENT_PAT", "SNOWFLAKE_GRADER_PAT", "TINKER_API_KEY")
SECRET_KEY = re.compile(r"pass|secret|token|credential|private|api_?key", re.I)
MIN_LENGTH = 8  # shorter values (LocalStack's "test") are not secrets and would be replaced inside ordinary words


def from_env(path: Path = REPO / ".env") -> dict[str, str]:
    found = {k: os.environ[k] for k in ENV_KEYS if os.environ.get(k)}
    if path.is_file():
        for line in path.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.strip().split("=", 1)
                if k in ENV_KEYS:
                    found.setdefault(k, v.strip().strip('"').strip("'"))
    return {k: v for k, v in found.items() if len(v) >= MIN_LENGTH}


CREDENTIAL_FILES = ("setup/destination/snowflake_credential.json", "setup/airbyte/airbyte_credential.json")


def known() -> dict[str, str]:
    """Every secret value of ours: .env, and the logins a stock ELT-Bench setup keeps in its credential files."""
    found = from_env()
    for rel in CREDENTIAL_FILES:
        path = elt_bench_dir() / rel
        try:
            if path.is_file():
                for name, value in from_config(json.loads(path.read_text())).items():
                    found.setdefault(f"{path.name}:{name}", value)
        except (OSError, ValueError):
            continue
    return found


def from_config(config, prefix: str = "") -> dict[str, str]:
    """Every string under a key that names a secret, anywhere in an attempt's config."""
    found = {}
    if isinstance(config, dict):
        for key, value in config.items():
            name = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(value, str) and SECRET_KEY.search(str(key)) and len(value) >= MIN_LENGTH:
                found[name] = value
            else:
                found.update(from_config(value, name))
    elif isinstance(config, list):
        for i, value in enumerate(config):
            found.update(from_config(value, f"{prefix}[{i}]"))
    return found


# Secret values handed to attempts in this process (their own tokens and logins). An attempt forgets its values when
# it ends; files written later by others (the training loop's rollout exports, its log) may still quote them.
SEEN: dict[str, str] = {}


def remember(secrets: dict[str, str]) -> None:
    SEEN.update(secrets)


def everything() -> dict[str, str]:
    """Our own secrets plus every value handed to an attempt in this process."""
    return {**known(), **SEEN}


def _ordered(secrets: dict[str, str]) -> list[tuple[str, str]]:
    """(name, value) pairs, longest value first because one may contain another. A value known under two names
    keeps the later one: the name it has in the attempt's own config, rather than in a file of ours. A value is
    also looked for as it is spelled inside JSON and inside HTML, where quotes and ampersands are written differently."""
    by_value = {value: name for name, value in secrets.items() if value and len(value) >= MIN_LENGTH}
    for value, name in list(by_value.items()):
        for spelled in (json.dumps(value)[1:-1], html.escape(value), html.escape(json.dumps(value)[1:-1])):
            by_value.setdefault(spelled, name)
    return sorted(((name, value) for value, name in by_value.items()), key=lambda nv: -len(nv[1]))


TOKEN_SHAPED = r"eyJ[A-Za-z0-9_-]{16,}\.[A-Za-z0-9_-]{16,}\.[A-Za-z0-9_-]{16,}"
SHAPE_MARKER = "<redacted:token-shaped>"
_TOKEN_TEXT, _TOKEN_BYTES = re.compile(TOKEN_SHAPED), re.compile(TOKEN_SHAPED.encode())


def redact(text: str, secrets: dict[str, str]) -> str:
    for name, value in _ordered(secrets):
        text = text.replace(value, f"<redacted:{name}>")
    return _TOKEN_TEXT.sub(SHAPE_MARKER, text)


def redact_tree(folder: Path, secrets: dict[str, str], max_bytes: int = 50_000_000) -> int:
    """Replace known secret values in every file under folder. Returns how many files were changed."""
    values = [(f"<redacted:{n}>".encode(), v.encode()) for n, v in _ordered(secrets)]
    changed = 0
    if not Path(folder).is_dir():
        return 0
    for path in Path(folder).rglob("*"):
        try:
            if path.is_symlink() or not path.is_file() or path.stat().st_size > max_bytes:
                continue
            data = path.read_bytes()
            if not any(v in data for _, v in values) and not _TOKEN_BYTES.search(data):
                continue
            for marker, value in values:
                data = data.replace(value, marker)
            data = _TOKEN_BYTES.sub(SHAPE_MARKER.encode(), data)
            path.write_bytes(data)
            changed += 1
        except OSError:
            continue
    return changed
