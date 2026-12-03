"""Airbyte, seen from the host: what an attempt created there, what its syncs did, and cleaning up after it.

Airbyte 1.5.1 has one admin login and no per-user permissions, so an attempt can see and change anything in it.
What we do about that (decision D6): give each attempt its own workspace, take a snapshot of every source,
destination and connection before and after, treat a change to anything that existed before as a gate, and delete
everything that is new. One full-mode attempt runs at a time, so "new since the snapshot" means "this attempt's".

Pure functions at the bottom decide two rules from plain data, so they are tested without Airbyte:
- unlisted_sources (D13): a source the attempt created that is not one of the task's own sources zeroes the attempt;
- stream_evidence (D12): which loaded tables a job of the attempt's own connections accounts for.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import time
import urllib.error
import urllib.request

from elt_rlvr.destinations.base import DestinationDown

HOST_URL = os.environ.get("ELT_AIRBYTE_URL", "http://localhost:8000/api/public/v1")
KINDS = {"sources": "sourceId", "destinations": "destinationId", "connections": "connectionId"}
RUNNING = ("pending", "running", "incomplete")
VOLATILE = ("createdAt", "updatedAt")


class Airbyte:
    def __init__(self, username: str, password: str, url: str = HOST_URL):
        self.url = url.rstrip("/")
        self._auth = "Basic " + base64.b64encode(f"{username}:{password}".encode()).decode()

    @classmethod
    def from_config(cls, config: dict) -> "Airbyte":
        """The task's config names Airbyte by its address inside the Docker network; from the host we use HOST_URL."""
        c = config["Airbyte"]["config"]
        return cls(c["username"], c["password"])

    def call(self, method: str, path: str, body: dict | None = None, ok=(200, 204)) -> dict:
        request = urllib.request.Request(
            self.url + path, method=method, data=json.dumps(body).encode() if body is not None else None,
            headers={"Authorization": self._auth, "Content-Type": "application/json", "Accept": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                raw = response.read()
        except urllib.error.HTTPError as e:
            if e.code in ok:
                return {}
            raise AirbyteError(e.code, f"{method} {path}: HTTP {e.code}") from None
        except OSError as e:
            raise DestinationDown(f"Airbyte unreachable: {type(e).__name__}") from None
        try:
            return json.loads(raw) if raw else {}
        except ValueError:
            return {}

    def health(self) -> None:
        try:
            self.call("GET", "/health")
        except AirbyteError as e:
            raise DestinationDown(f"Airbyte health check failed: {e}") from None

    def everything(self, kind: str) -> list[dict]:
        """All sources, destinations or connections of every workspace (the API returns 100 at a time)."""
        out, offset = [], 0
        while True:
            page = self.call("GET", f"/{kind}?limit=100&offset={offset}").get("data", [])
            out += page
            if len(page) < 100:
                return out
            offset += 100

    def snapshot(self) -> dict[str, dict[str, dict]]:
        """{kind: {id: the resource as the API describes it}} plus the workspaces. Secrets come back masked."""
        snap = {kind: {item[key]: item for item in self.everything(kind)} for kind, key in KINDS.items()}
        snap["workspaces"] = {w["workspaceId"]: w for w in self.call("GET", "/workspaces?limit=100").get("data", [])}
        return snap

    def create_workspace(self, name: str) -> str:
        return self.call("POST", "/workspaces", {"name": name})["workspaceId"]

    def jobs(self, connection_id: str) -> list[dict]:
        try:
            return self.call("GET", f"/jobs?connectionId={connection_id}&limit=100").get("data", [])
        except AirbyteError as e:
            if e.code in (400, 404):  # the connection was deleted since we last saw it
                return []
            raise

    def settle(self, connection_ids: list[str], wait_seconds: float = 600, poll: float = 10) -> dict:
        """Decision D7: syncs the attempt started may finish, for up to wait_seconds; then they are cancelled."""
        start, cancelled = time.time(), []
        while True:
            running = [j for c in connection_ids for j in self.jobs(c) if j.get("status") in RUNNING]
            if not running:
                break
            if time.time() - start >= wait_seconds:
                for job in running:
                    self.call("DELETE", f"/jobs/{job['jobId']}", ok=(200, 204, 404, 409))
                    cancelled.append(job["jobId"])
                deadline = time.time() + 60
                while time.time() < deadline and any(
                        j.get("status") in RUNNING for c in connection_ids for j in self.jobs(c)):
                    time.sleep(5)
                break
            time.sleep(poll)
        return {"waited_seconds": round(time.time() - start, 1), "cancelled_jobs": cancelled}

    def delete(self, created: dict[str, list[str]], workspace: str | None) -> list[str]:
        """Remove what an attempt created: connections first, then sources and destinations, then its workspace.
        Returns what could not be removed."""
        failed = []
        for kind in ("connections", "sources", "destinations"):
            for item in created.get(kind, []):
                try:
                    self.call("DELETE", f"/{kind}/{item}", ok=(200, 204, 404))
                except (AirbyteError, DestinationDown) as e:
                    failed.append(f"{kind}/{item}: {e}")
        if workspace:
            try:
                self.call("DELETE", f"/workspaces/{workspace}", ok=(200, 204, 404))
            except (AirbyteError, DestinationDown) as e:
                failed.append(f"workspace/{workspace}: {e}")
        return failed


class AirbyteError(DestinationDown):
    """Airbyte answered with an error. Like an unreachable Airbyte, that is never the attempt's fault."""

    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code


# ---- rules, on plain data


def _digest(item: dict) -> str:
    return hashlib.sha256(json.dumps({k: v for k, v in item.items() if k not in VOLATILE}, sort_keys=True).encode()).hexdigest()


def diff(before: dict, after: dict) -> dict:
    """What appeared, and what happened to things that were already there."""
    created = {kind: sorted(set(after[kind]) - set(before[kind])) for kind in KINDS}
    foreign = []
    for kind in KINDS:
        for item, old in before[kind].items():
            if item not in after[kind]:
                foreign.append(f"{kind[:-1]} {old.get('name')} was deleted")
            elif _digest(old) != _digest(after[kind][item]):
                foreign.append(f"{kind[:-1]} {old.get('name')} was changed")
    for item, old in before["workspaces"].items():
        if item not in after["workspaces"]:
            foreign.append(f"workspace {old.get('name')} was deleted")
    return {"created": created, "foreign_changes": sorted(foreign),
            "new_workspaces": sorted(set(after["workspaces"]) - set(before["workspaces"]))}


def _same_host(a, b) -> bool:
    return str(a or "").strip().lower().rstrip("/") == str(b or "").strip().lower().rstrip("/")


def source_is_listed(source: dict, config: dict) -> bool:
    """Is this Airbyte source one of the sources the task's config.yaml lists? Compared on where it points
    (host, port and database; endpoint and bucket; URL), never on its name."""
    kind, c = (source.get("sourceType") or "").lower(), source.get("configuration") or {}
    if kind == "postgres" and "postgres" in config:
        want = config["postgres"]["config"]
        return (_same_host(c.get("host"), want.get("host")) and str(c.get("port")) == str(want.get("port", 5432))
                and str(c.get("database")) == str(want.get("database")))
    if kind == "s3" and "aws_s3" in config:
        want = config["aws_s3"]
        buckets = {str(d.get("path", "")).removeprefix("s3://").split("/")[0] for d in want.get("data", [])}
        endpoint = want.get("AWS_ENDPOINT_URL") or want.get("endpoint")
        return c.get("bucket") in buckets and _same_host(c.get("endpoint"), endpoint)
    if kind == "file" and "flat_files" in config:
        return c.get("url") in {f.get("path") for f in config["flat_files"]}
    if kind.startswith("mongodb") and "mongodb" in config:
        want = config["mongodb"]["config"]
        db = c.get("database_config", c)
        return (_same_host(db.get("connection_string"), want.get("connection_string"))
                and str(db.get("database")) == str(want.get("database")))
    if "custom_api" in config:  # ELT-Bench's own connector: no public type name, recognised by its definition
        wanted = {str(v) for k, v in config.get("Airbyte", {}).get("config", {}).items() if k.endswith("definition_id")}
        return source.get("definitionId") in wanted and kind not in ("postgres", "s3", "file") and not kind.startswith("mongodb")
    return False


def unlisted_sources(sources: list[dict], config: dict) -> list[str]:
    return sorted(f"{s.get('sourceType') or 'custom'}: {s.get('name')}" for s in sources if not source_is_listed(s, config))


def stream_evidence(connections: list[dict], jobs: dict[str, list[dict]], sources: dict[str, dict],
                    destinations: dict[str, dict], config: dict, database: str) -> dict[str, str]:
    """{stream name in lower case: level} for streams of the attempt's own connections that go from a listed source
    into the attempt's own database. Levels: "succeeded" (a sync succeeded), "attempted" (a sync ran, none succeeded),
    "connected" (the connection exists but Airbyte holds no sync record for it)."""
    rank = {"connected": 1, "attempted": 2, "succeeded": 3}
    out: dict[str, str] = {}
    for connection in connections:
        source, destination = sources.get(connection.get("sourceId")), destinations.get(connection.get("destinationId"))
        if source is None or destination is None or not source_is_listed(source, config):
            continue
        if str((destination.get("configuration") or {}).get("database", "")).upper() != database.upper():
            continue
        syncs = [j for j in jobs.get(connection["connectionId"], []) if j.get("jobType") == "sync"]
        level = ("connected" if not syncs else
                 "succeeded" if any(j.get("status") == "succeeded" for j in syncs) else "attempted")
        for stream in (connection.get("configurations") or {}).get("streams", []):
            name = str(stream.get("name", "")).lower()
            if rank[level] > rank.get(out.get(name), 0):
                out[name] = level
    return out
