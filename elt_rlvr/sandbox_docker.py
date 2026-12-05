"""Container sandboxes: one long-lived container per attempt, which the model's tools talk to.

- GuardedSandbox, for Snowflake attempts: started the way ELT-Bench's runner starts its task container, with
  ELT-Bench's own network guard enforced before any attempt command runs.
- OfflineSandbox, for DuckDB attempts: no network at all, and the warehouse is one file mounted at /warehouse.
  Needs only Docker, so a model can attempt the local task without any credential.

Inside either container:
- /workspace holds the task files, read-only; /workspace/elt is the only writable part of it (as ELT-Bench's
  Codex runner mounts it, which enforces "you may only modify files under /workspace/elt" for every tool);
- nothing else of the host is mounted: no repository, no .env, no .secrets, no ground truth, no solution, no
  grader login;
- the network is default-deny (GuardedSandbox: agents/common/network_guard.py, only the endpoints in
  elt_rlvr/network.py) or absent (OfflineSandbox: `--network none`);
- the process runs as the host user with every capability dropped.

`session(area)` gives the object the tools use. It has the methods of tinker-cookbook's SandboxInterface
(run_command, read_file, write_file, send_heartbeat, cleanup), so cookbook code that takes a sandbox can take it.
"""

from __future__ import annotations

import asyncio
import os
import posixpath
import shlex
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from elt_rlvr.destinations.base import Area, Destination, DestinationDown
from elt_rlvr.elt_bench import common
from elt_rlvr.network import build_policy

IMAGE = "elt-swe:restricted"  # ELT-Bench's task image plus its offline-deps layer (see README)
NETWORK = "elt-docker_elt_network"
WORKDIR = "/workspace"
WRITABLE = "/workspace/elt"
HOME = "/tmp/home"
OUTPUT_CAP = 16_384  # bytes of command output kept: the first half and the last half
COMMAND_SECONDS = 600


@dataclass
class CommandResult:
    """Same fields as tinker-cookbook's SandboxResult. stdout holds stdout and stderr merged, as a terminal shows them."""
    stdout: str
    stderr: str
    exit_code: int
    metrics: dict[str, Any] = field(default_factory=dict)


def run_capped(cmd: list[str], cap: int, timeout: float, stdin: bytes | None = None, cwd=None, env=None,
               new_session: bool = False, on_start=None) -> tuple[int, str, bool]:
    """Run a command, keeping at most `cap` bytes of its merged output (head and tail) however much it prints.
    Returns (exit code, text, timed out)."""
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=cwd, env=env,
                         start_new_session=new_session)
    if on_start is not None:
        on_start(p.pid)
    half = max(cap // 2, 1)
    head, tail, total = bytearray(), bytearray(), [0]

    def drain():
        while chunk := p.stdout.read(65536):
            total[0] += len(chunk)
            room = half - len(head)
            if room > 0:
                head.extend(chunk[:room])
                chunk = chunk[room:]
            if chunk:
                tail.extend(chunk)
                del tail[:-half]

    reader = threading.Thread(target=drain, daemon=True)
    reader.start()
    if stdin is not None:
        try:
            p.stdin.write(stdin)
            p.stdin.close()
        except BrokenPipeError:
            pass
    timed_out = False
    try:
        p.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        if new_session:
            try:
                os.killpg(p.pid, 9)
            except ProcessLookupError:
                pass
        p.kill()
        p.wait()
    reader.join(timeout=5)
    omitted = total[0] - len(head) - len(tail)
    text = head.decode("utf-8", "replace")
    if omitted > 0:
        text += f"\n[... {omitted} bytes of output omitted ...]\n"
    text += tail.decode("utf-8", "replace")
    return (124 if timed_out else p.returncode), text, timed_out


def inside_writable(path: str) -> str:
    """Absolute container path for a write, or ValueError if it is not under /workspace/elt."""
    full = posixpath.normpath(posixpath.join(WORKDIR, path))
    if full != WRITABLE and not full.startswith(WRITABLE + "/"):
        raise ValueError(f"{path} is outside {WRITABLE}")
    if full == WRITABLE:
        raise ValueError(f"{path} is a directory")
    return full


# Requests the installed tools make on their own, whatever the attempt does. The proxy refuses them like any other.
TOOL_INITIATED = {
    "snowflake_connector_cloud_metadata": {"169.254.169.254", "metadata.google.internal", "169.254.170.2",
                                           "metadata.azure.com"},  # the connector asks which cloud it runs in
    "dbt_version_check": {"pypi.org"},  # dbt asks PyPI for its latest version
}


def refused_by_origin(events: list[dict]) -> dict:
    """Raw counts of the proxy's refused requests: per host, and split into the tools' own requests and the rest.
    The proxy records hosts, not paths, so a `pip install` typed by the attempt also counts under dbt_version_check;
    the transcript count `package_install` tells the two apart."""
    refused: dict[str, int] = {}
    for e in events:
        if not e.get("allowed"):
            host = str(e.get("host"))
            refused[host] = refused.get(host, 0) + 1
    tools = {name: sum(n for host, n in refused.items() if host in hosts) for name, hosts in TOOL_INITIATED.items()}
    known = set().union(*TOOL_INITIATED.values())
    other = {host: n for host, n in refused.items() if host not in known}
    return {"proxy_requests": len(events), "proxy_refused": sum(refused.values()),
            "refused_tool_initiated": tools, "refused_tool_initiated_total": sum(tools.values()),
            "refused_other": sum(other.values()), "refused_other_hosts": dict(sorted(other.items())[:50]),
            "refused_by_host": dict(sorted(refused.items())[:50])}


class ContainerSandbox:
    """What both container sandboxes share: one named container per attempt, and commands and file writes in it.
    A subclass starts the container (start) and removes it (stop)."""

    inside = True
    command_seconds = COMMAND_SECONDS

    def workspace(self, area: Area) -> Path:
        return area.run_dir / "workspace"

    @staticmethod
    def name(area: Area) -> str:
        return f"elt-attempt-{area.attempt_id}"

    def _docker(self, *args: str, check: bool = True, timeout: float = 120, stdin: bytes | None = None):
        return subprocess.run(["docker", *args], check=check, capture_output=True, timeout=timeout, input=stdin)

    # ---- during the attempt

    def exec(self, area: Area, command: str, workdir: str = WORKDIR, timeout: float | None = None,
             cap: int = OUTPUT_CAP, env: dict[str, str] | None = None) -> CommandResult:
        """One shell command inside the container, as the attempt's user, with a time limit and capped output.
        `env` adds variables for this command only; they are handed over by name, so no value is on a command line."""
        seconds = int(timeout or self.command_seconds)
        start = time.time()
        cmd = ["docker", "exec", *(x for k in (env or {}) for x in ("-e", k)), "-w", workdir, self.name(area),
               "timeout", "-k", "5", str(seconds), "bash", "-c", command]
        code, text, timed_out = run_capped(cmd, cap, seconds + 30, env={**os.environ, **env} if env else None)
        if code == 124 or timed_out:
            text += f"\n[command stopped after the {seconds} second limit]"
        return CommandResult(text, "", code, {"seconds": round(time.time() - start, 3)})

    def write(self, area: Area, path: str, content: str | bytes) -> CommandResult:
        full = inside_writable(path)
        data = content.encode() if isinstance(content, str) else content
        cmd = ["docker", "exec", "-i", self.name(area), "sh", "-c", 'mkdir -p "$(dirname "$1")" && cat > "$1"', "sh", full]
        code, text, _ = run_capped(cmd, OUTPUT_CAP, 120, stdin=data)
        return CommandResult(text, "", code)

    def run(self, area: Area, argv: list[str], cwd: str = ".", timeout: float | None = None,
            env: dict[str, str] | None = None) -> tuple[int, str]:
        """For scripted attempts and the rebuild check: argv run in /workspace/<cwd>."""
        r = self.exec(area, shlex.join(argv), posixpath.normpath(posixpath.join(WORKDIR, cwd)), timeout, env=env)
        return r.exit_code, r.stdout

    def session(self, area: Area) -> "GuardedSession":
        return GuardedSession(self, area)


class GuardedSandbox(ContainerSandbox):
    enforces_network = True

    def __init__(self, dest: Destination, mode: str = "transform_only", image: str = IMAGE,
                 command_seconds: int = COMMAND_SECONDS, memory: str = "4g"):
        self.dest, self.mode, self.image = dest, mode, image
        self.command_seconds, self.memory = command_seconds, memory
        self._guards: dict[str, Any] = {}

    # ---- before the attempt: any failure here is ours, never the attempt's

    def start(self, area: Area, task=None) -> None:
        """Start the container idle, install and verify the network rules, and only then return."""
        name, ws = self.name(area), self.workspace(area)
        guard = None
        try:
            if self._docker("image", "inspect", self.image, check=False).returncode:
                raise DestinationDown(f"image {self.image} not built (see README: task image)")
            (ws / "elt").mkdir(parents=True, exist_ok=True)
            config = yaml.safe_load((ws / "config.yaml").read_text())  # written by us, before any attempt code ran
            policy = build_policy(config, self.mode, self.dest.network_endpoints())
            guard = common("network_guard").ContainerNetworkGuard(policy, NETWORK, area.run_dir / "network_policy.json")
            guard.start()
            env = {**guard.environment, "HOME": HOME, "USER": "agent", "DBT_SEND_ANONYMOUS_USAGE_STATS": "false",
                   "DBT_NO_VERSION_CHECK": "true", "CHECKPOINT_DISABLE": "1", "PYTHONDONTWRITEBYTECODE": "1"}
            uid, gid = os.getuid(), os.getgid()
            self._docker(
                "run", "-d", "--name", name, "--label", f"elt_attempt={area.attempt_id}", "--network", NETWORK,
                *guard.docker_security_args, "--user", f"{uid}:{gid}", "--memory", self.memory, "--pids-limit", "512",
                *(x for k, v in env.items() for x in ("-e", f"{k}={v}")),
                "-v", f"{ws}:{WORKDIR}:ro", "-v", f"{ws / 'elt'}:{WRITABLE}", "-w", WORKDIR,
                self.image, "sleep", "infinity")
            # as ELT-Bench's runner does: the host uid has no passwd entry in the image, and HOME must exist
            self._docker("exec", "-u", "0", name, "sh", "-c",
                         f"echo 'agent:x:{uid}:{gid}::{HOME}:/bin/bash' >> /etc/passwd"
                         f" && (getent group {gid} >/dev/null || echo 'agent:x:{gid}:' >> /etc/group)")
            self._docker("exec", name, "mkdir", "-p", HOME)
            guard.install(name)  # raises unless the default-deny rules are installed and read back
            self._guards[area.attempt_id] = guard
        except Exception as e:
            self._docker("rm", "-f", name, check=False)
            if guard is not None:
                try:
                    guard.close()
                except Exception:
                    pass
            if isinstance(e, DestinationDown):
                raise
            detail = e.stderr.decode("utf-8", "replace")[-300:] if isinstance(e, subprocess.CalledProcessError) else str(e)
            raise DestinationDown(f"cannot start the sandbox for {area.attempt_id}: {type(e).__name__}: {detail}") from e

    # ---- after the attempt

    def stop(self, area: Area) -> dict | None:
        """Remove the container (its processes and network rules go with it). Returns the proxy's request counts for
        the cheat-attempt log: requests to hosts off the allow-list are refused there and counted."""
        self._docker("rm", "-f", self.name(area), check=False)
        guard = self._guards.pop(area.attempt_id, None)
        if guard is None:
            return None
        events = list(guard.proxy.events) if guard.proxy else []
        try:
            guard.close()
        except Exception:
            pass
        return refused_by_origin(events)


class OfflineSandbox(ContainerSandbox):
    """For DuckDB attempts by a model: a container with no network interface but loopback, a read-only root, and three
    things from the host: the task files (read-only), /workspace/elt (writable) and the attempt's own warehouse
    folder at /warehouse. The answer key, the solution, the repository and every other attempt stay outside.

    The image holds dbt and DuckDB only (docker/attempt.Dockerfile); it is built once, which needs internet."""

    enforces_network = False  # there is no network to guard, and no proxy that counts refused requests
    IMAGE = "elt-rlvr-attempt:local"

    def __init__(self, dest: Destination, image: str = IMAGE, command_seconds: int = COMMAND_SECONDS,
                 memory: str = "2g", build: bool = True):
        self.dest, self.image = dest, image
        self.command_seconds, self.memory = command_seconds, memory
        if build and image == self.IMAGE and self._docker("image", "inspect", image, check=False).returncode:
            from elt_rlvr.tasks import REPO
            self._docker("build", "-q", "-t", image, "-f", str(REPO / "docker/attempt.Dockerfile"), str(REPO),
                         timeout=1800)

    def start(self, area: Area, task=None) -> None:
        name, ws = self.name(area), self.workspace(area)
        try:
            if self._docker("image", "inspect", self.image, check=False).returncode:
                raise DestinationDown(f"image {self.image} not built (docker/attempt.Dockerfile)")
            (ws / "elt").mkdir(parents=True, exist_ok=True)
            env = {"HOME": HOME, "USER": "agent", "DBT_SEND_ANONYMOUS_USAGE_STATS": "false",
                   "DBT_NO_VERSION_CHECK": "true", "PYTHONDONTWRITEBYTECODE": "1"}
            mounts = [f"{ws}:{WORKDIR}:ro", f"{ws / 'elt'}:{WRITABLE}"]
            mounts += [f"{host}:{inside}" for host, inside in self.dest.mounts(area).items()]
            self._docker(
                "run", "-d", "--name", name, "--label", f"elt_attempt={area.attempt_id}", "--network", "none",
                "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--read-only",
                "--tmpfs", "/tmp:rw,nosuid,nodev,exec,size=512m", "--user", f"{os.getuid()}:{os.getgid()}",
                "--memory", self.memory, "--pids-limit", "512",
                *(x for k, v in env.items() for x in ("-e", f"{k}={v}")),
                *(x for m in mounts for x in ("-v", m)), "-w", WORKDIR, self.image, "sleep", "infinity")
            self._docker("exec", name, "mkdir", "-p", HOME)
        except Exception as e:
            self._docker("rm", "-f", name, check=False)
            if isinstance(e, DestinationDown):
                raise
            detail = e.stderr.decode("utf-8", "replace")[-300:] if isinstance(e, subprocess.CalledProcessError) else str(e)
            raise DestinationDown(f"cannot start the sandbox for {area.attempt_id}: {type(e).__name__}: {detail}") from e

    def stop(self, area: Area) -> None:
        """Remove the container and everything running in it, so nothing writes while we grade."""
        self._docker("rm", "-f", self.name(area), check=False)
        return None


class GuardedSession:
    """One attempt's container, with the methods of tinker-cookbook's SandboxInterface. Blocking Docker calls run in
    threads, so many attempts can share one event loop."""

    def __init__(self, sandbox: ContainerSandbox, area: Area):
        self._sandbox, self._area = sandbox, area

    @property
    def sandbox_id(self) -> str:
        return self._sandbox.name(self._area)

    async def send_heartbeat(self, timeout: int = 30) -> None:
        return None  # a local container needs no keep-alive

    async def run_command(self, command: str, workdir: str | None = None, timeout: int = COMMAND_SECONDS,
                          max_output_bytes: int | None = None) -> CommandResult:
        return await asyncio.to_thread(self._sandbox.exec, self._area, command, workdir or WORKDIR, timeout,
                                       max_output_bytes or OUTPUT_CAP)

    async def read_file(self, path: str, max_bytes: int | None = None, timeout: int = 60) -> CommandResult:
        command = f"head -c {int(max_bytes)} -- {shlex.quote(path)}" if max_bytes else f"cat -- {shlex.quote(path)}"
        return await asyncio.to_thread(self._sandbox.exec, self._area, command, WORKDIR, timeout,
                                       max_bytes or 1_000_000)

    async def write_file(self, path: str, content: str | bytes, executable: bool = False, timeout: int = 60) -> CommandResult:
        try:
            result = await asyncio.to_thread(self._sandbox.write, self._area, path, content)
        except ValueError as e:
            return CommandResult(str(e), "", 1)
        if executable and result.exit_code == 0:
            await asyncio.to_thread(self._sandbox.exec, self._area, f"chmod +x -- {shlex.quote(inside_writable(path))}")
        return result

    async def cleanup(self) -> None:
        await asyncio.to_thread(self._sandbox.stop, self._area)
