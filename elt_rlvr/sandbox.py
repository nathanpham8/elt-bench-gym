"""Where an attempt's commands run. Two kinds:

- LocalSandbox: a plain process on this machine. Fast, no Docker. Proves the grading and the scores. Does NOT keep the
  attempt away from anything on the machine, the answer key included.
- DockerSandbox: a container with no network that sees only its workspace and its warehouse files. Proves the attempt
  cannot reach the answer key, the grader's files or the internet.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from pathlib import Path

from elt_rlvr.destinations.base import Area, Destination
from elt_rlvr.tasks import REPO

DBT_ENV = {"DBT_SEND_ANONYMOUS_USAGE_STATS": "false", "DBT_NO_VERSION_CHECK": "true"}
CAP = 16_000  # characters of output kept, as for the model's tool output


def _cap(text: str) -> str:
    return text if len(text) <= CAP else text[:CAP] + f"\n[truncated {len(text) - CAP} characters]"


class LocalSandbox:
    inside = False

    def __init__(self, dest: Destination):
        self.dest = dest
        self._groups: dict[str, list[int]] = {}

    def workspace(self, area: Area) -> Path:
        return area.run_dir / "workspace"

    def start(self, area: Area, task=None) -> None:
        (self.workspace(area) / "elt").mkdir(parents=True, exist_ok=True)

    def session(self, area: Area) -> "LocalSession":
        return LocalSession(self, area)

    def run(self, area: Area, argv: list[str], cwd: str = ".", timeout: float = 300,
            env: dict[str, str] | None = None) -> tuple[int, str]:
        exe = Path(sys.executable).parent / argv[0]
        argv = [str(exe) if exe.exists() else argv[0], *argv[1:]]
        p = subprocess.Popen(argv, cwd=self.workspace(area) / cwd, env={**os.environ, **DBT_ENV, **(env or {})}, text=True,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
        self._groups.setdefault(area.attempt_id, []).append(p.pid)
        try:
            out, _ = p.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            out, _ = p.communicate()
            return 124, _cap(out + "\n[timed out]")
        return p.returncode, _cap(out)

    def stop(self, area: Area) -> None:
        """Kill anything the attempt left running, so nothing writes while we grade."""
        for pid in self._groups.pop(area.attempt_id, []):
            try:
                os.killpg(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


class LocalSession:
    """The tools' view of a LocalSandbox: commands run as plain processes in the workspace folder, where the
    container would have /workspace. No isolation; for the credential-free test of the attempt loop."""

    def __init__(self, sandbox: LocalSandbox, area: Area):
        self._sandbox, self._area = sandbox, area
        self.sandbox_id = f"local-{area.attempt_id}"

    def _host(self, path: str) -> str:
        return path.replace("/workspace", str(self._sandbox.workspace(self._area)))

    async def send_heartbeat(self, timeout: int = 30) -> None:
        return None

    async def run_command(self, command: str, workdir: str | None = None, timeout: int = 600,
                          max_output_bytes: int | None = None):
        import asyncio

        from elt_rlvr.sandbox_docker import OUTPUT_CAP, CommandResult, run_capped
        env = {**os.environ, **DBT_ENV, "PATH": f"{Path(sys.executable).parent}:{os.environ.get('PATH', '')}"}
        code, text, timed_out = await asyncio.to_thread(
            run_capped, ["bash", "-c", self._host(command)], max_output_bytes or OUTPUT_CAP, timeout,
            None, self._host(workdir or "/workspace"), env, True,
            self._sandbox._groups.setdefault(self._area.attempt_id, []).append)
        if timed_out:
            text += f"\n[command stopped after the {timeout} second limit]"
        return CommandResult(text, "", code)

    async def write_file(self, path: str, content, executable: bool = False, timeout: int = 60):
        from elt_rlvr.sandbox_docker import CommandResult, inside_writable
        try:
            out = Path(self._host(inside_writable(path)))
        except ValueError as e:
            return CommandResult(str(e), "", 1)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(content.encode() if isinstance(content, str) else content)
        return CommandResult("", "", 0)

    async def read_file(self, path: str, max_bytes: int | None = None, timeout: int = 60):
        from elt_rlvr.sandbox_docker import CommandResult
        try:
            return CommandResult(Path(self._host(path)).read_bytes()[:max_bytes].decode("utf-8", "replace"), "", 0)
        except OSError as e:
            return CommandResult(str(e), "", 1)

    async def cleanup(self) -> None:
        self._sandbox.stop(self._area)


class DockerSandbox:
    inside = True
    IMAGE = "elt-rlvr-attempt:local"

    def __init__(self, dest: Destination):
        self.dest = dest
        if subprocess.run(["docker", "image", "inspect", self.IMAGE], capture_output=True).returncode:
            subprocess.run(["docker", "build", "-q", "-t", self.IMAGE, "-f", str(REPO / "docker/attempt.Dockerfile"),
                            str(REPO)], check=True, capture_output=True)

    def workspace(self, area: Area) -> Path:
        return area.run_dir / "workspace"

    def start(self, area: Area, task=None) -> None:
        return None  # one container per command: nothing to start

    def run(self, area: Area, argv: list[str], cwd: str = ".", timeout: float = 300,
            env: dict[str, str] | None = None) -> tuple[int, str]:
        mounts = [f"{self.workspace(area)}:/workspace"]
        mounts += [f"{host}:{inside}" for host, inside in self.dest.mounts(area).items()]
        name = f"attempt_{area.attempt_id}_{len(os.listdir(self.workspace(area)))}_{os.getpid()}"
        cmd = ["docker", "run", "--rm", "--name", name, "--label", f"elt_attempt={area.attempt_id}",
               "--network", "none", "--user", f"{os.getuid()}:{os.getgid()}", "--read-only", "--tmpfs", "/tmp",
               "--memory", "2g", "--pids-limit", "256", "-e", "HOME=/tmp",
               *(x for k, v in DBT_ENV.items() for x in ("-e", f"{k}={v}")),
               *(x for k in (env or {}) for x in ("-e", k)),  # by name: the values never appear on a command line
               *(x for m in mounts for x in ("-v", m)), "-w", f"/workspace/{cwd}", self.IMAGE, *argv]
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env={**os.environ, **(env or {})})
            return p.returncode, _cap(p.stdout + p.stderr)
        except subprocess.TimeoutExpired:
            subprocess.run(["docker", "rm", "-f", name], capture_output=True)
            return 124, "[timed out]"

    def stop(self, area: Area) -> None:
        ids = subprocess.run(["docker", "ps", "-aq", "--filter", f"label=elt_attempt={area.attempt_id}"],
                             capture_output=True, text=True).stdout.split()
        if ids:
            subprocess.run(["docker", "rm", "-f", *ids], capture_output=True)
