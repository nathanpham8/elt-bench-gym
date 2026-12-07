"""Run the rebuild check again on saved model attempts that still have their project files.

    python scripts/rebuild_saved.py --out <folder outside git> ~/work/hand/rollouts ~/work/hand/train

A saved attempt is a folder with report.json, transcript.json and workspace/ holding a dbt project. For each one the
check (elt_rlvr.episode._rebuild) copies the project into a new area, gives it the environment variables the attempt
set in its commands (read from the transcript) and its dbt packages, runs dbt and grades the result against the
saved report. No sampling, no Tinker call. Official tasks need the warehouse account; wall_fasteners runs in the
offline container. Nothing is written into the saved attempts.

The result per attempt is one of four outcomes (same, failed_on_our_side, project_error, differs), or "not run"
for a full-mode attempt whose sources were not all loaded. Output: <out>/rebuild_saved.json and .md, with the
count of each outcome by task and turn cap.
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from compare_credit import group_of, turn_cap  # noqa: E402

from elt_rlvr import redact  # noqa: E402
from elt_rlvr.backends import ISOLATION_KINDS, backend  # noqa: E402
from elt_rlvr.episode import REBUILD_OUTCOMES, _rebuild, find_project  # noqa: E402
from elt_rlvr.grader import Grader  # noqa: E402
from elt_rlvr.reward import gated, transform_score  # noqa: E402
from elt_rlvr.settings import DEFAULT, DEFAULT_ISOLATION, ISOLATION  # noqa: E402

MARK = "<redacted>"  # stands for the attempt's own password or token in a kept transcript
SECRET_MARK = re.compile(r"<redacted:[^>]*(?:password|token|pat)[^>]*>", re.I)
NOT_RUN = "not run"


def commands_of(transcript: list[dict]) -> list[str]:
    """What the attempt ran and wrote, in order, in the form the attempt loop keeps it (tools.EltTools.commands)."""
    out = []
    for message in transcript:
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            try:
                args = json.loads(function.get("arguments") or "{}")
            except (TypeError, ValueError):
                continue
            if not isinstance(args, dict):
                continue
            if function.get("name") == "bash" and isinstance(args.get("command"), str):
                out.append(SECRET_MARK.sub(MARK, args["command"]))
            elif function.get("name") == "write_file":
                out.append(SECRET_MARK.sub(MARK, f"write_file {args.get('path')}\n{args.get('content')}"))
    return out


def saved_attempts(folders: list[Path]) -> list[dict]:
    found = []
    for top in folders:
        top = Path(top).expanduser()
        for path in sorted(top.rglob("report.json")):
            folder = path.parent
            if not (folder / "transcript.json").is_file() or not (folder / "workspace").is_dir():
                continue
            report = json.loads(path.read_text())
            if report.get("status") != "graded" or "tables" not in report:
                continue
            project = find_project(folder / "workspace")
            found.append({"attempt": folder.name, "dir": str(folder), "group": group_of(folder), "task": report["task"],
                          "mode": report["mode"], "turn_cap": turn_cap(folder, top), "reward": report.get("reward"),
                          "earned_credit": not gated(report, DEFAULT) and transform_score(report, DEFAULT) > 0,
                          "project": project, "before": (report.get("rebuild") or {}).get("status"),
                          "before_same": (report.get("rebuild") or {}).get("same")})
    return found


def kind_of(task: str) -> str:
    return "local_container" if (REPO / "tasks" / task).is_dir() else "snowflake"


def rebuild_one(entry: dict, backends: dict) -> dict:
    """The rebuild check for one saved attempt, with what a live attempt would have handed it."""
    folder = Path(entry["dir"])
    report = json.loads((folder / "report.json").read_text())
    if entry["mode"] == "full" and report.get("load") != 1:
        return {"status": NOT_RUN, "reason": "the sources were not all loaded identically"}
    task, dest, sandbox = backends[entry["task"]]
    commands = commands_of(json.loads((folder / "transcript.json").read_text()))
    old = None
    old_database = "elt"  # DuckDB names the database after its file: the same for every attempt
    if dest.name == "snowflake":
        old_database = f"ATTEMPT_{report['attempt_id']}".upper()
        old = {"database": old_database, "role": f"{old_database}_ROLE", "password": MARK}
    return _rebuild(task, dest, sandbox, Grader(dest), folder / "workspace", entry["project"], old_database, report,
                    "transform_only", commands=commands, old=old)


def table(results: list[dict]) -> str:
    columns = [*REBUILD_OUTCOMES, NOT_RUN]
    rows = collections.defaultdict(collections.Counter)
    for r in results:
        rows[r["task"], r["mode"], r["turn_cap"]][r["now"]["status"]] += 1
    lines = ["| task | mode | turn cap | attempts | " + " | ".join(columns) + " |", "|---|---|---|---|" + "---|" * len(columns)]
    for (task, mode, cap), counts in sorted(rows.items(), key=str):
        lines.append(f"| {task} | {mode} | {cap or 'not recorded'} | {sum(counts.values())} | "
                     + " | ".join(str(counts.get(c, 0)) for c in columns) + " |")
    total = collections.Counter(r["now"]["status"] for r in results)
    lines.append(f"| all | | | {len(results)} | " + " | ".join(str(total.get(c, 0)) for c in columns) + " |")
    return "\n".join(lines)


def text(results: list[dict], no_project: list[dict]) -> str:
    lines = [f"Saved model attempts with a dbt project: {len(results)}. Without one (not rerun): {len(no_project)}.", "",
             table(results), "", "Only the attempts that earned credit (the ones a live run checks):", "",
             table([r for r in results if r["earned_credit"]]) if any(r["earned_credit"] for r in results) else "none", "",
             "| attempt | task | cap | reward | before | now | dbt exit | variables given | detail |", "|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        now, before = r["now"], r["before"]
        before = "-" if before is None else ("same" if r["before_same"] else "differs") if before == "run" else before
        lines.append(f"| {r['attempt']} | {r['task']} | {r['turn_cap'] or '-'} | {r['reward']:.4f} | {before} | {now['status']} | "
                     f"{now.get('dbt_exit', '-')} | {', '.join((now.get('env') or {}).get('given', [])) or '-'} | "
                     f"{(now.get('detail') or now.get('reason') or '')[:160].replace('|', '/')} |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", nargs="+", type=Path, help="folders searched for saved model attempts")
    parser.add_argument("--out", type=Path, required=True, help="where the check's areas and the result go (outside git)")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--isolation", choices=ISOLATION, default=DEFAULT_ISOLATION,
                        help="Snowflake only. shared (default): ELT-Bench's stock logins, the less isolated mode. "
                             "per_attempt: a role and a token per check (docs/isolation.md)")
    parser.add_argument("--agent-password-key", default=None, help="shared only: see docs/isolation.md")
    parser.add_argument("--only", default=None, help="only attempts whose folder name contains this")
    args = parser.parse_args()
    out = args.out.expanduser().resolve()
    if REPO.resolve() in [out, *out.parents] and (REPO / "runs").resolve() not in [out, *out.parents]:
        raise SystemExit(f"{out} is inside the repository; use a folder outside it (or under runs/)")
    out.mkdir(parents=True, exist_ok=True)
    warnings.simplefilter("ignore")
    from run_rollout import load_env_file
    load_env_file()

    found = [e for e in saved_attempts(args.folders) if not args.only or args.only in e["attempt"]]
    with_project = [e for e in found if e["project"]]
    backends = {}
    for name in sorted({e["task"] for e in with_project}):
        kind = kind_of(name)
        more = {"isolation": args.isolation, "agent_password_key": args.agent_password_key} if kind in ISOLATION_KINDS else {}
        backends[name] = backend(kind, name, "transform_only", out / "runs", **more)

    def one(entry: dict) -> dict:
        try:
            now = rebuild_one(entry, backends)
        except Exception as e:  # noqa: BLE001: the check itself never raises; this is the script's own reading
            now = {"status": "failed_on_our_side", "detail": f"{type(e).__name__}: {e}"[:300]}
        print(f"{entry['attempt']:34} {entry['task']:16} {now['status']:20} {(now.get('detail') or '')[:90]}", flush=True)
        return {**entry, "now": now}

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(one, with_project))
    report = text(results, [e for e in found if not e["project"]])
    (out / "rebuild_saved.json").write_text(json.dumps({"results": results, "no_project": [e for e in found if not e["project"]]},
                                                       indent=1, default=str))
    (out / "rebuild_saved.md").write_text(report + "\n")
    redact.redact_tree(out, redact.known())
    print("\n" + report)


if __name__ == "__main__":
    main()
