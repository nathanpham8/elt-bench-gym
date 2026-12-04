"""Access to ELT-Bench's own runner code in the pinned clone, without copying it into this repository.

- common(name): a module of agents/common (warehouse, transform_only, network_policy, network_guard, ...), loaded as
  the package `elt_bench_common` so its relative imports work.
- runner_constants(): the prompt strings of agents/claude_agent/run.py, read from the source text. That runner is
  the one with restricted networking and the transformation-only variant; importing it would need its agent SDK.
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
import sys
import threading
from functools import lru_cache

from elt_rlvr.tasks import TaskError, elt_bench_dir

PACKAGE = "elt_bench_common"


_LOCK = threading.RLock()  # attempts start in parallel threads: load ELT-Bench's package once


def common(name: str):
    with _LOCK:
        return _common(name)


def _common(name: str):
    if PACKAGE not in sys.modules:
        folder = elt_bench_dir() / "agents/common"
        if not (folder / "__init__.py").is_file():
            raise TaskError(f"{folder} not found: run scripts/setup/clone_elt_bench.sh")
        spec = importlib.util.spec_from_file_location(PACKAGE, folder / "__init__.py",
                                                      submodule_search_locations=[str(folder)])
        module = importlib.util.module_from_spec(spec)
        sys.modules[PACKAGE] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            del sys.modules[PACKAGE]
            raise
    return importlib.import_module(f"{PACKAGE}.{name}")


@lru_cache(maxsize=1)
def runner_constants() -> dict[str, str]:
    """SYSTEM_PROMPT_TEMPLATE, TRANSFORM_SYSTEM_PROMPT_TEMPLATE and TASK_INSTRUCTION, exactly as written there."""
    path = elt_bench_dir() / "agents/claude_agent/run.py"
    wanted = {"SYSTEM_PROMPT_TEMPLATE", "TRANSFORM_SYSTEM_PROMPT_TEMPLATE", "TASK_INSTRUCTION"}
    found = {}
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) \
                and node.targets[0].id in wanted and isinstance(node.value, ast.Constant):
            found[node.targets[0].id] = node.value.value
    if set(found) != wanted:
        raise TaskError(f"{path}: prompt constants not found: {sorted(wanted - set(found))}")
    return found


@lru_cache(maxsize=1)
def runner_openings() -> dict[str, str]:
    """The sentence that runner puts before the task instruction, per mode, as a template with {db} and {warehouse}.
    It is an f-string in the runner's source, so it is rebuilt from the syntax tree: the text up to the instruction."""
    path = elt_bench_dir() / "agents/claude_agent/run.py"
    names = {"db": "{db}", "destination_name": "{warehouse}"}
    found = {}
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if not isinstance(node, ast.JoinedStr):
            continue
        text = ""
        for part in node.values:
            if isinstance(part, ast.Constant):
                text += part.value
            elif isinstance(part.value, ast.Name) and part.value.id in names:
                text += names[part.value.id]
            else:
                break  # the task instruction itself follows
        if text.startswith("Build the data transformation stage"):
            found["transform_only"] = text
        elif text.startswith("Build the ELT pipeline"):
            found["full"] = text
    if set(found) != {"transform_only", "full"} or not all(t.endswith("\n\n") for t in found.values()):
        raise TaskError(f"{path}: the opening sentences of the user message were not found")
    return found
