"""The prompts a model attempt sees: ELT-Bench's runner prompts, changed only where our tools differ.

Sources, all read from the pinned clone and never copied into this repository:
- agents/claude_agent/run.py: SYSTEM_PROMPT_TEMPLATE, TRANSFORM_SYSTEM_PROMPT_TEMPLATE, TASK_INSTRUCTION, and the one
  sentence that opens the user message (the runner with restricted networking and the transformation-only variant);
- agents/common/transform_only.py: TRANSFORM_TASK_INSTRUCTION;
- agents/common/network_guard.py: NETWORK_INSTRUCTION;
- agents/common/warehouse.py: adapt_prompt (warehouse name, and the sync-trigger step per warehouse).

None of ELT-Bench's prompt text is stored in this file. Each change finds its place by the text's structure and
refuses to run if that structure is gone, so a changed original stops us instead of slipping through.
docs/prompt_changes.md lists the changes and is checked against this file by a test.
"""

from __future__ import annotations

import difflib

from elt_rlvr.elt_bench import common, runner_constants, runner_openings
from elt_rlvr.tasks import TaskError

WORKDIR = "/workspace"

# Our lines. The bash line is not here: it is ELT-Bench's own Bash line with the tool name in lower case.
WRITE_FILE_LINE = "  - write_file: create or overwrite a file under `{container_workdir}/elt`. Use it for all file edits."
SUBMIT_LINE = "  - submit: end the task."
END_NEW = "When done (or giving up), call the `submit` tool.\n"

# What the model gets back, as the tool result, when a reply could not be acted on. Written the way a shell or an API
# reports a bad call: the fact, the parser's own reason, and that nothing ran. No advice, no reminder of the format.
REPLY_ERRORS = {
    "malformed_tool_call": "error: the tool call could not be parsed: {reason}. Nothing was executed.",
    "unparseable": "error: the reply could not be parsed: {reason}. Nothing was executed.",
    "truncated": "error: the reply reached the limit of {limit} tokens before the tool call was complete. Nothing was executed.",
    # a reply with at least one valid tool call: the valid calls run, each malformed one gets this
    "malformed_beside_valid": "error: a tool call in the reply could not be parsed: {reason}. It was not executed.",
}

def _changed(what: str) -> TaskError:
    return TaskError(f"ELT-Bench's {what} no longer has the shape we replace; review elt_rlvr/prompts.py")


def _tools(text: str, what: str) -> str:
    """Replace the tool list: the lines after 'TOOL USAGE:' up to the next blank line. ELT-Bench lists its runner's
    file tools, then Bash. Ours: its Bash line with the name in lower case, then write_file and submit."""
    lines = text.split("\n")
    starts = [i for i, line in enumerate(lines) if line.strip() == "TOOL USAGE:"]
    if len(starts) != 1:
        raise _changed(what)
    first = starts[0] + 1
    last = next(i for i in range(first, len(lines)) if not lines[i].strip())
    items = lines[first:last]
    if len(items) != 2 or not all(item.startswith("  - ") for item in items) or not items[1].startswith("  - Bash: "):
        raise _changed(what)
    bash = items[1].replace("  - Bash: ", "  - bash: ", 1)
    return "\n".join(lines[:first] + [bash, WRITE_FILE_LINE, SUBMIT_LINE] + lines[last:])


def _ending(text: str, what: str) -> str:
    """Replace how the task ends: ELT-Bench's last paragraph asks for a printed RESULT line; ours asks for submit."""
    marker = "\nWhen done (or giving up)"
    if text.count(marker) != 1:
        raise _changed(what)
    head, tail = text.split(marker)
    if len(tail.strip().splitlines()) != 3 or tail.count("RESULT:") != 2:
        raise _changed(what)
    return head + "\n" + END_NEW


def _network(text: str) -> str:
    """The container cannot reach a model API: sampling happens outside it."""
    if text.count("the model API and ") != 1:
        raise _changed("network instruction")
    return text.replace("the model API and ", "")


def _originals() -> dict[str, str]:
    c = runner_constants()
    return {"system_full": c["SYSTEM_PROMPT_TEMPLATE"], "system_transform_only": c["TRANSFORM_SYSTEM_PROMPT_TEMPLATE"],
            "task_full": c["TASK_INSTRUCTION"], "task_transform_only": common("transform_only").TRANSFORM_TASK_INSTRUCTION,
            "network": common("network_guard").NETWORK_INSTRUCTION}


def _ours() -> dict[str, str]:
    o = _originals()
    return {"system_full": _tools(o["system_full"], "system prompt"),
            "system_transform_only": _tools(o["system_transform_only"], "transformation-only system prompt"),
            "task_full": _ending(o["task_full"], "task instruction"),
            "task_transform_only": _ending(o["task_transform_only"], "transformation-only task instruction"),
            "network": _network(o["network"])}


def system_prompt(mode: str, dest, container: str, image: str, network: str | None) -> str:
    """network: the Docker network name when the network guard is enforced, else None (no network paragraph)."""
    ours = _ours()
    text = dest.adapt_prompt(ours[f"system_{mode}"]).format(
        db="", container=container, image=image.split(":", 1)[0], network=network or "none", container_workdir=WORKDIR)
    if network:
        text += "\n\n" + ours["network"]
    return text


def user_prompt(mode: str, dest, task_name: str) -> str:
    opening = runner_openings()[mode].format(db=task_name, warehouse=dest.display_name)
    return opening + dest.adapt_prompt(_ours()[f"task_{mode}"])


def changes_markdown() -> str:
    """What we change in ELT-Bench's prompt texts. Lists our own lines; ELT-Bench's lines are described, not quoted,
    because its text is not copied into this repository. The counts are measured from the pinned clone."""
    o, n = _originals(), _ours()
    titles = {"system_full": "System prompt, full mode (SYSTEM_PROMPT_TEMPLATE)",
              "system_transform_only": "System prompt, transformation-only (TRANSFORM_SYSTEM_PROMPT_TEMPLATE)",
              "task_full": "Task instruction, full mode (TASK_INSTRUCTION)",
              "task_transform_only": "Task instruction, transformation-only (TRANSFORM_TASK_INSTRUCTION)",
              "network": "Network paragraph (NETWORK_INSTRUCTION)"}
    notes = {"system": ["Under `TOOL USAGE:`, the line listing the Claude runner's file tools is removed. Its Bash line is "
                        "kept word for word with the tool name in lower case (`bash`). Two lines are added:", "",
                        "```", WRITE_FILE_LINE, SUBMIT_LINE, "```"],
             "task": ["The last paragraph, which asks for a printed RESULT line (SUCCESS or FAIL), is replaced by:", "",
                      "```", END_NEW.rstrip(), "```"],
             "network": ["The words \"the model API and\" are removed from the first sentence."]}
    out = ["# Prompt changes from ELT-Bench's runner prompts", "",
           "Generated by `elt_rlvr.prompts.changes_markdown()` from the pinned ELT-Bench clone (3b068d5); a test keeps",
           "this file equal to what the code does. The prompts are ELT-Bench's own (agents/claude_agent/run.py and",
           "agents/common), read from the clone at run time and passed through its `adapt_prompt` for the warehouse.",
           "Its text is not copied here: its lines are described, ours are shown. Two kinds of change only: the tool",
           "names (our three tools instead of that runner's file and shell tools), and how the task ends (the `submit`",
           "tool instead of a printed RESULT line). The network paragraph drops the model API, which our container",
           "cannot reach because sampling happens outside it. Nothing about grading or the reward is added.", ""]
    for key, title in titles.items():
        removed = sum(1 for d in difflib.ndiff(o[key].splitlines(), n[key].splitlines()) if d.startswith("- "))
        added = sum(1 for d in difflib.ndiff(o[key].splitlines(), n[key].splitlines()) if d.startswith("+ "))
        out += [f"## {title}", "", *notes[key.split("_")[0]], "",
                f"Lines of ELT-Bench's text changed or removed: {removed} of {len(o[key].splitlines())}. Lines in ours: {added}.", ""]
    out += ["## Error results for replies that could not be acted on", "",
            "Not part of ELT-Bench's prompts: text our loop returns as the tool result. `{reason}` is the parser's own",
            "message (tinker-cookbook's renderer), `{limit}` the per-turn token limit. Nothing else is added: no advice,",
            "no reminder of the call format. A command that runs and fails returns its exit code and output unchanged.",
            "Two such replies in a row end the attempt, graded as it stands, with no penalty. Each counts as a turn.", "",
            "| when | tool result |", "|---|---|",
            f"| every tool call of the reply is malformed | `{REPLY_ERRORS['malformed_tool_call']}` |",
            f"| the reply itself cannot be framed | `{REPLY_ERRORS['unparseable']}` |",
            f"| the reply hit the token limit | `{REPLY_ERRORS['truncated']}` |",
            f"| one call malformed, others valid (the valid ones run) | `{REPLY_ERRORS['malformed_beside_valid']}` |", ""]
    return "\n".join(out)
