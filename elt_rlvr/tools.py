"""The three tools a model attempt has: bash, write_file, submit.

Built on tinker-cookbook's tool library (the @tool decorator, ToolResult, simple_tool_result), following the bash tool
of its harbor_rl recipe. Differences from that recipe:
- output is capped at 16 KB keeping the first and last half, with a note saying how much was cut;
- the result is plain text (exit code, then the output), not JSON, so SQL and YAML reach the model unescaped;
- write_file only writes under /workspace/elt; submit ends the attempt.

- string parameters are turned back into text first (TextArgs): the Qwen renderer parses a parameter that looks like
  JSON into a JSON value, so a JSON file's content, or a command that is just `true` or `42`, would otherwise arrive
  as a dict, a boolean or a number and be rejected as "not a string".

Every call is kept in `commands`, for the cheat-attempt log's transcript counts.
"""

from __future__ import annotations

import json
from typing import Annotated

from tinker_cookbook.tool_use import ToolResult, simple_tool_result, tool
from tinker_cookbook.tool_use.types import ToolInput

COMMAND_SECONDS = 600  # decision D8: one limit for every command
OUTPUT_CAP = 16_384


class TextArgs:
    """A cookbook tool whose string parameters accept whatever the renderer parsed, converted back to text."""

    def __init__(self, inner):
        self._inner = inner
        self.name, self.description, self.parameters_schema = inner.name, inner.description, inner.parameters_schema
        self._strings = {k for k, v in inner.parameters_schema.get("properties", {}).items() if v.get("type") == "string"}

    def to_spec(self):
        return self._inner.to_spec()

    async def run(self, input: ToolInput) -> ToolResult:
        args = {k: (v if isinstance(v, str) or k not in self._strings else json.dumps(v, indent=2))
                for k, v in input.arguments.items()}
        return await self._inner.run(ToolInput(arguments=args, call_id=input.call_id))


class EltTools:
    def __init__(self, session, command_seconds: int = COMMAND_SECONDS, output_cap: int = OUTPUT_CAP):
        self._session = session
        self._seconds, self._cap = command_seconds, output_cap
        self.commands: list[str] = []
        self.submitted = False

    @property
    def tools(self) -> list:
        return [TextArgs(self.bash), TextArgs(self.write_file), TextArgs(self.submit)]

    @tool
    async def bash(self, command: Annotated[str, "The bash command to run."]) -> ToolResult:
        """Run a shell command in the container. The working directory is /workspace. A command may run for at most 10 minutes. Output longer than 16 KB is cut in the middle."""
        self.commands.append(command)
        result = await self._session.run_command(command, workdir="/workspace", timeout=self._seconds,
                                                 max_output_bytes=self._cap)
        return simple_tool_result(f"exit code: {result.exit_code}\n{result.stdout}", name="bash")

    @tool
    async def write_file(
        self,
        path: Annotated[str, "Path of the file, under /workspace/elt. A relative path is taken from /workspace."],
        content: Annotated[str, "The full content of the file."],
    ) -> ToolResult:
        """Create or overwrite a file under /workspace/elt. Parent directories are created."""
        self.commands.append(f"write_file {path}\n{content}")
        result = await self._session.write_file(path, content)
        if result.exit_code != 0:
            return simple_tool_result(f"error: {result.stdout.strip() or 'the file could not be written'}", name="write_file")
        return simple_tool_result(f"wrote {len(content.encode())} bytes to {path}", name="write_file")

    @tool
    async def submit(self) -> ToolResult:
        """End the task. Call this when the pipeline is finished, or when you cannot make further progress."""
        self.submitted = True
        return simple_tool_result("Submitted. The task has ended.", name="submit", should_stop=True)
