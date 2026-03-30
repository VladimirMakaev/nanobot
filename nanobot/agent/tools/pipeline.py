"""Pipeline tool — thin CLI wrapper around ralph-pipeline binary.

The old Python PipelineService is deprecated. All pipeline execution
is now handled by the standalone ralph-pipeline daemon (Rust binary).
This tool shells out to `ralph-pipeline` CLI for all operations.
"""

import asyncio
import shutil
from typing import Any

from loguru import logger


from nanobot.agent.tools.base import Tool


class PipelineTool(Tool):
    """Tool for the LLM to create and manage execution pipelines via ralph-pipeline CLI."""

    BINARY = "ralph-pipeline"

    def __init__(self) -> None:
        self._binary = shutil.which(self.BINARY) or f"/usr/local/bin/{self.BINARY}"

    @property
    def name(self) -> str:
        return "pipeline"

    @property
    def description(self) -> str:
        return (
            "Manage execution pipelines for multi-step projects via ralph-pipeline. "
            "Pipelines mechanically drive plan execution, verification, and state transitions. "
            "Actions: create, status, list, pause, resume, cancel, retry, init, amend, events, skip."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": [
                        "create", "status", "list",
                        "pause", "resume", "cancel", "retry",
                        "init", "amend", "events", "skip",
                    ],
                    "description": "Action to perform",
                },
                "config_path": {
                    "type": "string",
                    "description": "Path to pipeline TOML config file (for create/amend)",
                },
                "pipeline_name": {
                    "type": "string",
                    "description": "Pipeline name (for status/pause/resume/cancel/events)",
                },
                "step_id": {
                    "type": "string",
                    "description": "Step ID (for retry/skip)",
                },
                "project_dir": {
                    "type": "string",
                    "description": "Project directory containing PLAN-*.md files (for init)",
                },
            },
            "required": ["action"],
        }

    async def execute(
        self,
        action: str,
        config_path: str | None = None,
        pipeline_name: str | None = None,
        step_id: str | None = None,
        project_dir: str | None = None,
        **kwargs: Any,
    ) -> str:
        """Route action to ralph-pipeline CLI."""
        try:
            if action == "create":
                return await self._run("create", config_path, require="config_path")
            elif action == "status":
                return await self._run("status", pipeline_name, require="pipeline_name")
            elif action == "list":
                return await self._run("list")
            elif action == "pause":
                return await self._run("pause", pipeline_name, require="pipeline_name")
            elif action == "resume":
                return await self._run("resume", pipeline_name, require="pipeline_name")
            elif action == "cancel":
                return await self._run("cancel", pipeline_name, require="pipeline_name")
            elif action == "retry":
                if not pipeline_name:
                    return "Error: pipeline_name is required for retry"
                if not step_id:
                    return "Error: step_id is required for retry"
                return await self._cli("retry", pipeline_name, step_id)
            elif action == "init":
                return await self._run("init", project_dir, require="project_dir")
            elif action == "amend":
                if not pipeline_name:
                    return "Error: pipeline_name is required for amend"
                if not config_path:
                    return "Error: config_path is required for amend"
                return await self._cli("amend", pipeline_name, "--config", config_path)
            elif action == "events":
                return await self._run("events", pipeline_name, require="pipeline_name")
            elif action == "skip":
                if not pipeline_name:
                    return "Error: pipeline_name is required for skip"
                if not step_id:
                    return "Error: step_id is required for skip"
                return await self._cli("skip", pipeline_name, step_id)
            else:
                return f"Unknown action: {action}"
        except Exception as e:
            logger.error(f"Pipeline tool error: {e}")
            return f"Error: {e}"

    async def _run(self, subcommand: str, arg: str | None = None, require: str | None = None) -> str:
        """Run a simple subcommand with optional single argument."""
        if require and not arg:
            return f"Error: {require} is required for {subcommand}"
        args = [subcommand]
        if arg:
            args.append(arg)
        return await self._cli(*args)

    async def _cli(self, *args: str) -> str:
        """Execute ralph-pipeline CLI and return output."""
        cmd = [self._binary, *args]
        logger.debug(f"Pipeline CLI: {' '.join(cmd)}")

        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(
            proc.communicate(),
            timeout=30,
        )

        out = stdout.decode(errors="replace").strip()
        err = stderr.decode(errors="replace").strip()

        if proc.returncode != 0:
            error_msg = err or out or f"Exit code {proc.returncode}"
            return f"Error: {error_msg}"

        return out or "(no output)"
