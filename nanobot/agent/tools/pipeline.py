"""Pipeline tool for LLM interaction with the pipeline service."""

import re
import tomllib
from pathlib import Path
from typing import Any, TYPE_CHECKING

from loguru import logger

from nanobot.agent.tools.base import Tool
from nanobot.pipeline.types import Pipeline, Step, StepStatus, PipelineStatus

if TYPE_CHECKING:
    from nanobot.pipeline.service import PipelineService


class PipelineTool(Tool):
    """Tool for the LLM to create and manage execution pipelines."""

    def __init__(self, pipeline_service: "PipelineService"):
        self._service = pipeline_service
        self._channel = ""
        self._chat_id = ""

    def set_context(self, channel: str, chat_id: str) -> None:
        """Set the current session context."""
        self._channel = channel
        self._chat_id = chat_id

    @property
    def name(self) -> str:
        return "pipeline"

    @property
    def description(self) -> str:
        return (
            "Manage execution pipelines for multi-step projects. "
            "Pipelines mechanically drive plan execution, verification, "
            "and state transitions. "
            "Actions: create, status, list, pause, resume, cancel, retry, init."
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
                        "pause", "resume", "cancel", "retry", "init",
                    ],
                    "description": "Action to perform",
                },
                "config_path": {
                    "type": "string",
                    "description": (
                        "Path to pipeline TOML config file (for create)"
                    ),
                },
                "pipeline_name": {
                    "type": "string",
                    "description": (
                        "Pipeline name (for status/pause/resume/cancel)"
                    ),
                },
                "step_id": {
                    "type": "string",
                    "description": "Step ID (for retry)",
                },
                "project_dir": {
                    "type": "string",
                    "description": (
                        "Project directory containing PLAN-*.md files (for init)"
                    ),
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
        if action == "create":
            return self._create(config_path)
        elif action == "status":
            return self._status(pipeline_name)
        elif action == "list":
            return self._list()
        elif action == "pause":
            return self._pause(pipeline_name)
        elif action == "resume":
            return self._resume(pipeline_name)
        elif action == "cancel":
            return self._cancel(pipeline_name)
        elif action == "retry":
            return self._retry(pipeline_name, step_id)
        elif action == "init":
            return self._init(project_dir)
        return f"Unknown action: {action}"

    # -- actions --

    def _init(self, project_dir: str | None) -> str:
        """Generate pipeline.toml from PLAN-*.md files in a directory."""
        if not project_dir:
            return "Error: project_dir is required for init"

        dirpath = Path(project_dir).expanduser()
        if not dirpath.is_dir():
            return f"Error: directory not found: {dirpath}"

        # Find PLAN-*.md files sorted numerically
        plan_files = sorted(
            dirpath.glob("PLAN-*.md"),
            key=lambda p: self._plan_sort_key(p.name),
        )
        if not plan_files:
            return f"Error: no PLAN-*.md files found in {dirpath}"

        # Infer pipeline name from directory name
        pipeline_name = dirpath.name.replace(" ", "-").lower()

        steps: list[dict[str, Any]] = []
        prev_id: str | None = None

        for plan_file in plan_files:
            content = plan_file.read_text(encoding="utf-8")
            step_id = plan_file.stem.lower()  # e.g. "plan-01"
            name = self._extract_heading(content) or step_id
            executor = self._infer_executor(content)
            verify_commands = self._extract_verify_commands(content)

            step: dict[str, Any] = {
                "id": step_id,
                "name": name,
                "executor": executor,
                "plan": plan_file.name,
            }
            if prev_id:
                step["depends_on"] = [prev_id]
            if verify_commands:
                step["verify_commands"] = verify_commands

            steps.append(step)
            prev_id = step_id

        # Build TOML content
        toml_lines = [
            "[pipeline]",
            f'name = "{pipeline_name}"',
            f'project_dir = "{dirpath}"',
            "max_retries = 3",
            "",
        ]
        for s in steps:
            toml_lines.append("[[steps]]")
            toml_lines.append(f'id = "{s["id"]}"')
            toml_lines.append(f'name = "{s["name"]}"')
            toml_lines.append(f'executor = "{s["executor"]}"')
            toml_lines.append(f'plan = "{s["plan"]}"')
            if "depends_on" in s:
                deps = ", ".join(f'"{d}"' for d in s["depends_on"])
                toml_lines.append(f"depends_on = [{deps}]")
            if "verify_commands" in s:
                cmds = ", ".join(f'"{c}"' for c in s["verify_commands"])
                toml_lines.append(f"verify_commands = [{cmds}]")
            toml_lines.append("")

        toml_content = "\n".join(toml_lines)

        # Write pipeline.toml
        out_path = dirpath / "pipeline.toml"
        out_path.write_text(toml_content, encoding="utf-8")

        return (
            f"Generated {out_path} with {len(steps)} steps:\n\n"
            f"{toml_content}\n"
            f"Review and then run: pipeline create config_path={out_path}"
        )

    @staticmethod
    def _plan_sort_key(filename: str) -> tuple[int, str]:
        """Sort PLAN-01.md, PLAN-02.md numerically."""
        m = re.search(r"PLAN-(\d+)", filename)
        return (int(m.group(1)), filename) if m else (999, filename)

    @staticmethod
    def _extract_heading(content: str) -> str:
        """Extract the first # heading from markdown."""
        for line in content.splitlines():
            line = line.strip()
            if line.startswith("# "):
                return line[2:].strip()
        return ""

    @staticmethod
    def _infer_executor(content: str) -> str:
        """Infer executor type from plan content.

        Returns "inline" if the plan contains ONLY bash/sh code blocks
        and no prose task items. Returns "spawn" otherwise.
        """
        has_code_blocks = bool(re.findall(r"```(?:bash|sh)\b", content))
        # Look for prose task items (numbered or bulleted action items
        # outside of code blocks)
        stripped = re.sub(r"```.*?```", "", content, flags=re.DOTALL)
        # Also strip Verification/Done When sections -- checklist items
        # there are checks, not work items
        stripped = re.sub(
            r"^##\s+(?:Verification|Done When)\b.*?(?=^##\s|\Z)",
            "", stripped, flags=re.MULTILINE | re.DOTALL,
        )
        has_prose_tasks = bool(
            re.search(r"^\s*(?:\d+\.|[-*])\s+(?!```)", stripped, re.MULTILINE)
        )
        if has_code_blocks and not has_prose_tasks:
            return "inline"
        return "spawn"

    @staticmethod
    def _extract_verify_commands(content: str) -> list[str]:
        """Extract verification commands from ## Verification section."""
        # Find Verification section
        m = re.search(
            r"^##\s+Verification\b(.*?)(?=^##\s|\Z)",
            content,
            re.MULTILINE | re.DOTALL,
        )
        if not m:
            return []

        section = m.group(1)
        commands: list[str] = []
        for line in section.splitlines():
            line = line.strip()
            # Match checklist items containing backtick commands
            if line.startswith("- [ ]") or line.startswith("- [x]"):
                # Extract commands from backticks
                ticks = re.findall(r"`([^`]+)`", line)
                commands.extend(ticks)
        return commands

    def _create(self, config_path: str | None) -> str:
        if not config_path:
            return "Error: config_path is required for create"

        path = Path(config_path).expanduser()
        if not path.exists():
            return f"Error: config file not found: {path}"

        try:
            with open(path, "rb") as f:
                data = tomllib.load(f)
        except Exception as e:
            return f"Error parsing TOML: {e}"

        pipeline_cfg = data.get("pipeline", {})
        name = pipeline_cfg.get("name")
        project_dir = pipeline_cfg.get("project_dir")
        if not name or not project_dir:
            return "Error: pipeline.name and pipeline.project_dir are required"

        # Check for existing pipeline with same name
        existing = self._service.get_status(name)
        if existing and existing.status in (
            PipelineStatus.RUNNING, PipelineStatus.PENDING
        ):
            return (
                f"Error: pipeline {name} already exists and is "
                f"{existing.status.value}. Cancel it first."
            )

        steps_data = data.get("steps", [])
        if not steps_data:
            return "Error: no steps defined in pipeline config"

        steps = [
            Step(
                id=s["id"],
                name=s.get("name", s["id"]),
                executor=s.get("executor", "spawn"),
                plan=s["plan"],
                depends_on=s.get("depends_on", []),
                timeout_minutes=s.get("timeout_minutes", 30),
                verify_commands=s.get("verify_commands", []),
                verify_pattern=s.get("verify_pattern", ""),
            )
            for s in steps_data
        ]

        pipeline = Pipeline(
            name=name,
            project_dir=str(Path(project_dir).expanduser()),
            steps=steps,
            work_dir=str(Path(pipeline_cfg["work_dir"]).expanduser()) if pipeline_cfg.get("work_dir") else "",
            max_retries=pipeline_cfg.get("max_retries", 3),
        )

        pipeline.channel = self._channel
        pipeline.chat_id = self._chat_id

        self._service.create_pipeline(pipeline)

        step_list = "\n".join(
            f"  - {s.id}: {s.name} ({s.executor})" for s in steps
        )
        return (
            f"Pipeline {name} created with {len(steps)} steps:\n"
            f"{step_list}\n\n"
            f"Pipeline is now running. Use `pipeline status` to monitor."
        )

    def _status(self, name: str | None) -> str:
        if not name:
            return "Error: pipeline_name is required for status"

        p = self._service.get_status(name)
        if not p:
            return f"Pipeline {name} not found."

        lines = [
            f"Pipeline: {p.name}",
            f"Status: {p.status.value}",
            f"Project: {p.project_dir}",
            f"Max retries: {p.max_retries}",
            "",
            "Steps:",
        ]

        for s in p.steps:
            status_icon = {
                StepStatus.PENDING: "○",
                StepStatus.RUNNING: "▶",
                StepStatus.VERIFYING: "🔍",
                StepStatus.DONE: "✓",
                StepStatus.FAILED: "✗",
            }.get(s.status, "?")

            line = f"  {status_icon} {s.id}: {s.name} [{s.status.value}]"
            if s.attempts > 0:
                line += f" (attempt {s.attempts + 1})"
            if s.error:
                line += f"\n      Error: {s.error[:200]}"
            lines.append(line)

        done = sum(1 for s in p.steps if s.status == StepStatus.DONE)
        lines.append(f"\nProgress: {done}/{len(p.steps)} steps complete")

        return "\n".join(lines)

    def _list(self) -> str:
        names = self._service.list_all()
        if not names:
            return "No pipelines found."

        lines = []
        for name in names:
            p = self._service.get_status(name)
            if p:
                done = sum(1 for s in p.steps if s.status == StepStatus.DONE)
                lines.append(
                    f"  - {p.name}: {p.status.value} "
                    f"({done}/{len(p.steps)} steps)"
                )
        return "Pipelines:\n" + "\n".join(lines)

    def _pause(self, name: str | None) -> str:
        if not name:
            return "Error: pipeline_name is required for pause"
        if self._service.pause(name):
            return f"Pipeline {name} paused."
        return f"Cannot pause pipeline {name} (not running or not found)."

    def _resume(self, name: str | None) -> str:
        if not name:
            return "Error: pipeline_name is required for resume"
        if self._service.resume(name):
            return f"Pipeline {name} resumed."
        return f"Cannot resume pipeline {name} (not paused or not found)."

    def _cancel(self, name: str | None) -> str:
        if not name:
            return "Error: pipeline_name is required for cancel"
        if self._service.cancel(name):
            return f"Pipeline {name} cancelled."
        return f"Pipeline {name} not found."

    def _retry(self, name: str | None, step_id: str | None) -> str:
        if not name:
            return "Error: pipeline_name is required for retry"
        if not step_id:
            return "Error: step_id is required for retry"
        if self._service.retry_step(name, step_id):
            return (
                f"Step {step_id} in pipeline {name} reset for retry. "
                f"Will execute on next tick."
            )
        return (
            f"Cannot retry step {step_id} in pipeline {name} "
            f"(not found or not failed)."
        )
