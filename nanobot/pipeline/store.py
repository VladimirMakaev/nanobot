"""Pipeline state persistence."""

import json
import time
from pathlib import Path

from loguru import logger

from nanobot.pipeline.types import Pipeline, PipelineStatus, Step, StepStatus


def _now_ms() -> int:
    return int(time.time() * 1000)


class PipelineStore:
    """Read/write pipeline state as JSON files.

    Layout: ``<store_path>/<name>/state.json``
    """

    def __init__(self, store_path: Path):
        self.store_path = store_path
        self.store_path.mkdir(parents=True, exist_ok=True)

    # -- public API --

    def load(self, name: str) -> Pipeline | None:
        """Load a pipeline by name. Returns None if not found."""
        path = self._state_path(name)
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text())
            return self._from_dict(data)
        except Exception as e:
            logger.warning(f"Failed to load pipeline {name}: {e}")
            return None

    def save(self, pipeline: Pipeline) -> None:
        """Persist pipeline state to disk."""
        pipeline.updated_at_ms = _now_ms()
        path = self._state_path(pipeline.name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self._to_dict(pipeline), indent=2))

    def list_pipelines(self) -> list[str]:
        """Return names of all stored pipelines."""
        if not self.store_path.exists():
            return []
        return sorted(
            d.name
            for d in self.store_path.iterdir()
            if d.is_dir() and (d / "state.json").exists()
        )

    def get_active(self) -> list[Pipeline]:
        """Return pipelines that are running or pending."""
        active: list[Pipeline] = []
        for name in self.list_pipelines():
            p = self.load(name)
            if p and p.status in (PipelineStatus.PENDING, PipelineStatus.RUNNING):
                active.append(p)
        return active

    def delete(self, name: str) -> bool:
        """Remove a pipeline from disk."""
        path = self._state_path(name)
        if path.exists():
            path.unlink()
            # Remove parent dir if empty
            parent = path.parent
            if parent.exists() and not any(parent.iterdir()):
                parent.rmdir()
            return True
        return False

    # -- internal --

    def _state_path(self, name: str) -> Path:
        return self.store_path / name / "state.json"

    def _to_dict(self, pipeline: Pipeline) -> dict:
        return {
            "name": pipeline.name,
            "project_dir": pipeline.project_dir,
            "work_dir": pipeline.work_dir,
            "max_retries": pipeline.max_retries,
            "status": pipeline.status.value,
            "created_at_ms": pipeline.created_at_ms,
            "updated_at_ms": pipeline.updated_at_ms,
            "channel": pipeline.channel,
            "chat_id": pipeline.chat_id,
            "steps": [
                {
                    "id": s.id,
                    "name": s.name,
                    "executor": s.executor,
                    "plan": s.plan,
                    "depends_on": s.depends_on,
                    "timeout_minutes": s.timeout_minutes,
                    "verify_commands": s.verify_commands,
                    "verify_pattern": s.verify_pattern,
                    "status": s.status.value,
                    "attempts": s.attempts,
                    "run_id": s.run_id,
                    "task_id": s.task_id,
                    "pid": s.pid,
                    "started_at_ms": s.started_at_ms,
                    "completed_at_ms": s.completed_at_ms,
                    "error": s.error,
                    "output": s.output,
                    "guardrails": s.guardrails,
                }
                for s in pipeline.steps
            ],
        }

    def _from_dict(self, data: dict) -> Pipeline:
        steps = [
            Step(
                id=s["id"],
                name=s["name"],
                executor=s["executor"],
                plan=s["plan"],
                depends_on=s.get("depends_on", []),
                timeout_minutes=s.get("timeout_minutes", 30),
                verify_commands=s.get("verify_commands", []),
                verify_pattern=s.get("verify_pattern", ""),
                status=StepStatus(s.get("status", "pending")),
                attempts=s.get("attempts", 0),
                run_id=s.get("run_id"),
                task_id=s.get("task_id"),
                pid=s.get("pid"),
                started_at_ms=s.get("started_at_ms"),
                completed_at_ms=s.get("completed_at_ms"),
                error=s.get("error"),
                output=s.get("output"),
                guardrails=s.get("guardrails", []),
            )
            for s in data.get("steps", [])
        ]
        return Pipeline(
            name=data["name"],
            project_dir=data["project_dir"],
            steps=steps,
            work_dir=data.get("work_dir", ""),
            max_retries=data.get("max_retries", 3),
            status=PipelineStatus(data.get("status", "pending")),
            created_at_ms=data.get("created_at_ms", 0),
            updated_at_ms=data.get("updated_at_ms", 0),
            channel=data.get("channel", ""),
            chat_id=data.get("chat_id", ""),
        )
