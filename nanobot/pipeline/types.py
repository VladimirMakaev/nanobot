"""Data types for pipeline execution."""

from dataclasses import dataclass, field
from enum import Enum


class StepStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    VERIFYING = "verifying"
    DONE = "done"
    FAILED = "failed"


class PipelineStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    PAUSED = "paused"
    NEEDS_INTERVENTION = "needs_intervention"


@dataclass
class Step:
    """A single step in a pipeline."""
    id: str
    name: str
    executor: str  # "spawn" or "inline"
    plan: str  # path to plan file (relative to project_dir)
    depends_on: list[str] = field(default_factory=list)
    timeout_minutes: int = 30
    verify_commands: list[str] = field(default_factory=list)
    verify_pattern: str = ""
    # Runtime state
    status: StepStatus = StepStatus.PENDING
    attempts: int = 0
    run_id: str | None = None
    task_id: str | None = None  # subagent task_id for spawn executor
    pid: int | None = None
    started_at_ms: int | None = None
    completed_at_ms: int | None = None
    error: str | None = None
    output: str | None = None
    guardrails: list[str] = field(default_factory=list)


@dataclass
class Pipeline:
    """A pipeline of steps to execute."""
    name: str
    project_dir: str
    steps: list[Step]
    work_dir: str = ""  # actual working directory for executors (defaults to project_dir)
    max_retries: int = 3
    status: PipelineStatus = PipelineStatus.PENDING
    created_at_ms: int = 0
    updated_at_ms: int = 0
    channel: str = ""     # originating channel (e.g. "telegram", "cli")
    chat_id: str = ""     # originating chat/user ID

    def get_step(self, step_id: str) -> Step | None:
        """Find a step by ID."""
        for s in self.steps:
            if s.id == step_id:
                return s
        return None

    @property
    def effective_work_dir(self) -> str:
        """Return work_dir if set, otherwise project_dir."""
        return self.work_dir or self.project_dir
