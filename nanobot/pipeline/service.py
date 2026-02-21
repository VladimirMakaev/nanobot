"""Pipeline service — mechanical plan execution engine."""

import asyncio
import time
from pathlib import Path
from typing import Any, Callable, Coroutine

from loguru import logger

from nanobot.pipeline.executors import Executor
from nanobot.pipeline.store import PipelineStore
from nanobot.pipeline.types import Pipeline, PipelineStatus, Step, StepStatus
from nanobot.pipeline.verifier import Verifier


def _now_ms() -> int:
    return int(time.time() * 1000)


class PipelineService:
    """Drives pipeline execution mechanically.

    Modelled after CronService: runs as an asyncio background task,
    polls state, drives state-machine transitions.  The LLM is only
    called for failure analysis — never for sequencing.
    """

    def __init__(self, store_path: Path):
        self.store = PipelineStore(store_path)
        self.verifier = Verifier()
        self.executors: dict[str, Executor] = {}
        self.on_notify: Callable[..., Coroutine[Any, Any, None]] | None = None
        self.on_agent_call: Callable[[str], Coroutine[Any, Any, str]] | None = None
        self._running = False
        self._poll_task: asyncio.Task[None] | None = None
        self._poll_interval = 10  # seconds
        # run_id/task_id -> (output, status) — populated by mark_executor_done
        self._completed_runs: dict[str, tuple[str, str]] = {}

    # -- lifecycle --

    async def start(self) -> None:
        """Start the background poll loop."""
        self._running = True
        self._poll_task = asyncio.create_task(self._run_loop())
        active = self.store.get_active()
        logger.info(
            f"Pipeline service started ({len(active)} active pipeline(s))"
        )

    def stop(self) -> None:
        """Stop the poll loop."""
        self._running = False
        if self._poll_task:
            self._poll_task.cancel()
            self._poll_task = None

    def register_executor(self, name: str, executor: Executor) -> None:
        """Register an executor by name (e.g. spawn, inline)."""
        self.executors[name] = executor

    # -- public API (called by PipelineTool) --

    def create_pipeline(self, pipeline: Pipeline) -> None:
        """Persist and activate a new pipeline."""
        pipeline.created_at_ms = _now_ms()
        pipeline.status = PipelineStatus.RUNNING
        self.store.save(pipeline)
        logger.info(f"Pipeline {pipeline.name} created with {len(pipeline.steps)} steps")

    def get_status(self, name: str) -> Pipeline | None:
        """Load a pipeline by name."""
        return self.store.load(name)

    def list_all(self) -> list[str]:
        """List all pipeline names."""
        return self.store.list_pipelines()

    def pause(self, name: str) -> bool:
        """Pause a running pipeline."""
        p = self.store.load(name)
        if not p or p.status not in (PipelineStatus.RUNNING, PipelineStatus.PENDING):
            return False
        p.status = PipelineStatus.PAUSED
        self.store.save(p)
        logger.info(f"Pipeline {name} paused")
        return True

    def resume(self, name: str) -> bool:
        """Resume a paused or needs-intervention pipeline."""
        p = self.store.load(name)
        if not p or p.status not in (
            PipelineStatus.PAUSED,
            PipelineStatus.NEEDS_INTERVENTION,
        ):
            return False
        p.status = PipelineStatus.RUNNING
        self.store.save(p)
        logger.info(f"Pipeline {name} resumed")
        return True

    def cancel(self, name: str) -> bool:
        """Cancel a pipeline (mark as failed)."""
        p = self.store.load(name)
        if not p:
            return False
        p.status = PipelineStatus.FAILED
        self.store.save(p)
        logger.info(f"Pipeline {name} cancelled")
        return True

    def retry_step(self, pipeline_name: str, step_id: str) -> bool:
        """Reset a failed step to pending so it retries on next tick."""
        p = self.store.load(pipeline_name)
        if not p:
            return False
        step = p.get_step(step_id)
        if not step or step.status != StepStatus.FAILED:
            return False
        step.status = StepStatus.PENDING
        step.error = None
        # Resume pipeline if it was waiting for intervention
        if p.status == PipelineStatus.NEEDS_INTERVENTION:
            p.status = PipelineStatus.RUNNING
        self.store.save(p)
        logger.info(f"Step {step_id} in pipeline {pipeline_name} reset for retry")
        return True

    # -- subagent completion routing --

    def find_pipeline_by_task_id(self, task_id: str) -> Pipeline | None:
        """Find the pipeline that owns a given subagent task_id."""
        for p in self.store.get_active():
            for step in p.steps:
                if step.task_id == task_id:
                    return p
        return None

    def mark_executor_done(
        self, task_id: str, result: str, status: str
    ) -> None:
        """Called when a subagent belonging to a pipeline completes."""
        self._completed_runs[task_id] = (result, status)
        logger.info(
            f"Pipeline executor done: task_id={task_id}, status={status}"
        )

    # -- internal loop --

    async def _run_loop(self) -> None:
        """Main poll loop."""
        while self._running:
            try:
                await asyncio.sleep(self._poll_interval)
                for pipeline in self.store.get_active():
                    await self._tick(pipeline)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Pipeline tick error: {e}")

    async def _tick(self, pipeline: Pipeline) -> None:
        """Single state-machine tick for one pipeline."""
        changed = False

        # 1. Check running steps for completion
        for step in pipeline.steps:
            if step.status != StepStatus.RUNNING:
                continue

            # Check via _completed_runs (subagent announced)
            if step.task_id and step.task_id in self._completed_runs:
                result, status = self._completed_runs.pop(step.task_id)
                step.output = result
                step.completed_at_ms = _now_ms()
                if status == "ok":
                    step.status = StepStatus.VERIFYING
                else:
                    step.status = StepStatus.FAILED
                    step.error = result
                changed = True
                continue

            # Check via executor.is_done (inline, or subagent removed from _running_tasks)
            executor = self.executors.get(step.executor)
            if executor and executor.is_done(step):
                step.completed_at_ms = _now_ms()
                # For inline executor, check if error was set during launch
                if step.error:
                    step.status = StepStatus.FAILED
                else:
                    step.status = StepStatus.VERIFYING
                changed = True
                continue

            # Check timeout
            if step.started_at_ms:
                elapsed_min = (_now_ms() - step.started_at_ms) / 60_000
                if elapsed_min > step.timeout_minutes:
                    step.status = StepStatus.FAILED
                    step.error = f"Timeout after {step.timeout_minutes} minutes"
                    step.completed_at_ms = _now_ms()
                    changed = True

        # 2. Run verification for VERIFYING steps
        for step in pipeline.steps:
            if step.status != StepStatus.VERIFYING:
                continue
            result = await self.verifier.verify(step, pipeline.project_dir)
            if result.passed:
                step.status = StepStatus.DONE
                logger.info(
                    f"Step {step.id} DONE (attempt {step.attempts + 1})"
                )
                if self.on_notify:
                    await self.on_notify(
                        f"Pipeline {pipeline.name}: step {step.id} "
                        f"({step.name}) completed successfully.",
                        channel=pipeline.channel,
                        chat_id=pipeline.chat_id,
                    )
            else:
                step.status = StepStatus.FAILED
                step.error = f"Verification failed:\n{result.summary}"
            changed = True

        # 3. Handle failures (retry or escalate)
        for step in pipeline.steps:
            if step.status != StepStatus.FAILED:
                continue

            if step.attempts < pipeline.max_retries:
                # Ask LLM for failure analysis if callback is available
                if self.on_agent_call and step.error:
                    try:
                        guardrail = await self.on_agent_call(
                            f"A pipeline step failed. Analyze the error and "
                            f"suggest a brief guardrail (1-2 sentences) to "
                            f"prevent this on retry.\n\n"
                            f"Step: {step.name}\n"
                            f"Plan: {step.plan}\n"
                            f"Error: {step.error}\n"
                            f"Attempt: {step.attempts + 1}/{pipeline.max_retries}"
                        )
                        step.guardrails.append(guardrail)
                    except Exception as e:
                        logger.warning(f"Failed to get guardrail analysis: {e}")

                step.status = StepStatus.PENDING
                step.attempts += 1
                step.error = None
                step.run_id = None
                step.task_id = None
                step.pid = None
                step.started_at_ms = None
                step.completed_at_ms = None
                logger.info(
                    f"Step {step.id} retry {step.attempts}/{pipeline.max_retries}"
                )
                changed = True
            else:
                pipeline.status = PipelineStatus.NEEDS_INTERVENTION
                logger.warning(
                    f"Pipeline {pipeline.name}: step {step.id} failed "
                    f"after {step.attempts} attempts — needs intervention"
                )
                if self.on_notify:
                    await self.on_notify(
                        f"Pipeline {pipeline.name}: step {step.id} "
                        f"({step.name}) failed after {step.attempts} attempts. "
                        f"Error: {step.error}\n"
                        f"Pipeline is paused — use `pipeline retry` to retry "
                        f"or fix the plan and resume.",
                        channel=pipeline.channel,
                        chat_id=pipeline.chat_id,
                    )
                changed = True

        # 4. Launch PENDING steps whose dependencies are met
        for step in pipeline.steps:
            if step.status != StepStatus.PENDING:
                continue

            # Check dependencies
            deps_met = all(
                (dep_step := pipeline.get_step(d)) is not None
                and dep_step.status == StepStatus.DONE
                for d in step.depends_on
            )
            if not deps_met:
                continue

            executor = self.executors.get(step.executor)
            if not executor:
                step.status = StepStatus.FAILED
                step.error = f"Unknown executor: {step.executor}"
                changed = True
                continue

            try:
                await executor.launch(step, pipeline)
                step.status = StepStatus.RUNNING
                step.started_at_ms = _now_ms()
                logger.info(f"Launched step {step.id} ({step.executor})")
                changed = True
            except Exception as e:
                step.status = StepStatus.FAILED
                step.error = str(e)
                logger.error(f"Failed to launch step {step.id}: {e}")
                changed = True

        # 5. Check if pipeline is complete
        if all(s.status == StepStatus.DONE for s in pipeline.steps):
            pipeline.status = PipelineStatus.DONE
            logger.info(
                f"Pipeline {pipeline.name} COMPLETE "
                f"({len(pipeline.steps)} steps)"
            )
            if self.on_notify:
                await self.on_notify(
                    f"Pipeline {pipeline.name} completed successfully! "
                    f"All {len(pipeline.steps)} steps done.",
                    channel=pipeline.channel,
                    chat_id=pipeline.chat_id,
                )
            changed = True

        if changed:
            self.store.save(pipeline)
