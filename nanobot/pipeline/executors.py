"""Executors for pipeline steps."""

import asyncio
import os
import re
import shutil
import uuid
from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger

from nanobot.pipeline.types import Pipeline, Step

if TYPE_CHECKING:
    from nanobot.agent.subagent import SubagentManager


class Executor(ABC):
    """Base class for step executors."""

    @abstractmethod
    async def launch(self, step: Step, pipeline: Pipeline) -> None:
        """Start execution. Should set step.run_id and step.task_id or step.pid."""

    @abstractmethod
    def is_done(self, step: Step) -> bool:
        """Check if execution has completed."""

    def get_output(self, step: Step) -> str:
        """Get execution output (if available)."""
        return step.output or ""


class SpawnExecutor(Executor):
    """Execute a step via nanobot subagent (SubagentManager.spawn)."""

    def __init__(self, subagent_manager: "SubagentManager"):
        self._manager = subagent_manager

    async def launch(self, step: Step, pipeline: Pipeline) -> None:
        """Read the plan file and spawn a subagent to execute it."""
        plan_path = Path(pipeline.project_dir).expanduser() / step.plan
        if not plan_path.exists():
            raise FileNotFoundError(f"Plan file not found: {plan_path}")

        plan_content = plan_path.read_text()

        # Build prompt with guardrails
        parts = [
            f"Execute the following plan in the project at {pipeline.effective_work_dir}.",
            f"Plan ({step.plan}):\n\n{plan_content}",
        ]
        if step.guardrails:
            parts.append(
                "IMPORTANT guardrails from previous failures:\n"
                + "\n".join(f"- {g}" for g in step.guardrails)
            )

        prompt = "\n\n".join(parts)

        step.run_id = uuid.uuid4().hex[:8]

        # spawn() returns a status message string like "Subagent [...] started (id: XXXXXXXX)."
        result_msg = await self._manager.spawn(
            task=prompt,
            label=f"pipeline:{pipeline.name}:{step.id}",
            origin_channel="system",
            origin_chat_id="pipeline",
        )

        # Extract task_id from the spawn result message
        # Format: "Subagent [...] started (id: XXXXXXXX)."
        match = re.search(r"\(id:\s*(\S+)\)", result_msg)
        if match:
            step.task_id = match.group(1)
        else:
            logger.warning(
                f"Could not extract task_id from spawn result: {result_msg}"
            )

        logger.info(
            f"SpawnExecutor launched step {step.id} "
            f"(run_id={step.run_id}, task_id={step.task_id})"
        )

    def is_done(self, step: Step) -> bool:
        """Check if the subagent task has finished."""
        if not step.task_id:
            return True  # No task was launched
        return step.task_id not in self._manager._running_tasks


class InlineExecutor(Executor):
    """Execute shell commands extracted from a plan file."""

    async def launch(self, step: Step, pipeline: Pipeline) -> None:
        """Read the plan file, extract shell commands, run them sequentially."""
        plan_path = Path(pipeline.project_dir).expanduser() / step.plan
        if not plan_path.exists():
            raise FileNotFoundError(f"Plan file not found: {plan_path}")

        plan_content = plan_path.read_text()
        commands = self._extract_commands(plan_content)

        if not commands:
            step.output = "No commands found in plan file."
            step.run_id = uuid.uuid4().hex[:8]
            logger.info(f"InlineExecutor: no commands found in {step.plan}")
            return

        step.run_id = uuid.uuid4().hex[:8]
        cwd = str(Path(pipeline.effective_work_dir).expanduser())
        outputs: list[str] = []

        for cmd in commands:
            logger.info(f"InlineExecutor [{step.id}]: running: {cmd}")
            try:
                proc = await asyncio.create_subprocess_shell(
                    cmd,
                    cwd=cwd,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                stdout, stderr = await asyncio.wait_for(
                    proc.communicate(),
                    timeout=step.timeout_minutes * 60,
                )
                exit_code = proc.returncode or 0
                out = stdout.decode(errors="replace")
                err = stderr.decode(errors="replace")
                outputs.append(f"$ {cmd}\n{out}")
                if err:
                    outputs.append(f"  stderr: {err}")

                if exit_code != 0:
                    outputs.append(f"  exit code: {exit_code}")
                    step.error = f"Command failed (exit {exit_code}): {cmd}"
                    break
            except asyncio.TimeoutError:
                outputs.append(f"$ {cmd}\n  TIMEOUT")
                step.error = f"Command timed out: {cmd}"
                break
            except Exception as e:
                outputs.append(f"$ {cmd}\n  ERROR: {e}")
                step.error = f"Command error: {e}"
                break

        step.output = "\n".join(outputs)

    def is_done(self, step: Step) -> bool:
        """Inline executor runs synchronously in launch(), always done after."""
        return True

    def _extract_commands(self, plan_content: str) -> list[str]:
        """Extract shell commands from plan markdown.

        Recognises:
        - Lines starting with ``$ `` (dollar-space prefix)
        - Code blocks tagged as ``bash`` or ``sh``
        """
        commands: list[str] = []

        # Extract from ```bash / ```sh code blocks
        for match in re.finditer(
            r"```(?:bash|sh)\n(.*?)```", plan_content, re.DOTALL
        ):
            block = match.group(1).strip()
            for line in block.splitlines():
                line = line.strip()
                if line and not line.startswith("#"):
                    commands.append(line)

        # Extract $ prefix lines (only if no code blocks found)
        if not commands:
            for line in plan_content.splitlines():
                stripped = line.strip()
                if stripped.startswith("$ "):
                    commands.append(stripped[2:])

        return commands


class OCExecutor(Executor):
    """Execute a step via OpenCode (OC) coding agent as a subprocess.

    OC is a dedicated coding agent with its own tool loop. It runs as
    a long-lived process (5-30 minutes) and is best for coding-heavy plans.

    Full conversation logs are saved to:
    ``~/.nanobot/pipelines/<pipeline_name>/logs/<step_id>-<run_id>.log``
    """

    # Default OC binary location (mise-managed)
    DEFAULT_OC_PATH = os.path.expanduser(
        "~/.local/share/mise/installs/opencode/1.2.1/bin/opencode"
    )

    def __init__(self, oc_path: str | None = None, log_dir: Path | None = None):
        self._oc_path = oc_path or self.DEFAULT_OC_PATH
        self._log_base = log_dir or Path.home() / ".nanobot" / "pipelines"
        # Track running processes: run_id -> (process, stdout_task)
        self._processes: dict[str, tuple[asyncio.subprocess.Process, asyncio.Task]] = {}
        # Completed process outputs: run_id -> (output, returncode)
        self._completed: dict[str, tuple[str, int]] = {}

    async def launch(self, step: Step, pipeline: Pipeline) -> None:
        """Start OC as an async subprocess to execute the plan."""
        plan_path = Path(pipeline.project_dir).expanduser() / step.plan
        if not plan_path.exists():
            raise FileNotFoundError(f"Plan file not found: {plan_path}")

        # Resolve OC binary
        oc_bin = self._oc_path
        if not Path(oc_bin).exists():
            # Try finding it on PATH
            found = shutil.which("opencode")
            if found:
                oc_bin = found
            else:
                raise FileNotFoundError(
                    f"OpenCode binary not found at {self._oc_path} "
                    f"and not on PATH"
                )

        plan_content = plan_path.read_text()
        project_dir = str(Path(pipeline.effective_work_dir).expanduser())

        # Build the prompt
        parts = [
            f"Read the plan at {plan_path} and execute all tasks described in it.",
            f"The project is in the current directory: {project_dir}",
            "After making changes, run the project's test command to verify.",
            "All existing tests must still pass after every change.",
        ]
        if step.guardrails:
            parts.append(
                "\nIMPORTANT guardrails from previous failures:\n"
                + "\n".join(f"- {g}" for g in step.guardrails)
            )

        prompt = " ".join(parts)

        step.run_id = uuid.uuid4().hex[:8]

        # Build environment with necessary PATH additions
        env = os.environ.copy()
        extra_paths = [
            str(Path(oc_bin).parent),
            os.path.expanduser("~/.cargo/bin"),
        ]
        env["PATH"] = ":".join(extra_paths) + ":" + env.get("PATH", "")

        # Launch OC as subprocess
        proc = await asyncio.create_subprocess_exec(
            oc_bin, "run", "--format", "json", "--dir", project_dir, prompt,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            env=env,
        )

        step.pid = proc.pid

        # Start a background task to collect output when process finishes
        collect_task = asyncio.create_task(
            self._collect_output(step.run_id, proc, pipeline.name, step.id)
        )
        self._processes[step.run_id] = (proc, collect_task)

        logger.info(
            f"OCExecutor launched step {step.id} "
            f"(run_id={step.run_id}, pid={proc.pid})"
        )

    def is_done(self, step: Step) -> bool:
        """Check if the OC process has terminated."""
        if not step.run_id:
            return True

        # Check if output was already collected
        if step.run_id in self._completed:
            output, returncode = self._completed.pop(step.run_id)
            # Clean up process tracking
            self._processes.pop(step.run_id, None)
            # Store output (last 2000 chars to avoid huge state files)
            step.output = output[-2000:] if len(output) > 2000 else output
            if returncode != 0:
                step.error = (
                    f"OC exited with code {returncode}. "
                    f"Output tail: {output[-500:]}"
                )
            return True

        # Check if process is still in our tracking
        if step.run_id in self._processes:
            proc, _ = self._processes[step.run_id]
            if proc.returncode is not None:
                # Process finished but collect task hasn't completed yet
                # Give it a moment — the collect task will populate _completed
                return False
            return False

        # No process tracked — treat as done (maybe restarted)
        logger.warning(
            f"OCExecutor: no process found for run_id={step.run_id}, "
            f"treating as done"
        )
        return True

    async def _collect_output(
        self, run_id: str, proc: asyncio.subprocess.Process,
        pipeline_name: str = "", step_id: str = "",
    ) -> None:
        """Background task: wait for process to finish and collect output."""
        try:
            stdout_bytes, _ = await proc.communicate()
            output = stdout_bytes.decode(errors="replace") if stdout_bytes else ""
            returncode = proc.returncode or 0

            # Save full conversation log to disk
            if pipeline_name and step_id:
                log_dir = self._log_base / pipeline_name / "logs"
                log_dir.mkdir(parents=True, exist_ok=True)
                log_file = log_dir / f"{step_id}-{run_id}.log"
                try:
                    log_file.write_text(output)
                    logger.info(
                        f"OCExecutor log saved: {log_file} "
                        f"({len(output)} chars)"
                    )
                except Exception as e:
                    logger.warning(f"Failed to save OC log: {e}")

            self._completed[run_id] = (output, returncode)
            logger.info(
                f"OCExecutor process done: run_id={run_id}, "
                f"exit={returncode}, output_len={len(output)}"
            )
        except Exception as e:
            self._completed[run_id] = (f"Error collecting output: {e}", 1)
            logger.error(f"OCExecutor collect error for {run_id}: {e}")
