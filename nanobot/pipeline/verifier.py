"""Verification runner for pipeline steps."""

import asyncio
from dataclasses import dataclass

from loguru import logger

from nanobot.pipeline.types import Step


@dataclass
class CommandResult:
    """Result of a single verification command."""
    command: str
    passed: bool
    stdout: str
    stderr: str
    exit_code: int


@dataclass
class VerifyResult:
    """Aggregate result of step verification."""
    passed: bool
    results: list[CommandResult]

    @property
    def summary(self) -> str:
        """Human-readable summary."""
        lines = []
        for r in self.results:
            status = "PASS" if r.passed else "FAIL"
            lines.append(f"[{status}] {r.command} (exit {r.exit_code})")
            if not r.passed and r.stderr:
                lines.append(f"  stderr: {r.stderr[:200]}")
        return "\n".join(lines)


class Verifier:
    """Run verification commands for a pipeline step."""

    async def verify(self, step: Step, project_dir: str) -> VerifyResult:
        """Run all verify_commands for a step.

        If the step has no verify_commands, verification auto-passes.

        Verification is purely exit-code based: each command must return 0.
        Use grep/test in your commands to check for specific patterns.
        The legacy ``verify_pattern`` field is ignored — embed pattern
        checks directly in your verify_commands instead.
        """
        if not step.verify_commands:
            return VerifyResult(passed=True, results=[])

        results: list[CommandResult] = []
        for cmd in step.verify_commands:
            result = await self._run_command(cmd, project_dir)
            results.append(result)

        passed = all(r.passed for r in results)
        logger.info(
            f"Verification for step {step.id}: "
            f"{'PASSED' if passed else 'FAILED'} "
            f"({sum(r.passed for r in results)}/{len(results)} commands)"
        )
        return VerifyResult(passed=passed, results=results)

    async def _run_command(
        self, cmd: str, cwd: str, timeout: int = 120
    ) -> CommandResult:
        """Run a single shell command and return the result."""
        try:
            proc = await asyncio.create_subprocess_shell(
                cmd,
                cwd=cwd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout_bytes, stderr_bytes = await asyncio.wait_for(
                proc.communicate(), timeout=timeout
            )
            exit_code = proc.returncode or 0
            return CommandResult(
                command=cmd,
                passed=exit_code == 0,
                stdout=stdout_bytes.decode(errors="replace"),
                stderr=stderr_bytes.decode(errors="replace"),
                exit_code=exit_code,
            )
        except asyncio.TimeoutError:
            return CommandResult(
                command=cmd,
                passed=False,
                stdout="",
                stderr=f"Command timed out after {timeout}s",
                exit_code=-1,
            )
        except Exception as e:
            return CommandResult(
                command=cmd,
                passed=False,
                stdout="",
                stderr=str(e),
                exit_code=-1,
            )
