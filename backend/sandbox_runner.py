"""Isolated Docker sandbox runner for executing untrusted student Python code."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

StatusType = Literal["ok", "tle", "mle", "re"]

DEFAULT_IMAGE = os.getenv("SANDBOX_IMAGE", "code-lab-python:3.12")
DEFAULT_TIMEOUT_SECONDS = 5.0
DEFAULT_MEMORY_LIMIT_MB = 128
DEFAULT_CPU_LIMIT = 0.5
DEFAULT_PIDS_LIMIT = 64
MAX_OUTPUT_CHARS = 65_536
MAX_SOURCE_BYTES = 65_536
MAX_STDIN_BYTES = 65_536


class SandboxResult(BaseModel):
    """Structured execution result returned by the Docker sandbox."""

    status: StatusType
    stdout: str = ""
    stderr: str = ""
    duration_ms: float = 0.0

    def to_json(self) -> str:
        """Serialize the sandbox result to a JSON string."""
        return self.model_dump_json()


def _truncate_output(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    """Cap captured stdout/stderr so runaway prints cannot exhaust host memory."""
    if len(text) <= limit:
        return text
    return text[:limit] + "\n...[output truncated]"


def _classify_status(exit_code: int, stderr: str) -> StatusType:
    """Map container exit code and stderr to ok, mle, or re."""
    if exit_code == 0:
        return "ok"
    # Exit code 137 indicates SIGKILL (Docker OOM killer when swap == memory).
    if exit_code == 137 or "MemoryError" in stderr or "Cannot allocate memory" in stderr:
        return "mle"
    return "re"


def _format_error_stderr(status: StatusType, stderr: str, memory_limit_mb: int) -> str:
    """Attach clear diagnostic context for memory bombs and runtime failures."""
    if status == "mle":
        note = (
            f"Memory Limit Exceeded (MLE): Process exceeded the {memory_limit_mb} MB "
            "sandbox memory limit."
        )
        return _truncate_output(f"{stderr}\n{note}".strip() if stderr else note)
    return _truncate_output(stderr)


class SandboxRunner:
    """Executes Python code inside an isolated Docker container."""

    def __init__(
        self,
        image: str = DEFAULT_IMAGE,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        memory_limit_mb: int = DEFAULT_MEMORY_LIMIT_MB,
        cpu_limit: float = DEFAULT_CPU_LIMIT,
        pids_limit: int = DEFAULT_PIDS_LIMIT,
        docker_bin: str = "docker",
        max_source_bytes: int = MAX_SOURCE_BYTES,
        max_stdin_bytes: int = MAX_STDIN_BYTES,
    ) -> None:
        self.image = image
        self.timeout_seconds = timeout_seconds
        self.memory_limit_mb = memory_limit_mb
        self.cpu_limit = cpu_limit
        self.pids_limit = pids_limit
        self.docker_bin = docker_bin
        self.max_source_bytes = max_source_bytes
        self.max_stdin_bytes = max_stdin_bytes

    def build_docker_command(self, code_dir: Path, container_name: str) -> list[str]:
        """Build the hardened `docker run` argument list."""
        memory_flag = f"{self.memory_limit_mb}m"
        return [
            self.docker_bin,
            "run",
            "--rm",
            "--name",
            container_name,
            "--network=none",
            f"--memory={memory_flag}",
            f"--memory-swap={memory_flag}",
            f"--cpus={self.cpu_limit}",
            f"--pids-limit={self.pids_limit}",
            "--read-only",
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,size=16m",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges:true",
            "-i",
            "-v",
            f"{code_dir.resolve()}:/sandbox/code:ro",
            self.image,
            "python3",
            "/sandbox/code/solution.py",
        ]

    def _force_remove_container(self, container_name: str) -> None:
        """Best-effort cleanup if a timed-out container is still running."""
        try:
            subprocess.run(
                [self.docker_bin, "rm", "-f", container_name],
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            )
        except Exception:
            pass

    def _validate_inputs(self, source_code: str, stdin_data: str) -> str | None:
        """Validate source code and stdin byte sizes before launching Docker."""
        source_bytes = len(source_code.encode("utf-8", errors="replace"))
        if source_bytes > self.max_source_bytes:
            return f"Input Limit Exceeded: source_code ({source_bytes} bytes) exceeds {self.max_source_bytes} byte limit."

        stdin_bytes = len(stdin_data.encode("utf-8", errors="replace"))
        if stdin_bytes > self.max_stdin_bytes:
            return f"Input Limit Exceeded: stdin ({stdin_bytes} bytes) exceeds {self.max_stdin_bytes} byte limit."

        return None

    def run(self, source_code: str, stdin_data: str = "") -> SandboxResult:
        """Execute Python source code inside Docker and return a SandboxResult."""
        validation_error = self._validate_inputs(source_code, stdin_data)
        if validation_error is not None:
            return SandboxResult(status="re", stdout="", stderr=validation_error, duration_ms=0.0)

        container_name = f"codelab-{uuid.uuid4().hex[:12]}"
        start = time.perf_counter()
        tmp_path = Path(tempfile.mkdtemp(prefix="codelab_")).resolve()

        try:
            script_path = (tmp_path / "solution.py").resolve()
            if not script_path.is_relative_to(tmp_path):
                return SandboxResult(
                    status="re",
                    stdout="",
                    stderr="Invalid sandbox script path.",
                    duration_ms=0.0,
                )

            script_path.write_text(source_code, encoding="utf-8")
            try:
                os.chmod(tmp_path, 0o755)
                os.chmod(script_path, 0o644)
            except OSError:
                pass

            cmd = self.build_docker_command(tmp_path, container_name)

            try:
                completed = subprocess.run(
                    cmd,
                    input=stdin_data,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=self.timeout_seconds,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                self._force_remove_container(container_name)
                duration_ms = round((time.perf_counter() - start) * 1000, 2)
                raw_stdout = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
                raw_stderr = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
                timeout_note = (
                    f"Time Limit Exceeded (TLE): Execution exceeded the {self.timeout_seconds}s "
                    "limit (possible infinite loop)."
                )
                combined_stderr = f"{raw_stderr}\n{timeout_note}".strip()
                return SandboxResult(
                    status="tle",
                    stdout=_truncate_output(raw_stdout),
                    stderr=_truncate_output(combined_stderr),
                    duration_ms=duration_ms,
                )
            except FileNotFoundError:
                duration_ms = round((time.perf_counter() - start) * 1000, 2)
                return SandboxResult(
                    status="re",
                    stdout="",
                    stderr=f"Docker executable '{self.docker_bin}' was not found on PATH.",
                    duration_ms=duration_ms,
                )
            except OSError as exc:
                duration_ms = round((time.perf_counter() - start) * 1000, 2)
                return SandboxResult(
                    status="re",
                    stdout="",
                    stderr=f"Failed to launch sandbox container: {exc}",
                    duration_ms=duration_ms,
                )
        finally:
            shutil.rmtree(tmp_path, ignore_errors=True)

        duration_ms = round((time.perf_counter() - start) * 1000, 2)
        stdout = _truncate_output(completed.stdout or "")
        raw_stderr = completed.stderr or ""
        status = _classify_status(completed.returncode, raw_stderr)
        stderr = _format_error_stderr(status, raw_stderr, self.memory_limit_mb)
        return SandboxResult(
            status=status,
            stdout=stdout,
            stderr=stderr,
            duration_ms=duration_ms,
        )

    def run_json(self, source_code: str, stdin_data: str = "") -> str:
        """Execute code and return the result serialized as a JSON string."""
        return self.run(source_code=source_code, stdin_data=stdin_data).to_json()


def run_in_sandbox(
    source_code: str,
    stdin_data: str = "",
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    memory_limit_mb: int = DEFAULT_MEMORY_LIMIT_MB,
    cpu_limit: float = DEFAULT_CPU_LIMIT,
    image: str = DEFAULT_IMAGE,
) -> dict[str, Any]:
    """Convenience function returning structured JSON-ready dict output."""
    runner = SandboxRunner(
        image=image,
        timeout_seconds=timeout_seconds,
        memory_limit_mb=memory_limit_mb,
        cpu_limit=cpu_limit,
    )
    return runner.run(source_code=source_code, stdin_data=stdin_data).model_dump()
