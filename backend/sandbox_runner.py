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
VerdictType = Literal["AC", "WA", "TLE", "MLE", "RE"]
LanguageType = Literal["python", "c", "cpp", "java", "javascript"]

LANGUAGE_FILENAMES: dict[str, str] = {
    "python": "solution.py",
    "c": "solution.c",
    "cpp": "solution.cpp",
    "java": "Main.java",
    "javascript": "solution.js",
}

DEFAULT_IMAGE = os.getenv("SANDBOX_IMAGE", "code-lab-python:3.12")
DEFAULT_TIMEOUT_SECONDS = 5.0
DEFAULT_MEMORY_LIMIT_MB = 128
DEFAULT_CPU_LIMIT = 0.5
DEFAULT_PIDS_LIMIT = 64
DEFAULT_SANDBOX_USER = "10001:10001"
MAX_OUTPUT_CHARS = 65_536
MAX_SOURCE_BYTES = 65_536
MAX_STDIN_BYTES = 65_536


class SandboxResult(BaseModel):
    """Structured execution result returned by the Docker sandbox."""

    status: StatusType
    verdict: VerdictType = "RE"
    exit_code: int | None = None
    stdout: str = ""
    stderr: str = ""
    duration_ms: float = 0.0

    def to_json(self) -> str:
        """Serialize the sandbox result to a JSON string."""
        return self.model_dump_json()


def _normalize_output(text: str) -> str:
    """Normalize line endings and trailing whitespace for AC/WA verdict checks."""
    return text.replace("\r\n", "\n").rstrip()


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


def classify_verdict(
    status: StatusType,
    stdout: str = "",
    expected_stdout: str | None = None,
) -> VerdictType:
    """Map execution status and optional expected stdout to AC, WA, TLE, MLE, or RE."""
    if status == "tle":
        return "TLE"
    if status == "mle":
        return "MLE"
    if status == "re":
        return "RE"
    if expected_stdout is not None and _normalize_output(stdout) != _normalize_output(expected_stdout):
        return "WA"
    return "AC"


def _format_error_stderr(
    status: StatusType,
    stderr: str,
    memory_limit_mb: int,
    exit_code: int | None = None,
) -> str:
    """Attach clear diagnostic context for memory bombs and container/runtime failures."""
    if status == "mle":
        note = (
            f"Memory Limit Exceeded (MLE): Process exceeded the {memory_limit_mb} MB "
            "sandbox memory limit."
        )
        return _truncate_output(f"{stderr}\n{note}".strip() if stderr else note)
    if status == "re" and exit_code in (125, 126, 127):
        note = f"Sandbox container runtime error (docker exit code {exit_code})."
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
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive.")
        if memory_limit_mb < 16:
            raise ValueError("memory_limit_mb must be at least 16 MB.")
        if cpu_limit <= 0:
            raise ValueError("cpu_limit must be positive.")
        if pids_limit < 8:
            raise ValueError("pids_limit must be at least 8.")

        self.image = image
        self.timeout_seconds = timeout_seconds
        self.memory_limit_mb = memory_limit_mb
        self.cpu_limit = cpu_limit
        self.pids_limit = pids_limit
        self.docker_bin = docker_bin
        self.max_source_bytes = max_source_bytes
        self.max_stdin_bytes = max_stdin_bytes

    def build_docker_command(
        self,
        code_dir: Path,
        container_name: str,
        language: LanguageType = "python",
    ) -> list[str]:
        """Build the hardened `docker run` argument list for the selected language."""
        memory_flag = f"{self.memory_limit_mb}m"
        filename = LANGUAGE_FILENAMES.get(language, "solution.py")
        if language == "c":
            exec_cmd = ["sh", "-c", f"gcc /sandbox/code/{filename} -O2 -o /tmp/app && /tmp/app"]
        elif language == "cpp":
            exec_cmd = ["sh", "-c", f"g++ /sandbox/code/{filename} -O2 -o /tmp/app && /tmp/app"]
        elif language == "java":
            exec_cmd = ["sh", "-c", f"javac -d /tmp /sandbox/code/{filename} && java -cp /tmp Main"]
        elif language == "javascript":
            exec_cmd = ["node", f"/sandbox/code/{filename}"]
        else:
            exec_cmd = ["python3", "-I", f"/sandbox/code/{filename}"]

        return [
            self.docker_bin,
            "run",
            "--rm",
            "--name",
            container_name,
            "--network=none",
            "--user",
            DEFAULT_SANDBOX_USER,
            f"--memory={memory_flag}",
            f"--memory-swap={memory_flag}",
            f"--cpus={self.cpu_limit}",
            f"--pids-limit={self.pids_limit}",
            "--ulimit",
            "nofile=64:64",
            "--ulimit",
            "fsize=1048576:1048576",
            "--read-only",
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,nodev,size=16m" if language == "python" else "/tmp:rw,nosuid,nodev,size=32m",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges:true",
            "-i",
            "-v",
            f"{code_dir.resolve()}:/sandbox/code:ro",
            self.image,
            *exec_cmd,
        ]

    def _force_remove_container(self, container_name: str) -> None:
        """Best-effort cleanup if a timed-out or crashed container is still running."""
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
            return (
                f"Input Limit Exceeded: source_code ({source_bytes} bytes) "
                f"exceeds {self.max_source_bytes} byte limit."
            )

        stdin_bytes = len(stdin_data.encode("utf-8", errors="replace"))
        if stdin_bytes > self.max_stdin_bytes:
            return (
                f"Input Limit Exceeded: stdin ({stdin_bytes} bytes) "
                f"exceeds {self.max_stdin_bytes} byte limit."
            )

        return None

    def run(
        self,
        source_code: str,
        stdin_data: str = "",
        expected_stdout: str | None = None,
        language: LanguageType = "python",
    ) -> SandboxResult:
        """Execute source code inside Docker and return a SandboxResult."""
        validation_error = self._validate_inputs(source_code, stdin_data)
        if validation_error is not None:
            return SandboxResult(
                status="re",
                verdict="RE",
                exit_code=None,
                stdout="",
                stderr=validation_error,
                duration_ms=0.0,
            )

        container_name = f"codelab-{uuid.uuid4().hex[:12]}"
        start = time.perf_counter()
        tmp_path = Path(tempfile.mkdtemp(prefix="codelab_")).resolve()
        container_pending_cleanup = False
        filename = LANGUAGE_FILENAMES.get(language, "solution.py")

        try:
            script_path = (tmp_path / filename).resolve()
            if not script_path.is_relative_to(tmp_path):
                return SandboxResult(
                    status="re",
                    verdict="RE",
                    exit_code=None,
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

            cmd = (
                self.build_docker_command(tmp_path, container_name)
                if language == "python"
                else self.build_docker_command(tmp_path, container_name, language=language)
            )
            container_pending_cleanup = True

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
                container_pending_cleanup = False
            except subprocess.TimeoutExpired as exc:
                self._force_remove_container(container_name)
                container_pending_cleanup = False
                duration_ms = round((time.perf_counter() - start) * 1000, 2)
                raw_stdout = (
                    exc.stdout.decode("utf-8", errors="replace")
                    if isinstance(exc.stdout, bytes)
                    else (exc.stdout or "")
                )
                raw_stderr = (
                    exc.stderr.decode("utf-8", errors="replace")
                    if isinstance(exc.stderr, bytes)
                    else (exc.stderr or "")
                )
                timeout_note = (
                    f"Time Limit Exceeded (TLE): Execution exceeded the {self.timeout_seconds}s "
                    "limit (possible infinite loop)."
                )
                combined_stderr = f"{raw_stderr}\n{timeout_note}".strip()
                return SandboxResult(
                    status="tle",
                    verdict="TLE",
                    exit_code=None,
                    stdout=_truncate_output(raw_stdout),
                    stderr=_truncate_output(combined_stderr),
                    duration_ms=duration_ms,
                )
            except FileNotFoundError:
                container_pending_cleanup = False
                duration_ms = round((time.perf_counter() - start) * 1000, 2)
                return SandboxResult(
                    status="re",
                    verdict="RE",
                    exit_code=None,
                    stdout="",
                    stderr=f"Docker executable '{self.docker_bin}' was not found on PATH.",
                    duration_ms=duration_ms,
                )
            except (OSError, subprocess.SubprocessError) as exc:
                self._force_remove_container(container_name)
                container_pending_cleanup = False
                duration_ms = round((time.perf_counter() - start) * 1000, 2)
                return SandboxResult(
                    status="re",
                    verdict="RE",
                    exit_code=None,
                    stdout="",
                    stderr=f"Failed to launch sandbox container: {exc}",
                    duration_ms=duration_ms,
                )
        finally:
            if container_pending_cleanup:
                self._force_remove_container(container_name)
            shutil.rmtree(tmp_path, ignore_errors=True)

        duration_ms = round((time.perf_counter() - start) * 1000, 2)
        stdout = _truncate_output(completed.stdout or "")
        raw_stderr = completed.stderr or ""
        status = _classify_status(completed.returncode, raw_stderr)
        verdict = classify_verdict(status, stdout=stdout, expected_stdout=expected_stdout)
        stderr = _format_error_stderr(
            status,
            raw_stderr,
            self.memory_limit_mb,
            exit_code=completed.returncode,
        )
        return SandboxResult(
            status=status,
            verdict=verdict,
            exit_code=completed.returncode,
            stdout=stdout,
            stderr=stderr,
            duration_ms=duration_ms,
        )

    def run_json(
        self,
        source_code: str,
        stdin_data: str = "",
        expected_stdout: str | None = None,
    ) -> str:
        """Execute code and return the result serialized as a JSON string."""
        return self.run(
            source_code=source_code,
            stdin_data=stdin_data,
            expected_stdout=expected_stdout,
        ).to_json()


def run_in_sandbox(
    source_code: str,
    stdin_data: str = "",
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    memory_limit_mb: int = DEFAULT_MEMORY_LIMIT_MB,
    cpu_limit: float = DEFAULT_CPU_LIMIT,
    image: str = DEFAULT_IMAGE,
    expected_stdout: str | None = None,
) -> dict[str, Any]:
    """Convenience function returning structured JSON-ready dict output."""
    runner = SandboxRunner(
        image=image,
        timeout_seconds=timeout_seconds,
        memory_limit_mb=memory_limit_mb,
        cpu_limit=cpu_limit,
    )
    return runner.run(
        source_code=source_code,
        stdin_data=stdin_data,
        expected_stdout=expected_stdout,
    ).model_dump()
