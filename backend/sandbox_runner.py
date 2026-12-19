"""Isolated sandbox runner for executing untrusted student Python code."""

from pydantic import BaseModel


DEFAULT_TIMEOUT_SECONDS = 5.0
DEFAULT_MEMORY_LIMIT_MB = 128


class SandboxResult(BaseModel):
    """Result returned by a single sandboxed code execution."""

    stdout: str = ""
    stderr: str = ""
    exit_code: int = 0
    timed_out: bool = False
    duration_ms: float = 0.0


class SandboxRunner:
    """Executes Python code inside an isolated local or Docker sandbox."""

    def __init__(
        self,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        memory_limit_mb: int = DEFAULT_MEMORY_LIMIT_MB,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self.memory_limit_mb = memory_limit_mb

    def run(self, source_code: str, stdin_data: str = "") -> SandboxResult:
        """Run Python source code with optional stdin inside the sandbox."""
        raise NotImplementedError("Sandbox execution will be implemented in a later step.")
