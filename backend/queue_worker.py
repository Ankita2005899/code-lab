"""Background job queue worker for code grading and diff checking."""

from __future__ import annotations

import os
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any, Literal

try:
    import redis
except ImportError:  # Allow in-memory fallback even when redis package isn't installed
    redis = None  # type: ignore[assignment]
from pydantic import BaseModel, Field

from backend.diff_checker import (
    DiffResult,
    SubmissionDiffReport,
    compare_submissions,
    compute_diff,
)
from backend.grader import (
    ExecutionMode,
    GradeReport,
    Grader,
    GradingMode,
    ProblemDefinition,
    TestCase,
    load_problem,
)
from backend.sandbox_runner import SandboxRunner

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
QUEUE_NAME = os.getenv("CODE_LAB_QUEUE", "code_lab:jobs")
RESULT_PREFIX = os.getenv("CODE_LAB_RESULT_PREFIX", "code_lab:result")
DEFAULT_PROBLEMS_DIR = Path(__file__).resolve().parent.parent / "tests"

JobStatus = Literal["queued", "running", "completed", "failed"]


class SubmissionJob(BaseModel):
    """Schema representing a queued student submission job."""

    submission_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    student_id: str = "anonymous"
    problem_id: str = "sum-two-numbers"
    source_code: str
    reference_code: str | None = None
    problem_path: str | None = None
    grading_mode: GradingMode = "test_case"
    execution_mode: ExecutionMode = "auto_grade"
    reference_output_note: str = ""
    test_cases: list[TestCase] | None = None
    time_limit_seconds: float = 5.0
    memory_limit_mb: int = 128
    metadata: dict[str, Any] = Field(default_factory=dict)


class SubmissionRecord(BaseModel):
    """Stored submission state and results keyed by submission_id."""

    submission_id: str
    student_id: str = "anonymous"
    problem_id: str
    status: JobStatus = "queued"
    grading_mode: GradingMode = "test_case"
    execution_mode: ExecutionMode = "auto_grade"
    needs_faculty_review: bool = False
    source_code: str = ""
    grade: GradeReport | None = None
    diff: SubmissionDiffReport | None = None
    live_diffs: dict[str, DiffResult] = Field(default_factory=dict)
    error: str | None = None
    created_at: float = Field(default_factory=time.time)
    completed_at: float | None = None


class QueueWorker:
    """Queue worker using Redis when available, with an in-memory fallback."""

    def __init__(
        self,
        redis_url: str = REDIS_URL,
        queue_name: str = QUEUE_NAME,
        result_prefix: str = RESULT_PREFIX,
        runner: SandboxRunner | None = None,
        problems_dir: Path = DEFAULT_PROBLEMS_DIR,
        force_memory: bool = False,
    ) -> None:
        self.redis_url = redis_url
        self.queue_name = queue_name
        self.result_prefix = result_prefix
        self.problems_dir = Path(problems_dir)
        self.grader = Grader(runner=runner)

        self._lock = threading.Lock()
        self._memory_queue: deque[str] = deque()
        self._memory_results: dict[str, str] = {}
        self._memory_order: list[str] = []
        self._redis_client: Any | None = None
        self._stop_event = threading.Event()
        self._worker_thread: threading.Thread | None = None

        if not force_memory:
            self._redis_client = self._try_connect_redis(redis_url)

    @property
    def backend_mode(self) -> Literal["redis", "memory"]:
        """Return whether the worker is actively using Redis or the in-memory fallback."""
        return "redis" if self._redis_client is not None else "memory"

    @staticmethod
    def _try_connect_redis(redis_url: str) -> Any | None:
        if redis is None:
            return None
        try:
            client = redis.Redis.from_url(
                redis_url,
                decode_responses=True,
                socket_connect_timeout=0.5,
                socket_timeout=1.0,
            )
            client.ping()
            return client
        except Exception:
            return None

    def _result_key(self, submission_id: str) -> str:
        return f"{self.result_prefix}:{submission_id}"

    def _index_key(self) -> str:
        return f"{self.result_prefix}:ids"

    def _save_record(self, record: SubmissionRecord) -> None:
        payload = record.model_dump_json()
        if self._redis_client is not None:
            try:
                self._redis_client.set(self._result_key(record.submission_id), payload)
                return
            except Exception:
                self._redis_client = None

        with self._lock:
            if record.submission_id not in self._memory_results:
                self._memory_order.append(record.submission_id)
            self._memory_results[record.submission_id] = payload

    def _register_submission_id(self, submission_id: str) -> None:
        if self._redis_client is not None:
            try:
                self._redis_client.lpush(self._index_key(), submission_id)
                return
            except Exception:
                self._redis_client = None

        with self._lock:
            if submission_id not in self._memory_order:
                self._memory_order.append(submission_id)

    def enqueue(self, job: SubmissionJob) -> SubmissionRecord:
        """Persist initial queued record and push job onto Redis or memory queue."""
        record = SubmissionRecord(
            submission_id=job.submission_id,
            student_id=job.student_id,
            problem_id=job.problem_id,
            status="queued",
            grading_mode=job.grading_mode,
            execution_mode=job.execution_mode,
            needs_faculty_review=(job.grading_mode == "sandbox_review" or job.execution_mode == "sandbox_review"),
            source_code=job.source_code,
        )
        self._register_submission_id(job.submission_id)
        self._save_record(record)

        job_payload = job.model_dump_json()
        if self._redis_client is not None:
            try:
                self._redis_client.rpush(self.queue_name, job_payload)
                return record
            except Exception:
                self._redis_client = None

        with self._lock:
            self._memory_queue.append(job_payload)
        return record

    def get_result(self, submission_id: str) -> SubmissionRecord | None:
        """Fetch a stored SubmissionRecord keyed by submission_id."""
        if self._redis_client is not None:
            try:
                raw = self._redis_client.get(self._result_key(submission_id))
                return SubmissionRecord.model_validate_json(raw) if raw else None
            except Exception:
                self._redis_client = None

        with self._lock:
            raw = self._memory_results.get(submission_id)
        return SubmissionRecord.model_validate_json(raw) if raw else None

    def list_results(self, limit: int = 50) -> list[SubmissionRecord]:
        """Return recent submission records ordered newest first."""
        ids: list[str] = []
        if self._redis_client is not None:
            try:
                ids = self._redis_client.lrange(self._index_key(), 0, max(0, limit - 1))
            except Exception:
                self._redis_client = None

        if not ids:
            with self._lock:
                ids = list(reversed(self._memory_order[-limit:]))

        records: list[SubmissionRecord] = []
        for sid in ids:
            rec = self.get_result(sid)
            if rec is not None:
                records.append(rec)
        return records

    def _pop_job_payload(self, timeout: int = 1) -> str | None:
        if self._redis_client is not None:
            try:
                item = self._redis_client.blpop(self.queue_name, timeout=max(1, timeout))
                return item[1] if item else None
            except Exception:
                self._redis_client = None

        with self._lock:
            if self._memory_queue:
                return self._memory_queue.popleft()
        return None

    def _resolve_problem(self, job: SubmissionJob) -> ProblemDefinition:
        if job.grading_mode == "sandbox_review" or job.execution_mode == "sandbox_review":
            return ProblemDefinition(
                id=job.problem_id,
                title=job.problem_id,
                description=job.problem_id,
                grading_mode="sandbox_review",
                execution_mode="sandbox_review",
                reference_output_note=job.reference_output_note,
                time_limit_seconds=job.time_limit_seconds,
                memory_limit_mb=job.memory_limit_mb,
                test_cases=job.test_cases or [],
            )

        if job.test_cases is not None:
            return ProblemDefinition(
                id=job.problem_id,
                title=job.problem_id,
                description=job.problem_id,
                grading_mode=job.grading_mode,
                execution_mode=job.execution_mode,
                reference_output_note=job.reference_output_note,
                time_limit_seconds=job.time_limit_seconds,
                memory_limit_mb=job.memory_limit_mb,
                test_cases=job.test_cases,
            )

        if job.problem_path:
            return load_problem(job.problem_path)

        candidate = self.problems_dir / f"{job.problem_id}.json"
        if candidate.exists():
            return load_problem(candidate)

        sample = self.problems_dir / "sample_problem.json"
        if sample.exists():
            problem = load_problem(sample)
            if problem.id == job.problem_id:
                return problem

        raise FileNotFoundError(f"Problem definition not found for '{job.problem_id}'.")

    def _find_peer_submission(self, job: SubmissionJob) -> SubmissionRecord | None:
        """Find another student's recent submission on the same problem for diff review."""
        for existing in self.list_results(limit=50):
            if (
                existing.submission_id != job.submission_id
                and existing.problem_id == job.problem_id
                and existing.student_id != job.student_id
                and existing.status == "completed"
                and existing.source_code.strip()
            ):
                return existing
        return None

    def _execute_job(self, job: SubmissionJob) -> SubmissionRecord:
        existing = self.get_result(job.submission_id)
        created_at = existing.created_at if existing else time.time()

        running_record = SubmissionRecord(
            submission_id=job.submission_id,
            student_id=job.student_id,
            problem_id=job.problem_id,
            status="running",
            grading_mode=job.grading_mode,
            execution_mode=job.execution_mode,
            needs_faculty_review=(job.grading_mode == "sandbox_review" or job.execution_mode == "sandbox_review"),
            source_code=job.source_code,
            created_at=created_at,
        )
        self._save_record(running_record)

        try:
            problem = self._resolve_problem(job)
            grade_report = self.grader.grade_problem(problem, job.source_code)

            live_diffs: dict[str, DiffResult] = {}
            if problem.grading_mode != "sandbox_review":
                for outcome in grade_report.cases:
                    if not outcome.hidden and outcome.expected_stdout is not None:
                        live_diffs[outcome.name] = compute_diff(
                            expected=outcome.expected_stdout,
                            actual=outcome.actual_stdout or "",
                            label_expected=f"{outcome.name}:expected",
                            label_actual=f"{outcome.name}:actual",
                        )

            diff_report: SubmissionDiffReport | None = None
            if job.reference_code is not None:
                diff_report = compare_submissions(
                    code_a=job.source_code,
                    code_b=job.reference_code,
                    label_a=f"{job.submission_id}.py",
                    label_b="reference.py",
                )
            else:
                peer = self._find_peer_submission(job)
                if peer is not None:
                    diff_report = compare_submissions(
                        code_a=job.source_code,
                        code_b=peer.source_code,
                        label_a=f"{job.submission_id}.py",
                        label_b=f"{peer.submission_id}.py",
                    )

            completed_record = SubmissionRecord(
                submission_id=job.submission_id,
                student_id=job.student_id,
                problem_id=job.problem_id,
                status="completed",
                grading_mode=problem.grading_mode,
                execution_mode=problem.execution_mode,
                needs_faculty_review=grade_report.needs_faculty_review,
                source_code=job.source_code,
                grade=grade_report,
                diff=diff_report,
                live_diffs=live_diffs,
                created_at=created_at,
                completed_at=time.time(),
            )
            self._save_record(completed_record)
            return completed_record
        except Exception as exc:
            failed_record = SubmissionRecord(
                submission_id=job.submission_id,
                student_id=job.student_id,
                problem_id=job.problem_id,
                status="failed",
                grading_mode=job.grading_mode,
                execution_mode=job.execution_mode,
                needs_faculty_review=(job.grading_mode == "sandbox_review" or job.execution_mode == "sandbox_review"),
                source_code=job.source_code,
                error=str(exc),
                created_at=created_at,
                completed_at=time.time(),
            )
            self._save_record(failed_record)
            return failed_record

    def process_next(self, timeout: int = 1) -> SubmissionRecord | None:
        """Pull one job from Redis or the in-memory queue and process it."""
        raw_payload = self._pop_job_payload(timeout=timeout)
        if raw_payload is None:
            return None
        job = SubmissionJob.model_validate_json(raw_payload)
        return self._execute_job(job)

    def run_forever(self, poll_interval: float = 0.1) -> None:
        """Continuously process queued submissions until stop() is called."""
        self._stop_event.clear()
        while not self._stop_event.is_set():
            processed = self.process_next(timeout=1)
            if processed is None and self.backend_mode == "memory":
                self._stop_event.wait(poll_interval)

    def start_background(self, poll_interval: float = 0.1) -> None:
        """Start the worker loop in a daemon thread."""
        if self._worker_thread is not None and self._worker_thread.is_alive():
            return
        self._stop_event.clear()
        self._worker_thread = threading.Thread(
            target=self.run_forever,
            kwargs={"poll_interval": poll_interval},
            daemon=True,
            name="code-lab-worker",
        )
        self._worker_thread.start()

    def stop(self) -> None:
        """Signal the worker loop to stop cleanly."""
        self._stop_event.set()
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=2.0)


if __name__ == "__main__":
    worker = QueueWorker()
    print(f"Starting QueueWorker in '{worker.backend_mode}' mode...")
    try:
        worker.run_forever()
    except KeyboardInterrupt:
        worker.stop()
