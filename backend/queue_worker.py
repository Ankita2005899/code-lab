"""Background job queue worker for code grading and diff checking."""

from __future__ import annotations

import heapq
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Literal

try:
    import redis
except ImportError:  # Allow in-memory fallback even when redis package isn't installed
    redis = None  # type: ignore[assignment]
from pydantic import BaseModel, Field, ValidationError

from backend.diff_checker import (
    DiffResult,
    SubmissionDiffReport,
    compare_submissions,
    compute_diff,
)
from backend.exam_telemetry import compute_code_sha256
from backend.persistence import SQLiteStore
from backend.grader import (
    ExecutionMode,
    GradeReport,
    Grader,
    GradingMode,
    MatchMode,
    ProblemDefinition,
    TestCase,
    load_problem,
)
from backend.sandbox_runner import LanguageType, SandboxRunner

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
QUEUE_NAME = os.getenv("CODE_LAB_QUEUE", "code_lab:jobs")
RESULT_PREFIX = os.getenv("CODE_LAB_RESULT_PREFIX", "code_lab:result")
DEFAULT_PROBLEMS_DIR = Path(__file__).resolve().parent.parent / "tests"
DEFAULT_WORKERS = max(1, int(os.getenv("CODE_LAB_WORKERS", "4")))
DEFAULT_MAX_RETRIES = 2

JobStatus = Literal["queued", "retrying", "running", "completed", "failed"]


class SubmissionJob(BaseModel):
    """Schema representing a queued student submission job."""

    submission_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    student_id: str = "anonymous"
    problem_id: str = "sum-two-numbers"
    language: LanguageType = "python"
    source_code: str
    reference_code: str | None = None
    problem_path: str | None = None
    grading_mode: GradingMode = "test_case"
    execution_mode: ExecutionMode = "auto_grade"
    match_mode: MatchMode = "normalized"
    reference_output_note: str = ""
    rubric: list[str] = Field(default_factory=list)
    test_cases: list[TestCase] | None = None
    time_limit_seconds: float = 5.0
    memory_limit_mb: int = 128
    priority: int = Field(default=0, ge=0, le=10)
    attempt: int = Field(default=1, ge=1)
    max_retries: int = Field(default=DEFAULT_MAX_RETRIES, ge=0, le=5)
    enqueued_seq: int = Field(default=0, ge=0)
    exam_session_id: str | None = None
    tab_switch_count: int = 0
    code_sha256: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class SubmissionRecord(BaseModel):
    """Stored submission state and results keyed by submission_id."""

    submission_id: str
    student_id: str = "anonymous"
    problem_id: str
    language: LanguageType = "python"
    status: JobStatus = "queued"
    grading_mode: GradingMode = "test_case"
    execution_mode: ExecutionMode = "auto_grade"
    needs_faculty_review: bool = False
    priority: int = 0
    attempt: int = 1
    max_retries: int = DEFAULT_MAX_RETRIES
    exam_session_id: str | None = None
    tab_switch_count: int = 0
    code_sha256: str = ""
    source_code: str = ""
    grade: GradeReport | None = None
    diff: SubmissionDiffReport | None = None
    live_diffs: dict[str, DiffResult] = Field(default_factory=dict)
    error_code: str | None = None
    error: str | None = None
    retry_history: list[str] = Field(default_factory=list)
    created_at: float = Field(default_factory=time.time)
    started_at: float | None = None
    updated_at: float = Field(default_factory=time.time)
    completed_at: float | None = None


class QueueWorker:
    """Priority + FIFO queue worker using Redis when available, with an offline/LAN memory fallback."""

    def __init__(
        self,
        redis_url: str = REDIS_URL,
        queue_name: str = QUEUE_NAME,
        result_prefix: str = RESULT_PREFIX,
        runner: SandboxRunner | None = None,
        problems_dir: Path = DEFAULT_PROBLEMS_DIR,
        force_memory: bool = False,
        storage: SQLiteStore | None = None,
        artifacts_dir: Path | None = None,
        worker_count: int = DEFAULT_WORKERS,
    ) -> None:
        self.redis_url = redis_url
        self.queue_name = queue_name
        self.result_prefix = result_prefix
        self.problems_dir = Path(problems_dir)
        self.grader = Grader(runner=runner)
        self._storage = storage
        self.artifacts_dir = Path(artifacts_dir) if artifacts_dir is not None else None
        if self.artifacts_dir is not None:
            self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.worker_count = max(1, worker_count)

        self._lock = threading.Lock()
        self._seq_counter = 0
        # Min-heap items: (-priority, seq, submission_id, job_json)
        self._memory_heap: list[tuple[int, int, str, str]] = []
        self._memory_results: dict[str, str] = {}
        self._memory_jobs: dict[str, str] = {}
        self._memory_order: list[str] = []
        self._redis_client: Any | None = None
        self._fallback_reason: str | None = "Forced in-memory mode." if force_memory else None
        self._stop_event = threading.Event()
        self._worker_thread: threading.Thread | None = None
        self._worker_threads: list[threading.Thread] = []

        if not force_memory:
            client, err = self._try_connect_redis(redis_url)
            self._redis_client = client
            if client is None and err:
                self._fallback_reason = err

    @property
    def backend_mode(self) -> Literal["redis", "memory"]:
        """Return whether the worker is actively using Redis or the in-memory fallback."""
        return "redis" if self._redis_client is not None else "memory"

    @property
    def fallback_reason(self) -> str | None:
        """Return why the worker is using in-memory fallback, if applicable."""
        return self._fallback_reason

    @staticmethod
    def _try_connect_redis(redis_url: str) -> tuple[Any | None, str | None]:
        if redis is None:
            return None, "redis package is not installed; using in-memory fallback."
        try:
            client = redis.Redis.from_url(
                redis_url,
                decode_responses=True,
                socket_connect_timeout=0.5,
                socket_timeout=1.0,
            )
            client.ping()
            return client, None
        except Exception as exc:
            return None, f"Redis unavailable ({exc}); using in-memory fallback."

    def _switch_to_memory(self, exc: Exception) -> None:
        self._redis_client = None
        self._fallback_reason = f"Redis connection lost ({exc}); fell back to in-memory queue."

    def _result_key(self, submission_id: str) -> str:
        return f"{self.result_prefix}:{submission_id}"

    def _job_key(self, submission_id: str) -> str:
        return f"{self.result_prefix}:job:{submission_id}"

    def _index_key(self) -> str:
        return f"{self.result_prefix}:ids"

    def _pq_key(self) -> str:
        return f"{self.queue_name}:pq"

    def _seq_key(self) -> str:
        return f"{self.queue_name}:seq"

    @staticmethod
    def _priority_score(priority: int, seq: int) -> float:
        """Encode (-priority, seq) into a monotonic float score for Redis ZSET."""
        return float((-priority * 1_000_000_000) + seq)

    def _next_sequence(self) -> int:
        if self._redis_client is not None:
            try:
                return int(self._redis_client.incr(self._seq_key()))
            except Exception as exc:
                self._switch_to_memory(exc)

        with self._lock:
            self._seq_counter += 1
            return self._seq_counter

    def _write_artifact(self, record: SubmissionRecord, payload: str) -> None:
        """Persist a JSON artifact for terminal submission states when artifacts_dir is configured."""
        if self.artifacts_dir is None or record.status not in ("completed", "failed"):
            return
        try:
            self.artifacts_dir.mkdir(parents=True, exist_ok=True)
            artifact_path = (self.artifacts_dir / f"{record.submission_id}.json").resolve()
            if artifact_path.is_relative_to(self.artifacts_dir.resolve()):
                artifact_path.write_text(payload, encoding="utf-8")
        except OSError:
            pass

    def _save_record(self, record: SubmissionRecord) -> None:
        record.updated_at = time.time()
        payload = record.model_dump_json()
        if self._storage is not None:
            self._storage.save_submission_record(record.submission_id, record.created_at, payload)
        self._write_artifact(record, payload)

        if self._redis_client is not None:
            try:
                self._redis_client.set(self._result_key(record.submission_id), payload)
                return
            except Exception as exc:
                self._switch_to_memory(exc)

        with self._lock:
            if record.submission_id not in self._memory_order:
                self._memory_order.append(record.submission_id)
            self._memory_results[record.submission_id] = payload

    def _save_job_snapshot(self, job: SubmissionJob) -> None:
        payload = job.model_dump_json()
        if self._storage is not None:
            self._storage.save_submission_job(job.submission_id, time.time(), payload)

        if self._redis_client is not None:
            try:
                self._redis_client.set(self._job_key(job.submission_id), payload)
                return
            except Exception as exc:
                self._switch_to_memory(exc)

        with self._lock:
            self._memory_jobs[job.submission_id] = payload

    def _load_job_snapshot(self, submission_id: str) -> SubmissionJob | None:
        if self._redis_client is not None:
            try:
                raw = self._redis_client.get(self._job_key(submission_id))
                if raw:
                    return SubmissionJob.model_validate_json(raw)
            except Exception as exc:
                self._switch_to_memory(exc)

        with self._lock:
            raw = self._memory_jobs.get(submission_id)
        if raw:
            return SubmissionJob.model_validate_json(raw)

        if self._storage is not None:
            stored = self._storage.get_submission_job(submission_id)
            if stored:
                return SubmissionJob.model_validate_json(stored)
        return None

    def _register_submission_id(self, submission_id: str) -> None:
        if self._redis_client is not None:
            try:
                self._redis_client.lrem(self._index_key(), 0, submission_id)
                self._redis_client.lpush(self._index_key(), submission_id)
                return
            except Exception as exc:
                self._switch_to_memory(exc)

        with self._lock:
            if submission_id in self._memory_order:
                self._memory_order.remove(submission_id)
            self._memory_order.append(submission_id)

    def _push_job(self, job: SubmissionJob) -> None:
        job_payload = job.model_dump_json()
        if self._redis_client is not None:
            try:
                score = self._priority_score(job.priority, job.enqueued_seq)
                self._redis_client.zadd(self._pq_key(), {job_payload: score})
                return
            except Exception as exc:
                self._switch_to_memory(exc)

        with self._lock:
            heapq.heappush(
                self._memory_heap,
                (-job.priority, job.enqueued_seq, job.submission_id, job_payload),
            )

    def enqueue(self, job: SubmissionJob) -> SubmissionRecord:
        """Persist initial queued record and push job onto Redis or memory queue."""
        seq = self._next_sequence()
        digest = job.code_sha256 or compute_code_sha256(job.source_code)
        queued_job = job.model_copy(update={"enqueued_seq": seq, "code_sha256": digest})
        is_review = (
            queued_job.grading_mode == "sandbox_review"
            or queued_job.execution_mode == "sandbox_review"
        )
        now = time.time()
        record = SubmissionRecord(
            submission_id=queued_job.submission_id,
            student_id=queued_job.student_id,
            problem_id=queued_job.problem_id,
            language=queued_job.language,
            status="queued",
            grading_mode=queued_job.grading_mode,
            execution_mode=queued_job.execution_mode,
            needs_faculty_review=is_review,
            priority=queued_job.priority,
            attempt=queued_job.attempt,
            max_retries=queued_job.max_retries,
            exam_session_id=queued_job.exam_session_id,
            tab_switch_count=queued_job.tab_switch_count,
            code_sha256=digest,
            source_code=queued_job.source_code,
            created_at=now,
            updated_at=now,
        )
        self._register_submission_id(queued_job.submission_id)
        self._save_job_snapshot(queued_job)
        self._save_record(record)
        self._push_job(queued_job)
        return record

    def retry_submission(self, submission_id: str, priority: int | None = None) -> SubmissionRecord | None:
        """Re-enqueue an existing failed or completed submission with a fresh attempt."""
        existing = self.get_result(submission_id)
        if existing is None:
            return None
        if existing.status in ("queued", "retrying", "running"):
            raise ValueError(f"Submission '{submission_id}' is already {existing.status}.")

        snapshot = self._load_job_snapshot(submission_id)
        if snapshot is None:
            snapshot = SubmissionJob(
                submission_id=existing.submission_id,
                student_id=existing.student_id,
                problem_id=existing.problem_id,
                source_code=existing.source_code,
                grading_mode=existing.grading_mode,
                execution_mode=existing.execution_mode,
                priority=existing.priority,
                max_retries=existing.max_retries,
            )

        seq = self._next_sequence()
        next_priority = snapshot.priority if priority is None else priority
        retried_job = snapshot.model_copy(
            update={
                "attempt": 1,
                "priority": next_priority,
                "enqueued_seq": seq,
            }
        )
        retried_record = existing.model_copy(
            update={
                "status": "queued",
                "priority": next_priority,
                "attempt": 1,
                "grade": None,
                "diff": None,
                "live_diffs": {},
                "error_code": None,
                "error": None,
                "started_at": None,
                "completed_at": None,
            }
        )
        self._save_job_snapshot(retried_job)
        self._save_record(retried_record)
        self._push_job(retried_job)
        return retried_record

    def queue_depth(self) -> int:
        """Return the number of jobs currently waiting in the queue."""
        if self._redis_client is not None:
            try:
                return int(self._redis_client.zcard(self._pq_key()))
            except Exception as exc:
                self._switch_to_memory(exc)

        with self._lock:
            return len(self._memory_heap)

    def queue_position(self, submission_id: str) -> int | None:
        """Return 1-based queue position for a waiting submission, or None if not queued."""
        if self._redis_client is not None:
            try:
                entries = self._redis_client.zrange(self._pq_key(), 0, -1)
                for idx, raw in enumerate(entries, start=1):
                    try:
                        if SubmissionJob.model_validate_json(raw).submission_id == submission_id:
                            return idx
                    except ValidationError:
                        continue
                return None
            except Exception as exc:
                self._switch_to_memory(exc)

        with self._lock:
            ordered = sorted(self._memory_heap, key=lambda item: (item[0], item[1]))
            for idx, (_, _, sid, _) in enumerate(ordered, start=1):
                if sid == submission_id:
                    return idx
        return None

    def get_result(self, submission_id: str) -> SubmissionRecord | None:
        """Fetch a stored SubmissionRecord keyed by submission_id."""
        if self._redis_client is not None:
            try:
                raw = self._redis_client.get(self._result_key(submission_id))
                if raw:
                    return SubmissionRecord.model_validate_json(raw)
            except Exception as exc:
                self._switch_to_memory(exc)

        with self._lock:
            raw = self._memory_results.get(submission_id)
        if raw:
            return SubmissionRecord.model_validate_json(raw)

        if self._storage is not None:
            stored = self._storage.get_submission_record(submission_id)
            if stored:
                return SubmissionRecord.model_validate_json(stored)
        return None

    def list_results(self, limit: int = 50) -> list[SubmissionRecord]:
        """Return recent submission records ordered newest first."""
        if self._storage is not None:
            rows = self._storage.list_submission_records(limit=limit)
            if rows:
                return [SubmissionRecord.model_validate_json(raw) for raw in rows]

        ids: list[str] = []
        if self._redis_client is not None:
            try:
                ids = self._redis_client.lrange(self._index_key(), 0, max(0, limit - 1))
            except Exception as exc:
                self._switch_to_memory(exc)

        if not ids:
            with self._lock:
                ids = list(reversed(self._memory_order[-limit:]))

        records: list[SubmissionRecord] = []
        for sid in ids:
            rec = self.get_result(sid)
            if rec is not None:
                records.append(rec)
        return records

    def delete_submission(self, submission_id: str) -> bool:
        """Delete a submission record, job snapshot, and JSON artifact if present."""
        removed = False
        if self._storage is not None:
            removed = self._storage.delete_submission(submission_id) or removed

        if self._redis_client is not None:
            try:
                deleted_cnt = self._redis_client.delete(
                    self._result_key(submission_id),
                    self._job_key(submission_id),
                )
                self._redis_client.lrem(self._index_key(), 0, submission_id)
                removed = bool(deleted_cnt) or removed
            except Exception as exc:
                self._switch_to_memory(exc)

        with self._lock:
            if submission_id in self._memory_results:
                del self._memory_results[submission_id]
                removed = True
            if submission_id in self._memory_jobs:
                del self._memory_jobs[submission_id]
            if submission_id in self._memory_order:
                self._memory_order.remove(submission_id)

        if self.artifacts_dir is not None:
            try:
                artifact_path = (self.artifacts_dir / f"{submission_id}.json").resolve()
                if artifact_path.is_relative_to(self.artifacts_dir.resolve()) and artifact_path.exists():
                    artifact_path.unlink()
                    removed = True
            except OSError:
                pass

        return removed

    def health_summary(self) -> dict[str, Any]:
        """Return live queue health, worker pool status, and persistence paths."""
        alive_threads = [t for t in self._worker_threads if t.is_alive()]
        return {
            "status": "ok",
            "queue_backend": self.backend_mode,
            "durable_storage": str(self._storage.db_path) if self._storage is not None else "none",
            "artifacts_dir": str(self.artifacts_dir) if self.artifacts_dir is not None else "none",
            "redis_connected": self._redis_client is not None,
            "fallback_active": self._redis_client is None,
            "fallback_reason": self._fallback_reason,
            "queue_depth": self.queue_depth(),
            "worker_pool_size": self.worker_count,
            "active_workers": len(alive_threads),
            "worker_alive": len(alive_threads) > 0,
        }

    def _pop_job_payload(self, timeout: int = 1) -> str | None:
        if self._redis_client is not None:
            try:
                popped = self._redis_client.zpopmin(self._pq_key(), count=1)
                if popped:
                    return str(popped[0][0])
                # Avoid busy spinning while waiting for jobs on Redis
                if timeout > 0:
                    time.sleep(min(0.1, float(timeout)))
                return None
            except Exception as exc:
                self._switch_to_memory(exc)

        with self._lock:
            if self._memory_heap:
                _, _, _, payload = heapq.heappop(self._memory_heap)
                return payload
        return None

    def _resolve_problem(self, job: SubmissionJob) -> ProblemDefinition:
        if job.grading_mode == "sandbox_review" or job.execution_mode == "sandbox_review":
            return ProblemDefinition(
                id=job.problem_id,
                title=job.problem_id,
                description=job.problem_id,
                grading_mode="sandbox_review",
                execution_mode="sandbox_review",
                match_mode=job.match_mode,
                reference_output_note=job.reference_output_note,
                rubric=job.rubric,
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
                match_mode=job.match_mode,
                reference_output_note=job.reference_output_note,
                rubric=job.rubric,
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
        run_started_at = time.time()
        retry_history = list(existing.retry_history) if existing else []
        is_review = (
            job.grading_mode == "sandbox_review" or job.execution_mode == "sandbox_review"
        )

        digest = job.code_sha256 or compute_code_sha256(job.source_code)

        running_record = SubmissionRecord(
            submission_id=job.submission_id,
            student_id=job.student_id,
            problem_id=job.problem_id,
            language=job.language,
            status="running",
            grading_mode=job.grading_mode,
            execution_mode=job.execution_mode,
            needs_faculty_review=is_review,
            priority=job.priority,
            attempt=job.attempt,
            max_retries=job.max_retries,
            exam_session_id=job.exam_session_id,
            tab_switch_count=job.tab_switch_count,
            code_sha256=digest,
            source_code=job.source_code,
            retry_history=retry_history,
            created_at=created_at,
            started_at=run_started_at,
        )
        self._save_record(running_record)

        try:
            problem = self._resolve_problem(job)
            grade_report = (
                self.grader.grade_problem(problem, job.source_code)
                if job.language == "python"
                else self.grader.grade_problem(problem, job.source_code, language=job.language)
            )

            live_diffs: dict[str, DiffResult] = {}
            if problem.grading_mode != "sandbox_review":
                for outcome in grade_report.cases:
                    if not outcome.hidden and outcome.expected_stdout is not None:
                        live_diffs[outcome.name] = outcome.live_diff or compute_diff(
                            expected=outcome.expected_stdout,
                            actual=outcome.actual_stdout or "",
                            label_expected=f"{outcome.name}:expected",
                            label_actual=f"{outcome.name}:actual",
                            normalize=(problem.match_mode == "normalized"),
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
                language=job.language,
                status="completed",
                grading_mode=problem.grading_mode,
                execution_mode=problem.execution_mode,
                needs_faculty_review=grade_report.needs_faculty_review,
                priority=job.priority,
                attempt=job.attempt,
                max_retries=job.max_retries,
                exam_session_id=job.exam_session_id,
                tab_switch_count=job.tab_switch_count,
                code_sha256=digest,
                source_code=job.source_code,
                grade=grade_report,
                diff=diff_report,
                live_diffs=live_diffs,
                retry_history=retry_history,
                created_at=created_at,
                started_at=run_started_at,
                completed_at=time.time(),
            )
            self._save_record(completed_record)
            return completed_record
        except (FileNotFoundError, ValueError) as exc:
            error_code = "PROBLEM_NOT_FOUND" if isinstance(exc, FileNotFoundError) else "INVALID_JOB"
            failed_record = SubmissionRecord(
                submission_id=job.submission_id,
                student_id=job.student_id,
                problem_id=job.problem_id,
                language=job.language,
                status="failed",
                grading_mode=job.grading_mode,
                execution_mode=job.execution_mode,
                needs_faculty_review=is_review,
                priority=job.priority,
                attempt=job.attempt,
                max_retries=job.max_retries,
                exam_session_id=job.exam_session_id,
                tab_switch_count=job.tab_switch_count,
                code_sha256=digest,
                source_code=job.source_code,
                error_code=error_code,
                error=str(exc),
                retry_history=retry_history,
                created_at=created_at,
                started_at=run_started_at,
                completed_at=time.time(),
            )
            self._save_record(failed_record)
            return failed_record
        except Exception as exc:
            attempt_note = f"Attempt {job.attempt} failed: {exc}"
            updated_history = retry_history + [attempt_note]

            if job.attempt <= job.max_retries:
                next_seq = self._next_sequence()
                next_job = job.model_copy(
                    update={"attempt": job.attempt + 1, "enqueued_seq": next_seq}
                )
                retrying_record = SubmissionRecord(
                    submission_id=job.submission_id,
                    student_id=job.student_id,
                    problem_id=job.problem_id,
                    language=job.language,
                    status="retrying",
                    grading_mode=job.grading_mode,
                    execution_mode=job.execution_mode,
                    needs_faculty_review=is_review,
                    priority=job.priority,
                    attempt=next_job.attempt,
                    max_retries=job.max_retries,
                    exam_session_id=job.exam_session_id,
                    tab_switch_count=job.tab_switch_count,
                    code_sha256=digest,
                    source_code=job.source_code,
                    error_code="RETRY_SCHEDULED",
                    error=attempt_note,
                    retry_history=updated_history,
                    created_at=created_at,
                    started_at=run_started_at,
                )
                self._save_job_snapshot(next_job)
                self._save_record(retrying_record)
                self._push_job(next_job)
                return retrying_record

            failed_record = SubmissionRecord(
                submission_id=job.submission_id,
                student_id=job.student_id,
                problem_id=job.problem_id,
                language=job.language,
                status="failed",
                grading_mode=job.grading_mode,
                execution_mode=job.execution_mode,
                needs_faculty_review=is_review,
                priority=job.priority,
                attempt=job.attempt,
                max_retries=job.max_retries,
                exam_session_id=job.exam_session_id,
                tab_switch_count=job.tab_switch_count,
                code_sha256=digest,
                source_code=job.source_code,
                error_code="MAX_RETRIES_EXCEEDED",
                error=f"{exc} (after {job.attempt} attempt(s))",
                retry_history=updated_history,
                created_at=created_at,
                started_at=run_started_at,
                completed_at=time.time(),
            )
            self._save_record(failed_record)
            return failed_record

    def process_next(self, timeout: int = 1) -> SubmissionRecord | None:
        """Pull one job from Redis or the in-memory queue and process it."""
        raw_payload = self._pop_job_payload(timeout=timeout)
        if raw_payload is None:
            return None
        try:
            job = SubmissionJob.model_validate_json(raw_payload)
        except ValidationError:
            return None
        return self._execute_job(job)

    def run_forever(self, poll_interval: float = 0.05) -> None:
        """Continuously process queued submissions until stop() is called."""
        self._stop_event.clear()
        while not self._stop_event.is_set():
            processed = self.process_next(timeout=1)
            if processed is None and self.backend_mode == "memory":
                self._stop_event.wait(poll_interval)

    def start_background(self, poll_interval: float = 0.05, num_workers: int | None = None) -> None:
        """Start a concurrent worker pool of daemon threads."""
        alive = [t for t in self._worker_threads if t.is_alive()]
        if alive:
            return
        pool_size = max(1, num_workers if num_workers is not None else self.worker_count)
        self._stop_event.clear()
        self._worker_threads = []
        for idx in range(pool_size):
            thread = threading.Thread(
                target=self.run_forever,
                kwargs={"poll_interval": poll_interval},
                daemon=True,
                name=f"code-lab-worker-{idx + 1}",
            )
            thread.start()
            self._worker_threads.append(thread)
        self._worker_thread = self._worker_threads[0] if self._worker_threads else None

    def stop(self) -> None:
        """Signal all worker pool threads to stop cleanly."""
        self._stop_event.set()
        for thread in self._worker_threads:
            if thread.is_alive():
                thread.join(timeout=2.0)
        self._worker_threads = []
        self._worker_thread = None


if __name__ == "__main__":
    worker = QueueWorker()
    print(f"Starting QueueWorker in '{worker.backend_mode}' mode...")
    try:
        worker.run_forever()
    except KeyboardInterrupt:
        worker.stop()
