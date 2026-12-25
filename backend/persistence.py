"""Durable SQLite persistence for submissions, jobs, and exam telemetry sessions."""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path


class SQLiteStore:
    """Thread-safe SQLite storage for offline/LAN durable state across restarts."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._lock:
            with self._connect() as conn:
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS submissions (
                        submission_id TEXT PRIMARY KEY,
                        created_at REAL NOT NULL,
                        record_json TEXT NOT NULL,
                        job_json TEXT
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS exam_sessions (
                        session_id TEXT PRIMARY KEY,
                        student_id TEXT NOT NULL,
                        problem_id TEXT NOT NULL,
                        started_at REAL NOT NULL,
                        session_json TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_exam_lookup
                    ON exam_sessions (student_id, problem_id, started_at DESC)
                    """
                )

    def save_submission_record(self, submission_id: str, created_at: float, record_json: str) -> None:
        """Upsert a serialized SubmissionRecord without overwriting its stored job snapshot."""
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO submissions (submission_id, created_at, record_json, job_json)
                    VALUES (?, ?, ?, NULL)
                    ON CONFLICT(submission_id) DO UPDATE SET
                        created_at = excluded.created_at,
                        record_json = excluded.record_json
                    """,
                    (submission_id, created_at, record_json),
                )

    def save_submission_job(self, submission_id: str, created_at: float, job_json: str) -> None:
        """Upsert a serialized SubmissionJob snapshot for retries."""
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO submissions (submission_id, created_at, record_json, job_json)
                    VALUES (?, ?, '{}', ?)
                    ON CONFLICT(submission_id) DO UPDATE SET
                        job_json = excluded.job_json
                    """,
                    (submission_id, created_at, job_json),
                )

    def get_submission_record(self, submission_id: str) -> str | None:
        """Fetch raw SubmissionRecord JSON by submission_id."""
        with self._lock:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT record_json FROM submissions WHERE submission_id = ?",
                    (submission_id,),
                ).fetchone()
        if not row or not row["record_json"] or row["record_json"] == "{}":
            return None
        return str(row["record_json"])

    def get_submission_job(self, submission_id: str) -> str | None:
        """Fetch raw SubmissionJob JSON by submission_id."""
        with self._lock:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT job_json FROM submissions WHERE submission_id = ?",
                    (submission_id,),
                ).fetchone()
        return str(row["job_json"]) if row and row["job_json"] else None

    def list_submission_records(self, limit: int = 200) -> list[str]:
        """Return raw SubmissionRecord JSON strings ordered newest first."""
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(
                    """
                    SELECT record_json FROM submissions
                    WHERE record_json != '{}'
                    ORDER BY created_at DESC, rowid DESC
                    LIMIT ?
                    """,
                    (max(1, limit),),
                ).fetchall()
        return [str(r["record_json"]) for r in rows]

    def delete_submission(self, submission_id: str) -> bool:
        """Delete a stored submission record and job snapshot by submission_id."""
        with self._lock:
            with self._connect() as conn:
                cur = conn.execute(
                    "DELETE FROM submissions WHERE submission_id = ?",
                    (submission_id,),
                )
                return cur.rowcount > 0

    def save_exam_session(
        self,
        session_id: str,
        student_id: str,
        problem_id: str,
        started_at: float,
        session_json: str,
    ) -> None:
        """Upsert a serialized ExamSession."""
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO exam_sessions (session_id, student_id, problem_id, started_at, session_json)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(session_id) DO UPDATE SET
                        student_id = excluded.student_id,
                        problem_id = excluded.problem_id,
                        started_at = excluded.started_at,
                        session_json = excluded.session_json
                    """,
                    (session_id, student_id, problem_id, started_at, session_json),
                )

    def get_exam_session(self, session_id: str) -> str | None:
        """Fetch raw ExamSession JSON by session_id."""
        with self._lock:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT session_json FROM exam_sessions WHERE session_id = ?",
                    (session_id,),
                ).fetchone()
        return str(row["session_json"]) if row else None

    def get_latest_exam_session_for_student(self, student_id: str, problem_id: str) -> str | None:
        """Fetch the latest ExamSession JSON for a (student_id, problem_id) pair."""
        with self._lock:
            with self._connect() as conn:
                row = conn.execute(
                    """
                    SELECT session_json FROM exam_sessions
                    WHERE student_id = ? AND problem_id = ?
                    ORDER BY started_at DESC, rowid DESC
                    LIMIT 1
                    """,
                    (student_id, problem_id),
                ).fetchone()
        return str(row["session_json"]) if row else None

    def list_exam_sessions(self, limit: int = 200) -> list[str]:
        """Return raw ExamSession JSON strings ordered newest first."""
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(
                    """
                    SELECT session_json FROM exam_sessions
                    ORDER BY started_at DESC, rowid DESC
                    LIMIT ?
                    """,
                    (max(1, limit),),
                ).fetchall()
        return [str(r["session_json"]) for r in rows]
