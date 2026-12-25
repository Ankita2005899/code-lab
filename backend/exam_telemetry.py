"""Server-side exam session timers, window telemetry, and submission audit store."""

from __future__ import annotations

import hashlib
import threading
import time
import uuid
from typing import Any, Literal

try:
    import redis
except ImportError:
    redis = None  # type: ignore[assignment]
from pydantic import BaseModel, Field

from backend.persistence import SQLiteStore

ExamStatus = Literal["active", "locked", "expired"]
TelemetryEventType = Literal[
    "session_started",
    "tab_hidden",
    "tab_visible",
    "window_blur",
    "client_disconnect",
    "client_reconnect",
    "editor_locked",
    "editor_unlocked",
    "timer_expired",
    "submission_accepted",
    "submission_blocked",
]

DEFAULT_EXAM_DURATION_SECONDS = 30 * 60


class TelemetryEvent(BaseModel):
    """Single server-timestamped exam telemetry or audit event."""

    event_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:10])
    session_id: str
    student_id: str
    problem_id: str
    event_type: TelemetryEventType
    detail: str = ""
    server_ts: float = Field(default_factory=time.time)


class ExamSession(BaseModel):
    """Server-authoritative exam timer and telemetry summary for a student."""

    session_id: str = Field(default_factory=lambda: f"exam-{uuid.uuid4().hex[:10]}")
    student_id: str
    problem_id: str
    duration_seconds: int = Field(default=DEFAULT_EXAM_DURATION_SECONDS, ge=30, le=14_400)
    started_at: float = Field(default_factory=time.time)
    expires_at: float = 0.0
    locked: bool = False
    lock_reason: str = ""
    tab_switch_count: int = 0
    disconnect_count: int = 0
    reconnect_count: int = 0
    submission_ids: list[str] = Field(default_factory=list)
    events: list[TelemetryEvent] = Field(default_factory=list)

    def model_post_init(self, __context: Any) -> None:
        if self.expires_at <= 0.0:
            self.expires_at = self.started_at + float(self.duration_seconds)

    def remaining_seconds(self, now: float | None = None) -> int:
        """Compute authoritative remaining seconds from server clock."""
        current = time.time() if now is None else now
        return max(0, int(round(self.expires_at - current)))

    def current_status(self, now: float | None = None) -> ExamStatus:
        """Compute authoritative exam state."""
        if self.locked:
            return "locked"
        if self.remaining_seconds(now=now) <= 0:
            return "expired"
        return "active"

    def to_public_dict(self, now: float | None = None) -> dict[str, Any]:
        """Serialize session with computed server remaining time and status."""
        current = time.time() if now is None else now
        return {
            "session_id": self.session_id,
            "student_id": self.student_id,
            "problem_id": self.problem_id,
            "duration_seconds": self.duration_seconds,
            "started_at": self.started_at,
            "expires_at": self.expires_at,
            "remaining_seconds": self.remaining_seconds(now=current),
            "status": self.current_status(now=current),
            "locked": self.locked,
            "lock_reason": self.lock_reason,
            "tab_switch_count": self.tab_switch_count,
            "disconnect_count": self.disconnect_count,
            "reconnect_count": self.reconnect_count,
            "submission_count": len(self.submission_ids),
            "submission_ids": list(self.submission_ids),
            "events": [ev.model_dump() for ev in self.events[-25:]],
        }


def compute_code_sha256(source_code: str) -> str:
    """Compute a deterministic SHA-256 digest of submitted source code for auditability."""
    return hashlib.sha256(source_code.encode("utf-8")).hexdigest()


class ExamTelemetryStore:
    """Stores server-side exam timers, tab-switch events, and submission audit logs."""

    def __init__(
        self,
        redis_url: str = "redis://localhost:6379/0",
        key_prefix: str = "code_lab:exam",
        force_memory: bool = False,
        storage: SQLiteStore | None = None,
    ) -> None:
        self.key_prefix = key_prefix
        self._storage = storage
        self._lock = threading.Lock()
        self._sessions: dict[str, str] = {}
        self._session_order: list[str] = []
        self._lookup_index: dict[tuple[str, str], str] = {}
        self._redis_client: Any | None = None

        if not force_memory and redis is not None:
            try:
                client = redis.Redis.from_url(
                    redis_url,
                    decode_responses=True,
                    socket_connect_timeout=0.5,
                    socket_timeout=1.0,
                )
                client.ping()
                self._redis_client = client
            except Exception:
                self._redis_client = None

    def _session_key(self, session_id: str) -> str:
        return f"{self.key_prefix}:session:{session_id}"

    def _index_key(self) -> str:
        return f"{self.key_prefix}:sessions"

    def _lookup_key(self, student_id: str, problem_id: str) -> str:
        return f"{self.key_prefix}:lookup:{student_id}:{problem_id}"

    def _save_session(self, session: ExamSession) -> None:
        payload = session.model_dump_json()
        if self._storage is not None:
            self._storage.save_exam_session(
                session_id=session.session_id,
                student_id=session.student_id,
                problem_id=session.problem_id,
                started_at=session.started_at,
                session_json=payload,
            )

        if self._redis_client is not None:
            try:
                self._redis_client.set(self._session_key(session.session_id), payload)
                self._redis_client.set(
                    self._lookup_key(session.student_id, session.problem_id),
                    session.session_id,
                )
                self._redis_client.lrem(self._index_key(), 0, session.session_id)
                self._redis_client.lpush(self._index_key(), session.session_id)
                return
            except Exception:
                self._redis_client = None

        with self._lock:
            self._sessions[session.session_id] = payload
            self._lookup_index[(session.student_id, session.problem_id)] = session.session_id
            if session.session_id in self._session_order:
                self._session_order.remove(session.session_id)
            self._session_order.append(session.session_id)

    def get_session(self, session_id: str) -> ExamSession | None:
        """Retrieve an ExamSession by session_id."""
        if self._redis_client is not None:
            try:
                raw = self._redis_client.get(self._session_key(session_id))
                if raw:
                    return ExamSession.model_validate_json(raw)
            except Exception:
                self._redis_client = None

        with self._lock:
            raw = self._sessions.get(session_id)
        if raw:
            return ExamSession.model_validate_json(raw)

        if self._storage is not None:
            stored = self._storage.get_exam_session(session_id)
            if stored:
                return ExamSession.model_validate_json(stored)
        return None

    def get_session_for_student(self, student_id: str, problem_id: str) -> ExamSession | None:
        """Retrieve the latest ExamSession for a (student_id, problem_id) pair."""
        sid: str | None = None
        if self._redis_client is not None:
            try:
                sid = self._redis_client.get(self._lookup_key(student_id, problem_id))
            except Exception:
                self._redis_client = None

        if sid is None:
            with self._lock:
                sid = self._lookup_index.get((student_id, problem_id))
        if sid:
            found = self.get_session(sid)
            if found is not None:
                return found

        if self._storage is not None:
            stored = self._storage.get_latest_exam_session_for_student(student_id, problem_id)
            if stored:
                return ExamSession.model_validate_json(stored)
        return None

    def start_or_get_session(
        self,
        student_id: str,
        problem_id: str,
        duration_seconds: int = DEFAULT_EXAM_DURATION_SECONDS,
        reset_if_expired: bool = False,
    ) -> ExamSession:
        """Return an existing session for (student_id, problem_id) or start a new server timer."""
        existing = self.get_session_for_student(student_id, problem_id)
        if existing is not None:
            if not (reset_if_expired and existing.current_status() == "expired"):
                return existing

        now = time.time()
        session = ExamSession(
            student_id=student_id,
            problem_id=problem_id,
            duration_seconds=duration_seconds,
            started_at=now,
            expires_at=now + float(duration_seconds),
        )
        session.events.append(
            TelemetryEvent(
                session_id=session.session_id,
                student_id=student_id,
                problem_id=problem_id,
                event_type="session_started",
                detail=f"Server timer started ({duration_seconds}s).",
                server_ts=now,
            )
        )
        self._save_session(session)
        return session

    def record_event(
        self,
        session_id: str,
        event_type: TelemetryEventType,
        detail: str = "",
    ) -> ExamSession | None:
        """Append a server-timestamped telemetry event and update counters."""
        session = self.get_session(session_id)
        if session is None:
            return None

        if event_type in ("tab_hidden", "window_blur"):
            session.tab_switch_count += 1
        elif event_type == "client_disconnect":
            session.disconnect_count += 1
        elif event_type == "client_reconnect":
            session.reconnect_count += 1

        event = TelemetryEvent(
            session_id=session.session_id,
            student_id=session.student_id,
            problem_id=session.problem_id,
            event_type=event_type,
            detail=detail[:240],
        )
        session.events.append(event)
        if len(session.events) > 100:
            session.events = session.events[-100:]
        self._save_session(session)
        return session

    def set_lock(self, session_id: str, locked: bool, reason: str = "") -> ExamSession | None:
        """Lock or unlock a student's exam session from the server/proctor side."""
        session = self.get_session(session_id)
        if session is None:
            return None

        session.locked = locked
        session.lock_reason = reason.strip() if locked else ""
        session.events.append(
            TelemetryEvent(
                session_id=session.session_id,
                student_id=session.student_id,
                problem_id=session.problem_id,
                event_type="editor_locked" if locked else "editor_unlocked",
                detail=reason or ("Locked by proctor/server." if locked else "Unlocked by proctor."),
            )
        )
        self._save_session(session)
        return session

    def validate_submission_allowed(
        self,
        student_id: str,
        problem_id: str,
        session_id: str | None = None,
    ) -> tuple[bool, str | None, ExamSession | None]:
        """Enforce server-side timer and lock checks before accepting a submission."""
        session: ExamSession | None = None
        if session_id:
            session = self.get_session(session_id)
            if session is None:
                return False, f"Exam session '{session_id}' not found.", None
        else:
            session = self.get_session_for_student(student_id, problem_id)

        if session is None:
            return True, None, None

        status_now = session.current_status()
        if status_now == "locked":
            msg = session.lock_reason or "Exam session is locked by faculty/proctor."
            self.record_event(session.session_id, "submission_blocked", msg)
            return False, msg, session

        if status_now == "expired":
            msg = "Server exam timer expired; submissions are closed."
            self.record_event(session.session_id, "submission_blocked", msg)
            return False, msg, session

        return True, None, session

    def attach_submission(self, session_id: str, submission_id: str, code_sha256: str) -> ExamSession | None:
        """Record an accepted submission ID and SHA-256 digest in the session audit trail."""
        session = self.get_session(session_id)
        if session is None:
            return None
        if submission_id not in session.submission_ids:
            session.submission_ids.append(submission_id)
        session.events.append(
            TelemetryEvent(
                session_id=session.session_id,
                student_id=session.student_id,
                problem_id=session.problem_id,
                event_type="submission_accepted",
                detail=f"Submission {submission_id} (sha256:{code_sha256[:12]})",
            )
        )
        self._save_session(session)
        return session

    def list_sessions(self, limit: int = 50) -> list[ExamSession]:
        """Return recent exam sessions ordered newest first."""
        if self._storage is not None:
            rows = self._storage.list_exam_sessions(limit=limit)
            if rows:
                return [ExamSession.model_validate_json(raw) for raw in rows]

        ids: list[str] = []
        if self._redis_client is not None:
            try:
                ids = self._redis_client.lrange(self._index_key(), 0, max(0, limit - 1))
            except Exception:
                self._redis_client = None

        if not ids:
            with self._lock:
                ids = list(reversed(self._session_order[-limit:]))

        sessions: list[ExamSession] = []
        for sid in ids:
            sess = self.get_session(sid)
            if sess is not None:
                sessions.append(sess)
        return sessions
