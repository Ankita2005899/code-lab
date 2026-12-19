"""Background job queue worker for code execution and grading tasks."""

import os
from typing import Any

from pydantic import BaseModel, Field

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
QUEUE_NAME = os.getenv("CODE_LAB_QUEUE", "code_lab:jobs")


class ExecutionJob(BaseModel):
    """Schema representing a queued code execution or grading job."""

    job_id: str
    problem_id: str
    source_code: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class QueueWorker:
    """Queue worker skeleton backed by Redis (configured for offline/local use)."""

    def __init__(self, redis_url: str = REDIS_URL, queue_name: str = QUEUE_NAME) -> None:
        self.redis_url = redis_url
        self.queue_name = queue_name

    def enqueue(self, job: ExecutionJob) -> str:
        """Enqueue a job and return its job_id."""
        raise NotImplementedError("Queue enqueue logic will be implemented in a later step.")

    def process_next(self, timeout: int = 1) -> ExecutionJob | None:
        """Pop and process the next job from the queue."""
        raise NotImplementedError("Queue worker processing will be implemented in a later step.")
