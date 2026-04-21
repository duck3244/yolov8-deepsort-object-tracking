"""In-memory job store. Thread-safe. State is lost on server restart — by design."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from .schemas import JobDetail, JobStatus, JobSummary


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class JobState:
    id: str
    filename: str
    input_path: Path
    output_dir: Path
    status: JobStatus = JobStatus.queued
    progress: float = 0.0
    error: Optional[str] = None
    created_at: datetime = field(default_factory=_utcnow)
    updated_at: datetime = field(default_factory=_utcnow)

    @property
    def output_video_path(self) -> Path:
        return self.output_dir / "tracked.mp4"

    @property
    def output_tracks_path(self) -> Path:
        return self.output_dir / "tracked.json"

    def to_summary(self) -> JobSummary:
        return JobSummary(
            id=self.id,
            status=self.status,
            filename=self.filename,
            created_at=self.created_at,
            updated_at=self.updated_at,
        )

    def to_detail(self) -> JobDetail:
        return JobDetail(
            id=self.id,
            status=self.status,
            filename=self.filename,
            created_at=self.created_at,
            updated_at=self.updated_at,
            progress=self.progress,
            error=self.error,
            has_video=self.input_path.exists(),
            has_tracks=self.output_tracks_path.exists(),
            has_result=self.output_video_path.exists(),
        )


class JobStore:
    """Thread-safe in-memory store. Intended for a single-process FastAPI server."""

    def __init__(self) -> None:
        self._jobs: Dict[str, JobState] = {}
        self._lock = threading.Lock()

    def add(self, job: JobState) -> None:
        with self._lock:
            self._jobs[job.id] = job

    def get(self, job_id: str) -> Optional[JobState]:
        with self._lock:
            return self._jobs.get(job_id)

    def list(self) -> List[JobState]:
        with self._lock:
            return sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)

    def remove(self, job_id: str) -> Optional[JobState]:
        with self._lock:
            return self._jobs.pop(job_id, None)

    def update_status(
        self,
        job_id: str,
        status: Optional[JobStatus] = None,
        progress: Optional[float] = None,
        error: Optional[str] = None,
    ) -> Optional[JobState]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if status is not None:
                job.status = status
            if progress is not None:
                job.progress = max(0.0, min(1.0, progress))
            if error is not None:
                job.error = error
            job.updated_at = _utcnow()
            return job


_store: Optional[JobStore] = None


def get_store() -> JobStore:
    global _store
    if _store is None:
        _store = JobStore()
    return _store


def reset_store_for_tests() -> None:
    global _store
    _store = JobStore()
