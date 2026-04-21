"""Background inference worker.

Uses ProcessPoolExecutor(max_workers=1, max_tasks_per_child=1) so each job runs in
a fresh process — GPU VRAM is fully released between jobs.

The parent maintains its own FIFO queue on top of the executor so that we can
mark a job as 'running' the moment it's dequeued (the executor itself doesn't
expose a per-task start signal).
"""

from __future__ import annotations

import logging
import os
import threading
from collections import deque
from concurrent.futures import Future, ProcessPoolExecutor
from pathlib import Path
from typing import Deque, Optional, Tuple

from .job_store import JobState, JobStore, get_store
from .schemas import JobStatus

BACKEND_ROOT = Path(__file__).resolve().parent.parent

_logger = logging.getLogger(__name__)


def _run_inference(input_path: str, output_dir: str) -> None:
    """Executed in a worker process. Must be picklable → module-level function."""
    import argparse
    import os as _os
    import sys as _sys

    _os.chdir(str(BACKEND_ROOT))
    if str(BACKEND_ROOT) not in _sys.path:
        _sys.path.insert(0, str(BACKEND_ROOT))

    from main import TrackingApplication

    out_video = str(Path(output_dir) / "tracked.mp4")

    args = argparse.Namespace(
        source=input_path,
        batch=None,
        output=out_video,
        output_dir="output",
        save_video=True,
        generate_reports=False,
        weights="yolov8n.pt",
        device="0",
        img_size=640,
        conf_thres=0.4,
        iou_thres=0.5,
        no_display=True,
        show_trails=True,
        show_velocity=False,
        show_confidence=True,
        viz_mode="standard",
        config=None,
        save_config=None,
        verbose=False,
        log_file=None,
        system_info=False,
    )

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    app = TrackingApplication(None)
    app.setup(args)
    success = app.run(
        source=input_path,
        output_path=out_video,
        display=False,
        save_video=True,
    )
    if not success:
        raise RuntimeError("TrackingApplication.run returned False")


class InferenceScheduler:
    """FIFO scheduler wrapping a single-worker ProcessPoolExecutor.

    Exactly one inference runs at a time; the rest stay 'queued'. On completion
    (success or failure) the store is updated and the next queued job starts.
    """

    def __init__(self, store: JobStore) -> None:
        self._store = store
        self._executor: Optional[ProcessPoolExecutor] = None
        self._queue: Deque[Tuple[str, Path, Path]] = deque()
        self._running_job_id: Optional[str] = None
        self._lock = threading.Lock()

    def _ensure_executor(self) -> ProcessPoolExecutor:
        if self._executor is None:
            kwargs: dict = {"max_workers": 1}
            if "max_tasks_per_child" in ProcessPoolExecutor.__init__.__code__.co_varnames:
                kwargs["max_tasks_per_child"] = 1
            self._executor = ProcessPoolExecutor(**kwargs)
        return self._executor

    def _recycle_executor(self) -> None:
        """Tear down the current worker so the next job gets a fresh process.

        On Python 3.10 ProcessPoolExecutor has no max_tasks_per_child — we emulate
        the same VRAM-isolation behaviour by recreating the pool between jobs.
        """
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None

    def submit(self, job: JobState) -> None:
        with self._lock:
            self._queue.append((job.id, job.input_path, job.output_dir))
            self._schedule_next_locked()

    def _schedule_next_locked(self) -> None:
        if self._running_job_id is not None:
            return
        if not self._queue:
            return
        job_id, input_path, output_dir = self._queue.popleft()
        self._running_job_id = job_id
        self._store.update_status(job_id, status=JobStatus.running, progress=0.0)
        _logger.info("dispatching inference for job %s", job_id)
        executor = self._ensure_executor()
        future = executor.submit(_run_inference, str(input_path), str(output_dir))
        future.add_done_callback(lambda f, jid=job_id: self._on_done(jid, f))

    def _on_done(self, job_id: str, future: Future) -> None:
        exc = future.exception()
        if exc is None:
            self._store.update_status(job_id, status=JobStatus.done, progress=1.0)
            _logger.info("job %s completed", job_id)
        else:
            self._store.update_status(
                job_id,
                status=JobStatus.error,
                error=f"{type(exc).__name__}: {exc}",
            )
            _logger.error("job %s failed: %s", job_id, exc)
        with self._lock:
            self._running_job_id = None
            self._recycle_executor()
            self._schedule_next_locked()

    def shutdown(self) -> None:
        with self._lock:
            executor, self._executor = self._executor, None
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)


_scheduler: Optional[InferenceScheduler] = None


def get_scheduler() -> InferenceScheduler:
    global _scheduler
    if _scheduler is None:
        _scheduler = InferenceScheduler(get_store())
    return _scheduler


def reset_scheduler_for_tests() -> None:
    global _scheduler
    if _scheduler is not None:
        _scheduler.shutdown()
    _scheduler = None
