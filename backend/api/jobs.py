"""Job endpoints for the tracking API."""

from __future__ import annotations

import logging
import re
import shutil
import uuid
from pathlib import Path
from typing import List

from fastapi import APIRouter, Depends, File, HTTPException, Response, UploadFile
from fastapi.responses import FileResponse

from .job_store import JobState, JobStore, get_store
from .schemas import CreateJobResponse, JobDetail, JobStatus
from .worker import BACKEND_ROOT, InferenceScheduler, get_scheduler

_logger = logging.getLogger(__name__)

UPLOAD_ROOT = BACKEND_ROOT / "uploads"
OUTPUT_ROOT = BACKEND_ROOT / "output"

ALLOWED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")

router = APIRouter(prefix="/api/jobs", tags=["jobs"])


def _validate_job_id(job_id: str) -> str:
    if not UUID_RE.match(job_id):
        raise HTTPException(status_code=400, detail="invalid job id")
    return job_id


def _require_job(store: JobStore, job_id: str) -> JobState:
    job = store.get(_validate_job_id(job_id))
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    return job


def _sanitize_filename(name: str) -> str:
    base = Path(name).name
    return re.sub(r"[^A-Za-z0-9._-]", "_", base) or "input"


@router.post("", response_model=CreateJobResponse, status_code=201)
async def create_job(
    file: UploadFile = File(...),
    store: JobStore = Depends(get_store),
    scheduler: InferenceScheduler = Depends(get_scheduler),
) -> CreateJobResponse:
    original_name = _sanitize_filename(file.filename or "input")
    ext = Path(original_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"unsupported file type '{ext}'; allowed: {sorted(ALLOWED_EXTENSIONS)}",
        )

    job_id = str(uuid.uuid4())
    input_dir = UPLOAD_ROOT / job_id
    output_dir = OUTPUT_ROOT / job_id
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    input_path = input_dir / f"source{ext}"
    try:
        with input_path.open("wb") as dst:
            shutil.copyfileobj(file.file, dst, length=1024 * 1024)
    finally:
        await file.close()

    job = JobState(
        id=job_id,
        filename=original_name,
        input_path=input_path,
        output_dir=output_dir,
    )
    store.add(job)
    scheduler.submit(job)
    _logger.info("submitted job %s (%s)", job_id, original_name)
    return CreateJobResponse(id=job.id, status=job.status)


@router.get("", response_model=List[JobDetail])
def list_jobs(store: JobStore = Depends(get_store)) -> List[JobDetail]:
    return [j.to_detail() for j in store.list()]


@router.get("/{job_id}", response_model=JobDetail)
def get_job(job_id: str, store: JobStore = Depends(get_store)) -> JobDetail:
    job = _require_job(store, job_id)
    return job.to_detail()


@router.get("/{job_id}/video")
def get_job_video(job_id: str, store: JobStore = Depends(get_store)) -> FileResponse:
    job = _require_job(store, job_id)
    if not job.input_path.exists():
        raise HTTPException(status_code=404, detail="source video not found")
    return FileResponse(
        path=job.input_path,
        media_type="video/mp4",
        filename=job.filename,
    )


@router.get("/{job_id}/tracks")
def get_job_tracks(job_id: str, store: JobStore = Depends(get_store)) -> FileResponse:
    job = _require_job(store, job_id)
    if job.status != JobStatus.done:
        raise HTTPException(status_code=409, detail=f"job is {job.status}")
    if not job.output_tracks_path.exists():
        raise HTTPException(status_code=404, detail="tracks file not found")
    return FileResponse(path=job.output_tracks_path, media_type="application/json")


@router.get("/{job_id}/result")
def get_job_result(job_id: str, store: JobStore = Depends(get_store)) -> FileResponse:
    job = _require_job(store, job_id)
    if job.status != JobStatus.done:
        raise HTTPException(status_code=409, detail=f"job is {job.status}")
    if not job.output_video_path.exists():
        raise HTTPException(status_code=404, detail="result video not found")
    return FileResponse(
        path=job.output_video_path,
        media_type="video/mp4",
        filename=f"{Path(job.filename).stem}_tracked.mp4",
    )


@router.delete("/{job_id}")
def delete_job(job_id: str, store: JobStore = Depends(get_store)) -> Response:
    job = _require_job(store, job_id)
    if job.status == JobStatus.running:
        raise HTTPException(status_code=409, detail="cannot delete a running job")
    store.remove(job.id)
    for d in (job.input_path.parent, job.output_dir):
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)
    _logger.info("deleted job %s", job.id)
    return Response(status_code=204)
