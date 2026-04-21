"""Pydantic models for the tracking API."""

from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class JobStatus(str, Enum):
    queued = "queued"
    running = "running"
    done = "done"
    error = "error"


class JobSummary(BaseModel):
    id: str
    status: JobStatus
    filename: str
    created_at: datetime
    updated_at: datetime


class JobDetail(JobSummary):
    progress: float = Field(ge=0.0, le=1.0, default=0.0)
    error: Optional[str] = None
    has_video: bool = False
    has_tracks: bool = False
    has_result: bool = False


class CreateJobResponse(BaseModel):
    id: str
    status: JobStatus


class ErrorPayload(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorPayload
