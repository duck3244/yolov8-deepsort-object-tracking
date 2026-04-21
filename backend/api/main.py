"""FastAPI entrypoint. Run with:

    cd backend
    uvicorn api.main:app --reload --port 8000
"""

from __future__ import annotations

import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from api.jobs import router as jobs_router  # noqa: E402
from api.schemas import ErrorPayload, ErrorResponse  # noqa: E402
from api.worker import get_scheduler  # noqa: E402


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_scheduler()
    yield
    get_scheduler().shutdown()


app = FastAPI(
    title="YOLOv8-DeepSORT Tracking API",
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(jobs_router)


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}


@app.exception_handler(HTTPException)
async def http_exception_handler(_: Request, exc: HTTPException) -> JSONResponse:
    code_map = {
        400: "bad_request",
        404: "not_found",
        409: "conflict",
        413: "payload_too_large",
    }
    payload = ErrorResponse(
        error=ErrorPayload(
            code=code_map.get(exc.status_code, "http_error"),
            message=str(exc.detail),
        )
    )
    return JSONResponse(status_code=exc.status_code, content=payload.model_dump())


@app.exception_handler(Exception)
async def unhandled_exception_handler(_: Request, exc: Exception) -> JSONResponse:
    logging.exception("unhandled error")
    payload = ErrorResponse(
        error=ErrorPayload(code="internal_error", message=str(exc)),
    )
    return JSONResponse(status_code=500, content=payload.model_dump())
