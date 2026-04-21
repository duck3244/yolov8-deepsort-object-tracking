"""API integration tests.

The inference worker is monkey-patched to skip the real YOLOv8+DeepSORT pass and
instead produce synthetic output files. This keeps the test suite fast and
GPU-free while still exercising the full FastAPI → scheduler → store pipeline.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("cv2", reason="opencv-python not installed")
pytest.importorskip("torch", reason="torch not installed")
pytest.importorskip("fastapi", reason="fastapi not installed")

BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from api import jobs as jobs_module  # noqa: E402
from api import worker as worker_module  # noqa: E402
from api.job_store import reset_store_for_tests  # noqa: E402
from api.main import app  # noqa: E402
from api.schemas import JobStatus  # noqa: E402


def _fake_inference(input_path: str, output_dir: str) -> None:
    """In-process stand-in for the real worker. No GPU, no OpenCV."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "tracked.mp4").write_bytes(b"FAKE_MP4")
    (out / "tracked.json").write_text(
        json.dumps({"metadata": {}, "summary": {}, "tracks": {}})
    )


class _SyncScheduler:
    """Drop-in for InferenceScheduler that runs inline and synchronously."""

    def __init__(self, store) -> None:
        self._store = store

    def submit(self, job) -> None:
        self._store.update_status(job.id, status=JobStatus.running, progress=0.0)
        try:
            _fake_inference(str(job.input_path), str(job.output_dir))
        except Exception as exc:  # pragma: no cover
            self._store.update_status(
                job.id, status=JobStatus.error, error=f"{type(exc).__name__}: {exc}"
            )
        else:
            self._store.update_status(job.id, status=JobStatus.done, progress=1.0)

    def shutdown(self) -> None:
        return None


@pytest.fixture
def client(monkeypatch, tmp_path):
    reset_store_for_tests()

    from api.job_store import get_store

    sched = _SyncScheduler(get_store())

    monkeypatch.setattr(jobs_module, "UPLOAD_ROOT", tmp_path / "uploads")
    monkeypatch.setattr(jobs_module, "OUTPUT_ROOT", tmp_path / "output")

    # Depends(get_scheduler) captured the worker-module function at import
    # time, so that is the key we must override.
    app.dependency_overrides[worker_module.get_scheduler] = lambda: sched

    with TestClient(app) as c:
        yield c

    app.dependency_overrides.clear()


def _upload_sample(client) -> dict:
    resp = client.post(
        "/api/jobs",
        files={"file": ("clip.mp4", b"dummy-bytes", "video/mp4")},
    )
    assert resp.status_code == 201, resp.text
    return resp.json()


def test_health(client):
    resp = client.get("/api/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_create_and_list_job(client):
    created = _upload_sample(client)
    assert created["status"] == JobStatus.done.value  # sync scheduler → immediate done

    listed = client.get("/api/jobs").json()
    assert len(listed) == 1
    assert listed[0]["id"] == created["id"]
    assert listed[0]["filename"] == "clip.mp4"


def test_get_job_detail_after_completion(client):
    created = _upload_sample(client)
    detail = client.get(f"/api/jobs/{created['id']}").json()
    assert detail["status"] == "done"
    assert detail["progress"] == 1.0
    assert detail["has_video"] is True
    assert detail["has_tracks"] is True
    assert detail["has_result"] is True
    assert detail["error"] is None


def test_get_tracks_returns_valid_json(client):
    created = _upload_sample(client)
    resp = client.get(f"/api/jobs/{created['id']}/tracks")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("application/json")
    payload = resp.json()
    assert set(payload.keys()) == {"metadata", "summary", "tracks"}


def test_video_endpoint_serves_upload(client):
    created = _upload_sample(client)
    resp = client.get(f"/api/jobs/{created['id']}/video")
    assert resp.status_code == 200
    assert resp.content == b"dummy-bytes"


def test_result_endpoint_serves_output(client):
    created = _upload_sample(client)
    resp = client.get(f"/api/jobs/{created['id']}/result")
    assert resp.status_code == 200
    assert resp.content == b"FAKE_MP4"


def test_delete_removes_job_and_files(client, tmp_path):
    created = _upload_sample(client)
    job_id = created["id"]
    out_dir = tmp_path / "output" / job_id
    assert out_dir.exists()

    resp = client.delete(f"/api/jobs/{job_id}")
    assert resp.status_code == 204

    assert not out_dir.exists()
    assert client.get(f"/api/jobs/{job_id}").status_code == 404


def test_unsupported_extension_rejected(client):
    resp = client.post(
        "/api/jobs",
        files={"file": ("evil.exe", b"x", "application/octet-stream")},
    )
    assert resp.status_code == 400
    body = resp.json()
    assert body["error"]["code"] == "bad_request"
    assert "unsupported file type" in body["error"]["message"]


def test_invalid_job_id_rejected(client):
    resp = client.get("/api/jobs/not-a-uuid")
    assert resp.status_code == 400


def test_get_missing_job_returns_404(client):
    resp = client.get("/api/jobs/00000000-0000-0000-0000-000000000000")
    assert resp.status_code == 404
    assert resp.json()["error"]["code"] == "not_found"


def test_filename_is_sanitized(client):
    resp = client.post(
        "/api/jobs",
        files={"file": ("../../etc/passwd.mp4", b"x", "video/mp4")},
    )
    assert resp.status_code == 201
    job = resp.json()
    detail = client.get(f"/api/jobs/{job['id']}").json()
    assert "/" not in detail["filename"]
    assert detail["filename"].endswith(".mp4")
