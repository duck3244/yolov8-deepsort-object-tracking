"""Smoke tests for small utilities in utils.helpers."""

import sys
from pathlib import Path

import pytest

pytest.importorskip("cv2", reason="opencv-python not installed")
pytest.importorskip("torch", reason="torch not installed")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.helpers import ValidationUtils, format_time  # noqa: E402


def test_format_time_seconds():
    assert format_time(0) == "0.0s"
    assert format_time(1.5).endswith("s")


def test_format_time_minutes_and_hours():
    assert "m" in format_time(75)
    assert "h" in format_time(3700)


def test_validate_config_file_rejects_missing(tmp_path):
    assert ValidationUtils.validate_config_file(tmp_path / "missing.yaml") is False


def test_validate_config_file_accepts_yaml(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("a: 1")
    assert ValidationUtils.validate_config_file(p) is True


def test_validate_output_path_creates_parents(tmp_path):
    target = tmp_path / "nested" / "deeper" / "out.mp4"
    assert ValidationUtils.validate_output_path(target) is True
    assert target.parent.exists()
