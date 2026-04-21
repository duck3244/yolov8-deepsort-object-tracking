"""Smoke tests for ConfigManager and default YAML config."""

import sys
from pathlib import Path

import pytest
import yaml

pytest.importorskip("cv2", reason="opencv-python not installed")
pytest.importorskip("torch", reason="torch not installed")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.helpers import ConfigManager  # noqa: E402


def test_default_config_yaml_is_valid():
    config_path = PROJECT_ROOT / "configs" / "default.yaml"
    assert config_path.exists(), "configs/default.yaml is missing"

    with open(config_path, "r") as f:
        data = yaml.safe_load(f)

    expected_sections = {"tracker", "deepsort", "visualization", "export", "performance", "roi"}
    assert expected_sections.issubset(data.keys())


def test_config_manager_default_values():
    cm = ConfigManager()
    assert cm.get("tracker.weights") == "yolov8n.pt"
    assert cm.get("tracker.conf_thres") == pytest.approx(0.4)
    assert cm.get("deepsort.max_age") == 70
    assert cm.get("nonexistent.key", default="fallback") == "fallback"


def test_config_manager_loads_default_yaml():
    config_path = PROJECT_ROOT / "configs" / "default.yaml"
    cm = ConfigManager(config_path=str(config_path))

    assert cm.get("tracker.img_size") == 640
    assert cm.get("export.formats") == ["json", "csv"]


def test_config_manager_rejects_unsupported_format(tmp_path):
    bad = tmp_path / "config.txt"
    bad.write_text("not a config")

    cm = ConfigManager(config_path=str(bad))
    assert cm.get("tracker.weights") == "yolov8n.pt"
