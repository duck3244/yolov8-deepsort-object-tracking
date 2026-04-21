"""Validate the shipped configs/default.yaml without importing project modules."""

from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_default_yaml_parses():
    config_path = PROJECT_ROOT / "configs" / "default.yaml"
    assert config_path.exists(), "configs/default.yaml is missing"

    with open(config_path, "r") as f:
        data = yaml.safe_load(f)

    assert isinstance(data, dict)


def test_default_yaml_has_expected_sections():
    config_path = PROJECT_ROOT / "configs" / "default.yaml"
    with open(config_path, "r") as f:
        data = yaml.safe_load(f)

    for section in ("tracker", "deepsort", "visualization", "export", "performance", "roi"):
        assert section in data, f"missing section: {section}"


def test_default_yaml_tracker_defaults():
    config_path = PROJECT_ROOT / "configs" / "default.yaml"
    with open(config_path, "r") as f:
        data = yaml.safe_load(f)

    tracker = data["tracker"]
    assert tracker["weights"] == "yolov8n.pt"
    assert tracker["img_size"] == 640
    assert 0.0 < tracker["conf_thres"] < 1.0
    assert 0.0 < tracker["iou_thres"] < 1.0
