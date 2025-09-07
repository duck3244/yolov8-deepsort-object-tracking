# 🎯 YOLOv8-DeepSORT Object Tracking

<div align="center">

![Python](https://img.shields.io/badge/Python-3.7+-blue.svg)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-orange.svg)
![DeepSORT](https://img.shields.io/badge/DeepSORT-Tracking-green.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-4.5+-red.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

**Real-time multi-object tracking using YOLOv8 detection and DeepSORT algorithm**

[🚀 Quick Start](#-quick-start) • [📖 Documentation](#-documentation) • [🎨 Features](#-features) • [💡 Examples](#-examples) • [🤝 Contributing](#-contributing)

</div>

---

## 🌟 Overview

This project provides a comprehensive real-time multi-object tracking system that combines the latest **YOLOv8** object detection with **DeepSORT** tracking algorithm. Built with a modular architecture, it offers advanced visualization, analytics, and data export capabilities for research and production use.

### ✨ Key Highlights

- 🔥 **Latest YOLOv8 Models** - Improved accuracy and speed over YOLOv7
- 🎯 **Advanced DeepSORT** - Stable multi-object tracking with ID persistence
- 🎨 **5 Visualization Modes** - From minimal to detailed analysis views
- 📊 **Comprehensive Analytics** - Behavior analysis, ROI tracking, performance metrics
- 💾 **Multi-format Export** - JSON, CSV, MOT, XML, SQLite, Pickle support
- ⚡ **Real-time Processing** - Webcam and video file support with GPU acceleration
- 🏗️ **Modular Design** - Easy to extend and customize for specific needs

## 🎬 Demo

<div align="center">

| Standard Mode | Heatmap Mode | Trails Mode |
|---------------|--------------|-------------|
| ![Standard](https://via.placeholder.com/250x150?text=Standard+Mode) | ![Heatmap](https://via.placeholder.com/250x150?text=Heatmap+Mode) | ![Trails](https://via.placeholder.com/250x150?text=Trails+Mode) |

</div>

## 🚀 Quick Start

### ⚡ One-Line Setup

```bash
git clone https://github.com/your-username/YOLOv8-DeepSORT-Object-Tracking.git
cd YOLOv8-DeepSORT-Object-Tracking
python setup.py  # Installs everything automatically!
```

### 🎯 Run Your First Tracking

```bash
# Webcam tracking
python main.py --source 0

# Video file tracking  
python main.py --source your_video.mp4

# With output video and reports
python main.py --source your_video.mp4 --save-video --generate-reports
```

**That's it! 🎉 You're now tracking objects in real-time.**

## 🛠️ Installation

### System Requirements

- **Python**: 3.7 or higher
- **OS**: Windows, macOS, Linux
- **GPU**: CUDA-compatible GPU recommended (optional)
- **Memory**: 4GB RAM minimum, 8GB recommended

### Quick Installation

```bash
# 1. Clone repository
git clone https://github.com/your-username/YOLOv8-DeepSORT-Object-Tracking.git
cd YOLOv8-DeepSORT-Object-Tracking

# 2. Automatic setup (recommended)
python setup.py
```

### Manual Installation

<details>
<summary>Click to expand manual installation steps</summary>

```bash
# 1. Install Python dependencies
pip install -r requirements.txt

# 2. Download DeepSORT files
# Visit: https://drive.google.com/drive/folders/1kna8eWGrSfzaR6DtNJ8_GchGgPMv3VC8
# Extract to deep_sort_pytorch/ folder

# 3. Download YOLOv8 weights (automatic on first run)
python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"

# 4. (Optional) Download sample video
gdown "https://drive.google.com/uc?id=1rjBn8Fl1E_9d0EMVtL24S9aNQOJAveR5&confirm=t"
```

</details>

## 🎨 Features

### 🎯 Object Detection & Tracking
- **YOLOv8 Integration** - Support for all YOLOv8 models (n, s, m, l, x)
- **DeepSORT Tracking** - Robust multi-object tracking with re-identification
- **Real-time Processing** - Optimized for live video streams
- **Batch Processing** - Handle multiple videos simultaneously

### 🎨 Advanced Visualization
- **Multiple Modes**: Standard, Minimal, Detailed, Heatmap, Trails-only
- **Dynamic Trails**: Object movement paths with fade effects
- **ROI Visualization**: Define and monitor regions of interest
- **Real-time Stats**: FPS, object counts, performance metrics
- **Interactive Controls**: Keyboard shortcuts for mode switching

### 📊 Analytics & Insights
- **Performance Metrics**: Track length, duration, detection accuracy
- **Behavior Analysis**: Speed, direction changes, movement patterns
- **Interaction Detection**: Object proximity and collision analysis
- **ROI Analytics**: Entry/exit patterns, dwell time analysis
- **Automated Reports**: HTML, PDF reports with visualizations

### 💾 Data Export & Integration
- **Multiple Formats**: JSON, CSV, MOT Challenge, XML, SQLite, Pickle
- **MOT Compatibility**: Standard format for tracking evaluation
- **Metadata Support**: Configuration, model info, timestamps
- **API Ready**: Easy integration with external systems

## 📚 Documentation

### 📖 Core Documentation
- [🚀 Quick Start Guide](QUICK_START.md) - Get up and running in 5 minutes
- [📁 Project Structure](PROJECT_STRUCTURE.md) - Detailed module organization
- [⚙️ Configuration Guide](docs/configuration.md) - Advanced settings
- [🎨 Visualization Guide](docs/visualization.md) - Customization options

### 🎓 Tutorials & Examples
- [Basic Tracking](examples/basic_tracking.py) - Simple tracking implementation
- [ROI Analysis](examples/roi_analysis.py) - Region-based analysis
- [Batch Processing](examples/batch_processing.py) - Multiple video processing
- [Custom Visualization](examples/custom_visualization.py) - Create custom views
- [Real-time Analytics](examples/real_time_analytics.py) - Live analysis

### 🔧 API Reference
- [Core Tracker](docs/api/tracker.md) - Main tracking classes
- [Visualization](docs/api/visualization.md) - Visualization components
- [Analytics](docs/api/analytics.md) - Analysis and metrics
- [Data Export](docs/api/export.md) - Export functionality

## 💡 Examples

### Basic Usage

```python
from core.tracker import ObjectTracker
from visualization.visualizer import AdvancedVisualizer

# Initialize tracker
tracker = ObjectTracker(weights='yolov8n.pt', device='0')
visualizer = AdvancedVisualizer()

# Process frame
tracks, detections = tracker.detect_and_track(frame)
result_frame = visualizer.draw(frame, tracks, detections)
```

### Advanced Configuration

```python
# Multi-class tracking with custom settings
from core.tracker import MultiClassTracker

class_configs = {
    0: {'conf_thres': 0.5, 'max_age': 50},  # Person
    2: {'conf_thres': 0.7, 'max_age': 30}   # Car
}

tracker = MultiClassTracker(
    class_configs=class_configs,
    weights='yolov8m.pt',
    device='cuda:0'
)
```

### ROI Analysis

```python
from analysis.analytics import ROIAnalyzer

# Define regions of interest
roi_definitions = {
    "entrance": [(100, 100), (300, 100), (300, 200), (100, 200)],
    "exit": [(500, 300), (700, 300), (700, 400), (500, 400)]
}

roi_analyzer = ROIAnalyzer(roi_definitions)
roi_results = roi_analyzer.analyze_tracks_in_rois(tracks_history)
```

### Data Export

```python
from data.exporter import ExportManager

# Export to multiple formats
exporter = ExportManager("output/tracking_data")
exported_files = exporter.export_all(
    tracks_history, 
    formats=['json', 'csv', 'mot']
)
```

## 📊 Performance

### Model Comparison

| Model | Size (MB) | Speed (FPS) | mAP50-95 | Best Use Case |
|-------|-----------|-------------|----------|---------------|
| YOLOv8n | 6.2 | 45+ | 37.3 | Real-time applications |
| YOLOv8s | 21.5 | 35+ | 44.9 | Balanced performance |
| YOLOv8m | 49.7 | 25+ | 50.2 | High accuracy needs |
| YOLOv8l | 83.7 | 20+ | 52.9 | Production systems |
| YOLOv8x | 131.4 | 15+ | 53.9 | Maximum accuracy |

*Benchmarks on RTX 3070, 640x640 input, including tracking overhead*

### Performance Tips

<details>
<summary>🚀 Speed Optimization</summary>

```bash
# Fast processing
python main.py --source video.mp4 \
    --weights yolov8n.pt \
    --img-size 416 \
    --conf-thres 0.6 \
    --viz-mode minimal
```

</details>

<details>
<summary>🎯 Accuracy Optimization</summary>

```bash
# High accuracy
python main.py --source video.mp4 \
    --weights yolov8x.pt \
    --img-size 1280 \
    --conf-thres 0.3 \
    --viz-mode detailed
```

</details>

## 🎛️ Usage

### Command Line Interface

```bash
# Basic tracking
python main.py --source SOURCE

# Advanced options
python main.py \
    --source video.mp4 \
    --weights yolov8m.pt \
    --img-size 1280 \
    --conf-thres 0.4 \
    --iou-thres 0.5 \
    --save-video \
    --output tracked_output.mp4 \
    --viz-mode detailed \
    --generate-reports

# Batch processing
python main.py --batch video1.mp4 video2.mp4 --output-dir results/

# Configuration file
python main.py --source video.mp4 --config configs/high_accuracy.yaml
```

### Available Arguments

<details>
<summary>📋 Complete argument list</summary>

| Argument | Description | Default |
|----------|-------------|---------|
| `--source` | Video source (file/camera) | Required |
| `--weights` | YOLOv8 model path | `yolov8n.pt` |
| `--device` | Compute device | `auto` |
| `--img-size` | Input image size | `640` |
| `--conf-thres` | Confidence threshold | `0.4` |
| `--iou-thres` | IoU threshold | `0.5` |
| `--save-video` | Save output video | `False` |
| `--output` | Output path | `output.mp4` |
| `--viz-mode` | Visualization mode | `standard` |
| `--generate-reports` | Create analysis reports | `False` |
| `--config` | Configuration file | `None` |
| `--batch` | Multiple sources | `None` |

</details>

### Interactive Controls

When running with display enabled:

| Key | Action |
|-----|--------|
| `q` | Quit application |
| `p` | Print performance stats |
| `s` | Save screenshot |
| `m` | Cycle visualization modes |
| `r` | Toggle ROI display |
| `Space` | Pause/resume |

## 🏗️ Project Structure

```
YOLOv8-DeepSORT-Object-Tracking/
├── 📁 core/                    # Core tracking modules
│   └── tracker.py             # Main tracking classes
├── 📁 visualization/           # Visualization components  
│   └── visualizer.py          # Advanced visualization
├── 📁 analysis/               # Analytics and metrics
│   └── analytics.py           # Behavior analysis, reports
├── 📁 data/                   # Data processing
│   └── exporter.py            # Multi-format export
├── 📁 utils/                  # Utilities and helpers
│   └── helpers.py             # Configuration, logging, etc.
├── 📁 configs/                # Configuration files
├── 📁 examples/               # Usage examples
├── 📁 tests/                  # Unit tests
├── main.py                    # Main application
├── demo.py                    # Quick demo script
├── setup.py                   # Installation script
└── requirements.txt           # Dependencies
```

See [📁 PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md) for detailed module information.

## 🔧 Configuration

### YAML Configuration

```yaml
# config.yaml
tracker:
  weights: "yolov8s.pt"
  device: "auto"
  img_size: 640
  conf_thres: 0.4
  iou_thres: 0.5

deepsort:
  max_dist: 0.2
  min_confidence: 0.3
  max_age: 70
  n_init: 3

visualization:
  mode: "standard"
  show_trails: true
  show_velocity: false
  show_confidence: true

roi:
  definitions:
    parking_area:
      - [100, 100]
      - [500, 100] 
      - [500, 400]
      - [100, 400]
```

### Usage with Config

```bash
python main.py --source video.mp4 --config config.yaml
```

## 🧪 Testing

```bash
# Run all tests
python -m pytest tests/

# Run specific test modules
python -m pytest tests/test_tracker.py -v
python -m pytest tests/test_visualizer.py -v
python -m pytest tests/test_analytics.py -v

# Run with coverage
python -m pytest tests/ --cov=core --cov=visualization --cov=analysis
```

## 🚀 Deployment

### Docker Deployment

```dockerfile
FROM python:3.9-slim

# Install system dependencies
RUN apt-get update && apt-get install -y \
    libglib2.0-0 libsm6 libxext6 libxrender-dev \
    libgomp1 libgl1-mesa-glx

WORKDIR /app
COPY . .
RUN pip install -r requirements.txt
RUN python setup.py

EXPOSE 8000
CMD ["python", "main.py", "--source", "0"]
```

### Cloud Deployment

<details>
<summary>☁️ AWS/GCP/Azure deployment guides</summary>

**AWS EC2 with GPU**
```bash
# Launch GPU instance (g4dn.xlarge recommended)
# Install CUDA drivers
# Clone and setup project
# Configure security groups for port access
```

**Google Cloud Platform**
```bash
# Create VM with GPU
gcloud compute instances create tracking-server \
    --accelerator=type=nvidia-tesla-t4,count=1 \
    --image-family=pytorch-latest-gpu \
    --machine-type=n1-standard-4
```

</details>

## 🤝 Contributing

We welcome contributions! Please see our [Contributing Guide](CONTRIBUTING.md) for details.

### Quick Contribution Steps

1. **Fork** the repository
2. **Create** a feature branch: `git checkout -b feature/amazing-feature`
3. **Commit** changes: `git commit -m 'Add amazing feature'`
4. **Push** to branch: `git push origin feature/amazing-feature`
5. **Open** a Pull Request

### Development Setup

```bash
# Clone your fork
git clone https://github.com/your-username/YOLOv8-DeepSORT-Object-Tracking.git

# Install development dependencies
pip install -r requirements-dev.txt

# Install pre-commit hooks
pre-commit install

# Run tests
pytest tests/
```
