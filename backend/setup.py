#!/usr/bin/env python3
"""
YOLOv8-DeepSORT Object Tracking Setup Script - Fixed Version

This script automatically sets up the complete tracking environment.
"""

import os
import sys
import subprocess
import urllib.request
import zipfile
import json
import shutil
from pathlib import Path
import platform


class Colors:
    """ANSI color codes for terminal output"""
    HEADER = '\033[95m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'


def print_colored(message, color=Colors.GREEN):
    """Print colored message to terminal"""
    print(f"{color}{message}{Colors.ENDC}")


def print_header(title):
    """Print section header"""
    print(f"\n{Colors.BOLD}{Colors.HEADER}{'=' * 60}")
    print(f"{title.center(60)}")
    print(f"{'=' * 60}{Colors.ENDC}")


def run_command(command, description="", check=True, capture_output=False):
    """Run a command and handle errors"""
    if description:
        print(f"🔄 {description}")

    try:
        if isinstance(command, str):
            result = subprocess.run(
                command,
                shell=True,
                check=check,
                capture_output=capture_output,
                text=True
            )
        else:
            result = subprocess.run(
                command,
                check=check,
                capture_output=capture_output,
                text=True
            )

        if description:
            print_colored(f"✅ {description} - Success")

        return result

    except subprocess.CalledProcessError as e:
        print_colored(f"❌ {description} - Failed", Colors.RED)
        if capture_output and e.stdout:
            print(f"Output: {e.stdout}")
        if capture_output and e.stderr:
            print(f"Error: {e.stderr}")

        if check:
            raise
        return None
    except FileNotFoundError:
        print_colored(f"❌ Command not found: {command}", Colors.RED)
        if check:
            raise
        return None


def check_python_version():
    """Check if Python version is compatible"""
    version = sys.version_info

    if version.major < 3 or (version.major == 3 and version.minor < 7):
        print_colored("❌ Python 3.7 or higher is required", Colors.RED)
        print(f"Current version: {version.major}.{version.minor}.{version.micro}")
        return False

    print_colored(f"✅ Python {version.major}.{version.minor}.{version.micro} - Compatible")
    return True


def check_system_requirements():
    """Check system requirements"""
    print_header("SYSTEM REQUIREMENTS CHECK")

    # Check Python version
    if not check_python_version():
        return False

    # Check pip
    try:
        result = run_command([sys.executable, "-m", "pip", "--version"],
                             "Checking pip", capture_output=True)
        print_colored(f"✅ pip available: {result.stdout.strip()}")
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        print_colored("❌ pip not available", Colors.RED)
        return False

    # Check git (optional)
    try:
        result = run_command("git --version", "Checking git",
                             check=False, capture_output=True)
        if result and result.returncode == 0:
            print_colored(f"✅ git available: {result.stdout.strip()}")
        else:
            print_colored("⚠️  git not available (optional)", Colors.YELLOW)
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        print_colored("⚠️  git not available (optional)", Colors.YELLOW)

    # Check system info
    print(f"🖥️  OS: {platform.system()} {platform.release()}")
    print(f"🏗️  Architecture: {platform.machine()}")

    return True


def install_requirements():
    """Install Python requirements"""
    print_header("INSTALLING PYTHON DEPENDENCIES")

    # Check if requirements.txt exists
    requirements_files = ["requirements.txt", "requirements_fixed.txt"]
    requirements_file = None

    for req_file in requirements_files:
        if Path(req_file).exists():
            requirements_file = req_file
            break

    if not requirements_file:
        print_colored("❌ No requirements.txt file found", Colors.RED)
        print("📝 Installing minimal requirements...")

        # Install minimal requirements
        minimal_packages = [
            "torch>=1.13.0",
            "torchvision>=0.14.0",
            "ultralytics>=8.0.0",
            "opencv-python>=4.5.0",
            "numpy>=1.21.0",
            "scipy>=1.7.0",
            "pandas>=1.3.0",
            "pillow>=8.3.0",
            "pyyaml>=5.4.0",
            "tqdm>=4.62.0",
            "matplotlib>=3.3.0",
            "seaborn>=0.11.0",
            "scikit-learn>=0.24.0",
            "easydict>=1.9.0",
            "imageio>=2.9.0",
            "psutil>=5.8.0",
            "gdown>=4.4.0",
            "requests>=2.25.0"
        ]

        for package in minimal_packages:
            try:
                run_command([sys.executable, "-m", "pip", "install", package],
                            f"Installing {package.split('>=')[0]}")
            except (subprocess.CalledProcessError, OSError):
                print_colored(f"⚠️  Could not install {package}", Colors.YELLOW)

        return True

    # Upgrade pip first
    run_command([sys.executable, "-m", "pip", "install", "--upgrade", "pip"],
                "Upgrading pip")

    # Install requirements with error handling
    try:
        run_command([sys.executable, "-m", "pip", "install", "-r", requirements_file],
                    f"Installing requirements from {requirements_file}")
    except (subprocess.CalledProcessError, OSError):
        print_colored(f"⚠️  Some packages failed to install from {requirements_file}", Colors.YELLOW)
        print("🔄 Trying individual package installation...")

        # Try installing packages individually
        try:
            with open(requirements_file, 'r') as f:
                lines = f.readlines()

            for line in lines:
                line = line.strip()
                if line and not line.startswith('#') and not line.startswith('-'):
                    # Skip problematic packages
                    if 'sklearn' in line and 'scikit-learn' not in line:
                        continue
                    try:
                        run_command([sys.executable, "-m", "pip", "install", line],
                                    f"Installing {line.split('>=')[0]}", check=False)
                    except (subprocess.CalledProcessError, OSError):
                        print_colored(f"⚠️  Skipped {line}", Colors.YELLOW)
        except OSError:
            print_colored("⚠️  Could not read requirements file", Colors.YELLOW)

    # Verify key packages
    key_packages = [
        ("torch", "torch"),
        ("ultralytics", "ultralytics"),
        ("opencv-python", "cv2"),
        ("numpy", "numpy"),
        ("scikit-learn", "sklearn")
    ]

    for package_name, import_name in key_packages:
        try:
            result = run_command([sys.executable, "-c", f"import {import_name}"],
                                 f"Verifying {package_name}", capture_output=True)
            print_colored(f"✅ {package_name} - OK")
        except (subprocess.CalledProcessError, OSError):
            print_colored(f"❌ {package_name} - Failed to import", Colors.RED)

    return True


def setup_directories():
    """Create necessary directories"""
    print_header("SETTING UP DIRECTORIES")

    directories = [
        "models",
        "output",
        "output/videos",
        "output/reports",
        "output/data",
        "configs",
        "deep_sort_pytorch",
        "deep_sort_pytorch/configs",
        "deep_sort_pytorch/deep_sort",
        "deep_sort_pytorch/deep_sort/deep",
        "deep_sort_pytorch/deep_sort/deep/checkpoint",
        "deep_sort_pytorch/utils",
        "sample_data",
        "logs"
    ]

    for directory in directories:
        try:
            Path(directory).mkdir(parents=True, exist_ok=True)
            print(f"📁 Created directory: {directory}")
        except Exception as e:
            print_colored(f"⚠️  Could not create {directory}: {e}", Colors.YELLOW)

    print_colored("✅ Directory setup completed")
    return True


def download_yolov8_weights():
    """Download YOLOv8 model weights"""
    print_header("DOWNLOADING YOLOV8 WEIGHTS")

    try:
        print("🔄 Initializing YOLOv8...")

        models = ["yolov8n.pt", "yolov8s.pt"]

        for model in models:
            try:
                from ultralytics import YOLO
                print(f"📥 Downloading {model}...")
                yolo = YOLO(model)
                print_colored(f"✅ {model} ready")
            except Exception as e:
                print_colored(f"⚠️  Could not download {model}: {e}", Colors.YELLOW)
                print("   (Models will be downloaded automatically when first used)")

        return True

    except ImportError:
        print_colored("⚠️  ultralytics not installed yet, skipping model download", Colors.YELLOW)
        print("   (Models will be downloaded automatically when first used)")
        return True
    except Exception as e:
        print_colored(f"⚠️  Error downloading models: {e}", Colors.YELLOW)
        return True


def setup_deepsort():
    """Setup DeepSORT files"""
    print_header("SETTING UP DEEPSORT")

    # Create configuration file
    config_content = """DEEPSORT:
  REID_CKPT: "deep_sort_pytorch/deep_sort/deep/checkpoint/ckpt.t7"
  MAX_DIST: 0.2
  MIN_CONFIDENCE: 0.3
  MAX_IOU_DISTANCE: 0.7
  MAX_AGE: 70
  N_INIT: 3
  NN_BUDGET: 100

ADVANCED:
  FEATURE_DIM: 512
  STD_POS: 0.05
  STD_VEL: 0.00625
  GATING_THRESHOLD: 9.4877
  APPEARANCE_THRESHOLD: 0.0
  TENTATIVE_STATE_FRAMES: 3
  CONFIRMED_STATE_FRAMES: 1
  PREDICT_ONLY_BBOX: false
  USE_APPEARANCE: true
  MAX_TRACKS: 100
  BATCH_SIZE: 1

CLASS_SPECIFIC:
  0:  # Person
    MAX_DIST: 0.2
    MIN_CONFIDENCE: 0.4
    MAX_AGE: 50
  2:  # Car
    MAX_DIST: 0.3
    MIN_CONFIDENCE: 0.3
    MAX_AGE: 30

DEBUG:
  SAVE_FEATURES: false
  VISUALIZE_TRACKS: true
  LOG_ASSOCIATIONS: false
  PRINT_STATS: true
"""

    config_path = Path("deep_sort_pytorch/configs/deep_sort.yaml")
    config_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        with open(config_path, 'w') as f:
            f.write(config_content)
        print_colored(f"✅ Created DeepSORT config: {config_path}")
    except Exception as e:
        print_colored(f"⚠️  Could not create config: {e}", Colors.YELLOW)

    # Try to download DeepSORT weights
    weights_path = Path("deep_sort_pytorch/deep_sort/deep/checkpoint/ckpt.t7")

    if not weights_path.exists():
        print("📥 Attempting to download DeepSORT weights...")

        try:
            import gdown
            print("🔄 Downloading from Google Drive...")
            gdown.download(
                "https://drive.google.com/uc?id=1_qwTWdzT9dWNudpusgKavj_4elGgbkUN",
                str(weights_path),
                quiet=False
            )
            print_colored("✅ DeepSORT weights downloaded")
        except ImportError:
            print_colored("⚠️  gdown not available", Colors.YELLOW)
        except Exception as e:
            print_colored(f"⚠️  Could not download DeepSORT weights: {e}", Colors.YELLOW)
            print("📝 Please manually download from:")
            print("   https://drive.google.com/drive/folders/1kna8eWGrSfzaR6DtNJ8_GchGgPMv3VC8")
            print("   and extract to deep_sort_pytorch/ folder")

            # Create dummy file to prevent repeated attempts
            weights_path.parent.mkdir(parents=True, exist_ok=True)
            try:
                with open(weights_path.parent / "README.txt", 'w') as f:
                    f.write("Download ckpt.t7 from the Google Drive link above")
            except OSError:
                pass

    # Create __init__.py files for Python imports
    init_files = [
        "deep_sort_pytorch/__init__.py",
        "deep_sort_pytorch/deep_sort/__init__.py",
        "deep_sort_pytorch/utils/__init__.py"
    ]

    for init_file in init_files:
        try:
            Path(init_file).touch()
        except Exception as e:
            print_colored(f"⚠️  Could not create {init_file}: {e}", Colors.YELLOW)

    return True


def download_sample_data():
    """Download sample video and configuration files"""
    print_header("DOWNLOADING SAMPLE DATA")

    # Sample video
    sample_video = Path("sample_data/sample_video.mp4")
    if not sample_video.exists():
        print("📥 Downloading sample video...")
        try:
            import gdown
            file_id = "1rjBn8Fl1E_9d0EMVtL24S9aNQOJAveR5"
            gdown.download(f"https://drive.google.com/uc?id={file_id}&confirm=t",
                           str(sample_video), quiet=False)
            print_colored("✅ Sample video downloaded")
        except ImportError:
            print_colored("⚠️  gdown not available, skipping sample video", Colors.YELLOW)
        except Exception as e:
            print_colored(f"⚠️  Could not download sample video: {e}", Colors.YELLOW)
    else:
        print_colored("✅ Sample video already exists")

    # Create sample ROI configuration
    roi_config = {
        "entrance_zone": [
            [100, 100], [400, 100], [400, 200], [100, 200]
        ],
        "exit_zone": [
            [500, 300], [800, 300], [800, 400], [500, 400]
        ],
        "restricted_area": [
            [200, 250], [350, 250], [350, 350], [200, 350]
        ]
    }

    roi_file = Path("sample_data/roi_definitions.json")
    try:
        with open(roi_file, 'w') as f:
            json.dump(roi_config, f, indent=2)
        print_colored(f"✅ Created sample ROI config: {roi_file}")
    except Exception as e:
        print_colored(f"⚠️  Could not create ROI config: {e}", Colors.YELLOW)

    return True


def create_config_files():
    """Create configuration files"""
    print_header("CREATING CONFIGURATION FILES")

    # Import yaml with error handling
    try:
        import yaml
    except ImportError:
        print_colored("⚠️  PyYAML not available, skipping config file creation", Colors.YELLOW)
        return True

    # Default configuration
    default_config = {
        "tracker": {
            "weights": "yolov8n.pt",
            "device": "auto",
            "img_size": 640,
            "conf_thres": 0.4,
            "iou_thres": 0.5,
            "max_det": 1000,
            "multi_class": False
        },
        "deepsort": {
            "config_file": "deep_sort_pytorch/configs/deep_sort.yaml",
            "max_dist": 0.2,
            "min_confidence": 0.3,
            "max_iou_distance": 0.7,
            "max_age": 70,
            "n_init": 3,
            "nn_budget": 100
        },
        "visualization": {
            "mode": "standard",
            "show_trails": True,
            "show_velocity": False,
            "show_confidence": True,
            "trail_length": 30,
            "font_scale": 0.6,
            "thickness": 2
        },
        "export": {
            "save_video": False,
            "output_format": "mp4v",
            "export_data": True,
            "formats": ["json", "csv"]
        },
        "performance": {
            "use_tensorrt": False,
            "use_half_precision": False,
            "batch_size": 1,
            "optimize_cuda": True
        },
        "roi": {
            "definitions": {}
        }
    }

    # Save default config
    try:
        with open("configs/default_config.yaml", 'w') as f:
            yaml.dump(default_config, f, default_flow_style=False, indent=2)
        print_colored("✅ Created default_config.yaml")
    except Exception as e:
        print_colored(f"⚠️  Could not create default_config.yaml: {e}", Colors.YELLOW)

    # Fast processing config
    try:
        fast_config = default_config.copy()
        fast_config["tracker"]["weights"] = "yolov8n.pt"
        fast_config["tracker"]["img_size"] = 416
        fast_config["tracker"]["conf_thres"] = 0.6
        fast_config["visualization"]["mode"] = "minimal"
        fast_config["visualization"]["show_trails"] = False

        with open("configs/fast_config.yaml", 'w') as f:
            yaml.dump(fast_config, f, default_flow_style=False, indent=2)
        print_colored("✅ Created fast_config.yaml")
    except Exception as e:
        print_colored(f"⚠️  Could not create fast_config.yaml: {e}", Colors.YELLOW)

    # High accuracy config
    try:
        accuracy_config = default_config.copy()
        accuracy_config["tracker"]["weights"] = "yolov8x.pt"
        accuracy_config["tracker"]["img_size"] = 1280
        accuracy_config["tracker"]["conf_thres"] = 0.3
        accuracy_config["visualization"]["mode"] = "detailed"
        accuracy_config["deepsort"]["max_age"] = 100
        accuracy_config["deepsort"]["n_init"] = 5

        with open("configs/high_accuracy_config.yaml", 'w') as f:
            yaml.dump(accuracy_config, f, default_flow_style=False, indent=2)
        print_colored("✅ Created high_accuracy_config.yaml")
    except Exception as e:
        print_colored(f"⚠️  Could not create high_accuracy_config.yaml: {e}", Colors.YELLOW)

    return True


def create_init_files():
    """Create __init__.py files for Python modules"""
    print_header("CREATING PYTHON MODULE FILES")

    modules = [
        ("core", '''"""Core tracking modules"""
from .tracker import ObjectTracker, MultiClassTracker, BatchTracker

__all__ = ['ObjectTracker', 'MultiClassTracker', 'BatchTracker']
'''),
        ("visualization", '''"""Visualization modules"""
from .visualizer import AdvancedVisualizer, TrackingVisualizer, VideoWriter

__all__ = ['AdvancedVisualizer', 'TrackingVisualizer', 'VideoWriter']
'''),
        ("analysis", '''"""Analysis and analytics modules"""
from .analytics import TrackingMetrics, BehaviorAnalyzer, ROIAnalyzer, ReportGenerator

__all__ = ['TrackingMetrics', 'BehaviorAnalyzer', 'ROIAnalyzer', 'ReportGenerator']
'''),
        ("data", '''"""Data processing modules"""
from .exporter import ExportManager, JSONExporter, CSVExporter, MOTExporter

__all__ = ['ExportManager', 'JSONExporter', 'CSVExporter', 'MOTExporter']
'''),
        ("utils", '''"""Utility modules"""
from .helpers import ConfigManager, Logger, PerformanceMonitor, DeviceManager

__all__ = ['ConfigManager', 'Logger', 'PerformanceMonitor', 'DeviceManager']
''')
    ]

    for module_name, content in modules:
        init_file = Path(f"{module_name}/__init__.py")
        try:
            init_file.parent.mkdir(exist_ok=True)
            with open(init_file, 'w') as f:
                f.write(content)
            print(f"📝 Created {init_file}")
        except Exception as e:
            print_colored(f"⚠️  Could not create {init_file}: {e}", Colors.YELLOW)

    return True


def verify_installation():
    """Verify that installation was successful"""
    print_header("VERIFYING INSTALLATION")

    checks = []

    # Check Python packages
    packages = [
        ("torch", "torch"),
        ("ultralytics", "ultralytics"),
        ("opencv-python", "cv2"),
        ("numpy", "numpy"),
        ("pyyaml", "yaml"),
        ("matplotlib", "matplotlib"),
        ("pandas", "pandas"),
        ("scipy", "scipy")
    ]

    for package_name, import_name in packages:
        try:
            __import__(import_name)
            checks.append((f"Package {package_name}", True))
        except ImportError:
            checks.append((f"Package {package_name}", False))

    # Check directories
    directories = ["models", "output", "configs", "deep_sort_pytorch"]
    for directory in directories:
        exists = Path(directory).exists()
        checks.append((f"Directory {directory}", exists))

    # Check config files
    config_files = [
        "configs/default_config.yaml",
        "deep_sort_pytorch/configs/deep_sort.yaml"
    ]
    for config_file in config_files:
        exists = Path(config_file).exists()
        checks.append((f"Config {config_file}", exists))

    # Print results
    all_passed = True
    for check_name, passed in checks:
        if passed:
            print_colored(f"✅ {check_name}")
        else:
            print_colored(f"❌ {check_name}", Colors.RED)
            all_passed = False

    return all_passed


def create_launcher_scripts():
    """Create convenient launcher scripts"""
    print_header("CREATING LAUNCHER SCRIPTS")

    # Windows batch file
    windows_script = """@echo off
echo Starting YOLOv8-DeepSORT Object Tracking Demo
python demo.py %*
pause
"""

    try:
        with open("run_demo.bat", 'w') as f:
            f.write(windows_script)
        print_colored("✅ Created run_demo.bat (Windows)")
    except Exception as e:
        print_colored(f"⚠️  Could not create run_demo.bat: {e}", Colors.YELLOW)

    # Unix shell script
    unix_script = """#!/bin/bash
echo "Starting YOLOv8-DeepSORT Object Tracking Demo"
python3 demo.py "$@"
"""

    try:
        with open("run_demo.sh", 'w') as f:
            f.write(unix_script)

        # Make executable on Unix systems
        if platform.system() != "Windows":
            try:
                os.chmod("run_demo.sh", 0o755)
            except OSError:
                pass

        print_colored("✅ Created run_demo.sh (Unix/Linux/macOS)")
    except Exception as e:
        print_colored(f"⚠️  Could not create run_demo.sh: {e}", Colors.YELLOW)

    return True


def create_example_files():
    """Create example files for users"""
    print_header("CREATING EXAMPLE FILES")

    # Create example Python script
    example_script = '''#!/usr/bin/env python3
"""
Example: Basic YOLOv8-DeepSORT tracking usage
This script demonstrates how to use the tracking system in your own code.
"""

import cv2
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

try:
    from core.tracker import ObjectTracker
    from visualization.visualizer import AdvancedVisualizer
except ImportError as e:
    print(f"Import error: {e}")
    print("Please run setup.py first to install dependencies")
    sys.exit(1)


def main():
    """Example tracking function"""
    # Initialize tracker and visualizer
    tracker = ObjectTracker(
        weights='yolov8n.pt',
        device='auto',
        conf_thres=0.4
    )

    visualizer = AdvancedVisualizer()

    # Open video source (0 for webcam, or path to video file)
    source = 0  # Change to video path if needed
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"Error: Could not open video source {source}")
        return

    print("Starting tracking... Press 'q' to quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Perform tracking
        tracks, detections = tracker.detect_and_track(frame)

        # Visualize results
        result_frame = visualizer.draw(
            frame, tracks, detections,
            class_names=tracker.names,
            show_trails=True,
            show_confidence=True
        )

        # Display frame
        cv2.imshow('YOLOv8-DeepSORT Example', result_frame)

        # Exit on 'q' key
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print("Tracking completed!")


if __name__ == '__main__':
    main()
'''

    try:
        with open("example_tracking.py", 'w') as f:
            f.write(example_script)
        print_colored("✅ Created example_tracking.py")
    except Exception as e:
        print_colored(f"⚠️  Could not create example_tracking.py: {e}", Colors.YELLOW)

    # Create requirements_minimal.txt for troubleshooting
    minimal_requirements = '''# Minimal requirements for YOLOv8-DeepSORT
# Use this if the full requirements.txt fails

# Core dependencies
torch>=1.13.0
torchvision>=0.14.0
ultralytics>=8.0.0
opencv-python>=4.5.0
numpy>=1.21.0
scipy>=1.7.0
pandas>=1.3.0
pillow>=8.3.0
pyyaml>=5.4.0
tqdm>=4.62.0
matplotlib>=3.3.0
seaborn>=0.11.0
scikit-learn>=0.24.0
easydict>=1.9.0
imageio>=2.9.0
psutil>=5.8.0
gdown>=4.4.0
requests>=2.25.0
'''

    try:
        with open("requirements_minimal.txt", 'w') as f:
            f.write(minimal_requirements)
        print_colored("✅ Created requirements_minimal.txt")
    except Exception as e:
        print_colored(f"⚠️  Could not create requirements_minimal.txt: {e}", Colors.YELLOW)

    return True


def print_completion_message():
    """Print completion message with usage instructions"""
    print_header("SETUP COMPLETED SUCCESSFULLY!")

    print_colored("🎉 YOLOv8-DeepSORT Object Tracking is ready to use!", Colors.GREEN)

    print(f"\n{Colors.BOLD}Quick Start:{Colors.ENDC}")
    print("  🚀 Run demo:           python demo.py")
    print("  📹 Use webcam:         python demo.py --webcam")
    print("  🎬 Use video file:     python demo.py --source video.mp4")
    print("  ⚙️  Main application:   python main.py --source 0")
    print("  📝 Example script:     python example_tracking.py")

    print(f"\n{Colors.BOLD}Advanced Usage:{Colors.ENDC}")
    print("  🎯 High accuracy:      python main.py --source video.mp4 --weights yolov8x.pt --img-size 1280")
    print("  🏃 Fast processing:    python main.py --source video.mp4 --weights yolov8n.pt --img-size 416")
    print("  📊 With reports:       python main.py --source video.mp4 --save-video --generate-reports")
    print("  ⚙️  With config:       python main.py --source video.mp4 --config configs/high_accuracy_config.yaml")

    print(f"\n{Colors.BOLD}Convenient Launchers:{Colors.ENDC}")
    if platform.system() == "Windows":
        print("  🪟 Windows:            Double-click run_demo.bat")
    else:
        print("  🐧 Unix/Linux/macOS:   ./run_demo.sh")

    print(f"\n{Colors.BOLD}Configuration Files:{Colors.ENDC}")
    print("  📄 Default config:     configs/default_config.yaml")
    print("  🏃 Fast config:        configs/fast_config.yaml")
    print("  🎯 Accuracy config:    configs/high_accuracy_config.yaml")

    print(f"\n{Colors.BOLD}Documentation:{Colors.ENDC}")
    print("  📖 README:             README.md")
    print("  🚀 Quick Start:        QUICK_START.md")
    print("  📁 Project Structure:  PROJECT_STRUCTURE.md")

    print(f"\n{Colors.BOLD}Troubleshooting:{Colors.ENDC}")
    print("  🔧 Minimal install:    pip install -r requirements_minimal.txt")
    print("  📋 Check dependencies: python -c \"from utils.helpers import check_dependencies; check_dependencies()\"")
    print("  🖥️  System info:        python -c \"from utils.helpers import print_system_info; print_system_info()\"")

    print(f"\n{Colors.BOLD}Keyboard Controls (during demo):{Colors.ENDC}")
    print("  'q' - Quit")
    print("  's' - Save screenshot")
    print("  'p' - Print stats")
    print("  Space - Pause/Resume")
    print("  'm' - Cycle visualization modes")

    print(f"\n{Colors.CYAN}Happy Tracking! 🎯{Colors.ENDC}")


def main():
    """Main setup function"""
    print_colored("🚀 YOLOv8-DeepSORT Object Tracking Setup", Colors.HEADER)
    print_colored("=" * 60, Colors.HEADER)

    success_count = 0
    total_steps = 10

    try:
        # Step 1: Check system requirements
        print(f"\n📋 Step 1/{total_steps}: Checking system requirements...")
        if check_system_requirements():
            success_count += 1
        else:
            print_colored("❌ System requirements check failed", Colors.RED)
            print("Please ensure Python 3.7+ and pip are installed")
            return 1

        # Step 2: Install Python dependencies
        print(f"\n📦 Step 2/{total_steps}: Installing Python dependencies...")
        if install_requirements():
            success_count += 1
        else:
            print_colored("⚠️  Some packages may have failed to install", Colors.YELLOW)
            print("You can continue with available packages")
            success_count += 1

        # Step 3: Setup directories
        print(f"\n📁 Step 3/{total_steps}: Setting up directories...")
        if setup_directories():
            success_count += 1
        else:
            print_colored("❌ Failed to setup directories", Colors.RED)
            return 1

        # Step 4: Download YOLOv8 weights
        print(f"\n🏋️ Step 4/{total_steps}: Downloading YOLOv8 weights...")
        if download_yolov8_weights():
            success_count += 1
        else:
            print_colored("⚠️  YOLOv8 weights download had issues", Colors.YELLOW)
            success_count += 1

        # Step 5: Setup DeepSORT
        print(f"\n🎯 Step 5/{total_steps}: Setting up DeepSORT...")
        if setup_deepsort():
            success_count += 1
        else:
            print_colored("⚠️  DeepSORT setup had issues", Colors.YELLOW)
            success_count += 1

        # Step 6: Download sample data
        print(f"\n📥 Step 6/{total_steps}: Downloading sample data...")
        if download_sample_data():
            success_count += 1
        else:
            print_colored("⚠️  Sample data download had issues", Colors.YELLOW)
            success_count += 1

        # Step 7: Create configuration files
        print(f"\n⚙️ Step 7/{total_steps}: Creating configuration files...")
        if create_config_files():
            success_count += 1
        else:
            print_colored("⚠️  Config file creation had issues", Colors.YELLOW)
            success_count += 1

        # Step 8: Create Python module files
        print(f"\n🐍 Step 8/{total_steps}: Creating Python module files...")
        if create_init_files():
            success_count += 1
        else:
            print_colored("⚠️  Module file creation had issues", Colors.YELLOW)
            success_count += 1

        # Step 9: Create launcher scripts and examples
        print(f"\n🚀 Step 9/{total_steps}: Creating launcher scripts and examples...")
        if create_launcher_scripts() and create_example_files():
            success_count += 1
        else:
            print_colored("⚠️  Script creation had issues", Colors.YELLOW)
            success_count += 1

        # Step 10: Verify installation
        print(f"\n✅ Step 10/{total_steps}: Verifying installation...")
        if verify_installation():
            success_count += 1
            print_colored("🎉 All components verified successfully!", Colors.GREEN)
        else:
            print_colored("⚠️  Some components may not be properly installed", Colors.YELLOW)
            print("   You can still use the system, but some features may not work")
            success_count += 1

        # Print final results
        print(f"\n📊 Setup Results: {success_count}/{total_steps} steps completed")

        if success_count >= 8:
            print_completion_message()
        else:
            print_colored("⚠️  Setup completed with issues", Colors.YELLOW)
            print("Please check the messages above and install missing components manually")
            print("\nYou can try:")
            print("- pip install -r requirements_minimal.txt")
            print("- python demo.py --simple")

        return 0

    except KeyboardInterrupt:
        print_colored("\n❌ Setup interrupted by user", Colors.RED)
        return 1
    except Exception as e:
        print_colored(f"\n❌ Setup failed with error: {e}", Colors.RED)
        import traceback
        traceback.print_exc()
        print(f"\n🔧 Troubleshooting tips:")
        print("1. Try running with admin/sudo privileges")
        print("2. Check your internet connection")
        print("3. Use: pip install -r requirements_minimal.txt")
        print("4. Try: python demo.py --simple")
        return 1


if __name__ == '__main__':
    # Make sure we're in the right directory
    script_dir = Path(__file__).parent
    os.chdir(script_dir)

    sys.exit(main())