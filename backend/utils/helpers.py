"""
Utility functions and helper classes for YOLOv8-DeepSORT Object Tracking
Contains common utilities, configuration management, logging, and performance tools
"""

import os
import sys
import time
import logging
import json
import cv2
import numpy as np
import torch
from pathlib import Path
from collections import defaultdict, deque
from contextlib import contextmanager
import psutil
from datetime import datetime, timedelta
import platform
import subprocess

_module_logger = logging.getLogger(__name__)


class ConfigManager:
    """
    Configuration manager for tracking system
    """

    def __init__(self, config_path=None):
        """
        Initialize configuration manager

        Args:
            config_path: Path to configuration file
        """
        self.config_path = config_path
        self.config = self._load_default_config()

        if config_path and os.path.exists(config_path):
            self.load_config(config_path)

    def _load_default_config(self):
        """Load default configuration"""
        return {
            'tracker': {
                'weights': 'yolov8n.pt',
                'device': 'auto',
                'img_size': 640,
                'conf_thres': 0.4,
                'iou_thres': 0.5,
                'max_det': 1000,
                'multi_class': False,
                'class_configs': {}
            },
            'deepsort': {
                'config_file': 'deep_sort_pytorch/configs/deep_sort.yaml',
                'max_dist': 0.2,
                'min_confidence': 0.3,
                'max_iou_distance': 0.7,
                'max_age': 70,
                'n_init': 3,
                'nn_budget': 100
            },
            'visualization': {
                'mode': 'standard',
                'show_trails': True,
                'show_velocity': False,
                'show_confidence': True,
                'trail_length': 30,
                'font_scale': 0.6,
                'thickness': 2
            },
            'export': {
                'save_video': False,
                'output_format': 'mp4v',
                'export_data': True,
                'formats': ['json', 'csv']
            },
            'performance': {
                'use_tensorrt': False,
                'use_half_precision': False,
                'batch_size': 1,
                'optimize_cuda': True
            },
            'roi': {
                'definitions': {}
            }
        }

    def load_config(self, config_path):
        """Load configuration from file"""
        config_path = Path(config_path)

        try:
            if config_path.suffix.lower() in ['.yaml', '.yml']:
                import yaml
                with open(config_path, 'r') as f:
                    loaded_config = yaml.safe_load(f)
            elif config_path.suffix.lower() == '.json':
                with open(config_path, 'r') as f:
                    loaded_config = json.load(f)
            else:
                raise ValueError(f"Unsupported config format: {config_path.suffix}")

            # Merge with default config
            self._deep_merge(self.config, loaded_config)

        except Exception as e:
            _module_logger.warning("Could not load config from %s: %s", config_path, e)

    def save_config(self, output_path):
        """Save current configuration to file"""
        output_path = Path(output_path)

        try:
            if output_path.suffix.lower() in ['.yaml', '.yml']:
                import yaml
                with open(output_path, 'w') as f:
                    yaml.dump(self.config, f, indent=2, default_flow_style=False)
            elif output_path.suffix.lower() == '.json':
                with open(output_path, 'w') as f:
                    json.dump(self.config, f, indent=2)
            else:
                raise ValueError(f"Unsupported config format: {output_path.suffix}")

        except Exception as e:
            _module_logger.error("Error saving config to %s: %s", output_path, e)

    def get(self, key_path, default=None):
        """
        Get configuration value using dot notation

        Args:
            key_path: Dot-separated key path (e.g., 'tracker.weights')
            default: Default value if key not found
        """
        keys = key_path.split('.')
        value = self.config

        for key in keys:
            if isinstance(value, dict) and key in value:
                value = value[key]
            else:
                return default

        return value

    def set(self, key_path, value):
        """
        Set configuration value using dot notation

        Args:
            key_path: Dot-separated key path
            value: Value to set
        """
        keys = key_path.split('.')
        config_dict = self.config

        for key in keys[:-1]:
            if key not in config_dict:
                config_dict[key] = {}
            config_dict = config_dict[key]

        config_dict[keys[-1]] = value

    def _deep_merge(self, base_dict, update_dict):
        """Deep merge two dictionaries"""
        for key, value in update_dict.items():
            if key in base_dict and isinstance(base_dict[key], dict) and isinstance(value, dict):
                self._deep_merge(base_dict[key], value)
            else:
                base_dict[key] = value


class Logger:
    """
    Enhanced logging system for tracking
    """

    def __init__(self, name="YOLOv8-DeepSORT", level=logging.INFO,
                 log_file=None, console_output=True):
        """
        Initialize logger

        Args:
            name: Logger name
            level: Logging level
            log_file: Optional log file path
            console_output: Whether to output to console
        """
        self.logger = logging.getLogger(name)
        self.logger.setLevel(level)

        # Clear existing handlers
        self.logger.handlers.clear()

        # Create formatter
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )

        # Console handler
        if console_output:
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setFormatter(formatter)
            self.logger.addHandler(console_handler)

        # File handler
        if log_file:
            try:
                file_handler = logging.FileHandler(log_file)
                file_handler.setFormatter(formatter)
                self.logger.addHandler(file_handler)
            except Exception as e:
                _module_logger.warning("Could not create log file %s: %s", log_file, e)

    def info(self, message):
        """Log info message"""
        self.logger.info(message)

    def warning(self, message):
        """Log warning message"""
        self.logger.warning(message)

    def error(self, message):
        """Log error message"""
        self.logger.error(message)

    def debug(self, message):
        """Log debug message"""
        self.logger.debug(message)

    def critical(self, message):
        """Log critical message"""
        self.logger.critical(message)


class PerformanceMonitor:
    """
    Performance monitoring and profiling utilities
    """

    def __init__(self, window_size=100):
        """
        Initialize performance monitor

        Args:
            window_size: Number of samples to keep for rolling statistics
        """
        self.window_size = window_size
        self.timers = defaultdict(lambda: deque(maxlen=window_size))
        self.counters = defaultdict(int)
        self.current_timers = {}

        # System monitoring
        self.cpu_usage = deque(maxlen=window_size)
        self.memory_usage = deque(maxlen=window_size)
        self.gpu_usage = deque(maxlen=window_size)

        self.start_time = time.time()

    @contextmanager
    def timer(self, name):
        """Context manager for timing operations"""
        start_time = time.time()
        try:
            yield
        finally:
            elapsed = time.time() - start_time
            self.timers[name].append(elapsed)

    def start_timer(self, name):
        """Start a named timer"""
        self.current_timers[name] = time.time()

    def stop_timer(self, name):
        """Stop a named timer and record the elapsed time"""
        if name in self.current_timers:
            elapsed = time.time() - self.current_timers[name]
            self.timers[name].append(elapsed)
            del self.current_timers[name]
            return elapsed
        return 0

    def increment_counter(self, name, value=1):
        """Increment a counter"""
        self.counters[name] += value

    def update_system_stats(self):
        """Update system performance statistics"""
        try:
            # CPU usage
            cpu_percent = psutil.cpu_percent()
            self.cpu_usage.append(cpu_percent)

            # Memory usage
            memory = psutil.virtual_memory()
            self.memory_usage.append(memory.percent)

            # GPU usage (if available)
            try:
                import GPUtil
                gpus = GPUtil.getGPUs()
                if gpus:
                    gpu_load = gpus[0].load * 100
                    self.gpu_usage.append(gpu_load)
            except Exception:
                pass
        except Exception as e:
            # Silently ignore system monitoring errors
            pass

    def get_timer_stats(self, name):
        """Get statistics for a timer"""
        if name not in self.timers or not self.timers[name]:
            return {}

        times = list(self.timers[name])
        return {
            'count': len(times),
            'total': sum(times),
            'mean': np.mean(times),
            'std': np.std(times),
            'min': np.min(times),
            'max': np.max(times),
            'fps': 1.0 / np.mean(times) if np.mean(times) > 0 else 0
        }

    def get_system_stats(self):
        """Get system performance statistics"""
        stats = {}

        if self.cpu_usage:
            stats['cpu'] = {
                'current': self.cpu_usage[-1],
                'average': np.mean(self.cpu_usage),
                'max': np.max(self.cpu_usage)
            }

        if self.memory_usage:
            stats['memory'] = {
                'current': self.memory_usage[-1],
                'average': np.mean(self.memory_usage),
                'max': np.max(self.memory_usage)
            }

        if self.gpu_usage:
            stats['gpu'] = {
                'current': self.gpu_usage[-1],
                'average': np.mean(self.gpu_usage),
                'max': np.max(self.gpu_usage)
            }

        return stats

    def print_summary(self):
        """Print performance summary"""
        print("\n" + "="*60)
        print("PERFORMANCE SUMMARY")
        print("="*60)

        # Timer statistics
        for name, times in self.timers.items():
            if times:
                stats = self.get_timer_stats(name)
                print(f"{name:20s}: {stats['mean']*1000:6.2f}ms ± {stats['std']*1000:5.2f}ms "
                      f"(FPS: {stats['fps']:5.1f}, Count: {stats['count']})")

        # Counter statistics
        if self.counters:
            print("\nCounters:")
            for name, count in self.counters.items():
                print(f"{name:20s}: {count}")

        # System statistics
        system_stats = self.get_system_stats()
        if system_stats:
            print("\nSystem Resources:")
            for resource, stats in system_stats.items():
                print(f"{resource.upper():20s}: {stats['current']:5.1f}% "
                      f"(avg: {stats['average']:5.1f}%, max: {stats['max']:5.1f}%)")

        print("="*60)


class DeviceManager:
    """
    Device management and optimization utilities
    """

    def __init__(self):
        """Initialize device manager"""
        self.available_devices = self._detect_devices()
        self.current_device = 'cpu'

    def _detect_devices(self):
        """Detect available compute devices"""
        devices = ['cpu']

        try:
            if torch.cuda.is_available():
                for i in range(torch.cuda.device_count()):
                    devices.append(f'cuda:{i}')
        except (RuntimeError, AssertionError):
            pass

        return devices

    def get_optimal_device(self, preferred=None):
        """
        Get optimal device for computation

        Args:
            preferred: Preferred device (None for auto-detection)
        """
        if preferred == 'auto':
            preferred = None

        if preferred and preferred in self.available_devices:
            return preferred

        # Auto-select best device
        try:
            if torch.cuda.is_available():
                # Select GPU with most free memory
                best_gpu = 0
                max_free_memory = 0

                for i in range(torch.cuda.device_count()):
                    torch.cuda.set_device(i)
                    total_memory = torch.cuda.get_device_properties(i).total_memory
                    allocated_memory = torch.cuda.memory_allocated(i)
                    free_memory = total_memory - allocated_memory

                    if free_memory > max_free_memory:
                        max_free_memory = free_memory
                        best_gpu = i

                return f'cuda:{best_gpu}'
        except (RuntimeError, AssertionError):
            pass

        return 'cpu'

    def optimize_device(self, device):
        """Apply device-specific optimizations"""
        try:
            if device.startswith('cuda'):
                # Enable CUDA optimizations
                torch.backends.cudnn.benchmark = True
                torch.backends.cudnn.deterministic = False

                # Clear cache
                torch.cuda.empty_cache()
        except (RuntimeError, AssertionError):
            pass

        self.current_device = device

    def get_device_info(self, device=None):
        """Get information about a device"""
        if device is None:
            device = self.current_device

        info = {'device': device}

        try:
            if device.startswith('cuda'):
                gpu_id = int(device.split(':')[1]) if ':' in device else 0
                props = torch.cuda.get_device_properties(gpu_id)

                info.update({
                    'name': props.name,
                    'total_memory': props.total_memory,
                    'allocated_memory': torch.cuda.memory_allocated(gpu_id),
                    'cached_memory': torch.cuda.memory_reserved(gpu_id),
                    'compute_capability': f"{props.major}.{props.minor}"
                })
        except (RuntimeError, AssertionError, ValueError, IndexError):
            pass

        return info


class VideoUtils:
    """
    Video processing utilities
    """

    @staticmethod
    def get_video_info(video_path):
        """Get video file information"""
        try:
            cap = cv2.VideoCapture(video_path)

            if not cap.isOpened():
                return None

            info = {
                'path': video_path,
                'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                'fps': cap.get(cv2.CAP_PROP_FPS),
                'frame_count': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
                'codec': int(cap.get(cv2.CAP_PROP_FOURCC)),
                'duration': 0
            }

            if info['fps'] > 0:
                info['duration'] = info['frame_count'] / info['fps']

            cap.release()
            return info

        except Exception as e:
            _module_logger.error("Error getting video info: %s", e)
            return None

    @staticmethod
    def resize_frame(frame, target_size, maintain_aspect=True):
        """
        Resize frame to target size

        Args:
            frame: Input frame
            target_size: Target size (width, height)
            maintain_aspect: Whether to maintain aspect ratio
        """
        if maintain_aspect:
            h, w = frame.shape[:2]
            target_w, target_h = target_size

            # Calculate scaling factor
            scale = min(target_w / w, target_h / h)
            new_w, new_h = int(w * scale), int(h * scale)

            # Resize frame
            resized = cv2.resize(frame, (new_w, new_h))

            # Create padded frame
            result = np.zeros((target_h, target_w, 3), dtype=np.uint8)
            y_offset = (target_h - new_h) // 2
            x_offset = (target_w - new_w) // 2
            result[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized

            return result
        else:
            return cv2.resize(frame, target_size)

    @staticmethod
    def extract_frames(video_path, output_dir, interval=1, max_frames=None):
        """
        Extract frames from video

        Args:
            video_path: Input video path
            output_dir: Output directory for frames
            interval: Frame extraction interval
            max_frames: Maximum number of frames to extract
        """
        try:
            cap = cv2.VideoCapture(video_path)
            output_dir = Path(output_dir)
            output_dir.mkdir(exist_ok=True)

            frame_count = 0
            extracted_count = 0

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                if frame_count % interval == 0:
                    output_path = output_dir / f"frame_{extracted_count:06d}.jpg"
                    cv2.imwrite(str(output_path), frame)
                    extracted_count += 1

                    if max_frames and extracted_count >= max_frames:
                        break

                frame_count += 1

            cap.release()
            return extracted_count

        except Exception as e:
            _module_logger.error("Error extracting frames: %s", e)
            return 0


class ValidationUtils:
    """
    Validation utilities for inputs and system state
    """

    @staticmethod
    def validate_video_source(source):
        """Validate video source (file or camera)"""
        if isinstance(source, int) or (isinstance(source, str) and source.isdigit()):
            # Camera source
            return True

        if isinstance(source, str):
            # File source
            return Path(source).exists()

        return False

    @staticmethod
    def validate_model_weights(weights_path):
        """Validate model weights file"""
        if not Path(weights_path).exists():
            return False

        # Check file extension
        valid_extensions = ['.pt', '.pth', '.onnx', '.trt', '.pb']
        return Path(weights_path).suffix.lower() in valid_extensions

    @staticmethod
    def validate_config_file(config_path):
        """Validate configuration file"""
        if not Path(config_path).exists():
            return False

        # Check file extension
        valid_extensions = ['.yaml', '.yml', '.json']
        return Path(config_path).suffix.lower() in valid_extensions

    @staticmethod
    def validate_output_path(output_path):
        """Validate output path"""
        output_path = Path(output_path)

        # Check if parent directory exists or can be created
        try:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            return True
        except OSError:
            return False


class SystemUtils:
    """
    System utilities and information
    """

    @staticmethod
    def get_system_info():
        """Get comprehensive system information"""
        info = {
            'platform': {
                'system': platform.system(),
                'release': platform.release(),
                'version': platform.version(),
                'machine': platform.machine(),
                'processor': platform.processor(),
                'python_version': platform.python_version()
            },
            'cpu': {
                'physical_cores': psutil.cpu_count(logical=False),
                'logical_cores': psutil.cpu_count(logical=True),
                'current_frequency': psutil.cpu_freq().current if psutil.cpu_freq() else 'Unknown',
                'usage_percent': psutil.cpu_percent(interval=1)
            },
            'memory': {
                'total': psutil.virtual_memory().total,
                'available': psutil.virtual_memory().available,
                'used': psutil.virtual_memory().used,
                'percentage': psutil.virtual_memory().percent
            },
            'gpu': {},
            'opencv': {
                'version': cv2.__version__,
                'cuda_support': cv2.cuda.getCudaEnabledDeviceCount() > 0 if hasattr(cv2, 'cuda') else False
            },
            'torch': {}
        }

        # GPU information
        try:
            if torch.cuda.is_available():
                info['gpu']['cuda_available'] = True
                info['gpu']['device_count'] = torch.cuda.device_count()
                info['gpu']['current_device'] = torch.cuda.current_device()
                info['gpu']['devices'] = []

                for i in range(torch.cuda.device_count()):
                    props = torch.cuda.get_device_properties(i)
                    device_info = {
                        'id': i,
                        'name': props.name,
                        'total_memory': props.total_memory,
                        'major': props.major,
                        'minor': props.minor
                    }
                    info['gpu']['devices'].append(device_info)
            else:
                info['gpu']['cuda_available'] = False
        except (RuntimeError, AssertionError, AttributeError):
            info['gpu']['error'] = 'Could not access GPU information'

        # PyTorch information
        try:
            info['torch'] = {
                'version': torch.__version__,
                'cuda_version': torch.version.cuda if torch.cuda.is_available() else None,
                'cudnn_version': torch.backends.cudnn.version() if torch.cuda.is_available() else None
            }
        except (RuntimeError, AttributeError):
            info['torch']['error'] = 'Could not access PyTorch information'

        return info

    @staticmethod
    def check_dependencies():
        """Check if all required dependencies are available"""
        required_packages = [
            ('torch', 'PyTorch'),
            ('cv2', 'OpenCV'),
            ('numpy', 'NumPy'),
            ('yaml', 'PyYAML'),
            ('ultralytics', 'Ultralytics'),
            ('pandas', 'Pandas'),
            ('matplotlib', 'Matplotlib'),
            ('scipy', 'SciPy'),
            ('sklearn', 'Scikit-learn')
        ]

        missing_packages = []
        available_packages = []

        for package_name, display_name in required_packages:
            try:
                __import__(package_name)
                available_packages.append(display_name)
            except ImportError:
                missing_packages.append(display_name)

        return {
            'available': available_packages,
            'missing': missing_packages,
            'all_available': len(missing_packages) == 0
        }

    @staticmethod
    def get_gpu_memory_usage():
        """Get GPU memory usage information"""
        gpu_info = {}

        try:
            if torch.cuda.is_available():
                for i in range(torch.cuda.device_count()):
                    torch.cuda.set_device(i)
                    total_memory = torch.cuda.get_device_properties(i).total_memory
                    allocated_memory = torch.cuda.memory_allocated(i)
                    cached_memory = torch.cuda.memory_reserved(i)
                    free_memory = total_memory - allocated_memory

                    gpu_info[f'gpu_{i}'] = {
                        'total_memory': total_memory,
                        'allocated_memory': allocated_memory,
                        'cached_memory': cached_memory,
                        'free_memory': free_memory,
                        'utilization_percent': (allocated_memory / total_memory) * 100
                    }
        except Exception as e:
            gpu_info['error'] = str(e)

        return gpu_info


# Utility functions
def format_time(seconds):
    """Format time in seconds to human-readable string"""
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = int(seconds // 60)
        remaining_seconds = seconds % 60
        return f"{minutes}m {remaining_seconds:.1f}s"
    else:
        hours = int(seconds // 3600)
        remaining_minutes = int((seconds % 3600) // 60)
        remaining_seconds = seconds % 60
        return f"{hours}h {remaining_minutes}m {remaining_seconds:.1f}s"


def format_bytes(bytes_value):
    """Format bytes to human-readable string"""
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if bytes_value < 1024.0:
            return f"{bytes_value:.1f} {unit}"
        bytes_value /= 1024.0
    return f"{bytes_value:.1f} PB"


def print_system_info():
    """Print comprehensive system information"""
    print("=" * 60)
    print("SYSTEM INFORMATION")
    print("=" * 60)

    info = SystemUtils.get_system_info()

    # Platform information
    print(f"\n🖥️  Platform:")
    print(f"   OS: {info['platform']['system']} {info['platform']['release']}")
    print(f"   Architecture: {info['platform']['machine']}")
    print(f"   Python: {info['platform']['python_version']}")

    # CPU information
    print(f"\n🔧 CPU:")
    print(f"   Cores: {info['cpu']['physical_cores']} physical, {info['cpu']['logical_cores']} logical")
    print(f"   Usage: {info['cpu']['usage_percent']:.1f}%")

    # Memory information
    print(f"\n💾 Memory:")
    print(f"   Total: {format_bytes(info['memory']['total'])}")
    print(f"   Available: {format_bytes(info['memory']['available'])}")
    print(f"   Usage: {info['memory']['percentage']:.1f}%")

    # GPU information
    print(f"\n🎮 GPU:")
    if info['gpu'].get('cuda_available'):
        print(f"   CUDA Available: Yes ({info['gpu']['device_count']} devices)")
        for device in info['gpu']['devices']:
            print(f"   Device {device['id']}: {device['name']}")
            print(f"      Memory: {format_bytes(device['total_memory'])}")
    else:
        print("   CUDA Available: No")

    # OpenCV information
    print(f"\n📷 OpenCV:")
    print(f"   Version: {info['opencv']['version']}")
    print(f"   CUDA Support: {info['opencv']['cuda_support']}")

    # PyTorch information
    print(f"\n🔥 PyTorch:")
    if 'version' in info['torch']:
        print(f"   Version: {info['torch']['version']}")
        print(f"   CUDA Version: {info['torch']['cuda_version'] or 'N/A'}")
    else:
        print("   Not available")

    # Dependencies check
    print(f"\n📦 Dependencies:")
    deps = SystemUtils.check_dependencies()
    print(f"   Available: {', '.join(deps['available'])}")
    if deps['missing']:
        print(f"   Missing: {', '.join(deps['missing'])}")

    print("=" * 60)


def create_directory_structure():
    """Create standard directory structure for the project"""
    directories = [
        'models',
        'output',
        'output/videos',
        'output/reports',
        'output/data',
        'configs',
        'logs',
        'sample_data',
        'deep_sort_pytorch',
        'deep_sort_pytorch/configs',
        'deep_sort_pytorch/deep_sort',
        'deep_sort_pytorch/deep_sort/deep',
        'deep_sort_pytorch/deep_sort/deep/checkpoint',
        'deep_sort_pytorch/utils'
    ]

    created_dirs = []
    for directory in directories:
        try:
            Path(directory).mkdir(parents=True, exist_ok=True)
            created_dirs.append(directory)
        except Exception as e:
            _module_logger.warning("Could not create directory %s: %s", directory, e)

    return created_dirs


def download_file(url, output_path, description=""):
    """Download file from URL with progress"""
    try:
        import requests
        from tqdm import tqdm

        print(f"📥 Downloading {description}...")

        response = requests.get(url, stream=True)
        response.raise_for_status()

        total_size = int(response.headers.get('content-length', 0))

        with open(output_path, 'wb') as f, tqdm(
            desc=description,
            total=total_size,
            unit='B',
            unit_scale=True,
            unit_divisor=1024,
        ) as pbar:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))

        print(f"✅ {description} downloaded successfully")
        return True

    except Exception as e:
        print(f"❌ Error downloading {description}: {e}")
        return False


def run_command_with_output(command, description=""):
    """Run command and return output"""
    try:
        if description:
            print(f"🔄 {description}")

        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            check=True
        )

        if description:
            print(f"✅ {description} - Success")

        return result.stdout.strip()

    except subprocess.CalledProcessError as e:
        if description:
            print(f"❌ {description} - Failed")
        print(f"Error: {e.stderr}")
        return None

    except Exception as e:
        if description:
            print(f"❌ {description} - Error: {e}")
        return None