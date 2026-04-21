#!/usr/bin/env python3
"""
YOLOv8-DeepSORT Object Tracking - Simple Demo Script

This script provides an easy-to-use demo for testing the tracking system
with minimal setup and configuration.
"""

import os
import sys
import cv2
import time
import argparse
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

def check_requirements():
    """Check if required packages are installed"""
    try:
        import torch
        import ultralytics
        import numpy as np
        import yaml
        print("✅ All required packages found!")
        return True
    except ImportError as e:
        print(f"❌ Missing required package: {e}")
        print("📦 Please run: pip install -r requirements.txt")
        return False

def download_sample_video():
    """Download sample video if not exists"""
    sample_video = "sample_video.mp4"
    
    if os.path.exists(sample_video):
        print(f"✅ Sample video found: {sample_video}")
        return sample_video
    
    print("📥 Sample video not found. Attempting to download...")
    try:
        import gdown
        file_id = "1rjBn8Fl1E_9d0EMVtL24S9aNQOJAveR5"
        gdown.download(f"https://drive.google.com/uc?id={file_id}&confirm=t", sample_video, quiet=False)
        print(f"✅ Sample video downloaded: {sample_video}")
        return sample_video
    except Exception as e:
        print(f"⚠️  Could not download sample video: {e}")
        return None

def check_deepsort_files():
    """Check if DeepSORT files exist"""
    deepsort_config = "deep_sort_pytorch/configs/deep_sort.yaml"
    deepsort_weights = "deep_sort_pytorch/deep_sort/deep/checkpoint/ckpt.t7"
    
    if os.path.exists(deepsort_config):
        print("✅ DeepSORT config found")
        config_ok = True
    else:
        print("❌ DeepSORT config not found")
        config_ok = False
    
    if os.path.exists(deepsort_weights):
        print("✅ DeepSORT weights found")
        weights_ok = True
    else:
        print("❌ DeepSORT weights not found")
        weights_ok = False
    
    if not (config_ok and weights_ok):
        print("📦 Please run setup.py to download DeepSORT files")
        return False
    
    return True

def create_minimal_config():
    """Create minimal DeepSORT config if not exists"""
    config_dir = Path("deep_sort_pytorch/configs")
    config_dir.mkdir(parents=True, exist_ok=True)
    
    config_path = config_dir / "deep_sort.yaml"
    
    if not config_path.exists():
        config_content = """
DEEPSORT:
  REID_CKPT: "deep_sort_pytorch/deep_sort/deep/checkpoint/ckpt.t7"
  MAX_DIST: 0.2
  MIN_CONFIDENCE: 0.3
  MAX_IOU_DISTANCE: 0.7
  MAX_AGE: 70
  N_INIT: 3
  NN_BUDGET: 100
"""
        with open(config_path, 'w') as f:
            f.write(config_content.strip())
        print(f"📝 Created minimal config: {config_path}")

class SimpleTracker:
    """Simplified tracker for demo purposes"""
    
    def __init__(self, weights='yolov8n.pt', device='cpu'):
        """Initialize simple tracker"""
        print("🔧 Initializing tracker...")
        
        try:
            from ultralytics import YOLO
            self.model = YOLO(weights)
            self.device = device
            
            # Simple color palette
            self.colors = [
                (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0),
                (255, 0, 255), (0, 255, 255), (128, 0, 128), (255, 165, 0)
            ]
            
            print(f"✅ Tracker initialized with {weights}")
            
        except Exception as e:
            print(f"❌ Error initializing tracker: {e}")
            raise
    
    def detect(self, frame):
        """Simple detection without tracking"""
        try:
            results = self.model(frame, verbose=False)
            
            detections = []
            if results[0].boxes is not None:
                boxes = results[0].boxes.xyxy.cpu().numpy()
                confidences = results[0].boxes.conf.cpu().numpy()
                class_ids = results[0].boxes.cls.cpu().numpy().astype(int)
                
                for box, conf, cls_id in zip(boxes, confidences, class_ids):
                    detections.append({
                        'bbox': box,
                        'confidence': conf,
                        'class_id': cls_id,
                        'class_name': self.model.names.get(cls_id, 'Unknown')
                    })
            
            return detections
            
        except Exception as e:
            print(f"⚠️  Detection error: {e}")
            return []
    
    def draw_detections(self, frame, detections):
        """Draw detection results on frame"""
        for i, det in enumerate(detections):
            bbox = det['bbox']
            conf = det['confidence']
            class_name = det['class_name']
            
            # Get color
            color = self.colors[i % len(self.colors)]
            
            # Draw bounding box
            x1, y1, x2, y2 = map(int, bbox)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            # Draw label
            label = f"{class_name}: {conf:.2f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
            cv2.rectangle(frame, (x1, y1 - label_size[1] - 10),
                         (x1 + label_size[0], y1), color, -1)
            cv2.putText(frame, label, (x1, y1 - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        return frame

class AdvancedTracker:
    """Advanced tracker using full YOLOv8-DeepSORT system"""
    
    def __init__(self, weights='yolov8n.pt', device='cpu'):
        """Initialize advanced tracker"""
        print("🔧 Initializing advanced tracker...")
        
        try:
            # Import project modules
            from core.tracker import ObjectTracker
            from visualization.visualizer import AdvancedVisualizer
            
            self.tracker = ObjectTracker(
                weights=weights,
                device=device,
                conf_thres=0.4,
                iou_thres=0.5
            )
            
            self.visualizer = AdvancedVisualizer()
            
            print("✅ Advanced tracker initialized")
            
        except Exception as e:
            print(f"❌ Error initializing advanced tracker: {e}")
            print("🔄 Falling back to simple tracker...")
            raise
    
    def process_frame(self, frame):
        """Process frame with tracking"""
        tracks, detections = self.tracker.detect_and_track(frame)
        
        result_frame = self.visualizer.draw(
            frame, tracks, detections,
            class_names=self.tracker.names,
            show_trails=True,
            show_confidence=True
        )
        
        return result_frame, len(tracks), len(detections)

def run_demo(args):
    """Run the demo"""
    print("🚀 Starting YOLOv8-DeepSORT Demo")
    print("=" * 50)
    
    # Check requirements
    if not check_requirements():
        return False
    
    # Determine source
    if args.source is None:
        # Auto-detect source
        if args.webcam:
            source = 0
            print("📹 Using webcam")
        else:
            source = download_sample_video()
            if source is None:
                print("❌ No video source available")
                print("💡 Try: python demo.py --webcam")
                return False
            print(f"🎬 Using video file: {source}")
    else:
        source = args.source
        if source.isdigit():
            source = int(source)
            print(f"📹 Using camera {source}")
        else:
            print(f"🎬 Using video file: {source}")
    
    # Initialize tracker
    try:
        if args.simple or not check_deepsort_files():
            print("🔧 Using simple detection mode")
            tracker = SimpleTracker(args.weights, args.device)
            use_advanced = False
        else:
            print("🔧 Using advanced tracking mode")
            tracker = AdvancedTracker(args.weights, args.device)
            use_advanced = True
            
    except Exception as e:
        print(f"❌ Tracker initialization failed: {e}")
        print("🔄 Trying simple mode...")
        try:
            tracker = SimpleTracker(args.weights, args.device)
            use_advanced = False
        except Exception as e2:
            print(f"❌ Simple tracker also failed: {e2}")
            return False
    
    # Open video source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"❌ Could not open video source: {source}")
        return False
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print(f"📊 Video: {width}x{height} @ {fps} FPS")
    
    # Demo loop
    frame_count = 0
    start_time = time.time()
    
    print("\n🎮 Controls:")
    print("  'q' - Quit")
    print("  's' - Save screenshot") 
    print("  'p' - Print stats")
    print("  Space - Pause/Resume")
    
    paused = False
    
    try:
        while True:
            if not paused:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
            
            # Process frame
            if use_advanced:
                try:
                    result_frame, num_tracks, num_detections = tracker.process_frame(frame)
                    info_text = f"Tracks: {num_tracks}, Detections: {num_detections}"
                except Exception as e:
                    print(f"⚠️  Processing error: {e}")
                    result_frame = frame
                    info_text = "Processing error"
            else:
                detections = tracker.detect(frame)
                result_frame = tracker.draw_detections(frame, detections)
                info_text = f"Objects: {len(detections)}"
            
            # Add info overlay
            elapsed = time.time() - start_time
            current_fps = frame_count / elapsed if elapsed > 0 else 0
            
            cv2.putText(result_frame, f"FPS: {current_fps:.1f}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(result_frame, info_text, (10, 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(result_frame, f"Frame: {frame_count}", (10, 110),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            if paused:
                cv2.putText(result_frame, "PAUSED - Press Space to resume", 
                           (width//2 - 200, height//2),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
            
            # Display frame
            cv2.imshow('YOLOv8-DeepSORT Demo', result_frame)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord('s'):
                screenshot_path = f"demo_screenshot_{int(time.time())}.jpg"
                cv2.imwrite(screenshot_path, result_frame)
                print(f"📸 Screenshot saved: {screenshot_path}")
            elif key == ord('p'):
                print(f"📊 Stats: FPS={current_fps:.1f}, Frames={frame_count}, Time={elapsed:.1f}s")
            elif key == ord(' '):
                paused = not paused
                print(f"⏸️  {'Paused' if paused else 'Resumed'}")
    
    except KeyboardInterrupt:
        print("\n🛑 Demo interrupted by user")
    
    finally:
        cap.release()
        cv2.destroyAllWindows()
        
        # Final stats
        total_time = time.time() - start_time
        avg_fps = frame_count / total_time if total_time > 0 else 0
        
        print("\n📊 Demo completed!")
        print(f"   Processed: {frame_count} frames")
        print(f"   Duration: {total_time:.1f} seconds") 
        print(f"   Average FPS: {avg_fps:.1f}")
    
    return True

def main():
    """Main function"""
    parser = argparse.ArgumentParser(
        description='YOLOv8-DeepSORT Simple Demo',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python demo.py                    # Auto-detect source
  python demo.py --webcam           # Use webcam
  python demo.py --source video.mp4 # Use video file
  python demo.py --simple           # Simple detection only
        """
    )
    
    parser.add_argument('--source', type=str, help='Video source (file path or camera index)')
    parser.add_argument('--webcam', action='store_true', help='Use webcam (camera 0)')
    parser.add_argument('--weights', type=str, default='yolov8n.pt', help='YOLOv8 model weights')
    parser.add_argument('--device', type=str, default='cpu', help='Device (cpu, 0, 1, ...)')
    parser.add_argument('--simple', action='store_true', help='Use simple detection mode (no tracking)')
    
    args = parser.parse_args()
    
    # Auto-detect device
    if args.device == 'cpu':
        try:
            import torch
            if torch.cuda.is_available():
                args.device = '0'
                print(f"🚀 CUDA detected, using GPU: {args.device}")
        except (ImportError, RuntimeError):
            pass
    
    print(f"⚙️  Configuration:")
    print(f"   Weights: {args.weights}")
    print(f"   Device: {args.device}")
    print(f"   Mode: {'Simple' if args.simple else 'Advanced'}")
    
    # Run demo
    success = run_demo(args)
    
    if success:
        print("✅ Demo completed successfully!")
        return 0
    else:
        print("❌ Demo failed!")
        return 1

if __name__ == '__main__':
    sys.exit(main())
