#!/usr/bin/env python3
"""
YOLOv8-DeepSORT Object Tracking - Main Application
Entry point for the YOLOv8-DeepSORT object tracking system
"""

import os
import sys
import argparse
import json
import logging
import time
from pathlib import Path

import cv2

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

# Import project modules
from core.tracker import ObjectTracker, MultiClassTracker, BatchTracker
from visualization.visualizer import AdvancedVisualizer, VideoWriter
from analysis.analytics import TrackingMetrics, BehaviorAnalyzer, ROIAnalyzer, ReportGenerator
from data.exporter import ExportManager
from utils.helpers import (ConfigManager, Logger, PerformanceMonitor, 
                          DeviceManager, VideoUtils, ValidationUtils, 
                          print_system_info, format_time)


class TrackingApplication:
    """
    Main tracking application class
    """
    
    def __init__(self, config_path=None):
        """
        Initialize tracking application
        
        Args:
            config_path: Path to configuration file
        """
        # Initialize components
        self.config = ConfigManager(config_path)
        self.logger = Logger("TrackingApp", log_file="tracking.log")
        self.performance_monitor = PerformanceMonitor()
        self.device_manager = DeviceManager()
        
        # Core components
        self.tracker = None
        self.visualizer = None
        self.analytics = None
        self.exporter = None
        
        # Runtime state
        self.is_running = False
        self.frame_count = 0
        self.start_time = None
        
        self.logger.info("Tracking application initialized")
    
    def setup(self, args):
        """
        Setup tracking system with arguments
        
        Args:
            args: Command line arguments
        """
        self.logger.info("Setting up tracking system...")
        
        # Update config with command line arguments
        self._update_config_from_args(args)
        
        # Setup device
        device = self.device_manager.get_optimal_device(args.device)
        self.device_manager.optimize_device(device)
        self.logger.info(f"Using device: {device}")
        
        # Initialize tracker
        self._setup_tracker(device)
        
        # Initialize visualizer
        self._setup_visualizer()
        
        # Initialize analytics
        self._setup_analytics()
        
        # Initialize exporter
        self._setup_exporter(args)
        
        self.logger.info("Setup completed successfully")
    
    def _update_config_from_args(self, args):
        """Update configuration with command line arguments"""
        # Tracker settings
        if args.weights:
            self.config.set('tracker.weights', args.weights)
        if args.img_size:
            self.config.set('tracker.img_size', args.img_size)
        if args.conf_thres:
            self.config.set('tracker.conf_thres', args.conf_thres)
        if args.iou_thres:
            self.config.set('tracker.iou_thres', args.iou_thres)
        
        # Visualization settings
        self.config.set('visualization.show_trails', args.show_trails)
        self.config.set('visualization.show_velocity', args.show_velocity)
        self.config.set('visualization.show_confidence', args.show_confidence)
        
        # Export settings
        self.config.set('export.save_video', args.save_video)
        if args.output:
            self.config.set('export.output_path', args.output)
    
    def _setup_tracker(self, device):
        """Setup object tracker"""
        tracker_config = self.config.config['tracker']
        
        if self.config.get('tracker.multi_class', False):
            # Use multi-class tracker if configured
            class_configs = self.config.get('tracker.class_configs', {})
            self.tracker = MultiClassTracker(
                class_configs=class_configs,
                weights=tracker_config['weights'],
                device=device,
                img_size=tracker_config['img_size'],
                conf_thres=tracker_config['conf_thres'],
                iou_thres=tracker_config['iou_thres']
            )
        else:
            # Use standard tracker
            self.tracker = ObjectTracker(
                weights=tracker_config['weights'],
                device=device,
                img_size=tracker_config['img_size'],
                conf_thres=tracker_config['conf_thres'],
                iou_thres=tracker_config['iou_thres']
            )
        
        self.logger.info(f"Tracker initialized with {tracker_config['weights']}")
    
    def _setup_visualizer(self):
        """Setup visualizer"""
        self.visualizer = AdvancedVisualizer()
        
        # Set visualization mode
        vis_mode = self.config.get('visualization.mode', 'standard')
        self.visualizer.set_mode(vis_mode)
        
        self.logger.info(f"Visualizer initialized with mode: {vis_mode}")
    
    def _setup_analytics(self):
        """Setup analytics components"""
        self.analytics = {
            'metrics': TrackingMetrics(),
            'behavior': BehaviorAnalyzer(),
            'roi': None,
            'reporter': ReportGenerator()
        }
        
        # Setup ROI analyzer if ROI definitions exist
        roi_definitions = self.config.get('roi.definitions', None)
        if roi_definitions:
            self.analytics['roi'] = ROIAnalyzer(roi_definitions)
            self.logger.info(f"ROI analyzer initialized with {len(roi_definitions)} regions")
        
        self.logger.info("Analytics components initialized")
    
    def _setup_exporter(self, args):
        """Setup data exporter"""
        if args.output:
            base_path = Path(args.output).with_suffix('')
            self.exporter = ExportManager(
                base_output_path=base_path,
                metadata={
                    'source': args.source,
                    'model': self.config.get('tracker.weights'),
                    'config': self.config.config
                }
            )
            self.logger.info(f"Exporter initialized with base path: {base_path}")
    
    def run(self, source, output_path=None, display=True, save_video=False):
        """
        Run tracking on video source
        
        Args:
            source: Video source (file path or camera index)
            output_path: Output video path (if saving video)
            display: Whether to display video during processing
            save_video: Whether to save output video
        """
        self.logger.info(f"Starting tracking on source: {source}")
        
        # Validate source
        if not ValidationUtils.validate_video_source(source):
            self.logger.error(f"Invalid video source: {source}")
            return False
        
        # Initialize video capture
        cap = self._initialize_capture(source)
        if cap is None:
            return False
        
        # Get video properties
        video_info = self._get_video_properties(cap)
        self.logger.info(f"Video info: {video_info['width']}x{video_info['height']} @ {video_info['fps']}FPS")
        
        # Initialize video writer if needed
        video_writer = None
        if save_video and output_path:
            video_writer = VideoWriter(
                output_path, 
                video_info['fps'], 
                (video_info['width'], video_info['height'])
            )
        
        # Initialize ROI masks if needed
        if self.analytics['roi']:
            ret, init_frame = cap.read()
            if ret:
                self.analytics['roi'].initialize_masks(init_frame.shape)
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # Reset to beginning
        
        # Main processing loop
        self.is_running = True
        self.start_time = time.time()
        
        try:
            self._processing_loop(cap, video_writer, display, video_info)
        except KeyboardInterrupt:
            self.logger.info("Processing interrupted by user")
        except Exception as e:
            self.logger.error(f"Error during processing: {e}")
            return False
        finally:
            self._cleanup(cap, video_writer)
        
        # Generate reports
        self._generate_reports(source)
        
        self.logger.info("Tracking completed successfully")
        return True
    
    def _initialize_capture(self, source):
        """Initialize video capture"""
        if isinstance(source, str) and source.isdigit():
            source = int(source)
        
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            self.logger.error(f"Could not open video source: {source}")
            return None
        
        return cap
    
    def _get_video_properties(self, cap):
        """Get video properties"""
        return {
            'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            'fps': cap.get(cv2.CAP_PROP_FPS),
            'frame_count': int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        }
    
    def _processing_loop(self, cap, video_writer, display, video_info):
        """Main processing loop"""
        while self.is_running:
            # Update system stats
            self.performance_monitor.update_system_stats()
            
            # Read frame
            with self.performance_monitor.timer('frame_read'):
                ret, frame = cap.read()
                if not ret:
                    break
            
            self.frame_count += 1
            frame_time = time.time()
            
            # Track objects
            with self.performance_monitor.timer('tracking'):
                tracks, detections = self.tracker.detect_and_track(frame)
            
            # Update analytics
            with self.performance_monitor.timer('analytics'):
                self.analytics['metrics'].update(tracks, detections, frame_time)
            
            # Visualize
            with self.performance_monitor.timer('visualization'):
                viz_kwargs = {
                    'class_names': self.tracker.names,
                    'show_trails': self.config.get('visualization.show_trails', True),
                    'show_velocity': self.config.get('visualization.show_velocity', False),
                    'show_confidence': self.config.get('visualization.show_confidence', True),
                    'roi_definitions': self.config.get('roi.definitions'),
                    'additional_stats': {
                        'Frame': f"{self.frame_count}/{video_info['frame_count']}",
                        'Elapsed': format_time(time.time() - self.start_time)
                    }
                }
                
                frame = self.visualizer.draw(frame, tracks, detections, **viz_kwargs)
            
            # Save frame
            if video_writer:
                with self.performance_monitor.timer('video_write'):
                    video_writer.write_frame(frame)
            
            # Display frame
            if display:
                with self.performance_monitor.timer('display'):
                    cv2.imshow('YOLOv8-DeepSORT Tracking', frame)
                    key = cv2.waitKey(1) & 0xFF
                    
                    if key == ord('q'):
                        break
                    elif key == ord('p'):
                        self.performance_monitor.print_summary()
                    elif key == ord('s'):
                        screenshot_path = f"screenshot_{int(time.time())}.jpg"
                        cv2.imwrite(screenshot_path, frame)
                        self.logger.info(f"Screenshot saved: {screenshot_path}")
                    elif key == ord('m'):
                        # Cycle visualization modes
                        modes = self.visualizer.get_available_modes()
                        current_idx = modes.index(self.visualizer.current_mode)
                        next_mode = modes[(current_idx + 1) % len(modes)]
                        self.visualizer.set_mode(next_mode)
                        self.logger.info(f"Switched to visualization mode: {next_mode}")
            
            # Progress logging
            if self.frame_count % 100 == 0:
                elapsed = time.time() - self.start_time
                fps = self.frame_count / elapsed
                progress = (self.frame_count / video_info['frame_count']) * 100
                self.logger.info(f"Progress: {progress:.1f}% - FPS: {fps:.1f} - Frame: {self.frame_count}")
    
    def _cleanup(self, cap, video_writer):
        """Cleanup resources"""
        self.is_running = False
        
        if cap:
            cap.release()
        
        if video_writer:
            video_writer.release()
        
        cv2.destroyAllWindows()
        
        # Print final performance summary
        total_time = time.time() - self.start_time if self.start_time else 0
        avg_fps = self.frame_count / total_time if total_time > 0 else 0
        
        self.logger.info(f"Processed {self.frame_count} frames in {format_time(total_time)}")
        self.logger.info(f"Average FPS: {avg_fps:.2f}")
        
        self.performance_monitor.print_summary()
    
    def _generate_reports(self, source):
        """Generate analysis reports"""
        if not self.exporter:
            return
        
        tracks_history = self.analytics['metrics'].tracks_history
        
        if not tracks_history:
            self.logger.warning("No tracking data available for report generation")
            return
        
        self.logger.info("Generating analysis reports...")
        
        try:
            # Export data in multiple formats
            export_formats = self.config.get('export.formats', ['json', 'csv'])
            exported_files = self.exporter.export_all(tracks_history, export_formats)
            
            for format_name, file_path in exported_files.items():
                self.logger.info(f"Exported {format_name}: {file_path}")
            
            # Generate comprehensive report
            output_dir = Path(self.exporter.base_path).parent / "reports"
            roi_definitions = self.config.get('roi.definitions')
            
            self.analytics['reporter'].generate_comprehensive_report(
                tracks_history,
                output_dir=output_dir,
                video_info=source,
                roi_definitions=roi_definitions
            )
            
        except Exception as e:
            self.logger.error(f"Error generating reports: {e}")
    
    def run_batch(self, sources, output_dir):
        """
        Run batch processing on multiple sources
        
        Args:
            sources: List of video sources
            output_dir: Output directory for results
        """
        self.logger.info(f"Starting batch processing of {len(sources)} sources")
        
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        batch_tracker = BatchTracker(self.config.config['tracker'])
        
        for i, source in enumerate(sources):
            self.logger.info(f"Processing source {i+1}/{len(sources)}: {source}")
            
            source_id = f"source_{i:03d}"
            batch_tracker.add_source(source_id, source)
            
            # Process this source
            output_file = output_path / f"{source_id}_tracked.mp4"
            self.run(source, output_file, display=False, save_video=True)
        
        # Generate batch statistics
        batch_stats = batch_tracker.get_statistics()
        
        with open(output_path / "batch_statistics.json", 'w') as f:
            json.dump(batch_stats, f, indent=2)
        
        self.logger.info("Batch processing completed")


def create_argument_parser():
    """Create command line argument parser"""
    parser = argparse.ArgumentParser(
        description='YOLOv8-DeepSORT Object Tracking System',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Track webcam
  python main.py --source 0
  
  # Track video file with output
  python main.py --source video.mp4 --output tracked_video.mp4 --save-video
  
  # High accuracy mode
  python main.py --source video.mp4 --weights yolov8x.pt --img-size 1280 --conf-thres 0.3
  
  # Batch processing
  python main.py --batch video1.mp4 video2.mp4 --output-dir results/
        """
    )
    
    # Source options
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument('--source', type=str,
                             help='Video source (file path or camera index)')
    source_group.add_argument('--batch', nargs='+',
                             help='Batch processing: multiple video sources')
    
    # Model options
    model_group = parser.add_argument_group('Model Options')
    model_group.add_argument('--weights', type=str, default='yolov8n.pt',
                            help='YOLOv8 model weights (default: yolov8n.pt)')
    model_group.add_argument('--device', type=str, default='',
                            help='Device (cpu, 0, 1, ..., auto)')
    model_group.add_argument('--img-size', type=int, default=640,
                            help='Inference image size (default: 640)')
    model_group.add_argument('--conf-thres', type=float, default=0.4,
                            help='Confidence threshold (default: 0.4)')
    model_group.add_argument('--iou-thres', type=float, default=0.5,
                            help='IoU threshold for NMS (default: 0.5)')
    
    # Output options
    output_group = parser.add_argument_group('Output Options')
    output_group.add_argument('--output', type=str,
                             help='Output video path')
    output_group.add_argument('--output-dir', type=str, default='output',
                             help='Output directory for batch processing')
    output_group.add_argument('--save-video', action='store_true',
                             help='Save output video')
    output_group.add_argument('--generate-reports', action='store_true',
                             help='Generate analysis reports')
    
    # Visualization options
    viz_group = parser.add_argument_group('Visualization Options')
    viz_group.add_argument('--no-display', action='store_true',
                          help='Disable video display')
    viz_group.add_argument('--show-trails', action='store_true', default=True,
                          help='Show object trails')
    viz_group.add_argument('--show-velocity', action='store_true',
                          help='Show velocity vectors')
    viz_group.add_argument('--show-confidence', action='store_true', default=True,
                          help='Show confidence scores')
    viz_group.add_argument('--viz-mode', type=str, default='standard',
                          choices=['standard', 'minimal', 'detailed', 'heatmap', 'trails_only'],
                          help='Visualization mode')
    
    # Configuration options
    config_group = parser.add_argument_group('Configuration Options')
    config_group.add_argument('--config', type=str,
                             help='Configuration file path')
    config_group.add_argument('--save-config', type=str,
                             help='Save current configuration to file')
    
    # System options
    system_group = parser.add_argument_group('System Options')
    system_group.add_argument('--verbose', '-v', action='store_true',
                             help='Verbose logging')
    system_group.add_argument('--log-file', type=str,
                             help='Log file path')
    system_group.add_argument('--system-info', action='store_true',
                             help='Print system information and exit')
    
    return parser


def main():
    """Main function"""
    parser = create_argument_parser()
    args = parser.parse_args()
    
    # Print system info and exit if requested
    if args.system_info:
        print_system_info()
        return
    
    # Initialize application
    app = TrackingApplication(args.config)
    
    # Setup logging level
    if args.verbose:
        app.logger.logger.setLevel(logging.DEBUG)
    
    # Setup application
    try:
        app.setup(args)
    except Exception as e:
        app.logger.error(f"Setup failed: {e}")
        return 1
    
    # Save configuration if requested
    if args.save_config:
        app.config.save_config(args.save_config)
        app.logger.info(f"Configuration saved to: {args.save_config}")
    
    # Run tracking
    try:
        if args.batch:
            # Batch processing
            app.run_batch(args.batch, args.output_dir)
        else:
            # Single source processing
            success = app.run(
                source=args.source,
                output_path=args.output,
                display=not args.no_display,
                save_video=args.save_video
            )
            
            if not success:
                app.logger.error("Tracking failed")
                return 1
                
    except KeyboardInterrupt:
        app.logger.info("Application interrupted by user")
    except Exception as e:
        app.logger.error(f"Application error: {e}")
        return 1
    
    app.logger.info("Application finished successfully")
    return 0


if __name__ == '__main__':
    # Import required modules
    import cv2
    import json
    import logging
    
    sys.exit(main())
        