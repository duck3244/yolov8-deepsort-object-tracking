"""
Core tracking module for YOLOv8-DeepSORT Object Tracking
Contains the main ObjectTracker class and core tracking functionality
"""

import cv2
import torch
import numpy as np
from ultralytics import YOLO

# DeepSORT imports
from deep_sort_pytorch.deep_sort import DeepSort
from deep_sort_pytorch.utils.parser import get_config


class ObjectTracker:
    """
    Main object tracker class combining YOLOv8 detection with DeepSORT tracking
    """
    
    def __init__(self, weights='yolov8n.pt', device='cpu', img_size=640, 
                 conf_thres=0.4, iou_thres=0.5, 
                 deepsort_config='deep_sort_pytorch/configs/deep_sort.yaml'):
        """
        Initialize the object tracker
        
        Args:
            weights (str): Path to YOLOv8 model weights
            device (str): Device to run on ('cpu', '0', '1', etc.)
            img_size (int): Input image size for inference
            conf_thres (float): Confidence threshold for detections
            iou_thres (float): IoU threshold for NMS
            deepsort_config (str): Path to DeepSORT configuration file
        """
        
        # Initialize YOLOv8
        self.model = YOLO(weights)
        self.device = device
        self.img_size = img_size
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres
        
        # Initialize DeepSORT
        cfg = get_config()
        cfg.merge_from_file(deepsort_config)
        
        self.deepsort = DeepSort(
            cfg.DEEPSORT.REID_CKPT,
            max_dist=cfg.DEEPSORT.MAX_DIST,
            min_confidence=cfg.DEEPSORT.MIN_CONFIDENCE,
            max_iou_distance=cfg.DEEPSORT.MAX_IOU_DISTANCE,
            max_age=cfg.DEEPSORT.MAX_AGE,
            n_init=cfg.DEEPSORT.N_INIT,
            nn_budget=cfg.DEEPSORT.NN_BUDGET,
            use_cuda=True if device != 'cpu' else False
        )
        
        # Class names (COCO dataset)
        self.names = self.model.names
        
        # Colors for bounding boxes
        self.colors = self._generate_colors(len(self.names))
        
        # Tracking statistics
        self.frame_count = 0
        self.total_detections = 0
        self.total_tracks = set()
    
    def _generate_colors(self, num_colors):
        """Generate distinct colors for different classes"""
        colors = []
        for i in range(num_colors):
            hue = i * 137.508  # Golden angle approximation
            color = self._hsv_to_rgb(hue % 360, 70, 90)
            colors.append(color)
        return np.array(colors, dtype=np.uint8)
    
    def _hsv_to_rgb(self, h, s, v):
        """Convert HSV to RGB color space"""
        h = h / 360.0
        s = s / 100.0
        v = v / 100.0
        
        i = int(h * 6.0)
        f = (h * 6.0) - i
        p = v * (1.0 - s)
        q = v * (1.0 - s * f)
        t = v * (1.0 - s * (1.0 - f))
        
        i = i % 6
        if i == 0:
            r, g, b = v, t, p
        elif i == 1:
            r, g, b = q, v, p
        elif i == 2:
            r, g, b = p, v, t
        elif i == 3:
            r, g, b = p, q, v
        elif i == 4:
            r, g, b = t, p, v
        elif i == 5:
            r, g, b = v, p, q
        
        return (int(r * 255), int(g * 255), int(b * 255))
    
    def detect(self, frame):
        """
        Run YOLOv8 detection on a frame
        
        Args:
            frame: Input frame (numpy array)
            
        Returns:
            detections: List of detections [x1, y1, x2, y2, conf, class_id]
        """
        # Run YOLOv8 inference
        results = self.model(frame, conf=self.conf_thres, iou=self.iou_thres, imgsz=self.img_size)
        
        # Extract detections
        detections = []
        if results[0].boxes is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()  # x1, y1, x2, y2
            confidences = results[0].boxes.conf.cpu().numpy()
            class_ids = results[0].boxes.cls.cpu().numpy().astype(int)
            
            for box, conf, cls_id in zip(boxes, confidences, class_ids):
                x1, y1, x2, y2 = box
                detections.append([x1, y1, x2, y2, conf, cls_id])
                
            self.total_detections += len(detections)
        
        return np.array(detections) if detections else np.array([]).reshape(0, 6)
    
    def track(self, detections, frame):
        """
        Update DeepSORT tracker with detections
        
        Args:
            detections: Array of detections [x1, y1, x2, y2, conf, class_id]
            frame: Original frame for feature extraction
            
        Returns:
            tracks: List of active tracks
        """
        if len(detections) == 0:
            self.deepsort.increment_ages()
            return []
        
        # Update DeepSORT tracker
        tracks = self.deepsort.update(detections[:, :4], detections[:, 4], detections[:, 5], frame)
        
        # Update statistics
        for track in tracks:
            self.total_tracks.add(track.track_id)
        
        return tracks
    
    def detect_and_track(self, frame):
        """
        Perform detection and tracking in one step
        
        Args:
            frame: Input frame
            
        Returns:
            tracks: List of active tracks
            detections: Array of detections
        """
        self.frame_count += 1
        
        # Detect objects
        detections = self.detect(frame)
        
        # Track objects
        tracks = self.track(detections, frame)
        
        return tracks, detections
    
    def get_statistics(self):
        """Get tracking statistics"""
        return {
            'frames_processed': self.frame_count,
            'total_detections': self.total_detections,
            'unique_tracks': len(self.total_tracks),
            'avg_detections_per_frame': self.total_detections / max(1, self.frame_count)
        }
    
    def reset_statistics(self):
        """Reset tracking statistics"""
        self.frame_count = 0
        self.total_detections = 0
        self.total_tracks = set()


class TrackingResult:
    """Container for tracking results"""
    
    def __init__(self, tracks, detections, frame_info=None):
        self.tracks = tracks
        self.detections = detections
        self.frame_info = frame_info or {}
        self.timestamp = self.frame_info.get('timestamp', 0)
        self.frame_number = self.frame_info.get('frame_number', 0)
    
    def get_track_count(self):
        """Get number of active tracks"""
        return len([t for t in self.tracks if t.is_confirmed()])
    
    def get_detection_count(self):
        """Get number of detections"""
        return len(self.detections)
    
    def get_tracks_by_class(self, class_id):
        """Get tracks filtered by class ID"""
        return [t for t in self.tracks if hasattr(t, 'class_id') and t.class_id == class_id]
    
    def to_dict(self):
        """Convert result to dictionary format"""
        return {
            'frame_number': self.frame_number,
            'timestamp': self.timestamp,
            'track_count': self.get_track_count(),
            'detection_count': self.get_detection_count(),
            'tracks': [self._track_to_dict(t) for t in self.tracks if t.is_confirmed()],
            'detections': self.detections.tolist() if len(self.detections) > 0 else []
        }
    
    def _track_to_dict(self, track):
        """Convert track to dictionary"""
        bbox = track.to_tlbr()
        return {
            'track_id': track.track_id,
            'bbox': bbox.tolist(),
            'class_id': getattr(track, 'class_id', 0),
            'confidence': getattr(track, 'confidence', 0.0),
            'state': 'confirmed' if track.is_confirmed() else 'tentative'
        }


class MultiClassTracker(ObjectTracker):
    """
    Extended tracker with class-specific configuration
    """
    
    def __init__(self, class_configs=None, **kwargs):
        """
        Initialize multi-class tracker
        
        Args:
            class_configs (dict): Class-specific configurations
                Format: {class_id: {'conf_thres': 0.5, 'max_age': 30, ...}}
        """
        super().__init__(**kwargs)
        self.class_configs = class_configs or {}
        self.class_trackers = {}
        
        # Initialize class-specific trackers if configs provided
        if self.class_configs:
            self._init_class_trackers()
    
    def _init_class_trackers(self):
        """Initialize separate trackers for different classes"""
        for class_id, config in self.class_configs.items():
            # Create separate DeepSORT instance for this class
            cfg = get_config()
            cfg.merge_from_file(self.deepsort_config)
            
            # Override with class-specific settings
            for key, value in config.items():
                if hasattr(cfg.DEEPSORT, key.upper()):
                    setattr(cfg.DEEPSORT, key.upper(), value)
            
            self.class_trackers[class_id] = DeepSort(
                cfg.DEEPSORT.REID_CKPT,
                max_dist=cfg.DEEPSORT.MAX_DIST,
                min_confidence=cfg.DEEPSORT.MIN_CONFIDENCE,
                max_iou_distance=cfg.DEEPSORT.MAX_IOU_DISTANCE,
                max_age=cfg.DEEPSORT.MAX_AGE,
                n_init=cfg.DEEPSORT.N_INIT,
                nn_budget=cfg.DEEPSORT.NN_BUDGET,
                use_cuda=True if self.device != 'cpu' else False
            )
    
    def detect_and_track(self, frame):
        """
        Perform class-specific detection and tracking
        """
        self.frame_count += 1
        
        # Detect objects
        detections = self.detect(frame)
        
        if len(detections) == 0:
            return [], detections
        
        all_tracks = []
        
        if self.class_trackers:
            # Use class-specific trackers
            for class_id, tracker in self.class_trackers.items():
                class_detections = detections[detections[:, 5] == class_id]
                if len(class_detections) > 0:
                    tracks = tracker.update(class_detections[:, :4], 
                                          class_detections[:, 4], 
                                          class_detections[:, 5], 
                                          frame)
                    all_tracks.extend(tracks)
        else:
            # Use single tracker for all classes
            all_tracks = self.track(detections, frame)
        
        return all_tracks, detections


class BatchTracker:
    """
    Batch processing tracker for multiple videos or streams
    """
    
    def __init__(self, tracker_config=None):
        """
        Initialize batch tracker
        
        Args:
            tracker_config (dict): Configuration for individual trackers
        """
        self.tracker_config = tracker_config or {}
        self.trackers = {}
        self.results = {}
    
    def add_source(self, source_id, source_path):
        """Add a video source for tracking"""
        self.trackers[source_id] = ObjectTracker(**self.tracker_config)
        self.results[source_id] = []
    
    def process_frame(self, source_id, frame, frame_info=None):
        """Process a frame from a specific source"""
        if source_id not in self.trackers:
            raise ValueError(f"Source {source_id} not found. Use add_source() first.")
        
        tracks, detections = self.trackers[source_id].detect_and_track(frame)
        result = TrackingResult(tracks, detections, frame_info)
        self.results[source_id].append(result)
        
        return result
    
    def get_results(self, source_id=None):
        """Get tracking results for a source or all sources"""
        if source_id:
            return self.results.get(source_id, [])
        return self.results
    
    def get_statistics(self):
        """Get statistics for all sources"""
        stats = {}
        for source_id, tracker in self.trackers.items():
            stats[source_id] = tracker.get_statistics()
        return stats
