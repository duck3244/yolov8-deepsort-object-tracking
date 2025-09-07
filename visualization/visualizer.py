"""
Visualization module for YOLOv8-DeepSORT Object Tracking
Handles all visual elements including bounding boxes, trails, overlays, and statistics
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from collections import defaultdict, deque
import time
import math


class TrackingVisualizer:
    """
    Main visualization class for object tracking
    """
    
    def __init__(self, max_trail_length=30, colors=None):
        """
        Initialize visualizer
        
        Args:
            max_trail_length (int): Maximum length of object trails
            colors (list): Custom color palette
        """
        self.max_trail_length = max_trail_length
        self.track_trails = defaultdict(lambda: deque(maxlen=max_trail_length))
        self.track_colors = {}
        
        # Color palette
        if colors:
            self.colors = colors
        else:
            self.colors = self._generate_distinct_colors(100)
        
        # Visualization settings
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.font_scale = 0.6
        self.thickness = 2
        self.trail_thickness = 2
        
        # Animation effects
        self.pulse_tracks = {}  # For pulsing new tracks
        self.fade_effects = {}  # For fading old tracks
    
    def _generate_distinct_colors(self, num_colors):
        """Generate visually distinct colors"""
        colors = []
        for i in range(num_colors):
            hue = (i * 137.508) % 360  # Golden angle
            saturation = 0.7 + (i % 3) * 0.1  # Vary saturation
            value = 0.9 + (i % 2) * 0.1  # Vary brightness
            
            color = self._hsv_to_rgb(hue, saturation * 100, value * 100)
            colors.append(color)
        
        return 0
    
    def draw_statistics(self, frame, additional_stats=None):
        """
        Draw statistics overlay on frame
        
        Args:
            frame: Image frame
            additional_stats: Additional statistics dictionary
        """
        x, y = self.position
        
        # Prepare statistics
        stats = {
            'FPS': f"{self.calculate_fps():.1f}",
            'Detections': f"{self.detection_counts[-1] if self.detection_counts else 0}",
            'Active Tracks': f"{self.track_counts[-1] if self.track_counts else 0}",
        }
        
        if additional_stats:
            stats.update(additional_stats)
        
        # Calculate background size
        max_text_width = 0
        for key, value in stats.items():
            text = f"{key}: {value}"
            (text_width, _), _ = cv2.getTextSize(text, self.font, self.font_scale, self.thickness)
            max_text_width = max(max_text_width, text_width)
        
        bg_width = max_text_width + 20
        bg_height = len(stats) * self.line_height + 10
        
        # Draw background
        overlay = frame.copy()
        cv2.rectangle(overlay, (x - 5, y - 5), (x + bg_width, y + bg_height), 
                     (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Draw statistics text
        for i, (key, value) in enumerate(stats.items()):
            text = f"{key}: {value}"
            text_y = y + (i + 1) * self.line_height
            cv2.putText(frame, text, (x, text_y), self.font, 
                       self.font_scale, (0, 255, 0), self.thickness)
        
        return frame


class ROIVisualizer:
    """
    Visualizer for Regions of Interest
    """
    
    def __init__(self, roi_definitions=None):
        """
        Initialize ROI visualizer
        
        Args:
            roi_definitions: Dictionary of ROI definitions
                Format: {roi_name: [(x1,y1), (x2,y2), ...]}
        """
        self.roi_definitions = roi_definitions or {}
        self.roi_colors = {}
        self.roi_stats = defaultdict(lambda: {'current_count': 0, 'total_entries': 0})
        
        # Generate colors for ROIs
        self._generate_roi_colors()
    
    def _generate_roi_colors(self):
        """Generate distinct colors for each ROI"""
        colors = [
            (0, 255, 0),    # Green
            (255, 0, 0),    # Blue
            (0, 0, 255),    # Red
            (255, 255, 0),  # Cyan
            (255, 0, 255),  # Magenta
            (0, 255, 255),  # Yellow
            (128, 0, 128),  # Purple
            (255, 165, 0),  # Orange
        ]
        
        for i, roi_name in enumerate(self.roi_definitions.keys()):
            self.roi_colors[roi_name] = colors[i % len(colors)]
    
    def draw_roi(self, frame, roi_name, filled=False, alpha=0.3):
        """
        Draw a single ROI
        
        Args:
            frame: Image frame
            roi_name: Name of the ROI
            filled: Whether to fill the ROI
            alpha: Transparency for filled ROI
        """
        if roi_name not in self.roi_definitions:
            return frame
        
        points = self.roi_definitions[roi_name]
        color = self.roi_colors[roi_name]
        
        # Convert points to numpy array
        roi_points = np.array(points, dtype=np.int32)
        
        if filled:
            # Create filled ROI with transparency
            overlay = frame.copy()
            cv2.fillPoly(overlay, [roi_points], color)
            cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
        
        # Draw ROI outline
        cv2.polylines(frame, [roi_points], True, color, 2)
        
        # Draw ROI label
        label_pos = (int(points[0][0]), int(points[0][1]) - 10)
        cv2.putText(frame, roi_name, label_pos, cv2.FONT_HERSHEY_SIMPLEX, 
                   0.7, color, 2)
        
        return frame
    
    def draw_all_rois(self, frame, show_stats=True, filled=True):
        """
        Draw all ROIs on frame
        
        Args:
            frame: Image frame
            show_stats: Whether to show ROI statistics
            filled: Whether to fill ROIs
        """
        for roi_name in self.roi_definitions:
            frame = self.draw_roi(frame, roi_name, filled=filled)
            
            if show_stats:
                # Add statistics text
                stats_text = f"Count: {self.roi_stats[roi_name]['current_count']}"
                points = self.roi_definitions[roi_name]
                stats_pos = (int(points[0][0]), int(points[0][1]) + 20)
                color = self.roi_colors[roi_name]
                
                cv2.putText(frame, stats_text, stats_pos, cv2.FONT_HERSHEY_SIMPLEX,
                           0.5, color, 1)
        
        return frame
    
    def update_roi_stats(self, roi_name, current_count):
        """Update ROI statistics"""
        if roi_name in self.roi_stats:
            self.roi_stats[roi_name]['current_count'] = current_count
    
    def point_in_roi(self, point, roi_name):
        """Check if point is inside ROI"""
        if roi_name not in self.roi_definitions:
            return False
        
        points = self.roi_definitions[roi_name]
        roi_points = np.array(points, dtype=np.int32)
        
        return cv2.pointPolygonTest(roi_points, point, False) >= 0


class AdvancedVisualizer:
    """
    Advanced visualizer with multiple visualization modes
    """
    
    def __init__(self):
        self.visualizer = TrackingVisualizer()
        self.stats_overlay = StatisticsOverlay()
        self.roi_visualizer = ROIVisualizer()
        
        # Visualization modes
        self.modes = {
            'standard': self._draw_standard,
            'minimal': self._draw_minimal,
            'detailed': self._draw_detailed,
            'heatmap': self._draw_heatmap,
            'trails_only': self._draw_trails_only
        }
        
        self.current_mode = 'standard'
        self.detection_history = deque(maxlen=1000)
    
    def set_mode(self, mode):
        """Set visualization mode"""
        if mode in self.modes:
            self.current_mode = mode
        else:
            raise ValueError(f"Unknown mode: {mode}. Available modes: {list(self.modes.keys())}")
    
    def draw(self, frame, tracks, detections, **kwargs):
        """
        Draw visualization based on current mode
        
        Args:
            frame: Image frame
            tracks: List of tracks
            detections: Array of detections
            **kwargs: Additional arguments for specific modes
        """
        # Update detection history
        for detection in detections:
            if len(detection) >= 4:
                center_x = (detection[0] + detection[2]) / 2
                center_y = (detection[1] + detection[3]) / 2
                self.detection_history.append((center_x, center_y))
        
        # Apply current visualization mode
        return self.modes[self.current_mode](frame, tracks, detections, **kwargs)
    
    def _draw_standard(self, frame, tracks, detections, **kwargs):
        """Standard visualization mode"""
        frame = self.visualizer.draw_tracks(
            frame, tracks, 
            class_names=kwargs.get('class_names'),
            show_trails=kwargs.get('show_trails', True),
            show_velocity=kwargs.get('show_velocity', False),
            show_confidence=kwargs.get('show_confidence', True)
        )
        
        # Add statistics overlay
        self.stats_overlay.update(time.time(), len(detections), len(tracks))
        frame = self.stats_overlay.draw_statistics(frame, kwargs.get('additional_stats'))
        
        return frame
    
    def _draw_minimal(self, frame, tracks, detections, **kwargs):
        """Minimal visualization mode - only bounding boxes"""
        for track in tracks:
            if track.is_confirmed():
                bbox = track.to_tlbr()
                color = self.visualizer.get_track_color(track.track_id)
                cv2.rectangle(frame, (int(bbox[0]), int(bbox[1])), 
                             (int(bbox[2]), int(bbox[3])), color, 2)
        
        return frame
    
    def _draw_detailed(self, frame, tracks, detections, **kwargs):
        """Detailed visualization mode with all features"""
        frame = self.visualizer.draw_tracks(
            frame, tracks,
            class_names=kwargs.get('class_names'),
            show_trails=True,
            show_velocity=True,
            show_confidence=True,
            animated=True
        )
        
        # Add ROI visualization if available
        if kwargs.get('roi_definitions'):
            self.roi_visualizer.roi_definitions = kwargs['roi_definitions']
            frame = self.roi_visualizer.draw_all_rois(frame, show_stats=True)
        
        # Add detailed statistics
        detailed_stats = {
            'Total Detections': str(len(detections)),
            'Confirmed Tracks': str(len([t for t in tracks if t.is_confirmed()])),
            'Mode': self.current_mode.upper()
        }
        
        self.stats_overlay.update(time.time(), len(detections), len(tracks))
        frame = self.stats_overlay.draw_statistics(frame, detailed_stats)
        
        return frame
    
    def _draw_heatmap(self, frame, tracks, detections, **kwargs):
        """Heatmap visualization mode"""
        # Create detection heatmap
        heatmap = self.visualizer.create_detection_heatmap(
            frame.shape, list(self.detection_history), alpha=0.6)
        
        # Blend heatmap with original frame
        frame = cv2.addWeighted(frame, 0.7, heatmap, 0.3, 0)
        
        # Draw simplified tracks
        for track in tracks:
            if track.is_confirmed():
                bbox = track.to_tlbr()
                center = (int((bbox[0] + bbox[2]) / 2), int((bbox[1] + bbox[3]) / 2))
                color = self.visualizer.get_track_color(track.track_id)
                cv2.circle(frame, center, 8, color, -1)
                cv2.putText(frame, str(track.track_id), 
                           (center[0] + 10, center[1]), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        return frame
    
    def _draw_trails_only(self, frame, tracks, detections, **kwargs):
        """Trail-only visualization mode"""
        # Create dark background
        trail_frame = np.zeros_like(frame)
        
        # Draw only trails
        for track in tracks:
            if track.is_confirmed():
                bbox = track.to_tlbr()
                center = (int((bbox[0] + bbox[2]) / 2), int((bbox[1] + bbox[3]) / 2))
                self.visualizer.draw_trail(trail_frame, track.track_id, center, fade_effect=True)
        
        # Blend with original frame
        frame = cv2.addWeighted(frame, 0.3, trail_frame, 0.7, 0)
        
        return frame
    
    def save_trajectory_plot(self, tracks_history, save_path):
        """Save trajectory plot to file"""
        self.visualizer.create_trajectory_plot(tracks_history, save_path)
    
    def get_available_modes(self):
        """Get list of available visualization modes"""
        return list(self.modes.keys())


class VideoWriter:
    """
    Enhanced video writer with visualization options
    """
    
    def __init__(self, output_path, fps, frame_size, codec='mp4v'):
        """
        Initialize video writer
        
        Args:
            output_path: Output video file path
            fps: Frames per second
            frame_size: Frame size (width, height)
            codec: Video codec
        """
        self.output_path = output_path
        self.fps = fps
        self.frame_size = frame_size
        
        fourcc = cv2.VideoWriter_fourcc(*codec)
        self.writer = cv2.VideoWriter(output_path, fourcc, fps, frame_size)
        
        self.frame_count = 0
        self.start_time = time.time()
    
    def write_frame(self, frame):
        """Write frame to video"""
        if frame.shape[:2][::-1] != self.frame_size:
            frame = cv2.resize(frame, self.frame_size)
        
        self.writer.write(frame)
        self.frame_count += 1
    
    def release(self):
        """Release video writer and print statistics"""
        self.writer.release()
        
        total_time = time.time() - self.start_time
        print(f"Video saved: {self.output_path}")
        print(f"Frames written: {self.frame_count}")
        print(f"Duration: {total_time:.2f}s")
        print(f"Average FPS: {self.frame_count / total_time:.2f}")
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release() colors
    
    def _hsv_to_rgb(self, h, s, v):
        """Convert HSV to RGB"""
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
    
    def get_track_color(self, track_id):
        """Get consistent color for a track"""
        if track_id not in self.track_colors:
            self.track_colors[track_id] = self.colors[track_id % len(self.colors)]
        return self.track_colors[track_id]
    
    def draw_bounding_box(self, frame, bbox, track_id, class_name="", confidence=None, 
                         animated=False):
        """
        Draw bounding box with label
        
        Args:
            frame: Image frame
            bbox: Bounding box [x1, y1, x2, y2]
            track_id: Track ID
            class_name: Object class name
            confidence: Detection confidence
            animated: Whether to apply animation effects
        """
        x1, y1, x2, y2 = map(int, bbox)
        color = self.get_track_color(track_id)
        
        # Animation effects
        if animated and track_id in self.pulse_tracks:
            pulse_factor = abs(math.sin(time.time() * 4)) * 0.3 + 0.7
            color = tuple(int(c * pulse_factor) for c in color)
        
        # Draw bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, self.thickness)
        
        # Prepare label
        label_parts = []
        if class_name:
            label_parts.append(class_name)
        label_parts.append(f"ID:{track_id}")
        if confidence is not None:
            label_parts.append(f"{confidence:.2f}")
        
        label = " ".join(label_parts)
        
        # Calculate label size and position
        (label_width, label_height), baseline = cv2.getTextSize(
            label, self.font, self.font_scale, self.thickness)
        
        label_y = y1 - 10 if y1 - 10 > label_height else y1 + label_height + 10
        
        # Draw label background
        cv2.rectangle(frame, (x1, label_y - label_height - 5),
                     (x1 + label_width, label_y + 5), color, -1)
        
        # Draw label text
        cv2.putText(frame, label, (x1, label_y), self.font, 
                   self.font_scale, (255, 255, 255), self.thickness)
        
        return frame
    
    def draw_trail(self, frame, track_id, center_point, fade_effect=True):
        """
        Draw object trail
        
        Args:
            frame: Image frame
            track_id: Track ID
            center_point: Current center point (x, y)
            fade_effect: Whether to apply fading effect
        """
        # Add current point to trail
        self.track_trails[track_id].append(center_point)
        
        if len(self.track_trails[track_id]) < 2:
            return frame
        
        color = self.get_track_color(track_id)
        trail_points = list(self.track_trails[track_id])
        
        # Draw trail segments
        for i in range(1, len(trail_points)):
            if fade_effect:
                alpha = i / len(trail_points)  # Fade older points
                trail_color = tuple(int(c * alpha) for c in color)
            else:
                trail_color = color
            
            cv2.line(frame, trail_points[i-1], trail_points[i], 
                    trail_color, self.trail_thickness)
        
        return frame
    
    def draw_velocity_vector(self, frame, track_id, current_pos, velocity_scale=5):
        """
        Draw velocity vector
        
        Args:
            frame: Image frame
            track_id: Track ID
            current_pos: Current position (x, y)
            velocity_scale: Scale factor for velocity vector
        """
        trail = self.track_trails[track_id]
        if len(trail) < 2:
            return frame
        
        # Calculate velocity
        prev_pos = trail[-2]
        velocity = (current_pos[0] - prev_pos[0], current_pos[1] - prev_pos[1])
        
        # Scale velocity vector
        end_point = (int(current_pos[0] + velocity[0] * velocity_scale),
                    int(current_pos[1] + velocity[1] * velocity_scale))
        
        color = self.get_track_color(track_id)
        
        # Draw velocity arrow
        cv2.arrowedLine(frame, current_pos, end_point, color, 2, tipLength=0.3)
        
        # Draw velocity magnitude
        magnitude = math.sqrt(velocity[0]**2 + velocity[1]**2)
        cv2.putText(frame, f"v:{magnitude:.1f}", 
                   (current_pos[0] + 10, current_pos[1] - 10),
                   self.font, 0.4, color, 1)
        
        return frame
    
    def draw_tracks(self, frame, tracks, class_names=None, show_trails=True, 
                   show_velocity=False, show_confidence=True, animated=False):
        """
        Draw all tracks with various visual elements
        
        Args:
            frame: Image frame
            tracks: List of track objects
            class_names: Dictionary of class names
            show_trails: Whether to show trails
            show_velocity: Whether to show velocity vectors
            show_confidence: Whether to show confidence scores
            animated: Whether to apply animation effects
        """
        if class_names is None:
            class_names = {}
        
        for track in tracks:
            if not track.is_confirmed() or track.time_since_update > 1:
                continue
            
            bbox = track.to_tlbr()
            track_id = track.track_id
            
            # Get class information
            class_id = getattr(track, 'class_id', 0)
            class_name = class_names.get(class_id, f"Class_{class_id}")
            confidence = getattr(track, 'confidence', None) if show_confidence else None
            
            # Calculate center point
            center = (int((bbox[0] + bbox[2]) / 2), int((bbox[1] + bbox[3]) / 2))
            
            # Draw trail
            if show_trails:
                frame = self.draw_trail(frame, track_id, center)
            
            # Draw velocity vector
            if show_velocity:
                frame = self.draw_velocity_vector(frame, track_id, center)
            
            # Draw bounding box
            frame = self.draw_bounding_box(frame, bbox, track_id, class_name, 
                                         confidence, animated)
        
        return frame
    
    def add_info_overlay(self, frame, info_dict, position=(10, 30)):
        """
        Add information overlay to frame
        
        Args:
            frame: Image frame
            info_dict: Dictionary of information to display
            position: Starting position (x, y)
        """
        x, y = position
        line_height = 25
        
        # Create semi-transparent background
        overlay = frame.copy()
        max_width = max(len(str(v)) for v in info_dict.values()) * 12 + 150
        height = len(info_dict) * line_height + 20
        
        cv2.rectangle(overlay, (x - 10, y - 20), (x + max_width, y + height), 
                     (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Add text information
        for i, (key, value) in enumerate(info_dict.items()):
            text = f"{key}: {value}"
            y_pos = y + i * line_height
            cv2.putText(frame, text, (x, y_pos), self.font, 
                       self.font_scale, (0, 255, 0), self.thickness)
        
        return frame
    
    def create_detection_heatmap(self, frame_shape, detection_history, alpha=0.6):
        """
        Create heatmap of detection frequencies
        
        Args:
            frame_shape: Shape of the frame (height, width, channels)
            detection_history: List of detection centers
            alpha: Transparency of heatmap
        """
        heatmap = np.zeros(frame_shape[:2], dtype=np.float32)
        
        # Create detection density map
        for center in detection_history:
            x, y = int(center[0]), int(center[1])
            if 0 <= x < frame_shape[1] and 0 <= y < frame_shape[0]:
                cv2.circle(heatmap, (x, y), 20, 1.0, -1)
        
        # Normalize and apply colormap
        if heatmap.max() > 0:
            heatmap = heatmap / heatmap.max()
        
        # Apply Gaussian blur for smoothing
        heatmap = cv2.GaussianBlur(heatmap, (41, 41), 0)
        
        # Convert to color
        heatmap_colored = cv2.applyColorMap((heatmap * 255).astype(np.uint8), 
                                           cv2.COLORMAP_JET)
        
        return heatmap_colored
    
    def create_trajectory_plot(self, tracks_history, save_path=None):
        """
        Create matplotlib plot of object trajectories
        
        Args:
            tracks_history: Dictionary of track histories
            save_path: Path to save the plot
        """
        fig, ax = plt.subplots(figsize=(12, 8))
        
        for track_id, track_data in tracks_history.items():
            if len(track_data) < 2:
                continue
            
            # Extract trajectory points
            x_coords = []
            y_coords = []
            
            for frame_data in track_data:
                bbox = frame_data['bbox']
                center_x = (bbox[0] + bbox[2]) / 2
                center_y = (bbox[1] + bbox[3]) / 2
                x_coords.append(center_x)
                y_coords.append(center_y)
            
            # Plot trajectory
            color = np.array(self.get_track_color(track_id)) / 255.0
            ax.plot(x_coords, y_coords, color=color, linewidth=2, 
                   label=f'Track {track_id}', alpha=0.7)
            
            # Mark start and end points
            ax.scatter(x_coords[0], y_coords[0], color=color, 
                      s=100, marker='o', edgecolor='black', linewidth=2)
            ax.scatter(x_coords[-1], y_coords[-1], color=color, 
                      s=100, marker='s', edgecolor='black', linewidth=2)
        
        ax.set_xlabel('X Coordinate')
        ax.set_ylabel('Y Coordinate')
        ax.set_title('Object Trajectories')
        ax.invert_yaxis()  # Invert Y axis to match image coordinates
        ax.grid(True, alpha=0.3)
        
        # Add legend if not too many tracks
        if len(tracks_history) <= 10:
            ax.legend()
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
        else:
            plt.show()
    
    def reset_track_history(self, track_id=None):
        """Reset trail history for specific track or all tracks"""
        if track_id is not None:
            if track_id in self.track_trails:
                self.track_trails[track_id].clear()
        else:
            self.track_trails.clear()
    
    def enable_track_animation(self, track_id):
        """Enable animation effects for a track"""
        self.pulse_tracks[track_id] = time.time()
    
    def disable_track_animation(self, track_id):
        """Disable animation effects for a track"""
        if track_id in self.pulse_tracks:
            del self.pulse_tracks[track_id]


class StatisticsOverlay:
    """
    Overlay for displaying tracking statistics
    """
    
    def __init__(self, position=(10, 10), font_scale=0.6):
        self.position = position
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.font_scale = font_scale
        self.thickness = 2
        self.line_height = 25
        
        # Statistics tracking
        self.frame_times = deque(maxlen=30)  # For FPS calculation
        self.detection_counts = deque(maxlen=100)
        self.track_counts = deque(maxlen=100)
    
    def update(self, frame_time, detection_count, track_count):
        """Update statistics"""
        self.frame_times.append(frame_time)
        self.detection_counts.append(detection_count)
        self.track_counts.append(track_count)
    
    def calculate_fps(self):
        """Calculate current FPS"""
        if len(self.frame_times) < 2:
            return 0
        
        time_diff = self.frame_times[-1] - self.frame_times[0]
        if time_diff > 0:
            return (len(self.frame_times) - 1) / time_diff
        return 