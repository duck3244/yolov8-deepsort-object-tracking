"""
Analytics module for YOLOv8-DeepSORT Object Tracking
Provides comprehensive analysis tools for tracking data including metrics,
statistics, behavior analysis, and reporting capabilities
"""

import numpy as np
import pandas as pd
import json
import csv
import time
from collections import defaultdict, Counter
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


class TrackingMetrics:
    """
    Comprehensive tracking metrics calculator
    """
    
    def __init__(self):
        self.tracks_history = defaultdict(list)
        self.detection_history = []
        self.frame_times = []
        self.performance_stats = defaultdict(list)
        
        # Metrics storage
        self.metrics = {
            'detection_counts': defaultdict(int),
            'track_lengths': defaultdict(int),
            'track_durations': defaultdict(float),
            'class_distributions': defaultdict(int),
            'spatial_distributions': defaultdict(list),
            'temporal_patterns': defaultdict(list)
        }
        
        self.start_time = time.time()
        self.frame_count = 0
    
    def update(self, tracks, detections, frame_time=None):
        """
        Update metrics with current frame data
        
        Args:
            tracks: List of active tracks
            detections: Array of detections
            frame_time: Current frame timestamp
        """
        if frame_time is None:
            frame_time = time.time()
        
        self.frame_count += 1
        self.frame_times.append(frame_time)
        
        # Process detections
        self._process_detections(detections, frame_time)
        
        # Process tracks
        self._process_tracks(tracks, frame_time)
        
        # Performance metrics
        self.performance_stats['frame_processing_time'].append(time.time() - frame_time)
    
    def _process_detections(self, detections, frame_time):
        """Process detection data"""
        detection_data = {
            'frame_time': frame_time,
            'frame_number': self.frame_count,
            'count': len(detections),
            'detections': []
        }
        
        for detection in detections:
            if len(detection) >= 6:
                x1, y1, x2, y2, conf, class_id = detection[:6]
                
                # Calculate center and area
                center_x = (x1 + x2) / 2
                center_y = (y1 + y2) / 2
                area = (x2 - x1) * (y2 - y1)
                
                det_info = {
                    'bbox': [x1, y1, x2, y2],
                    'center': [center_x, center_y],
                    'area': area,
                    'confidence': conf,
                    'class_id': int(class_id)
                }
                
                detection_data['detections'].append(det_info)
                
                # Update metrics
                self.metrics['detection_counts'][int(class_id)] += 1
                self.metrics['class_distributions'][int(class_id)] += 1
                self.metrics['spatial_distributions'][int(class_id)].append([center_x, center_y])
        
        self.detection_history.append(detection_data)
    
    def _process_tracks(self, tracks, frame_time):
        """Process track data"""
        for track in tracks:
            if not track.is_confirmed():
                continue
            
            track_id = track.track_id
            bbox = track.to_tlbr()
            
            # Calculate track information
            center_x = (bbox[0] + bbox[2]) / 2
            center_y = (bbox[1] + bbox[3]) / 2
            area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
            
            track_data = {
                'frame_time': frame_time,
                'frame_number': self.frame_count,
                'bbox': bbox.tolist(),
                'center': [center_x, center_y],
                'area': area,
                'confidence': getattr(track, 'confidence', 0.0),
                'class_id': getattr(track, 'class_id', 0),
                'state': 'confirmed' if track.is_confirmed() else 'tentative'
            }
            
            self.tracks_history[track_id].append(track_data)
            
            # Update track metrics
            self.metrics['track_lengths'][track_id] += 1
            
            # Calculate duration if track has history
            if len(self.tracks_history[track_id]) > 1:
                start_time = self.tracks_history[track_id][0]['frame_time']
                duration = frame_time - start_time
                self.metrics['track_durations'][track_id] = duration
    
    def calculate_summary_statistics(self):
        """Calculate comprehensive summary statistics"""
        stats = {
            'overview': self._calculate_overview_stats(),
            'detection_stats': self._calculate_detection_stats(),
            'tracking_stats': self._calculate_tracking_stats(),
            'performance_stats': self._calculate_performance_stats(),
            'spatial_stats': self._calculate_spatial_stats(),
            'temporal_stats': self._calculate_temporal_stats()
        }
        
        return stats
    
    def _calculate_overview_stats(self):
        """Calculate overview statistics"""
        total_time = self.frame_times[-1] - self.frame_times[0] if len(self.frame_times) > 1 else 0
        
        return {
            'total_frames': self.frame_count,
            'total_duration': total_time,
            'total_tracks': len(self.tracks_history),
            'total_detections': sum(self.metrics['detection_counts'].values()),
            'average_fps': self.frame_count / total_time if total_time > 0 else 0,
            'unique_classes': len(self.metrics['class_distributions'])
        }
    
    def _calculate_detection_stats(self):
        """Calculate detection statistics"""
        if not self.detection_history:
            return {}
        
        detection_counts = [d['count'] for d in self.detection_history]
        
        return {
            'avg_detections_per_frame': np.mean(detection_counts),
            'max_detections_per_frame': np.max(detection_counts),
            'min_detections_per_frame': np.min(detection_counts),
            'std_detections_per_frame': np.std(detection_counts),
            'detection_distribution': dict(self.metrics['detection_counts']),
            'class_distribution': dict(self.metrics['class_distributions'])
        }
    
    def _calculate_tracking_stats(self):
        """Calculate tracking statistics"""
        if not self.tracks_history:
            return {}
        
        track_lengths = list(self.metrics['track_lengths'].values())
        track_durations = list(self.metrics['track_durations'].values())
        
        return {
            'avg_track_length': np.mean(track_lengths),
            'max_track_length': np.max(track_lengths),
            'min_track_length': np.min(track_lengths),
            'std_track_length': np.std(track_lengths),
            'avg_track_duration': np.mean(track_durations) if track_durations else 0,
            'max_track_duration': np.max(track_durations) if track_durations else 0,
            'min_track_duration': np.min(track_durations) if track_durations else 0,
            'tracks_by_length': self._categorize_tracks_by_length()
        }
    
    def _calculate_performance_stats(self):
        """Calculate performance statistics"""
        processing_times = self.performance_stats['frame_processing_time']
        
        if not processing_times:
            return {}
        
        return {
            'avg_processing_time': np.mean(processing_times),
            'max_processing_time': np.max(processing_times),
            'min_processing_time': np.min(processing_times),
            'std_processing_time': np.std(processing_times),
            'processing_fps': 1.0 / np.mean(processing_times) if np.mean(processing_times) > 0 else 0
        }
    
    def _calculate_spatial_stats(self):
        """Calculate spatial distribution statistics"""
        spatial_stats = {}
        
        for class_id, positions in self.metrics['spatial_distributions'].items():
            if positions:
                positions_array = np.array(positions)
                spatial_stats[class_id] = {
                    'center_of_mass': positions_array.mean(axis=0).tolist(),
                    'spatial_variance': positions_array.var(axis=0).tolist(),
                    'bounding_box': [
                        positions_array.min(axis=0).tolist(),
                        positions_array.max(axis=0).tolist()
                    ]
                }
        
        return spatial_stats
    
    def _calculate_temporal_stats(self):
        """Calculate temporal pattern statistics"""
        if len(self.frame_times) < 2:
            return {}
        
        # Calculate activity over time
        time_bins = np.linspace(self.frame_times[0], self.frame_times[-1], 20)
        activity_counts = []
        
        for i in range(len(time_bins) - 1):
            start_time, end_time = time_bins[i], time_bins[i + 1]
            count = sum(1 for d in self.detection_history 
                       if start_time <= d['frame_time'] < end_time)
            activity_counts.append(count)
        
        return {
            'activity_over_time': activity_counts,
            'time_bins': time_bins.tolist(),
            'peak_activity_time': time_bins[np.argmax(activity_counts)],
            'average_activity': np.mean(activity_counts)
        }
    
    def _categorize_tracks_by_length(self):
        """Categorize tracks by length"""
        track_lengths = list(self.metrics['track_lengths'].values())
        
        if not track_lengths:
            return {}
        
        categories = {
            'very_short': sum(1 for l in track_lengths if l < 10),
            'short': sum(1 for l in track_lengths if 10 <= l < 30),
            'medium': sum(1 for l in track_lengths if 30 <= l < 100),
            'long': sum(1 for l in track_lengths if 100 <= l < 300),
            'very_long': sum(1 for l in track_lengths if l >= 300)
        }
        
        return categories


class BehaviorAnalyzer:
    """
    Analyzer for object behavior patterns
    """
    
    def __init__(self):
        self.speed_calculations = defaultdict(list)
        self.direction_changes = defaultdict(list)
        self.dwell_times = defaultdict(list)
        self.interaction_patterns = defaultdict(list)
    
    def analyze_track_behavior(self, track_id, track_history):
        """
        Analyze behavior patterns for a single track
        
        Args:
            track_id: Track identifier
            track_history: List of track data points
        """
        if len(track_history) < 2:
            return {}
        
        behavior_data = {
            'track_id': track_id,
            'total_frames': len(track_history),
            'duration': track_history[-1]['frame_time'] - track_history[0]['frame_time'],
            'movement_analysis': self._analyze_movement(track_history),
            'speed_analysis': self._analyze_speed(track_history),
            'direction_analysis': self._analyze_direction_changes(track_history),
            'area_analysis': self._analyze_area_changes(track_history)
        }
        
        return behavior_data
    
    def _analyze_movement(self, track_history):
        """Analyze movement patterns"""
        positions = [data['center'] for data in track_history]
        
        if len(positions) < 2:
            return {}
        
        # Calculate total distance traveled
        total_distance = 0
        displacements = []
        
        for i in range(1, len(positions)):
            dx = positions[i][0] - positions[i-1][0]
            dy = positions[i][1] - positions[i-1][1]
            distance = np.sqrt(dx**2 + dy**2)
            total_distance += distance
            displacements.append(distance)
        
        # Calculate net displacement
        start_pos = positions[0]
        end_pos = positions[-1]
        net_displacement = np.sqrt((end_pos[0] - start_pos[0])**2 + 
                                 (end_pos[1] - start_pos[1])**2)
        
        return {
            'total_distance': total_distance,
            'net_displacement': net_displacement,
            'avg_displacement_per_frame': np.mean(displacements),
            'max_displacement_per_frame': np.max(displacements),
            'movement_efficiency': net_displacement / total_distance if total_distance > 0 else 0,
            'is_stationary': total_distance < 50  # Threshold for stationary objects
        }
    
    def _analyze_speed(self, track_history):
        """Analyze speed patterns"""
        speeds = []
        
        for i in range(1, len(track_history)):
            pos1 = track_history[i-1]['center']
            pos2 = track_history[i]['center']
            time1 = track_history[i-1]['frame_time']
            time2 = track_history[i]['frame_time']
            
            distance = np.sqrt((pos2[0] - pos1[0])**2 + (pos2[1] - pos1[1])**2)
            time_diff = time2 - time1
            
            speed = distance / time_diff if time_diff > 0 else 0
            speeds.append(speed)
        
        if not speeds:
            return {}
        
        return {
            'avg_speed': np.mean(speeds),
            'max_speed': np.max(speeds),
            'min_speed': np.min(speeds),
            'speed_variance': np.var(speeds),
            'speed_percentiles': {
                '25th': np.percentile(speeds, 25),
                '50th': np.percentile(speeds, 50),
                '75th': np.percentile(speeds, 75),
                '90th': np.percentile(speeds, 90)
            }
        }
    
    def _analyze_direction_changes(self, track_history):
        """Analyze direction change patterns"""
        if len(track_history) < 3:
            return {}
        
        angles = []
        direction_changes = []
        
        for i in range(1, len(track_history) - 1):
            # Calculate vectors
            v1 = np.array(track_history[i]['center']) - np.array(track_history[i-1]['center'])
            v2 = np.array(track_history[i+1]['center']) - np.array(track_history[i]['center'])
            
            # Calculate angle between vectors
            if np.linalg.norm(v1) > 0 and np.linalg.norm(v2) > 0:
                cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
                cos_angle = np.clip(cos_angle, -1.0, 1.0)  # Handle numerical errors
                angle = np.arccos(cos_angle) * 180 / np.pi
                angles.append(angle)
                
                # Significant direction change (> 30 degrees)
                if angle > 30:
                    direction_changes.append(i)
        
        return {
            'avg_direction_change': np.mean(angles) if angles else 0,
            'max_direction_change': np.max(angles) if angles else 0,
            'num_significant_changes': len(direction_changes),
            'change_frequency': len(direction_changes) / len(track_history),
            'path_smoothness': 1 - (np.std(angles) / 180) if angles else 1
        }
    
    def _analyze_area_changes(self, track_history):
        """Analyze bounding box area changes"""
        areas = [data['area'] for data in track_history]
        
        if len(areas) < 2:
            return {}
        
        area_changes = []
        for i in range(1, len(areas)):
            change = abs(areas[i] - areas[i-1]) / areas[i-1] if areas[i-1] > 0 else 0
            area_changes.append(change)
        
        return {
            'avg_area': np.mean(areas),
            'max_area': np.max(areas),
            'min_area': np.min(areas),
            'area_variance': np.var(areas),
            'avg_area_change': np.mean(area_changes),
            'max_area_change': np.max(area_changes),
            'area_stability': 1 - np.std(areas) / np.mean(areas) if np.mean(areas) > 0 else 0
        }
    
    def analyze_interactions(self, tracks_history, distance_threshold=100):
        """
        Analyze interactions between tracks
        
        Args:
            tracks_history: Dictionary of all track histories
            distance_threshold: Distance threshold for interaction detection
        """
        interactions = []
        
        # Get all track IDs and their time ranges
        track_info = {}
        for track_id, history in tracks_history.items():
            if len(history) > 0:
                track_info[track_id] = {
                    'start_time': history[0]['frame_time'],
                    'end_time': history[-1]['frame_time'],
                    'history': history
                }
        
        # Check for interactions between each pair of tracks
        track_ids = list(track_info.keys())
        for i in range(len(track_ids)):
            for j in range(i + 1, len(track_ids)):
                track1_id, track2_id = track_ids[i], track_ids[j]
                
                interaction_data = self._detect_track_interaction(
                    track1_id, track_info[track1_id],
                    track2_id, track_info[track2_id],
                    distance_threshold
                )
                
                if interaction_data:
                    interactions.append(interaction_data)
        
        return interactions
    
    def _detect_track_interaction(self, track1_id, track1_info, track2_id, track2_info, threshold):
        """Detect interaction between two tracks"""
        # Find temporal overlap
        start_time = max(track1_info['start_time'], track2_info['start_time'])
        end_time = min(track1_info['end_time'], track2_info['end_time'])
        
        if start_time >= end_time:
            return None  # No temporal overlap
        
        # Find spatial interactions during overlap
        close_encounters = []
        min_distance = float('inf')
        
        # Create time-aligned data
        track1_data = {d['frame_time']: d for d in track1_info['history']}
        track2_data = {d['frame_time']: d for d in track2_info['history']}
        
        common_times = set(track1_data.keys()) & set(track2_data.keys())
        
        for time_point in common_times:
            if start_time <= time_point <= end_time:
                pos1 = track1_data[time_point]['center']
                pos2 = track2_data[time_point]['center']
                
                distance = np.sqrt((pos1[0] - pos2[0])**2 + (pos1[1] - pos2[1])**2)
                min_distance = min(min_distance, distance)
                
                if distance < threshold:
                    close_encounters.append({
                        'time': time_point,
                        'distance': distance,
                        'pos1': pos1,
                        'pos2': pos2
                    })
        
        if not close_encounters:
            return None
        
        return {
            'track1_id': track1_id,
            'track2_id': track2_id,
            'interaction_duration': end_time - start_time,
            'min_distance': min_distance,
            'num_close_encounters': len(close_encounters),
            'avg_distance_during_interaction': np.mean([e['distance'] for e in close_encounters]),
            'interaction_type': self._classify_interaction(close_encounters)
        }
    
    def _classify_interaction(self, encounters):
        """Classify type of interaction"""
        if len(encounters) < 3:
            return 'brief_encounter'
        
        distances = [e['distance'] for e in encounters]
        avg_distance = np.mean(distances)
        
        if avg_distance < 50:
            return 'close_following'
        elif avg_distance < 100:
            return 'parallel_movement'
        else:
            return 'distant_interaction'


class ROIAnalyzer:
    """
    Region of Interest analyzer for spatial behavior analysis
    """
    
    def __init__(self, roi_definitions=None):
        """
        Initialize ROI analyzer
        
        Args:
            roi_definitions: Dictionary of ROI definitions
                Format: {roi_name: [(x1,y1), (x2,y2), ...]}
        """
        self.roi_definitions = roi_definitions or {}
        self.roi_masks = {}
        self.roi_statistics = defaultdict(lambda: {
            'entry_count': 0,
            'exit_count': 0,
            'dwell_times': [],
            'crossing_count': 0,
            'peak_occupancy': 0,
            'current_occupancy': 0
        })
    
    def create_roi_mask(self, roi_points, frame_shape):
        """Create binary mask for ROI"""
        mask = np.zeros(frame_shape[:2], dtype=np.uint8)
        roi_array = np.array(roi_points, dtype=np.int32)
        cv2.fillPoly(mask, [roi_array], 255)
        return mask
    
    def initialize_masks(self, frame_shape):
        """Initialize ROI masks based on frame shape"""
        for roi_name, roi_points in self.roi_definitions.items():
            self.roi_masks[roi_name] = self.create_roi_mask(roi_points, frame_shape)
    
    def point_in_roi(self, point, roi_name):
        """Check if point is within ROI"""
        if roi_name not in self.roi_masks:
            return False
        
        x, y = int(point[0]), int(point[1])
        if 0 <= y < self.roi_masks[roi_name].shape[0] and 0 <= x < self.roi_masks[roi_name].shape[1]:
            return self.roi_masks[roi_name][y, x] > 0
        return False
    
    def analyze_tracks_in_rois(self, tracks_history):
        """
        Comprehensive analysis of track movements within ROIs
        
        Args:
            tracks_history: Dictionary of track histories
            
        Returns:
            Dictionary of ROI analysis results
        """
        roi_results = {}
        
        for roi_name in self.roi_definitions:
            roi_results[roi_name] = self._analyze_roi_interactions(roi_name, tracks_history)
        
        return roi_results
    
    def _analyze_roi_interactions(self, roi_name, tracks_history):
        """Analyze interactions for a specific ROI"""
        results = {
            'tracks_entered': [],
            'tracks_exited': [],
            'tracks_crossed': [],
            'dwell_times': [],
            'entry_exit_pairs': [],
            'occupancy_over_time': [],
            'flow_patterns': {},
            'peak_occupancy': 0,
            'total_time_spent': 0
        }
        
        for track_id, track_data in tracks_history.items():
            track_roi_analysis = self._analyze_track_roi_interaction(roi_name, track_id, track_data)
            
            if track_roi_analysis['entered']:
                results['tracks_entered'].append(track_id)
                
            if track_roi_analysis['exited']:
                results['tracks_exited'].append(track_id)
                
            if track_roi_analysis['crossed']:
                results['tracks_crossed'].append(track_id)
                
            if track_roi_analysis['dwell_time'] > 0:
                results['dwell_times'].append(track_roi_analysis['dwell_time'])
                results['total_time_spent'] += track_roi_analysis['dwell_time']
                
            if track_roi_analysis['entry_exit_times']:
                results['entry_exit_pairs'].extend(track_roi_analysis['entry_exit_times'])
        
        # Calculate additional statistics
        if results['dwell_times']:
            results['avg_dwell_time'] = np.mean(results['dwell_times'])
            results['max_dwell_time'] = np.max(results['dwell_times'])
            results['min_dwell_time'] = np.min(results['dwell_times'])
        
        return results
    
    def _analyze_track_roi_interaction(self, roi_name, track_id, track_data):
        """Analyze how a single track interacts with an ROI"""
        roi_states = []  # True if in ROI, False if outside
        
        # Check each frame for ROI presence
        for frame_data in track_data:
            center = frame_data['center']
            in_roi = self.point_in_roi(center, roi_name)
            roi_states.append({
                'in_roi': in_roi,
                'time': frame_data['frame_time'],
                'position': center
            })
        
        # Analyze state transitions
        analysis = {
            'entered': False,
            'exited': False,
            'crossed': False,
            'dwell_time': 0,
            'entry_exit_times': [],
            'roi_segments': []
        }
        
        if not roi_states:
            return analysis
        
        # Find entry/exit points and calculate dwell time
        current_segment = None
        
        for i, state in enumerate(roi_states):
            if state['in_roi']:
                if current_segment is None:
                    # Entering ROI
                    current_segment = {
                        'entry_time': state['time'],
                        'entry_position': state['position'],
                        'start_index': i
                    }
                    analysis['entered'] = True
            else:
                if current_segment is not None:
                    # Exiting ROI
                    current_segment['exit_time'] = roi_states[i-1]['time']
                    current_segment['exit_position'] = roi_states[i-1]['position']
                    current_segment['end_index'] = i - 1
                    current_segment['duration'] = current_segment['exit_time'] - current_segment['entry_time']
                    
                    analysis['roi_segments'].append(current_segment)
                    analysis['entry_exit_times'].append({
                        'entry_time': current_segment['entry_time'],
                        'exit_time': current_segment['exit_time'],
                        'duration': current_segment['duration']
                    })
                    
                    analysis['dwell_time'] += current_segment['duration']
                    analysis['exited'] = True
                    analysis['crossed'] = True
                    
                    current_segment = None
        
        # Handle case where track ends while still in ROI
        if current_segment is not None:
            current_segment['exit_time'] = roi_states[-1]['time']
            current_segment['exit_position'] = roi_states[-1]['position']
            current_segment['end_index'] = len(roi_states) - 1
            current_segment['duration'] = current_segment['exit_time'] - current_segment['entry_time']
            
            analysis['roi_segments'].append(current_segment)
            analysis['dwell_time'] += current_segment['duration']
        
        return analysis
    
    def calculate_flow_statistics(self, roi_analysis_results):
        """Calculate flow statistics between ROIs"""
        flow_stats = {}
        
        roi_names = list(self.roi_definitions.keys())
        
        # Initialize flow matrix
        for roi1 in roi_names:
            flow_stats[roi1] = {}
            for roi2 in roi_names:
                if roi1 != roi2:
                    flow_stats[roi1][roi2] = {
                        'direct_transitions': 0,
                        'avg_transition_time': 0,
                        'transition_times': []
                    }
        
        return flow_stats
    
    def generate_roi_heatmap(self, tracks_history, frame_shape):
        """Generate heatmap showing object density in ROIs"""
        heatmap = np.zeros(frame_shape[:2], dtype=np.float32)
        
        for track_data in tracks_history.values():
            for frame_data in track_data:
                center = frame_data['center']
                x, y = int(center[0]), int(center[1])
                
                if 0 <= x < frame_shape[1] and 0 <= y < frame_shape[0]:
                    cv2.circle(heatmap, (x, y), 15, 1.0, -1)
        
        # Normalize heatmap
        if heatmap.max() > 0:
            heatmap = heatmap / heatmap.max()
        
        return heatmap


class ReportGenerator:
    """
    Comprehensive report generator for tracking analysis
    """
    
    def __init__(self):
        self.metrics = None
        self.behavior_analyzer = None
        self.roi_analyzer = None
    
    def generate_comprehensive_report(self, tracks_history, output_dir="reports", 
                                    video_info=None, roi_definitions=None):
        """
        Generate comprehensive analysis report
        
        Args:
            tracks_history: Dictionary of track histories
            output_dir: Output directory for reports
            video_info: Video information dictionary
            roi_definitions: ROI definitions for spatial analysis
        """
        # Create output directory
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        # Initialize analyzers
        self.metrics = TrackingMetrics()
        self.behavior_analyzer = BehaviorAnalyzer()
        
        if roi_definitions:
            self.roi_analyzer = ROIAnalyzer(roi_definitions)
        
        # Generate different report formats
        self._generate_json_report(tracks_history, output_path / "tracking_analysis.json")
        self._generate_csv_reports(tracks_history, output_path)
        self._generate_html_report(tracks_history, output_path / "analysis_report.html", video_info)
        self._generate_statistical_plots(tracks_history, output_path)
        
        print(f"📊 Comprehensive reports generated in: {output_path}")
    
    def _generate_json_report(self, tracks_history, output_path):
        """Generate JSON format report"""
        # Calculate metrics from tracks_history
        for track_id, track_data in tracks_history.items():
            for frame_data in track_data:
                # Simulate detection data for metrics calculation
                detection = [
                    frame_data['bbox'][0], frame_data['bbox'][1],
                    frame_data['bbox'][2], frame_data['bbox'][3],
                    frame_data['confidence'], frame_data['class_id']
                ]
                self.metrics._process_detections([detection], frame_data['frame_time'])
        
        # Calculate comprehensive statistics
        stats = self.metrics.calculate_summary_statistics()
        
        # Add behavior analysis
        behavior_results = {}
        for track_id, track_data in tracks_history.items():
            behavior_results[track_id] = self.behavior_analyzer.analyze_track_behavior(track_id, track_data)
        
        # Add interaction analysis
        interactions = self.behavior_analyzer.analyze_interactions(tracks_history)
        
        # Compile comprehensive report
        report_data = {
            'metadata': {
                'generation_time': datetime.now().isoformat(),
                'total_tracks': len(tracks_history),
                'analysis_version': '1.0'
            },
            'summary_statistics': stats,
            'behavior_analysis': behavior_results,
            'interaction_analysis': interactions,
            'track_data': tracks_history
        }
        
        # Add ROI analysis if available
        if self.roi_analyzer:
            roi_analysis = self.roi_analyzer.analyze_tracks_in_rois(tracks_history)
            report_data['roi_analysis'] = roi_analysis
        
        with open(output_path, 'w') as f:
            json.dump(report_data, f, indent=2, default=str)
    
    def _generate_csv_reports(self, tracks_history, output_dir):
        """Generate CSV format reports"""
        # Track summary CSV
        track_summary_data = []
        
        for track_id, track_data in tracks_history.items():
            if not track_data:
                continue
                
            behavior = self.behavior_analyzer.analyze_track_behavior(track_id, track_data)
            
            summary = {
                'track_id': track_id,
                'duration_frames': len(track_data),
                'duration_seconds': track_data[-1]['frame_time'] - track_data[0]['frame_time'],
                'start_time': track_data[0]['frame_time'],
                'end_time': track_data[-1]['frame_time'],
                'class_id': track_data[0]['class_id'],
                'avg_confidence': np.mean([d['confidence'] for d in track_data]),
                'total_distance': behavior.get('movement_analysis', {}).get('total_distance', 0),
                'avg_speed': behavior.get('speed_analysis', {}).get('avg_speed', 0),
                'max_speed': behavior.get('speed_analysis', {}).get('max_speed', 0)
            }
            
            track_summary_data.append(summary)
        
        # Save track summary
        df_summary = pd.DataFrame(track_summary_data)
        df_summary.to_csv(output_dir / "track_summary.csv", index=False)
        
        # Detailed track data CSV
        detailed_data = []
        for track_id, track_data in tracks_history.items():
            for frame_data in track_data:
                row = {
                    'track_id': track_id,
                    'frame_number': frame_data['frame_number'],
                    'frame_time': frame_data['frame_time'],
                    'x1': frame_data['bbox'][0],
                    'y1': frame_data['bbox'][1],
                    'x2': frame_data['bbox'][2],
                    'y2': frame_data['bbox'][3],
                    'center_x': frame_data['center'][0],
                    'center_y': frame_data['center'][1],
                    'area': frame_data['area'],
                    'confidence': frame_data['confidence'],
                    'class_id': frame_data['class_id']
                }
                detailed_data.append(row)
        
        df_detailed = pd.DataFrame(detailed_data)
        df_detailed.to_csv(output_dir / "detailed_tracking_data.csv", index=False)
    
    def _generate_html_report(self, tracks_history, output_path, video_info):
        """Generate HTML format report"""
        stats = self.metrics.calculate_summary_statistics()
        
        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>YOLOv8-DeepSORT Analysis Report</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; }}
                .header {{ background-color: #f0f8ff; padding: 20px; border-radius: 5px; margin-bottom: 20px; }}
                .section {{ margin: 20px 0; padding: 15px; border: 1px solid #ddd; border-radius: 5px; }}
                .metric {{ display: inline-block; margin: 10px; padding: 10px; background-color: #e8f4fd; border-radius: 3px; }}
                table {{ border-collapse: collapse; width: 100%; }}
                th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
                th {{ background-color: #f2f2f2; }}
                .chart {{ text-align: center; margin: 20px 0; }}
            </style>
        </head>
        <body>
            <div class="header">
                <h1>🎯 YOLOv8-DeepSORT Tracking Analysis Report</h1>
                <p><strong>Generated:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
                {f'<p><strong>Video:</strong> {video_info}</p>' if video_info else ''}
            </div>
            
            <div class="section">
                <h2>📊 Summary Statistics</h2>
                <div class="metric">Total Tracks: <strong>{stats['overview']['total_tracks']}</strong></div>
                <div class="metric">Total Frames: <strong>{stats['overview']['total_frames']}</strong></div>
                <div class="metric">Duration: <strong>{stats['overview']['total_duration']:.1f}s</strong></div>
                <div class="metric">Average FPS: <strong>{stats['overview']['average_fps']:.1f}</strong></div>
                <div class="metric">Total Detections: <strong>{stats['overview']['total_detections']}</strong></div>
            </div>
        """
        
        # Add tracking statistics
        if 'tracking_stats' in stats:
            tracking_stats = stats['tracking_stats']
            html_content += f"""
            <div class="section">
                <h2>🎯 Tracking Performance</h2>
                <table>
                    <tr><th>Metric</th><th>Value</th></tr>
                    <tr><td>Average Track Length</td><td>{tracking_stats.get('avg_track_length', 0):.1f} frames</td></tr>
                    <tr><td>Maximum Track Length</td><td>{tracking_stats.get('max_track_length', 0)} frames</td></tr>
                    <tr><td>Average Track Duration</td><td>{tracking_stats.get('avg_track_duration', 0):.1f}s</td></tr>
                    <tr><td>Track Length Distribution</td><td>
                        Very Short (&lt;10): {tracking_stats.get('tracks_by_length', {}).get('very_short', 0)}<br>
                        Short (10-30): {tracking_stats.get('tracks_by_length', {}).get('short', 0)}<br>
                        Medium (30-100): {tracking_stats.get('tracks_by_length', {}).get('medium', 0)}<br>
                        Long (100-300): {tracking_stats.get('tracks_by_length', {}).get('long', 0)}<br>
                        Very Long (&gt;300): {tracking_stats.get('tracks_by_length', {}).get('very_long', 0)}
                    </td></tr>
                </table>
            </div>
            """
        
        # Add detection statistics
        if 'detection_stats' in stats:
            detection_stats = stats['detection_stats']
            html_content += f"""
            <div class="section">
                <h2>🔍 Detection Statistics</h2>
                <table>
                    <tr><th>Metric</th><th>Value</th></tr>
                    <tr><td>Avg Detections per Frame</td><td>{detection_stats.get('avg_detections_per_frame', 0):.1f}</td></tr>
                    <tr><td>Max Detections per Frame</td><td>{detection_stats.get('max_detections_per_frame', 0)}</td></tr>
                    <tr><td>Class Distribution</td><td>
            """
            
            for class_id, count in detection_stats.get('class_distribution', {}).items():
                html_content += f"Class {class_id}: {count}<br>"
            
            html_content += "</td></tr></table></div>"
        
        html_content += "</body></html>"
        
        with open(output_path, 'w') as f:
            f.write(html_content)
    
    def _generate_statistical_plots(self, tracks_history, output_dir):
        """Generate statistical visualization plots"""
        # Track length distribution
        track_lengths = [len(track_data) for track_data in tracks_history.values()]
        
        plt.figure(figsize=(12, 8))
        
        # Plot 1: Track length distribution
        plt.subplot(2, 2, 1)
        plt.hist(track_lengths, bins=30, alpha=0.7, color='skyblue', edgecolor='black')
        plt.title('Track Length Distribution')
        plt.xlabel('Track Length (frames)')
        plt.ylabel('Frequency')
        plt.grid(True, alpha=0.3)
        
        # Plot 2: Detection confidence distribution
        all_confidences = []
        for track_data in tracks_history.values():
            all_confidences.extend([d['confidence'] for d in track_data])
        
        plt.subplot(2, 2, 2)
        plt.hist(all_confidences, bins=30, alpha=0.7, color='lightgreen', edgecolor='black')
        plt.title('Detection Confidence Distribution')
        plt.xlabel('Confidence Score')
        plt.ylabel('Frequency')
        plt.grid(True, alpha=0.3)
        
        # Plot 3: Object area distribution
        all_areas = []
        for track_data in tracks_history.values():
            all_areas.extend([d['area'] for d in track_data])
        
        plt.subplot(2, 2, 3)
        plt.hist(all_areas, bins=30, alpha=0.7, color='orange', edgecolor='black')
        plt.title('Object Area Distribution')
        plt.xlabel('Bounding Box Area (pixels²)')
        plt.ylabel('Frequency')
        plt.grid(True, alpha=0.3)
        
        # Plot 4: Track duration distribution
        track_durations = []
        for track_data in tracks_history.values():
            if len(track_data) > 1:
                duration = track_data[-1]['frame_time'] - track_data[0]['frame_time']
                track_durations.append(duration)
        
        plt.subplot(2, 2, 4)
        plt.hist(track_durations, bins=30, alpha=0.7, color='pink', edgecolor='black')
        plt.title('Track Duration Distribution')
        plt.xlabel('Duration (seconds)')
        plt.ylabel('Frequency')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_dir / "statistical_analysis.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # Generate trajectory plot if there are tracks
        if tracks_history:
            self._generate_trajectory_plot(tracks_history, output_dir / "trajectories.png")
    
    def _generate_trajectory_plot(self, tracks_history, output_path):
        """Generate trajectory visualization plot"""
        plt.figure(figsize=(12, 8))
        
        colors = plt.cm.tab20(np.linspace(0, 1, min(20, len(tracks_history))))
        
        for i, (track_id, track_data) in enumerate(tracks_history.items()):
            if len(track_data) < 2:
                continue
            
            x_coords = [d['center'][0] for d in track_data]
            y_coords = [d['center'][1] for d in track_data]
            
            color = colors[i % len(colors)]
            
            # Plot trajectory
            plt.plot(x_coords, y_coords, color=color, linewidth=2, alpha=0.7, label=f'Track {track_id}')
            
            # Mark start and end
            plt.scatter(x_coords[0], y_coords[0], color=color, s=100, marker='o', edgecolor='black', linewidth=2)
            plt.scatter(x_coords[-1], y_coords[-1], color=color, s=100, marker='s', edgecolor='black', linewidth=2)
        
        plt.xlabel('X Coordinate (pixels)')
        plt.ylabel('Y Coordinate (pixels)')
        plt.title('Object Trajectories')
        plt.gca().invert_yaxis()  # Invert Y axis to match image coordinates
        plt.grid(True, alpha=0.3)
        
        # Add legend only if not too many tracks
        if len(tracks_history) <= 10:
            plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()


# Import cv2 at the top of the file
import cv2