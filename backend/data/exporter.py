"""
Data Export Module for YOLOv8-DeepSORT Object Tracking
Handles exporting tracking data to various formats including JSON, CSV, MOT, XML, and more
"""

import json
import csv
import logging
import xml.etree.ElementTree as ET
from xml.dom import minidom
import pandas as pd
import numpy as np
from pathlib import Path
import time
from datetime import datetime
import pickle
import sqlite3
from collections import defaultdict

_module_logger = logging.getLogger(__name__)


class BaseExporter:
    """Base class for all data exporters"""
    
    def __init__(self, output_path, metadata=None):
        """
        Initialize exporter
        
        Args:
            output_path: Path to output file
            metadata: Optional metadata dictionary
        """
        self.output_path = Path(output_path)
        self.metadata = metadata or {}
        self.export_time = datetime.now()
        
    def export(self, tracks_history):
        """Export tracking data - to be implemented by subclasses"""
        raise NotImplementedError
    
    def _prepare_metadata(self, tracks_history):
        """Prepare standard metadata"""
        return {
            'export_time': self.export_time.isoformat(),
            'exporter_version': '1.0',
            'total_tracks': len(tracks_history),
            'format_description': self.__class__.__name__,
            **self.metadata
        }


class JSONExporter(BaseExporter):
    """Export tracking data to JSON format"""
    
    def __init__(self, output_path, metadata=None, include_raw_data=True, 
                 pretty_print=True):
        """
        Initialize JSON exporter
        
        Args:
            output_path: Output JSON file path
            metadata: Optional metadata
            include_raw_data: Whether to include raw tracking data
            pretty_print: Whether to format JSON with indentation
        """
        super().__init__(output_path, metadata)
        self.include_raw_data = include_raw_data
        self.pretty_print = pretty_print
    
    def export(self, tracks_history):
        """Export to JSON format"""
        export_data = {
            'metadata': self._prepare_metadata(tracks_history),
            'summary': self._calculate_summary(tracks_history)
        }
        
        if self.include_raw_data:
            export_data['tracks'] = self._format_tracks_data(tracks_history)
        
        # Write JSON file
        with open(self.output_path, 'w') as f:
            if self.pretty_print:
                json.dump(export_data, f, indent=2, default=self._json_serializer)
            else:
                json.dump(export_data, f, default=self._json_serializer)
        
        print(f"📄 JSON export completed: {self.output_path}")
        return self.output_path
    
    def _json_serializer(self, obj):
        """Custom JSON serializer for numpy types"""
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, datetime):
            return obj.isoformat()
        return str(obj)
    
    def _calculate_summary(self, tracks_history):
        """Calculate summary statistics"""
        if not tracks_history:
            return {}
        
        track_lengths = [len(track_data) for track_data in tracks_history.values()]
        all_confidences = []
        all_areas = []
        class_counts = defaultdict(int)
        
        for track_data in tracks_history.values():
            for frame_data in track_data:
                all_confidences.append(frame_data.get('confidence', 0))
                all_areas.append(frame_data.get('area', 0))
                class_counts[frame_data.get('class_id', 0)] += 1
        
        return {
            'track_statistics': {
                'count': len(tracks_history),
                'avg_length': np.mean(track_lengths),
                'max_length': np.max(track_lengths),
                'min_length': np.min(track_lengths),
                'std_length': np.std(track_lengths)
            },
            'detection_statistics': {
                'total_detections': sum(len(track) for track in tracks_history.values()),
                'avg_confidence': np.mean(all_confidences) if all_confidences else 0,
                'class_distribution': dict(class_counts)
            }
        }
    
    def _format_tracks_data(self, tracks_history):
        """Format tracks data for JSON export"""
        formatted_tracks = {}
        
        for track_id, track_data in tracks_history.items():
            formatted_tracks[str(track_id)] = [
                {
                    'frame_number': frame.get('frame_number', 0),
                    'frame_time': frame.get('frame_time', 0),
                    'bbox': frame.get('bbox', []),
                    'center': frame.get('center', []),
                    'area': frame.get('area', 0),
                    'confidence': frame.get('confidence', 0),
                    'class_id': frame.get('class_id', 0)
                }
                for frame in track_data
            ]
        
        return formatted_tracks


class CSVExporter(BaseExporter):
    """Export tracking data to CSV format"""
    
    def __init__(self, output_path, metadata=None, export_mode='detailed'):
        """
        Initialize CSV exporter
        
        Args:
            output_path: Output CSV file path
            metadata: Optional metadata
            export_mode: 'detailed', 'summary', or 'both'
        """
        super().__init__(output_path, metadata)
        self.export_mode = export_mode
    
    def export(self, tracks_history):
        """Export to CSV format"""
        if self.export_mode in ['detailed', 'both']:
            self._export_detailed_csv(tracks_history)
        
        if self.export_mode in ['summary', 'both']:
            self._export_summary_csv(tracks_history)
        
        print(f"📊 CSV export completed: {self.output_path}")
        return self.output_path
    
    def _export_detailed_csv(self, tracks_history):
        """Export detailed frame-by-frame data"""
        output_file = self.output_path
        if self.export_mode == 'both':
            output_file = self.output_path.with_name(f"{self.output_path.stem}_detailed.csv")
        
        with open(output_file, 'w', newline='') as csvfile:
            fieldnames = [
                'track_id', 'frame_number', 'frame_time', 'x1', 'y1', 'x2', 'y2',
                'center_x', 'center_y', 'width', 'height', 'area', 'confidence', 'class_id'
            ]
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            
            writer.writeheader()
            
            for track_id, track_data in tracks_history.items():
                for frame_data in track_data:
                    bbox = frame_data.get('bbox', [0, 0, 0, 0])
                    center = frame_data.get('center', [0, 0])
                    
                    writer.writerow({
                        'track_id': track_id,
                        'frame_number': frame_data.get('frame_number', 0),
                        'frame_time': frame_data.get('frame_time', 0),
                        'x1': bbox[0] if len(bbox) > 0 else 0,
                        'y1': bbox[1] if len(bbox) > 1 else 0,
                        'x2': bbox[2] if len(bbox) > 2 else 0,
                        'y2': bbox[3] if len(bbox) > 3 else 0,
                        'center_x': center[0] if len(center) > 0 else 0,
                        'center_y': center[1] if len(center) > 1 else 0,
                        'width': bbox[2] - bbox[0] if len(bbox) > 2 else 0,
                        'height': bbox[3] - bbox[1] if len(bbox) > 3 else 0,
                        'area': frame_data.get('area', 0),
                        'confidence': frame_data.get('confidence', 0),
                        'class_id': frame_data.get('class_id', 0)
                    })
    
    def _export_summary_csv(self, tracks_history):
        """Export track summary data"""
        output_file = self.output_path
        if self.export_mode == 'both':
            output_file = self.output_path.with_name(f"{self.output_path.stem}_summary.csv")
        
        with open(output_file, 'w', newline='') as csvfile:
            fieldnames = [
                'track_id', 'duration_frames', 'duration_seconds', 'start_time', 'end_time',
                'start_x', 'start_y', 'end_x', 'end_y', 'class_id', 'avg_confidence',
                'min_confidence', 'max_confidence', 'avg_area', 'total_distance'
            ]
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            
            writer.writeheader()
            
            for track_id, track_data in tracks_history.items():
                if not track_data:
                    continue
                
                # Calculate summary statistics
                confidences = [d.get('confidence', 0) for d in track_data]
                areas = [d.get('area', 0) for d in track_data]
                
                # Calculate total distance
                total_distance = 0
                for i in range(1, len(track_data)):
                    prev_center = track_data[i-1].get('center', [0, 0])
                    curr_center = track_data[i].get('center', [0, 0])
                    if len(prev_center) == 2 and len(curr_center) == 2:
                        dist = np.sqrt((curr_center[0] - prev_center[0])**2 + 
                                     (curr_center[1] - prev_center[1])**2)
                        total_distance += dist
                
                start_center = track_data[0].get('center', [0, 0])
                end_center = track_data[-1].get('center', [0, 0])
                
                writer.writerow({
                    'track_id': track_id,
                    'duration_frames': len(track_data),
                    'duration_seconds': track_data[-1].get('frame_time', 0) - track_data[0].get('frame_time', 0),
                    'start_time': track_data[0].get('frame_time', 0),
                    'end_time': track_data[-1].get('frame_time', 0),
                    'start_x': start_center[0] if len(start_center) > 0 else 0,
                    'start_y': start_center[1] if len(start_center) > 1 else 0,
                    'end_x': end_center[0] if len(end_center) > 0 else 0,
                    'end_y': end_center[1] if len(end_center) > 1 else 0,
                    'class_id': track_data[0].get('class_id', 0),
                    'avg_confidence': np.mean(confidences) if confidences else 0,
                    'min_confidence': np.min(confidences) if confidences else 0,
                    'max_confidence': np.max(confidences) if confidences else 0,
                    'avg_area': np.mean(areas) if areas else 0,
                    'total_distance': total_distance
                })


class MOTExporter(BaseExporter):
    """Export tracking data to MOT (Multiple Object Tracking) challenge format"""
    
    def __init__(self, output_path, metadata=None, fps=30):
        """
        Initialize MOT exporter
        
        Args:
            output_path: Output MOT file path
            metadata: Optional metadata
            fps: Frames per second for time conversion
        """
        super().__init__(output_path, metadata)
        self.fps = fps
    
    def export(self, tracks_history):
        """Export to MOT format"""
        with open(self.output_path, 'w') as f:
            for track_id, track_data in tracks_history.items():
                for frame_data in track_data:
                    # MOT format: frame,id,bb_left,bb_top,bb_width,bb_height,conf,x,y,z
                    bbox = frame_data.get('bbox', [0, 0, 0, 0])
                    
                    if len(bbox) >= 4:
                        frame_number = frame_data.get('frame_number', 1)
                        confidence = frame_data.get('confidence', 1.0)
                        
                        width = bbox[2] - bbox[0]
                        height = bbox[3] - bbox[1]
                        
                        # MOT format line
                        line = f"{frame_number},{track_id},{bbox[0]:.2f},{bbox[1]:.2f}," \
                               f"{width:.2f},{height:.2f},{confidence:.3f},-1,-1,-1\n"
                        f.write(line)
        
        print(f"🏃 MOT export completed: {self.output_path}")
        return self.output_path


class XMLExporter(BaseExporter):
    """Export tracking data to XML format"""
    
    def __init__(self, output_path, metadata=None, include_metadata=True):
        """
        Initialize XML exporter
        
        Args:
            output_path: Output XML file path
            metadata: Optional metadata
            include_metadata: Whether to include metadata in XML
        """
        super().__init__(output_path, metadata)
        self.include_metadata = include_metadata
    
    def export(self, tracks_history):
        """Export to XML format"""
        root = ET.Element("tracking_data")
        
        # Add metadata
        if self.include_metadata:
            metadata_elem = ET.SubElement(root, "metadata")
            for key, value in self._prepare_metadata(tracks_history).items():
                meta_item = ET.SubElement(metadata_elem, "item")
                meta_item.set("key", str(key))
                meta_item.text = str(value)
        
        # Add tracks
        tracks_elem = ET.SubElement(root, "tracks")
        
        for track_id, track_data in tracks_history.items():
            track_elem = ET.SubElement(tracks_elem, "track")
            track_elem.set("id", str(track_id))
            track_elem.set("length", str(len(track_data)))
            
            for frame_data in track_data:
                frame_elem = ET.SubElement(track_elem, "detection")
                
                # Add frame attributes
                frame_elem.set("frame", str(frame_data.get('frame_number', 0)))
                frame_elem.set("time", str(frame_data.get('frame_time', 0)))
                frame_elem.set("confidence", str(frame_data.get('confidence', 0)))
                frame_elem.set("class_id", str(frame_data.get('class_id', 0)))
                
                # Add bounding box
                bbox = frame_data.get('bbox', [0, 0, 0, 0])
                if len(bbox) >= 4:
                    bbox_elem = ET.SubElement(frame_elem, "bounding_box")
                    bbox_elem.set("x1", str(bbox[0]))
                    bbox_elem.set("y1", str(bbox[1]))
                    bbox_elem.set("x2", str(bbox[2]))
                    bbox_elem.set("y2", str(bbox[3]))
                
                # Add center point
                center = frame_data.get('center', [0, 0])
                if len(center) >= 2:
                    center_elem = ET.SubElement(frame_elem, "center")
                    center_elem.set("x", str(center[0]))
                    center_elem.set("y", str(center[1]))
        
        # Pretty print and save
        xml_str = minidom.parseString(ET.tostring(root)).toprettyxml(indent="  ")
        with open(self.output_path, 'w') as f:
            f.write(xml_str)
        
        print(f"📋 XML export completed: {self.output_path}")
        return self.output_path


class SQLiteExporter(BaseExporter):
    """Export tracking data to SQLite database"""
    
    def __init__(self, output_path, metadata=None):
        """
        Initialize SQLite exporter
        
        Args:
            output_path: Output SQLite database path
            metadata: Optional metadata
        """
        super().__init__(output_path, metadata)
    
    def export(self, tracks_history):
        """Export to SQLite database"""
        conn = sqlite3.connect(self.output_path)
        cursor = conn.cursor()
        
        # Create tables
        self._create_tables(cursor)
        
        # Insert metadata
        self._insert_metadata(cursor, tracks_history)
        
        # Insert tracking data
        self._insert_tracking_data(cursor, tracks_history)
        
        conn.commit()
        conn.close()
        
        print(f"🗄️ SQLite export completed: {self.output_path}")
        return self.output_path
    
    def _create_tables(self, cursor):
        """Create database tables"""
        # Metadata table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS metadata (
                key TEXT PRIMARY KEY,
                value TEXT
            )
        ''')
        
        # Tracks table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS tracks (
                track_id INTEGER,
                frame_number INTEGER,
                frame_time REAL,
                x1 REAL,
                y1 REAL,
                x2 REAL,
                y2 REAL,
                center_x REAL,
                center_y REAL,
                area REAL,
                confidence REAL,
                class_id INTEGER,
                PRIMARY KEY (track_id, frame_number)
            )
        ''')
        
        # Track summary table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS track_summary (
                track_id INTEGER PRIMARY KEY,
                duration_frames INTEGER,
                duration_seconds REAL,
                start_time REAL,
                end_time REAL,
                class_id INTEGER,
                avg_confidence REAL,
                total_distance REAL
            )
        ''')
        
        # Create indexes for better query performance
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_frame_number ON tracks(frame_number)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_track_id ON tracks(track_id)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_class_id ON tracks(class_id)')
    
    def _insert_metadata(self, cursor, tracks_history):
        """Insert metadata into database"""
        metadata = self._prepare_metadata(tracks_history)
        
        for key, value in metadata.items():
            cursor.execute('INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)',
                          (key, str(value)))
    
    def _insert_tracking_data(self, cursor, tracks_history):
        """Insert tracking data into database"""
        for track_id, track_data in tracks_history.items():
            # Insert detailed tracking data
            for frame_data in track_data:
                bbox = frame_data.get('bbox', [0, 0, 0, 0])
                center = frame_data.get('center', [0, 0])
                
                cursor.execute('''
                    INSERT OR REPLACE INTO tracks (
                        track_id, frame_number, frame_time, x1, y1, x2, y2,
                        center_x, center_y, area, confidence, class_id
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    track_id,
                    frame_data.get('frame_number', 0),
                    frame_data.get('frame_time', 0),
                    bbox[0] if len(bbox) > 0 else 0,
                    bbox[1] if len(bbox) > 1 else 0,
                    bbox[2] if len(bbox) > 2 else 0,
                    bbox[3] if len(bbox) > 3 else 0,
                    center[0] if len(center) > 0 else 0,
                    center[1] if len(center) > 1 else 0,
                    frame_data.get('area', 0),
                    frame_data.get('confidence', 0),
                    frame_data.get('class_id', 0)
                ))
            
            # Insert track summary
            if track_data:
                # Calculate total distance
                total_distance = 0
                for i in range(1, len(track_data)):
                    prev_center = track_data[i-1].get('center', [0, 0])
                    curr_center = track_data[i].get('center', [0, 0])
                    if len(prev_center) == 2 and len(curr_center) == 2:
                        dist = np.sqrt((curr_center[0] - prev_center[0])**2 + 
                                     (curr_center[1] - prev_center[1])**2)
                        total_distance += dist
                
                confidences = [d.get('confidence', 0) for d in track_data]
                avg_confidence = np.mean(confidences) if confidences else 0
                
                cursor.execute('''
                    INSERT OR REPLACE INTO track_summary (
                        track_id, duration_frames, duration_seconds, start_time,
                        end_time, class_id, avg_confidence, total_distance
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    track_id,
                    len(track_data),
                    track_data[-1].get('frame_time', 0) - track_data[0].get('frame_time', 0),
                    track_data[0].get('frame_time', 0),
                    track_data[-1].get('frame_time', 0),
                    track_data[0].get('class_id', 0),
                    avg_confidence,
                    total_distance
                ))


class PickleExporter(BaseExporter):
    """Export tracking data to Python pickle format"""
    
    def __init__(self, output_path, metadata=None, compression=True):
        """
        Initialize Pickle exporter
        
        Args:
            output_path: Output pickle file path
            metadata: Optional metadata
            compression: Whether to use compression
        """
        super().__init__(output_path, metadata)
        self.compression = compression
    
    def export(self, tracks_history):
        """Export to pickle format"""
        export_data = {
            'metadata': self._prepare_metadata(tracks_history),
            'tracks_history': tracks_history,
            'export_format': 'pickle'
        }
        
        if self.compression:
            import gzip
            with gzip.open(self.output_path, 'wb') as f:
                pickle.dump(export_data, f, protocol=pickle.HIGHEST_PROTOCOL)
        else:
            with open(self.output_path, 'wb') as f:
                pickle.dump(export_data, f, protocol=pickle.HIGHEST_PROTOCOL)
        
        print(f"🥒 Pickle export completed: {self.output_path}")
        return self.output_path


class ExportManager:
    """
    Manager class for handling multiple export formats
    """
    
    def __init__(self, base_output_path, metadata=None):
        """
        Initialize export manager
        
        Args:
            base_output_path: Base path for output files
            metadata: Common metadata for all exports
        """
        self.base_path = Path(base_output_path)
        self.metadata = metadata or {}
        
        # Available exporters
        self.exporters = {
            'json': JSONExporter,
            'csv': CSVExporter,
            'mot': MOTExporter,
            'xml': XMLExporter,
            'sqlite': SQLiteExporter,
            'pickle': PickleExporter
        }
    
    def export_all(self, tracks_history, formats=None):
        """
        Export to multiple formats
        
        Args:
            tracks_history: Tracking data to export
            formats: List of formats to export (None for all)
        """
        if formats is None:
            formats = list(self.exporters.keys())
        
        exported_files = {}
        
        for format_name in formats:
            if format_name in self.exporters:
                try:
                    output_path = self._get_output_path(format_name)
                    exporter = self.exporters[format_name](output_path, self.metadata)
                    result_path = exporter.export(tracks_history)
                    exported_files[format_name] = result_path
                except Exception as e:
                    _module_logger.error("Error exporting to %s: %s", format_name, e)
            else:
                print(f"⚠️ Unknown format: {format_name}")
        
        return exported_files
    
    def export_single(self, tracks_history, format_name, **kwargs):
        """
        Export to a single format with custom options
        
        Args:
            tracks_history: Tracking data to export
            format_name: Format to export to
            **kwargs: Additional arguments for the exporter
        """
        if format_name not in self.exporters:
            raise ValueError(f"Unknown format: {format_name}")
        
        output_path = self._get_output_path(format_name)
        exporter = self.exporters[format_name](output_path, self.metadata, **kwargs)
        return exporter.export(tracks_history)
    
    def _get_output_path(self, format_name):
        """Get output path for a specific format"""
        extensions = {
            'json': '.json',
            'csv': '.csv',
            'mot': '.txt',
            'xml': '.xml',
            'sqlite': '.db',
            'pickle': '.pkl'
        }
        
        extension = extensions.get(format_name, f'.{format_name}')
        return self.base_path.with_suffix(extension)
    
    def get_available_formats(self):
        """Get list of available export formats"""
        return list(self.exporters.keys())


# Utility functions for data conversion
def convert_tracks_to_dataframe(tracks_history):
    """Convert tracks history to pandas DataFrame"""
    data = []
    
    for track_id, track_data in tracks_history.items():
        for frame_data in track_data:
            bbox = frame_data.get('bbox', [0, 0, 0, 0])
            center = frame_data.get('center', [0, 0])
            
            row = {
                'track_id': track_id,
                'frame_number': frame_data.get('frame_number', 0),
                'frame_time': frame_data.get('frame_time', 0),
                'x1': bbox[0] if len(bbox) > 0 else 0,
                'y1': bbox[1] if len(bbox) > 1 else 0,
                'x2': bbox[2] if len(bbox) > 2 else 0,
                'y2': bbox[3] if len(bbox) > 3 else 0,
                'center_x': center[0] if len(center) > 0 else 0,
                'center_y': center[1] if len(center) > 1 else 0,
                'area': frame_data.get('area', 0),
                'confidence': frame_data.get('confidence', 0),
                'class_id': frame_data.get('class_id', 0)
            }
            data.append(row)
    
    return pd.DataFrame(data)


def load_tracks_from_json(json_path):
    """Load tracks history from JSON file"""
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    if 'tracks' in data:
        # Convert string keys back to integers
        tracks_history = {}
        for track_id_str, track_data in data['tracks'].items():
            tracks_history[int(track_id_str)] = track_data
        return tracks_history
    
    return {}


def load_tracks_from_pickle(pickle_path):
    """Load tracks history from pickle file"""
    try:
        import gzip
        # Try compressed format first
        with gzip.open(pickle_path, 'rb') as f:
            data = pickle.load(f)
    except (OSError, gzip.BadGzipFile, pickle.UnpicklingError):
        # Fall back to uncompressed format
        with open(pickle_path, 'rb') as f:
            data = pickle.load(f)
    
    return data.get('tracks_history', {})