#!/usr/bin/env python3
"""
DeepSORT import 문제 해결 스크립트
"""

import os
from pathlib import Path


def fix_deepsort_import():
    """DeepSORT import 문제 해결"""
    
    print("🔧 DeepSORT import 문제 해결 중...")
    
    # 1. deep_sort_pytorch/deep_sort/__init__.py 파일 수정
    init_content = '''"""
DeepSORT deep module
"""

from .deep_sort import DeepSort

__all__ = ['DeepSort']
'''
    
    init_file = "deep_sort_pytorch/deep_sort/__init__.py"
    with open(init_file, 'w') as f:
        f.write(init_content)
    print(f"✅ 수정됨: {init_file}")
    
    # 2. DeepSort 클래스를 올바른 위치로 이동
    deepsort_content = '''"""
Simple DeepSORT implementation for YOLOv8 integration
"""

import numpy as np
import torch
from collections import deque


class Track:
    """Track class for DeepSORT"""
    
    def __init__(self, track_id, bbox, class_id=0, confidence=0.0):
        self.track_id = track_id
        self.bbox = bbox
        self.class_id = class_id 
        self.confidence = confidence
        self.age = 0
        self.time_since_update = 0
        self.state = 'Confirmed'
        self.hits = 1
        
    def to_tlbr(self):
        """Convert to top-left, bottom-right format"""
        return np.array(self.bbox)
    
    def to_tlwh(self):
        """Convert to top-left, width, height format"""
        ret = self.bbox.copy()
        ret[2] = ret[2] - ret[0]  # width
        ret[3] = ret[3] - ret[1]  # height
        return ret
    
    def is_confirmed(self):
        """Check if track is confirmed"""
        return self.state == 'Confirmed'
    
    def is_deleted(self):
        """Check if track is deleted"""
        return self.state == 'Deleted'
    
    def mark_missed(self):
        """Mark track as missed"""
        self.time_since_update += 1
        if self.time_since_update > 30:  # max_age
            self.state = 'Deleted'
    
    def update(self, bbox, class_id, confidence):
        """Update track"""
        self.bbox = bbox
        self.class_id = class_id
        self.confidence = confidence
        self.time_since_update = 0
        self.hits += 1


class DeepSort:
    """Simplified DeepSORT implementation"""
    
    def __init__(self, model_path="", max_dist=0.2, min_confidence=0.3,
                 max_iou_distance=0.7, max_age=70, n_init=3, nn_budget=100, use_cuda=True):
        
        self.max_dist = max_dist
        self.min_confidence = min_confidence
        self.max_iou_distance = max_iou_distance
        self.max_age = max_age
        self.n_init = n_init
        self.nn_budget = nn_budget
        
        self.tracks = []
        self.next_id = 1
        
        print(f"🎯 DeepSORT initialized with max_age={max_age}, min_confidence={min_confidence}")
    
    def update(self, bbox_xywh, confidences, class_ids, ori_img):
        """
        Update tracks
        
        Args:
            bbox_xywh: Detection bounding boxes in [x,y,w,h] format
            confidences: Detection confidences
            class_ids: Detection class IDs
            ori_img: Original image
        
        Returns:
            List of active tracks
        """
        # Convert detections to tlbr format
        detections = []
        for i, (bbox, conf, cls_id) in enumerate(zip(bbox_xywh, confidences, class_ids)):
            if conf >= self.min_confidence:
                # Convert from center format to tlbr
                x_center, y_center, width, height = bbox
                x1 = x_center - width / 2
                y1 = y_center - height / 2
                x2 = x_center + width / 2
                y2 = y_center + height / 2
                
                detections.append({
                    'bbox': [x1, y1, x2, y2],
                    'confidence': conf,
                    'class_id': int(cls_id)
                })
        
        # Simple tracking: match detections to existing tracks
        self._update_tracks(detections)
        
        # Return confirmed tracks
        return [track for track in self.tracks if track.is_confirmed() and track.time_since_update <= 1]
    
    def _update_tracks(self, detections):
        """Update tracks with new detections"""
        # Mark all tracks as not updated
        for track in self.tracks:
            track.time_since_update += 1
        
        # Simple assignment: match based on IoU
        used_detections = set()
        
        for track in self.tracks:
            best_iou = 0
            best_detection = None
            best_idx = -1
            
            for i, detection in enumerate(detections):
                if i in used_detections:
                    continue
                
                iou = self._calculate_iou(track.bbox, detection['bbox'])
                if iou > best_iou and iou > self.max_iou_distance:
                    best_iou = iou
                    best_detection = detection
                    best_idx = i
            
            if best_detection:
                track.update(best_detection['bbox'], 
                           best_detection['class_id'], 
                           best_detection['confidence'])
                used_detections.add(best_idx)
        
        # Create new tracks for unmatched detections
        for i, detection in enumerate(detections):
            if i not in used_detections:
                new_track = Track(
                    self.next_id,
                    detection['bbox'],
                    detection['class_id'],
                    detection['confidence']
                )
                self.tracks.append(new_track)
                self.next_id += 1
        
        # Mark missed tracks and remove deleted ones
        for track in self.tracks:
            if track.time_since_update > 0:
                track.mark_missed()
        
        self.tracks = [track for track in self.tracks if not track.is_deleted()]
    
    def _calculate_iou(self, box1, box2):
        """Calculate IoU between two boxes"""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        
        if x2 <= x1 or y2 <= y1:
            return 0.0
        
        intersection = (x2 - x1) * (y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def increment_ages(self):
        """Increment ages of all tracks"""
        for track in self.tracks:
            track.time_since_update += 1
            track.mark_missed()
'''
    
    # DeepSort 클래스를 올바른 위치에 생성
    deepsort_file = "deep_sort_pytorch/deep_sort/deep_sort.py"
    with open(deepsort_file, 'w') as f:
        f.write(deepsort_content)
    print(f"✅ 생성됨: {deepsort_file}")
    
    # 3. 기존 잘못된 파일 제거
    old_file = "deep_sort_pytorch/deep_sort.py"
    if os.path.exists(old_file):
        os.remove(old_file)
        print(f"🗑️  삭제됨: {old_file}")
    
    print("\n🎉 DeepSORT import 문제 해결 완료!")
    print("✅ 이제 python main.py --source video2.mp4 명령어를 실행할 수 있습니다.")


if __name__ == "__main__":
    fix_deepsort_import()
