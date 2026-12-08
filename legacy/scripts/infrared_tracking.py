#!/usr/bin/env python3
"""
🎯 MILITARY INFRARED TRACKING SYSTEM
Tracking con bounding boxes persistenti e HUD style
"""

import os
import cv2
import numpy as np
import warnings
from pathlib import Path
import time
from collections import defaultdict, deque
import random

# FORZA CPU PER STABILITÀ
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '0'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
warnings.filterwarnings("ignore")

print("\n" + "="*80)
print("🎯 MILITARY INFRARED TRACKING SYSTEM")
print("🔥 Tracking persistente + HUD infrared style")
print("="*80)

# ==============================================================

class InfraredEffect:
    """Effetti visivi stile infrared/thermal"""
    
    def __init__(self):
        self.thermal_colormap = cv2.COLORMAP_JET
        print("🔥 Infrared Effects inizializzati")
    
    def apply_thermal_effect(self, image):
        """Applica effetto thermal/infrared"""
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Apply colormap for thermal effect
        thermal = cv2.applyColorMap(gray, self.thermal_colormap)
        
        # Mix with original for better visibility
        alpha = 0.7
        result = cv2.addWeighted(thermal, alpha, image, 1-alpha, 0)
        
        return result
    
    def add_hud_overlay(self, image):
        """Aggiungi overlay HUD militare"""
        h, w = image.shape[:2]
        
        # Create semi-transparent overlay
        overlay = image.copy()
        
        # HUD corners
        cv2.line(overlay, (0, 0), (50, 0), (0, 255, 0), 2)
        cv2.line(overlay, (0, 0), (0, 50), (0, 255, 0), 2)
        cv2.line(overlay, (w, 0), (w-50, 0), (0, 255, 0), 2)
        cv2.line(overlay, (w, 0), (w, 50), (0, 255, 0), 2)
        cv2.line(overlay, (0, h), (50, h), (0, 255, 0), 2)
        cv2.line(overlay, (0, h), (0, h-50), (0, 255, 0), 2)
        cv2.line(overlay, (w, h), (w-50, h), (0, 255, 0), 2)
        cv2.line(overlay, (w, h), (w, h-50), (0, 255, 0), 2)
        
        # Center crosshair
        center_x, center_y = w // 2, h // 2
        cv2.line(overlay, (center_x-20, center_y), (center_x+20, center_y), (0, 255, 0), 1)
        cv2.line(overlay, (center_x, center_y-20), (center_x, center_y+20), (0, 255, 0), 1)
        cv2.circle(overlay, (center_x, center_y), 30, (0, 255, 0), 1)
        
        # Grid lines
        for i in range(0, w, 100):
            cv2.line(overlay, (i, 0), (i, h), (0, 50, 0), 1)
        for i in range(0, h, 100):
            cv2.line(overlay, (0, i), (w, i), (0, 50, 0), 1)
        
        return overlay

class ObjectTracker:
    """Tracker persistente per oggetti militari"""
    
    def __init__(self):
        self.tracks = {}  # track_id -> Track
        self.next_track_id = 1
        self.max_disappeared = 30  # frames prima di rimuovere track
        self.max_distance = 100  # distanza massima per associare detection
        
        print("🎯 Object Tracker inizializzato")
    
    def update(self, detections):
        """Aggiorna tracker con nuove detections"""
        
        # Convert detections to list
        detection_boxes = [det['bbox'] for det in detections]
        detection_classes = [det['class_id'] for det in detections]
        detection_confidences = [det['confidence'] for det in detections]
        
        # Mark all tracks as not updated
        for track_id in self.tracks:
            self.tracks[track_id]['disappeared'] += 1
        
        # Try to associate detections with existing tracks
        unmatched_detections = list(range(len(detection_boxes)))
        
        for track_id, track in list(self.tracks.items()):
            if track['disappeared'] > self.max_disappeared:
                del self.tracks[track_id]
                continue
            
            # Find best matching detection
            best_match = None
            best_distance = float('inf')
            
            for det_idx in unmatched_detections:
                if detection_classes[det_idx] != track['class_id']:
                    continue
                
                distance = self.calculate_distance(track['bbox'], detection_boxes[det_idx])
                if distance < best_distance and distance < self.max_distance:
                    best_distance = distance
                    best_match = det_idx
            
            if best_match is not None:
                # Update track
                self.tracks[track_id]['bbox'] = detection_boxes[best_match]
                self.tracks[track_id]['confidence'] = detection_confidences[best_match]
                self.tracks[track_id]['disappeared'] = 0
                self.tracks[track_id]['last_seen'] = time.time()
                self.tracks[track_id]['trajectory'].append(detection_boxes[best_match])
                
                # Keep only last 10 positions
                if len(self.tracks[track_id]['trajectory']) > 10:
                    self.tracks[track_id]['trajectory'].pop(0)
                
                unmatched_detections.remove(best_match)
        
        # Create new tracks for unmatched detections
        for det_idx in unmatched_detections:
            track_id = self.next_track_id
            self.next_track_id += 1
            
            self.tracks[track_id] = {
                'track_id': track_id,
                'bbox': detection_boxes[det_idx],
                'class_id': detection_classes[det_idx],
                'confidence': detection_confidences[det_idx],
                'disappeared': 0,
                'last_seen': time.time(),
                'trajectory': deque([detection_boxes[det_idx]], maxlen=10),
                'color': self.generate_track_color(detection_classes[det_idx])
            }
        
        return list(self.tracks.values())
    
    def calculate_distance(self, bbox1, bbox2):
        """Calcola distanza tra bounding boxes"""
        center1 = [(bbox1[0] + bbox1[2]) / 2, (bbox1[1] + bbox1[3]) / 2]
        center2 = [(bbox2[0] + bbox2[2]) / 2, (bbox2[1] + bbox2[3]) / 2]
        
        return np.sqrt((center1[0] - center2[0])**2 + (center1[1] - center2[1])**2)
    
    def generate_track_color(self, class_id):
        """Genera colore univoco per track"""
        colors = [
            (0, 255, 0),    # Verde
            (255, 0, 0),    # Rosso
            (0, 0, 255),    # Blu
            (255, 255, 0),  # Giallo
            (255, 0, 255),  # Magenta
            (0, 255, 255),  # Ciano
        ]
        return colors[class_id % len(colors)]

class MilitaryDetectionSystem:
    """Sistema completo di detection e tracking militare"""
    
    def __init__(self):
        print("🎯 Inizializzazione Military Detection System...")
        
        # Componenti
        self.infrared = InfraredEffect()
        self.tracker = ObjectTracker()
        
        # YOLO detector
        model_path = "/Users/giuliovigano/Desktop/1-Giulio/Conference/NEW/1/runs/detect/runs/DS2_Military_Training_CPU/weights/best.pt"
        
        if os.path.exists(model_path):
            from ultralytics import YOLO
            self.yolo_model = YOLO(model_path)
            print(f"✅ YOLO caricato: {model_path}")
        else:
            print(f"❌ YOLO model non trovato: {model_path}")
            self.yolo_model = None
        
        # Class names militari
        self.class_names = [
            "camouflage_soldier", "weapon", "military_tank", "military_truck",
            "military_vehicle", "civilian", "soldier", "civilian_vehicle",
            "military_artillery", "trench", "military_aircraft", "military_warship"
        ]
        
        # HUD colors
        self.hud_colors = {
            'military': (0, 255, 0),      # Verde
            'civilian': (255, 100, 0),    # Arancione
            'weapon': (0, 0, 255),        # Rosso
            'aircraft': (0, 100, 255),    # Azzurro
            'warship': (255, 0, 255),    # Magenta
            'default': (255, 255, 0)    # Giallo
        }
        
        # Statistics
        self.frame_count = 0
        self.fps_counter = 0
        self.start_time = time.time()
        self.detection_history = deque(maxlen=100)
        
        print("✅ Military Detection System inizializzato")
    
    def detect_objects(self, image):
        """YOLO detection"""
        if self.yolo_model is None:
            return []
        
        results = self.yolo_model(
            image, 
            conf=0.25,
            iou=0.5,
            device='cpu',
            verbose=False
        )
        
        detections = []
        for result in results:
            if result.boxes is not None:
                boxes = result.boxes.xyxy.cpu().numpy()
                confidences = result.boxes.conf.cpu().numpy()
                class_ids = result.boxes.cls.cpu().numpy().astype(int)
                
                for i in range(len(boxes)):
                    detections.append({
                        'bbox': boxes[i].tolist(),
                        'class_id': int(class_ids[i]),
                        'confidence': float(confidences[i])
                    })
        
        return detections
    
    def draw_hud_bounding_box(self, image, track):
        """Disegna bounding box stile HUD"""
        bbox = track['bbox']
        class_id = track['class_id']
        confidence = track['confidence']
        track_id = track['track_id']
        color = track['color']
        
        x1, y1, x2, y2 = map(int, bbox)
        class_name = self.class_names[class_id] if class_id < len(self.class_names) else f"class_{class_id}"
        
        # Bounding box principale
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        
        # Corner brackets stile HUD
        bracket_length = 20
        bracket_width = 3
        
        # Top-left
        cv2.line(image, (x1, y1), (x1 + bracket_length, y1), color, bracket_width)
        cv2.line(image, (x1, y1), (x1, y1 + bracket_length), color, bracket_width)
        
        # Top-right
        cv2.line(image, (x2, y1), (x2 - bracket_length, y1), color, bracket_width)
        cv2.line(image, (x2, y1), (x2, y1 + bracket_length), color, bracket_width)
        
        # Bottom-left
        cv2.line(image, (x1, y2), (x1 + bracket_length, y2), color, bracket_width)
        cv2.line(image, (x1, y2), (x1, y2 - bracket_length), color, bracket_width)
        
        # Bottom-right
        cv2.line(image, (x2, y2), (x2 - bracket_length, y2), color, bracket_width)
        cv2.line(image, (x2, y2), (x2, y2 - bracket_length), color, bracket_width)
        
        # Track ID
        track_label = f"ID:{track_id:03d}"
        cv2.putText(image, track_label, (x1, y1 - 40), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # Class and confidence
        info_label = f"{class_name} | {confidence:.2f}"
        label_size = cv2.getTextSize(info_label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
        
        # Background per label
        cv2.rectangle(image, 
                    (x1, y1 - 35), 
                    (x1 + label_size[0] + 10, y1 - 10), 
                    (0, 0, 0), -1)
        cv2.rectangle(image, 
                    (x1, y1 - 35), 
                    (x1 + label_size[0] + 10, y1 - 10), 
                    color, 1)
        
        cv2.putText(image, info_label, (x1 + 5, y1 - 15), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Trajectory line
        if len(track['trajectory']) > 1:
            points = []
            for p in track['trajectory']:
                center_x = int((p[0] + p[2])/2)
                center_y = int((p[1] + p[3])/2)
                points.append((center_x, center_y))
            
            for i in range(len(points) - 1):
                cv2.line(image, points[i], points[i+1], color, 1)
        
        # Distance indicator (simulated)
        distance = random.randint(50, 500)  # Simulated distance in meters
        dist_label = f"{distance}m"
        cv2.putText(image, dist_label, (x2 - 40, y1), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    
    def draw_hud_info(self, image):
        """Disegna informazioni HUD"""
        h, w = image.shape[:2]
        
        # FPS
        self.fps_counter += 1
        if self.fps_counter % 10 == 0:
            elapsed = time.time() - self.start_time
            fps = self.fps_counter / elapsed
            cv2.putText(image, f"FPS: {fps:.1f}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        # Frame counter
        cv2.putText(image, f"FRAME: {self.frame_count:06d}", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        # Active tracks
        active_tracks = len(self.tracker.tracks)
        cv2.putText(image, f"TRACKS: {active_tracks}", (10, 90), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        # Timestamp
        timestamp = time.strftime("%H:%M:%S", time.localtime())
        cv2.putText(image, f"TIME: {timestamp}", (w - 200, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        # Status
        cv2.putText(image, "STATUS: ACTIVE", (w - 200, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        # Mode indicator
        cv2.putText(image, "MODE: INFRARED", (w - 200, 90), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    
    def process_frame(self, frame):
        """Processa frame completo con tracking"""
        
        self.frame_count += 1
        
        # Detection
        detections = self.detect_objects(frame)
        
        # Tracking
        tracks = self.tracker.update(detections)
        
        # Apply infrared effect
        infrared_frame = self.infrared.apply_thermal_effect(frame)
        
        # Add HUD overlay
        hud_frame = self.infrared.add_hud_overlay(infrared_frame)
        
        # Draw tracks
        for track in tracks:
            self.draw_hud_bounding_box(hud_frame, track)
        
        # Draw HUD info
        self.draw_hud_info(hud_frame)
        
        # Store detection history
        self.detection_history.append(len(tracks))
        
        return hud_frame, tracks
    
    def process_video(self, input_path, output_path):
        """Processa video completo con tracking"""
        
        print(f"\n🎬 Processamento video: {input_path}")
        print(f"💾 Output: {output_path}")
        
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            print(f"❌ Impossibile aprire: {input_path}")
            return
        
        # Video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"📊 Proprietà: {width}x{height} @ {fps} FPS, {total_frames} frames")
        
        # Setup writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        # Process frames
        frame_count = 0
        total_tracks = 0
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                
                # Process frame with tracking
                result_frame, tracks = self.process_frame(frame)
                total_tracks += len(tracks)
                
                # Save frame
                out.write(result_frame)
                
                # Progress
                if frame_count % 30 == 0:
                    progress = (frame_count / total_frames) * 100
                    avg_tracks = total_tracks / frame_count
                    print(f"📈 Progress: {progress:.1f}% ({frame_count}/{total_frames}) - Avg tracks/frame: {avg_tracks:.1f}")
                
                # Show frame
                cv2.imshow('Military Infrared Tracking', result_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        
        except KeyboardInterrupt:
            print(f"\n⚠️ Processamento interrotto")
        
        finally:
            cap.release()
            out.release()
            cv2.destroyAllWindows()
        
        # Final statistics
        total_time = time.time() - self.start_time
        avg_fps = frame_count / total_time
        avg_tracks = total_tracks / frame_count
        
        print(f"\n" + "="*80)
        print(f"🎉 INFRARED TRACKING COMPLETATO!")
        print(f"{'='*80}")
        print(f"📊 STATISTICHE FINALI:")
        print(f"   Frame processati: {frame_count}")
        print(f"   Tempo totale: {total_time:.1f}s")
        print(f"   FPS medio: {avg_fps:.1f}")
        print(f"   Media tracks/frame: {avg_tracks:.1f}")
        print(f"   Output salvato: {output_path}")
        print(f"{'='*80}")

# ==============================================================

def main():
    """Main function"""
    
    input_video = "video.mp4"
    output_video = "infrared_tracking_output.mp4"
    
    if not os.path.exists(input_video):
        print(f"❌ Video non trovato: {input_video}")
        print("💡 Assicurati che video.mp4 sia nella directory corrente")
        return
    
    # Inizializza e processa
    system = MilitaryDetectionSystem()
    system.process_video(input_video, output_video)

if __name__ == "__main__":
    main()
