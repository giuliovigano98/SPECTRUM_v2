#!/usr/bin/env python3
"""
🚀 DIRECT VIDEO PIPELINE TEST
Processa video.mp4 direttamente senza input interattivo
"""

import os
import cv2
import numpy as np
import warnings
from pathlib import Path
import time

# FORZA CPU PER STABILITÀ
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '0'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
warnings.filterwarnings("ignore")

print("\n" + "="*70)
print("🚀 DIRECT VIDEO PIPELINE TEST")
print("🌫️ Scene Restoration + 🎯 Object Detection su video.mp4")
print("="*70)

# ==============================================================

class SceneRestorationModule:
    """Modulo di scene restoration"""
    
    def __init__(self):
        print("🌫️ Scene Restoration Module inizializzato...")
    
    def remove_fog(self, image):
        """CLAHE enhancement"""
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        l = clahe.apply(l)
        lab = cv2.merge([l, a, b])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    
    def remove_rain(self, image):
        """Morphological rain removal"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        rain_removed = cv2.medianBlur(gray, 3)
        rain_removed = cv2.bilateralFilter(rain_removed, 9, 75, 75)
        return cv2.cvtColor(rain_removed, cv2.COLOR_GRAY2BGR)
    
    def decamouflage(self, image):
        """Decamouflage enhancement"""
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        s_enhanced = cv2.multiply(s, 1.5)
        s_enhanced = np.clip(s_enhanced, 0, 255).astype(np.uint8)
        v_enhanced = cv2.multiply(v, 1.2)
        v_enhanced = np.clip(v_enhanced, 0, 255).astype(np.uint8)
        hsv_enhanced = cv2.merge([h, s_enhanced, v_enhanced])
        result = cv2.cvtColor(hsv_enhanced, cv2.COLOR_HSV2BGR)
        kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
        result = cv2.filter2D(result, -1, kernel)
        return np.clip(result, 0, 255).astype(np.uint8)
    
    def process_frame(self, image):
        """Processa frame completo"""
        image = self.remove_fog(image)
        image = self.remove_rain(image)
        image = self.decamouflage(image)
        return image

class ObjectDetectionModule:
    """Modulo YOLO detection"""
    
    def __init__(self):
        print("🎯 Object Detection Module inizializzato...")
        
        model_path = "/Users/giuliovigano/Desktop/1-Giulio/Conference/NEW/1/runs/detect/runs/DS2_Military_Training_CPU/weights/best.pt"
        
        if os.path.exists(model_path):
            from ultralytics import YOLO
            self.model = YOLO(model_path)
            print(f"✅ YOLO caricato: {model_path}")
        else:
            print(f"❌ YOLO model non trovato: {model_path}")
            self.model = None
        
        self.class_names = [
            "camouflage_soldier", "weapon", "military_tank", "military_truck",
            "military_vehicle", "civilian", "soldier", "civilian_vehicle",
            "military_artillery", "trench", "military_aircraft", "military_warship"
        ]
        
        self.colors = {
            'military': (0, 255, 0),
            'civilian': (255, 100, 0),
            'weapon': (0, 0, 255),
            'aircraft': (0, 100, 255),
            'warship': (255, 0, 255),
            'default': (255, 255, 0)
        }
    
    def detect_objects(self, image):
        """YOLO detection"""
        if self.model is None:
            return []
        
        results = self.model(image, conf=0.25, iou=0.5, device='cpu', verbose=False)
        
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
    
    def visualize_detections(self, image, detections):
        """Visualizza detections"""
        vis_image = image.copy()
        
        for detection in detections:
            bbox = detection['bbox']
            class_id = detection['class_id']
            confidence = detection['confidence']
            
            x1, y1, x2, y2 = map(int, bbox)
            class_name = self.class_names[class_id] if class_id < len(self.class_names) else f"class_{class_id}"
            
            # Colore
            if 'military' in class_name or class_name in ['weapon', 'trench', 'artillery']:
                color = self.colors['military']
            elif 'civilian' in class_name:
                color = self.colors['civilian']
            elif 'aircraft' in class_name:
                color = self.colors['aircraft']
            elif 'warship' in class_name:
                color = self.colors['warship']
            else:
                color = self.colors['default']
            
            # Bounding box
            cv2.rectangle(vis_image, (x1, y1), (x2, y2), color, 4)
            cv2.rectangle(vis_image, (x1-2, y1-2), (x2+2, y2+2), (255, 255, 255), 1)
            
            # Label
            label = f"{class_name}: {confidence:.2f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
            
            cv2.rectangle(vis_image, 
                        (x1, y1 - label_size[1] - 15), 
                        (x1 + label_size[0] + 10, y1 + 5), 
                        color, -1)
            cv2.rectangle(vis_image, 
                        (x1, y1 - label_size[1] - 15), 
                        (x1 + label_size[0] + 10, y1 + 5), 
                        (255, 255, 255), 2)
            
            cv2.putText(vis_image, label, (x1 + 5, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 3)
            cv2.putText(vis_image, label, (x1 + 5, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        return vis_image

class VideoPipeline:
    """Pipeline completa per video"""
    
    def __init__(self):
        print("🚀 Inizializzazione Video Pipeline...")
        self.scene_restoration = SceneRestorationModule()
        self.object_detection = ObjectDetectionModule()
        self.fps_counter = 0
        self.start_time = time.time()
        print("✅ Video Pipeline inizializzata")
    
    def process_video(self, input_path, output_path):
        """Processa video completo"""
        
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
        total_detections = 0
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                frame_start = time.time()
                
                # Pipeline processing
                restored_frame = self.scene_restoration.process_frame(frame)
                detections = self.object_detection.detect_objects(restored_frame)
                result_frame = self.object_detection.visualize_detections(restored_frame, detections)
                
                # FPS counter
                self.fps_counter += 1
                if self.fps_counter % 10 == 0:
                    elapsed = time.time() - self.start_time
                    current_fps = self.fps_counter / elapsed
                    cv2.putText(result_frame, f"FPS: {current_fps:.1f}", (10, 30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                
                # Save frame
                out.write(result_frame)
                
                # Statistics
                total_detections += len(detections)
                processing_time = time.time() - frame_start
                
                # Progress
                if frame_count % 30 == 0:
                    progress = (frame_count / total_frames) * 100
                    print(f"📈 Progress: {progress:.1f}% ({frame_count}/{total_frames}) - Detections: {total_detections}")
                
                # Show frame
                cv2.imshow('Video Pipeline', result_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        
        except KeyboardInterrupt:
            print(f"\n⚠️ Processamento interrotto")
        
        finally:
            cap.release()
            out.release()
            cv2.destroyAllWindows()
        
        # Final statistics
        if frame_count > 0:
            total_time = time.time() - self.start_time
            avg_fps = frame_count / total_time
            avg_detections = total_detections / frame_count
            
            print(f"\n" + "="*70)
            print(f"🎉 VIDEO PROCESSING COMPLETATO!")
            print(f"{'='*70}")
            print(f"📊 STATISTICHE:")
            print(f"   Frame processati: {frame_count}")
            print(f"   Tempo totale: {total_time:.1f}s")
            print(f"   FPS medio: {avg_fps:.1f}")
            print(f"   Detections totali: {total_detections}")
            print(f"   Media detections/frame: {avg_detections:.1f}")
            print(f"   Output salvato: {output_path}")
            print(f"{'='*70}")

# ==============================================================

def main():
    """Main function"""
    
    input_video = "video.mp4"
    output_video = "video_pipeline_output.mp4"
    
    if not os.path.exists(input_video):
        print(f"❌ Video non trovato: {input_video}")
        print("💡 Assicurati che video.mp4 sia nella directory corrente")
        return
    
    # Inizializza e processa
    pipeline = VideoPipeline()
    pipeline.process_video(input_video, output_video)

if __name__ == "__main__":
    main()
