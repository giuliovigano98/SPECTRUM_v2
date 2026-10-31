#!/usr/bin/env python3
"""
🚀 COMPLETE MILITARY PIPELINE TEST
Scene Restoration + Object Detection su video input
"""

import os
import cv2
import numpy as np
import warnings
from pathlib import Path
import time
import torch
import torch.nn as nn

# FORZA CPU PER STABILITÀ
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '0'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
warnings.filterwarnings("ignore")

print("\n" + "="*80)
print("🚀 COMPLETE MILITARY PIPELINE TEST")
print("🌫️ Scene Restoration + 🎯 Object Detection su video")
print("="*80)

# ==============================================================

class SceneRestorationModule:
    """Modulo di scene restoration completo"""
    
    def __init__(self):
        print("🌫️ Inizializzazione Scene Restoration Module...")
        
        # Parametri di processing
        self.fog_removal_enabled = True
        self.rain_removal_enabled = True
        self.decamouflage_enabled = True
        
        print("✅ Scene Restoration Module inizializzato")
        print("   🌫️ Fog removal: ENABLED")
        print("   🌧️  Rain removal: ENABLED") 
        print("   🎭 Decamouflage: ENABLED")
    
    def remove_fog(self, image):
        """Rimozione della nebbia usando CLAHE"""
        if not self.fog_removal_enabled:
            return image
        
        # Convert to LAB color space
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        # Apply CLAHE to L channel
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        l = clahe.apply(l)
        
        # Merge channels and convert back
        lab = cv2.merge([l, a, b])
        result = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        
        return result
    
    def remove_rain(self, image):
        """Rimozione della pioggia usando morphological operations"""
        if not self.rain_removal_enabled:
            return image
        
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Apply median filter to remove rain streaks
        rain_removed = cv2.medianBlur(gray, 3)
        
        # Apply bilateral filter for smoothing
        rain_removed = cv2.bilateralFilter(rain_removed, 9, 75, 75)
        
        # Convert back to BGR
        result = cv2.cvtColor(rain_removed, cv2.COLOR_GRAY2BGR)
        
        return result
    
    def decamouflage(self, image):
        """Decamouflage usando enhancement techniques"""
        if not self.decamouflage_enabled:
            return image
        
        # Convert to HSV
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        
        # Enhance saturation to reveal camouflaged objects
        s_enhanced = cv2.multiply(s, 1.5)
        s_enhanced = np.clip(s_enhanced, 0, 255).astype(np.uint8)
        
        # Enhance value
        v_enhanced = cv2.multiply(v, 1.2)
        v_enhanced = np.clip(v_enhanced, 0, 255).astype(np.uint8)
        
        # Merge back
        hsv_enhanced = cv2.merge([h, s_enhanced, v_enhanced])
        result = cv2.cvtColor(hsv_enhanced, cv2.COLOR_HSV2BGR)
        
        # Apply edge enhancement
        kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
        result = cv2.filter2D(result, -1, kernel)
        result = np.clip(result, 0, 255).astype(np.uint8)
        
        return result
    
    def process_frame(self, image):
        """Processa un frame attraverso tutti i moduli di restoration"""
        
        print(f"   🌫️ Applicando fog removal...")
        image = self.remove_fog(image)
        
        print(f"   🌧️  Applicando rain removal...")
        image = self.remove_rain(image)
        
        print(f"   🎭 Applicando decamouflage...")
        image = self.decamouflage(image)
        
        return image

class ObjectDetectionModule:
    """Modulo di object detection con YOLO e Transformer"""
    
    def __init__(self):
        print("🎯 Inizializzazione Object Detection Module...")
        
        # YOLO Detector
        self.yolo_model_path = "/Users/giuliovigano/Desktop/1-Giulio/Conference/NEW/1/runs/detect/runs/DS2_Military_Training_CPU/weights/best.pt"
        
        if os.path.exists(self.yolo_model_path):
            from ultralytics import YOLO
            self.yolo_model = YOLO(self.yolo_model_path)
            print(f"✅ YOLO caricato: {self.yolo_model_path}")
        else:
            print(f"❌ YOLO model non trovato")
            self.yolo_model = None
        
        # Class names
        self.class_names = [
            "camouflage_soldier", "weapon", "military_tank", "military_truck",
            "military_vehicle", "civilian", "soldier", "civilian_vehicle",
            "military_artillery", "trench", "military_aircraft", "military_warship"
        ]
        
        # Colori per visualizzazione
        self.colors = {
            'military': (0, 255, 0),
            'civilian': (255, 100, 0),
            'weapon': (0, 0, 255),
            'aircraft': (0, 100, 255),
            'warship': (255, 0, 255),
            'default': (255, 255, 0)
        }
        
        print("✅ Object Detection Module inizializzato")
    
    def detect_objects(self, image):
        """Detection degli oggetti nell'immagine"""
        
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
                        'confidence': float(confidences[i]),
                        'source': 'YOLO'
                    })
        
        return detections
    
    def visualize_detections(self, image, detections):
        """Visualizza le detections"""
        
        vis_image = image.copy()
        
        for detection in detections:
            bbox = detection['bbox']
            class_id = detection['class_id']
            confidence = detection['confidence']
            
            x1, y1, x2, y2 = map(int, bbox)
            class_name = self.class_names[class_id] if class_id < len(self.class_names) else f"class_{class_id}"
            
            # Colore in base alla classe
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
            
            # Bounding box spessa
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

class CompleteMilitaryPipeline:
    """Pipeline completa di military analysis"""
    
    def __init__(self):
        print("🚀 Inizializzazione Complete Military Pipeline...")
        
        self.scene_restoration = SceneRestorationModule()
        self.object_detection = ObjectDetectionModule()
        
        self.fps_counter = 0
        self.start_time = time.time()
        self.frame_count = 0
        
        print("✅ Complete Military Pipeline inizializzata")
    
    def process_frame(self, frame):
        """Processa un frame attraverso la pipeline completa"""
        
        self.frame_count += 1
        frame_start = time.time()
        
        print(f"\n📸 Processing Frame #{self.frame_count}")
        print(f"   Dimensioni: {frame.shape}")
        
        # Step 1: Scene Restoration
        print(f"🌫️ STEP 1: Scene Restoration")
        restored_frame = self.scene_restoration.process_frame(frame)
        
        # Step 2: Object Detection
        print(f"🎯 STEP 2: Object Detection")
        detections = self.object_detection.detect_objects(restored_frame)
        
        # Visualizzazione
        result_frame = self.object_detection.visualize_detections(restored_frame, detections)
        
        # FPS counter
        self.fps_counter += 1
        if self.fps_counter % 10 == 0:
            elapsed = time.time() - self.start_time
            fps = self.fps_counter / elapsed
            cv2.putText(result_frame, f"FPS: {fps:.1f}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Statistics
        processing_time = time.time() - frame_start
        
        print(f"✅ Frame #{self.frame_count} completato:")
        print(f"   Detections: {len(detections)}")
        print(f"   Processing time: {processing_time:.3f}s")
        
        for i, det in enumerate(detections):
            class_name = self.object_detection.class_names[det['class_id']] if det['class_id'] < len(self.object_detection.class_names) else f"class_{det['class_id']}"
            print(f"   {i+1}. {class_name} - conf: {det['confidence']:.3f}")
        
        return result_frame, detections, processing_time
    
    def process_video(self, video_path, output_path=None):
        """Processa un video completo"""
        
        print(f"\n🎬 Processamento video: {video_path}")
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"❌ Impossibile aprire il video: {video_path}")
            return
        
        # Video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"📊 Proprietà video:")
        print(f"   FPS: {fps}")
        print(f"   Risoluzione: {width}x{height}")
        print(f"   Frame totali: {total_frames}")
        
        # Setup video writer
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            print(f"💾 Output video: {output_path}")
        
        # Process frames
        frame_count = 0
        total_detections = 0
        total_processing_time = 0
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                
                # Process frame through pipeline
                result_frame, detections, processing_time = self.process_frame(frame)
                
                # Save frame
                if output_path:
                    out.write(result_frame)
                
                # Update statistics
                total_detections += len(detections)
                total_processing_time += processing_time
                
                # Show frame
                cv2.imshow('Complete Military Pipeline', result_frame)
                
                # Press 'q' to quit
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                
                # Progress indicator
                if frame_count % 30 == 0:
                    progress = (frame_count / total_frames) * 100
                    avg_fps = frame_count / (time.time() - self.start_time)
                    print(f"\n📈 Progress: {progress:.1f}% ({frame_count}/{total_frames})")
                    print(f"   FPS medio: {avg_fps:.1f}")
                    print(f"   Detections totali: {total_detections}")
                
        except KeyboardInterrupt:
            print(f"\n⚠️  Processamento interrotto dall'utente")
        
        finally:
            cap.release()
            if output_path:
                out.release()
            cv2.destroyAllWindows()
        
        # Final statistics
        if frame_count > 0:
            avg_processing_time = total_processing_time / frame_count
            avg_detections_per_frame = total_detections / frame_count
            total_time = time.time() - self.start_time
            
            print(f"\n" + "="*70)
            print(f"🎉 VIDEO PROCESSING COMPLETATO!")
            print(f"{'='*70}")
            print(f"📊 STATISTICHE FINALI:")
            print(f"   Frame processati: {frame_count}/{total_frames}")
            print(f"   Tempo totale: {total_time:.1f}s")
            print(f"   FPS medio: {frame_count/total_time:.1f}")
            print(f"   Detections totali: {total_detections}")
            print(f"   Media detections/frame: {avg_detections_per_frame:.1f}")
            print(f"   Tempo medio/frame: {avg_processing_time:.3f}s")
            
            if output_path:
                print(f"   Video salvato: {output_path}")
            
            print(f"{'='*70}")

# ==============================================================

def main():
    """Test completo della pipeline su video"""
    
    try:
        # Inizializza pipeline
        pipeline = CompleteMilitaryPipeline()
        
        # Video di test
        video_options = [
            "test.jpg",  # Immagine singola come fallback
            0,  # Webcam
            "input_video.mp4"  # File video
        ]
        
        print(f"\n🎯 Scegli input:")
        print("1. Immagine test (test.jpg)")
        print("2. Webcam live")
        print("3. File video (input_video.mp4)")
        print("4. Custom path")
        
        scelta = input("Scelta (1-4): ")
        
        if scelta == "1":
            # Test su immagine singola
            image_path = "test.jpg"
            if os.path.exists(image_path):
                print(f"\n🖼️ Test su immagine: {image_path}")
                
                frame = cv2.imread(image_path)
                result_frame, detections, processing_time = pipeline.process_frame(frame)
                
                # Salva risultato
                output_path = "complete_pipeline_result.jpg"
                cv2.imwrite(output_path, result_frame)
                
                print(f"✅ Risultato salvato: {output_path}")
                print(f"🎯 Detections: {len(detections)}")
                
                # Mostra risultato
                cv2.imshow('Complete Pipeline Result', result_frame)
                cv2.waitKey(0)
                cv2.destroyAllWindows()
            else:
                print(f"❌ Immagine non trovata: {image_path}")
        
        elif scelta == "2":
            # Webcam live
            print(f"\n📹 Avvio webcam live...")
            pipeline.process_video(0, "webcam_output.mp4")
        
        elif scelta == "3":
            # File video
            video_path = "input_video.mp4"
            if os.path.exists(video_path):
                print(f"\n🎬 Processamento video: {video_path}")
                pipeline.process_video(video_path, "output_video.mp4")
            else:
                print(f"❌ Video non trovato: {video_path}")
                print("💡 Suggerimento: inserisci un file video nella directory")
        
        elif scelta == "4":
            # Custom path
            custom_path = input("Inserisci path video/immagine: ")
            if os.path.exists(custom_path):
                if custom_path.lower().endswith(('.jpg', '.jpeg', '.png')):
                    # Immagine
                    frame = cv2.imread(custom_path)
                    result_frame, detections, processing_time = pipeline.process_frame(frame)
                    output_path = f"custom_pipeline_result.{Path(custom_path).suffix}"
                    cv2.imwrite(output_path, result_frame)
                    print(f"✅ Risultato salvato: {output_path}")
                else:
                    # Video
                    output_path = f"custom_output_{Path(custom_path).stem}.mp4"
                    pipeline.process_video(custom_path, output_path)
            else:
                print(f"❌ File non trovato: {custom_path}")
        
        else:
            print("Scelta non valida")
        
    except Exception as e:
        print(f"❌ Errore: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
