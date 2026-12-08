#!/usr/bin/env python3
"""
🚀 MILITARY PIPELINE TEST - CON MODELLI ADDESTRATI
Test completo della pipeline con YOLO e Transformer addestrati su DS2
"""

import os
import cv2
import numpy as np
import torch
import warnings
from pathlib import Path
import time

# FORZA CPU PER STABILITÀ
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '0'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['FORCE_CPU'] = '1'
warnings.filterwarnings("ignore")

print("\n" + "="*70)
print("🚀 MILITARY PIPELINE TEST - MODELLI ADDESTRATI")
print("Test completo con YOLO + Transformer su DS2")
print("="*70)

# ==============================================================

class YOLODetector:
    """YOLO Detector con modello addestrato"""
    
    def __init__(self):
        self.model_path = "/Users/giuliovigano/Desktop/1-Giulio/Conference/NEW/1/runs/detect/runs/DS2_Military_Training_CPU/weights/best.pt"
        
        if os.path.exists(self.model_path):
            from ultralytics import YOLO
            self.model = YOLO(self.model_path)
            print(f"✅ YOLO caricato: {self.model_path}")
        else:
            print(f"❌ YOLO model non trovato: {self.model_path}")
            self.model = None
    
    def detect(self, image):
        """Detection con YOLO"""
        if self.model is None:
            return []
        
        results = self.model(
            image, 
            conf=0.3,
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

class AdvancedTransformerDetector:
    """Advanced Transformer Detector con modello addestrato"""
    
    def __init__(self):
        self.model_path = "runs_transformer_advanced/DS2_Military_Transformer_Advanced/transformer_advanced_best.pth"
        
        if os.path.exists(self.model_path):
            # Import qui per evitare problemi
            import torch.nn as nn
            import torch.nn.functional as F
            
            # Definizione del modello (semplificata per test)
            class SimpleTransformer(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.features = nn.Sequential(
                        nn.Conv2d(3, 64, 3, stride=2, padding=1),
                        nn.ReLU(),
                        nn.Conv2d(64, 128, 3, stride=2, padding=1),
                        nn.ReLU(),
                        nn.Conv2d(128, 256, 3, stride=2, padding=1),
                        nn.ReLU(),
                        nn.AdaptiveAvgPool2d((1, 1))
                    )
                    self.classifier = nn.Sequential(
                        nn.Linear(256, 128),
                        nn.ReLU(),
                        nn.Linear(128, 12)
                    )
                    self.bbox_regressor = nn.Sequential(
                        nn.Linear(256, 128),
                        nn.ReLU(),
                        nn.Linear(128, 4)
                    )
                
                def forward(self, x):
                    features = self.features(x)
                    features = features.view(features.size(0), -1)
                    class_logits = self.classifier(features)
                    bbox_logits = self.bbox_regressor(features)
                    return class_logits, bbox_logits
            
            self.model = SimpleTransformer()
            self.model.load_state_dict(torch.load(self.model_path, map_location='cpu'))
            self.model.eval()
            print(f"✅ Advanced Transformer caricato: {self.model_path}")
        else:
            print(f"❌ Transformer model non trovato: {self.model_path}")
            self.model = None
    
    def detect(self, image):
        """Detection con Transformer"""
        if self.model is None:
            return []
        
        # Preprocess
        img = cv2.resize(image, (256, 256))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = torch.from_numpy(img).float() / 255.0
        img = img.permute(2, 0, 1).unsqueeze(0)
        
        with torch.no_grad():
            class_logits, bbox_logits = self.model(img)
        
        # Post-process
        class_probs = torch.softmax(class_logits, dim=-1)
        max_prob, pred_class = torch.max(class_probs, dim=-1)
        
        detections = []
        if max_prob.item() > 0.3:
            bbox = bbox_logits[0].tolist()
            h, w = image.shape[:2]
            
            x1 = max(0, int(bbox[0] * w))
            y1 = max(0, int(bbox[1] * h))
            x2 = min(w, int(bbox[2] * w))
            y2 = min(h, int(bbox[3] * h))
            
            if x2 > x1 and y2 > y1:
                detections.append({
                    'bbox': [x1, y1, x2, y2],
                    'class_id': int(pred_class.item()),
                    'confidence': float(max_prob.item()),
                    'source': 'Transformer'
                })
        
        return detections

class MilitaryPipeline:
    """Pipeline completa di detection militare"""
    
    def __init__(self):
        print("🚀 Inizializzazione Military Pipeline...")
        
        # Inizializza detector
        self.yolo_detector = YOLODetector()
        self.transformer_detector = AdvancedTransformerDetector()
        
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
        
        print("✅ Military Pipeline inizializzata")
    
    def process_image(self, image_path):
        """Processa un'immagine attraverso la pipeline"""
        
        print(f"\n📸 Processamento immagine: {image_path}")
        
        # Carica immagine
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"❌ Impossibile caricare: {image_path}")
            return None
        
        print(f"   Dimensioni: {image.shape}")
        
        # Detection con entrambi i modelli
        start_time = time.time()
        
        yolo_detections = self.yolo_detector.detect(image)
        transformer_detections = self.transformer_detector.detect(image)
        
        processing_time = time.time() - start_time
        
        print(f"   YOLO detections: {len(yolo_detections)}")
        print(f"   Transformer detections: {len(transformer_detections)}")
        print(f"   Processing time: {processing_time:.3f}s")
        
        # Fusion delle detections
        all_detections = yolo_detections + transformer_detections
        
        # Visualizzazione
        result_image = self.visualize_detections(image, all_detections)
        
        return result_image, all_detections, processing_time
    
    def visualize_detections(self, image, detections):
        """Visualizza le detections"""
        
        vis_image = image.copy()
        
        for detection in detections:
            bbox = detection['bbox']
            class_id = detection['class_id']
            confidence = detection['confidence']
            source = detection['source']
            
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
            
            # Bounding box
            cv2.rectangle(vis_image, (x1, y1), (x2, y2), color, 3)
            
            # Label
            label = f"{class_name} ({source}): {confidence:.2f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
            cv2.rectangle(vis_image, (x1, y1 - label_size[1] - 10), (x1 + label_size[0], y1), color, -1)
            cv2.putText(vis_image, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        return vis_image

# ==============================================================

def main():
    """Test completo della pipeline"""
    
    try:
        # Inizializza pipeline
        pipeline = MilitaryPipeline()
        
        # Test images
        test_images = [
            "test.jpg",
            "DS2/val/images/002684.jpg"
        ]
        
        print(f"\n🎯 Test su {len(test_images)} immagini...")
        
        total_detections = 0
        total_time = 0
        
        for i, img_path in enumerate(test_images):
            if not os.path.exists(img_path):
                print(f"⚠️  Immagine non trovata: {img_path}")
                continue
            
            print(f"\n--- Test {i+1}/{len(test_images)} ---")
            
            # Processa immagine
            result, detections, processing_time = pipeline.process_image(img_path)
            
            if result is not None:
                # Salva risultato
                output_path = f"military_pipeline_result_{i+1}.jpg"
                cv2.imwrite(output_path, result)
                
                print(f"✅ Risultato salvato: {output_path}")
                print(f"🎯 Detections trovate: {len(detections)}")
                
                for j, det in enumerate(detections):
                    class_name = pipeline.class_names[det['class_id']] if det['class_id'] < len(pipeline.class_names) else f"class_{det['class_id']}"
                    print(f"   {j+1}. {class_name} ({det['source']}) - conf: {det['confidence']:.3f}")
                
                total_detections += len(detections)
                total_time += processing_time
        
        print(f"\n" + "="*70)
        print(f"🎉 PIPELINE TEST COMPLETATO!")
        print(f"📊 Statistiche finali:")
        print(f"   Immagini processate: {len([img for img in test_images if os.path.exists(img)])}")
        print(f"   Detections totali: {total_detections}")
        print(f"   Tempo medio per immagine: {total_time/max(1, len([img for img in test_images if os.path.exists(img)])):.3f}s")
        print(f"   Performance: {'OTTIMA' if total_detections > 0 else 'Da migliorare'}")
        print("="*70)
        
    except Exception as e:
        print(f"❌ Errore nel test: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
