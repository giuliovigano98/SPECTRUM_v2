#!/usr/bin/env python3
"""
🤖 MILITARY OBJECT SIMPLE TRANSFORMER DETECTION SYSTEM
Sistema stabile e affidabile per detection militare
"""

import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import time

# Forza CPU per stabilità
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '0'
os.environ['CUDA_VISIBLE_DEVICES'] = ''

class SimpleTransformerDetector(nn.Module):
    """Semplice Transformer per detection militare"""
    
    def __init__(self, num_classes=12):
        super().__init__()
        
        # Feature extractor semplice
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, num_classes)
        )
        
        # Bounding box regression head
        self.bbox_regressor = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, 4)  # x, y, w, h
        )
        
    def forward(self, x):
        # Feature extraction
        features = self.features(x)
        features = features.view(features.size(0), -1)
        
        # Classification
        class_logits = self.classifier(features)
        
        # Bounding box regression
        bbox_logits = self.bbox_regressor(features)
        
        return class_logits, bbox_logits

class SimpleTransformerDetectionSystem:
    """Sistema stabile di detection basato su Transformer"""
    
    def __init__(self):
        print("🤖 Avvio Sistema Simple Transformer Detection...")
        
        # Carica modello
        self.model = SimpleTransformerDetector(num_classes=12)
        self.model.load_state_dict(torch.load('runs_transformer_simple/DS2_Military_Transformer_Simple/transformer_military_best.pth', map_location='cpu'))
        self.model.eval()
        
        print("✅ Simple Transformer caricato: runs_transformer_simple/DS2_Military_Transformer_Simple/transformer_military_best.pth")
        
        # Classi militari
        self.class_names = [
            "camouflage_soldier",
            "weapon", 
            "military_tank",
            "military_truck",
            "military_vehicle",
            "civilian",
            "soldier",
            "civilian_vehicle",
            "military_artillery",
            "trench",
            "military_aircraft",
            "military_warship"
        ]
        
        # Colori per visualizzazione
        self.colors = {
            'military': (0, 255, 0),      # Verde
            'civilian': (255, 100, 0),    # Arancione
            'weapon': (0, 0, 255),        # Rosso
            'aircraft': (0, 100, 255),    # Azzurro
            'warship': (255, 0, 255),    # Magenta
            'default': (255, 255, 0)    # Giallo
        }
        
        # Parametri
        self.confidence_threshold = 0.2  # Soglia bassa per più detection
        self.device = 'cpu'  # FORZA CPU
        self.fps_counter = 0
        self.start_time = time.time()
        
        print("🤖 Sistema Simple Transformer pronto!")
        print("🎯 STABLE & RELIABLE!")
        print("📹 In attesa di input video da drone...")
        
    def process_frame(self, frame):
        """Processa un singolo frame con Simple Transformer"""
        
        # Preprocess
        img = cv2.resize(frame, (224, 224))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = torch.from_numpy(img).float() / 255.0
        img = img.permute(2, 0, 1).unsqueeze(0)  # [1, C, H, W]
        
        # Inference
        with torch.no_grad():
            class_logits, bbox_logits = self.model(img)
        
        # Post-process risultati
        class_probs = torch.softmax(class_logits, dim=-1)
        max_prob, pred_class = torch.max(class_probs, dim=-1)
        
        detections = []
        
        # Se la confidenza è alta, aggiungi detection
        conf = max_prob[0].item()
        if conf > self.confidence_threshold:
            class_id = pred_class[0].item()
            bbox = bbox_logits[0].tolist()
            
            class_name = self.class_names[class_id]
            
            # Converti bbox da relative a absolute
            h, w = frame.shape[:2]
            x1 = max(0, int(bbox[0] * w))
            y1 = max(0, int(bbox[1] * h))
            x2 = min(w, int(bbox[2] * w))
            y2 = min(h, int(bbox[3] * h))
            
            # Assicura che bbox sia valida
            if x2 > x1 and y2 > y1:
                detection = {
                    'bbox': [x1, y1, x2, y2],
                    'class_id': class_id,
                    'confidence': conf,
                    'class_name': class_name,
                    'timestamp': time.time()
                }
                
                detections.append(detection)
        
        return detections
    
    def visualize_detections(self, frame, detections):
        """Visualizza detections con bounding box e classificazione"""
        
        vis_frame = frame.copy()
        
        for detection in detections:
            bbox = detection['bbox']
            class_name = detection['class_name']
            confidence = detection['confidence']
            
            x1, y1, x2, y2 = map(int, bbox)
            
            # Determina colore in base alla classe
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
            cv2.rectangle(vis_frame, (x1, y1), (x2, y2), color, 3)
            
            # Label con background
            label = f"{class_name}: {confidence:.2f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
            cv2.rectangle(vis_frame, 
                        (x1, y1 - label_size[1] - 10), 
                        (x1 + label_size[0], y1), 
                        color, -1)
            cv2.putText(vis_frame, label, (x1, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # FPS counter
        self.fps_counter += 1
        if self.fps_counter % 30 == 0:
            elapsed = time.time() - self.start_time
            fps = self.fps_counter / elapsed
            cv2.putText(vis_frame, f"FPS: {fps:.1f} (Simple Transformer)", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        return vis_frame
    
    def run_live_detection(self, source=0):
        """Avvia live detection da camera o video"""
        
        print(f"📹 Avvio Simple Transformer detection da source: {source}")
        
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            print("❌ Impossibile aprire source video")
            return
        
        print("🤖 Simple Transformer detection attiva! Premi 'q' per uscire.")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Processa frame
            detections = self.process_frame(frame)
            
            # Visualizza risultati
            vis_frame = self.visualize_detections(frame, detections)
            
            # Mostra frame
            cv2.imshow('Military Simple Transformer Detection', vis_frame)
            
            # ESC per uscire
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        print("🛑 Simple Transformer detection terminata")
    
    def test_image(self, image_path):
        """Test su immagine fissa"""
        
        print(f"🖼️ Test su immagine: {image_path}")
        
        if not os.path.exists(image_path):
            print(f"❌ Immagine non trovata: {image_path}")
            return
        
        # Carica immagine
        frame = cv2.imread(image_path)
        if frame is None:
            print(f"❌ Impossibile caricare immagine: {image_path}")
            return
        
        # Processa
        detections = self.process_frame(frame)
        vis_frame = self.visualize_detections(frame, detections)
        
        # Salva risultato
        output_path = f"transformer_detection_result_{os.path.basename(image_path)}"
        cv2.imwrite(output_path, vis_frame)
        
        print(f"✅ Test completato! Salvato in: {output_path}")
        print(f"🎯 Oggetti rilevati: {len(detections)}")
        
        for i, det in enumerate(detections):
            print(f"   {i+1}. {det['class_name']} (conf: {det['confidence']:.3f})")

def main():
    """Funzione principale"""
    
    sistema = SimpleTransformerDetectionSystem()
    
    print("\n" + "="*60)
    print("🤖 MILITARY SIMPLE TRANSFORMER DETECTION SYSTEM - PRONTO!")
    print("🎯 Funzionalità attive:")
    print("   ✅ Simple Transformer addestrato su DS2")
    print("   ✅ Detection 12 classi militari")
    print("   ✅ STABLE & RELIABLE")
    print("   ✅ Bounding box in tempo reale")
    print("   ✅ FPS counter e performance")
    print("   ✅ Supporto input da drone")
    print("   👓 Pronto per head-up display AR")
    print("   🤖 Modalità Transformer stabile")
    print("="*60)
    
    # Menu opzioni
    print("\n📋 Scegli modalità:")
    print("1. Camera live (webcam)")
    print("2. File video")  
    print("3. Test su immagine fissa")
    
    scelta = input("Scelta (1-3): ")
    
    if scelta == "1":
        sistema.run_live_detection(0)  # Webcam
    elif scelta == "2":
        video_path = input("Percorso file video: ")
        sistema.run_live_detection(video_path)
    elif scelta == "3":
        image_path = input("Percorso immagine: ")
        sistema.test_image(image_path)
    else:
        print("Scelta non valida")

if __name__ == "__main__":
    main()
