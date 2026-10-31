#!/usr/bin/env python3
"""
🎯 MILITARY OBJECT DETECTION - YOLO TRAINING SU DS2
Versione stabile per MacBook Pro M4 Pro - bypass crash MPS/Metal
"""

import os
import cv2
import numpy as np
import shutil
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

# FORZA CPU PER STABILITÀ ASSOLUTA
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '0'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['FORCE_CPU'] = '1'

# ==============================================================
# 🎯 CONFIGURAZIONE TRAINING
# ==============================================================

# Dataset paths
DS2_PATH = "DS2"
YOLO_WEIGHTS = "yolov8s.pt"
YOLO_PROJECT = "runs"
YOLO_NAME = "DS2_Military_Training_CPU"

# Training parameters CPU-optimized
EPOCHS = 25
BATCH_SIZE = 4  # Batch piccola per CPU
IMG_SIZE = 416  # Immagini più piccole per CPU
LEARNING_RATE = 0.01

print("\n" + "="*70)
print("🎯 MILITARY OBJECT DETECTION - YOLO TRAINING")
print("Source Dataset: DS2")
print("Training YOLO to detect 12 military object classes")
print("💻 FORCED CPU MODE - NO CRASH!")
print("="*70)

# ==============================================================

def verify_dataset():
    """Verifica che il dataset DS2 sia completo"""
    
    print("\n📂 Verifying DS2 dataset...")
    
    required_paths = [
        Path(DS2_PATH),
        Path(DS2_PATH) / "train" / "images",
        Path(DS2_PATH) / "train" / "labels", 
        Path(DS2_PATH) / "val" / "images",
        Path(DS2_PATH) / "val" / "labels",
        Path(DS2_PATH) / "military_dataset.yaml"
    ]
    
    all_good = True
    for path in required_paths:
        if path.exists():
            print(f"✅ {path}")
        else:
            print(f"❌ {path} - MISSING!")
            all_good = False
    
    # Conta i file
    if all_good:
        train_images_path = Path(DS2_PATH) / "train" / "images"
        train_labels_path = Path(DS2_PATH) / "train" / "labels"
        val_images_path = Path(DS2_PATH) / "val" / "images"
        val_labels_path = Path(DS2_PATH) / "val" / "labels"
        
        train_jpg = list(train_images_path.glob("*.jpg"))
        train_png = list(train_images_path.glob("*.png"))
        train_images = len(train_jpg) + len(train_png)
        train_labels = len(list(train_labels_path.glob("*.txt")))
        
        val_jpg = list(val_images_path.glob("*.jpg"))
        val_png = list(val_images_path.glob("*.png"))
        val_images = len(val_jpg) + len(val_png)
        val_labels = len(list(val_labels_path.glob("*.txt")))
        
        print(f"\n📊 Dataset Statistics:")
        print(f"  Training images: {train_images}")
        print(f"  Training labels: {train_labels}")
        print(f"  Validation images: {val_images}")
        print(f"  Validation labels: {val_labels}")
        
        if train_images > 0 and train_labels > 0 and val_images > 0 and val_labels > 0:
            print("✅ Dataset is usable for training")
            return True
        else:
            print("⚠️  Dataset has insufficient data")
            return False
    
    return False

def train_yolo_on_ds2():
    """Training YOLO su dataset DS2"""
    
    print("\n🎯 Step 1: YOLO Training on DS2")
    print("="*60)
    print("Training YOLOv8 to detect military objects")
    
    # Verifica dataset
    if not verify_dataset():
        print("❌ Dataset verification failed")
        return False
    
    try:
        # Import YOLO
        from ultralytics import YOLO
        
        # Carica modello base
        model = YOLO(YOLO_WEIGHTS)
        print(f"✅ YOLO model loaded: {YOLO_WEIGHTS}")
        
        # Configurazione ottimizzata CPU
        training_config = {
            'data': f"{DS2_PATH}/military_dataset.yaml",
            'epochs': EPOCHS,
            'imgsz': IMG_SIZE,
            'batch': BATCH_SIZE,
            'device': 'cpu',  # FORZA CPU
            'workers': 1,     # 1 worker per CPU
            'project': YOLO_PROJECT,
            'name': YOLO_NAME,
            'exist_ok': True,
            'cache': False,    # Disabilitato cache per stabilità
            'verbose': True,
            'save_period': 5,
            'plots': True,
            'rect': False,
            'augment': True,
            'lr0': LEARNING_RATE,
            'lrf': 0.01,
            'momentum': 0.937,
            'weight_decay': 0.0005,
            'warmup_epochs': 3,
            'patience': 10,
            'amp': False,     # Disabilitato per CPU
            'multi_scale': False,
            'conf': 0.25,
            'iou': 0.7,
            'max_det': 100,
        }
        
        print(f"\n🚀 Starting YOLO training:")
        print(f"  Epochs: {EPOCHS}")
        print(f"  Batch size: {BATCH_SIZE}")
        print(f"  Learning rate: {LEARNING_RATE}")
        print(f"  Device: CPU (forced)")
        print(f"  Image size: {IMG_SIZE}x{IMG_SIZE}")
        print(f"  Expected time: ~4-6 hours on CPU")
        
        # Avvia training
        results = model.train(**training_config)
        
        print(f"\n✅ YOLO training completed!")
        print(f"Model saved: {results.save_dir}")
        
        return True
        
    except Exception as e:
        print(f"❌ Training error: {e}")
        import traceback
        traceback.print_exc()
        return False

def create_live_detection_system():
    """Crea sistema live detection basato su YOLO"""
    
    print("\n🎯 Step 2: Creating Live Detection System")
    print("="*50)
    
    # Path del modello addestrato
    model_path = "/Users/giuliovigano/Desktop/1-Giulio/Conference/NEW/1/runs/detect/runs/DS2_Military_Training_CPU/weights/best.pt"
    
    if not os.path.exists(model_path):
        print(f"❌ Trained model not found: {model_path}")
        return False
    
    # Crea sistema live detection
    sistema_code = f'''#!/usr/bin/env python3
"""
🎯 MILITARY OBJECT LIVE DETECTION SYSTEM
Basato su YOLO addestrato su DS2
"""

import os
import cv2
import numpy as np
from ultralytics import YOLO
import time

# Forza CPU per stabilità
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '0'
os.environ['CUDA_VISIBLE_DEVICES'] = ''

class MilitaryDetectionSystem:
    """Sistema completo di detection per oggetti militari"""
    
    def __init__(self):
        print("🚀 Avvio Sistema Detection Oggetti Militari...")
        
        # Carica modello addestrato
        self.model = YOLO('{model_path}')
        print(f"✅ Modello caricato: {{model_path}}")
        
        # Classi militari
        self.class_names = {{
            0: "camouflage_soldier",
            1: "weapon", 
            2: "military_tank",
            3: "military_truck",
            4: "military_vehicle",
            5: "civilian",
            6: "soldier",
            7: "civilian_vehicle",
            8: "military_artillery",
            9: "trench",
            10: "military_aircraft",
            11: "military_warship"
        }}
        
        # Colori per visualizzazione
        self.colors = {{
            'military': (0, 255, 0),      # Verde
            'civilian': (255, 100, 0),    # Arancione
            'weapon': (0, 0, 255),        # Rosso
            'aircraft': (0, 100, 255),    # Azzurro
            'warship': (255, 0, 255),    # Magenta
            'default': (255, 255, 0)    # Giallo
        }}
        
        # Parametri
        self.confidence_threshold = 0.3
        self.iou_threshold = 0.45
        self.device = 'cpu'  # FORZA CPU
        self.fps_counter = 0
        self.start_time = time.time()
        
        print("🎯 Sistema pronto per detection!")
        print("📹 In attesa di input video da drone...")
        
    def process_frame(self, frame):
        """Processa un singolo frame per detection"""
        
        # Detection con modello
        results = self.model(
            frame, 
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            device=self.device,
            verbose=False
        )
        
        detections = []
        
        for result in results:
            if result.boxes is not None:
                boxes = result.boxes.xyxy.cpu().numpy()
                confidences = result.boxes.conf.cpu().numpy()
                class_ids = result.boxes.cls.cpu().numpy().astype(int)
                
                for i in range(len(boxes)):
                    class_id = int(class_ids[i])
                    class_name = self.class_names.get(class_id, f"oggetto_{{class_id}}")
                    
                    detection = {{
                        'bbox': boxes[i].tolist(),
                        'class_id': class_id,
                        'confidence': float(confidences[i]),
                        'class_name': class_name,
                        'timestamp': time.time()
                    }}
                    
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
            label = f"{{class_name}}: {{confidence:.2f}}"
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
            cv2.putText(vis_frame, f"FPS: {{fps:.1f}} (CPU)", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        return vis_frame
    
    def run_live_detection(self, source=0):
        """Avvia live detection da camera o video"""
        
        print(f"📹 Avvio live detection da source: {{source}}")
        
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            print("❌ Impossibile aprire source video")
            return
        
        print("🎯 Live detection attiva! Premi 'q' per uscire.")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Processa frame
            detections = self.process_frame(frame)
            
            # Visualizza risultati
            vis_frame = self.visualize_detections(frame, detections)
            
            # Mostra frame
            cv2.imshow('Military Detection System - CPU', vis_frame)
            
            # ESC per uscire
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        print("🛑 Live detection terminata")
    
    def test_image(self, image_path):
        """Test su immagine fissa"""
        
        print(f"🖼️ Test su immagine: {{image_path}}")
        
        if not os.path.exists(image_path):
            print(f"❌ Immagine non trovata: {{image_path}}")
            return
        
        # Carica immagine
        frame = cv2.imread(image_path)
        if frame is None:
            print(f"❌ Impossibile caricare immagine: {{image_path}}")
            return
        
        # Processa
        detections = self.process_frame(frame)
        vis_frame = self.visualize_detections(frame, detections)
        
        # Salva risultato
        output_path = f"military_detection_result_{{os.path.basename(image_path)}}"
        cv2.imwrite(output_path, vis_frame)
        
        print(f"✅ Test completato! Salvato in: {{output_path}}")
        print(f"🎯 Oggetti rilevati: {{len(detections)}}")
        
        for i, det in enumerate(detections):
            print(f"   {{i+1}}. {{det['class_name']}} (conf: {{det['confidence']:.3f}})")

def main():
    """Funzione principale"""
    
    sistema = MilitaryDetectionSystem()
    
    print("\\n" + "="*60)
    print("🎯 MILITARY OBJECT DETECTION SYSTEM - PRONTO!")
    print("🎯 Funzionalità attive:")
    print("   ✅ YOLO addestrato su DS2")
    print("   ✅ Detection 12 classi militari")
    print("   ✅ Bounding box in tempo reale")
    print("   ✅ FPS counter e performance")
    print("   ✅ Supporto input da drone")
    print("   👓 Pronto per head-up display AR")
    print("   💻 Modalità CPU stabile")
    print("="*60)
    
    # Menu opzioni
    print("\\n📋 Scegli modalità:")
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
'''
    
    # Salva il sistema
    with open('military_detection_system.py', 'w') as f:
        f.write(sistema_code)
    
    print("✅ Sistema live detection creato: military_detection_system.py")
    
    # Rendi eseguibile
    os.chmod('military_detection_system.py', 0o755)
    
    return True

# ==============================================================

if __name__ == "__main__":
    import time
    start_time = time.time()
    
    try:
        print("🛑 Stopping any active processes...")
        os.system("pkill -f 'python.*yolo' 2>/dev/null || true")
        os.system("pkill -f 'ultralytics' 2>/dev/null || true")
        
        # Step 1: Training YOLO su DS2
        if train_yolo_on_ds2():
            # Step 2: Creazione sistema live detection
            if create_live_detection_system():
                print("\n🎉 SISTEMA COMPLETATO!")
        
        total_time = time.time() - start_time
        print(f"\n🎯 MILITARY DETECTION SYSTEM COMPLETED!")
        print(f"Total time: {total_time/3600:.1f} hours")
        print(f"Trained model: {YOLO_PROJECT}/{YOLO_NAME}/weights/best.pt")
        print(f"Live system: military_detection_system.py")
        
    except KeyboardInterrupt:
        print(f"\n⚠️  System interrupted")
    except Exception as e:
        print(f"\n❌ System error: {e}")
        import traceback
        traceback.print_exc()
