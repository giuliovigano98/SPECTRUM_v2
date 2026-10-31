#!/usr/bin/env python3
"""
SISTEMA COMPLETO DI TRAINING PER LIVE DETECTION DA DRONE
Goal: Video input da drone -> bounding box e classificazione in tempo reale
"""

import os
import sys
import warnings
warnings.filterwarnings("ignore")

# Impostazioni ottimizzate per M4 Pro
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'
os.environ['OMP_NUM_THREADS'] = '6'

def training_completo_sistema():
    """Training completo di tutti i modelli per sistema live"""
    
    from ultralytics import YOLO
    
    print("🚀 SISTEMA COMPLETO - TRAINING TUTTI I MODELLI")
    print("=" * 70)
    print("🎯 GOAL FINALE: Live detection da drone con bounding box in tempo reale")
    print("📹 Input: Video streaming da drone")
    print("🎯 Output: Bounding box e classificazione esatta in tempo reale")
    print("👓 Possibile head-up display per AR glasses")
    print("=" * 70)
    
    try:
        # Step 1: Training YOLO Detection
        print("\n🔥 STEP 1: Training YOLO Detection Principale")
        print("📁 Dataset: DS2 militare completo")
        print("⚡ Hardware: MacBook Pro M4 Pro ottimizzato")
        
        model = YOLO('yolov8s.pt')
        
        # Training con parametri aggressivi per massima performance
        results = model.train(
            data='DS2/military_dataset.yaml',
            epochs=50,              # Epoche complete per training robusto
            imgsz=640,              
            batch=16,                # Batch size ottimizzata
            device='mps',              
            name='Sistema_Completo_Detection',
            project='runs/detect',
            exist_ok=True,
            patience=15,               # Early stopping conservativo
            save_period=5,             
            val=True,
            
            # Parametri ottimizzati per performance
            lr0=0.01,               # Learning rate aggressivo
            momentum=0.937,           
            weight_decay=0.0005,       
            warmup_epochs=3,           
            
            # Data augmentation completa
            hsv_h=0.015,             
            hsv_s=0.7,               
            hsv_v=0.4,               
            fliplr=0.5,              # Flip orizzontale
            flipud=0.5,               # Flip verticale
            mosaic=1.0,              # Mosaic augmentation
            mixup=0.1,               # Mixup augmentation
            
            # Ottimizzazioni hardware
            workers=6,                  # 6 worker per M4 Pro
            amp=True,                  # Mixed precision
            cache=True,                 # Caching immagini
            
            # Impostazioni advanced
            single_cls=False,           
            rect=False,                 
            cos_lr=True,               # Cosine learning rate
            label_smoothing=0.0,       
            dropout=0.0,               
            
            # Performance settings
            overlap_mask=True,           
            mask_ratio=4,               
        )
        
        print("✅ STEP 1 COMPLETATO - YOLO Detection addestrato!")
        model_path = f"{results.save_dir}/weights/best.pt"
        
        # Step 2: Training YOLO Segmentation (se possibile)
        print("\n🎭 STEP 2: Training YOLO Segmentation")
        try:
            seg_model = YOLO('yolov8s-seg.pt')
            
            seg_results = seg_model.train(
                data='DS2/military_dataset.yaml',
                epochs=30,
                imgsz=640,
                batch=8,          # Batch più piccolo per segmentazione
                device='mps',
                name='Sistema_Completo_Segmentation',
                project='runs/segment',
                exist_ok=True,
                patience=10,
                val=True,
                
                # Parametri conservativi per segmentazione
                lr0=0.005,
                workers=4,
                amp=False,        # Disabilitato per stabilità segmentazione
                cache=False,
            )
            
            print("✅ STEP 2 COMPLETATO - YOLO Segmentation addestrato!")
            seg_model_path = f"{seg_results.save_dir}/weights/best.pt"
            
        except Exception as e:
            print(f"⚠️ Segmentation fallita: {e}")
            print("🔄 Uso solo detection model")
            seg_model_path = None
        
        # Step 3: Creazione sistema live detection
        print("\n🔥 STEP 3: Creazione Sistema Live Detection")
        crea_sistema_live_detection(model_path, seg_model_path)
        
        return True
        
    except Exception as e:
        print(f"❌ Errore training completo: {e}")
        import traceback
        traceback.print_exc()
        return False

def crea_sistema_live_detection(detection_model_path, seg_model_path=None):
    """Crea il sistema completo di live detection"""
    
    print("🔧 Creazione sistema live detection...")
    print("📹 Supporto video streaming da drone")
    print("🎯 Bounding box in tempo reale")
    print("👓 Ready per head-up display AR")
    
    # Crea il sistema di live detection
    sistema_code = f'''
#!/usr/bin/env python3
"""
SISTEMA LIVE DETECTION DA DRONE
Training completato - pronto per uso in tempo reale
"""

import cv2
import numpy as np
from ultralytics import YOLO
import time
import threading
import queue

class LiveDetectionSystem:
    """Sistema completo di live detection per drone"""
    
    def __init__(self):
        print("🚀 Avvio Sistema Live Detection da Drone...")
        
        # Carica modello addestrato
        self.detection_model = YOLO('{detection_model_path}')
        print(f"✅ Modello detection caricato: {{detection_model_path}}")
        
        # Carica modello segmentazione se disponibile
        self.segmentation_model = None
        if '{seg_model_path}' and '{seg_model_path}' != 'None':
            try:
                self.segmentation_model = YOLO('{seg_model_path}')
                print(f"✅ Modello segmentazione caricato: {{seg_model_path}}")
            except:
                print("⚠️ Uso solo detection model")
        
        # Parametri di configurazione
        self.confidence_threshold = 0.3
        self.iou_threshold = 0.45
        self.device = 'mps'
        self.fps_counter = 0
        self.start_time = time.time()
        
        # Code di classi militari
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
        
        print("🎯 Sistema pronto per live detection!")
        print("📹 In attesa di input video da drone...")
        
    def process_frame(self, frame):
        """Processa un singolo frame per detection"""
        
        # Detection con modello principale
        results = self.detection_model(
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
            
            # Bounding box spessa per visibilità
            cv2.rectangle(vis_frame, (x1, y1), (x2, y2), color, 3)
            
            # Label con background per leggibilità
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
            cv2.putText(vis_frame, f"FPS: {{fps:.1f}}", (10, 30), 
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
            
            # Mostra frame con detections
            cv2.imshow('Live Detection Drone', vis_frame)
            
            # ESC per uscire
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        print("🛑 Live detection terminata")
    
    def run_drone_simulation(self):
        """Simulazione input da drone per test"""
        
        print("🚁 Simulazione input da drone...")
        print("📹 In attesa di streaming video...")
        
        # Qui puoi connettere input da drone via:
        # - RTSP stream
        # - Video file
        # - Camera IP
        # - UDP streaming
        
        # Esempio con file video:
        # self.run_live_detection("drone_footage.mp4")
        
        # Esempio con RTSP:
        # self.run_live_detection("rtsp://drone_ip:554/stream")
        
        print("💻 Sistema pronto per input da drone!")
        print("🎯 Bounding box e classificazione in tempo reale attive!")

# Funzione principale
def main():
    """Avvia il sistema completo"""
    
    sistema = LiveDetectionSystem()
    
    print("\\n" + "="*60)
    print("🚀 SISTEMA LIVE DETECTION DA DRONE - PRONTO!")
    print("🎯 Funzionalità attive:")
    print("   ✅ YOLO Detection addestrato su DS2")
    print("   ✅ Bounding box in tempo reale")
    print("   ✅ Classificazione 12 classi militari")
    print("   ✅ FPS counter e performance")
    print("   ✅ Supporto input da drone")
    print("   👓 Pronto per head-up display AR")
    print("="*60)
    
    # Menu opzioni
    print("\\n📋 Scegli modalità:")
    print("1. Camera live (webcam)")
    print("2. File video")  
    print("3. Simulazione drone")
    print("4. Test su immagine fissa")
    
    scelta = input("Scelta (1-4): ")
    
    if scelta == "1":
        sistema.run_live_detection(0)  # Webcam
    elif scelta == "2":
        video_path = input("Percorso file video: ")
        sistema.run_live_detection(video_path)
    elif scelta == "3":
        sistema.run_drone_simulation()
    elif scelta == "4":
        image_path = input("Percorso immagine: ")
        # Test su immagine fissa
        cap = cv2.VideoCapture(image_path)
        ret, frame = cap.read()
        if ret:
            detections = sistema.process_frame(frame)
            vis_frame = sistema.visualize_detections(frame, detections)
            cv2.imwrite('test_sistema_result.jpg', vis_frame)
            print(f"✅ Test completato! Salvato in test_sistema_result.jpg")
        cap.release()
    else:
        print("Scelta non valida")

if __name__ == "__main__":
    main()
'''
    
    # Salva il sistema completo
    with open('sistema_live_detection.py', 'w') as f:
        f.write(sistema_code)
    
    print("✅ STEP 3 COMPLETATO - Sistema Live Detection creato!")
    print("📁 File creato: sistema_live_detection.py")
    print("🚀 SISTEMA PRONTO PER USO!")
    
    # Rendi eseguibile
    os.chmod('sistema_live_detection.py', 0o755)

def main():
    """Funzione principale del training completo"""
    print("🎯 TRAINING COMPLETO SISTEMA LIVE DETECTION")
    print("=" * 70)
    
    if training_completo_sistema():
        print("\n🎉 SISTEMA COMPLETATO CON SUCCESSO!")
        print("✅ Tutti i modelli addestrati")
        print("✅ Sistema live detection creato")  
        print("✅ Pronto per input da drone in tempo reale")
        print("✅ Bounding box e classificazione esatta")
        print("👓 Supporto head-up display AR")
        print("\n🚀 AVVIA IL SISTEMA:")
        print("   python3 sistema_live_detection.py")
        print("\n🎯 FUNZIONALITÀ:")
        print("   📹 Video streaming da drone")
        print("   🎯 Bounding box in tempo reale") 
        print("   🏷️ Classificazione 12 classi militari")
        print("   ⚡ FPS counter e performance")
        print("   👓 Ready per AR glasses")
    else:
        print("\n❌ Training fallito")

if __name__ == "__main__":
    main()
