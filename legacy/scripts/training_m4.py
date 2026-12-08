#!/usr/bin/env python3
"""
Training YOLO ottimizzato per MacBook Pro M4 Pro
Sfrutta al massimo le capacità della Apple Silicon
"""

import os
import warnings
warnings.filterwarnings("ignore")

# Ottimizzazioni specifiche per M4 Pro
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'  # Fallback CPU per ops non supportate
os.environ['PYTORCH_MPS_HIGH_WATERMARK_RATIO'] = '0.0'  # Massima memoria MPS
os.environ['OMP_NUM_THREADS'] = '8'  # Thread ottimizzati per M4 Pro

def training_ottimizzato_m4():
    """Training YOLO ottimizzato per MacBook Pro M4 Pro"""
    
    from ultralytics import YOLO
    
    print("🚀 TRAINING YOLO OTTIMIZZATO - MacBook Pro M4 Pro")
    print("=" * 60)
    print("💻 Ottimizzazioni hardware attive:")
    print("   ⚡ Apple Silicon MPS con fallback CPU")
    print("   🧠 8 thread paralleli")
    print("   💾 Massima utilizzazione memoria")
    print("   🎯 Batch size ottimizzato")
    print("=" * 60)
    
    # Carica modello base
    model = YOLO('yolov8s.pt')
    
    try:
        # Training con ottimizzazioni M4 Pro
        results = model.train(
            data='DS2/military_dataset.yaml',
            epochs=25,           # Epoche ottimizzate
            imgsz=640,           # Dimensioni standard
            batch=16,             # Batch size ottimizzato per M4 Pro
            device='mps',          # Apple Silicon GPU
            name='DS2_M4_Optimized',
            project='runs/detect',
            exist_ok=True,
            patience=8,            # Early stopping intelligente
            save_period=5,         # Salvataggi frequenti
            val=True,
            
            # Ottimizzazioni specifiche
            lr0=0.001,           # Learning rate ottimizzato
            momentum=0.937,        # Momentum standard
            weight_decay=0.0005,    # Regularizzazione
            warmup_epochs=3,       # Warmup graduale
            
            # Data augmentation ottimizzata
            hsv_h=0.015,          # Hue augmentation
            hsv_s=0.7,            # Saturation augmentation  
            hsv_v=0.4,            # Value augmentation
            
            # Ottimizzazioni performance
            workers=8,              # 8 worker per M4 Pro
            amp=True,               # Mixed precision
            cache=True,             # Caching immagini
            
            # Hardware optimizations
            single_cls=False,        # Multi-class detection
            rect=False,             # No rectangular training
            cos_lr=True,            # Cosine learning rate
            label_smoothing=0.0,    # No label smoothing
            dropout=0.0,            # No dropout
            
            # M4 Pro specific
            overlap_mask=True,       # Mask overlap per segmentazione
            mask_ratio=4,           # Mask ratio
        )
        
        print("✅ TRAINING COMPLETATO CON SUCCESSO!")
        print(f"📁 Modello salvato in: {results.save_dir}")
        print(f"🎯 Performance ottimizzata per MacBook Pro M4 Pro")
        
        return True
        
    except Exception as e:
        print(f"❌ Errore durante training: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_modello_addestrato():
    """Test del modello appena addestrato"""
    try:
        from ultralytics import YOLO
        
        print("\n🧪 TEST DEL MODELLO ADDESTRATO")
        print("=" * 40)
        
        # Carica il modello appena addestrato
        model_path = "runs/detect/DS2_M4_Optimized/weights/best.pt"
        
        if not os.path.exists(model_path):
            print(f"❌ Modello non trovato: {model_path}")
            return False
        
        model = YOLO(model_path)
        print(f"✅ Modello caricato: {model_path}")
        
        # Test sulla tua immagine
        image_path = "test.jpg"
        if not os.path.exists(image_path):
            print(f"❌ Immagine non trovata: {image_path}")
            return False
        
        print(f"🔍 Test su: {image_path}")
        
        # Inferenza con MPS
        results = model(
            image_path,
            conf=0.15,  # Soglia moderata
            iou=0.45,
            device='mps',
            verbose=False
        )
        
        # Processa risultati
        import cv2
        image = cv2.imread(image_path)
        detections = []
        
        for result in results:
            if result.boxes is not None:
                boxes = result.boxes.xyxy.cpu().numpy()
                confidences = result.boxes.conf.cpu().numpy()
                class_ids = result.boxes.cls.cpu().numpy().astype(int)
                
                for i in range(len(boxes)):
                    detection = {
                        'bbox': boxes[i].tolist(),
                        'class_id': int(class_ids[i]),
                        'confidence': float(confidences[i]),
                        'class_name': get_class_name(int(class_ids[i]))
                    }
                    detections.append(detection)
        
        # Visualizza e salva
        vis_image = visualize_detections(image, detections)
        output_path = "test_m4_result.jpg"
        cv2.imwrite(output_path, vis_image)
        
        print(f"\n📊 RISULTATI:")
        print(f"   Oggetti rilevati: {len(detections)}")
        
        for i, det in enumerate(detections):
            print(f"   🎯 {i+1}: {det['class_name']} (conf: {det['confidence']:.3f})")
        
        print(f"💾 Salvato in: {output_path}")
        return True
        
    except Exception as e:
        print(f"❌ Errore durante test: {e}")
        return False

def get_class_name(class_id):
    """Mappa class ID to name"""
    class_names = {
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
    }
    return class_names.get(class_id, f"unknown_{class_id}")

def visualize_detections(image, detections):
    """Visualizza detections con bounding box"""
    import cv2
    import numpy as np
    
    vis_image = image.copy()
    
    for detection in detections:
        bbox = detection['bbox']
        class_name = detection['class_name']
        confidence = detection['confidence']
        
        x1, y1, x2, y2 = map(int, bbox)
        
        # Colore verde per militari, blu per civili
        if 'military' in class_name or class_name in ['weapon', 'trench', 'artillery']:
            color = (0, 255, 0)  # Verde
        else:
            color = (255, 0, 0)  # Blu
        
        # Bounding box spessa
        cv2.rectangle(vis_image, (x1, y1), (x2, y2), color, 3)
        
        # Label con background
        label = f"{class_name}: {confidence:.3f}"
        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
        cv2.rectangle(vis_image, (x1, y1 - label_size[1] - 10), 
                    (x1 + label_size[0], y1), color, -1)
        cv2.putText(vis_image, label, (x1, y1 - 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    return vis_image

def main():
    """Funzione principale"""
    print("🎯 TRAINING YOLO OTTIMIZZATO PER MacBook Pro M4 Pro")
    
    # Step 1: Training ottimizzato
    if training_ottimizzato_m4():
        print("\n" + "="*60)
        # Step 2: Test del modello
        if test_modello_addestrato():
            print("\n🎉 PROCESSO COMPLETATO CON SUCCESSO!")
            print("✅ Modello addestrato e testato")
            print("🎯 Puoi ora rilevare oggetti militari nelle tue immagini!")
        else:
            print("\n❌ Test fallito")
    else:
        print("\n❌ Training fallito")

if __name__ == "__main__":
    main()
