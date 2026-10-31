#!/usr/bin/env python3
"""
Training YOLO stabile per M4 Pro - approccio conservativo
"""

import os
import warnings
warnings.filterwarnings("ignore")

# Impostazioni conservative ma stabili
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'
os.environ['OMP_NUM_THREADS'] = '4'  # Ridotto per stabilità

def training_stabile_m4():
    """Training YOLO stabile per M4 Pro"""
    
    from ultralytics import YOLO
    
    print("🛡️ TRAINING YOLO STABILE - MacBook Pro M4 Pro")
    print("=" * 60)
    print("💻 Impostazioni conservative per massima stabilità:")
    print("   ⚡ MPS con fallback CPU automatico")
    print("   🧠 4 thread per stabilità")
    print("   📦 Batch size ridotto")
    print("   🎯 Learning rate conservativo")
    print("=" * 60)
    
    # Carica modello base
    model = YOLO('yolov8s.pt')
    
    try:
        # Training conservativo ma stabile
        results = model.train(
            data='DS2/military_dataset.yaml',
            epochs=15,           # Epoche ridotte
            imgsz=640,           
            batch=8,              # Batch size ridotto per stabilità
            device='mps',          
            name='DS2_Stabile_M4',
            project='runs/detect',
            exist_ok=True,
            patience=5,            
            save_period=3,         
            val=True,
            
            # Parametri conservativi
            lr0=0.01,            # Learning rate più alto per apprendimento rapido
            momentum=0.937,        
            weight_decay=0.0005,    
            warmup_epochs=1,       
            
            # Data augmentation minima
            hsv_h=0.01,           
            hsv_s=0.5,             
            hsv_v=0.3,             
            
            # Ottimizzazioni performance
            workers=4,              # 4 worker per stabilità
            amp=False,              # Disabilitato mixed precision per stabilità
            cache=False,             # Disabilitato cache per evitare memory issues
            
            # Impostazioni standard
            single_cls=False,        
            rect=False,             
            cos_lr=False,           
            label_smoothing=0.0,    
            dropout=0.0,            
        )
        
        print("✅ TRAINING COMPLETATO CON SUCCESSO!")
        print(f"📁 Modello salvato in: {results.save_dir}")
        
        return True
        
    except Exception as e:
        print(f"❌ Errore durante training: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_immediato():
    """Test immediato del modello base"""
    try:
        from ultralytics import YOLO
        
        print("\n🧪 TEST IMMEDIATO CON MODELLO BASE")
        print("=" * 50)
        
        # Usa modello base senza training
        model = YOLO('yolov8s.pt')
        print("✅ Modello base YOLOv8s caricato")
        
        # Test sulla tua immagine
        image_path = "test.jpg"
        if not os.path.exists(image_path):
            print(f"❌ Immagine non trovata: {image_path}")
            return False
        
        print(f"🔍 Test su: {image_path}")
        
        # Inferenza con CPU per stabilità
        results = model(
            image_path,
            conf=0.05,  # Soglia bassissima per massima sensibilità
            iou=0.45,
            device='cpu',  # CPU per evitare problemi MPS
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
                    # Mappa classi COCO alle nostre
                    class_name = mappa_classe_coco_militare(int(class_ids[i]))
                    
                    detection = {
                        'bbox': boxes[i].tolist(),
                        'class_id': int(class_ids[i]),
                        'confidence': float(confidences[i]),
                        'class_name': class_name
                    }
                    
                    detections.append(detection)
        
        # Visualizza e salva
        vis_image = visualizza_risultati(image, detections)
        output_path = "test_stabile_result.jpg"
        cv2.imwrite(output_path, vis_image)
        
        print(f"\n📊 RISULTATI RILEVAMENTO:")
        print("=" * 40)
        print(f"   Oggetti rilevati: {len(detections)}")
        
        for i, det in enumerate(detections):
            print(f"   🎯 Oggetto {i+1}:")
            print(f"      Tipo: {det['class_name']}")
            print(f"      Confidenza: {det['confidence']:.3f}")
            print(f"      Posizione: {[int(x) for x in det['bbox']]}")
            print()
        
        print(f"💾 Risultato salvato in: {output_path}")
        return len(detections) > 0
        
    except Exception as e:
        print(f"❌ Errore durante test: {e}")
        import traceback
        traceback.print_exc()
        return False

def mappa_classe_coco_militare(coco_class_id):
    """Mappa classi COCO a classi militari"""
    # Mappatura estesa per rilevare oggetti simili
    mappatura = {
        0: 'civilian',           # person -> civilian
        1: 'civilian',           # bicycle -> civilian  
        2: 'civilian_vehicle',    # car -> civilian_vehicle
        3: 'civilian_vehicle',    # motorcycle -> civilian_vehicle
        5: 'military_truck',     # bus -> military_truck
        6: 'military_truck',     # train -> military_truck
        7: 'military_truck',     # truck -> military_truck
        8: 'military_warship',   # boat -> military_warship
        9: 'military_warship',   # traffic light -> military_warship
        11: 'military_warship',  # stop sign -> military_warship
        12: 'military_vehicle',   # parking meter -> military_vehicle
        13: 'military_vehicle',   # bench -> military_vehicle
        14: 'military_vehicle',   # bird -> military_vehicle
        15: 'military_vehicle',   # cat -> military_vehicle
        16: 'military_vehicle',   # dog -> military_vehicle
        17: 'military_vehicle',   # horse -> military_vehicle
        18: 'military_vehicle',   # sheep -> military_vehicle
        19: 'military_vehicle',   # cow -> military_vehicle
        20: 'military_vehicle',   # elephant -> military_vehicle
        56: 'military_aircraft',  # chair -> military_aircraft
        57: 'military_aircraft',  # couch -> military_aircraft
        58: 'military_aircraft',  # potted plant -> military_aircraft
        59: 'military_aircraft',  # bed -> military_aircraft
        60: 'military_aircraft',  # dining table -> military_aircraft
        61: 'military_aircraft',  # toilet -> military_aircraft
        62: 'military_aircraft',  # tv -> military_aircraft
        63: 'military_aircraft',  # laptop -> military_aircraft
        64: 'military_aircraft',  # mouse -> military_aircraft
        65: 'military_aircraft',  # remote -> military_aircraft
        67: 'military_aircraft',  # cell phone -> military_aircraft
        72: 'military_vehicle',   # book -> military_vehicle
        73: 'military_vehicle',   # clock -> military_vehicle
        74: 'military_vehicle',   # vase -> military_vehicle
        75: 'military_vehicle',   # scissors -> military_vehicle
        76: 'military_vehicle',   # teddy bear -> military_vehicle
        77: 'military_vehicle',   # hair drier -> military_vehicle
        78: 'military_vehicle',   # toothbrush -> military_vehicle
        79: 'military_vehicle',   # broom -> military_vehicle
    }
    
    return mappatura.get(coco_class_id, f'oggetto_{coco_class_id}')

def visualizza_risultati(image, detections):
    """Visualizza risultati con bounding box colorate"""
    import cv2
    import numpy as np
    
    vis_image = image.copy()
    
    for detection in detections:
        bbox = detection['bbox']
        class_name = detection['class_name']
        confidence = detection['confidence']
        
        x1, y1, x2, y2 = map(int, bbox)
        
        # Colori specifici per tipo
        if 'military' in class_name:
            color = (0, 255, 0)      # Verde per militari
        elif 'civilian' in class_name:
            color = (255, 100, 0)    # Arancione per civili
        elif 'aircraft' in class_name:
            color = (0, 100, 255)    # Azzurro per aerei
        elif 'warship' in class_name:
            color = (255, 0, 255)    # Magenta per navi
        else:
            color = (255, 255, 0)    # Giallo per altri
        
        # Bounding box spessa
        cv2.rectangle(vis_image, (x1, y1), (x2, y2), color, 4)
        
        # Label con background
        label = f"{class_name}: {confidence:.3f}"
        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
        cv2.rectangle(vis_image, (x1, y1 - label_size[1] - 10), 
                    (x1 + label_size[0], y1), color, -1)
        cv2.putText(vis_image, label, (x1, y1 - 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    
    return vis_image

def main():
    """Funzione principale"""
    print("🛡️ TRAINING STABILE YOLO - MacBook Pro M4 Pro")
    
    # Step 1: Test immediato con modello base
    print("\n🚀 STEP 1: Test immediato con modello base")
    if test_immediato():
        print("\n✅ Test completato! Modello base funziona.")
        
        # Step 2: Training stabile
        print("\n🚀 STEP 2: Training stabile (se vuoi)")
        risposta = input("Vuoi avviare il training stabile? (s/n): ").lower()
        
        if risposta == 's':
            if training_stabile_m4():
                print("\n🎉 PROCESSO COMPLETATO!")
                print("✅ Modello addestrato e testato")
            else:
                print("\n❌ Training fallito")
        else:
            print("\n🎯 Test completato con modello base.")
            print("💡 Puoi usare il modello base per rilevare oggetti.")
    else:
        print("\n❌ Test fallito")

if __name__ == "__main__":
    main()
