#!/usr/bin/env python3
"""
Test rapido con YOLO base per MacBook Pro M4 Pro
"""

import cv2
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

def test_yolo_rapido(image_path):
    """Test rapido con YOLO base ottimizzato per M4 Pro"""
    try:
        from ultralytics import YOLO
        
        print(f"🚀 Test rapido YOLO su: {image_path}")
        print("💻 Ottimizzato per MacBook Pro M4 Pro")
        
        # Carica modello base con ottimizzazioni M4
        model = YOLO('yolov8s.pt')
        
        # Inferenza con MPS e soglia molto bassa
        print("⚡ Usando accelerazione MPS...")
        results = model(
            image_path, 
            conf=0.01,  # Soglia altissima sensibilità
            iou=0.45,
            device='mps',
            imgsz=640,
            verbose=False
        )
        
        # Processa risultati
        image = cv2.imread(image_path)
        detections = []
        
        for result in results:
            if result.boxes is not None:
                boxes = result.boxes.xyxy.cpu().numpy()
                confidences = result.boxes.conf.cpu().numpy()
                class_ids = result.boxes.cls.cpu().numpy().astype(int)
                
                for i in range(len(boxes)):
                    # Mappa classi YOLO base alle nostre classi militari
                    class_name = map_yolo_to_military(int(class_ids[i]))
                    
                    detection = {
                        'bbox': boxes[i].tolist(),
                        'class_id': int(class_ids[i]),
                        'confidence': float(confidences[i]),
                        'class_name': class_name
                    }
                    
                    detections.append(detection)
        
        # Visualizza risultati
        vis_image = visualize_results(image, detections)
        
        # Salva risultato
        output_path = f"test_rapido_result_{Path(image_path).stem}.jpg"
        cv2.imwrite(output_path, vis_image)
        
        return True, detections, output_path
        
    except Exception as e:
        print(f"❌ Errore: {e}")
        return False, [], None

def map_yolo_to_military(yolo_class_id):
    """Mappa classi YOLO base (COCO) alle classi militari"""
    # Mappatura semplificata - rileva oggetti simili
    yolo_to_military = {
        0: 'civilian',           # person -> civilian
        1: 'civilian',           # bicycle -> civilian  
        2: 'civilian_vehicle',    # car -> civilian_vehicle
        3: 'civilian_vehicle',    # motorcycle -> civilian_vehicle
        5: 'military_truck',     # bus -> military_truck
        7: 'military_truck',     # truck -> military_truck
        8: 'military_vehicle',    # boat -> military_vehicle
        9: 'military_warship',   # traffic light -> military_warship (approx)
        11: 'military_warship',  # stop sign -> military_warship (approx)
    }
    
    return yolo_to_military.get(yolo_class_id, f'object_{yolo_class_id}')

def visualize_results(image, detections):
    """Visualizza risultati con bounding box colorate"""
    vis_image = image.copy()
    
    for detection in detections:
        bbox = detection['bbox']
        class_name = detection['class_name']
        confidence = detection['confidence']
        
        x1, y1, x2, y2 = map(int, bbox)
        
        # Colori diversi per tipo di oggetto
        if 'military' in class_name:
            color = (0, 255, 0)  # Verde per militari
        elif 'civilian' in class_name:
            color = (255, 0, 0)  # Blu per civili
        else:
            color = (0, 0, 255)  # Rosso per altri
        
        # Disegna bounding box
        cv2.rectangle(vis_image, (x1, y1), (x2, y2), color, 3)
        
        # Disegna label
        label = f"{class_name}: {confidence:.3f}"
        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
        cv2.rectangle(vis_image, (x1, y1 - label_size[1] - 10), 
                    (x1 + label_size[0], y1), color, -1)
        cv2.putText(vis_image, label, (x1, y1 - 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    return vis_image

def main():
    """Funzione principale"""
    print("⚡ TEST RAPIDO YOLO - MacBook Pro M4 Pro")
    print("=" * 50)
    
    image_path = "test.jpg"
    
    if not Path(image_path).exists():
        print(f"❌ Immagine non trovata: {image_path}")
        return
    
    # Test rapido
    success, detections, output_path = test_yolo_rapido(image_path)
    
    if success:
        print("\n🎯 RISULTATI RILEVAMENTO:")
        print("=" * 40)
        
        if detections:
            for i, detection in enumerate(detections):
                print(f"🎯 Oggetto {i+1}:")
                print(f"   Tipo: {detection['class_name']}")
                print(f"   Confidenza: {detection['confidence']:.3f}")
                print(f"   Posizione: {[int(x) for x in detection['bbox']]}")
                print()
        else:
            print("❌ Nessun oggetto rilevato")
        
        print(f"💾 Risultato salvato in: {output_path}")
        print("\n✅ Test completato!")
    else:
        print("❌ Test fallito")

if __name__ == "__main__":
    main()
