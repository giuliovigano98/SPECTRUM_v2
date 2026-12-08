#!/usr/bin/env python3
"""
🚀 MILITARY PIPELINE TEST - YOLO ONLY
Test della pipeline con YOLO addestrato su DS2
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
print("🚀 MILITARY PIPELINE TEST - YOLO ADDESTRATO")
print("Test completo con YOLO su DS2")
print("="*70)

# ==============================================================

class YOLOMilitaryDetector:
    """YOLO Detector con modello addestrato su DS2"""
    
    def __init__(self):
        self.model_path = "/Users/giuliovigano/Desktop/1-Giulio/Conference/NEW/1/runs/detect/runs/DS2_Military_Training_CPU/weights/best.pt"
        
        if os.path.exists(self.model_path):
            from ultralytics import YOLO
            self.model = YOLO(self.model_path)
            print(f"✅ YOLO caricato: {self.model_path}")
            print(f"   Modello addestrato su 21,684 immagini DS2")
            print(f"   12 classi militari riconosciute")
        else:
            print(f"❌ YOLO model non trovato: {self.model_path}")
            self.model = None
    
    def detect(self, image):
        """Detection con YOLO addestrato"""
        if self.model is None:
            return []
        
        results = self.model(
            image, 
            conf=0.25,  # Soglia più bassa per più detection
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
                        'source': 'YOLO-DS2'
                    })
        
        return detections

class MilitaryPipeline:
    """Pipeline completa di detection militare con YOLO"""
    
    def __init__(self):
        print("🚀 Inizializzazione Military Pipeline...")
        
        # Inizializza YOLO detector
        self.detector = YOLOMilitaryDetector()
        
        # Class names militari
        self.class_names = [
            "camouflage_soldier", "weapon", "military_tank", "military_truck",
            "military_vehicle", "civilian", "soldier", "civilian_vehicle",
            "military_artillery", "trench", "military_aircraft", "military_warship"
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
        
        print("✅ Military Pipeline inizializzata")
    
    def process_image(self, image_path):
        """Processa un'immagine attraverso la pipeline"""
        
        print(f"\n📸 Processamento immagine: {image_path}")
        
        # Carica immagine
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"❌ Impossibile caricare: {image_path}")
            return None, [], 0
        
        print(f"   Dimensioni: {image.shape}")
        
        # Detection con YOLO
        start_time = time.time()
        detections = self.detector.detect(image)
        processing_time = time.time() - start_time
        
        print(f"   YOLO detections: {len(detections)}")
        print(f"   Processing time: {processing_time:.3f}s")
        
        # Visualizzazione
        result_image = self.visualize_detections(image, detections)
        
        return result_image, detections, processing_time
    
    def visualize_detections(self, image, detections):
        """Visualizza le detections con stile militare"""
        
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
            
            # Bounding box spessa con stile militare
            cv2.rectangle(vis_image, (x1, y1), (x2, y2), color, 4)
            cv2.rectangle(vis_image, (x1-2, y1-2), (x2+2, y2+2), (255, 255, 255), 1)
            
            # Label con background militare
            label = f"{class_name}: {confidence:.2f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
            
            # Background con rounded effect
            cv2.rectangle(vis_image, 
                        (x1, y1 - label_size[1] - 15), 
                        (x1 + label_size[0] + 10, y1 + 5), 
                        color, -1)
            cv2.rectangle(vis_image, 
                        (x1, y1 - label_size[1] - 15), 
                        (x1 + label_size[0] + 10, y1 + 5), 
                        (255, 255, 255), 2)
            
            # Testo
            cv2.putText(vis_image, label, (x1 + 5, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 3)
            cv2.putText(vis_image, label, (x1 + 5, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        return vis_image
    
    def analyze_detections(self, detections):
        """Analizza le detections e produce statistiche"""
        
        if not detections:
            return {}
        
        # Statistiche per classe
        class_counts = {}
        class_confidences = {}
        
        for det in detections:
            class_name = self.class_names[det['class_id']] if det['class_id'] < len(self.class_names) else f"class_{det['class_id']}"
            confidence = det['confidence']
            
            if class_name not in class_counts:
                class_counts[class_name] = 0
                class_confidences[class_name] = []
            
            class_counts[class_name] += 1
            class_confidences[class_name].append(confidence)
        
        # Calcola media confidence
        for class_name in class_confidences:
            class_confidences[class_name] = np.mean(class_confidences[class_name])
        
        return {
            'total_detections': len(detections),
            'class_counts': class_counts,
            'avg_confidences': class_confidences,
            'overall_avg_confidence': np.mean([det['confidence'] for det in detections])
        }

# ==============================================================

def main():
    """Test completo della pipeline militare"""
    
    try:
        # Inizializza pipeline
        pipeline = MilitaryPipeline()
        
        # Test images
        test_images = [
            "test.jpg",
            "DS2/val/images/002684.jpg"
        ]
        
        print(f"\n🎯 Test su {len(test_images)} immagini...")
        
        total_stats = {
            'images_processed': 0,
            'total_detections': 0,
            'total_processing_time': 0,
            'all_class_counts': {},
            'performance_scores': []
        }
        
        for i, img_path in enumerate(test_images):
            if not os.path.exists(img_path):
                print(f"⚠️  Immagine non trovata: {img_path}")
                continue
            
            print(f"\n{'='*50}")
            print(f"--- TEST {i+1}/{len(test_images)} ---")
            print(f"{'='*50}")
            
            # Processa immagine
            result, detections, processing_time = pipeline.process_image(img_path)
            
            if result is not None:
                # Salva risultato
                output_path = f"military_pipeline_result_{i+1}.jpg"
                cv2.imwrite(output_path, result)
                
                # Analizza detections
                stats = pipeline.analyze_detections(detections)
                
                print(f"✅ Risultato salvato: {output_path}")
                print(f"🎯 Detections trovate: {len(detections)}")
                print(f"⏱️  Processing time: {processing_time:.3f}s")
                
                if stats:
                    print(f"📊 Statistiche:")
                    print(f"   Confidence media: {stats['overall_avg_confidence']:.3f}")
                    
                    for class_name, count in stats['class_counts'].items():
                        avg_conf = stats['avg_confidences'][class_name]
                        print(f"   {class_name}: {count} (conf: {avg_conf:.3f})")
                    
                    # Aggiorna statistiche totali
                    total_stats['images_processed'] += 1
                    total_stats['total_detections'] += len(detections)
                    total_stats['total_processing_time'] += processing_time
                    
                    for class_name, count in stats['class_counts'].items():
                        if class_name not in total_stats['all_class_counts']:
                            total_stats['all_class_counts'][class_name] = 0
                        total_stats['all_class_counts'][class_name] += count
                    
                    # Calcola performance score
                    performance_score = len(detections) * stats['overall_avg_confidence'] / processing_time
                    total_stats['performance_scores'].append(performance_score)
                
                # Mostra detections dettagliate
                print(f"\n🔍 Dettagli detections:")
                for j, det in enumerate(detections):
                    class_name = pipeline.class_names[det['class_id']] if det['class_id'] < len(pipeline.class_names) else f"class_{det['class_id']}"
                    print(f"   {j+1}. {class_name} - conf: {det['confidence']:.3f} - bbox: {[int(x) for x in det['bbox']]}")
        
        # Stampa statistiche finali
        print(f"\n" + "="*70)
        print(f"🎉 PIPELINE MILITARE TEST COMPLETATO!")
        print(f"{'='*70}")
        
        if total_stats['images_processed'] > 0:
            avg_time = total_stats['total_processing_time'] / total_stats['images_processed']
            avg_detections = total_stats['total_detections'] / total_stats['images_processed']
            avg_performance = np.mean(total_stats['performance_scores']) if total_stats['performance_scores'] else 0
            
            print(f"📊 STATISTICHE FINALI:")
            print(f"   Immagini processate: {total_stats['images_processed']}")
            print(f"   Detections totali: {total_stats['total_detections']}")
            print(f"   Media detections per immagine: {avg_detections:.1f}")
            print(f"   Tempo medio per immagine: {avg_time:.3f}s")
            print(f"   Performance score: {avg_performance:.2f}")
            
            print(f"\n🎯 RIEPILOGO CLASSI:")
            for class_name, count in sorted(total_stats['all_class_counts'].items()):
                print(f"   {class_name}: {count} detections")
            
            print(f"\n🏆 VALUTAZIONE PERFORMANCE:")
            if avg_performance > 10:
                print("   ⭐⭐⭐⭐⭐ ECCELLENTE")
            elif avg_performance > 5:
                print("   ⭐⭐⭐⭐ OTTIMA")
            elif avg_performance > 2:
                print("   ⭐⭐⭐ BUONA")
            elif avg_performance > 1:
                print("   ⭐⭐ SODDISFACENTE")
            else:
                print("   ⭐ DA MIGLIORARE")
        
        print(f"{'='*70}")
        
    except Exception as e:
        print(f"❌ Errore nel test: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
