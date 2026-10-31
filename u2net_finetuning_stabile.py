#!/usr/bin/env python3
"""
🎯 U²-NET FINE-TUNING - MILITARY OBJECT SEGMENTATION
Versione stabile per MacBook Pro M4 Pro - bypass crash MPS/Metal
"""

import os
import cv2
import numpy as np
import shutil
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import gc
import time
import urllib.request
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

# FORZA CPU PER STABILITÀ ASSOLUTA
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '0'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['FORCE_CPU'] = '1'

# ==============================================================
# 🎯 CONFIGURAZIONE FINE-TUNING
# ==============================================================

# Dataset paths
ORIGINAL_DS2 = "DS2_balanced_subset_10pct"
RESTORED_DS2 = "DS2_balanced_subset_10pct_u2net_finetuned"
U2NET_WEIGHTS = "u2net.pth"
U2NET_FINETUNED = "u2net_military_finetuned.pth"

# YOLO training paths
YOLO_WEIGHTS = "yolov8s.pt"
YOLO_PROJECT = "runs"
YOLO_NAME = "DS2_U2Net_Finetuned"

# Fine-tuning parameters CPU-optimized
EPOCHS = 15
BATCH_SIZE = 2  # Batch piccola per CPU
LEARNING_RATE = 5e-5  # Learning rate più basso per stabilità
IMG_SIZE = 256  # Immagini più piccole per CPU
VALIDATION_SPLIT = 0.15

print("\n" + "="*70)
print("🎯 U²-NET FINE-TUNING - MILITARY OBJECTS (CPU STABILE)")
print("Source Dataset: DS2_balanced_subset_10pct")
print("Specialized fine-tuning for camouflaged military objects")
print("💻 FORCED CPU MODE - NO CRASH!")
print("="*70)

# ==============================================================

class MilitaryDataset(Dataset):
    """Dataset personalizzato per fine-tuning U²-Net su oggetti militari"""
    
    def __init__(self, image_paths, label_paths, transform=None):
        self.image_paths = image_paths
        self.label_paths = label_paths
        self.transform = transform
        
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        # Carica immagine
        img = cv2.imread(str(self.image_paths[idx]))
        if img is None:
            # Immagine di fallback se corrotta
            img = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        
        # Crea maschera da label YOLO
        mask = self.create_mask_from_label(self.label_paths[idx], (IMG_SIZE, IMG_SIZE))
        
        # Applica transform
        if self.transform:
            img = self.transform(img)
            mask = torch.from_numpy(mask).float().unsqueeze(0)
        
        return img, mask
    
    def create_mask_from_label(self, label_path, img_shape):
        """Crea maschera binaria da label YOLO"""
        h, w = img_shape
        mask = np.zeros((h, w), dtype=np.float32)
        
        if not label_path.exists():
            return mask
        
        try:
            with open(label_path, 'r') as f:
                lines = f.readlines()
            
            for line in lines:
                parts = line.strip().split()
                if len(parts) >= 5:
                    x_center, y_center, width, height = map(float, parts[1:5])
                    
                    # Converti da YOLO format a pixel coordinates
                    x_center *= w
                    y_center *= h
                    width *= w
                    height *= h
                    
                    x1 = int(max(0, x_center - width/2))
                    y1 = int(max(0, y_center - height/2))
                    x2 = int(min(w-1, x_center + width/2))
                    y2 = int(min(h-1, y_center + height/2))
                    
                    # Disegna bounding box sulla maschera
                    mask[y1:y2, x1:x2] = 1.0
                    
        except Exception as e:
            print(f"    ⚠️  Error reading label {label_path}: {e}")
        
        return mask

# ==============================================================

class REBNCONV(nn.Module):
    def __init__(self, in_ch=3, out_ch=3, dilate=1):
        super(REBNCONV, self).__init__()
        self.conv_s1 = nn.Conv2d(in_ch, out_ch, 3, padding=1*dilate, dilation=1*dilate)
        self.bn_s1 = nn.BatchNorm2d(out_ch)
        self.relu_s1 = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu_s1(self.bn_s1(self.conv_s1(x)))

class U2NET(nn.Module):
    def __init__(self, in_ch=3, out_ch=1):
        super(U2NET, self).__init__()
        
        # Encoder
        self.stage1 = REBNCONV(in_ch, 64, dilate=1)
        self.pool12 = nn.MaxPool2d(2, stride=2, ceil_mode=True)
        
        self.stage2 = REBNCONV(64, 128, dilate=1)
        self.pool23 = nn.MaxPool2d(2, stride=2, ceil_mode=True)
        
        self.stage3 = REBNCONV(128, 256, dilate=1)
        self.pool34 = nn.MaxPool2d(2, stride=2, ceil_mode=True)
        
        self.stage4 = REBNCONV(256, 512, dilate=1)
        self.pool45 = nn.MaxPool2d(2, stride=2, ceil_mode=True)
        
        self.stage5 = REBNCONV(512, 512, dilate=1)
        self.pool56 = nn.MaxPool2d(2, stride=2, ceil_mode=True)
        
        self.stage6 = REBNCONV(512, 512, dilate=1)
        
        # Decoder
        self.stage5d = REBNCONV(1024, 512, dilate=1)
        self.stage4d = REBNCONV(1024, 256, dilate=1)
        self.stage3d = REBNCONV(512, 128, dilate=1)
        self.stage2d = REBNCONV(256, 64, dilate=1)
        self.stage1d = REBNCONV(128, 64, dilate=1)
        
        # Final output
        self.side1 = nn.Conv2d(64, out_ch, 3, padding=1)
        self.side2 = nn.Conv2d(64, out_ch, 3, padding=1)
        self.side3 = nn.Conv2d(128, out_ch, 3, padding=1)
        self.side4 = nn.Conv2d(256, out_ch, 3, padding=1)
        self.side5 = nn.Conv2d(512, out_ch, 3, padding=1)
        self.side6 = nn.Conv2d(512, out_ch, 3, padding=1)
        
    def forward(self, x):
        # Encoder
        hx = x
        hx1 = self.stage1(hx)
        hx = self.pool12(hx1)
        
        hx2 = self.stage2(hx)
        hx = self.pool23(hx2)
        
        hx3 = self.stage3(hx)
        hx = self.pool34(hx3)
        
        hx4 = self.stage4(hx)
        hx = self.pool45(hx4)
        
        hx5 = self.stage5(hx)
        hx = self.pool56(hx5)
        
        hx6 = self.stage6(hx)
        
        # Decoder (semplificato)
        d5 = self.stage5d(torch.cat([hx6, hx5], 1))
        d4 = self.stage4d(torch.cat([d5, hx4], 1))
        d3 = self.stage3d(torch.cat([d4, hx3], 1))
        d2 = self.stage2d(torch.cat([d3, hx2], 1))
        d1 = self.stage1d(torch.cat([d2, hx1], 1))
        
        # Side outputs
        d1 = self.side1(d1)
        d2 = self.side2(d2)
        d3 = self.side3(d3)
        d4 = self.side4(d4)
        d5 = self.side5(d5)
        d6 = self.side6(hx6)
        
        # Fuse outputs
        return [d1, d2, d3, d4, d5, d6]

# ==============================================================

def download_u2net_weights():
    """Download U²-Net weights se non disponibili"""
    
    if not os.path.exists(U2NET_WEIGHTS):
        print(f"📦 Downloading U²-Net weights...")
        try:
            url = "https://huggingface.co/xuebinqin/U2-Net/resolve/main/u2net.pth"
            urllib.request.urlretrieve(url, U2NET_WEIGHTS)
            print(f"✅ U²-Net weights downloaded: {U2NET_WEIGHTS}")
        except Exception as e:
            print(f"❌ Download failed: {e}")
            return False
    else:
        print(f"✅ U²-Net weights already exists: {U2NET_WEIGHTS}")
    
    return True

def load_u2net_for_finetuning():
    """Carica U²-Net per fine-tuning"""
    
    if not download_u2net_weights():
        return None
    
    try:
        device = torch.device('cpu')  # FORZA CPU
        model = U2NET(3, 1)
        
        if os.path.exists(U2NET_WEIGHTS):
            print(f"📦 Loading U²-Net weights: {U2NET_WEIGHTS}")
            weights = torch.load(U2NET_WEIGHTS, map_location=device, weights_only=False)
            
            # Adatta i weights
            model_dict = model.state_dict()
            weights_dict = {k: v for k, v in weights.items() if k in model_dict}
            model_dict.update(weights_dict)
            model.load_state_dict(model_dict, strict=False)
            print("✅ Pre-trained weights loaded")
        
        model.to(device)
        
        # Freeze backbone layers per fine-tuning efficiente
        for name, param in model.named_parameters():
            if 'stage6' not in name and 'stage5d' not in name and 'stage4d' not in name:
                param.requires_grad = False
        
        print("✅ Backbone frozen, decoder layers trainable")
        return model, device
        
    except Exception as e:
        print(f"❌ Error loading U²-Net: {e}")
        return None, None

def prepare_finetuning_data():
    """Prepara dati per fine-tuning"""
    
    print("\n📂 Preparing fine-tuning data...")
    
    # Carica solo training data per fine-tuning
    train_images_path = Path(ORIGINAL_DS2) / "train" / "images"
    train_labels_path = Path(ORIGINAL_DS2) / "train" / "labels"
    
    if not train_images_path.exists():
        print(f"❌ Training data not found: {train_images_path}")
        return None, None
    
    # Ottieni tutti i file
    image_files = list(train_images_path.glob("*.jpg")) + list(train_images_path.glob("*.png"))
    label_files = [train_labels_path / (img.stem + ".txt") for img in image_files]
    
    # Filtra solo quelli con labels
    valid_pairs = []
    for img, lbl in zip(image_files, label_files):
        if lbl.exists():
            valid_pairs.append((img, lbl))
    
    # Split train/validation
    n_total = len(valid_pairs)
    n_val = int(n_total * VALIDATION_SPLIT)
    n_train = n_total - n_val
    
    train_pairs = valid_pairs[:n_train]
    val_pairs = valid_pairs[n_train:]
    
    print(f"📊 Dataset prepared:")
    print(f"  Total samples: {n_total}")
    print(f"  Training: {n_train}")
    print(f"  Validation: {n_val}")
    
    return train_pairs, val_pairs

def finetune_u2net():
    """Esegue il fine-tuning di U²-Net su dataset militare"""
    
    print("\n🎭 Step 1: U²-Net Fine-Tuning")
    print("="*60)
    print("Training U²-Net to recognize military objects")
    
    # Carica modello
    model, device = load_u2net_for_finetuning()
    if model is None:
        print("❌ Cannot load U²-Net for fine-tuning")
        return False
    
    # Prepara dati
    train_pairs, val_pairs = prepare_finetuning_data()
    if train_pairs is None:
        return False
    
    # Crea datasets
    train_images = [pair[0] for pair in train_pairs]
    train_labels = [pair[1] for pair in train_pairs]
    val_images = [pair[0] for pair in val_pairs]
    val_labels = [pair[1] for pair in val_pairs]
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    train_dataset = MilitaryDataset(train_images, train_labels, transform)
    val_dataset = MilitaryDataset(val_images, val_labels, transform)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=1)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=1)
    
    # Setup training
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=3, factor=0.5)
    
    print(f"🚀 Starting fine-tuning:")
    print(f"  Epochs: {EPOCHS}")
    print(f"  Batch size: {BATCH_SIZE}")
    print(f"  Learning rate: {LEARNING_RATE}")
    print(f"  Device: {device}")
    print(f"  Image size: {IMG_SIZE}x{IMG_SIZE}")
    
    best_val_loss = float('inf')
    
    for epoch in range(EPOCHS):
        print(f"\n📚 Epoch {epoch+1}/{EPOCHS}")
        
        # Training
        model.train()
        train_loss = 0.0
        train_batches = 0
        
        for batch_idx, (images, masks) in enumerate(tqdm(train_loader, desc="Training")):
            images = images.to(device)
            masks = masks.to(device)
            
            optimizer.zero_grad()
            
            outputs = model(images)
            
            # Usa solo l'ultimo output per fine-tuning
            if isinstance(outputs, list):
                pred = outputs[-1]
            else:
                pred = outputs
            
            loss = criterion(pred, masks)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            train_batches += 1
            
            if batch_idx % 50 == 0:
                print(f"  Batch {batch_idx}: loss = {loss.item():.4f}")
        
        avg_train_loss = train_loss / train_batches
        
        # Validation
        model.eval()
        val_loss = 0.0
        val_batches = 0
        
        with torch.no_grad():
            for images, masks in tqdm(val_loader, desc="Validation"):
                images = images.to(device)
                masks = masks.to(device)
                
                outputs = model(images)
                if isinstance(outputs, list):
                    pred = outputs[-1]
                else:
                    pred = outputs
                
                loss = criterion(pred, masks)
                val_loss += loss.item()
                val_batches += 1
        
        avg_val_loss = val_loss / val_batches
        
        # Update scheduler
        scheduler.step(avg_val_loss)
        
        print(f"✅ Epoch {epoch+1} completed:")
        print(f"  Train Loss: {avg_train_loss:.4f}")
        print(f"  Val Loss: {avg_val_loss:.4f}")
        
        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), U2NET_FINETUNED)
            print(f"  🏆 New best model saved: {U2NET_FINETUNED}")
        
        # Memory cleanup
        gc.collect()
    
    print(f"\n🎉 Fine-tuning completed!")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Model saved: {U2NET_FINETUNED}")
    
    return True

def generate_masks_with_finetuned():
    """Genera maschere usando U²-Net fine-tuned"""
    
    print("\n🎭 Step 2: Mask Generation with Fine-Tuned U²-Net")
    print("="*60)
    
    if not os.path.exists(U2NET_FINETUNED):
        print(f"❌ Fine-tuned weights not found: {U2NET_FINETUNED}")
        return False
    
    # Carica modello fine-tuned
    device = torch.device('cpu')  # FORZA CPU
    model = U2NET(3, 1)
    model.load_state_dict(torch.load(U2NET_FINETUNED, map_location=device))
    model.to(device)
    model.eval()
    
    print(f"✅ Fine-tuned U²-Net loaded on {device}")
    
    # Preprocessing
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    # Prepara directory
    restored_path = Path(RESTORED_DS2)
    if restored_path.exists():
        print(f"⚠️  {RESTORED_DS2} already exists, backing up...")
        shutil.move(RESTORED_DS2, f"{RESTORED_DS2}_backup_{int(time.time())}")
    
    for split in ['train', 'val', 'test']:
        (restored_path / split / 'images').mkdir(parents=True, exist_ok=True)
        (restored_path / split / 'labels').mkdir(parents=True, exist_ok=True)
    
    # Processa tutti gli split
    for split in ['train', 'val', 'test']:
        print(f"\n📂 Processing {split} split...")
        
        original_images_path = Path(ORIGINAL_DS2) / split / 'images'
        original_labels_path = Path(ORIGINAL_DS2) / split / 'labels'
        restored_images_path = restored_path / split / 'images'
        restored_labels_path = restored_path / split / 'labels'
        
        if not original_images_path.exists():
            print(f"⚠️  {original_images_path} not found, skipping...")
            continue
        
        # Copia labels
        if original_labels_path.exists():
            for label_file in original_labels_path.glob("*.txt"):
                shutil.copy2(label_file, restored_labels_path / label_file.name)
        
        # Processa immagini
        image_files = list(original_images_path.glob("*.jpg")) + list(original_images_path.glob("*.png"))
        total_images = len(image_files)
        
        print(f"📊 Found {total_images} images")
        
        for i, img_path in enumerate(image_files):
            try:
                if i % 25 == 0:
                    print(f"  Processing {i+1}/{total_images}: {img_path.name}")
                
                # Carica immagine
                img = cv2.imread(str(img_path))
                if img is None:
                    continue
                
                original_h, original_w = img.shape[:2]
                
                # Preprocess
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img_resized = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))
                img_tensor = transform(img_resized).unsqueeze(0).to(device)
                
                # Inference
                with torch.no_grad():
                    outputs = model(img_tensor)
                    
                    if isinstance(outputs, list):
                        fused_output = 0
                        for out in outputs:
                            out = torch.nn.functional.interpolate(out, size=(IMG_SIZE, IMG_SIZE), mode='bilinear', align_corners=False)
                            fused_output += out
                        fused_output = fused_output / len(outputs)
                    else:
                        fused_output = outputs
                    
                    mask = fused_output.squeeze().cpu().numpy()
                    mask = (mask > 0.5).astype(np.uint8) * 255
                
                # Resize alla dimensione originale
                mask_resized = cv2.resize(mask, (original_w, original_h))
                
                # Crea immagine finale
                final_mask = np.zeros((original_h, original_w, 3), dtype=np.uint8)
                final_mask[mask_resized > 127] = 255
                
                # Salva
                output_path = restored_images_path / img_path.name
                cv2.imwrite(str(output_path), final_mask)
                
                # Memory cleanup
                del img, img_tensor, mask_resized, final_mask
                
                if i % 10 == 0:
                    gc.collect()
                
            except Exception as e:
                print(f"    ⚠️  Error processing {img_path.name}: {e}")
                continue
        
        print(f"✅ {split} split completed: {total_images} images processed")
    
    print(f"\n🎉 Mask generation completed!")
    print(f"Dataset saved in: {RESTORED_DS2}")
    return True

def yolo_training_on_finetuned():
    """YOLO training su maschere U²-Net fine-tuned"""
    
    print("\n🎯 Step 3: YOLO Training on Fine-Tuned Masks")
    print("="*50)
    
    # Copia YAML
    restored_yaml_path = Path(RESTORED_DS2) / "military_dataset.yaml"
    original_yaml_path = Path(ORIGINAL_DS2) / "military_dataset.yaml"
    
    if original_yaml_path.exists():
        shutil.copy2(original_yaml_path, restored_yaml_path)
        print(f"✅ Dataset YAML copied")
    
    # Carica YOLO
    from ultralytics import YOLO
    model = YOLO(YOLO_WEIGHTS)
    
    # Configurazione ottimizzata CPU
    training_config = {
        'data': str(restored_yaml_path),
        'epochs': 20,
        'imgsz': 416,  # Immagini più piccole per CPU
        'batch': 4,     # Batch molto piccolo per CPU
        'device': 'cpu',  # FORZA CPU
        'workers': 1,     # 1 worker per CPU
        'project': YOLO_PROJECT,
        'name': YOLO_NAME,
        'exist_ok': True,
        'cache': False,    # Disabilitato cache per stabilità
        'verbose': True,
        'save_period': 3,
        'plots': True,
        'rect': False,
        'augment': True,
        'lr0': 0.01,
        'lrf': 0.01,
        'momentum': 0.937,
        'weight_decay': 0.0005,
        'warmup_epochs': 2,
        'patience': 8,
        'amp': False,     # Disabilitato per CPU
        'multi_scale': False,
        'conf': 0.25,
        'iou': 0.7,
        'max_det': 100,
    }
    
    print(f"🚀 Starting YOLO training on fine-tuned masks")
    print(f"Expected time: ~4-6 hours on CPU")
    
    model.train(**training_config)
    
    print(f"\n✅ YOLO training completed!")
    print(f"Model saved: {YOLO_PROJECT}/{YOLO_NAME}/")

# ==============================================================

if __name__ == "__main__":
    start_time = time.time()
    
    try:
        print("🛑 Stopping any active processes...")
        os.system("pkill -f 'python.*yolo' 2>/dev/null || true")
        os.system("pkill -f 'ultralytics' 2>/dev/null || true")
        
        # Step 1: Fine-tuning U²-Net
        if finetune_u2net():
            # Step 2: Generazione maschere con modello fine-tuned
            if generate_masks_with_finetuned():
                # Step 3: Training YOLO
                yolo_training_on_finetuned()
        
        total_time = time.time() - start_time
        print(f"\n🎯 U²-NET FINE-TUNING PIPELINE COMPLETED!")
        print(f"Total time: {total_time/3600:.1f} hours")
        print(f"Results: {YOLO_PROJECT}/{YOLO_NAME}/")
        print(f"Fine-tuned model: {U2NET_FINETUNED}")
        
    except KeyboardInterrupt:
        print(f"\n⚠️  Pipeline interrupted")
    except Exception as e:
        print(f"\n❌ Pipeline error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        gc.collect()
