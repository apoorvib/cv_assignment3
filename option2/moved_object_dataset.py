"""
Custom Dataset for DETR moved object detection
Implements Option 2: Pixel-wise image difference
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as T
from pathlib import Path
import random

import warnings
warnings.filterwarnings("ignore")

import logging
logging.getLogger("transformers").setLevel(logging.ERROR)
class MovedObjectDataset(Dataset):
    def __init__(self, data_dir, annotations_dir, image_pairs, transforms=None, config=None):
        self.data_dir = Path(data_dir)
        self.annotations_dir = Path(annotations_dir)
        self.image_pairs = image_pairs
        self.transforms = transforms
        self.config = config
        
        # Define target size from config or default to 640x480
        self.target_size = self.config.IMAGE_SIZE if self.config else (640, 480)
        
    def __len__(self):
        return len(self.image_pairs)
    
    def __getitem__(self, idx):
        frame1_rel, frame2_rel, ann_filename = self.image_pairs[idx]
        
        # Construct full paths
        img1_path = self.data_dir / frame1_rel
        img2_path = self.data_dir / frame2_rel
        ann_path = self.annotations_dir / ann_filename
        
        if not img1_path.exists():
            raise FileNotFoundError(f"Image 1 not found: {img1_path}")
        if not img2_path.exists():
            raise FileNotFoundError(f"Image 2 not found: {img2_path}")

        try:
            img1 = Image.open(img1_path).convert('RGB')
            img2 = Image.open(img2_path).convert('RGB')
        except Exception as e:
            print(f"Error loading images: {img1_path} or {img2_path}")
            raise e
        
        # 1. Capture ORIGINAL size for bbox normalization
        original_size = img1.size 
        
        # 2. RESIZE IMAGE (Fixes "stack expects each tensor to be equal size")
        img1 = img1.resize(self.target_size, Image.BILINEAR)
        img2 = img2.resize(self.target_size, Image.BILINEAR)
        
        # 3. Calculate pixel-wise absolute difference
        img1_array = np.array(img1, dtype=np.float32) / 255.0
        img2_array = np.array(img2, dtype=np.float32) / 255.0
        diff_array = np.abs(img2_array - img1_array)
        # --- NEW: AMPLIFY DIFFERENCE ---
        # Multiply by 3x or 5x to make faint motion distinct
        diff_array = diff_array * 5.0
        # Clip values so they don't exceed 1.0 (white)
        diff_array = np.clip(diff_array, 0.0, 1.0)
        # -------------------------------
        diff_img = Image.fromarray((diff_array * 255).astype(np.uint8))
        
        # 4. Load annotations
        annotations = self._load_annotations(ann_path)
        
        # 5. Apply transforms
        if self.transforms:
            diff_img, annotations = self.transforms(diff_img, annotations)
        
        # 6. Prepare target dict (Fixes "KeyError: 'class_labels'")
        # We normalize using ORIGINAL size so boxes map correctly to the image content
        target = self._prepare_target_normalized(annotations, original_size)
        
        return diff_img, target, str(ann_filename)
    
    def _load_annotations(self, ann_path):
        annotations = []
        if not ann_path.exists():
            return annotations
            
        with open(ann_path, 'r') as f:
            lines = f.readlines()
        
        for line in lines:
            parts = line.strip().split()
            if len(parts) >= 6:
                try:
                    obj_id = int(parts[0])
                    x = float(parts[1])
                    y = float(parts[2])
                    w = float(parts[3])
                    h = float(parts[4])
                    obj_type = int(parts[5])
                    
                    annotations.append({
                        'bbox': [x, y, w, h],
                        'category_id': obj_type,
                        'object_id': obj_id
                    })
                except ValueError:
                    continue
        return annotations

    def _prepare_target_normalized(self, annotations, original_size):
        """
        Prepare target dictionary with normalized coordinates.
        Uses the ORIGINAL image size to normalize the absolute coordinates.
        """
        width, height = original_size
        
        boxes = []
        labels = []
        
        for ann in annotations:
            x, y, w, h = ann['bbox']
            
            # Convert to center format and normalize
            x_center = (x + w / 2) / width
            y_center = (y + h / 2) / height
            w_norm = w / width
            h_norm = h / height
            
            # Clamp values to [0, 1]
            x_center = max(0, min(1, x_center))
            y_center = max(0, min(1, y_center))
            w_norm = max(0, min(1, w_norm))
            h_norm = max(0, min(1, h_norm))
            
            boxes.append([x_center, y_center, w_norm, h_norm])
            labels.append(ann['category_id'])
        
        target = {
            'boxes': torch.as_tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4)),
            # FIX: Changed key from 'labels' to 'class_labels' for Hugging Face DETR
            'class_labels': torch.as_tensor(labels, dtype=torch.int64) if labels else torch.zeros((0,), dtype=torch.int64)
        }
        return target


class DETRTransforms:
    def __init__(self, config):
        self.config = config
        self.normalize = T.Compose([
            T.ToTensor(),
            T.Normalize(config.NORMALIZE_MEAN, config.NORMALIZE_STD)
        ])
    
    def __call__(self, image, target):
        image = self.normalize(image)
        return image, target


def collate_fn(batch):
    images, targets, paths = zip(*batch)
    images = torch.stack(images)
    return images, list(targets), list(paths)


def create_dataloaders(config):
    annotations_dir = Path(config.ANNOTATIONS_DIR)
    ann_files = list(annotations_dir.glob("*_match.txt"))
    
    if not ann_files:
        print(f"ERROR: No matching annotation files found in {annotations_dir}")
        return None, None
        
    image_pairs = []
    print(f"Found {len(ann_files)} annotation files. Parsing paths...")
    
    valid_count = 0
    
    for ann_file in ann_files:
        fname = ann_file.name
        base = fname.replace('_match.txt', '')
        parts = base.split('-')
        
        if len(parts) >= 3:
            img2_stem = parts[-1]
            img1_stem = parts[-2]
            folder_name = "-".join(parts[:-2])
            
            # Look for images in data/Folder/Image.png (or .jpg)
            frame1_rel = Path("data") / folder_name / f"{img1_stem}.png"
            frame2_rel = Path("data") / folder_name / f"{img2_stem}.png"
            full_p1 = Path(config.DATA_DIR) / frame1_rel
            
            if full_p1.exists():
                image_pairs.append((str(frame1_rel), str(frame2_rel), ann_file.name))
                valid_count += 1
            else:
                # Try jpg
                frame1_rel_jpg = Path("data") / folder_name / f"{img1_stem}.jpg"
                frame2_rel_jpg = Path("data") / folder_name / f"{img2_stem}.jpg"
                full_p1_jpg = Path(config.DATA_DIR) / frame1_rel_jpg
                if full_p1_jpg.exists():
                    image_pairs.append((str(frame1_rel_jpg), str(frame2_rel_jpg), ann_file.name))
                    valid_count += 1

    if not image_pairs:
        print("Error: Could not parse any valid image pairs.")
        return None, None
        
    print(f"Successfully matched {valid_count} pairs.")

    random.seed(config.SEED)
    random.shuffle(image_pairs)
    
    split_idx = int(len(image_pairs) * config.TRAIN_SPLIT)
    train_pairs = image_pairs[:split_idx]
    test_pairs = image_pairs[split_idx:]
    
    print(f"Train samples: {len(train_pairs)}, Test samples: {len(test_pairs)}")
    
    transforms = DETRTransforms(config)
    
    train_dataset = MovedObjectDataset(
        config.DATA_DIR, config.ANNOTATIONS_DIR, train_pairs, transforms=transforms, config=config
    )
    test_dataset = MovedObjectDataset(
        config.DATA_DIR, config.ANNOTATIONS_DIR, test_pairs, transforms=transforms, config=config
    )
    
    train_loader = DataLoader(
        train_dataset, batch_size=config.BATCH_SIZE, shuffle=True, 
        num_workers=config.NUM_WORKERS, collate_fn=collate_fn
    )
    test_loader = DataLoader(
        test_dataset, batch_size=config.BATCH_SIZE, shuffle=False, 
        num_workers=config.NUM_WORKERS, collate_fn=collate_fn
    )
    
    return train_loader, test_loader