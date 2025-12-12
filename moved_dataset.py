import torch
from torch.utils.data import Dataset, DataLoader
import os
from PIL import Image
from transformers import DetrImageProcessor
from torchvision.ops import box_iou
from training_config import *

# Initialize processor globally
processor = DetrImageProcessor.from_pretrained(MODEL_NAME)

class ViratMovedDataset(Dataset):
    def __init__(self, annotation_list, img_dir, processor, iou_threshold=0.1, base_dir="data/base/cv_data_hw2"):
        self.data = annotation_list
        self.img_dir = img_dir
        self.processor = processor
        self.iou_threshold = iou_threshold
        self.base_dir = base_dir

    def __len__(self):
        return len(self.data)

    def _filter_targets(self, ref_boxes, ref_labels, curr_boxes, curr_labels):
        """
        Filters boxes to keep only those that have moved or are new.
        NOTE: Boxes are in normalized COCO format [x_center, y_center, w, h]
        """
        if isinstance(curr_boxes, list): 
            curr_boxes = torch.tensor(curr_boxes, dtype=torch.float32)
        if isinstance(ref_boxes, list): 
            ref_boxes = torch.tensor(ref_boxes, dtype=torch.float32)
        if isinstance(curr_labels, list): 
            curr_labels = torch.tensor(curr_labels, dtype=torch.long)
        if isinstance(ref_labels, list): 
            ref_labels = torch.tensor(ref_labels, dtype=torch.long)

        # Handle empty current boxes
        if len(curr_boxes) == 0:
            return torch.empty((0, 4)), torch.empty((0,), dtype=torch.long)
        
        # Convert from center format [cx, cy, w, h] to corner format [x1, y1, x2, y2]
        def cxcywh_to_xyxy(boxes):
            x_c, y_c, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
            x1 = x_c - w / 2
            y1 = y_c - h / 2
            x2 = x_c + w / 2
            y2 = y_c + h / 2
            return torch.stack([x1, y1, x2, y2], dim=1)
        
        curr_xyxy = cxcywh_to_xyxy(curr_boxes)

        # If no ref boxes, all current boxes are new
        if len(ref_boxes) == 0:
            return curr_boxes, curr_labels

        ref_xyxy = cxcywh_to_xyxy(ref_boxes)

        # Compute IoU matrix
        ious = box_iou(curr_xyxy, ref_xyxy)  # [N_curr, N_ref]
        max_ious, max_indices = ious.max(dim=1)
        
        # Logic 1: Low IoU = New Object
        is_new = max_ious < self.iou_threshold
        
        # Logic 2: High IoU but Class Change = Changed Object
        matched_ref_labels = ref_labels[max_indices]
        is_class_change = (max_ious >= self.iou_threshold) & (curr_labels != matched_ref_labels)
        
        keep_mask = is_new | is_class_change
        
        return curr_boxes[keep_mask], curr_labels[keep_mask]

    def __getitem__(self, idx):
        item = self.data[idx]
        
        # Load Images
        ref_path = os.path.join(self.base_dir, item['ref_img'])
        curr_path = os.path.join(self.base_dir, item['curr_img'])
        
        try:
            ref_img = Image.open(ref_path).convert("RGB")
            curr_img = Image.open(curr_path).convert("RGB")
        except Exception as e:
            print(f"Error loading {ref_path} or {curr_path}: {e}")
            return self.__getitem__((idx + 1) % len(self.data))

        # Get original image dimensions
        img_width, img_height = curr_img.size
        
        # Filter Targets (moved/changed objects only)
        target_boxes, target_labels = self._filter_targets(
            item['ref_boxes'], item['ref_labels'],
            item['curr_boxes'], item['curr_labels']
        )
        
        # CRITICAL FIX: Convert boxes to ABSOLUTE coordinates for processor
        # Processor expects [x_min, y_min, width, height] in ABSOLUTE pixels
        formatted_annotations = {'image_id': idx, 'annotations': []}
        
        for i, (box, label) in enumerate(zip(target_boxes, target_labels)):
            # box is [x_center_norm, y_center_norm, w_norm, h_norm]
            x_c_norm, y_c_norm, w_norm, h_norm = box.tolist()
            
            # Convert to absolute coordinates
            x_c_abs = x_c_norm * img_width
            y_c_abs = y_c_norm * img_height
            w_abs = w_norm * img_width
            h_abs = h_norm * img_height
            
            # Convert to corner format [x_min, y_min, w, h] in absolute coords
            x_min = x_c_abs - w_abs / 2
            y_min = y_c_abs - h_abs / 2
            
            formatted_annotations['annotations'].append({
                'id': f"{idx}_{i}", 
                'bbox': [x_min, y_min, w_abs, h_abs],  # ABSOLUTE coordinates
                'category_id': label.item(),
                'area': w_abs * h_abs,
                'iscrowd': 0
            })

        # Process images - processor will handle normalization internally
        encoding_curr = self.processor(
            images=curr_img, 
            annotations=formatted_annotations, 
            return_tensors="pt"
        )
        
        encoding_ref = self.processor(
            images=ref_img, 
            return_tensors="pt"
        )
        
        return {
            "pixel_values_curr": encoding_curr["pixel_values"].squeeze(0),
            "pixel_mask_curr": encoding_curr["pixel_mask"].squeeze(0),
            "pixel_values_ref": encoding_ref["pixel_values"].squeeze(0),
            "pixel_mask_ref": encoding_ref["pixel_mask"].squeeze(0),
            "labels": encoding_curr["labels"][0],
            "orig_size": torch.tensor(curr_img.size[::-1])  # (h, w)
        }

def get_dataloaders(annotation_list, img_dir, batch_size=BATCH_SIZE):
    # Split Data
    split_idx = int(TRAIN_SPLIT * len(annotation_list))
    train_data = annotation_list[:split_idx]
    test_data = annotation_list[split_idx:]
    
    print(f"Train/Test Split: {len(train_data)}/{len(test_data)}")
    
    train_dataset = ViratMovedDataset(train_data, img_dir, processor)
    test_dataset = ViratMovedDataset(test_data, img_dir, processor)
    
    def collate_fn(batch):
        return {
            'pixel_values_curr': torch.stack([x['pixel_values_curr'] for x in batch]),
            'pixel_mask_curr': torch.stack([x['pixel_mask_curr'] for x in batch]),
            'pixel_values_ref': torch.stack([x['pixel_values_ref'] for x in batch]),
            'pixel_mask_ref': torch.stack([x['pixel_mask_ref'] for x in batch]),
            'labels': [x['labels'] for x in batch],
            'orig_sizes': torch.stack([x['orig_size'] for x in batch])
        }
        
    train_loader = DataLoader(train_dataset, batch_size=batch_size, collate_fn=collate_fn, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, collate_fn=collate_fn, shuffle=False)
    
    return train_loader, test_loader