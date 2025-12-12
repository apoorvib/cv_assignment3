"""
Evaluation metrics and visualization for DETR moved object detection
"""

import torch
import torchvision # Required for NMS
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path
from tqdm import tqdm
from collections import defaultdict
import json

import warnings
warnings.filterwarnings("ignore")

import logging
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("torch").setLevel(logging.ERROR)

class DETREvaluator:
    def __init__(self, model, test_loader, config):
        self.model = model.to(config.DEVICE)
        self.test_loader = test_loader
        self.config = config
        self.device = config.DEVICE
        
        # Class names
        self.class_names = {
            0: 'Unknown',
            1: 'Person',
            2: 'Car',
            3: 'Other Vehicle',
            4: 'Other Object',
            5: 'Bike'
        }
        
    def compute_iou(self, box1, box2):
        """Compute IoU between two boxes"""
        box1_x1 = box1[0] - box1[2] / 2
        box1_y1 = box1[1] - box1[3] / 2
        box1_x2 = box1[0] + box1[2] / 2
        box1_y2 = box1[1] + box1[3] / 2
        
        box2_x1 = box2[0] - box2[2] / 2
        box2_y1 = box2[1] - box2[3] / 2
        box2_x2 = box2[0] + box2[2] / 2
        box2_y2 = box2[1] + box2[3] / 2
        
        inter_x1 = max(box1_x1, box2_x1)
        inter_y1 = max(box1_y1, box2_y1)
        inter_x2 = min(box1_x2, box2_x2)
        inter_y2 = min(box1_y2, box2_y2)
        
        inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
        box1_area = (box1_x2 - box1_x1) * (box1_y2 - box1_y1)
        box2_area = (box2_x2 - box2_x1) * (box2_y2 - box2_y1)
        union_area = box1_area + box2_area - inter_area
        
        iou = inter_area / (union_area + 1e-6)
        return iou

    def apply_nms(self, boxes, scores, iou_threshold=0.5):
        """
        Apply Non-Maximum Suppression.
        Args:
            boxes: [N, 4] tensor in (cx, cy, w, h) format
            scores: [N] tensor
        """
        if len(boxes) == 0:
            return torch.empty(0, dtype=torch.long, device=boxes.device)

        # Convert (cx, cy, w, h) to (x1, y1, x2, y2)
        x_c, y_c, w, h = boxes.unbind(1)
        b = [x_c - 0.5 * w, y_c - 0.5 * h,
             x_c + 0.5 * w, y_c + 0.5 * h]
        boxes_xyxy = torch.stack(b, dim=1)

        # Apply NMS
        keep_indices = torchvision.ops.nms(boxes_xyxy, scores, iou_threshold)
        return keep_indices

    def match_predictions_to_targets(self, pred_boxes, pred_labels, pred_scores, 
                                     target_boxes, target_labels):
        matches = []
        used_targets = set()
        
        # Sort predictions by confidence
        sorted_indices = torch.argsort(pred_scores, descending=True)
        
        for idx in sorted_indices:
            # Note: We filter by threshold BEFORE calling this function now
            pred_box = pred_boxes[idx]
            pred_label = pred_labels[idx]
            
            best_iou = 0
            best_target_idx = -1
            
            for target_idx in range(len(target_boxes)):
                if target_idx in used_targets:
                    continue
                
                # Check label match
                target_label = target_labels[target_idx]
                if pred_label != target_label:
                    continue
                    
                target_box = target_boxes[target_idx]
                iou = self.compute_iou(pred_box.cpu().numpy(), target_box.cpu().numpy())
                
                if iou > best_iou and iou >= self.config.IOU_THRESHOLD:
                    best_iou = iou
                    best_target_idx = target_idx
            
            if best_target_idx >= 0:
                matches.append({
                    'pred_idx': idx.item(),
                    'target_idx': best_target_idx,
                    'iou': best_iou,
                    'label': pred_label.item()
                })
                used_targets.add(best_target_idx)
        
        return matches, used_targets
    
    def evaluate(self):
        """Compute evaluation metrics"""
        self.model.eval()
        
        all_metrics = defaultdict(lambda: {'tp': 0, 'fp': 0, 'fn': 0})
        
        print("\nEvaluating model...")
        
        with torch.no_grad():
            for images, targets, paths in tqdm(self.test_loader, desc="Evaluation"):
                images = images.to(self.device)
                outputs = self.model(pixel_values=images)
                
                for i in range(len(images)):
                    logits = outputs.logits[i]
                    pred_boxes = outputs.pred_boxes[i]
                    
                    pred_scores = torch.softmax(logits, dim=-1)
                    # FIX 1: Ignore Background class for logic
                    pred_labels = torch.argmax(pred_scores[:, :-1], dim=-1)
                    pred_scores_max = torch.max(pred_scores[:, :-1], dim=-1)[0]
                    
                    # Basic Filtering
                    valid_mask = (pred_labels < self.config.NUM_CLASSES) & \
                                 (pred_scores_max > self.config.CONFIDENCE_THRESHOLD)
                    
                    pred_boxes_valid = pred_boxes[valid_mask]
                    pred_labels_valid = pred_labels[valid_mask]
                    pred_scores_valid = pred_scores_max[valid_mask]
                    
                    # FIX 2: Apply NMS here (Fixes Metrics)
                    if len(pred_boxes_valid) > 0:
                        keep = self.apply_nms(pred_boxes_valid, pred_scores_valid, iou_threshold=0.5)
                        pred_boxes_valid = pred_boxes_valid[keep]
                        pred_labels_valid = pred_labels_valid[keep]
                        pred_scores_valid = pred_scores_valid[keep]

                    # Get ground truth
                    target_boxes = targets[i]['boxes']
                    # Handle 'class_labels' vs 'labels'
                    target_labels = targets[i].get('class_labels', targets[i].get('labels'))

                    matches, used_targets = self.match_predictions_to_targets(
                        pred_boxes_valid, pred_labels_valid, pred_scores_valid,
                        target_boxes, target_labels
                    )
                    
                    for match in matches:
                        label = match['label']
                        all_metrics[label]['tp'] += 1
                    
                    # FP: Any prediction remaining after NMS that didn't match a target
                    for idx in range(len(pred_labels_valid)):
                        label = pred_labels_valid[idx].item()
                        if not any(m['pred_idx'] == idx for m in matches):
                            all_metrics[label]['fp'] += 1
                    
                    # FN: Any target not matched
                    for idx, label in enumerate(target_labels):
                        label = label.item()
                        if idx not in used_targets:
                            all_metrics[label]['fn'] += 1
        
        results = self._calculate_metrics(all_metrics)
        return results
    
    def _calculate_metrics(self, all_metrics):
        results = {}
        for class_id in range(self.config.NUM_CLASSES):
            metrics = all_metrics[class_id]
            tp = metrics['tp']
            fp = metrics['fp']
            fn = metrics['fn']
            
            precision = tp / (tp + fp + 1e-6)
            recall = tp / (tp + fn + 1e-6)
            f1 = 2 * (precision * recall) / (precision + recall + 1e-6)
            
            results[class_id] = {
                'class_name': self.class_names[class_id],
                'precision': precision, 'recall': recall, 'f1': f1,
                'tp': tp, 'fp': fp, 'fn': fn
            }
        
        total_tp = sum(all_metrics[c]['tp'] for c in range(self.config.NUM_CLASSES))
        total_fp = sum(all_metrics[c]['fp'] for c in range(self.config.NUM_CLASSES))
        total_fn = sum(all_metrics[c]['fn'] for c in range(self.config.NUM_CLASSES))
        
        overall_precision = total_tp / (total_tp + total_fp + 1e-6)
        overall_recall = total_tp / (total_tp + total_fn + 1e-6)
        overall_f1 = 2 * (overall_precision * overall_recall) / (overall_precision + overall_recall + 1e-6)
        
        results['overall'] = {
            'precision': overall_precision, 'recall': overall_recall, 'f1': overall_f1,
            'tp': total_tp, 'fp': total_fp, 'fn': total_fn
        }
        return results
    
    def print_results(self, results):
        print("\n" + "="*70)
        print("EVALUATION RESULTS")
        print("="*70)
        print(f"\n{'Class':<20} {'Precision':<12} {'Recall':<12} {'F1':<12} {'TP/FP/FN'}")
        print("-"*70)
        for class_id in range(self.config.NUM_CLASSES):
            r = results[class_id]
            print(f"{r['class_name']:<20} {r['precision']:<12.4f} {r['recall']:<12.4f} "
                  f"{r['f1']:<12.4f} {r['tp']}/{r['fp']}/{r['fn']}")
        print("-"*70)
        r = results['overall']
        print(f"{'Overall':<20} {r['precision']:<12.4f} {r['recall']:<12.4f} "
              f"{r['f1']:<12.4f} {r['tp']}/{r['fp']}/{r['fn']}")
        print("="*70 + "\n")
    
    def save_results(self, results, filename='evaluation_results.json'):
        output_path = Path(self.config.OUTPUT_DIR) / filename
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=4)
        print(f"Results saved to {output_path}")
    
    def visualize_predictions(self, num_samples=5):
        self.model.eval()
        output_dir = Path(self.config.OUTPUT_DIR) / 'visualizations'
        output_dir.mkdir(exist_ok=True)
        sample_count = 0
        with torch.no_grad():
            for images, targets, paths in self.test_loader:
                if sample_count >= num_samples: break
                images_device = images.to(self.device)
                outputs = self.model(pixel_values=images_device)
                for i in range(len(images)):
                    if sample_count >= num_samples: break
                    self._visualize_single_prediction(
                        images[i], outputs, i, targets[i], paths[i], output_dir, sample_count
                    )
                    sample_count += 1
        print(f"\nVisualizations saved to {output_dir}")
    
    def _visualize_single_prediction(self, image, outputs, idx, target, path, output_dir, sample_id):
        # Denormalize
        mean = torch.tensor(self.config.NORMALIZE_MEAN).view(3, 1, 1)
        std = torch.tensor(self.config.NORMALIZE_STD).view(3, 1, 1)
        image_denorm = image * std + mean
        image_denorm = torch.clamp(image_denorm, 0, 1)
        
        logits = outputs.logits[idx]
        pred_boxes = outputs.pred_boxes[idx]
        
        pred_scores = torch.softmax(logits, dim=-1)
        # FIX 1: Ignore background
        pred_labels = torch.argmax(pred_scores[:, :-1], dim=-1)
        pred_scores_max = torch.max(pred_scores[:, :-1], dim=-1)[0]
        
        valid_mask = (pred_labels < self.config.NUM_CLASSES) & \
                     (pred_scores_max > self.config.CONFIDENCE_THRESHOLD)
        
        # Keep as Tensors for NMS
        pred_boxes_valid = pred_boxes[valid_mask]
        pred_labels_valid = pred_labels[valid_mask]
        pred_scores_valid = pred_scores_max[valid_mask]

        # FIX 2: Apply NMS (Fixes Visualization Error)
        if len(pred_boxes_valid) > 0:
            keep = self.apply_nms(pred_boxes_valid, pred_scores_valid, iou_threshold=0.5)
            pred_boxes_valid = pred_boxes_valid[keep]
            pred_labels_valid = pred_labels_valid[keep]
            pred_scores_valid = pred_scores_valid[keep]

        # NOW convert to numpy
        pred_boxes_valid = pred_boxes_valid.cpu().numpy()
        pred_labels_valid = pred_labels_valid.cpu().numpy()
        pred_scores_valid = pred_scores_valid.cpu().numpy()
        
        # Plot
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
        ax1.imshow(image_denorm.permute(1, 2, 0).numpy())
        ax1.set_title("Ground Truth")
        ax1.axis('off')
        
        target_labels = target.get('class_labels', target.get('labels'))
        for box, label in zip(target['boxes'], target_labels):
            self._draw_box(ax1, box.numpy(), label.item(), image.shape[1:])
        
        ax2.imshow(image_denorm.permute(1, 2, 0).numpy())
        ax2.set_title("Predictions")
        ax2.axis('off')
        
        for box, label, score in zip(pred_boxes_valid, pred_labels_valid, pred_scores_valid):
            self._draw_box(ax2, box, label, image.shape[1:], score)
        
        plt.tight_layout()
        plt.savefig(output_dir / f'prediction_{sample_id}.png', dpi=150, bbox_inches='tight')
        plt.close()
    
    def _draw_box(self, ax, box, label, img_shape, score=None):
        h, w = img_shape
        x_center, y_center, width, height = box
        x1 = (x_center - width / 2) * w
        y1 = (y_center - height / 2) * h
        box_width = width * w
        box_height = height * h
        
        rect = patches.Rectangle(
            (x1, y1), box_width, box_height,
            linewidth=2, edgecolor='red' if score is None else 'blue',
            facecolor='none'
        )
        ax.add_patch(rect)
        label_text = self.class_names.get(label, f'Class {label}')
        if score is not None:
            label_text += f' {score:.2f}'
        ax.text(x1, y1 - 5, label_text, color='white', fontsize=10,
                bbox=dict(boxstyle='round', facecolor='red' if score is None else 'blue', alpha=0.7))