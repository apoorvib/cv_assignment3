"""
Debug script to understand why predictions aren't matching ground truth
"""
import torch
import numpy as np
from training_config import *
from moved_dataset import get_dataloaders, processor
from moved_object_detector import DetrMovedObjectDetector
from training_loop import parse_index_file
import matplotlib.pyplot as plt
import matplotlib.patches as patches

def box_cxcywh_to_xyxy(x):
    """Convert center format to corner format"""
    x_c, y_c, w, h = x.unbind(-1)
    b = [(x_c - 0.5 * w), (y_c - 0.5 * h),
         (x_c + 0.5 * w), (y_c + 0.5 * h)]
    return torch.stack(b, dim=-1)

def box_iou(boxes1, boxes2):
    """Compute IoU between two sets of boxes"""
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])

    lt = torch.max(boxes1[:, None, :2], boxes2[:, :2])
    rb = torch.min(boxes1[:, None, 2:], boxes2[:, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[:, :, 0] * wh[:, :, 1]
    
    union = area1[:, None] + area2 - inter
    iou = inter / (union + 1e-6)
    return iou

def debug_sample(model, test_loader, sample_idx=0, conf_threshold=0.05):
    """Debug a specific sample in detail"""
    model.eval()
    
    print("="*80)
    print(f"DEBUGGING SAMPLE {sample_idx}")
    print("="*80)
    
    # Get specific sample
    for i, batch in enumerate(test_loader):
        if i == sample_idx:
            break
    
    with torch.no_grad():
        pv_curr = batch['pixel_values_curr'].to(DEVICE)
        pv_ref = batch['pixel_values_ref'].to(DEVICE)
        pm_curr = batch['pixel_mask_curr'].to(DEVICE)
        pm_ref = batch['pixel_mask_ref'].to(DEVICE)
        orig_sizes = batch['orig_sizes'].to(DEVICE)
        
        # Get model outputs
        outputs = model(
            pixel_values_curr=pv_curr,
            pixel_values_ref=pv_ref,
            pixel_mask_curr=pm_curr,
            pixel_mask_ref=pm_ref
        )
        
        # Post-process
        results = processor.post_process_object_detection(
            outputs, 
            target_sizes=orig_sizes, 
            threshold=conf_threshold
        )
        
        # Get predictions and ground truth
        pred = results[0]
        gt = batch['labels'][0]
        
        h_img, w_img = orig_sizes[0].cpu().numpy()
        
        print(f"\nImage size: {w_img}x{h_img}")
        
        # Ground Truth Analysis
        print(f"\n{'='*80}")
        print("GROUND TRUTH")
        print("="*80)
        
        gt_boxes_norm = gt['boxes'].cpu()
        gt_labels = gt['class_labels'].cpu()
        
        print(f"Number of GT boxes: {len(gt_boxes_norm)}")
        
        # Convert GT from center to corner format and scale to absolute
        gt_boxes_abs = box_cxcywh_to_xyxy(gt_boxes_norm)
        gt_boxes_abs[:, [0, 2]] *= w_img
        gt_boxes_abs[:, [1, 3]] *= h_img
        
        for i, (box, label) in enumerate(zip(gt_boxes_abs, gt_labels)):
            x1, y1, x2, y2 = box.numpy()
            print(f"  GT {i}: [{x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}] | "
                  f"Label: {label.item()} | "
                  f"Size: {x2-x1:.1f}x{y2-y1:.1f}")
        
        # Predictions Analysis
        print(f"\n{'='*80}")
        print(f"PREDICTIONS (threshold={conf_threshold})")
        print("="*80)
        
        pred_boxes = pred['boxes'].cpu()
        pred_scores = pred['scores'].cpu()
        pred_labels = pred['labels'].cpu()
        
        print(f"Number of predictions: {len(pred_boxes)}")
        
        if len(pred_boxes) > 0:
            for i, (box, score, label) in enumerate(zip(pred_boxes, pred_scores, pred_labels)):
                x1, y1, x2, y2 = box.numpy()
                print(f"  Pred {i}: [{x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}] | "
                      f"Score: {score:.4f} | Label: {label.item()} | "
                      f"Size: {x2-x1:.1f}x{y2-y1:.1f}")
        else:
            print("  No predictions above threshold!")
        
        # Check raw model outputs (before thresholding)
        print(f"\n{'='*80}")
        print("RAW MODEL OUTPUTS (all queries)")
        print("="*80)
        
        logits = outputs.logits[0].cpu()  # [num_queries, num_classes+1]
        boxes = outputs.pred_boxes[0].cpu()  # [num_queries, 4] in normalized coords
        
        probs = logits.softmax(-1)
        max_probs, max_classes = probs.max(-1)
        
        # Show top 10 queries by confidence
        top_indices = max_probs.topk(10).indices
        
        print("Top 10 most confident queries:")
        for rank, idx in enumerate(top_indices):
            # Convert box to absolute coordinates
            box = boxes[idx]
            x_c, y_c, w, h = box.numpy()
            x1 = (x_c - w/2) * w_img
            y1 = (y_c - h/2) * h_img
            x2 = (x_c + w/2) * w_img
            y2 = (y_c + h/2) * h_img
            
            cls = max_classes[idx].item()
            prob = max_probs[idx].item()
            
            bg_str = " [BACKGROUND]" if cls == (logits.shape[-1] - 1) else ""
            
            print(f"  {rank+1}. Query {idx.item():2d}: Class {cls} {bg_str} | "
                  f"Prob: {prob:.4f} | "
                  f"Box: [{x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}]")
        
        # IoU Analysis
        if len(pred_boxes) > 0 and len(gt_boxes_abs) > 0:
            print(f"\n{'='*80}")
            print("IoU ANALYSIS")
            print("="*80)
            
            iou_matrix = box_iou(pred_boxes, gt_boxes_abs)
            
            print(f"IoU Matrix shape: {iou_matrix.shape}")
            print(f"Max IoU: {iou_matrix.max().item():.4f}")
            print(f"Mean IoU: {iou_matrix.mean().item():.4f}")
            
            # For each GT, find best matching prediction
            for gt_idx in range(len(gt_boxes_abs)):
                best_iou, best_pred = iou_matrix[:, gt_idx].max(0)
                print(f"  GT {gt_idx} best match: Pred {best_pred.item()} "
                      f"(IoU={best_iou.item():.4f}, Score={pred_scores[best_pred]:.4f})")
        
        # Visualization
        print(f"\n{'='*80}")
        print("GENERATING VISUALIZATION")
        print("="*80)
        
        fig, ax = plt.subplots(1, 1, figsize=(14, 10))
        ax.set_xlim(0, w_img)
        ax.set_ylim(h_img, 0)
        ax.set_aspect('equal')
        ax.set_title(f'Sample {sample_idx} | GT: {len(gt_boxes_abs)} | Pred: {len(pred_boxes)}', 
                     fontsize=14, weight='bold')
        
        # Draw GT boxes (green)
        for i, (box, label) in enumerate(zip(gt_boxes_abs, gt_labels)):
            x1, y1, x2, y2 = box.numpy()
            rect = patches.Rectangle((x1, y1), x2-x1, y2-y1, 
                                    linewidth=3, edgecolor='green', 
                                    facecolor='none', label='GT' if i==0 else '')
            ax.add_patch(rect)
            ax.text(x1, y1-10, f'GT{i}:L{label.item()}', 
                   color='green', fontsize=12, weight='bold',
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
        
        # Draw predictions (red)
        for i, (box, score, label) in enumerate(zip(pred_boxes, pred_scores, pred_labels)):
            x1, y1, x2, y2 = box.numpy()
            rect = patches.Rectangle((x1, y1), x2-x1, y2-y1, 
                                    linewidth=2, edgecolor='red', 
                                    facecolor='none', alpha=0.7,
                                    label='Pred' if i==0 else '')
            ax.add_patch(rect)
            ax.text(x1, y2+20, f'P{i}:L{label.item()}({score:.2f})', 
                   color='red', fontsize=10,
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
        
        ax.legend(loc='upper right', fontsize=12)
        ax.grid(True, alpha=0.3)
        
        plt.savefig(f'debug_sample_{sample_idx}.png', dpi=150, bbox_inches='tight')
        print(f"Saved: debug_sample_{sample_idx}.png")
        plt.close()

def check_data_distribution():
    """Check if data normalization is correct"""
    print("\n" + "="*80)
    print("DATA DISTRIBUTION CHECK")
    print("="*80)
    
    data_list = parse_index_file()
    _, test_loader = get_dataloaders(data_list, BASE_DIR, batch_size=1)
    
    all_gt_boxes = []
    all_gt_sizes = []
    
    for batch in test_loader:
        gt = batch['labels'][0]
        boxes = gt['boxes'].cpu()
        all_gt_boxes.extend(boxes.numpy())
        
        # Calculate sizes
        for box in boxes:
            w = box[2].item()
            h = box[3].item()
            all_gt_sizes.append(w * h)
    
    all_gt_boxes = np.array(all_gt_boxes)
    all_gt_sizes = np.array(all_gt_sizes)
    
    print(f"\nGround Truth Statistics (normalized coordinates):")
    print(f"  Number of boxes: {len(all_gt_boxes)}")
    print(f"  X_center: mean={all_gt_boxes[:, 0].mean():.3f}, std={all_gt_boxes[:, 0].std():.3f}")
    print(f"  Y_center: mean={all_gt_boxes[:, 1].mean():.3f}, std={all_gt_boxes[:, 1].std():.3f}")
    print(f"  Width: mean={all_gt_boxes[:, 2].mean():.3f}, std={all_gt_boxes[:, 2].std():.3f}")
    print(f"  Height: mean={all_gt_boxes[:, 3].mean():.3f}, std={all_gt_boxes[:, 3].std():.3f}")
    print(f"  Area (normalized): mean={all_gt_sizes.mean():.4f}, std={all_gt_sizes.std():.4f}")
    
    if np.all((all_gt_boxes >= 0) & (all_gt_boxes <= 1)):
        print("\n✓ All boxes are in [0, 1] range")
    else:
        print("\n❌ WARNING: Some boxes outside [0, 1]!")

def main():
    print("\n" + "="*80)
    print("PREDICTION DEBUG TOOL")
    print("="*80)
    
    # Parse data
    data_list = parse_index_file()
    _, test_loader = get_dataloaders(data_list, BASE_DIR, batch_size=1)
    
    # Load model
    print(f"\nLoading model from checkpoint...")
    model = DetrMovedObjectDetector(detr_config).to(DEVICE)
    
    import glob
    pth_files = glob.glob("*.pth")
    if pth_files:
        pth_files.sort(key=os.path.getmtime)
        checkpoint_path = pth_files[-1]
        print(f"Using: {checkpoint_path}")
        try:
            state_dict = torch.load(checkpoint_path, map_location=DEVICE)
            model.load_state_dict(state_dict)
        except Exception as e:
            print(f"Error loading: {e}")
            return
    else:
        print("No checkpoint found!")
        return
    
    # Check data distribution
    check_data_distribution()
    
    # Debug specific samples
    print("\n" + "="*80)
    print("DETAILED SAMPLE ANALYSIS")
    print("="*80)
    
    for sample_idx in [0, 1, 2]:
        debug_sample(model, test_loader, sample_idx=sample_idx, conf_threshold=0.05)
        print()
    
    print("\n" + "="*80)
    print("DEBUG COMPLETE")
    print("="*80)
    print("\nCheck the generated debug_sample_*.png files")
    print("\nDIAGNOSIS:")
    print("- If predictions are in wrong locations → Model trained on wrong data format")
    print("- If no predictions → Confidence threshold too high or model not learning")
    print("- If low IoU but reasonable locations → IoU threshold too strict")
    print("\nSOLUTION: Delete old checkpoints and retrain with normalized data!")

if __name__ == "__main__":
    main()