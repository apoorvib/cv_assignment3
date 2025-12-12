import torch
import os
import numpy as np
from tqdm import tqdm
from training_config import *
from moved_dataset import get_dataloaders, processor
from moved_object_detector import DetrMovedObjectDetector
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# --- Helper Functions ---

def box_cxcywh_to_xyxy(x):
    x_c, y_c, w, h = x.unbind(-1)
    b = [(x_c - 0.5 * w), (y_c - 0.5 * h),
         (x_c + 0.5 * w), (y_c + 0.5 * h)]
    return torch.stack(b, dim=-1)

def box_iou(boxes1, boxes2):
    """
    Computes IoU between two sets of boxes.
    Returns: [N, M] Tensor of IoU values
    """
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])

    lt = torch.max(boxes1[:, None, :2], boxes2[:, :2])
    rb = torch.min(boxes1[:, None, 2:], boxes2[:, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[:, :, 0] * wh[:, :, 1]
    
    union = area1[:, None] + area2 - inter
    iou = inter / (union + 1e-6)
    return iou

def analyze_confidence_distribution(model, test_loader, device=DEVICE, num_samples=10):
    """Analyze the confidence score distribution to find optimal threshold"""
    model.eval()
    all_scores = []
    
    print("\n=== Confidence Distribution Analysis ===")
    
    with torch.no_grad():
        for i, batch in enumerate(tqdm(test_loader, desc="Analyzing confidence")):
            if i >= num_samples:
                break
                
            pv_curr = batch['pixel_values_curr'].to(device)
            pv_ref = batch['pixel_values_ref'].to(device)
            pm_curr = batch['pixel_mask_curr'].to(device)
            pm_ref = batch['pixel_mask_ref'].to(device)
            
            outputs = model(
                pixel_values_curr=pv_curr,
                pixel_values_ref=pv_ref,
                pixel_mask_curr=pm_curr,
                pixel_mask_ref=pm_ref
            )
            
            # Get raw probabilities for all queries
            logits = outputs.logits  # [B, num_queries, num_classes+1]
            probs = logits.softmax(-1)  # [B, num_queries, num_classes+1]
            
            # Max probability across classes (excluding background)
            max_probs = probs[:, :, :-1].max(-1)[0]  # [B, num_queries]
            all_scores.extend(max_probs.flatten().cpu().numpy())
    
    all_scores = np.array(all_scores)
    
    print(f"\nScore Statistics:")
    print(f"  Min: {all_scores.min():.6f}")
    print(f"  Max: {all_scores.max():.6f}")
    print(f"  Mean: {all_scores.mean():.6f}")
    print(f"  Median: {np.median(all_scores):.6f}")
    print(f"  Std: {all_scores.std():.6f}")
    
    percentiles = [50, 75, 90, 95, 99]
    print(f"\nPercentiles:")
    for p in percentiles:
        print(f"  {p}th: {np.percentile(all_scores, p):.6f}")
    
    # Suggest thresholds
    suggested_thresholds = [
        np.percentile(all_scores, 90),
        np.percentile(all_scores, 95),
        np.percentile(all_scores, 99)
    ]
    print(f"\nSuggested thresholds to try: {[f'{t:.4f}' for t in suggested_thresholds]}")
    
    return suggested_thresholds

def visualize_predictions(model, test_loader, device=DEVICE, num_samples=5, conf_threshold=0.05):
    """Visualize predictions vs ground truth for debugging"""
    model.eval()
    
    vis_dir = "evaluation_visualizations"
    os.makedirs(vis_dir, exist_ok=True)
    
    print(f"\n=== Generating Visualizations (threshold={conf_threshold}) ===")
    
    with torch.no_grad():
        for i, batch in enumerate(test_loader):
            if i >= num_samples:
                break
                
            pv_curr = batch['pixel_values_curr'].to(device)
            pv_ref = batch['pixel_values_ref'].to(device)
            pm_curr = batch['pixel_mask_curr'].to(device)
            pm_ref = batch['pixel_mask_ref'].to(device)
            orig_sizes = batch['orig_sizes'].to(device)
            
            outputs = model(
                pixel_values_curr=pv_curr,
                pixel_values_ref=pv_ref,
                pixel_mask_curr=pm_curr,
                pixel_mask_ref=pm_ref
            )
            
            results = processor.post_process_object_detection(
                outputs, 
                target_sizes=orig_sizes, 
                threshold=conf_threshold
            )
            
            # Visualize first image in batch
            pred = results[0]
            gt = batch['labels'][0]
            
            fig, ax = plt.subplots(1, 1, figsize=(12, 8))
            
            # Create blank image (we don't have actual pixels, just boxes)
            h, w = orig_sizes[0].cpu().numpy()
            ax.set_xlim(0, w)
            ax.set_ylim(h, 0)
            ax.set_aspect('equal')
            
            # Draw ground truth boxes (green)
            gt_boxes_norm = gt['boxes'].cpu()
            gt_boxes_abs = box_cxcywh_to_xyxy(gt_boxes_norm)
            gt_boxes_abs[:, [0, 2]] *= w
            gt_boxes_abs[:, [1, 3]] *= h
            
            for box, label in zip(gt_boxes_abs, gt['class_labels']):
                x1, y1, x2, y2 = box.numpy()
                rect = patches.Rectangle((x1, y1), x2-x1, y2-y1, 
                                        linewidth=2, edgecolor='green', 
                                        facecolor='none', label='GT')
                ax.add_patch(rect)
                ax.text(x1, y1-5, f'GT:{label.item()}', 
                       color='green', fontsize=8, weight='bold')
            
            # Draw predictions (red)
            pred_boxes = pred['boxes'].cpu()
            pred_scores = pred['scores'].cpu()
            pred_labels = pred['labels'].cpu()
            
            for box, score, label in zip(pred_boxes, pred_scores, pred_labels):
                x1, y1, x2, y2 = box.numpy()
                rect = patches.Rectangle((x1, y1), x2-x1, y2-y1, 
                                        linewidth=2, edgecolor='red', 
                                        facecolor='none', alpha=0.6)
                ax.add_patch(rect)
                ax.text(x1, y2+15, f'P:{label.item()} ({score:.3f})', 
                       color='red', fontsize=8)
            
            ax.set_title(f'Sample {i} | GT: {len(gt_boxes_abs)} | Pred: {len(pred_boxes)}')
            ax.legend(['Ground Truth', 'Prediction'])
            
            plt.savefig(os.path.join(vis_dir, f'sample_{i}.png'), dpi=100, bbox_inches='tight')
            plt.close()
    
    print(f"Saved visualizations to {vis_dir}/")

def calculate_precision_recall(model, test_loader, device=DEVICE, conf_threshold=0.05, iou_threshold=0.2):
    model.eval()
    true_positives = 0
    false_positives = 0
    false_negatives = 0
    
    total_gt = 0
    total_preds = 0
    
    print(f"\nRunning Eval with Conf Threshold: {conf_threshold}, IoU Threshold: {iou_threshold}")
    
    with torch.no_grad():
        for i, batch in enumerate(tqdm(test_loader, desc="Evaluating")):
            pv_curr = batch['pixel_values_curr'].to(device)
            pv_ref = batch['pixel_values_ref'].to(device)
            pm_curr = batch['pixel_mask_curr'].to(device)
            pm_ref = batch['pixel_mask_ref'].to(device)
            orig_sizes = batch['orig_sizes'].to(device)
            
            outputs = model(
                pixel_values_curr=pv_curr,
                pixel_values_ref=pv_ref,
                pixel_mask_curr=pm_curr,
                pixel_mask_ref=pm_ref
            )
            
            results = processor.post_process_object_detection(
                outputs, 
                target_sizes=orig_sizes, 
                threshold=conf_threshold
            )

            for pred, gt in zip(results, batch['labels']):
                pred_boxes = pred['boxes'].cpu()
                pred_scores = pred['scores'].cpu()
                
                # GT Handling
                h_img, w_img = orig_sizes[0].cpu().numpy()
                gt_boxes_norm = gt['boxes'].cpu()
                gt_boxes_abs = box_cxcywh_to_xyxy(gt_boxes_norm)
                gt_boxes_abs[:, [0, 2]] *= w_img
                gt_boxes_abs[:, [1, 3]] *= h_img
                
                total_gt += len(gt_boxes_abs)
                total_preds += len(pred_boxes)

                if len(gt_boxes_abs) == 0:
                    false_positives += len(pred_boxes)
                    continue
                
                if len(pred_boxes) == 0:
                    false_negatives += len(gt_boxes_abs)
                    continue
                
                # Calculate IoU Matrix
                iou_matrix = box_iou(pred_boxes, gt_boxes_abs)
                
                matched_gt_indices = set()
                
                # Greedy Matching
                sorted_idx = torch.argsort(pred_scores, descending=True)
                
                for idx in sorted_idx:
                    if iou_matrix.shape[1] == 0: break
                    
                    max_iou, max_idx = torch.max(iou_matrix[idx], dim=0)
                    
                    if max_iou.item() >= iou_threshold:
                        if max_idx.item() not in matched_gt_indices:
                            true_positives += 1
                            matched_gt_indices.add(max_idx.item())
                        else:
                            false_positives += 1
                    else:
                        false_positives += 1
                        
                false_negatives += len(gt_boxes_abs) - len(matched_gt_indices)

    precision = true_positives / (true_positives + false_positives + 1e-6)
    recall = true_positives / (true_positives + false_negatives + 1e-6)
    f1 = 2 * (precision * recall) / (precision + recall + 1e-6)
    
    return {
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "TP": true_positives,
        "FP": false_positives,
        "FN": false_negatives,
        "Total GT": total_gt,
        "Total Preds": total_preds
    }

def evaluate_multiple_thresholds(model, test_loader, device=DEVICE, thresholds=None, iou_threshold=0.2):
    """Evaluate at multiple confidence thresholds to find optimal operating point"""
    if thresholds is None:
        thresholds = [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5]
    
    print("\n=== Multi-Threshold Evaluation ===")
    results_list = []
    
    for thresh in thresholds:
        metrics = calculate_precision_recall(model, test_loader, device=device, conf_threshold=thresh, iou_threshold=iou_threshold)
        metrics['threshold'] = thresh
        results_list.append(metrics)
    
    print("\n" + "="*80)
    print(f"{'Threshold':<12} {'Precision':<12} {'Recall':<12} {'F1':<12} {'TP':<8} {'FP':<8} {'FN':<8}")
    print("="*80)
    
    for r in results_list:
        print(f"{r['threshold']:<12.3f} {r['Precision']:<12.4f} {r['Recall']:<12.4f} "
              f"{r['F1']:<12.4f} {r['TP']:<8} {r['FP']:<8} {r['FN']:<8}")
    
    print("="*80)
    
    # Find best F1
    best_idx = max(range(len(results_list)), key=lambda i: results_list[i]['F1'])
    best = results_list[best_idx]
    print(f"\nBest F1 Score: {best['F1']:.4f} at threshold {best['threshold']:.3f}")
    
    return results_list

def main():
    from training_loop import parse_index_file
    data_list = parse_index_file()
    
    if not data_list:
        print("Error: Could not parse data list.")
        return

    _, test_loader = get_dataloaders(data_list, BASE_DIR, batch_size=1)
    
    print(f"Loading model: {MODEL_NAME}...")
    model = DetrMovedObjectDetector(detr_config).to(DEVICE)
    
    # Auto-detect latest checkpoint
    checkpoint_path = f"detr_moved_ep{NUM_EPOCHS-1}.pth" 
    if not os.path.exists(checkpoint_path):
        import glob
        pth_files = glob.glob("*.pth")
        if pth_files:
            pth_files.sort(key=os.path.getmtime)
            checkpoint_path = pth_files[-1]
            print(f"Using latest checkpoint: {checkpoint_path}")
    
    print(f"Loading weights from {checkpoint_path}...")
    try:
        state_dict = torch.load(checkpoint_path, map_location=DEVICE)
        model.load_state_dict(state_dict)
    except Exception as e:
        print(f"Error loading weights: {e}")
        return
    
    print(f"Starting evaluation on {len(test_loader.dataset)} samples...")
    
    # Step 1: Analyze confidence distribution
    suggested_thresholds = analyze_confidence_distribution(model, test_loader, num_samples=20)
    
    # Step 2: Visualize some predictions
    visualize_predictions(model, test_loader, num_samples=5, conf_threshold=0.05)
    
    # Step 3: Evaluate at multiple thresholds
    thresholds_to_test = [0.001, 0.005, 0.01, 0.05, 0.1] + suggested_thresholds
    thresholds_to_test = sorted(list(set(thresholds_to_test)))
    
    print(f"\n=== Testing with IoU threshold: 0.5 (standard) ===")
    results = evaluate_multiple_thresholds(model, test_loader, thresholds=thresholds_to_test, iou_threshold=0.05)
    
    # Step 4: Final detailed report
    print("\n" + "="*50)
    print(f"FINAL EVALUATION REPORT")
    print(f"Model: {FINE_TUNE_STRATEGY}")
    print(f"Checkpoint: {checkpoint_path}")
    print("="*50)

if __name__ == "__main__":
    main()
