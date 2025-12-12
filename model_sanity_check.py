"""
Quick sanity check: Is the model making ANY reasonable predictions?
"""
import torch
import numpy as np
from training_config import *
from moved_dataset import get_dataloaders, processor
from moved_object_detector import DetrMovedObjectDetector
from training_loop import parse_index_file

def quick_check():
    print("="*60)
    print("QUICK SANITY CHECK")
    print("="*60)
    
    # Load data
    data_list = parse_index_file()
    _, test_loader = get_dataloaders(data_list, BASE_DIR, batch_size=1)
    
    # Load model
    model = DetrMovedObjectDetector(detr_config).to(DEVICE)
    
    import glob
    pth_files = glob.glob("*.pth") + glob.glob("*.pt")
    if pth_files:
        pth_files.sort(key=os.path.getmtime)
        checkpoint = pth_files[-1]
        print(f"Loading: {checkpoint}")
        model.load_state_dict(torch.load(checkpoint, map_location=DEVICE))
    else:
        print("No checkpoint found!")
        return
    
    model.eval()
    
    # Check 5 samples
    print("\nChecking 5 samples...")
    print("-"*60)
    
    total_gt = 0
    total_pred_any = 0
    total_pred_conf_01 = 0
    total_pred_conf_05 = 0
    
    with torch.no_grad():
        for i, batch in enumerate(test_loader):
            if i >= 5:
                break
            
            pv_curr = batch['pixel_values_curr'].to(DEVICE)
            pv_ref = batch['pixel_values_ref'].to(DEVICE)
            pm_curr = batch['pixel_mask_curr'].to(DEVICE)
            pm_ref = batch['pixel_mask_ref'].to(DEVICE)
            orig_sizes = batch['orig_sizes'].to(DEVICE)
            
            outputs = model(
                pixel_values_curr=pv_curr,
                pixel_values_ref=pv_ref,
                pixel_mask_curr=pm_curr,
                pixel_mask_ref=pm_ref
            )
            
            # Get predictions at different thresholds
            results_any = processor.post_process_object_detection(
                outputs, target_sizes=orig_sizes, threshold=0.01
            )
            results_01 = processor.post_process_object_detection(
                outputs, target_sizes=orig_sizes, threshold=0.1
            )
            results_05 = processor.post_process_object_detection(
                outputs, target_sizes=orig_sizes, threshold=0.5
            )
            
            gt = batch['labels'][0]
            n_gt = len(gt['boxes'])
            n_pred_any = len(results_any[0]['boxes'])
            n_pred_01 = len(results_01[0]['boxes'])
            n_pred_05 = len(results_05[0]['boxes'])
            
            total_gt += n_gt
            total_pred_any += n_pred_any
            total_pred_conf_01 += n_pred_01
            total_pred_conf_05 += n_pred_05
            
            print(f"Sample {i}: GT={n_gt} | "
                  f"Pred(0.01)={n_pred_any} | "
                  f"Pred(0.1)={n_pred_01} | "
                  f"Pred(0.5)={n_pred_05}")
            
            # Show top prediction
            if len(results_01[0]['boxes']) > 0:
                top_box = results_01[0]['boxes'][0].cpu().numpy()
                top_score = results_01[0]['scores'][0].cpu().item()
                top_label = results_01[0]['labels'][0].cpu().item()
                print(f"  Top pred: [{top_box[0]:.0f}, {top_box[1]:.0f}, "
                      f"{top_box[2]:.0f}, {top_box[3]:.0f}] "
                      f"score={top_score:.3f} label={top_label}")
            
            # Show GT
            if n_gt > 0:
                gt_box = gt['boxes'][0].cpu().numpy()
                h, w = orig_sizes[0].cpu().numpy()
                # Convert from center to corner
                x_c, y_c, w_box, h_box = gt_box
                x1 = (x_c - w_box/2) * w
                y1 = (y_c - h_box/2) * h
                x2 = (x_c + w_box/2) * w
                y2 = (y_c + h_box/2) * h
                gt_label = gt['class_labels'][0].cpu().item()
                print(f"  GT box:  [{x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f}] "
                      f"label={gt_label}")
    
    print("-"*60)
    print(f"\nSummary:")
    print(f"  Total GT: {total_gt}")
    print(f"  Avg predictions (0.01): {total_pred_any/5:.1f}")
    print(f"  Avg predictions (0.10): {total_pred_conf_01/5:.1f}")
    print(f"  Avg predictions (0.50): {total_pred_conf_05/5:.1f}")
    
    print("\n" + "="*60)
    print("DIAGNOSIS")
    print("="*60)
    
    if total_pred_any == 0:
        print("❌ Model makes NO predictions even at 0.01 threshold")
        print("   → Model collapsed or not learning")
        print("   → Check training loss - should decrease")
        print("   → Try: Restart training with lower learning rate")
    elif total_pred_any > total_gt * 20:
        print("⚠ WAY too many predictions (20x GT count)")
        print(f"   → Predicting {total_pred_any/5:.0f} vs {total_gt/5:.0f} GT")
        print("   → Increase eos_coef or use higher confidence threshold")
    elif total_pred_conf_01 < total_gt * 0.5:
        print("⚠ Too few predictions at 0.1 threshold")
        print("   → Model is too conservative")
        print("   → Lower eos_coef or train longer")
    elif total_pred_conf_01 > total_gt * 3:
        print("⚠ Too many false positives")
        print("   → Increase eos_coef or confidence threshold")
    else:
        print("✓ Prediction count seems reasonable")
        print("   → Check if predictions are in correct locations")
        print("   → Run debug_predictions.py to visualize")

if __name__ == "__main__":
    quick_check()