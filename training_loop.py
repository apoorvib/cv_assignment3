import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import StepLR
from hungarian_matcher_loss import DetrHungarianMatcher, DetrLoss
from moved_object_detector import DetrMovedObjectDetector
from moved_dataset import get_dataloaders
from training_config import *
import os
from PIL import Image

def parse_index_file():
    """
    Parses the index.txt and constructs matched annotation paths.
    CRITICAL FIX: Now normalizes box coordinates to [0, 1] range!
    """
    if not os.path.exists(INDEX_FILE):
        print(f"Error: Index file not found at {INDEX_FILE}.")
        return []
        
    print(f"Reading index file: {INDEX_FILE}")
    annotation_list = []
    
    with open(INDEX_FILE, 'r') as f:
        lines = f.readlines()
        print(f"Index contains {len(lines)} lines.")
        
        for idx, line in enumerate(lines):
            parts = line.strip().split(',')
            if len(parts) < 4: continue
            
            ref_img_path = parts[0]
            curr_img_path = parts[2]
            
            # Get image dimensions for normalization
            full_curr_path = os.path.join("data/base/cv_data_hw2", curr_img_path)
            try:
                with Image.open(full_curr_path) as img:
                    img_width, img_height = img.size
            except Exception as e:
                if idx < 3:
                    print(f"[DEBUG] Could not open image {full_curr_path}: {e}")
                continue
            
            # Construct matched filename
            folder_name = os.path.basename(os.path.dirname(ref_img_path))
            ref_name = os.path.splitext(os.path.basename(ref_img_path))[0]
            curr_name = os.path.splitext(os.path.basename(curr_img_path))[0]
            matched_filename = f"{folder_name}-{ref_name}-{curr_name}_match.txt"
            full_path = os.path.join(ANN_DIR, matched_filename)
            
            if not os.path.exists(full_path):
                if idx < 3: 
                    print(f"[DEBUG] Matched file not found: {full_path}")
                continue

            # Parse matched annotation
            ref_boxes, ref_labels = [], []
            curr_boxes, curr_labels = [], []
            
            with open(full_path, 'r') as tf:
                file_lines = tf.readlines()
                
                for i in range(0, len(file_lines), 2):
                    if i + 1 >= len(file_lines): break
                    
                    line_old = file_lines[i].strip().split()
                    line_new = file_lines[i+1].strip().split()
                    
                    if len(line_old) < 6 or len(line_new) < 6: continue
                    
                    try:
                        # Parse boxes (they're in absolute coordinates: x, y, w, h)
                        r_x, r_y, r_w, r_h = [float(line_old[j]) for j in range(1, 5)]
                        r_lbl = int(line_old[5])
                        
                        c_x, c_y, c_w, c_h = [float(line_new[j]) for j in range(1, 5)]
                        c_lbl = int(line_new[5])
                        
                        # CRITICAL FIX: Normalize to [0, 1] and convert to center format
                        # COCO format expects: [x_center_norm, y_center_norm, w_norm, h_norm]
                        r_box = [
                            (r_x + r_w / 2) / img_width,   # x_center normalized
                            (r_y + r_h / 2) / img_height,  # y_center normalized
                            r_w / img_width,                # width normalized
                            r_h / img_height                # height normalized
                        ]
                        
                        c_box = [
                            (c_x + c_w / 2) / img_width,
                            (c_y + c_h / 2) / img_height,
                            c_w / img_width,
                            c_h / img_height
                        ]
                        
                        # Sanity check: all values should be in [0, 1]
                        if all(0 <= v <= 1 for v in r_box + c_box):
                            ref_boxes.append(r_box)
                            ref_labels.append(r_lbl)
                            curr_boxes.append(c_box)
                            curr_labels.append(c_lbl)
                        else:
                            if idx < 3:
                                print(f"[DEBUG] Box out of bounds (skipping): ref={r_box}, curr={c_box}")
                                
                    except (ValueError, ZeroDivisionError) as e:
                        if idx < 3:
                            print(f"[DEBUG] Parse error: {e}")
                        continue

            if len(curr_boxes) > 0:
                annotation_list.append({
                    'ref_img': ref_img_path, 
                    'curr_img': curr_img_path,
                    'ref_boxes': ref_boxes, 
                    'ref_labels': ref_labels,
                    'curr_boxes': curr_boxes, 
                    'curr_labels': curr_labels
                })
                
                # Debug first few samples
                if idx < 3:
                    print(f"[DEBUG] Sample {idx} added with {len(curr_boxes)} targets")
                    print(f"[DEBUG]   First box (normalized): {curr_boxes[0]}")
            else:
                if idx < 3: 
                    print(f"[DEBUG] File parsed but no valid pairs: {matched_filename}")
    
    print(f"\n✓ Successfully parsed {len(annotation_list)} samples with normalized coordinates")
    return annotation_list

def main():
    print("="*60)
    print("TRAINING WITH NORMALIZED COORDINATES")
    print("="*60)
    
    print("\nParsing Index File...")
    data_list = parse_index_file()
    if not data_list:
        print("No data found. Check your ANN_DIR path in training_config.py")
        return
        
    print(f"\nFound {len(data_list)} valid training pairs.")
    train_loader, test_loader = get_dataloaders(data_list, BASE_DIR, BATCH_SIZE)
    
    print(f"\nInitializing Model on {DEVICE}...")
    model = DetrMovedObjectDetector(detr_config).to(DEVICE)
    
    # Check if we should load a checkpoint
    checkpoint_to_load = None
    if os.path.exists("detr_moved_best.pth"):
        try:
            state_dict = torch.load("detr_moved_best.pth", map_location=DEVICE)
            model.load_state_dict(state_dict)
            checkpoint_to_load = "detr_moved_best.pth"
            print(f"✓ Loaded checkpoint: {checkpoint_to_load}")
        except Exception as e:
            print(f"⚠ Could not load checkpoint (will train from scratch): {e}")
    else:
        print("Starting training from pretrained DETR weights (no checkpoint found)")
    
    # Setup loss with FIXED weights
    matcher = DetrHungarianMatcher(
        class_cost=2,   # Increased from 1
        bbox_cost=5,    # Keep same
        giou_cost=2     # Keep same
    )
    criterion = DetrLoss(
        matcher=matcher, 
        num_classes=detr_config.num_labels,
        eos_coef=0.4,   # Reduced from 0.5 to allow more object predictions
        losses=['labels', 'boxes'] 
    ).to(DEVICE)
    
    print(f"\nFine-tuning Strategy: {FINE_TUNE_STRATEGY}")
    if FINE_TUNE_STRATEGY == 'transformer_only':
        frozen_params = 0
        trainable_params = 0
        for name, param in model.named_parameters():
            if 'backbone' in name: 
                param.requires_grad = False
                frozen_params += param.numel()
            else: 
                param.requires_grad = True
                trainable_params += param.numel()
        print(f"  Frozen (backbone): {frozen_params:,} parameters")
        print(f"  Trainable: {trainable_params:,} parameters")
        
    elif FINE_TUNE_STRATEGY == 'transformer_head_only':
        for name, param in model.named_parameters():
            param.requires_grad = False
        for name, param in model.class_labels_classifier.named_parameters():
            param.requires_grad = True
        for name, param in model.bbox_predictor.named_parameters():
            param.requires_grad = True
    elif FINE_TUNE_STRATEGY == 'all':
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"  Training all parameters: {trainable_params:,}")
        for param in model.parameters(): 
            param.requires_grad = True
    
    # Setup optimizer and scheduler
    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()), 
        lr=LEARNING_RATE, 
        weight_decay=WEIGHT_DECAY
    )
    scheduler = StepLR(optimizer, step_size=30, gamma=0.1)
    
    # Early stopping
    best_loss = float('inf')
    patience = 20
    patience_counter = 0

    model.train()
    criterion.train()
    
    print(f"\nStarting training for {NUM_EPOCHS} epochs...")
    print("="*60)
    
    for epoch in range(NUM_EPOCHS):
        total_loss = 0
        epoch_loss_ce = 0
        epoch_loss_bbox = 0
        epoch_loss_giou = 0
        
        for batch_idx, batch in enumerate(train_loader):
            pv_curr = batch['pixel_values_curr'].to(DEVICE)
            pv_ref = batch['pixel_values_ref'].to(DEVICE)
            pm_curr = batch['pixel_mask_curr'].to(DEVICE)
            pm_ref = batch['pixel_mask_ref'].to(DEVICE)
            labels = [{k: v.to(DEVICE) for k, v in t.items()} for t in batch['labels']]
            
            optimizer.zero_grad()
            
            outputs = model(
                pixel_values_curr=pv_curr,
                pixel_values_ref=pv_ref,
                pixel_mask_curr=pm_curr,
                pixel_mask_ref=pm_ref
            )
            
            loss_dict = criterion(outputs, labels)
            
            # Track individual losses
            if 'loss_ce' in loss_dict:
                epoch_loss_ce += loss_dict['loss_ce'].item()
            if 'loss_bbox' in loss_dict:
                epoch_loss_bbox += loss_dict['loss_bbox'].item()
            if 'loss_giou' in loss_dict:
                epoch_loss_giou += loss_dict['loss_giou'].item()
            
            # Weighted sum - CRITICAL: Adjusted weights
            weight_dict = {
                'loss_ce': 2,      # Increased from 1
                'loss_bbox': 5,    # Keep same  
                'loss_giou': 2     # Keep same
            }
            losses = sum(loss_dict[k] * weight_dict[k] for k in loss_dict.keys() if k in weight_dict)
            
            losses.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.1)
            optimizer.step()
            
            total_loss += losses.item()
            
            if batch_idx % 20 == 0:
                print(f"Epoch {epoch+1:3d}/{NUM_EPOCHS} | "
                      f"Batch {batch_idx:3d}/{len(train_loader)} | "
                      f"Loss: {losses.item():.4f} | "
                      f"CE: {loss_dict.get('loss_ce', 0):.3f} | "
                      f"BBox: {loss_dict.get('loss_bbox', 0):.3f} | "
                      f"GIoU: {loss_dict.get('loss_giou', 0):.3f}")
        
        scheduler.step()
        
        avg_loss = total_loss / len(train_loader)
        print(f"\n{'='*60}")
        print(f"Epoch {epoch+1}/{NUM_EPOCHS} Complete")
        print(f"{'='*60}")
        print(f"Avg Total Loss:  {avg_loss:.4f}")
        print(f"Avg CE Loss:     {epoch_loss_ce/len(train_loader):.4f}")
        print(f"Avg BBox Loss:   {epoch_loss_bbox/len(train_loader):.4f}")
        print(f"Avg GIoU Loss:   {epoch_loss_giou/len(train_loader):.4f}")
        print(f"Learning Rate:   {scheduler.get_last_lr()[0]:.6f}")
        
        # Save checkpoint every 10 epochs
        if (epoch + 1) % 10 == 0:
            torch.save(model.state_dict(), f"detr_moved_ep{epoch}.pth")
            print(f"✓ Checkpoint saved: detr_moved_ep{epoch}.pth")
        
        # Early stopping
        if avg_loss < best_loss:
            best_loss = avg_loss
            patience_counter = 0
            torch.save(model.state_dict(), "detr_moved_best.pth")
            print(f"★ NEW BEST MODEL! Loss: {best_loss:.4f} ★")
        else:
            patience_counter += 1
            print(f"Patience: {patience_counter}/{patience}")
            
        if patience_counter >= patience:
            print(f"\n⚠ Early stopping triggered after {epoch+1} epochs")
            break
        
        print()
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE!")
    print("="*60)
    print(f"Best model: detr_moved_best.pth (loss: {best_loss:.4f})")
    print(f"Final model: detr_moved_ep{epoch}.pth")
    print("\nRun evaluation with: python improved_evaluate.py")

if __name__ == "__main__":
    main()