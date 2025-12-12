"""
Diagnostic script to identify training issues
"""
import torch
import numpy as np
import os
from training_config import *
from moved_dataset import get_dataloaders
from moved_object_detector import DetrMovedObjectDetector
from training_loop import parse_index_file

def check_data_quality():
    """Check if the data makes sense"""
    print("\n=== DATA QUALITY CHECK ===")
    
    data_list = parse_index_file()
    print(f"Total samples: {len(data_list)}")
    
    # Check target distribution
    total_targets = 0
    samples_with_targets = 0
    target_counts = []
    
    for item in data_list:
        n_targets = len(item['curr_boxes'])
        target_counts.append(n_targets)
        total_targets += n_targets
        if n_targets > 0:
            samples_with_targets += 1
    
    print(f"Samples with targets: {samples_with_targets}/{len(data_list)}")
    print(f"Total targets: {total_targets}")
    print(f"Avg targets per sample: {total_targets/len(data_list):.2f}")
    print(f"Max targets in sample: {max(target_counts)}")
    print(f"Min targets in sample: {min(target_counts)}")
    
    # Check if boxes are in correct format
    print("\n=== SAMPLE BOX FORMATS ===")
    for i in range(min(3, len(data_list))):
        item = data_list[i]
        if len(item['curr_boxes']) > 0:
            box = item['curr_boxes'][0]
            print(f"Sample {i}: {box} | Label: {item['curr_labels'][0]}")
            if any(v > 100 for v in box):
                print(f"  WARNING: Box values seem to be in absolute coordinates!")
    
    return data_list

def check_model_outputs(model, test_loader):
    """Check what the model is actually outputting"""
    print("\n=== MODEL OUTPUT CHECK ===")
    
    model.eval()
    device = DEVICE
    
    with torch.no_grad():
        batch = next(iter(test_loader))
        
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
        
        logits = outputs.logits[0]  # First sample, shape [num_queries, num_classes+1]
        boxes = outputs.pred_boxes[0]  # First sample, shape [num_queries, 4]
        
        print(f"Logits shape: {logits.shape}")
        print(f"Boxes shape: {boxes.shape}")
        
        # Check logits distribution
        probs = logits.softmax(-1)
        print(f"\n=== CLASS PROBABILITIES ===")
        print(f"Mean prob for class 0 (Unknown): {probs[:, 0].mean().item():.4f}")
        print(f"Mean prob for classes 1-5: {probs[:, 1:-1].mean().item():.4f}")
        print(f"Mean prob for background: {probs[:, -1].mean().item():.4f}")
        
        # Check which queries are most confident
        max_probs, max_classes = probs.max(-1)
        top_5_idx = max_probs.topk(5).indices
        
        print(f"\n=== TOP 5 CONFIDENT QUERIES ===")
        for i, idx in enumerate(top_5_idx):
            print(f"Query {idx.item()}: Class {max_classes[idx].item()}, "
                  f"Prob {max_probs[idx].item():.4f}, "
                  f"Box {boxes[idx].cpu().numpy()}")
        
        # Check box distribution
        print(f"\n=== BOX PREDICTIONS ===")
        print(f"Box x_center range: [{boxes[:, 0].min().item():.3f}, {boxes[:, 0].max().item():.3f}]")
        print(f"Box y_center range: [{boxes[:, 1].min().item():.3f}, {boxes[:, 1].max().item():.3f}]")
        print(f"Box width range: [{boxes[:, 2].min().item():.3f}, {boxes[:, 2].max().item():.3f}]")
        print(f"Box height range: [{boxes[:, 3].min().item():.3f}, {boxes[:, 3].max().item():.3f}]")
        
        # Check if model is learning or just predicting background
        background_ratio = (max_classes == (logits.shape[-1] - 1)).float().mean()
        print(f"\nQueries predicting background: {background_ratio.item()*100:.1f}%")
        
        return outputs

def check_gradients(model):
    """Check if gradients are flowing"""
    print("\n=== GRADIENT CHECK ===")
    
    total_params = 0
    trainable_params = 0
    params_with_grad = 0
    
    for name, param in model.named_parameters():
        total_params += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
            if param.grad is not None:
                params_with_grad += param.numel()
                
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,} ({100*trainable_params/total_params:.1f}%)")
    print(f"Parameters with gradients: {params_with_grad:,}")
    
    # Check which parts are trainable
    print("\n=== TRAINABLE COMPONENTS ===")
    components = {
        'backbone': 0,
        'encoder': 0,
        'decoder': 0,
        'class_labels_classifier': 0,
        'bbox_predictor': 0
    }
    
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        for comp in components:
            if comp in name:
                components[comp] += param.numel()
                break
    
    for comp, count in components.items():
        if count > 0:
            print(f"  {comp}: {count:,} parameters")

def check_loss_computation():
    """Verify loss is being computed correctly"""
    print("\n=== LOSS COMPUTATION CHECK ===")
    
    from hungarian_matcher_loss import DetrHungarianMatcher, DetrLoss
    
    matcher = DetrHungarianMatcher(class_cost=1, bbox_cost=5, giou_cost=2)
    criterion = DetrLoss(
        matcher=matcher, 
        num_classes=detr_config.num_labels,
        eos_coef=0.1,
        losses=['labels', 'boxes']
    ).to(DEVICE)
    
    # Create dummy output and target
    batch_size = 2
    num_queries = 100
    num_classes = NUM_CLASSES + 1  # +1 for background
    
    dummy_output = type('Output', (), {
        'logits': torch.randn(batch_size, num_queries, num_classes).to(DEVICE),
        'pred_boxes': torch.rand(batch_size, num_queries, 4).to(DEVICE)
    })()
    
    dummy_targets = [
        {
            'class_labels': torch.tensor([1, 2]).to(DEVICE),
            'boxes': torch.tensor([[0.5, 0.5, 0.1, 0.1], [0.3, 0.3, 0.15, 0.15]]).to(DEVICE)
        },
        {
            'class_labels': torch.tensor([1]).to(DEVICE),
            'boxes': torch.tensor([[0.6, 0.6, 0.2, 0.2]]).to(DEVICE)
        }
    ]
    
    try:
        loss_dict = criterion(dummy_output, dummy_targets)
        print("Loss computation successful!")
        print("Loss components:")
        for k, v in loss_dict.items():
            print(f"  {k}: {v.item():.4f}")
    except Exception as e:
        print(f"ERROR in loss computation: {e}")
        import traceback
        traceback.print_exc()

def main():
    print("="*60)
    print("TRAINING DIAGNOSTIC REPORT")
    print("="*60)
    
    # Check 1: Data quality
    data_list = check_data_quality()
    
    # Check 2: Load model and check architecture
    print("\n=== LOADING MODEL ===")
    model = DetrMovedObjectDetector(detr_config).to(DEVICE)
    
    # Find checkpoint
    import glob
    pth_files = glob.glob("*.pth")
    if pth_files:
        pth_files.sort(key=os.path.getmtime)
        checkpoint_path = pth_files[-1]
        print(f"Loading checkpoint: {checkpoint_path}")
        try:
            state_dict = torch.load(checkpoint_path, map_location=DEVICE)
            model.load_state_dict(state_dict)
        except Exception as e:
            print(f"Error loading checkpoint: {e}")
    else:
        print("No checkpoint found - using random initialization")
    
    # Check 3: Gradient flow
    check_gradients(model)
    
    # Check 4: Data loaders
    print("\n=== LOADING DATA ===")
    train_loader, test_loader = get_dataloaders(data_list, BASE_DIR, batch_size=1)
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}")
    
    # Check 5: Model outputs
    check_model_outputs(model, test_loader)
    
    # Check 6: Loss computation
    check_loss_computation()
    
    print("\n" + "="*60)
    print("DIAGNOSTIC COMPLETE")
    print("="*60)
    
    # Provide recommendations
    print("\n=== RECOMMENDATIONS ===")
    print("1. If model predicts mostly background, increase eos_coef in loss")
    print("2. If boxes are all in same location, check if data is normalized correctly")
    print("3. If confidence scores are very low, try training longer or adjusting learning rate")
    print("4. If FP >> GT, use higher confidence threshold or add more training epochs")
    print("5. Check visualizations in evaluation_visualizations/ to see spatial errors")

if __name__ == "__main__":
    main()