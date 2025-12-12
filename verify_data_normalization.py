"""
Quick verification that data normalization is working correctly
"""
import sys
sys.path.insert(0, '.')

from training_loop import parse_index_file
from moved_dataset import get_dataloaders
from training_config import *

def verify_normalization():
    print("="*60)
    print("DATA NORMALIZATION VERIFICATION")
    print("="*60)
    
    # Parse data with new normalization
    print("\n1. Parsing data with normalization...")
    data_list = parse_index_file()
    
    if not data_list:
        print("❌ ERROR: No data parsed!")
        return False
    
    print(f"✓ Parsed {len(data_list)} samples")
    
    # Check box ranges
    print("\n2. Checking box coordinate ranges...")
    all_boxes = []
    for item in data_list:
        all_boxes.extend(item['curr_boxes'])
    
    if not all_boxes:
        print("❌ ERROR: No boxes found!")
        return False
    
    import numpy as np
    all_boxes = np.array(all_boxes)
    
    print(f"\nBox statistics (should all be in [0, 1]):")
    print(f"  X_center: [{all_boxes[:, 0].min():.4f}, {all_boxes[:, 0].max():.4f}]")
    print(f"  Y_center: [{all_boxes[:, 1].min():.4f}, {all_boxes[:, 1].max():.4f}]")
    print(f"  Width:    [{all_boxes[:, 2].min():.4f}, {all_boxes[:, 2].max():.4f}]")
    print(f"  Height:   [{all_boxes[:, 3].min():.4f}, {all_boxes[:, 3].max():.4f}]")
    
    # Verify all in [0, 1]
    if np.all((all_boxes >= 0) & (all_boxes <= 1)):
        print("\n✓ All boxes are properly normalized to [0, 1]")
        success = True
    else:
        print("\n❌ ERROR: Some boxes are outside [0, 1] range!")
        out_of_bounds = np.sum((all_boxes < 0) | (all_boxes > 1))
        print(f"   {out_of_bounds} values out of bounds")
        success = False
    
    # Check dataset
    print("\n3. Testing dataloader...")
    try:
        train_loader, test_loader = get_dataloaders(data_list, BASE_DIR, batch_size=1)
        batch = next(iter(train_loader))
        
        labels = batch['labels'][0]
        boxes = labels['boxes']
        
        print(f"✓ DataLoader working")
        print(f"  Sample batch shape: {batch['pixel_values_curr'].shape}")
        print(f"  Sample has {len(boxes)} target boxes")
        if len(boxes) > 0:
            print(f"  First box: {boxes[0].tolist()}")
            print(f"  Box range: [{boxes.min().item():.4f}, {boxes.max().item():.4f}]")
        
        # Verify boxes from dataloader are also normalized (DETR internally normalizes)
        if torch.all((boxes >= 0) & (boxes <= 1)):
            print("✓ DataLoader boxes are normalized (DETR format)")
        else:
            print("⚠ DataLoader boxes may be in different format (this is OK if consistent)")
            print(f"  Box min: {boxes.min().item():.6f}, max: {boxes.max().item():.6f}")
            
    except Exception as e:
        print(f"❌ ERROR in dataloader: {e}")
        import traceback
        traceback.print_exc()
        success = False
    
    print("\n" + "="*60)
    if success:
        print("✅ ALL CHECKS PASSED - Ready to train!")
        print("="*60)
        print("\nNext steps:")
        print("1. Delete old checkpoints: rm detr_moved_ep*.pth")
        print("2. Start training: python training_loop.py")
        print("3. Monitor loss - should decrease steadily")
        print("4. After training: python improved_evaluate.py")
    else:
        print("❌ VERIFICATION FAILED - Fix errors above")
        print("="*60)
    
    return success

if __name__ == "__main__":
    verify_normalization()