import torch
import matplotlib.pyplot as plt
import numpy as np
from torch.utils.data import DataLoader
from training_config import Config
from moved_object_dataset import create_dataloaders
from detr_architecture import DETRMovedObjectDetector
import torchvision.transforms as T
from PIL import Image, ImageDraw
import sys

import warnings
warnings.filterwarnings("ignore")

import logging
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("torch").setLevel(logging.ERROR)

# Ensure output directory exists for plots
from pathlib import Path
Path("outputs").mkdir(exist_ok=True)

def denormalize(tensor):
    """Undo the normalization for visualization"""
    mean = torch.tensor(Config.NORMALIZE_MEAN).view(3, 1, 1)
    std = torch.tensor(Config.NORMALIZE_STD).view(3, 1, 1)
    return tensor * std + mean

def main():
    print("=== STARTING DEBUG ANALYSIS ===")
    
    # 1. Load Data
    print("Loading one batch of data...")
    train_loader, _ = create_dataloaders(Config)
    
    if train_loader is None:
        print("Error: Train loader is None. Check your dataset paths.")
        return

    # Get one batch of images
    try:
        images, targets, paths = next(iter(train_loader))
    except StopIteration:
        print("Error: Dataset is empty!")
        return
    
    print(f"Loaded batch of {len(images)} images.")

    # 2. Visualize Inputs
    print(f"\n[Check 1] Saving input images to 'debug_inputs.png'...")
    fig, axes = plt.subplots(1, min(Config.BATCH_SIZE, 4), figsize=(20, 5))
    
    # Handle case where batch size is 1
    if Config.BATCH_SIZE == 1: 
        axes = [axes]
    elif isinstance(axes, np.ndarray):
        axes = axes.flatten()
    
    for i in range(min(Config.BATCH_SIZE, 4)):
        # Denormalize
        img_tensor = denormalize(images[i]).clamp(0, 1)
        img_np = img_tensor.permute(1, 2, 0).numpy()
        
        # Plot
        axes[i].imshow(img_np)
        axes[i].set_title(f"Sample {i}\n{paths[i]}")
        
        # Draw GT Boxes
        h, w, _ = img_np.shape
        for box in targets[i]['boxes']:
            cx, cy, bw, bh = box
            x1 = (cx - bw/2) * w
            y1 = (cy - bh/2) * h
            rect = plt.Rectangle((x1, y1), bw*w, bh*h, fill=False, color='red', linewidth=2)
            axes[i].add_patch(rect)
            
    plt.savefig("debug_inputs.png")
    print("Saved 'debug_inputs.png'. PLEASE OPEN THIS IMAGE.")
    print("-> If this image is PURE BLACK, your pixel difference calculation is failing.")
    print("-> If you can see ghostly objects, the data is fine.")

    # 3. Analyze Model Predictions
    print(f"\n[Check 2] Analyzing Model Confidence...")
    
    # Load Model Structure
    detector = DETRMovedObjectDetector(Config)
    model = detector.get_model()
    
    # --- FIX: Move model to GPU ---
    model.to(Config.DEVICE)
    # ------------------------------

    # Load checkpoint
    ckpt_path = "checkpoints/final_model.pth"  
    print(f"Loading weights from {ckpt_path}...")
    
    if not Path(ckpt_path).exists():
        print(f"Error: Checkpoint not found at {ckpt_path}")
        return

    checkpoint = torch.load(ckpt_path, map_location=Config.DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # Run Inference
    # Move images to the same device as the model
    images = images.to(Config.DEVICE)
    
    with torch.no_grad():
        outputs = model(pixel_values=images)
    
    logits = outputs.logits
    probs = torch.softmax(logits, dim=-1) # [Batch, Queries, Classes+1]
    
    # Check predictions for the first image
    print(f"\nAnalysis for Sample 0:")
    sample_probs = probs[0] # [100, 7]
    
    # Get max confidence for each query
    max_scores, max_labels = torch.max(sample_probs, dim=1)
    
    # Count how many are Background (Class 6)
    # Note: Config.NUM_CLASSES is 6, so class indices are 0-5. 
    # The 'No Object' class is usually at index 6 (last one).
    bg_class_idx = Config.NUM_CLASSES 
    bg_count = (max_labels == bg_class_idx).sum().item()
    
    print(f"Total Queries: {len(max_labels)}")
    print(f"Predicted as Background (Class {bg_class_idx}): {bg_count}")
    
    # Check the "Best" Object Prediction (Non-Background)
    obj_probs = sample_probs[:, :-1] # Exclude background column
    best_obj_score, best_obj_idx = torch.max(obj_probs.flatten(), dim=0)
    
    print(f"\nHighest Confidence for ANY Object: {best_obj_score.item():.6f}")
    
    if best_obj_score.item() < 0.05:
        print("CONCLUSION: Model is ignoring everything. It has learned to predict 'Background' only.")
        print("FIX: You likely need to amplify the difference image or train longer.")
    else:
        print("CONCLUSION: Model detects *something*.")
        print(f"Top object score is {best_obj_score.item():.4f}. If this is > your threshold ({Config.CONFIDENCE_THRESHOLD}), it should be detected.")

if __name__ == "__main__":
    main()