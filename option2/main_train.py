"""
Main training script for DETR moved object detection
Option 2: Pixel-wise image difference approach
"""

import torch
import numpy as np
import random
import argparse
from pathlib import Path

from training_config import Config
from moved_object_dataset import create_dataloaders
from detr_architecture import DETRMovedObjectDetector
from trainer import DETRTrainer
from evaluation import DETREvaluator

import warnings
warnings.filterwarnings("ignore")

import logging
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("torch").setLevel(logging.ERROR)


def set_seed(seed):
    """Set random seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Train DETR for moved object detection')
    parser.add_argument('--data_dir', type=str, help='Path to data directory')
    parser.add_argument('--annotations_dir', type=str, help='Path to annotations directory')
    parser.add_argument('--output_dir', type=str, default='./outputs', help='Output directory')
    parser.add_argument('--batch_size', type=int, default=4, help='Batch size')
    parser.add_argument('--epochs', type=int, default=Config.NUM_EPOCHS, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=1e-5, help='Learning rate')
    parser.add_argument('--finetune_mode', type=str, default='all', 
                       choices=['all', 'conv_only', 'transformer_only', 'class_head_only', 'transformer_subset'],
                       help='Fine-tuning strategy')
    parser.add_argument('--device', type=str, default='cuda', help='Device (cuda or cpu)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    
    return parser.parse_args()


def main():
    """Main training function"""
    # Parse arguments
    args = parse_args()
    
    # Update config with arguments
    if args.data_dir:
        Config.DATA_DIR = args.data_dir
    if args.annotations_dir:
        Config.ANNOTATIONS_DIR = args.annotations_dir
    Config.OUTPUT_DIR = args.output_dir
    Config.BATCH_SIZE = args.batch_size
    Config.NUM_EPOCHS = args.epochs
    Config.LEARNING_RATE = args.lr
    Config.FINETUNE_MODE = args.finetune_mode
    Config.DEVICE = args.device
    Config.SEED = args.seed
    
    # Set random seed
    set_seed(Config.SEED)
    
    print("="*70)
    print("DETR MOVED OBJECT DETECTION - OPTION 2: PIXEL-WISE DIFFERENCE")
    print("="*70)
    print(f"\nConfiguration:")
    print(f"  Data directory: {Config.DATA_DIR}")
    print(f"  Annotations directory: {Config.ANNOTATIONS_DIR}")
    print(f"  Output directory: {Config.OUTPUT_DIR}")
    print(f"  Batch size: {Config.BATCH_SIZE}")
    print(f"  Epochs: {Config.NUM_EPOCHS}")
    print(f"  Learning rate: {Config.LEARNING_RATE}")
    print(f"  Fine-tuning mode: {Config.FINETUNE_MODE}")
    print(f"  Device: {Config.DEVICE}")
    print(f"  Random seed: {Config.SEED}")
    print()
    
    # Check if CUDA is available
    if Config.DEVICE == 'cuda' and not torch.cuda.is_available():
        print("WARNING: CUDA not available, using CPU instead")
        Config.DEVICE = 'cpu'
    
    # Create dataloaders
    print("Loading data...")
    train_loader, test_loader = create_dataloaders(Config)
    print(f"Train batches: {len(train_loader)}, Test batches: {len(test_loader)}\n")
    
    # Load model
    print("Loading DETR model...")
    detr_detector = DETRMovedObjectDetector(Config)
    model = detr_detector.get_model()
    print()
    
    # Optional: Print model structure
    # detr_detector.print_model_structure()
    
    # Create trainer
    trainer = DETRTrainer(model, train_loader, test_loader, Config)
    
    # Train
    trainer.train()
    
    # Evaluate
    print("\nRunning final evaluation...")
    evaluator = DETREvaluator(model, test_loader, Config)
    results = evaluator.evaluate()
    evaluator.print_results(results)
    evaluator.save_results(results)
    
    # Generate visualizations
    print("\nGenerating prediction visualizations...")
    evaluator.visualize_predictions(num_samples=10)
    
    print("\n" + "="*70)
    print("TRAINING COMPLETE!")
    print("="*70)
    print(f"\nOutputs saved to: {Config.OUTPUT_DIR}")
    print(f"Checkpoints saved to: {Config.CHECKPOINT_DIR}")


if __name__ == "__main__":
    main()