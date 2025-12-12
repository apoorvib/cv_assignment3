import torch
import argparse
from pathlib import Path
from training_config import Config
from moved_object_dataset import create_dataloaders
from detr_architecture import DETRMovedObjectDetector
from evaluation import DETREvaluator

def main():
    # Parse arguments so you can specify which checkpoint to load
    parser = argparse.ArgumentParser(description='Evaluate DETR model')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/final_model.pth', 
                        help='Path to .pth checkpoint file')
    args = parser.parse_args()

    # 1. Create DataLoaders
    # We only need the test_loader for evaluation
    print("Loading dataloaders...")
    _, test_loader = create_dataloaders(Config)
    
    if test_loader is None:
        print("Error: Failed to create dataloaders.")
        return
    
    # 2. Initialize Model Architecture
    print("Initializing model...")
    detr_detector = DETRMovedObjectDetector(Config)
    model = detr_detector.get_model()
    
    # 3. Load the Trained Weights
    # This restores the model to the state it was in when you saved it
    print(f"Loading weights from {args.checkpoint}...")
    if not Path(args.checkpoint).exists():
        print(f"Error: Checkpoint file not found at {args.checkpoint}")
        return
        
    checkpoint = torch.load(args.checkpoint, map_location=Config.DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Move to GPU/CPU
    model.to(Config.DEVICE)
    model.eval()
    
    # 4. Run Evaluation
    print("Starting evaluation...")
    evaluator = DETREvaluator(model, test_loader, Config)
    
    # Calculate metrics (Precision, Recall, F1)
    results = evaluator.evaluate()
    
    # Print results to console
    evaluator.print_results(results)
    
    # Save results to JSON
    evaluator.save_results(results, filename='manual_eval_results.json')
    
    # Generate visual predictions (images with boxes)
    print("\nGenerating visualizations...")
    evaluator.visualize_predictions(num_samples=30)
    print("Done! Check the 'outputs/visualizations' folder.")

if __name__ == "__main__":
    main()
