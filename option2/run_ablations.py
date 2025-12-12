"""
Script to run ablation studies for different fine-tuning strategies
"""

import subprocess
import sys
from pathlib import Path
import json


def run_experiment(finetune_mode, output_dir, data_dir, annotations_dir, epochs=30, lr=1e-5):
    """Run a single experiment with specified fine-tuning mode"""
    
    print("\n" + "="*70)
    print(f"RUNNING EXPERIMENT: {finetune_mode}")
    print("="*70 + "\n")
    
    # Create output directory for this experiment
    exp_output_dir = Path(output_dir) / f"experiment_{finetune_mode}"
    exp_output_dir.mkdir(parents=True, exist_ok=True)
    
    # Run training
    cmd = [
        sys.executable, "main_train.py",
        "--data_dir", data_dir,
        "--annotations_dir", annotations_dir,
        "--output_dir", str(exp_output_dir),
        "--finetune_mode", finetune_mode,
        "--epochs", str(epochs),
        "--lr", str(lr),
        "--batch_size", "4"
    ]
    
    try:
        subprocess.run(cmd, check=True)
        print(f"\nExperiment {finetune_mode} completed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\nExperiment {finetune_mode} failed with error: {e}")
        return False


def compare_results(output_base_dir):
    """Compare results from all experiments"""
    
    print("\n" + "="*70)
    print("ABLATION STUDY RESULTS COMPARISON")
    print("="*70 + "\n")
    
    modes = ['all', 'conv_only', 'transformer_only', 'class_head_only', 'transformer_subset']
    
    all_results = {}
    
    for mode in modes:
        result_path = Path(output_base_dir) / f"experiment_{mode}" / "evaluation_results.json"
        if result_path.exists():
            with open(result_path, 'r') as f:
                all_results[mode] = json.load(f)
    
    if not all_results:
        print("No results found!")
        return
    
    # Print comparison table
    print(f"{'Fine-tuning Mode':<25} {'Precision':<12} {'Recall':<12} {'F1 Score':<12}")
    print("-"*70)
    
    for mode, results in all_results.items():
        overall = results['overall']
        print(f"{mode:<25} {overall['precision']:<12.4f} {overall['recall']:<12.4f} {overall['f1']:<12.4f}")
    
    print("\n" + "="*70 + "\n")
    
    # Print per-class comparison for best model
    best_mode = max(all_results.items(), key=lambda x: x[1]['overall']['f1'])[0]
    print(f"Best performing mode: {best_mode}")
    print(f"F1 Score: {all_results[best_mode]['overall']['f1']:.4f}\n")
    
    # Save comparison
    comparison_path = Path(output_base_dir) / "ablation_comparison.json"
    with open(comparison_path, 'w') as f:
        json.dump(all_results, f, indent=4)
    print(f"Comparison saved to: {comparison_path}")


def main():
    """Run all ablation experiments"""
    
    # Configuration
    DATA_DIR = 'data/base/cv_data_hw2'
    ANNOTATIONS_DIR = 'data/matched_annotations'
    OUTPUT_BASE_DIR = "./ablation_studies"
    EPOCHS = 30  # Reduced for faster ablation
    
    # Check if paths are updated
    if "path/to" in DATA_DIR or "path/to" in ANNOTATIONS_DIR:
        print("ERROR: Please update DATA_DIR and ANNOTATIONS_DIR in the script!")
        return
    
    print("="*70)
    print("ABLATION STUDY: FINE-TUNING STRATEGIES")
    print("="*70)
    print(f"\nData directory: {DATA_DIR}")
    print(f"Annotations directory: {ANNOTATIONS_DIR}")
    print(f"Output directory: {OUTPUT_BASE_DIR}")
    print(f"Epochs per experiment: {EPOCHS}")
    print()
    
    # Define experiments
    experiments = [
        ('all', 1e-5),
        ('conv_only', 1e-5),
        ('transformer_only', 1e-5),
        ('class_head_only', 1e-4),
        ('transformer_subset', 1e-5),
    ]
    
    # Run experiments
    results = {}
    for mode, lr in experiments:
        success = run_experiment(
            finetune_mode=mode,
            output_dir=OUTPUT_BASE_DIR,
            data_dir=DATA_DIR,
            annotations_dir=ANNOTATIONS_DIR,
            epochs=EPOCHS,
            lr=lr
        )
        results[mode] = success
    
    # Print summary
    print("\n" + "="*70)
    print("EXPERIMENT SUMMARY")
    print("="*70)
    for mode, success in results.items():
        status = "✓ SUCCESS" if success else "✗ FAILED"
        print(f"{mode:<25} {status}")
    print()
    
    # Compare results
    if any(results.values()):
        compare_results(OUTPUT_BASE_DIR)
    
    print("\n" + "="*70)
    print("ABLATION STUDY COMPLETE!")
    print("="*70)


if __name__ == "__main__":
    main()
