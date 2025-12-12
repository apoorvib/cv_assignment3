"""
Utility functions for plotting training curves and results
"""

import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path


def plot_training_curves(history_path, output_dir=None):
    """
    Plot training and validation loss curves
    
    Args:
        history_path: Path to training_history.json
        output_dir: Directory to save plots (if None, just display)
    """
    # Load history
    with open(history_path, 'r') as f:
        history = json.load(f)
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Plot 1: Total Loss
    axes[0, 0].plot(epochs, history['train_loss'], 'b-', label='Train Loss', linewidth=2)
    axes[0, 0].plot(epochs, history['test_loss'], 'r-', label='Test Loss', linewidth=2)
    axes[0, 0].set_xlabel('Epoch', fontsize=12)
    axes[0, 0].set_ylabel('Loss', fontsize=12)
    axes[0, 0].set_title('Total Loss', fontsize=14, fontweight='bold')
    axes[0, 0].legend(fontsize=10)
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: Classification Loss
    axes[0, 1].plot(epochs, history['train_loss_ce'], 'g-', linewidth=2)
    axes[0, 1].set_xlabel('Epoch', fontsize=12)
    axes[0, 1].set_ylabel('Classification Loss', fontsize=12)
    axes[0, 1].set_title('Classification Loss (CE)', fontsize=14, fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: BBox Loss
    axes[1, 0].plot(epochs, history['train_loss_bbox'], 'm-', linewidth=2)
    axes[1, 0].set_xlabel('Epoch', fontsize=12)
    axes[1, 0].set_ylabel('BBox Loss', fontsize=12)
    axes[1, 0].set_title('Bounding Box Loss (L1)', fontsize=14, fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 4: GIoU Loss
    axes[1, 1].plot(epochs, history['train_loss_giou'], 'c-', linewidth=2)
    axes[1, 1].set_xlabel('Epoch', fontsize=12)
    axes[1, 1].set_ylabel('GIoU Loss', fontsize=12)
    axes[1, 1].set_title('Generalized IoU Loss', fontsize=14, fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if output_dir:
        save_path = Path(output_dir) / 'training_curves.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training curves saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_ablation_comparison(ablation_dir, output_dir=None):
    """
    Plot comparison of different fine-tuning strategies
    
    Args:
        ablation_dir: Directory containing ablation study results
        output_dir: Directory to save plots
    """
    ablation_path = Path(ablation_dir) / 'ablation_comparison.json'
    
    if not ablation_path.exists():
        print(f"Error: {ablation_path} not found!")
        return
    
    with open(ablation_path, 'r') as f:
        results = json.load(f)
    
    # Extract metrics
    modes = list(results.keys())
    precisions = [results[m]['overall']['precision'] for m in modes]
    recalls = [results[m]['overall']['recall'] for m in modes]
    f1_scores = [results[m]['overall']['f1'] for m in modes]
    
    # Create bar plot
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(len(modes))
    width = 0.25
    
    bars1 = ax.bar(x - width, precisions, width, label='Precision', color='steelblue')
    bars2 = ax.bar(x, recalls, width, label='Recall', color='coral')
    bars3 = ax.bar(x + width, f1_scores, width, label='F1 Score', color='mediumseagreen')
    
    # Customize plot
    ax.set_xlabel('Fine-tuning Strategy', fontsize=12, fontweight='bold')
    ax.set_ylabel('Score', fontsize=12, fontweight='bold')
    ax.set_title('Ablation Study: Fine-tuning Strategy Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace('_', ' ').title() for m in modes], rotation=15, ha='right')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim([0, 1.0])
    
    # Add value labels on bars
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.3f}',
                   ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    
    if output_dir:
        save_path = Path(output_dir) / 'ablation_comparison.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Ablation comparison saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_per_class_metrics(results_path, output_dir=None):
    """
    Plot per-class precision, recall, and F1 scores
    
    Args:
        results_path: Path to evaluation_results.json
        output_dir: Directory to save plots
    """
    with open(results_path, 'r') as f:
        results = json.load(f)
    
    # Extract per-class metrics
    classes = []
    precisions = []
    recalls = []
    f1_scores = []
    
    for key, value in results.items():
        if key != 'overall' and isinstance(value, dict):
            classes.append(value['class_name'])
            precisions.append(value['precision'])
            recalls.append(value['recall'])
            f1_scores.append(value['f1'])
    
    # Create grouped bar plot
    fig, ax = plt.subplots(figsize=(14, 6))
    
    x = np.arange(len(classes))
    width = 0.25
    
    ax.bar(x - width, precisions, width, label='Precision', color='steelblue')
    ax.bar(x, recalls, width, label='Recall', color='coral')
    ax.bar(x + width, f1_scores, width, label='F1 Score', color='mediumseagreen')
    
    ax.set_xlabel('Object Class', fontsize=12, fontweight='bold')
    ax.set_ylabel('Score', fontsize=12, fontweight='bold')
    ax.set_title('Per-Class Performance Metrics', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=15, ha='right')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim([0, 1.0])
    
    plt.tight_layout()
    
    if output_dir:
        save_path = Path(output_dir) / 'per_class_metrics.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Per-class metrics saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def create_summary_report(output_dir):
    """
    Create a summary report with all visualizations
    
    Args:
        output_dir: Directory containing training outputs
    """
    output_path = Path(output_dir)
    
    print("\nGenerating summary visualizations...")
    
    # Plot training curves
    history_path = output_path / 'training_history.json'
    if history_path.exists():
        plot_training_curves(history_path, output_dir)
    else:
        print(f"Warning: {history_path} not found")
    
    # Plot per-class metrics
    results_path = output_path / 'evaluation_results.json'
    if results_path.exists():
        plot_per_class_metrics(results_path, output_dir)
    else:
        print(f"Warning: {results_path} not found")
    
    print("Summary visualizations complete!")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python plot_utils.py <output_directory>")
        print("   or: python plot_utils.py <output_directory> --ablation")
        sys.exit(1)
    
    output_dir = sys.argv[1]
    
    if len(sys.argv) > 2 and sys.argv[2] == '--ablation':
        # Plot ablation comparison
        plot_ablation_comparison(output_dir, output_dir)
    else:
        # Create summary report
        create_summary_report(output_dir)