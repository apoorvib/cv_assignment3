"""
Monitor training health in real-time by checking if losses are behaving correctly
"""
import re
import sys

def parse_training_log(log_file="training.log"):
    """Parse training log and check for issues"""
    
    epochs = []
    ce_losses = []
    bbox_losses = []
    giou_losses = []
    
    try:
        with open(log_file, 'r') as f:
            for line in f:
                # Parse epoch summary lines
                if "Avg CE Loss:" in line:
                    ce_match = re.search(r"Avg CE Loss:\s+([\d.]+)", line)
                    bbox_match = re.search(r"Avg BBox Loss:\s+([\d.]+)", line)
                    giou_match = re.search(r"Avg GIoU Loss:\s+([\d.]+)", line)
                    
                    if ce_match and bbox_match and giou_match:
                        ce_losses.append(float(ce_match.group(1)))
                        bbox_losses.append(float(bbox_match.group(1)))
                        giou_losses.append(float(giou_match.group(1)))
                        epochs.append(len(epochs) + 1)
    except FileNotFoundError:
        print("No training.log found - redirecting stdout to file recommended")
        return None
    
    if not epochs:
        print("No epoch data parsed yet")
        return None
    
    print("\n" + "="*60)
    print("TRAINING HEALTH CHECK")
    print("="*60)
    
    print(f"\nEpochs completed: {len(epochs)}")
    
    print(f"\n--- Loss Progression ---")
    print(f"{'Epoch':<8} {'CE Loss':<12} {'BBox Loss':<12} {'GIoU Loss':<12}")
    print("-" * 60)
    for i in range(min(5, len(epochs))):
        print(f"{epochs[i]:<8} {ce_losses[i]:<12.4f} {bbox_losses[i]:<12.4f} {giou_losses[i]:<12.4f}")
    
    if len(epochs) > 5:
        print("...")
        for i in range(max(0, len(epochs)-3), len(epochs)):
            print(f"{epochs[i]:<8} {ce_losses[i]:<12.4f} {bbox_losses[i]:<12.4f} {giou_losses[i]:<12.4f}")
    
    # Health checks
    print("\n" + "="*60)
    print("DIAGNOSTICS")
    print("="*60)
    
    issues_found = []
    
    # Check 1: BBox loss collapsed too fast
    if len(bbox_losses) >= 3:
        if bbox_losses[0] > 0.5 and bbox_losses[2] < 0.01:
            issues_found.append("⚠ BBox loss collapsed too quickly (1.0 → 0.01)")
            issues_found.append("  → Model may be predicting same box everywhere")
            issues_found.append("  → Try: Lower learning rate or increase bbox weight")
    
    # Check 2: GIoU stuck at 1.0
    if len(giou_losses) >= 5:
        recent_giou = giou_losses[-5:]
        if all(g > 0.99 for g in recent_giou):
            issues_found.append("⚠ GIoU loss stuck at ~1.0 (no overlap with GT)")
            issues_found.append("  → Predictions not localizing correctly")
            issues_found.append("  → Try: Check data format, lower learning rate")
    
    # Check 3: All losses decreasing healthily
    if len(epochs) >= 10:
        if ce_losses[-1] < ce_losses[0] * 0.7:
            issues_found.append("✓ CE loss decreasing properly")
        if bbox_losses[-1] < bbox_losses[0] * 0.5 and bbox_losses[-1] > 0.01:
            issues_found.append("✓ BBox loss in healthy range")
        if giou_losses[-1] < giou_losses[0]:
            issues_found.append("✓ GIoU loss improving")
    
    # Check 4: No improvement in last N epochs
    if len(epochs) >= 10:
        last_5_giou = giou_losses[-5:]
        if max(last_5_giou) - min(last_5_giou) < 0.01:
            issues_found.append("⚠ GIoU not improving (plateau detected)")
            issues_found.append("  → May need learning rate decay or more epochs")
    
    if issues_found:
        print("\nIssues Detected:")
        for issue in issues_found:
            print(f"  {issue}")
    else:
        print("\n✓ No obvious issues detected")
    
    # Recommendations
    print("\n" + "="*60)
    print("RECOMMENDATIONS")
    print("="*60)
    
    if bbox_losses[-1] < 0.01:
        print("• BBox loss very low - check if predictions are diverse")
    
    if giou_losses[-1] > 0.95:
        print("• GIoU very high - predictions not overlapping with GT")
        print("  → Check: Are box coordinates in correct format?")
        print("  → Check: Are predictions visible in debug visualizations?")
    
    if ce_losses[-1] > 0.5:
        print("• CE loss still high - model uncertain about classes")
        print("  → May need more epochs or lower learning rate")
    
    return {
        'epochs': epochs,
        'ce': ce_losses,
        'bbox': bbox_losses,
        'giou': giou_losses
    }

if __name__ == "__main__":
    if len(sys.argv) > 1:
        parse_training_log(sys.argv[1])
    else:
        print("Usage: python monitor_training_health.py [log_file]")
        print("Or redirect training output: python training_loop.py 2>&1 | tee training.log")
        print("\nAttempting to parse default training.log...")
        parse_training_log()