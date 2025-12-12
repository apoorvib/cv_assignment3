# DETR Moved Object Detection (Option 2)

Implementation of DETR-based moved object detection using pixel-wise image differences for Assignment 3.

## 📁 Files

```
.
├── training_config.py     # Configuration and hyperparameters
├── moved_object_dataset.py # Dataset loader with pixel difference computation
├── detr_architecture.py   # DETR model with fine-tuning strategies
├── trainer.py             # Training loop
├── evaluation.py          # Evaluation metrics and visualization
├── main_train.py          # Main training script
├── run_ablations.py       # Run all ablation experiments
├── plot_utils.py          # Training curve and results visualization
├── requirements.txt       # Python dependencies
└── README.md              # This file
```

## 🚀 Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Update Paths

Edit `training_config.py`:
```python
DATA_DIR = "/path/to/virat/dataset"
ANNOTATIONS_DIR = "/path/to/matched/annotations"
```

## 💻 Usage

### Single Training Run

```bash
python main_train.py \
    --data_dir /path/to/data \
    --annotations_dir /path/to/annotations \
    --finetune_mode all \
    --epochs 50 \
    --batch_size 4
```

**Fine-tuning modes:**
- `all` - Train all parameters (best performance)
- `conv_only` - Train backbone only
- `transformer_only` - Train transformer only
- `class_head_only` - Train classification heads only
- `transformer_subset` - Train last 2 transformer layers

### Run All Ablations

```bash
python run_ablations.py
```

## 📊 Results

Results saved to `outputs/evaluation_results.json`

## 📝 Method

**Option 2: Pixel-wise Image Difference**

1. Load consecutive frames (t, t+1)
2. Compute: `diff = |frame2 - frame1| × 5.0`
3. Feed difference image to DETR
4. Detect moved objects
