import torch
import os
from transformers import DetrConfig

# --- Paths ---
BASE_DIR = 'data/base/cv_data_hw2/data' 
ANN_DIR = 'data/matched_annotations' 
INDEX_FILE = os.path.join(ANN_DIR, 'index.txt')

os.makedirs(ANN_DIR, exist_ok=True)

# --- Hyperparameters ---
TRAIN_SPLIT = 0.8
NUM_CLASSES = 6

MODEL_NAME = "facebook/detr-resnet-50"

# CRITICAL FIXES:
# 1. Reduced learning rate for fine-tuning pretrained model
LEARNING_RATE = 1e-5   # Was 1e-4, too high for fine-tuning

# 2. Increased weight decay for regularization
WEIGHT_DECAY = 1e-4

# 3. Smaller batch size for stability (you can increase if you have GPU memory)
BATCH_SIZE = 2

# 4. More epochs - your model needs more training
NUM_EPOCHS = 100  # Was 50, increase to 100-150

# 5. Fine-tuning strategy
FINE_TUNE_STRATEGY = 'transformer_only'  # Good choice, keep this

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# --- Model Config ---
detr_config = DetrConfig.from_pretrained(MODEL_NAME)
detr_config.num_labels = NUM_CLASSES

# CRITICAL: Adjust number of queries
# Default DETR uses 100 queries, but you only have ~1.5 objects per image
# This leads to massive false positives!
detr_config.num_queries = 10  # Reduced from 100 to match your data distribution
