"""
Configuration file for DETR moved object detection training
"""

import torch

class Config:
    # Paths
    # Points to the root folder (where index.txt is located)
    DATA_DIR = 'data/base/cv_data_hw2'   
    # Points to where your labeller saved the *_match.txt files
    ANNOTATIONS_DIR = 'data/matched_annotations'   
    OUTPUT_DIR = "./outputs"
    CHECKPOINT_DIR = "./checkpoints"
    
    # Model settings
    MODEL_NAME = "facebook/detr-resnet-50"
    NUM_CLASSES = 6  # Unknown=0, person=1, car=2, other vehicle=3, other object=4, bike=5
    NUM_QUERIES = 100  # DETR's object queries
    
    # Training settings
    BATCH_SIZE = 4
    NUM_EPOCHS = 30
    LEARNING_RATE = 1e-5
    WEIGHT_DECAY = 1e-4
    LR_SCHEDULER = "step"  # Options: "step", "cosine"
    LR_STEP_SIZE = 10
    LR_GAMMA = 0.1
    
    # Data settings
    TRAIN_SPLIT = 0.8
    # UPDATED: Changed to 16:9 ratio to match input data and prevent distortion
    IMAGE_SIZE = (1920, 1080)
    NORMALIZE_MEAN = [0.485, 0.456, 0.406]
    NORMALIZE_STD = [0.229, 0.224, 0.225]
    
    # Fine-tuning options
    FINETUNE_MODE = "all"  # Options: "all", "transformer_only", "class_head_only", "transformer_subset"
    FREEZE_BACKBONE = False  # Set to True if using option 1
    
    # Loss weights
    BBOX_LOSS_COEF = 5.0
    GIOU_LOSS_COEF = 2.0
    CLASS_LOSS_COEF = 2.0
    EOS_COEF = 0.01  # Loss coefficient for no-object class
    
    # Evaluation
    IOU_THRESHOLD = 0.5
    CONFIDENCE_THRESHOLD = 0.60
    
    # Device
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    NUM_WORKERS = 4
    
    # Random seed
    SEED = 42
    
    # Logging
    LOG_INTERVAL = 10
    SAVE_INTERVAL = 5
    
    @classmethod
    def get_config(cls):
        """Returns configuration as dictionary"""
        conf = {}
        for k, v in cls.__dict__.items():
            # Skip private attributes
            if k.startswith('_'):
                continue
            # Skip methods, classmethods, and staticmethods
            if isinstance(v, (classmethod, staticmethod)) or callable(v):
                continue
            # Skip module imports if any end up here
            if isinstance(v, type(torch)):
                continue
                
            conf[k] = v
        return conf
