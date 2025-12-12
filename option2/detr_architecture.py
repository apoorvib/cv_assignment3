"""
DETR Model setup with different fine-tuning strategies
"""

import torch
import torch.nn as nn
from transformers import DetrForObjectDetection, DetrConfig

import warnings
warnings.filterwarnings("ignore")

import logging
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("torch").setLevel(logging.ERROR)

class DETRMovedObjectDetector:
    def __init__(self, config):
        self.config = config
        self.model = self._load_model()
        self._setup_finetuning()
        
    def _load_model(self):
        """Load pre-trained DETR model and modify for our task"""
        # Load pre-trained DETR
        model = DetrForObjectDetection.from_pretrained(
            self.config.MODEL_NAME,
            num_labels=self.config.NUM_CLASSES,
            ignore_mismatched_sizes=True
        )
        model.config.eos_coefficient = self.config.EOS_COEF
        model.config.class_cost = self.config.CLASS_LOSS_COEF
        model.config.bbox_cost = self.config.BBOX_LOSS_COEF
        model.config.giou_cost = self.config.GIOU_LOSS_COEF
        return model
    
    def _setup_finetuning(self):
        """
        Setup fine-tuning strategy based on config
        Options:
        - 'all': Fine-tune all parameters
        - 'conv_only': Fine-tune only convolutional block (backbone)
        - 'transformer_only': Fine-tune only transformer layers
        - 'class_head_only': Fine-tune only classification head
        - 'transformer_subset': Fine-tune subset of transformer layers
        """
        mode = self.config.FINETUNE_MODE
        
        # First, freeze all parameters
        for param in self.model.parameters():
            param.requires_grad = False
        
        if mode == 'all':
            # Unfreeze all parameters
            for param in self.model.parameters():
                param.requires_grad = True
            print("Fine-tuning mode: All parameters")
            
        elif mode == 'conv_only':
            for name, param in self.model.named_parameters():
                if any(x in name for x in ['backbone', 'model.backbone', 'input_proj']):
                    param.requires_grad = True
            print("Fine-tuning mode: Convolutional block only (backbone + input projection)")
            print("NOTE: Input projection unfrozen to enable gradient flow from transformer to backbone")
            
        elif mode == 'transformer_only':
            for name, param in self.model.named_parameters():
                if 'model.transformer' in name or 'class_labels_classifier' in name or 'bbox_predictor' in name:
                    param.requires_grad = True
            print("Fine-tuning mode: Transformer only")
            print("WARNING: For Option 2, this will likely fail since backbone can't adapt to difference images")
            
        elif mode == 'class_head_only':
            for name, param in self.model.named_parameters():
                if 'class_labels_classifier' in name or 'bbox_predictor' in name:
                    param.requires_grad = True
            print("Fine-tuning mode: Classification head only")
            
        elif mode == 'transformer_subset':
            # Unfreeze only last few transformer layers
            for name, param in self.model.named_parameters():
                # Unfreeze last 2 encoder and decoder layers
                if any(x in name for x in ['encoder.layers.5', 'encoder.layers.4', 
                                            'decoder.layers.5', 'decoder.layers.4',
                                            'class_labels_classifier', 'bbox_predictor']):
                    param.requires_grad = True
            print("Fine-tuning mode: Transformer subset (last 2 layers)")
        
        else:
            raise ValueError(f"Unknown fine-tuning mode: {mode}")
        
        # Print trainable parameters
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.model.parameters())
        print(f"Trainable parameters: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")
    
    def get_model(self):
        """Return the model"""
        return self.model
    
    def print_model_structure(self):
        """Print model structure for debugging"""
        print("\n=== Model Structure ===")
        for name, module in self.model.named_children():
            print(f"{name}: {type(module)}")
            if hasattr(module, 'named_children'):
                for sub_name, sub_module in module.named_children():
                    print(f"  {sub_name}: {type(sub_module)}")


def get_parameter_groups(model, config):
    """
    Create parameter groups with different learning rates
    Useful for differential learning rates
    """
    backbone_params = []
    transformer_params = []
    head_params = []
    
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
            
        if 'backbone' in name:
            backbone_params.append(param)
        elif 'transformer' in name:
            transformer_params.append(param)
        else:
            head_params.append(param)
    
    param_groups = [
        {'params': backbone_params, 'lr': config.LEARNING_RATE * 0.1},  # Lower LR for backbone
        {'params': transformer_params, 'lr': config.LEARNING_RATE},
        {'params': head_params, 'lr': config.LEARNING_RATE * 2.0}  # Higher LR for head
    ]
    
    return param_groups


class SetCriterion(nn.Module):
    """
    DETR loss computation
    Combines classification loss, bounding box loss, and GIoU loss
    """
    def __init__(self, num_classes, weight_dict, eos_coef):
        super().__init__()
        self.num_classes = num_classes
        self.weight_dict = weight_dict
        self.eos_coef = eos_coef
        
        # Create weight for classification loss (lower weight for no-object class)
        empty_weight = torch.ones(num_classes + 1)
        empty_weight[-1] = eos_coef
        self.register_buffer('empty_weight', empty_weight)
    
    def forward(self, outputs, targets):
        """
        Compute losses
        outputs: dict with 'logits' and 'pred_boxes'
        targets: list of dicts with 'labels' and 'boxes'
        """
        # This is simplified - actual DETR uses Hungarian matching
        # For production, use the loss from transformers library
        logits = outputs['logits']  # [batch, num_queries, num_classes+1]
        pred_boxes = outputs['pred_boxes']  # [batch, num_queries, 4]
        
        # The actual implementation should use Hungarian matching
        # Here we provide a placeholder structure
        losses = {}
        
        # Classification loss
        # Should implement cross-entropy with Hungarian matching
        losses['loss_ce'] = torch.tensor(0.0, device=logits.device)
        
        # Bounding box loss (L1)
        losses['loss_bbox'] = torch.tensor(0.0, device=logits.device)
        
        # GIoU loss
        losses['loss_giou'] = torch.tensor(0.0, device=logits.device)
        
        return losses