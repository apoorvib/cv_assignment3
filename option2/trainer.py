"""
Training loop for DETR moved object detection
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR, CosineAnnealingLR
from pathlib import Path
import time
import json
from tqdm import tqdm

import warnings
warnings.filterwarnings("ignore")

import logging
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("torch").setLevel(logging.ERROR)

class DETRTrainer:
    def __init__(self, model, train_loader, test_loader, config):
        self.model = model.to(config.DEVICE)
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.config = config
        self.device = config.DEVICE
        
        # Setup optimizer
        self.optimizer = self._setup_optimizer()
        self.scheduler = self._setup_scheduler()
        
        # Create output directories
        Path(config.OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
        Path(config.CHECKPOINT_DIR).mkdir(parents=True, exist_ok=True)
        
        # Training history
        self.history = {
            'train_loss': [],
            'test_loss': [],
            'train_loss_ce': [],
            'train_loss_bbox': [],
            'train_loss_giou': [],
        }
        
    def _setup_optimizer(self):
        """Setup optimizer"""
        # Get only parameters that require gradients
        params = [p for p in self.model.parameters() if p.requires_grad]
        
        optimizer = optim.AdamW(
            params,
            lr=self.config.LEARNING_RATE,
            weight_decay=self.config.WEIGHT_DECAY
        )
        return optimizer
    
    def _setup_scheduler(self):
        """Setup learning rate scheduler"""
        if self.config.LR_SCHEDULER == "step":
            scheduler = StepLR(
                self.optimizer,
                step_size=self.config.LR_STEP_SIZE,
                gamma=self.config.LR_GAMMA
            )
        elif self.config.LR_SCHEDULER == "cosine":
            scheduler = CosineAnnealingLR(
                self.optimizer,
                T_max=self.config.NUM_EPOCHS
            )
        else:
            scheduler = None
        
        return scheduler
    
    def train_epoch(self, epoch):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        total_loss_ce = 0
        total_loss_bbox = 0
        total_loss_giou = 0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch+1}/{self.config.NUM_EPOCHS}")
        
        for batch_idx, (images, targets, _) in enumerate(pbar):
            images = images.to(self.device)
            
            # Prepare targets for DETR format
            targets = [{k: v.to(self.device) for k, v in t.items()} for t in targets]
            
            # Forward pass
            outputs = self.model(pixel_values=images, labels=targets)
            
            # DETR model returns loss directly when labels are provided
            loss = outputs.loss
            loss_dict = outputs.loss_dict
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=0.1)
            
            self.optimizer.step()
            
            # Accumulate losses
            total_loss += loss.item()
            total_loss_ce += loss_dict.get('loss_ce', torch.tensor(0.0)).item()
            total_loss_bbox += loss_dict.get('loss_bbox', torch.tensor(0.0)).item()
            total_loss_giou += loss_dict.get('loss_giou', torch.tensor(0.0)).item()
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'lr': f"{self.optimizer.param_groups[0]['lr']:.6f}"
            })
            
            # Log at intervals
            if batch_idx % self.config.LOG_INTERVAL == 0:
                print(f"\nBatch {batch_idx}/{len(self.train_loader)}: "
                      f"Loss: {loss.item():.4f}, "
                      f"CE: {loss_dict.get('loss_ce', 0):.4f}, "
                      f"BBox: {loss_dict.get('loss_bbox', 0):.4f}, "
                      f"GIoU: {loss_dict.get('loss_giou', 0):.4f}")
        
        # Calculate average losses
        avg_loss = total_loss / len(self.train_loader)
        avg_loss_ce = total_loss_ce / len(self.train_loader)
        avg_loss_bbox = total_loss_bbox / len(self.train_loader)
        avg_loss_giou = total_loss_giou / len(self.train_loader)
        
        return avg_loss, avg_loss_ce, avg_loss_bbox, avg_loss_giou
    
    def validate(self):
        """Validate on test set"""
        self.model.eval()
        total_loss = 0
        
        with torch.no_grad():
            for images, targets, _ in tqdm(self.test_loader, desc="Validating"):
                images = images.to(self.device)
                targets = [{k: v.to(self.device) for k, v in t.items()} for t in targets]
                
                outputs = self.model(pixel_values=images, labels=targets)
                loss = outputs.loss
                total_loss += loss.item()
        
        avg_loss = total_loss / len(self.test_loader)
        return avg_loss
    
    def train(self):
        """Main training loop"""
        print(f"\n{'='*50}")
        print(f"Starting training for {self.config.NUM_EPOCHS} epochs")
        print(f"Fine-tuning mode: {self.config.FINETUNE_MODE}")
        print(f"{'='*50}\n")
        
        best_loss = float('inf')
        start_time = time.time()
        
        for epoch in range(self.config.NUM_EPOCHS):
            epoch_start = time.time()
            
            # Train
            train_loss, loss_ce, loss_bbox, loss_giou = self.train_epoch(epoch)
            
            # Validate
            test_loss = self.validate()
            
            # Update scheduler
            if self.scheduler:
                self.scheduler.step()
            
            # Record history
            self.history['train_loss'].append(train_loss)
            self.history['test_loss'].append(test_loss)
            self.history['train_loss_ce'].append(loss_ce)
            self.history['train_loss_bbox'].append(loss_bbox)
            self.history['train_loss_giou'].append(loss_giou)
            
            epoch_time = time.time() - epoch_start
            
            # Print epoch summary
            print(f"\n{'='*50}")
            print(f"Epoch {epoch+1}/{self.config.NUM_EPOCHS} Summary:")
            print(f"Train Loss: {train_loss:.4f}")
            print(f"  - CE Loss: {loss_ce:.4f}")
            print(f"  - BBox Loss: {loss_bbox:.4f}")
            print(f"  - GIoU Loss: {loss_giou:.4f}")
            print(f"Test Loss: {test_loss:.4f}")
            print(f"Time: {epoch_time:.2f}s")
            print(f"{'='*50}\n")
            
            # Save checkpoint
            if (epoch + 1) % self.config.SAVE_INTERVAL == 0:
                self.save_checkpoint(epoch, test_loss)
            
            # Save best model
            if test_loss < best_loss:
                best_loss = test_loss
                self.save_checkpoint(epoch, test_loss, is_best=True)
                print(f"New best model saved with loss: {best_loss:.4f}\n")
        
        total_time = time.time() - start_time
        print(f"\nTraining completed in {total_time/60:.2f} minutes")
        
        # Save final model and history
        self.save_checkpoint(self.config.NUM_EPOCHS - 1, test_loss, is_final=True)
        self.save_history()
    
    def save_checkpoint(self, epoch, loss, is_best=False, is_final=False):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'loss': loss,
            'config': self.config.get_config()
        }
        
        if self.scheduler:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
        
        # Save checkpoint
        if is_best:
            path = Path(self.config.CHECKPOINT_DIR) / 'best_model.pth'
        elif is_final:
            path = Path(self.config.CHECKPOINT_DIR) / 'final_model.pth'
        else:
            path = Path(self.config.CHECKPOINT_DIR) / f'checkpoint_epoch_{epoch+1}.pth'
        
        torch.save(checkpoint, path)
        print(f"Checkpoint saved: {path}")
    
    def save_history(self):
        """Save training history"""
        history_path = Path(self.config.OUTPUT_DIR) / 'training_history.json'
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=4)
        print(f"Training history saved: {history_path}")
    
    def load_checkpoint(self, checkpoint_path):
        """Load model checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if self.scheduler and 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        print(f"Checkpoint loaded from {checkpoint_path}")
        return checkpoint['epoch'], checkpoint['loss']