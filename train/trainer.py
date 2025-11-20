"""
Training logic for HRM.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import os
from typing import Dict, Optional, Union

from train.losses import get_loss_function
from utils.helpers import save_checkpoint, get_device
from utils.logger import setup_logger

# Try to import simple optimizer as fallback
try:
    from utils.simple_optimizer import SimpleAdam, SimpleSGD
    HAS_SIMPLE_OPTIMIZER = True
except ImportError:
    HAS_SIMPLE_OPTIMIZER = False


class Trainer:
    """Trainer class for HRM model."""
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader],
        optimizer: Union[torch.optim.Optimizer, object],  # Accept any optimizer-like object
        task_type: str,
        device: Optional[torch.device] = None,
        log_dir: str = "logs",
        checkpoint_dir: str = "checkpoints"
    ):
        """
        Args:
            model: HRM model
            train_loader: Training data loader
            val_loader: Validation data loader (optional)
            optimizer: Optimizer
            task_type: Type of task ('sudoku', 'pathfinding', 'arc')
            device: Device to train on
            log_dir: Directory for logs
            checkpoint_dir: Directory for checkpoints
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.task_type = task_type
        self.device = device or get_device()
        self.log_dir = log_dir
        self.checkpoint_dir = checkpoint_dir
        
        # Move model to device
        self.model.to(self.device)
        
        # Loss function
        self.criterion = get_loss_function(task_type)
        self.criterion.to(self.device)
        
        # Logger
        self.logger = setup_logger('trainer', log_dir)
        
        # Create checkpoint directory
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        # Training state
        self.current_epoch = 0
        self.best_val_loss = float('inf')
        self.train_losses = []
        self.val_losses = []
    
    def train_epoch(self) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch + 1}")
        
        for batch in pbar:
            # Move to device
            inputs = batch['input'].to(self.device)
            targets = batch['target'].to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            
            # Compute loss
            loss = self.criterion(outputs, targets)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            # Update statistics
            total_loss += loss.item()
            num_batches += 1
            
            # Update progress bar
            pbar.set_postfix({'loss': loss.item()})
        
        avg_loss = total_loss / num_batches
        self.train_losses.append(avg_loss)
        
        return avg_loss
    
    def validate(self) -> float:
        """Validate the model."""
        if self.val_loader is None:
            return 0.0
        
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validating"):
                inputs = batch['input'].to(self.device)
                targets = batch['target'].to(self.device)
                
                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)
                
                total_loss += loss.item()
                num_batches += 1
        
        avg_loss = total_loss / num_batches
        self.val_losses.append(avg_loss)
        
        return avg_loss
    
    def train(self, num_epochs: int, save_every: int = 10, save_best: bool = True):
        """
        Train the model for multiple epochs.
        
        Args:
            num_epochs: Number of epochs to train
            save_every: Save checkpoint every N epochs
            save_best: Save checkpoint when validation loss improves
        """
        self.logger.info(f"Starting training for {num_epochs} epochs")
        self.logger.info(f"Task type: {self.task_type}")
        self.logger.info(f"Device: {self.device}")
        self.logger.info(f"Model parameters: {sum(p.numel() for p in self.model.parameters() if p.requires_grad):,}")
        
        for epoch in range(num_epochs):
            self.current_epoch = epoch
            
            # Train
            train_loss = self.train_epoch()
            self.logger.info(f"Epoch {epoch + 1}/{num_epochs} - Train Loss: {train_loss:.4f}")
            
            # Validate
            if self.val_loader is not None:
                val_loss = self.validate()
                self.logger.info(f"Epoch {epoch + 1}/{num_epochs} - Val Loss: {val_loss:.4f}")
                
                # Save best model
                if save_best and val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    checkpoint_path = os.path.join(
                        self.checkpoint_dir,
                        f"best_model_{self.task_type}.pth"
                    )
                    # Only save optimizer state if it's a PyTorch optimizer
                    try:
                        save_checkpoint(
                            self.model,
                            self.optimizer,
                            epoch,
                            val_loss,
                            checkpoint_path,
                            train_loss=train_loss
                        )
                    except (AttributeError, TypeError):
                        # Manual optimizer doesn't have state_dict, save without it
                        checkpoint = {
                            'epoch': epoch,
                            'model_state_dict': self.model.state_dict(),
                            'loss': val_loss,
                            'train_loss': train_loss
                        }
                        torch.save(checkpoint, checkpoint_path)
                    self.logger.info(f"Saved best model (val_loss: {val_loss:.4f})")
            
            # Save checkpoint periodically
            if (epoch + 1) % save_every == 0:
                checkpoint_path = os.path.join(
                    self.checkpoint_dir,
                    f"checkpoint_epoch_{epoch + 1}_{self.task_type}.pth"
                )
                try:
                    save_checkpoint(
                        self.model,
                        self.optimizer,
                        epoch,
                        train_loss,
                        checkpoint_path,
                        val_loss=val_loss if self.val_loader else None
                    )
                except (AttributeError, TypeError):
                    # Manual optimizer doesn't have state_dict, save without it
                    checkpoint = {
                        'epoch': epoch,
                        'model_state_dict': self.model.state_dict(),
                        'loss': train_loss,
                        'val_loss': val_loss if self.val_loader else None
                    }
                    torch.save(checkpoint, checkpoint_path)
                self.logger.info(f"Saved checkpoint at epoch {epoch + 1}")
        
        self.logger.info("Training completed")

