"""
Training Module for Multi-Task Learning System

This module provides comprehensive training functionality including:
- Training loop with multi-task loss
- Evaluation metrics
- Model checkpointing
- Progress tracking
- Early stopping
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from typing import Dict, List, Tuple, Optional, Any
import time
import logging
from pathlib import Path
import json
import numpy as np
from collections import defaultdict

from ..models.multi_task_cnn import MultiTaskCNN
from ..data.multi_task_dataset import DataLoader
from ..config.config import Config

logger = logging.getLogger(__name__)


class MultiTaskTrainer:
    """
    Trainer class for multi-task CNN model.
    """
    
    def __init__(self, 
                 model: MultiTaskCNN,
                 config: Config,
                 device: torch.device):
        """
        Initialize the trainer.
        
        Args:
            model: Multi-task CNN model
            config: Configuration object
            device: Device to run training on
        """
        self.model = model
        self.config = config
        self.device = device
        
        # Initialize optimizer and scheduler
        self.optimizer = self._create_optimizer()
        self.scheduler = self._create_scheduler()
        
        # Loss functions
        self.digit_criterion = nn.CrossEntropyLoss()
        self.binary_criterion = nn.CrossEntropyLoss()
        
        # Training state
        self.current_epoch = 0
        self.best_val_loss = float('inf')
        self.patience_counter = 0
        self.training_history = defaultdict(list)
        
        # Setup logging
        self.writer = None
        if config.logging.tensorboard_log_dir:
            self.writer = SummaryWriter(config.logging.tensorboard_log_dir)
        
        # Setup checkpointing
        self.checkpoint_dir = Path(config.logging.checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Initialized trainer with device: {device}")
        logger.info(f"Model has {sum(p.numel() for p in model.parameters() if p.requires_grad)} parameters")
    
    def _create_optimizer(self) -> optim.Optimizer:
        """Create optimizer based on configuration."""
        return optim.Adam(
            self.model.parameters(),
            lr=self.config.training.learning_rate,
            weight_decay=self.config.training.weight_decay
        )
    
    def _create_scheduler(self) -> optim.lr_scheduler.StepLR:
        """Create learning rate scheduler."""
        return optim.lr_scheduler.StepLR(
            self.optimizer,
            step_size=self.config.training.scheduler_step_size,
            gamma=self.config.training.scheduler_gamma
        )
    
    def _compute_loss(self, 
                     digit_logits: torch.Tensor,
                     binary_logits: torch.Tensor,
                     digit_labels: torch.Tensor,
                     binary_labels: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute multi-task loss.
        
        Args:
            digit_logits: Logits for digit classification
            binary_logits: Logits for binary classification
            digit_labels: True digit labels
            binary_labels: True binary labels
            
        Returns:
            Tuple of (total_loss, loss_dict)
        """
        # Compute individual losses
        digit_loss = self.digit_criterion(digit_logits, digit_labels)
        binary_loss = self.binary_criterion(binary_logits, binary_labels)
        
        # Weighted combination
        total_loss = (self.config.training.task_weights['digit'] * digit_loss +
                     self.config.training.task_weights['binary'] * binary_loss)
        
        loss_dict = {
            'total_loss': total_loss.item(),
            'digit_loss': digit_loss.item(),
            'binary_loss': binary_loss.item()
        }
        
        return total_loss, loss_dict
    
    def _compute_metrics(self,
                        digit_logits: torch.Tensor,
                        binary_logits: torch.Tensor,
                        digit_labels: torch.Tensor,
                        binary_labels: torch.Tensor) -> Dict[str, float]:
        """
        Compute evaluation metrics.
        
        Args:
            digit_logits: Logits for digit classification
            binary_logits: Logits for binary classification
            digit_labels: True digit labels
            binary_labels: True binary labels
            
        Returns:
            Dictionary of metrics
        """
        with torch.no_grad():
            # Predictions
            digit_preds = torch.argmax(digit_logits, dim=1)
            binary_preds = torch.argmax(binary_logits, dim=1)
            
            # Accuracies
            digit_accuracy = (digit_preds == digit_labels).float().mean().item()
            binary_accuracy = (binary_preds == binary_labels).float().mean().item()
            
            # Per-class accuracies for digits
            digit_class_acc = {}
            for class_id in range(self.config.model.num_classes):
                mask = digit_labels == class_id
                if mask.sum() > 0:
                    class_acc = (digit_preds[mask] == digit_labels[mask]).float().mean().item()
                    digit_class_acc[f'digit_class_{class_id}_acc'] = class_acc
            
            metrics = {
                'digit_accuracy': digit_accuracy,
                'binary_accuracy': binary_accuracy,
                'overall_accuracy': (digit_accuracy + binary_accuracy) / 2,
                **digit_class_acc
            }
            
            return metrics
    
    def train_epoch(self, train_loader: DataLoader) -> Dict[str, float]:
        """
        Train for one epoch.
        
        Args:
            train_loader: Training data loader
            
        Returns:
            Dictionary of training metrics
        """
        self.model.train()
        
        epoch_metrics = defaultdict(list)
        num_batches = len(train_loader)
        
        for batch_idx, (images, digit_labels, binary_labels) in enumerate(train_loader):
            # Move to device
            images = images.to(self.device)
            digit_labels = digit_labels.to(self.device)
            binary_labels = binary_labels.to(self.device)
            
            # Forward pass
            digit_logits, binary_logits = self.model(images)
            
            # Compute loss
            loss, loss_dict = self._compute_loss(
                digit_logits, binary_logits, digit_labels, binary_labels
            )
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping
            if self.config.training.gradient_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), 
                    self.config.training.gradient_clip_norm
                )
            
            self.optimizer.step()
            
            # Compute metrics
            metrics = self._compute_metrics(
                digit_logits, binary_logits, digit_labels, binary_labels
            )
            
            # Store metrics
            for key, value in {**loss_dict, **metrics}.items():
                epoch_metrics[key].append(value)
            
            # Log progress
            if batch_idx % 100 == 0:
                logger.info(
                    f'Epoch {self.current_epoch}, Batch {batch_idx}/{num_batches}, '
                    f'Loss: {loss.item():.4f}, Digit Acc: {metrics["digit_accuracy"]:.4f}, '
                    f'Binary Acc: {metrics["binary_accuracy"]:.4f}'
                )
        
        # Average metrics over epoch
        avg_metrics = {key: np.mean(values) for key, values in epoch_metrics.items()}
        
        return avg_metrics
    
    def validate(self, val_loader: DataLoader) -> Dict[str, float]:
        """
        Validate the model.
        
        Args:
            val_loader: Validation data loader
            
        Returns:
            Dictionary of validation metrics
        """
        self.model.eval()
        
        epoch_metrics = defaultdict(list)
        
        with torch.no_grad():
            for images, digit_labels, binary_labels in val_loader:
                # Move to device
                images = images.to(self.device)
                digit_labels = digit_labels.to(self.device)
                binary_labels = binary_labels.to(self.device)
                
                # Forward pass
                digit_logits, binary_logits = self.model(images)
                
                # Compute loss
                loss, loss_dict = self._compute_loss(
                    digit_logits, binary_logits, digit_labels, binary_labels
                )
                
                # Compute metrics
                metrics = self._compute_metrics(
                    digit_logits, binary_logits, digit_labels, binary_labels
                )
                
                # Store metrics
                for key, value in {**loss_dict, **metrics}.items():
                    epoch_metrics[key].append(value)
        
        # Average metrics over epoch
        avg_metrics = {key: np.mean(values) for key, values in epoch_metrics.items()}
        
        return avg_metrics
    
    def train(self, 
              train_loader: DataLoader,
              val_loader: Optional[DataLoader] = None) -> Dict[str, List[float]]:
        """
        Train the model for multiple epochs.
        
        Args:
            train_loader: Training data loader
            val_loader: Optional validation data loader
            
        Returns:
            Training history
        """
        logger.info(f"Starting training for {self.config.training.num_epochs} epochs")
        
        start_time = time.time()
        
        for epoch in range(self.config.training.num_epochs):
            self.current_epoch = epoch
            
            # Training
            train_metrics = self.train_epoch(train_loader)
            
            # Validation
            val_metrics = {}
            if val_loader is not None:
                val_metrics = self.validate(val_loader)
                
                # Early stopping check
                val_loss = val_metrics['total_loss']
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.patience_counter = 0
                    self.save_checkpoint('best_model.pth')
                else:
                    self.patience_counter += 1
                
                if self.patience_counter >= self.config.training.early_stopping_patience:
                    logger.info(f"Early stopping at epoch {epoch}")
                    break
            
            # Learning rate scheduling
            self.scheduler.step()
            
            # Log metrics
            self._log_metrics(epoch, train_metrics, val_metrics)
            
            # Save checkpoint
            if (self.config.logging.save_checkpoints and 
                epoch % self.config.logging.checkpoint_frequency == 0):
                self.save_checkpoint(f'checkpoint_epoch_{epoch}.pth')
        
        training_time = time.time() - start_time
        logger.info(f"Training completed in {training_time:.2f} seconds")
        
        return dict(self.training_history)
    
    def _log_metrics(self, 
                    epoch: int,
                    train_metrics: Dict[str, float],
                    val_metrics: Dict[str, float]) -> None:
        """Log metrics to console and tensorboard."""
        
        # Store in history
        for key, value in train_metrics.items():
            self.training_history[f'train_{key}'].append(value)
        for key, value in val_metrics.items():
            self.training_history[f'val_{key}'].append(value)
        
        # Console logging
        logger.info(f"Epoch {epoch}:")
        logger.info(f"  Train - Loss: {train_metrics['total_loss']:.4f}, "
                   f"Digit Acc: {train_metrics['digit_accuracy']:.4f}, "
                   f"Binary Acc: {train_metrics['binary_accuracy']:.4f}")
        
        if val_metrics:
            logger.info(f"  Val   - Loss: {val_metrics['total_loss']:.4f}, "
                       f"Digit Acc: {val_metrics['digit_accuracy']:.4f}, "
                       f"Binary Acc: {val_metrics['binary_accuracy']:.4f}")
        
        # Tensorboard logging
        if self.writer:
            for key, value in train_metrics.items():
                self.writer.add_scalar(f'Train/{key}', value, epoch)
            for key, value in val_metrics.items():
                self.writer.add_scalar(f'Val/{key}', value, epoch)
            
            self.writer.add_scalar('Learning_Rate', self.optimizer.param_groups[0]['lr'], epoch)
    
    def save_checkpoint(self, filename: str) -> None:
        """Save model checkpoint."""
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'training_history': dict(self.training_history),
            'config': self.config.to_dict()
        }
        
        checkpoint_path = self.checkpoint_dir / filename
        torch.save(checkpoint, checkpoint_path)
        logger.info(f"Checkpoint saved to {checkpoint_path}")
    
    def load_checkpoint(self, filename: str) -> None:
        """Load model checkpoint."""
        checkpoint_path = self.checkpoint_dir / filename
        
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.current_epoch = checkpoint['epoch']
        self.best_val_loss = checkpoint['best_val_loss']
        self.training_history = defaultdict(list, checkpoint['training_history'])
        
        logger.info(f"Checkpoint loaded from {checkpoint_path}")
    
    def evaluate(self, test_loader: DataLoader) -> Dict[str, float]:
        """
        Evaluate the model on test data.
        
        Args:
            test_loader: Test data loader
            
        Returns:
            Dictionary of test metrics
        """
        logger.info("Evaluating model on test data")
        
        test_metrics = self.validate(test_loader)
        
        logger.info("Test Results:")
        logger.info(f"  Digit Accuracy: {test_metrics['digit_accuracy']:.4f}")
        logger.info(f"  Binary Accuracy: {test_metrics['binary_accuracy']:.4f}")
        logger.info(f"  Overall Accuracy: {test_metrics['overall_accuracy']:.4f}")
        
        return test_metrics
    
    def close(self) -> None:
        """Close trainer and cleanup resources."""
        if self.writer:
            self.writer.close()
        logger.info("Trainer closed")
