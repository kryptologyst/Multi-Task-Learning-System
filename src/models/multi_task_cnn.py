"""
Multi-Task CNN Model Implementation

This module implements a multi-task learning CNN that performs digit classification
and even/odd prediction on MNIST dataset using a shared encoder.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Dict, Any
import logging

logger = logging.getLogger(__name__)


class MultiTaskCNN(nn.Module):
    """
    Multi-task CNN model with shared encoder and task-specific heads.
    
    The model learns to perform:
    1. Digit classification (10 classes: 0-9)
    2. Even/Odd classification (binary: 0=even, 1=odd)
    """
    
    def __init__(self, 
                 input_channels: int = 1,
                 shared_channels: Tuple[int, int] = (32, 64),
                 kernel_size: int = 3,
                 pool_size: int = 2,
                 dropout_rate: float = 0.2,
                 num_classes: int = 10,
                 num_binary_classes: int = 2):
        """
        Initialize the multi-task CNN model.
        
        Args:
            input_channels: Number of input channels (1 for grayscale)
            shared_channels: Tuple of (first, second) conv layer channels
            kernel_size: Size of convolutional kernels
            pool_size: Size of max pooling
            dropout_rate: Dropout rate for regularization
            num_classes: Number of digit classes (10 for MNIST)
            num_binary_classes: Number of binary classes (2 for even/odd)
        """
        super(MultiTaskCNN, self).__init__()
        
        self.input_channels = input_channels
        self.shared_channels = shared_channels
        self.kernel_size = kernel_size
        self.pool_size = pool_size
        self.dropout_rate = dropout_rate
        self.num_classes = num_classes
        self.num_binary_classes = num_binary_classes
        
        # Shared encoder layers
        self.shared_encoder = nn.Sequential(
            # First conv block
            nn.Conv2d(input_channels, shared_channels[0], kernel_size, padding=1),
            nn.BatchNorm2d(shared_channels[0]),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(pool_size),
            nn.Dropout2d(dropout_rate),
            
            # Second conv block
            nn.Conv2d(shared_channels[0], shared_channels[1], kernel_size, padding=1),
            nn.BatchNorm2d(shared_channels[1]),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(pool_size),
            nn.Dropout2d(dropout_rate),
            
            # Flatten for fully connected layers
            nn.Flatten()
        )
        
        # Calculate the size of flattened features
        # For MNIST 28x28: after 2 max pools of size 2, we get 7x7
        self.feature_size = shared_channels[1] * 7 * 7
        
        # Task-specific heads
        self.digit_classifier = nn.Sequential(
            nn.Linear(self.feature_size, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(128, num_classes)
        )
        
        self.binary_classifier = nn.Sequential(
            nn.Linear(self.feature_size, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(64, num_binary_classes)
        )
        
        # Initialize weights
        self._initialize_weights()
        
        logger.info(f"Initialized MultiTaskCNN with {self._count_parameters()} parameters")
    
    def _initialize_weights(self) -> None:
        """Initialize model weights using Xavier initialization."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0)
    
    def _count_parameters(self) -> int:
        """Count the total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through the model.
        
        Args:
            x: Input tensor of shape (batch_size, channels, height, width)
            
        Returns:
            Tuple of (digit_logits, binary_logits)
        """
        # Extract shared features
        shared_features = self.shared_encoder(x)
        
        # Task-specific predictions
        digit_logits = self.digit_classifier(shared_features)
        binary_logits = self.binary_classifier(shared_features)
        
        return digit_logits, binary_logits
    
    def get_shared_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract shared features without task-specific predictions.
        
        Args:
            x: Input tensor
            
        Returns:
            Shared feature tensor
        """
        return self.shared_encoder(x)
    
    def predict(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Make predictions and return probabilities.
        
        Args:
            x: Input tensor
            
        Returns:
            Dictionary with predictions and probabilities
        """
        self.eval()
        with torch.no_grad():
            digit_logits, binary_logits = self.forward(x)
            
            return {
                'digit_logits': digit_logits,
                'binary_logits': binary_logits,
                'digit_probs': F.softmax(digit_logits, dim=1),
                'binary_probs': F.softmax(binary_logits, dim=1),
                'digit_preds': torch.argmax(digit_logits, dim=1),
                'binary_preds': torch.argmax(binary_logits, dim=1)
            }
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model configuration information."""
        return {
            'input_channels': self.input_channels,
            'shared_channels': self.shared_channels,
            'kernel_size': self.kernel_size,
            'pool_size': self.pool_size,
            'dropout_rate': self.dropout_rate,
            'num_classes': self.num_classes,
            'num_binary_classes': self.num_binary_classes,
            'feature_size': self.feature_size,
            'total_parameters': self._count_parameters()
        }
