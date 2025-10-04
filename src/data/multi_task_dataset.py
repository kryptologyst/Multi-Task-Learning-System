"""
Multi-Task MNIST Dataset Implementation

This module provides a custom dataset class for multi-task learning on MNIST,
where each sample has both digit classification and even/odd labels.
"""

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms
from typing import Tuple, Optional, Callable
import logging

logger = logging.getLogger(__name__)


class MultiTaskMNIST(Dataset):
    """
    Multi-task MNIST dataset that provides both digit classification
    and even/odd classification labels for each image.
    """
    
    def __init__(self, 
                 root: str = './data',
                 train: bool = True,
                 download: bool = True,
                 transform: Optional[Callable] = None,
                 target_transform: Optional[Callable] = None):
        """
        Initialize the multi-task MNIST dataset.
        
        Args:
            root: Root directory for storing the dataset
            train: If True, creates dataset from training data, otherwise test data
            download: If True, downloads the dataset if not found
            transform: Optional transform to be applied on images
            target_transform: Optional transform to be applied on targets
        """
        self.root = root
        self.train = train
        self.download = download
        
        # Default transforms
        if transform is None:
            self.transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.1307,), (0.3081,))  # MNIST normalization
            ])
        else:
            self.transform = transform
            
        self.target_transform = target_transform
        
        # Load MNIST dataset
        self.mnist = datasets.MNIST(
            root=root,
            train=train,
            download=download,
            transform=self.transform
        )
        
        logger.info(f"Loaded {'training' if train else 'test'} MNIST dataset with {len(self.mnist)} samples")
    
    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        return len(self.mnist)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, int]:
        """
        Get a sample from the dataset.
        
        Args:
            idx: Index of the sample
            
        Returns:
            Tuple of (image, digit_label, even_odd_label)
                - image: Tensor of shape (1, 28, 28)
                - digit_label: Integer from 0-9
                - even_odd_label: 0 for even, 1 for odd
        """
        image, digit_label = self.mnist[idx]
        
        # Create even/odd label (0 = even, 1 = odd)
        even_odd_label = digit_label % 2
        
        if self.target_transform is not None:
            digit_label = self.target_transform(digit_label)
            even_odd_label = self.target_transform(even_odd_label)
        
        return image, digit_label, even_odd_label
    
    def get_class_distribution(self) -> Tuple[dict, dict]:
        """
        Get the distribution of classes in the dataset.
        
        Returns:
            Tuple of (digit_distribution, even_odd_distribution)
        """
        digit_counts = {}
        even_odd_counts = {0: 0, 1: 0}  # 0=even, 1=odd
        
        for _, digit_label, even_odd_label in self:
            digit_counts[digit_label] = digit_counts.get(digit_label, 0) + 1
            even_odd_counts[even_odd_label] += 1
        
        return digit_counts, even_odd_counts
    
    def visualize_samples(self, num_samples: int = 8) -> None:
        """
        Visualize random samples from the dataset.
        
        Args:
            num_samples: Number of samples to visualize
        """
        import matplotlib.pyplot as plt
        
        fig, axes = plt.subplots(2, 4, figsize=(12, 6))
        axes = axes.ravel()
        
        for i in range(num_samples):
            idx = torch.randint(0, len(self), (1,)).item()
            image, digit_label, even_odd_label = self[idx]
            
            # Denormalize image for visualization
            image = image * 0.3081 + 0.1307
            image = image.squeeze()
            
            axes[i].imshow(image, cmap='gray')
            axes[i].set_title(f'Digit: {digit_label}, {"Even" if even_odd_label == 0 else "Odd"}')
            axes[i].axis('off')
        
        plt.tight_layout()
        plt.show()


def create_data_loaders(batch_size: int = 64,
                       num_workers: int = 4,
                       pin_memory: bool = True,
                       root: str = './data') -> Tuple[DataLoader, DataLoader]:
    """
    Create training and test data loaders for multi-task MNIST.
    
    Args:
        batch_size: Batch size for data loaders
        num_workers: Number of worker processes for data loading
        pin_memory: Whether to pin memory for faster GPU transfer
        root: Root directory for dataset storage
        
    Returns:
        Tuple of (train_loader, test_loader)
    """
    # Create datasets
    train_dataset = MultiTaskMNIST(root=root, train=True, download=True)
    test_dataset = MultiTaskMNIST(root=root, train=False, download=True)
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    
    logger.info(f"Created data loaders: train={len(train_loader)} batches, test={len(test_loader)} batches")
    
    return train_loader, test_loader


def get_data_info(train_loader: DataLoader, test_loader: DataLoader) -> dict:
    """
    Get information about the datasets.
    
    Args:
        train_loader: Training data loader
        test_loader: Test data loader
        
    Returns:
        Dictionary with dataset information
    """
    train_dataset = train_loader.dataset
    test_dataset = test_loader.dataset
    
    train_digit_dist, train_even_odd_dist = train_dataset.get_class_distribution()
    test_digit_dist, test_even_odd_dist = test_dataset.get_class_distribution()
    
    return {
        'train_samples': len(train_dataset),
        'test_samples': len(test_dataset),
        'train_digit_distribution': train_digit_dist,
        'test_digit_distribution': test_digit_dist,
        'train_even_odd_distribution': train_even_odd_dist,
        'test_even_odd_distribution': test_even_odd_dist,
        'batch_size': train_loader.batch_size,
        'num_train_batches': len(train_loader),
        'num_test_batches': len(test_loader)
    }
