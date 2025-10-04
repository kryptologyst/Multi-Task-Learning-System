"""
Multi-Task Learning System Package

A comprehensive multi-task learning system for digit classification and even/odd prediction.
"""

__version__ = "1.0.0"
__author__ = "AI Projects"
__email__ = "ai@projects.com"

from .models.multi_task_cnn import MultiTaskCNN
from .data.multi_task_dataset import MultiTaskMNIST, create_data_loaders
from .training.trainer import MultiTaskTrainer
from .config.config import Config, create_default_config
from .database.mock_database import MockDatabase, ExperimentManager
from .visualization.visualizer import TrainingVisualizer

__all__ = [
    "MultiTaskCNN",
    "MultiTaskMNIST", 
    "create_data_loaders",
    "MultiTaskTrainer",
    "Config",
    "create_default_config",
    "MockDatabase",
    "ExperimentManager",
    "TrainingVisualizer"
]
