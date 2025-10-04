"""
Configuration Management for Multi-Task Learning System

This module provides configuration management using dataclasses and YAML files
for easy hyperparameter tuning and experiment tracking.
"""

from dataclasses import dataclass, field
from typing import Dict, Any, Optional, Tuple
import yaml
import json
import os
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


@dataclass
class ModelConfig:
    """Configuration for the multi-task CNN model."""
    input_channels: int = 1
    shared_channels: Tuple[int, int] = (32, 64)
    kernel_size: int = 3
    pool_size: int = 2
    dropout_rate: float = 0.2
    num_classes: int = 10
    num_binary_classes: int = 2


@dataclass
class TrainingConfig:
    """Configuration for training parameters."""
    batch_size: int = 64
    num_epochs: int = 10
    learning_rate: float = 0.001
    weight_decay: float = 1e-4
    scheduler_gamma: float = 0.1
    scheduler_step_size: int = 5
    early_stopping_patience: int = 5
    gradient_clip_norm: float = 1.0
    task_weights: Dict[str, float] = field(default_factory=lambda: {"digit": 1.0, "binary": 1.0})


@dataclass
class DataConfig:
    """Configuration for data loading and preprocessing."""
    root_dir: str = "./data"
    num_workers: int = 4
    pin_memory: bool = True
    download: bool = True
    normalize: bool = True
    augmentation: bool = False
    augmentation_params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class LoggingConfig:
    """Configuration for logging and monitoring."""
    log_level: str = "INFO"
    log_file: Optional[str] = None
    log_dir: str = "./logs"
    save_checkpoints: bool = True
    checkpoint_dir: str = "./checkpoints"
    checkpoint_frequency: int = 5
    tensorboard_log_dir: str = "./runs"
    wandb_project: Optional[str] = None
    wandb_entity: Optional[str] = None


@dataclass
class ExperimentConfig:
    """Configuration for experiment tracking."""
    experiment_name: str = "multi_task_cnn"
    run_name: Optional[str] = None
    tags: list = field(default_factory=list)
    notes: str = ""
    seed: int = 42
    device: str = "auto"  # "auto", "cpu", "cuda", "mps"


@dataclass
class Config:
    """Main configuration class containing all sub-configurations."""
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    data: DataConfig = field(default_factory=DataConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    
    def __post_init__(self):
        """Post-initialization setup."""
        # Create directories if they don't exist
        self._create_directories()
        
        # Set up logging
        self._setup_logging()
    
    def _create_directories(self) -> None:
        """Create necessary directories."""
        directories = [
            self.data.root_dir,
            self.logging.log_dir,
            self.logging.checkpoint_dir,
            self.logging.tensorboard_log_dir
        ]
        
        for directory in directories:
            Path(directory).mkdir(parents=True, exist_ok=True)
    
    def _setup_logging(self) -> None:
        """Set up logging configuration."""
        log_level = getattr(logging, self.logging.log_level.upper())
        
        # Configure root logger
        logging.basicConfig(
            level=log_level,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.StreamHandler(),
                logging.FileHandler(self.logging.log_file) if self.logging.log_file else logging.NullHandler()
            ]
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return {
            'model': self.model.__dict__,
            'training': self.training.__dict__,
            'data': self.data.__dict__,
            'logging': self.logging.__dict__,
            'experiment': self.experiment.__dict__
        }
    
    def to_yaml(self, filepath: str) -> None:
        """Save configuration to YAML file."""
        with open(filepath, 'w') as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, indent=2)
        logger.info(f"Configuration saved to {filepath}")
    
    def to_json(self, filepath: str) -> None:
        """Save configuration to JSON file."""
        with open(filepath, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
        logger.info(f"Configuration saved to {filepath}")
    
    @classmethod
    def from_yaml(cls, filepath: str) -> 'Config':
        """Load configuration from YAML file."""
        with open(filepath, 'r') as f:
            config_dict = yaml.safe_load(f)
        
        # Create sub-configurations
        model_config = ModelConfig(**config_dict.get('model', {}))
        training_config = TrainingConfig(**config_dict.get('training', {}))
        data_config = DataConfig(**config_dict.get('data', {}))
        logging_config = LoggingConfig(**config_dict.get('logging', {}))
        experiment_config = ExperimentConfig(**config_dict.get('experiment', {}))
        
        return cls(
            model=model_config,
            training=training_config,
            data=data_config,
            logging=logging_config,
            experiment=experiment_config
        )
    
    @classmethod
    def from_json(cls, filepath: str) -> 'Config':
        """Load configuration from JSON file."""
        with open(filepath, 'r') as f:
            config_dict = json.load(f)
        
        # Create sub-configurations
        model_config = ModelConfig(**config_dict.get('model', {}))
        training_config = TrainingConfig(**config_dict.get('training', {}))
        data_config = DataConfig(**config_dict.get('data', {}))
        logging_config = LoggingConfig(**config_dict.get('logging', {}))
        experiment_config = ExperimentConfig(**config_dict.get('experiment', {}))
        
        return cls(
            model=model_config,
            training=training_config,
            data=data_config,
            logging=logging_config,
            experiment=experiment_config
        )
    
    def update(self, updates: Dict[str, Any]) -> None:
        """Update configuration with new values."""
        for section, values in updates.items():
            if hasattr(self, section):
                section_config = getattr(self, section)
                for key, value in values.items():
                    if hasattr(section_config, key):
                        setattr(section_config, key, value)
                    else:
                        logger.warning(f"Unknown configuration key: {section}.{key}")
            else:
                logger.warning(f"Unknown configuration section: {section}")


def create_default_config() -> Config:
    """Create a default configuration."""
    return Config()


def create_config_from_args(args) -> Config:
    """Create configuration from command line arguments."""
    config = create_default_config()
    
    # Update configuration based on command line arguments
    if hasattr(args, 'batch_size'):
        config.training.batch_size = args.batch_size
    if hasattr(args, 'epochs'):
        config.training.num_epochs = args.epochs
    if hasattr(args, 'lr'):
        config.training.learning_rate = args.lr
    if hasattr(args, 'device'):
        config.experiment.device = args.device
    if hasattr(args, 'experiment_name'):
        config.experiment.experiment_name = args.experiment_name
    
    return config


# Predefined configurations for different experiments
def get_quick_test_config() -> Config:
    """Get configuration for quick testing."""
    config = create_default_config()
    config.training.num_epochs = 2
    config.training.batch_size = 128
    config.data.num_workers = 2
    config.experiment.experiment_name = "quick_test"
    return config


def get_high_performance_config() -> Config:
    """Get configuration for high performance training."""
    config = create_default_config()
    config.training.num_epochs = 50
    config.training.batch_size = 128
    config.training.learning_rate = 0.0005
    config.training.weight_decay = 1e-3
    config.model.dropout_rate = 0.3
    config.data.num_workers = 8
    config.experiment.experiment_name = "high_performance"
    return config


def get_research_config() -> Config:
    """Get configuration for research experiments."""
    config = create_default_config()
    config.training.num_epochs = 100
    config.training.batch_size = 64
    config.training.learning_rate = 0.001
    config.training.scheduler_step_size = 10
    config.training.early_stopping_patience = 10
    config.logging.save_checkpoints = True
    config.logging.checkpoint_frequency = 2
    config.experiment.experiment_name = "research"
    return config
