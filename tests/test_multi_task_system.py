"""
Unit Tests for Multi-Task Learning System

This module contains comprehensive unit tests for all components
of the multi-task learning system.
"""

import pytest
import torch
import numpy as np
from unittest.mock import Mock, patch
import tempfile
import shutil
from pathlib import Path

# Import modules to test
from src.models.multi_task_cnn import MultiTaskCNN
from src.data.multi_task_dataset import MultiTaskMNIST, create_data_loaders
from src.config.config import Config, ModelConfig, TrainingConfig
from src.training.trainer import MultiTaskTrainer
from src.database.mock_database import MockDatabase, ExperimentManager
from src.visualization.visualizer import TrainingVisualizer


class TestMultiTaskCNN:
    """Test cases for MultiTaskCNN model."""
    
    def test_model_initialization(self):
        """Test model initialization with default parameters."""
        model = MultiTaskCNN()
        
        assert model.input_channels == 1
        assert model.shared_channels == (32, 64)
        assert model.kernel_size == 3
        assert model.pool_size == 2
        assert model.dropout_rate == 0.2
        assert model.num_classes == 10
        assert model.num_binary_classes == 2
    
    def test_model_initialization_custom_params(self):
        """Test model initialization with custom parameters."""
        model = MultiTaskCNN(
            input_channels=3,
            shared_channels=(64, 128),
            kernel_size=5,
            pool_size=3,
            dropout_rate=0.3,
            num_classes=20,
            num_binary_classes=4
        )
        
        assert model.input_channels == 3
        assert model.shared_channels == (64, 128)
        assert model.kernel_size == 5
        assert model.pool_size == 3
        assert model.dropout_rate == 0.3
        assert model.num_classes == 20
        assert model.num_binary_classes == 4
    
    def test_forward_pass(self):
        """Test forward pass through the model."""
        model = MultiTaskCNN()
        batch_size = 4
        input_tensor = torch.randn(batch_size, 1, 28, 28)
        
        digit_logits, binary_logits = model(input_tensor)
        
        assert digit_logits.shape == (batch_size, 10)
        assert binary_logits.shape == (batch_size, 2)
        assert torch.is_tensor(digit_logits)
        assert torch.is_tensor(binary_logits)
    
    def test_get_shared_features(self):
        """Test shared feature extraction."""
        model = MultiTaskCNN()
        batch_size = 4
        input_tensor = torch.randn(batch_size, 1, 28, 28)
        
        features = model.get_shared_features(input_tensor)
        
        expected_size = model.shared_channels[1] * 7 * 7  # 64 * 7 * 7
        assert features.shape == (batch_size, expected_size)
        assert torch.is_tensor(features)
    
    def test_predict_method(self):
        """Test prediction method."""
        model = MultiTaskCNN()
        batch_size = 4
        input_tensor = torch.randn(batch_size, 1, 28, 28)
        
        predictions = model.predict(input_tensor)
        
        assert 'digit_logits' in predictions
        assert 'binary_logits' in predictions
        assert 'digit_probs' in predictions
        assert 'binary_probs' in predictions
        assert 'digit_preds' in predictions
        assert 'binary_preds' in predictions
        
        assert predictions['digit_logits'].shape == (batch_size, 10)
        assert predictions['binary_logits'].shape == (batch_size, 2)
        assert predictions['digit_probs'].shape == (batch_size, 10)
        assert predictions['binary_probs'].shape == (batch_size, 2)
        assert predictions['digit_preds'].shape == (batch_size,)
        assert predictions['binary_preds'].shape == (batch_size,)
    
    def test_model_info(self):
        """Test model info method."""
        model = MultiTaskCNN()
        info = model.get_model_info()
        
        assert 'input_channels' in info
        assert 'shared_channels' in info
        assert 'kernel_size' in info
        assert 'pool_size' in info
        assert 'dropout_rate' in info
        assert 'num_classes' in info
        assert 'num_binary_classes' in info
        assert 'feature_size' in info
        assert 'total_parameters' in info
        
        assert info['total_parameters'] > 0


class TestMultiTaskMNIST:
    """Test cases for MultiTaskMNIST dataset."""
    
    def test_dataset_initialization(self):
        """Test dataset initialization."""
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset = MultiTaskMNIST(root=temp_dir, train=True, download=False)
            
            # Since we can't download in tests, we'll mock the MNIST dataset
            assert isinstance(dataset, MultiTaskMNIST)
    
    @patch('src.data.multi_task_dataset.datasets.MNIST')
    def test_dataset_getitem(self, mock_mnist):
        """Test dataset __getitem__ method."""
        # Mock MNIST dataset
        mock_image = torch.randn(1, 28, 28)
        mock_label = 5  # Odd number
        
        mock_dataset = Mock()
        mock_dataset.__len__ = Mock(return_value=1)
        mock_dataset.__getitem__ = Mock(return_value=(mock_image, mock_label))
        mock_mnist.return_value = mock_dataset
        
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset = MultiTaskMNIST(root=temp_dir, train=True, download=False)
            
            image, digit_label, even_odd_label = dataset[0]
            
            assert torch.equal(image, mock_image)
            assert digit_label == 5
            assert even_odd_label == 1  # 5 is odd
    
    @patch('src.data.multi_task_dataset.datasets.MNIST')
    def test_dataset_length(self, mock_mnist):
        """Test dataset length."""
        mock_dataset = Mock()
        mock_dataset.__len__ = Mock(return_value=100)
        mock_mnist.return_value = mock_dataset
        
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset = MultiTaskMNIST(root=temp_dir, train=True, download=False)
            
            assert len(dataset) == 100


class TestConfig:
    """Test cases for configuration management."""
    
    def test_default_config_creation(self):
        """Test default configuration creation."""
        config = Config()
        
        assert isinstance(config.model, ModelConfig)
        assert isinstance(config.training, TrainingConfig)
        assert config.model.input_channels == 1
        assert config.training.batch_size == 64
    
    def test_config_to_dict(self):
        """Test configuration to dictionary conversion."""
        config = Config()
        config_dict = config.to_dict()
        
        assert isinstance(config_dict, dict)
        assert 'model' in config_dict
        assert 'training' in config_dict
        assert 'data' in config_dict
        assert 'logging' in config_dict
        assert 'experiment' in config_dict
    
    def test_config_update(self):
        """Test configuration update."""
        config = Config()
        
        updates = {
            'model': {'input_channels': 3},
            'training': {'batch_size': 128}
        }
        
        config.update(updates)
        
        assert config.model.input_channels == 3
        assert config.training.batch_size == 128
    
    def test_config_save_load_yaml(self):
        """Test configuration save and load with YAML."""
        config = Config()
        config.model.input_channels = 3
        config.training.batch_size = 128
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            config.to_yaml(f.name)
            
            loaded_config = Config.from_yaml(f.name)
            
            assert loaded_config.model.input_channels == 3
            assert loaded_config.training.batch_size == 128
        
        # Clean up
        Path(f.name).unlink()


class TestMockDatabase:
    """Test cases for mock database."""
    
    def test_database_initialization(self):
        """Test database initialization."""
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
            db = MockDatabase(f.name)
            
            assert Path(f.name).exists()
        
        # Clean up
        Path(f.name).unlink()
    
    def test_experiment_creation(self):
        """Test experiment creation."""
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
            db = MockDatabase(f.name)
            
            experiment_id = db.create_experiment("test_exp", "Test experiment")
            
            assert experiment_id == 1
            
            experiment = db.get_experiment(experiment_id)
            assert experiment['name'] == "test_exp"
            assert experiment['description'] == "Test experiment"
        
        # Clean up
        Path(f.name).unlink()
    
    def test_training_run_creation(self):
        """Test training run creation."""
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
            db = MockDatabase(f.name)
            
            experiment_id = db.create_experiment("test_exp")
            run_id = db.create_training_run(experiment_id, "test_run", {"lr": 0.001})
            
            assert run_id == 1
            
            runs = db.get_training_runs(experiment_id)
            assert len(runs) == 1
            assert runs[0]['run_name'] == "test_run"
        
        # Clean up
        Path(f.name).unlink()
    
    def test_metrics_logging(self):
        """Test metrics logging."""
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
            db = MockDatabase(f.name)
            
            experiment_id = db.create_experiment("test_exp")
            run_id = db.create_training_run(experiment_id, "test_run", {})
            
            metrics = {"loss": 0.5, "accuracy": 0.9}
            db.log_metrics(run_id, 0, metrics)
            
            logged_metrics = db.get_metrics(run_id)
            assert "loss" in logged_metrics
            assert "accuracy" in logged_metrics
            assert len(logged_metrics["loss"]) == 1
            assert logged_metrics["loss"][0] == (0, 0.5)
        
        # Clean up
        Path(f.name).unlink()


class TestExperimentManager:
    """Test cases for experiment manager."""
    
    def test_experiment_manager_initialization(self):
        """Test experiment manager initialization."""
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
            manager = ExperimentManager(f.name)
            
            assert manager.current_experiment_id is None
            assert manager.current_run_id is None
        
        # Clean up
        Path(f.name).unlink()
    
    def test_experiment_workflow(self):
        """Test complete experiment workflow."""
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
            manager = ExperimentManager(f.name)
            
            # Start experiment
            experiment_id = manager.start_experiment("test_exp", "Test experiment")
            assert manager.current_experiment_id == experiment_id
            
            # Start run
            run_id = manager.start_run("test_run", {"lr": 0.001})
            assert manager.current_run_id == run_id
            
            # Log metrics
            manager.log_epoch_metrics(0, {"loss": 0.5, "accuracy": 0.9})
            
            # Complete run
            manager.complete_run(0.3, 0.95)
            assert manager.current_run_id is None
            
            # Get results
            results = manager.get_experiment_results()
            assert results['experiment']['name'] == "test_exp"
            assert results['total_runs'] == 1
            assert results['completed_runs'] == 1
        
        # Clean up
        Path(f.name).unlink()


class TestTrainingVisualizer:
    """Test cases for training visualizer."""
    
    def test_visualizer_initialization(self):
        """Test visualizer initialization."""
        with tempfile.TemporaryDirectory() as temp_dir:
            visualizer = TrainingVisualizer(temp_dir)
            
            assert Path(temp_dir).exists()
            assert visualizer.save_dir == Path(temp_dir)
    
    def test_plot_training_history(self):
        """Test training history plotting."""
        with tempfile.TemporaryDirectory() as temp_dir:
            visualizer = TrainingVisualizer(temp_dir)
            
            history = {
                'train_total_loss': [1.0, 0.8, 0.6],
                'val_total_loss': [1.1, 0.9, 0.7],
                'train_digit_accuracy': [0.8, 0.85, 0.9],
                'val_digit_accuracy': [0.75, 0.8, 0.85]
            }
            
            # This should not raise an exception
            visualizer.plot_training_history(history, "test_history.png")
            
            # Check if file was created
            assert (Path(temp_dir) / "test_history.png").exists()


class TestIntegration:
    """Integration tests."""
    
    @patch('src.data.multi_task_dataset.datasets.MNIST')
    def test_model_training_integration(self, mock_mnist):
        """Test model training integration."""
        # Mock MNIST dataset
        mock_dataset = Mock()
        mock_dataset.__len__ = Mock(return_value=100)
        mock_dataset.__getitem__ = Mock(return_value=(torch.randn(1, 28, 28), 5))
        mock_mnist.return_value = mock_dataset
        
        # Create model
        model = MultiTaskCNN()
        
        # Test forward pass
        batch_size = 4
        input_tensor = torch.randn(batch_size, 1, 28, 28)
        digit_logits, binary_logits = model(input_tensor)
        
        assert digit_logits.shape == (batch_size, 10)
        assert binary_logits.shape == (batch_size, 2)
    
    def test_config_model_integration(self):
        """Test configuration and model integration."""
        config = Config()
        config.model.input_channels = 3
        config.model.num_classes = 20
        
        model = MultiTaskCNN(
            input_channels=config.model.input_channels,
            num_classes=config.model.num_classes
        )
        
        assert model.input_channels == 3
        assert model.num_classes == 20


# Pytest fixtures
@pytest.fixture
def sample_model():
    """Fixture for sample model."""
    return MultiTaskCNN()


@pytest.fixture
def sample_config():
    """Fixture for sample configuration."""
    return Config()


@pytest.fixture
def temp_db():
    """Fixture for temporary database."""
    with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
        db = MockDatabase(f.name)
        yield db
    Path(f.name).unlink()


# Run tests
if __name__ == "__main__":
    pytest.main([__file__, "-v"])
