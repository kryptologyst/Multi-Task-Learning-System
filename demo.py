#!/usr/bin/env python3
"""
Project 152: Multi-task learning system - Modern Implementation

This is a modernized version of the original multi-task learning system.
It demonstrates the same concepts but with improved architecture, better
code organization, and modern PyTorch practices.

Original Description:
Multi-Task Learning (MTL) is a technique where a model learns to perform 
multiple tasks simultaneously by sharing representations. It improves 
generalization and reduces training cost by jointly optimizing for related 
objectives. In this project, we implement an MTL system that performs 
digit classification and even/odd prediction on the MNIST dataset using 
a shared CNN encoder.

Modern Features:
- Modular architecture with proper separation of concerns
- Type hints and comprehensive documentation
- Configuration management system
- Real-time training monitoring
- Web interface for interactive use
- Comprehensive testing suite
- Experiment tracking and comparison
"""

import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.models.multi_task_cnn import MultiTaskCNN
from src.data.multi_task_dataset import create_data_loaders
from src.training.trainer import MultiTaskTrainer
from src.config.config import get_quick_test_config
from src.database.mock_database import ExperimentManager
from src.visualization.visualizer import TrainingVisualizer
import torch
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def main():
    """Main demo function."""
    print("🧠 Multi-Task Learning System - Modern Implementation")
    print("=" * 60)
    
    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    
    # Load configuration
    config = get_quick_test_config()
    logger.info("Configuration loaded")
    
    # Create model
    logger.info("Creating model...")
    model = MultiTaskCNN(
        input_channels=config.model.input_channels,
        shared_channels=config.model.shared_channels,
        kernel_size=config.model.kernel_size,
        pool_size=config.model.pool_size,
        dropout_rate=config.model.dropout_rate,
        num_classes=config.model.num_classes,
        num_binary_classes=config.model.num_binary_classes
    ).to(device)
    
    logger.info(f"Model created with {sum(p.numel() for p in model.parameters() if p.requires_grad)} parameters")
    
    # Load data
    logger.info("Loading data...")
    train_loader, test_loader = create_data_loaders(
        batch_size=config.training.batch_size,
        num_workers=config.data.num_workers,
        pin_memory=config.data.pin_memory,
        root=config.data.root_dir
    )
    
    logger.info(f"Data loaded: {len(train_loader)} train batches, {len(test_loader)} test batches")
    
    # Create trainer
    logger.info("Initializing trainer...")
    trainer = MultiTaskTrainer(model, config, device)
    
    # Start experiment tracking
    experiment_manager = ExperimentManager()
    experiment_id = experiment_manager.start_experiment(
        config.experiment.experiment_name,
        "Demo Training",
        config.to_dict()
    )
    
    run_id = experiment_manager.start_run(
        "demo_run",
        config.to_dict()
    )
    
    # Training loop
    logger.info("Starting training...")
    training_history = trainer.train(train_loader, test_loader)
    
    # Evaluation
    logger.info("Evaluating on test set...")
    test_metrics = trainer.evaluate(test_loader)
    
    # Complete experiment
    experiment_manager.complete_run(
        test_metrics['total_loss'],
        test_metrics['overall_accuracy']
    )
    
    # Print results
    print("\n🎯 Training Results:")
    print(f"  Digit Classification Accuracy: {test_metrics['digit_accuracy']:.2%}")
    print(f"  Even/Odd Accuracy: {test_metrics['binary_accuracy']:.2%}")
    print(f"  Overall Accuracy: {test_metrics['overall_accuracy']:.2%}")
    print(f"  Final Loss: {test_metrics['total_loss']:.4f}")
    
    # Create visualizations
    logger.info("Creating visualizations...")
    visualizer = TrainingVisualizer("./visualizations")
    visualizer.plot_training_history(training_history, "demo_training_history.png")
    
    print("\n✅ Demo completed successfully!")
    print("📊 Check the 'visualizations' folder for training plots")
    print("💾 Model checkpoints saved in 'checkpoints' folder")
    print("📈 Experiment data saved in 'data/experiments.db'")
    
    print("\n🚀 To explore more features:")
    print("  - Run 'python main.py --mode web' for the web interface")
    print("  - Run 'python main.py --mode train --epochs 20' for longer training")
    print("  - Check the README.md for comprehensive documentation")


if __name__ == "__main__":
    main()
