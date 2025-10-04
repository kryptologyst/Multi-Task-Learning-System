"""
Main Application Entry Point for Multi-Task Learning System

This module provides the main entry point for the application with both
CLI and web interface options.
"""

import argparse
import logging
import sys
from pathlib import Path
import torch
import numpy as np
import pandas as pd
from typing import Optional, Dict, Any

# Add src to path for imports
sys.path.append(str(Path(__file__).parent / "src"))

from src.models.multi_task_cnn import MultiTaskCNN
from src.data.multi_task_dataset import create_data_loaders, get_data_info
from src.training.trainer import MultiTaskTrainer
from src.config.config import Config, create_default_config, get_quick_test_config
from src.database.mock_database import ExperimentManager
from src.visualization.visualizer import TrainingVisualizer
from src.ui.web_ui import MultiTaskWebUI


def setup_logging(log_level: str = "INFO", log_file: Optional[str] = None):
    """Setup logging configuration."""
    level = getattr(logging, log_level.upper())
    
    handlers = [logging.StreamHandler()]
    if log_file:
        handlers.append(logging.FileHandler(log_file))
    
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=handlers
    )


def train_model(config: Config, device: torch.device) -> Dict[str, Any]:
    """
    Train the multi-task model.
    
    Args:
        config: Configuration object
        device: Device to run training on
        
    Returns:
        Training results dictionary
    """
    logger = logging.getLogger(__name__)
    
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
    
    # Create data loaders
    logger.info("Loading data...")
    train_loader, test_loader = create_data_loaders(
        batch_size=config.training.batch_size,
        num_workers=config.data.num_workers,
        pin_memory=config.data.pin_memory,
        root=config.data.root_dir
    )
    
    # Create trainer
    logger.info("Initializing trainer...")
    trainer = MultiTaskTrainer(model, config, device)
    
    # Start experiment tracking
    experiment_manager = ExperimentManager()
    experiment_id = experiment_manager.start_experiment(
        config.experiment.experiment_name,
        "CLI Training",
        config.to_dict()
    )
    
    run_id = experiment_manager.start_run(
        f"run_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}",
        config.to_dict()
    )
    
    # Train model
    logger.info("Starting training...")
    training_history = trainer.train(train_loader, test_loader)
    
    # Evaluate on test set
    logger.info("Evaluating on test set...")
    test_metrics = trainer.evaluate(test_loader)
    
    # Complete experiment
    experiment_manager.complete_run(
        test_metrics['total_loss'],
        test_metrics['overall_accuracy']
    )
    
    # Save final model
    trainer.save_checkpoint('final_model.pth')
    
    logger.info("Training completed successfully!")
    
    return {
        'training_history': training_history,
        'test_metrics': test_metrics,
        'model_info': model.get_model_info()
    }


def run_web_ui():
    """Run the web UI."""
    ui = MultiTaskWebUI()
    ui.run()


def run_quick_test():
    """Run a quick test with minimal configuration."""
    logger = logging.getLogger(__name__)
    
    logger.info("Running quick test...")
    
    # Use quick test configuration
    config = get_quick_test_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    logger.info(f"Using device: {device}")
    
    # Train model
    results = train_model(config, device)
    
    # Print results
    logger.info("Quick test results:")
    logger.info(f"Final test accuracy: {results['test_metrics']['overall_accuracy']:.4f}")
    logger.info(f"Digit accuracy: {results['test_metrics']['digit_accuracy']:.4f}")
    logger.info(f"Binary accuracy: {results['test_metrics']['binary_accuracy']:.4f}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Multi-Task Learning System")
    
    # Mode selection
    parser.add_argument(
        '--mode',
        choices=['train', 'web', 'test', 'quick'],
        default='web',
        help='Run mode: train (CLI training), web (web UI), test (testing), quick (quick test)'
    )
    
    # Configuration options
    parser.add_argument('--config', type=str, help='Path to configuration file')
    parser.add_argument('--experiment-name', type=str, default='multi_task_cnn',
                       help='Name of the experiment')
    parser.add_argument('--device', type=str, default='auto',
                       choices=['auto', 'cpu', 'cuda', 'mps'],
                       help='Device to use for training')
    
    # Training options
    parser.add_argument('--epochs', type=int, help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, help='Batch size')
    parser.add_argument('--lr', type=float, help='Learning rate')
    
    # Logging options
    parser.add_argument('--log-level', type=str, default='INFO',
                       choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                       help='Logging level')
    parser.add_argument('--log-file', type=str, help='Log file path')
    
    # Other options
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--save-dir', type=str, default='./outputs',
                       help='Directory to save outputs')
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(args.log_level, args.log_file)
    logger = logging.getLogger(__name__)
    
    # Set random seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # Determine device
    if args.device == 'auto':
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    
    logger.info(f"Using device: {device}")
    
    # Create output directory
    output_dir = Path(args.save_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        if args.mode == 'web':
            logger.info("Starting web UI...")
            run_web_ui()
            
        elif args.mode == 'train':
            logger.info("Starting CLI training...")
            
            # Load or create configuration
            if args.config:
                config = Config.from_yaml(args.config)
            else:
                config = create_default_config()
            
            # Update configuration with command line arguments
            if args.epochs:
                config.training.num_epochs = args.epochs
            if args.batch_size:
                config.training.batch_size = args.batch_size
            if args.lr:
                config.training.learning_rate = args.lr
            if args.experiment_name:
                config.experiment.experiment_name = args.experiment_name
            
            # Train model
            results = train_model(config, device)
            
            # Save results
            import json
            with open(output_dir / 'training_results.json', 'w') as f:
                json.dump(results, f, indent=2, default=str)
            
            logger.info(f"Results saved to {output_dir / 'training_results.json'}")
            
        elif args.mode == 'test':
            logger.info("Running tests...")
            # TODO: Implement testing mode
            logger.warning("Testing mode not yet implemented")
            
        elif args.mode == 'quick':
            logger.info("Running quick test...")
            run_quick_test()
            
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
