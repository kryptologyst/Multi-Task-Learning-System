# Multi-Task Learning System

A modern, comprehensive multi-task learning system implemented in PyTorch that performs digit classification and even/odd prediction on the MNIST dataset using a shared CNN encoder.

## Features

- **Multi-Task Architecture**: Shared CNN encoder with task-specific heads for digit classification and even/odd prediction
- **Modern PyTorch Implementation**: Latest best practices with type hints, proper error handling, and modular design
- **Comprehensive Configuration**: YAML-based configuration system for easy hyperparameter tuning
- **Real-time Training Monitoring**: Live visualization of training progress with TensorBoard and Plotly
- **Web Interface**: Modern Streamlit-based UI for interactive model training and testing
- **Experiment Tracking**: SQLite-based database for experiment management and comparison
- **Model Checkpointing**: Automatic saving and loading of model states
- **Comprehensive Testing**: Full test suite with pytest
- **CLI Interface**: Command-line interface for automated training and testing

## Requirements

- Python 3.8+
- PyTorch 2.0+
- See `requirements.txt` for complete dependency list

## 🛠️ Installation

### Option 1: Using pip (Recommended)

```bash
# Clone the repository
git clone https://github.com/kryptologyst/Multi-Task-Learning-System.git
cd Multi-Task-Learning-System

# Install dependencies
pip install -r requirements.txt

# Install the package
pip install -e .
```

### Option 2: Using conda

```bash
# Create conda environment
conda create -n multi-task python=3.9
conda activate multi-task

# Install PyTorch
conda install pytorch torchvision -c pytorch

# Install other dependencies
pip install -r requirements.txt
```

## Quick Start

### Web Interface (Recommended for beginners)

```bash
# Start the web interface
python main.py --mode web

# Or use the direct command
streamlit run src/ui/web_ui.py
```

Then open your browser to `http://localhost:8501` and follow the guided interface.

### Command Line Interface

```bash
# Quick test with default settings
python main.py --mode quick

# Full training with custom parameters
python main.py --mode train --epochs 20 --batch-size 128 --lr 0.001

# Training with configuration file
python main.py --mode train --config configs/default.yaml
```

## 📁 Project Structure

```
multi-task-learning-system/
├── src/
│   ├── models/
│   │   └── multi_task_cnn.py      # Multi-task CNN model
│   ├── data/
│   │   └── multi_task_dataset.py  # Dataset and data loaders
│   ├── training/
│   │   └── trainer.py             # Training loop and evaluation
│   ├── config/
│   │   └── config.py             # Configuration management
│   ├── database/
│   │   └── mock_database.py      # Experiment tracking database
│   ├── visualization/
│   │   └── visualizer.py          # Visualization tools
│   └── ui/
│       └── web_ui.py              # Streamlit web interface
├── tests/
│   └── test_multi_task_system.py  # Unit tests
├── configs/
│   ├── default.yaml               # Default configuration
│   ├── quick_test.yaml            # Quick test configuration
│   └── high_performance.yaml      # High performance configuration
├── main.py                        # Main entry point
├── requirements.txt               # Python dependencies
├── setup.py                       # Package setup
└── README.md                      # This file
```

## 🔧 Configuration

The system uses YAML-based configuration files. Here's an example:

```yaml
model:
  input_channels: 1
  shared_channels: [32, 64]
  kernel_size: 3
  pool_size: 2
  dropout_rate: 0.2
  num_classes: 10
  num_binary_classes: 2

training:
  batch_size: 64
  num_epochs: 10
  learning_rate: 0.001
  weight_decay: 0.0001
  scheduler_gamma: 0.1
  scheduler_step_size: 5
  early_stopping_patience: 5
  gradient_clip_norm: 1.0
  task_weights:
    digit: 1.0
    binary: 1.0

data:
  root_dir: "./data"
  num_workers: 4
  pin_memory: true
  download: true
  normalize: true
  augmentation: false

logging:
  log_level: "INFO"
  log_file: "training.log"
  save_checkpoints: true
  checkpoint_dir: "./checkpoints"
  checkpoint_frequency: 5
  tensorboard_log_dir: "./runs"

experiment:
  experiment_name: "multi_task_cnn"
  run_name: null
  tags: []
  notes: ""
  seed: 42
  device: "auto"
```

## Model Architecture

The multi-task CNN consists of:

1. **Shared Encoder**: Two convolutional blocks with ReLU activation, batch normalization, max pooling, and dropout
2. **Task-Specific Heads**: 
   - Digit classifier: 10-class output for digit recognition
   - Binary classifier: 2-class output for even/odd prediction

```
Input (1, 28, 28)
    ↓
Conv2d(1→32) + ReLU + BatchNorm + MaxPool2d + Dropout
    ↓
Conv2d(32→64) + ReLU + BatchNorm + MaxPool2d + Dropout
    ↓
Flatten → Linear(64×7×7→128) + ReLU + Dropout
    ↓
    ├── Linear(128→10)  [Digit Classification]
    └── Linear(128→2)   [Binary Classification]
```

## Usage Examples

### Basic Training

```python
from src.models.multi_task_cnn import MultiTaskCNN
from src.training.trainer import MultiTaskTrainer
from src.config.config import Config
from src.data.multi_task_dataset import create_data_loaders

# Load configuration
config = Config()

# Create model
model = MultiTaskCNN().to(device)

# Load data
train_loader, test_loader = create_data_loaders(
    batch_size=config.training.batch_size
)

# Create trainer
trainer = MultiTaskTrainer(model, config, device)

# Train model
history = trainer.train(train_loader, test_loader)

# Evaluate
test_metrics = trainer.evaluate(test_loader)
print(f"Test Accuracy: {test_metrics['overall_accuracy']:.4f}")
```

### Custom Configuration

```python
from src.config.config import Config

# Create custom configuration
config = Config()
config.model.dropout_rate = 0.3
config.training.learning_rate = 0.0005
config.training.num_epochs = 50

# Save configuration
config.to_yaml("my_config.yaml")
```

### Experiment Tracking

```python
from src.database.mock_database import ExperimentManager

# Initialize experiment manager
manager = ExperimentManager()

# Start experiment
experiment_id = manager.start_experiment("my_experiment", "Testing new architecture")

# Start training run
run_id = manager.start_run("run_1", config.to_dict())

# Log metrics during training
manager.log_epoch_metrics(epoch, {"loss": 0.5, "accuracy": 0.9})

# Complete run
manager.complete_run(best_val_loss=0.3, final_test_accuracy=0.95)
```

## Testing

Run the test suite:

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html

# Run specific test file
pytest tests/test_multi_task_system.py -v
```

## Performance

Typical performance on MNIST test set:

- **Digit Classification Accuracy**: ~98.5%
- **Binary Classification Accuracy**: ~99.5%
- **Overall Accuracy**: ~99.0%
- **Training Time**: ~2-3 minutes on GPU, ~10-15 minutes on CPU

## Visualization

The system provides comprehensive visualization tools:

- **Training Progress**: Real-time loss and accuracy plots
- **Confusion Matrices**: For both digit and binary classification
- **Feature Maps**: Visualization of learned representations
- **Error Analysis**: Analysis of misclassified samples
- **Model Architecture**: Visual representation of the network

## Advanced Usage

### Custom Model Architecture

```python
from src.models.multi_task_cnn import MultiTaskCNN

# Create custom model
model = MultiTaskCNN(
    input_channels=1,
    shared_channels=(64, 128),  # Larger model
    kernel_size=5,               # Larger kernels
    dropout_rate=0.3,           # More regularization
    num_classes=10,
    num_binary_classes=2
)
```

### Hyperparameter Tuning

```python
# Grid search example
learning_rates = [0.001, 0.0005, 0.0001]
batch_sizes = [32, 64, 128]

for lr in learning_rates:
    for batch_size in batch_sizes:
        config = Config()
        config.training.learning_rate = lr
        config.training.batch_size = batch_size
        
        # Train and evaluate
        # ... training code ...
```

### Model Comparison

```python
# Compare different configurations
configs = {
    "baseline": Config(),
    "larger_model": Config(),
    "more_dropout": Config()
}

results = {}
for name, config in configs.items():
    # Train model with config
    # ... training code ...
    results[name] = test_metrics
```

## Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

### Development Setup

```bash
# Install development dependencies
pip install -r requirements.txt
pip install pytest black flake8 mypy

# Run code formatting
black src/ tests/

# Run linting
flake8 src/ tests/

# Run type checking
mypy src/
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- PyTorch team for the excellent deep learning framework
- MNIST dataset creators
- Streamlit team for the web interface framework
- The open-source community for various tools and libraries

## References

1. Caruana, R. (1997). Multitask learning. Machine learning, 28(1), 41-75.
2. Ruder, S. (2017). An overview of multi-task learning in deep neural networks. arXiv preprint arXiv:1706.05098.
3. LeCun, Y., et al. (1998). Gradient-based learning applied to document recognition. Proceedings of the IEEE, 86(11), 2278-2324.


# Multi-Task-Learning-System
