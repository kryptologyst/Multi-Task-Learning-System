"""
Web UI for Multi-Task Learning System

This module provides a modern web interface using Streamlit for:
- Model training and evaluation
- Real-time visualization
- Experiment management
- Interactive model testing
"""

import streamlit as st
import torch
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
from PIL import Image
import io
import base64
from typing import Dict, List, Any, Optional
import logging

# Import our modules
from ..models.multi_task_cnn import MultiTaskCNN
from ..data.multi_task_dataset import create_data_loaders, get_data_info
from ..training.trainer import MultiTaskTrainer
from ..config.config import Config, create_default_config, get_quick_test_config
from ..database.mock_database import ExperimentManager
from ..visualization.visualizer import TrainingVisualizer

logger = logging.getLogger(__name__)


class MultiTaskWebUI:
    """
    Streamlit web interface for multi-task learning system.
    """
    
    def __init__(self):
        """Initialize the web UI."""
        self.setup_page_config()
        self.initialize_session_state()
    
    def setup_page_config(self):
        """Setup Streamlit page configuration."""
        st.set_page_config(
            page_title="Multi-Task Learning System",
            page_icon="🧠",
            layout="wide",
            initial_sidebar_state="expanded"
        )
    
    def initialize_session_state(self):
        """Initialize session state variables."""
        if 'model' not in st.session_state:
            st.session_state.model = None
        if 'config' not in st.session_state:
            st.session_state.config = None
        if 'trainer' not in st.session_state:
            st.session_state.trainer = None
        if 'training_history' not in st.session_state:
            st.session_state.training_history = {}
        if 'experiment_manager' not in st.session_state:
            st.session_state.experiment_manager = ExperimentManager()
        if 'device' not in st.session_state:
            st.session_state.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    def run(self):
        """Run the main web application."""
        st.title("🧠 Multi-Task Learning System")
        st.markdown("Train and evaluate a CNN model for digit classification and even/odd prediction")
        
        # Sidebar navigation
        page = st.sidebar.selectbox(
            "Navigate",
            ["🏠 Home", "⚙️ Configuration", "🚀 Training", "📊 Visualization", 
             "🧪 Testing", "📈 Experiments", "ℹ️ About"]
        )
        
        if page == "🏠 Home":
            self.show_home_page()
        elif page == "⚙️ Configuration":
            self.show_configuration_page()
        elif page == "🚀 Training":
            self.show_training_page()
        elif page == "📊 Visualization":
            self.show_visualization_page()
        elif page == "🧪 Testing":
            self.show_testing_page()
        elif page == "📈 Experiments":
            self.show_experiments_page()
        elif page == "ℹ️ About":
            self.show_about_page()
    
    def show_home_page(self):
        """Display the home page."""
        st.header("Welcome to Multi-Task Learning System")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("🎯 What is Multi-Task Learning?")
            st.markdown("""
            Multi-Task Learning (MTL) is a machine learning paradigm where a model learns 
            to perform multiple related tasks simultaneously. In this system, we train a 
            single CNN to perform:
            
            - **Digit Classification**: Recognizing digits 0-9
            - **Even/Odd Classification**: Determining if a digit is even or odd
            
            The model shares a common encoder and has task-specific heads, allowing it to 
            learn representations that benefit both tasks.
            """)
        
        with col2:
            st.subheader("🚀 Quick Start")
            st.markdown("""
            1. **Configure**: Set up your model and training parameters
            2. **Train**: Run training with real-time monitoring
            3. **Visualize**: Analyze training progress and model performance
            4. **Test**: Try the model on custom images
            5. **Experiment**: Compare different configurations
            """)
            
            if st.button("Start with Default Configuration", type="primary"):
                st.session_state.config = create_default_config()
                st.success("Default configuration loaded!")
                st.rerun()
        
        # System status
        st.subheader("📊 System Status")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Device", str(st.session_state.device))
        
        with col2:
            model_status = "✅ Loaded" if st.session_state.model else "❌ Not Loaded"
            st.metric("Model Status", model_status)
        
        with col3:
            config_status = "✅ Configured" if st.session_state.config else "❌ Not Configured"
            st.metric("Configuration", config_status)
    
    def show_configuration_page(self):
        """Display the configuration page."""
        st.header("⚙️ Configuration")
        
        # Create tabs for different configuration sections
        tab1, tab2, tab3, tab4 = st.tabs(["Model", "Training", "Data", "Logging"])
        
        with tab1:
            st.subheader("Model Configuration")
            
            col1, col2 = st.columns(2)
            
            with col1:
                input_channels = st.number_input("Input Channels", min_value=1, max_value=3, value=1)
                shared_channels_1 = st.number_input("First Conv Channels", min_value=16, max_value=128, value=32)
                shared_channels_2 = st.number_input("Second Conv Channels", min_value=32, max_value=256, value=64)
                kernel_size = st.number_input("Kernel Size", min_value=3, max_value=7, value=3)
            
            with col2:
                pool_size = st.number_input("Pool Size", min_value=2, max_value=4, value=2)
                dropout_rate = st.slider("Dropout Rate", 0.0, 0.5, 0.2)
                num_classes = st.number_input("Number of Classes", min_value=2, max_value=20, value=10)
                num_binary_classes = st.number_input("Binary Classes", min_value=2, max_value=4, value=2)
        
        with tab2:
            st.subheader("Training Configuration")
            
            col1, col2 = st.columns(2)
            
            with col1:
                batch_size = st.selectbox("Batch Size", [32, 64, 128, 256], index=1)
                num_epochs = st.number_input("Number of Epochs", min_value=1, max_value=100, value=10)
                learning_rate = st.number_input("Learning Rate", 0.0001, 0.01, 0.001, format="%.4f")
                weight_decay = st.number_input("Weight Decay", 0.0, 0.01, 0.0001, format="%.4f")
            
            with col2:
                scheduler_gamma = st.number_input("Scheduler Gamma", 0.1, 0.9, 0.1, format="%.1f")
                scheduler_step_size = st.number_input("Scheduler Step Size", 1, 20, 5)
                early_stopping_patience = st.number_input("Early Stopping Patience", 1, 20, 5)
                gradient_clip_norm = st.number_input("Gradient Clip Norm", 0.0, 5.0, 1.0)
        
        with tab3:
            st.subheader("Data Configuration")
            
            col1, col2 = st.columns(2)
            
            with col1:
                root_dir = st.text_input("Data Root Directory", value="./data")
                num_workers = st.number_input("Number of Workers", min_value=0, max_value=8, value=4)
                pin_memory = st.checkbox("Pin Memory", value=True)
                download = st.checkbox("Download Dataset", value=True)
            
            with col2:
                normalize = st.checkbox("Normalize Images", value=True)
                augmentation = st.checkbox("Data Augmentation", value=False)
        
        with tab4:
            st.subheader("Logging Configuration")
            
            col1, col2 = st.columns(2)
            
            with col1:
                log_level = st.selectbox("Log Level", ["DEBUG", "INFO", "WARNING", "ERROR"])
                log_file = st.text_input("Log File", value="training.log")
                save_checkpoints = st.checkbox("Save Checkpoints", value=True)
                checkpoint_frequency = st.number_input("Checkpoint Frequency", min_value=1, max_value=10, value=5)
            
            with col2:
                tensorboard_log_dir = st.text_input("TensorBoard Log Dir", value="./runs")
                wandb_project = st.text_input("Weights & Biases Project", value="")
                experiment_name = st.text_input("Experiment Name", value="multi_task_cnn")
        
        # Save configuration
        if st.button("Save Configuration", type="primary"):
            # Create configuration object
            config = Config()
            
            # Update model config
            config.model.input_channels = input_channels
            config.model.shared_channels = (shared_channels_1, shared_channels_2)
            config.model.kernel_size = kernel_size
            config.model.pool_size = pool_size
            config.model.dropout_rate = dropout_rate
            config.model.num_classes = num_classes
            config.model.num_binary_classes = num_binary_classes
            
            # Update training config
            config.training.batch_size = batch_size
            config.training.num_epochs = num_epochs
            config.training.learning_rate = learning_rate
            config.training.weight_decay = weight_decay
            config.training.scheduler_gamma = scheduler_gamma
            config.training.scheduler_step_size = scheduler_step_size
            config.training.early_stopping_patience = early_stopping_patience
            config.training.gradient_clip_norm = gradient_clip_norm
            
            # Update data config
            config.data.root_dir = root_dir
            config.data.num_workers = num_workers
            config.data.pin_memory = pin_memory
            config.data.download = download
            config.data.normalize = normalize
            config.data.augmentation = augmentation
            
            # Update logging config
            config.logging.log_level = log_level
            config.logging.log_file = log_file
            config.logging.save_checkpoints = save_checkpoints
            config.logging.checkpoint_frequency = checkpoint_frequency
            config.logging.tensorboard_log_dir = tensorboard_log_dir
            config.logging.wandb_project = wandb_project
            config.experiment.experiment_name = experiment_name
            
            st.session_state.config = config
            st.success("Configuration saved successfully!")
    
    def show_training_page(self):
        """Display the training page."""
        st.header("🚀 Training")
        
        if st.session_state.config is None:
            st.warning("Please configure the model first in the Configuration page.")
            return
        
        # Training controls
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if st.button("Initialize Model", type="primary"):
                with st.spinner("Initializing model..."):
                    st.session_state.model = MultiTaskCNN(
                        input_channels=st.session_state.config.model.input_channels,
                        shared_channels=st.session_state.config.model.shared_channels,
                        kernel_size=st.session_state.config.model.kernel_size,
                        pool_size=st.session_state.config.model.pool_size,
                        dropout_rate=st.session_state.config.model.dropout_rate,
                        num_classes=st.session_state.config.model.num_classes,
                        num_binary_classes=st.session_state.config.model.num_binary_classes
                    ).to(st.session_state.device)
                    
                    st.session_state.trainer = MultiTaskTrainer(
                        st.session_state.model,
                        st.session_state.config,
                        st.session_state.device
                    )
                    
                    st.success("Model initialized successfully!")
        
        with col2:
            if st.button("Load Data", type="secondary"):
                with st.spinner("Loading data..."):
                    train_loader, test_loader = create_data_loaders(
                        batch_size=st.session_state.config.training.batch_size,
                        num_workers=st.session_state.config.data.num_workers,
                        pin_memory=st.session_state.config.data.pin_memory,
                        root=st.session_state.config.data.root_dir
                    )
                    
                    st.session_state.train_loader = train_loader
                    st.session_state.test_loader = test_loader
                    
                    # Get data info
                    data_info = get_data_info(train_loader, test_loader)
                    st.session_state.data_info = data_info
                    
                    st.success("Data loaded successfully!")
        
        with col3:
            if st.button("Start Training", type="primary"):
                if st.session_state.model is None:
                    st.error("Please initialize the model first.")
                elif 'train_loader' not in st.session_state:
                    st.error("Please load the data first.")
                else:
                    with st.spinner("Training in progress..."):
                        # Start experiment
                        experiment_id = st.session_state.experiment_manager.start_experiment(
                            st.session_state.config.experiment.experiment_name,
                            "Web UI Training",
                            st.session_state.config.to_dict()
                        )
                        
                        run_id = st.session_state.experiment_manager.start_run(
                            f"run_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}",
                            st.session_state.config.to_dict()
                        )
                        
                        # Training loop with progress bar
                        progress_bar = st.progress(0)
                        status_text = st.empty()
                        
                        for epoch in range(st.session_state.config.training.num_epochs):
                            # Train epoch
                            train_metrics = st.session_state.trainer.train_epoch(st.session_state.train_loader)
                            
                            # Validate
                            val_metrics = st.session_state.trainer.validate(st.session_state.test_loader)
                            
                            # Log metrics
                            st.session_state.experiment_manager.log_epoch_metrics(epoch, train_metrics)
                            st.session_state.experiment_manager.log_epoch_metrics(epoch, val_metrics)
                            
                            # Update progress
                            progress = (epoch + 1) / st.session_state.config.training.num_epochs
                            progress_bar.progress(progress)
                            
                            status_text.text(f"Epoch {epoch + 1}/{st.session_state.config.training.num_epochs} - "
                                            f"Train Loss: {train_metrics['total_loss']:.4f}, "
                                            f"Val Loss: {val_metrics['total_loss']:.4f}")
                            
                            # Store history
                            for key, value in train_metrics.items():
                                if f'train_{key}' not in st.session_state.training_history:
                                    st.session_state.training_history[f'train_{key}'] = []
                                st.session_state.training_history[f'train_{key}'].append(value)
                            
                            for key, value in val_metrics.items():
                                if f'val_{key}' not in st.session_state.training_history:
                                    st.session_state.training_history[f'val_{key}'] = []
                                st.session_state.training_history[f'val_{key}'].append(value)
                        
                        # Complete run
                        st.session_state.experiment_manager.complete_run(
                            val_metrics['total_loss'],
                            val_metrics['overall_accuracy']
                        )
                        
                        st.success("Training completed successfully!")
        
        # Display training progress
        if st.session_state.training_history:
            st.subheader("📈 Training Progress")
            
            # Create real-time plots
            fig = make_subplots(
                rows=2, cols=2,
                subplot_titles=('Loss', 'Digit Accuracy', 'Binary Accuracy', 'Overall Accuracy')
            )
            
            epochs = list(range(len(st.session_state.training_history.get('train_total_loss', []))))
            
            if 'train_total_loss' in st.session_state.training_history:
                fig.add_trace(go.Scatter(x=epochs, y=st.session_state.training_history['train_total_loss'], 
                                      name='Train Loss'), row=1, col=1)
            if 'val_total_loss' in st.session_state.training_history:
                fig.add_trace(go.Scatter(x=epochs, y=st.session_state.training_history['val_total_loss'], 
                                      name='Val Loss'), row=1, col=1)
            
            if 'train_digit_accuracy' in st.session_state.training_history:
                fig.add_trace(go.Scatter(x=epochs, y=st.session_state.training_history['train_digit_accuracy'], 
                                      name='Train Digit Acc'), row=1, col=2)
            if 'val_digit_accuracy' in st.session_state.training_history:
                fig.add_trace(go.Scatter(x=epochs, y=st.session_state.training_history['val_digit_accuracy'], 
                                      name='Val Digit Acc'), row=1, col=2)
            
            if 'train_binary_accuracy' in st.session_state.training_history:
                fig.add_trace(go.Scatter(x=epochs, y=st.session_state.training_history['train_binary_accuracy'], 
                                      name='Train Binary Acc'), row=2, col=1)
            if 'val_binary_accuracy' in st.session_state.training_history:
                fig.add_trace(go.Scatter(x=epochs, y=st.session_state.training_history['val_binary_accuracy'], 
                                      name='Val Binary Acc'), row=2, col=1)
            
            if 'train_overall_accuracy' in st.session_state.training_history:
                fig.add_trace(go.Scatter(x=epochs, y=st.session_state.training_history['train_overall_accuracy'], 
                                      name='Train Overall Acc'), row=2, col=2)
            if 'val_overall_accuracy' in st.session_state.training_history:
                fig.add_trace(go.Scatter(x=epochs, y=st.session_state.training_history['val_overall_accuracy'], 
                                      name='Val Overall Acc'), row=2, col=2)
            
            fig.update_layout(height=600, showlegend=True)
            st.plotly_chart(fig, use_container_width=True)
    
    def show_visualization_page(self):
        """Display the visualization page."""
        st.header("📊 Visualization")
        
        if st.session_state.model is None:
            st.warning("Please train a model first.")
            return
        
        # Visualization options
        viz_option = st.selectbox(
            "Select Visualization",
            ["Model Architecture", "Training History", "Confusion Matrix", 
             "Feature Maps", "Error Analysis"]
        )
        
        if viz_option == "Model Architecture":
            self.show_model_architecture()
        elif viz_option == "Training History":
            self.show_training_history()
        elif viz_option == "Confusion Matrix":
            self.show_confusion_matrix()
        elif viz_option == "Feature Maps":
            self.show_feature_maps()
        elif viz_option == "Error Analysis":
            self.show_error_analysis()
    
    def show_model_architecture(self):
        """Display model architecture."""
        st.subheader("Model Architecture")
        
        # Model info
        model_info = st.session_state.model.get_model_info()
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.json(model_info)
        
        with col2:
            # Create a simple architecture diagram
            fig, ax = plt.subplots(figsize=(10, 8))
            
            # Draw architecture
            ax.text(0.5, 0.9, "Input Image\n(1, 28, 28)", ha='center', va='center', 
                   bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue"))
            
            ax.text(0.5, 0.7, f"Conv2d + ReLU + MaxPool\n({model_info['shared_channels'][0]} channels)", 
                   ha='center', va='center', 
                   bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgreen"))
            
            ax.text(0.5, 0.5, f"Conv2d + ReLU + MaxPool\n({model_info['shared_channels'][1]} channels)", 
                   ha='center', va='center', 
                   bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgreen"))
            
            ax.text(0.2, 0.3, f"Digit Classifier\n({model_info['num_classes']} classes)", 
                   ha='center', va='center', 
                   bbox=dict(boxstyle="round,pad=0.3", facecolor="lightcoral"))
            
            ax.text(0.8, 0.3, f"Binary Classifier\n({model_info['num_binary_classes']} classes)", 
                   ha='center', va='center', 
                   bbox=dict(boxstyle="round,pad=0.3", facecolor="lightcoral"))
            
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.axis('off')
            ax.set_title("Multi-Task CNN Architecture")
            
            st.pyplot(fig)
    
    def show_training_history(self):
        """Display training history plots."""
        st.subheader("Training History")
        
        if not st.session_state.training_history:
            st.warning("No training history available. Please train a model first.")
            return
        
        # Create comprehensive training plots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Loss Over Time', 'Digit Accuracy', 'Binary Accuracy', 'Overall Accuracy')
        )
        
        epochs = list(range(len(st.session_state.training_history.get('train_total_loss', []))))
        
        # Loss plot
        if 'train_total_loss' in st.session_state.training_history:
            fig.add_trace(go.Scatter(x=epochs, y=st.session_state.training_history['train_total_loss'], 
                                    name='Train Loss', line=dict(color='blue')), row=1, col=1)
        if 'val_total_loss' in st.session_state.training_history:
            fig.add_trace(go.Scatter(x=epochs, y=st.session_state.training_history['val_total_loss'], 
                                    name='Val Loss', line=dict(color='red')), row=1, col=1)
        
        # Accuracy plots
        accuracy_metrics = [
            ('train_digit_accuracy', 'val_digit_accuracy', 'Digit Accuracy', 1, 2),
            ('train_binary_accuracy', 'val_binary_accuracy', 'Binary Accuracy', 2, 1),
            ('train_overall_accuracy', 'val_overall_accuracy', 'Overall Accuracy', 2, 2)
        ]
        
        for train_metric, val_metric, title, row, col in accuracy_metrics:
            if train_metric in st.session_state.training_history:
                fig.add_trace(go.Scatter(x=epochs, y=st.session_state.training_history[train_metric], 
                                        name=f'Train {title}', line=dict(color='green')), row=row, col=col)
            if val_metric in st.session_state.training_history:
                fig.add_trace(go.Scatter(x=epochs, y=st.session_state.training_history[val_metric], 
                                        name=f'Val {title}', line=dict(color='orange')), row=row, col=col)
        
        fig.update_layout(height=800, showlegend=True, title_text="Training Progress")
        st.plotly_chart(fig, use_container_width=True)
    
    def show_confusion_matrix(self):
        """Display confusion matrices."""
        st.subheader("Confusion Matrix")
        
        if 'test_loader' not in st.session_state:
            st.warning("Please load test data first.")
            return
        
        if st.button("Generate Confusion Matrix"):
            with st.spinner("Generating confusion matrix..."):
                # Get predictions
                st.session_state.model.eval()
                all_digit_preds = []
                all_digit_labels = []
                all_binary_preds = []
                all_binary_labels = []
                
                with torch.no_grad():
                    for images, digit_labels, binary_labels in st.session_state.test_loader:
                        images = images.to(st.session_state.device)
                        digit_logits, binary_logits = st.session_state.model(images)
                        
                        digit_preds = torch.argmax(digit_logits, dim=1)
                        binary_preds = torch.argmax(binary_logits, dim=1)
                        
                        all_digit_preds.extend(digit_preds.cpu().numpy())
                        all_digit_labels.extend(digit_labels.numpy())
                        all_binary_preds.extend(binary_preds.cpu().numpy())
                        all_binary_labels.extend(binary_labels.numpy())
                
                # Create confusion matrices
                from sklearn.metrics import confusion_matrix
                
                fig, axes = plt.subplots(1, 2, figsize=(15, 6))
                
                # Digit confusion matrix
                digit_cm = confusion_matrix(all_digit_labels, all_digit_preds)
                sns.heatmap(digit_cm, annot=True, fmt='d', cmap='Blues', ax=axes[0])
                axes[0].set_title('Digit Classification')
                axes[0].set_xlabel('Predicted')
                axes[0].set_ylabel('True')
                
                # Binary confusion matrix
                binary_cm = confusion_matrix(all_binary_labels, all_binary_preds)
                sns.heatmap(binary_cm, annot=True, fmt='d', cmap='Greens', ax=axes[1])
                axes[1].set_title('Binary Classification')
                axes[1].set_xlabel('Predicted')
                axes[1].set_ylabel('True')
                
                plt.tight_layout()
                st.pyplot(fig)
    
    def show_feature_maps(self):
        """Display feature maps."""
        st.subheader("Feature Maps Visualization")
        
        if 'test_loader' not in st.session_state:
            st.warning("Please load test data first.")
            return
        
        if st.button("Generate Feature Maps"):
            with st.spinner("Generating feature maps..."):
                # Get a batch of images
                images, _, _ = next(iter(st.session_state.test_loader))
                images = images[:4].to(st.session_state.device)  # Take first 4 images
                
                # Get feature maps
                st.session_state.model.eval()
                with torch.no_grad():
                    features = st.session_state.model.get_shared_features(images)
                    feature_maps = features.view(4, 64, 7, 7)  # Reshape to feature maps
                
                # Visualize feature maps
                fig, axes = plt.subplots(4, 8, figsize=(20, 10))
                
                for i in range(4):
                    # Original image
                    axes[i, 0].imshow(images[i].cpu().squeeze(), cmap='gray')
                    axes[i, 0].set_title('Original')
                    axes[i, 0].axis('off')
                    
                    # Feature maps
                    for j in range(7):
                        feature_map = feature_maps[i, j].cpu().numpy()
                        axes[i, j + 1].imshow(feature_map, cmap='viridis')
                        axes[i, j + 1].set_title(f'Feature {j}')
                        axes[i, j + 1].axis('off')
                
                plt.suptitle('Feature Maps Visualization', fontsize=16)
                plt.tight_layout()
                st.pyplot(fig)
    
    def show_error_analysis(self):
        """Display error analysis."""
        st.subheader("Error Analysis")
        
        if 'test_loader' not in st.session_state:
            st.warning("Please load test data first.")
            return
        
        if st.button("Analyze Errors"):
            with st.spinner("Analyzing errors..."):
                # Get predictions and find errors
                st.session_state.model.eval()
                all_images = []
                all_digit_preds = []
                all_digit_labels = []
                all_binary_preds = []
                all_binary_labels = []
                
                with torch.no_grad():
                    for images, digit_labels, binary_labels in st.session_state.test_loader:
                        images = images.to(st.session_state.device)
                        digit_logits, binary_logits = st.session_state.model(images)
                        
                        digit_preds = torch.argmax(digit_logits, dim=1)
                        binary_preds = torch.argmax(binary_logits, dim=1)
                        
                        all_images.extend(images.cpu())
                        all_digit_preds.extend(digit_preds.cpu().numpy())
                        all_digit_labels.extend(digit_labels.numpy())
                        all_binary_preds.extend(binary_preds.cpu().numpy())
                        all_binary_labels.extend(binary_labels.numpy())
                
                # Find errors
                digit_errors = np.array(all_digit_labels) != np.array(all_digit_preds)
                binary_errors = np.array(all_binary_labels) != np.array(all_binary_preds)
                
                # Display error statistics
                col1, col2 = st.columns(2)
                
                with col1:
                    st.metric("Digit Errors", f"{digit_errors.sum()}/{len(digit_errors)}")
                    st.metric("Digit Error Rate", f"{digit_errors.mean():.2%}")
                
                with col2:
                    st.metric("Binary Errors", f"{binary_errors.sum()}/{len(binary_errors)}")
                    st.metric("Binary Error Rate", f"{binary_errors.mean():.2%}")
                
                # Show some error examples
                error_indices = np.where(digit_errors)[0][:8]  # First 8 errors
                
                if len(error_indices) > 0:
                    st.subheader("Digit Classification Errors")
                    
                    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
                    axes = axes.ravel()
                    
                    for i, idx in enumerate(error_indices):
                        axes[i].imshow(all_images[idx].squeeze(), cmap='gray')
                        axes[i].set_title(f'True: {all_digit_labels[idx]}, Pred: {all_digit_preds[idx]}')
                        axes[i].axis('off')
                    
                    plt.tight_layout()
                    st.pyplot(fig)
    
    def show_testing_page(self):
        """Display the testing page."""
        st.header("🧪 Model Testing")
        
        if st.session_state.model is None:
            st.warning("Please train a model first.")
            return
        
        # Test options
        test_option = st.selectbox(
            "Test Option",
            ["Upload Image", "Random Sample", "Batch Test"]
        )
        
        if test_option == "Upload Image":
            self.test_uploaded_image()
        elif test_option == "Random Sample":
            self.test_random_sample()
        elif test_option == "Batch Test":
            self.test_batch()
    
    def test_uploaded_image(self):
        """Test with uploaded image."""
        st.subheader("Upload Image for Testing")
        
        uploaded_file = st.file_uploader("Choose an image file", type=['png', 'jpg', 'jpeg'])
        
        if uploaded_file is not None:
            # Load and preprocess image
            image = Image.open(uploaded_file).convert('L')  # Convert to grayscale
            
            # Resize to 28x28
            image = image.resize((28, 28))
            
            # Convert to tensor
            image_tensor = torch.tensor(np.array(image), dtype=torch.float32) / 255.0
            image_tensor = image_tensor.unsqueeze(0).unsqueeze(0)  # Add batch and channel dimensions
            
            # Display image
            col1, col2 = st.columns(2)
            
            with col1:
                st.image(image, caption="Uploaded Image", width=200)
            
            with col2:
                if st.button("Predict"):
                    with st.spinner("Making prediction..."):
                        # Make prediction
                        st.session_state.model.eval()
                        with torch.no_grad():
                            image_tensor = image_tensor.to(st.session_state.device)
                            predictions = st.session_state.model.predict(image_tensor)
                        
                        # Display results
                        digit_pred = predictions['digit_preds'][0].item()
                        binary_pred = predictions['binary_preds'][0].item()
                        digit_conf = predictions['digit_probs'][0].max().item()
                        binary_conf = predictions['binary_probs'][0].max().item()
                        
                        st.success(f"**Digit Prediction:** {digit_pred}")
                        st.success(f"**Even/Odd Prediction:** {'Even' if binary_pred == 0 else 'Odd'}")
                        st.info(f"**Digit Confidence:** {digit_conf:.2%}")
                        st.info(f"**Binary Confidence:** {binary_conf:.2%}")
    
    def test_random_sample(self):
        """Test with random sample from test set."""
        st.subheader("Test Random Sample")
        
        if 'test_loader' not in st.session_state:
            st.warning("Please load test data first.")
            return
        
        if st.button("Get Random Sample"):
            # Get random sample
            images, digit_labels, binary_labels = next(iter(st.session_state.test_loader))
            idx = np.random.randint(0, len(images))
            
            image = images[idx]
            true_digit = digit_labels[idx].item()
            true_binary = binary_labels[idx].item()
            
            # Make prediction
            st.session_state.model.eval()
            with torch.no_grad():
                image_tensor = image.unsqueeze(0).to(st.session_state.device)
                predictions = st.session_state.model.predict(image_tensor)
            
            digit_pred = predictions['digit_preds'][0].item()
            binary_pred = predictions['binary_preds'][0].item()
            digit_conf = predictions['digit_probs'][0].max().item()
            binary_conf = predictions['binary_probs'][0].max().item()
            
            # Display results
            col1, col2 = st.columns(2)
            
            with col1:
                st.image(image.squeeze().numpy(), caption="Test Image", width=200)
            
            with col2:
                st.write("**Ground Truth:**")
                st.write(f"- Digit: {true_digit}")
                st.write(f"- Even/Odd: {'Even' if true_binary == 0 else 'Odd'}")
                
                st.write("**Prediction:**")
                st.write(f"- Digit: {digit_pred}")
                st.write(f"- Even/Odd: {'Even' if binary_pred == 0 else 'Odd'}")
                
                st.write("**Confidence:**")
                st.write(f"- Digit: {digit_conf:.2%}")
                st.write(f"- Binary: {binary_conf:.2%}")
                
                # Check if correct
                digit_correct = digit_pred == true_digit
                binary_correct = binary_pred == true_binary
                
                if digit_correct and binary_correct:
                    st.success("✅ Both predictions are correct!")
                elif digit_correct:
                    st.warning("⚠️ Digit correct, Binary incorrect")
                elif binary_correct:
                    st.warning("⚠️ Binary correct, Digit incorrect")
                else:
                    st.error("❌ Both predictions are incorrect")
    
    def test_batch(self):
        """Test on a batch of samples."""
        st.subheader("Batch Testing")
        
        if 'test_loader' not in st.session_state:
            st.warning("Please load test data first.")
            return
        
        batch_size = st.slider("Batch Size", 10, 100, 50)
        
        if st.button("Test Batch"):
            with st.spinner("Testing batch..."):
                # Get batch
                images, digit_labels, binary_labels = next(iter(st.session_state.test_loader))
                images = images[:batch_size]
                digit_labels = digit_labels[:batch_size]
                binary_labels = binary_labels[:batch_size]
                
                # Make predictions
                st.session_state.model.eval()
                with torch.no_grad():
                    images = images.to(st.session_state.device)
                    predictions = st.session_state.model.predict(images)
                
                digit_preds = predictions['digit_preds'].cpu().numpy()
                binary_preds = predictions['binary_preds'].cpu().numpy()
                
                # Calculate accuracies
                digit_accuracy = (digit_preds == digit_labels.numpy()).mean()
                binary_accuracy = (binary_preds == binary_labels.numpy()).mean()
                
                # Display results
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Digit Accuracy", f"{digit_accuracy:.2%}")
                
                with col2:
                    st.metric("Binary Accuracy", f"{binary_accuracy:.2%}")
                
                with col3:
                    st.metric("Overall Accuracy", f"{(digit_accuracy + binary_accuracy) / 2:.2%}")
                
                # Show some examples
                st.subheader("Sample Predictions")
                
                num_samples = min(8, batch_size)
                fig, axes = plt.subplots(2, 4, figsize=(16, 8))
                axes = axes.ravel()
                
                for i in range(num_samples):
                    axes[i].imshow(images[i].cpu().squeeze(), cmap='gray')
                    
                    digit_correct = digit_preds[i] == digit_labels[i].item()
                    binary_correct = binary_preds[i] == binary_labels[i].item()
                    
                    title = f"True: {digit_labels[i].item()}, Pred: {digit_preds[i]}"
                    if digit_correct and binary_correct:
                        title += " ✅"
                    elif digit_correct or binary_correct:
                        title += " ⚠️"
                    else:
                        title += " ❌"
                    
                    axes[i].set_title(title)
                    axes[i].axis('off')
                
                plt.tight_layout()
                st.pyplot(fig)
    
    def show_experiments_page(self):
        """Display the experiments page."""
        st.header("📈 Experiments")
        
        # Experiment management
        st.subheader("Experiment Management")
        
        col1, col2 = st.columns(2)
        
        with col1:
            experiment_name = st.text_input("New Experiment Name", value="experiment_1")
            experiment_description = st.text_area("Description", value="")
            
            if st.button("Create Experiment"):
                experiment_id = st.session_state.experiment_manager.start_experiment(
                    experiment_name, experiment_description
                )
                st.success(f"Created experiment with ID: {experiment_id}")
        
        with col2:
            # Show current experiment
            if st.session_state.experiment_manager.current_experiment_id:
                results = st.session_state.experiment_manager.get_experiment_results()
                
                st.write("**Current Experiment:**")
                st.write(f"- Name: {results['experiment']['name']}")
                st.write(f"- Total Runs: {results['total_runs']}")
                st.write(f"- Completed Runs: {results['completed_runs']}")
                
                if 'best_run' in results:
                    st.write(f"- Best Validation Loss: {results['best_run']['best_val_loss']:.4f}")
                    st.write(f"- Best Test Accuracy: {results['best_run']['final_test_accuracy']:.4f}")
    
    def show_about_page(self):
        """Display the about page."""
        st.header("ℹ️ About")
        
        st.markdown("""
        ## Multi-Task Learning System
        
        This system implements a multi-task learning approach using a Convolutional Neural Network (CNN) 
        to simultaneously perform digit classification and even/odd prediction on the MNIST dataset.
        
        ### Key Features:
        
        - **Multi-Task Architecture**: Shared encoder with task-specific heads
        - **Real-time Training**: Monitor training progress with live visualizations
        - **Interactive Testing**: Test the model with custom images or random samples
        - **Experiment Tracking**: Manage and compare different experiments
        - **Comprehensive Visualization**: Analyze model performance and behavior
        
        ### Technical Details:
        
        - **Framework**: PyTorch
        - **Dataset**: MNIST (28x28 grayscale images)
        - **Tasks**: 
          - Digit classification (10 classes: 0-9)
          - Binary classification (even/odd)
        - **Architecture**: CNN with shared encoder and task-specific classifiers
        
        ### Usage:
        
        1. **Configure**: Set up model and training parameters
        2. **Train**: Run training with real-time monitoring
        3. **Visualize**: Analyze training progress and model performance
        4. **Test**: Evaluate the model on custom or test data
        5. **Experiment**: Compare different configurations
        
        ### Benefits of Multi-Task Learning:
        
        - **Improved Generalization**: Shared representations benefit both tasks
        - **Efficient Training**: Single model for multiple tasks
        - **Better Performance**: Often outperforms single-task models
        - **Reduced Overfitting**: Regularization effect from multiple objectives
        
        ### System Requirements:
        
        - Python 3.8+
        - PyTorch 1.9+
        - Streamlit
        - Additional dependencies listed in requirements.txt
        
        ---
        
        **Developed with ❤️ for educational and research purposes**
        """)


def main():
    """Main function to run the web UI."""
    ui = MultiTaskWebUI()
    ui.run()


if __name__ == "__main__":
    main()
