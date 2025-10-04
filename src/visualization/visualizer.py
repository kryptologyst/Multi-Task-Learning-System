"""
Visualization Module for Multi-Task Learning System

This module provides comprehensive visualization tools for:
- Training progress monitoring
- Model performance analysis
- Confusion matrices
- Feature visualization
- Interactive plots
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import torch
from typing import Dict, List, Any, Optional, Tuple
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class TrainingVisualizer:
    """
    Visualization tools for training progress and model analysis.
    """
    
    def __init__(self, save_dir: str = "./visualizations"):
        """
        Initialize the visualizer.
        
        Args:
            save_dir: Directory to save visualizations
        """
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        # Set style
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")
        
        logger.info(f"Visualizer initialized with save directory: {self.save_dir}")
    
    def plot_training_history(self, 
                            history: Dict[str, List[float]],
                            save_name: str = "training_history.png") -> None:
        """
        Plot training history with multiple metrics.
        
        Args:
            history: Dictionary with metric names and values
            save_name: Name for saved plot
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Training Progress', fontsize=16)
        
        # Loss plot
        ax1 = axes[0, 0]
        if 'train_total_loss' in history:
            ax1.plot(history['train_total_loss'], label='Train Loss', color='blue')
        if 'val_total_loss' in history:
            ax1.plot(history['val_total_loss'], label='Val Loss', color='red')
        ax1.set_title('Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True)
        
        # Accuracy plot
        ax2 = axes[0, 1]
        if 'train_digit_accuracy' in history:
            ax2.plot(history['train_digit_accuracy'], label='Train Digit Acc', color='green')
        if 'val_digit_accuracy' in history:
            ax2.plot(history['val_digit_accuracy'], label='Val Digit Acc', color='orange')
        ax2.set_title('Digit Classification Accuracy')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy')
        ax2.legend()
        ax2.grid(True)
        
        # Binary accuracy plot
        ax3 = axes[1, 0]
        if 'train_binary_accuracy' in history:
            ax3.plot(history['train_binary_accuracy'], label='Train Binary Acc', color='purple')
        if 'val_binary_accuracy' in history:
            ax3.plot(history['val_binary_accuracy'], label='Val Binary Acc', color='brown')
        ax3.set_title('Binary Classification Accuracy')
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('Accuracy')
        ax3.legend()
        ax3.grid(True)
        
        # Overall accuracy plot
        ax4 = axes[1, 1]
        if 'train_overall_accuracy' in history:
            ax4.plot(history['train_overall_accuracy'], label='Train Overall Acc', color='pink')
        if 'val_overall_accuracy' in history:
            ax4.plot(history['val_overall_accuracy'], label='Val Overall Acc', color='gray')
        ax4.set_title('Overall Accuracy')
        ax4.set_xlabel('Epoch')
        ax4.set_ylabel('Accuracy')
        ax4.legend()
        ax4.grid(True)
        
        plt.tight_layout()
        plt.savefig(self.save_dir / save_name, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_confusion_matrices(self,
                              digit_predictions: np.ndarray,
                              digit_labels: np.ndarray,
                              binary_predictions: np.ndarray,
                              binary_labels: np.ndarray,
                              save_name: str = "confusion_matrices.png") -> None:
        """
        Plot confusion matrices for both tasks.
        
        Args:
            digit_predictions: Predicted digit classes
            digit_labels: True digit classes
            binary_predictions: Predicted binary classes
            binary_labels: True binary classes
            save_name: Name for saved plot
        """
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # Digit confusion matrix
        from sklearn.metrics import confusion_matrix
        digit_cm = confusion_matrix(digit_labels, digit_predictions)
        
        sns.heatmap(digit_cm, annot=True, fmt='d', cmap='Blues', ax=axes[0])
        axes[0].set_title('Digit Classification Confusion Matrix')
        axes[0].set_xlabel('Predicted')
        axes[0].set_ylabel('True')
        
        # Binary confusion matrix
        binary_cm = confusion_matrix(binary_labels, binary_predictions)
        
        sns.heatmap(binary_cm, annot=True, fmt='d', cmap='Greens', ax=axes[1])
        axes[1].set_title('Binary Classification Confusion Matrix')
        axes[1].set_xlabel('Predicted')
        axes[1].set_ylabel('True')
        
        plt.tight_layout()
        plt.savefig(self.save_dir / save_name, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_class_performance(self,
                             digit_predictions: np.ndarray,
                             digit_labels: np.ndarray,
                             save_name: str = "class_performance.png") -> None:
        """
        Plot per-class performance metrics.
        
        Args:
            digit_predictions: Predicted digit classes
            digit_labels: True digit classes
            save_name: Name for saved plot
        """
        from sklearn.metrics import classification_report
        
        # Get classification report
        report = classification_report(digit_labels, digit_predictions, 
                                    output_dict=True, zero_division=0)
        
        # Extract metrics for each class
        classes = [str(i) for i in range(10)]
        precision = [report[cls]['precision'] for cls in classes]
        recall = [report[cls]['recall'] for cls in classes]
        f1_score = [report[cls]['f1-score'] for cls in classes]
        
        # Create bar plot
        fig, ax = plt.subplots(figsize=(12, 6))
        
        x = np.arange(len(classes))
        width = 0.25
        
        ax.bar(x - width, precision, width, label='Precision', alpha=0.8)
        ax.bar(x, recall, width, label='Recall', alpha=0.8)
        ax.bar(x + width, f1_score, width, label='F1-Score', alpha=0.8)
        
        ax.set_xlabel('Digit Class')
        ax.set_ylabel('Score')
        ax.set_title('Per-Class Performance Metrics')
        ax.set_xticks(x)
        ax.set_xticklabels(classes)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.save_dir / save_name, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_feature_visualization(self,
                                 model: torch.nn.Module,
                                 sample_images: torch.Tensor,
                                 save_name: str = "feature_visualization.png") -> None:
        """
        Visualize learned features from the shared encoder.
        
        Args:
            model: Trained model
            sample_images: Sample images to visualize
            save_name: Name for saved plot
        """
        model.eval()
        
        with torch.no_grad():
            # Get shared features
            features = model.get_shared_features(sample_images)
            
            # Reshape features for visualization
            batch_size = features.shape[0]
            feature_maps = features.view(batch_size, 64, 7, 7)  # Assuming 64 channels
            
            # Plot first few samples
            num_samples = min(4, batch_size)
            fig, axes = plt.subplots(num_samples, 8, figsize=(20, 4 * num_samples))
            
            if num_samples == 1:
                axes = axes.reshape(1, -1)
            
            for i in range(num_samples):
                # Original image
                axes[i, 0].imshow(sample_images[i].squeeze(), cmap='gray')
                axes[i, 0].set_title('Original')
                axes[i, 0].axis('off')
                
                # Feature maps
                for j in range(7):
                    feature_map = feature_maps[i, j].cpu().numpy()
                    axes[i, j + 1].imshow(feature_map, cmap='viridis')
                    axes[i, j + 1].set_title(f'Feature {j}')
                    axes[i, j + 1].axis('off')
            
            plt.suptitle('Feature Visualization', fontsize=16)
            plt.tight_layout()
            plt.savefig(self.save_dir / save_name, dpi=300, bbox_inches='tight')
            plt.show()
    
    def plot_interactive_training_dashboard(self,
                                          history: Dict[str, List[float]],
                                          save_name: str = "interactive_dashboard.html") -> None:
        """
        Create interactive training dashboard using Plotly.
        
        Args:
            history: Training history dictionary
            save_name: Name for saved HTML file
        """
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Loss', 'Digit Accuracy', 'Binary Accuracy', 'Overall Accuracy'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        epochs = list(range(len(history.get('train_total_loss', []))))
        
        # Loss plot
        if 'train_total_loss' in history:
            fig.add_trace(
                go.Scatter(x=epochs, y=history['train_total_loss'], 
                          name='Train Loss', line=dict(color='blue')),
                row=1, col=1
            )
        if 'val_total_loss' in history:
            fig.add_trace(
                go.Scatter(x=epochs, y=history['val_total_loss'], 
                          name='Val Loss', line=dict(color='red')),
                row=1, col=1
            )
        
        # Digit accuracy plot
        if 'train_digit_accuracy' in history:
            fig.add_trace(
                go.Scatter(x=epochs, y=history['train_digit_accuracy'], 
                          name='Train Digit Acc', line=dict(color='green')),
                row=1, col=2
            )
        if 'val_digit_accuracy' in history:
            fig.add_trace(
                go.Scatter(x=epochs, y=history['val_digit_accuracy'], 
                          name='Val Digit Acc', line=dict(color='orange')),
                row=1, col=2
            )
        
        # Binary accuracy plot
        if 'train_binary_accuracy' in history:
            fig.add_trace(
                go.Scatter(x=epochs, y=history['train_binary_accuracy'], 
                          name='Train Binary Acc', line=dict(color='purple')),
                row=2, col=1
            )
        if 'val_binary_accuracy' in history:
            fig.add_trace(
                go.Scatter(x=epochs, y=history['val_binary_accuracy'], 
                          name='Val Binary Acc', line=dict(color='brown')),
                row=2, col=1
            )
        
        # Overall accuracy plot
        if 'train_overall_accuracy' in history:
            fig.add_trace(
                go.Scatter(x=epochs, y=history['train_overall_accuracy'], 
                          name='Train Overall Acc', line=dict(color='pink')),
                row=2, col=2
            )
        if 'val_overall_accuracy' in history:
            fig.add_trace(
                go.Scatter(x=epochs, y=history['val_overall_accuracy'], 
                          name='Val Overall Acc', line=dict(color='gray')),
                row=2, col=2
            )
        
        # Update layout
        fig.update_layout(
            title_text="Interactive Training Dashboard",
            showlegend=True,
            height=800,
            width=1200
        )
        
        # Update axes labels
        fig.update_xaxes(title_text="Epoch", row=2, col=1)
        fig.update_xaxes(title_text="Epoch", row=2, col=2)
        fig.update_yaxes(title_text="Loss", row=1, col=1)
        fig.update_yaxes(title_text="Accuracy", row=1, col=2)
        fig.update_yaxes(title_text="Accuracy", row=2, col=1)
        fig.update_yaxes(title_text="Accuracy", row=2, col=2)
        
        # Save interactive plot
        fig.write_html(self.save_dir / save_name)
        logger.info(f"Interactive dashboard saved to {self.save_dir / save_name}")
    
    def plot_model_comparison(self,
                            results: Dict[str, Dict[str, float]],
                            save_name: str = "model_comparison.png") -> None:
        """
        Plot comparison between different models or configurations.
        
        Args:
            results: Dictionary with model names and their metrics
            save_name: Name for saved plot
        """
        models = list(results.keys())
        metrics = ['digit_accuracy', 'binary_accuracy', 'overall_accuracy']
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        x = np.arange(len(models))
        width = 0.25
        
        for i, metric in enumerate(metrics):
            values = [results[model].get(metric, 0) for model in models]
            ax.bar(x + i * width, values, width, label=metric.replace('_', ' ').title())
        
        ax.set_xlabel('Models')
        ax.set_ylabel('Accuracy')
        ax.set_title('Model Performance Comparison')
        ax.set_xticks(x + width)
        ax.set_xticklabels(models, rotation=45)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.save_dir / save_name, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_error_analysis(self,
                          images: torch.Tensor,
                          digit_labels: np.ndarray,
                          digit_predictions: np.ndarray,
                          binary_labels: np.ndarray,
                          binary_predictions: np.ndarray,
                          save_name: str = "error_analysis.png") -> None:
        """
        Plot error analysis showing misclassified samples.
        
        Args:
            images: Input images
            digit_labels: True digit labels
            digit_predictions: Predicted digit labels
            binary_labels: True binary labels
            binary_predictions: Predicted binary labels
            save_name: Name for saved plot
        """
        # Find misclassified samples
        digit_errors = digit_labels != digit_predictions
        binary_errors = binary_labels != binary_predictions
        
        # Get indices of errors
        digit_error_indices = np.where(digit_errors)[0]
        binary_error_indices = np.where(binary_errors)[0]
        
        # Plot digit errors
        if len(digit_error_indices) > 0:
            fig, axes = plt.subplots(2, 4, figsize=(16, 8))
            axes = axes.ravel()
            
            for i in range(min(8, len(digit_error_indices))):
                idx = digit_error_indices[i]
                axes[i].imshow(images[idx].squeeze(), cmap='gray')
                axes[i].set_title(f'True: {digit_labels[idx]}, Pred: {digit_predictions[idx]}')
                axes[i].axis('off')
            
            plt.suptitle('Digit Classification Errors', fontsize=16)
            plt.tight_layout()
            plt.savefig(self.save_dir / f"digit_{save_name}", dpi=300, bbox_inches='tight')
            plt.show()
        
        # Plot binary errors
        if len(binary_error_indices) > 0:
            fig, axes = plt.subplots(2, 4, figsize=(16, 8))
            axes = axes.ravel()
            
            for i in range(min(8, len(binary_error_indices))):
                idx = binary_error_indices[i]
                axes[i].imshow(images[idx].squeeze(), cmap='gray')
                axes[i].set_title(f'True: {"Even" if binary_labels[idx] == 0 else "Odd"}, '
                                f'Pred: {"Even" if binary_predictions[idx] == 0 else "Odd"}')
                axes[i].axis('off')
            
            plt.suptitle('Binary Classification Errors', fontsize=16)
            plt.tight_layout()
            plt.savefig(self.save_dir / f"binary_{save_name}", dpi=300, bbox_inches='tight')
            plt.show()
    
    def create_summary_report(self,
                            history: Dict[str, List[float]],
                            test_metrics: Dict[str, float],
                            save_name: str = "summary_report.html") -> None:
        """
        Create a comprehensive HTML summary report.
        
        Args:
            history: Training history
            test_metrics: Test set metrics
            save_name: Name for saved HTML file
        """
        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Multi-Task Learning Summary Report</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 40px; }}
                .header {{ background-color: #f0f0f0; padding: 20px; border-radius: 5px; }}
                .metric {{ background-color: #e8f4f8; padding: 10px; margin: 10px 0; border-radius: 3px; }}
                .chart {{ text-align: center; margin: 20px 0; }}
            </style>
        </head>
        <body>
            <div class="header">
                <h1>Multi-Task Learning Summary Report</h1>
                <p>Generated on {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
            </div>
            
            <h2>Final Test Results</h2>
            <div class="metric">
                <strong>Digit Classification Accuracy:</strong> {test_metrics.get('digit_accuracy', 0):.4f}
            </div>
            <div class="metric">
                <strong>Binary Classification Accuracy:</strong> {test_metrics.get('binary_accuracy', 0):.4f}
            </div>
            <div class="metric">
                <strong>Overall Accuracy:</strong> {test_metrics.get('overall_accuracy', 0):.4f}
            </div>
            
            <h2>Training Summary</h2>
            <div class="metric">
                <strong>Total Epochs:</strong> {len(history.get('train_total_loss', []))}
            </div>
            <div class="metric">
                <strong>Final Training Loss:</strong> {history.get('train_total_loss', [0])[-1]:.4f}
            </div>
            <div class="metric">
                <strong>Final Validation Loss:</strong> {history.get('val_total_loss', [0])[-1]:.4f}
            </div>
        </body>
        </html>
        """
        
        with open(self.save_dir / save_name, 'w') as f:
            f.write(html_content)
        
        logger.info(f"Summary report saved to {self.save_dir / save_name}")
