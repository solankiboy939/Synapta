"""
Visualization utilities for DeepSHM
Plotting functions for training curves, results, and explanations
"""

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from typing import Optional, List, Tuple
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from pathlib import Path

# Set style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


def plot_training_curves(
    train_losses: List[float],
    val_losses: List[float],
    save_path: Optional[str] = None
) -> plt.Figure:
    """Plot training and validation loss curves"""
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    epochs = range(1, len(train_losses) + 1)
    
    ax.plot(epochs, train_losses, 'b-', linewidth=2, label='Training Loss')
    ax.plot(epochs, val_losses, 'r-', linewidth=2, label='Validation Loss')
    
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('Training and Validation Loss')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Add minimum validation loss point
    min_val_epoch = np.argmin(val_losses) + 1
    min_val_loss = min(val_losses)
    ax.plot(min_val_epoch, min_val_loss, 'ro', markersize=8, 
            label=f'Best Val Loss: {min_val_loss:.4f} (Epoch {min_val_epoch})')
    ax.legend()
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def plot_anomaly_detection_results(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_scores: np.ndarray,
    save_path: Optional[str] = None
) -> plt.Figure:
    """Plot comprehensive anomaly detection results"""
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. Score distribution
    ax1 = axes[0, 0]
    normal_scores = y_scores[y_true == 0]
    anomaly_scores = y_scores[y_true == 1]
    
    ax1.hist(normal_scores, bins=30, alpha=0.7, label='Normal', color='blue')
    ax1.hist(anomaly_scores, bins=30, alpha=0.7, label='Anomaly', color='red')
    ax1.axvline(0.5, color='black', linestyle='--', linewidth=2, label='Threshold')
    ax1.set_xlabel('Anomaly Score')
    ax1.set_ylabel('Frequency')
    ax1.set_title('Score Distribution')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. ROC Curve
    from sklearn.metrics import roc_curve, auc
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)
    
    ax2 = axes[0, 1]
    ax2.plot(fpr, tpr, linewidth=2, label=f'ROC Curve (AUC = {roc_auc:.3f})')
    ax2.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
    ax2.set_xlabel('False Positive Rate')
    ax2.set_ylabel('True Positive Rate')
    ax2.set_title('ROC Curve')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. Precision-Recall Curve
    from sklearn.metrics import precision_recall_curve
    precision, recall, _ = precision_recall_curve(y_true, y_scores)
    
    ax3 = axes[1, 0]
    ax3.plot(recall, precision, linewidth=2, label='PR Curve')
    ax3.set_xlabel('Recall')
    ax3.set_ylabel('Precision')
    ax3.set_title('Precision-Recall Curve')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. Confusion Matrix
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true, y_pred)
    
    ax4 = axes[1, 1]
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax4,
                xticklabels=['Normal', 'Anomaly'],
                yticklabels=['Normal', 'Anomaly'])
    ax4.set_xlabel('Predicted')
    ax4.set_ylabel('Actual')
    ax4.set_title('Confusion Matrix')
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def plot_sensor_data(
    sensor_data: np.ndarray,
    timestamps: Optional[np.ndarray] = None,
    sensor_names: Optional[List[str]] = None,
    anomaly_indices: Optional[np.ndarray] = None,
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot multi-sensor time series data
    
    Args:
        sensor_data: Array of shape (n_sensors, sequence_length)
        timestamps: Time values (optional)
        sensor_names: Names for each sensor (optional)
        anomaly_indices: Indices where anomalies occur (optional)
    """
    
    n_sensors, seq_len = sensor_data.shape
    
    if timestamps is None:
        timestamps = np.arange(seq_len)
    
    if sensor_names is None:
        sensor_names = [f'Sensor {i+1}' for i in range(n_sensors)]
    
    fig, axes = plt.subplots(n_sensors, 1, figsize=(12, 2*n_sensors), sharex=True)
    
    if n_sensors == 1:
        axes = [axes]
    
    for i, ax in enumerate(axes):
        ax.plot(timestamps, sensor_data[i], linewidth=1.5, label=sensor_names[i])
        
        # Highlight anomalies
        if anomaly_indices is not None:
            anomaly_times = timestamps[anomaly_indices]
            anomaly_values = sensor_data[i, anomaly_indices]
            ax.scatter(anomaly_times, anomaly_values, color='red', s=30, 
                      zorder=5, label='Anomalies')
        
        ax.set_ylabel('Amplitude')
        ax.set_title(sensor_names[i])
        ax.grid(True, alpha=0.3)
        ax.legend()
    
    axes[-1].set_xlabel('Time')
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def plot_damage_segmentation(
    image: np.ndarray,
    true_mask: np.ndarray,
    pred_mask: np.ndarray,
    save_path: Optional[str] = None
) -> plt.Figure:
    """Plot damage segmentation results"""
    
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    
    # Original image
    axes[0].imshow(image, cmap='gray')
    axes[0].set_title('Original Image')
    axes[0].axis('off')
    
    # True mask
    axes[1].imshow(true_mask, cmap='Reds', alpha=0.7)
    axes[1].imshow(image, cmap='gray', alpha=0.3)
    axes[1].set_title('Ground Truth')
    axes[1].axis('off')
    
    # Predicted mask
    axes[2].imshow(pred_mask, cmap='Blues', alpha=0.7)
    axes[2].imshow(image, cmap='gray', alpha=0.3)
    axes[2].set_title('Prediction')
    axes[2].axis('off')
    
    # Overlay comparison
    # Green: True Positive, Red: False Positive, Blue: False Negative
    overlay = np.zeros((*true_mask.shape, 3))
    overlay[..., 1] = (true_mask > 0.5) & (pred_mask > 0.5)  # TP - Green
    overlay[..., 0] = (true_mask <= 0.5) & (pred_mask > 0.5)  # FP - Red
    overlay[..., 2] = (true_mask > 0.5) & (pred_mask <= 0.5)  # FN - Blue
    
    axes[3].imshow(image, cmap='gray')
    axes[3].imshow(overlay, alpha=0.7)
    axes[3].set_title('Comparison\n(Green=TP, Red=FP, Blue=FN)')
    axes[3].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def plot_rul_progression(
    time_steps: np.ndarray,
    true_rul: np.ndarray,
    pred_rul: np.ndarray,
    uncertainty: Optional[np.ndarray] = None,
    save_path: Optional[str] = None
) -> plt.Figure:
    """Plot RUL progression over time"""
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Plot true and predicted RUL
    ax.plot(time_steps, true_rul, 'b-', linewidth=2, label='True RUL')
    ax.plot(time_steps, pred_rul, 'r-', linewidth=2, label='Predicted RUL')
    
    # Add uncertainty bands if provided
    if uncertainty is not None:
        ax.fill_between(time_steps, 
                       pred_rul - uncertainty, 
                       pred_rul + uncertainty,
                       alpha=0.3, color='red', label='Uncertainty')
    
    ax.set_xlabel('Time Steps')
    ax.set_ylabel('Remaining Useful Life')
    ax.set_title('RUL Progression')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def create_interactive_dashboard_plot(
    sensor_data: np.ndarray,
    timestamps: np.ndarray,
    anomaly_scores: np.ndarray,
    sensor_names: Optional[List[str]] = None
) -> go.Figure:
    """Create interactive plotly dashboard plot"""
    
    n_sensors = sensor_data.shape[0]
    if sensor_names is None:
        sensor_names = [f'Sensor {i+1}' for i in range(n_sensors)]
    
    # Create subplots
    fig = make_subplots(
        rows=n_sensors + 1, cols=1,
        subplot_titles=sensor_names + ['Anomaly Score'],
        vertical_spacing=0.05
    )
    
    # Add sensor traces
    for i in range(n_sensors):
        fig.add_trace(
            go.Scatter(
                x=timestamps,
                y=sensor_data[i],
                mode='lines',
                name=sensor_names[i],
                line=dict(width=2),
                showlegend=False
            ),
            row=i+1, col=1
        )
    
    # Add anomaly score
    fig.add_trace(
        go.Scatter(
            x=timestamps,
            y=anomaly_scores,
            mode='lines',
            name='Anomaly Score',
            line=dict(color='red', width=2),
            showlegend=False
        ),
        row=n_sensors+1, col=1
    )
    
    # Add threshold line
    fig.add_hline(
        y=0.5, line_dash="dash", line_color="black",
        row=n_sensors+1, col=1
    )
    
    fig.update_layout(
        height=150 * (n_sensors + 1),
        title_text="Real-Time Sensor Monitoring",
        showlegend=False
    )
    
    return fig


def plot_model_explanation(
    input_data: np.ndarray,
    explanation: np.ndarray,
    save_path: Optional[str] = None
) -> plt.Figure:
    """Plot model explanation (e.g., Grad-CAM, SHAP values)"""
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Original input
    if input_data.ndim == 2:  # Time series
        ax1.plot(input_data.T)
        ax1.set_title('Input Signal')
        ax1.set_xlabel('Time')
        ax1.set_ylabel('Amplitude')
    else:  # Image
        ax1.imshow(input_data, cmap='gray')
        ax1.set_title('Input Image')
        ax1.axis('off')
    
    # Explanation
    if explanation.ndim == 2:  # Time series explanation
        ax2.plot(explanation.T)
        ax2.set_title('Feature Importance')
        ax2.set_xlabel('Time')
        ax2.set_ylabel('Importance')
    else:  # Image explanation
        ax2.imshow(explanation, cmap='hot')
        ax2.set_title('Attention Map')
        ax2.axis('off')
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


if __name__ == "__main__":
    # Test visualization functions with dummy data
    np.random.seed(42)
    
    # Test sensor data plotting
    n_sensors, seq_len = 4, 1000
    sensor_data = np.random.randn(n_sensors, seq_len)
    timestamps = np.linspace(0, 10, seq_len)
    anomaly_indices = np.array([200, 300, 500, 700])
    
    fig = plot_sensor_data(sensor_data, timestamps, anomaly_indices=anomaly_indices)
    plt.show()
    
    # Test training curves
    train_losses = [1.0 - 0.05*i + 0.01*np.random.randn() for i in range(50)]
    val_losses = [1.0 - 0.04*i + 0.02*np.random.randn() for i in range(50)]
    
    fig = plot_training_curves(train_losses, val_losses)
    plt.show()
    
    print("Visualization tests completed!")