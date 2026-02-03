"""
Evaluation metrics for DeepSHM models
Comprehensive metrics for anomaly detection, damage localization, and prognostics
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, precision_recall_curve, roc_curve,
    confusion_matrix, classification_report
)
from typing import Dict, Tuple, Optional
import matplotlib.pyplot as plt


class AnomalyDetectionMetrics:
    """Metrics for anomaly detection models"""
    
    def calculate_metrics(
        self, 
        y_true: np.ndarray, 
        y_pred: np.ndarray, 
        y_scores: Optional[np.ndarray] = None
    ) -> Dict[str, float]:
        """
        Calculate comprehensive metrics for anomaly detection
        
        Args:
            y_true: True binary labels (0=normal, 1=anomaly)
            y_pred: Predicted binary labels
            y_scores: Prediction scores/probabilities (optional)
            
        Returns:
            Dictionary of metric values
        """
        metrics = {}
        
        # Basic classification metrics
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        metrics['precision'] = precision_score(y_true, y_pred, zero_division=0)
        metrics['recall'] = recall_score(y_true, y_pred, zero_division=0)
        metrics['f1_score'] = f1_score(y_true, y_pred, zero_division=0)
        
        # Confusion matrix derived metrics
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        metrics['true_positive_rate'] = tp / (tp + fn) if (tp + fn) > 0 else 0
        metrics['false_positive_rate'] = fp / (fp + tn) if (fp + tn) > 0 else 0
        metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
        
        # Score-based metrics (if scores provided)
        if y_scores is not None:
            try:
                metrics['auc_roc'] = roc_auc_score(y_true, y_scores)
            except ValueError:
                metrics['auc_roc'] = 0.0
            
            # Average precision (area under PR curve)
            precision_vals, recall_vals, _ = precision_recall_curve(y_true, y_scores)
            metrics['average_precision'] = np.trapz(precision_vals, recall_vals)
        
        return metrics
    
    def plot_roc_curve(
        self, 
        y_true: np.ndarray, 
        y_scores: np.ndarray, 
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """Plot ROC curve"""
        fpr, tpr, _ = roc_curve(y_true, y_scores)
        auc = roc_auc_score(y_true, y_scores)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(fpr, tpr, linewidth=2, label=f'ROC Curve (AUC = {auc:.3f})')
        ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title('ROC Curve - Anomaly Detection')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_precision_recall_curve(
        self, 
        y_true: np.ndarray, 
        y_scores: np.ndarray,
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """Plot Precision-Recall curve"""
        precision, recall, _ = precision_recall_curve(y_true, y_scores)
        avg_precision = np.trapz(precision, recall)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(recall, precision, linewidth=2, 
                label=f'PR Curve (AP = {avg_precision:.3f})')
        ax.set_xlabel('Recall')
        ax.set_ylabel('Precision')
        ax.set_title('Precision-Recall Curve - Anomaly Detection')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig


class DamageLocalizationMetrics:
    """Metrics for damage localization/segmentation models"""
    
    def calculate_segmentation_metrics(
        self, 
        y_true: np.ndarray, 
        y_pred: np.ndarray
    ) -> Dict[str, float]:
        """
        Calculate segmentation metrics
        
        Args:
            y_true: True segmentation masks (H, W) or (N, H, W)
            y_pred: Predicted segmentation masks (same shape)
            
        Returns:
            Dictionary of metric values
        """
        metrics = {}
        
        # Flatten arrays if needed
        if y_true.ndim > 2:
            y_true_flat = y_true.reshape(-1)
            y_pred_flat = y_pred.reshape(-1)
        else:
            y_true_flat = y_true.flatten()
            y_pred_flat = y_pred.flatten()
        
        # Convert to binary if needed
        y_true_binary = (y_true_flat > 0.5).astype(int)
        y_pred_binary = (y_pred_flat > 0.5).astype(int)
        
        # Intersection over Union (IoU)
        intersection = np.sum(y_true_binary & y_pred_binary)
        union = np.sum(y_true_binary | y_pred_binary)
        metrics['iou'] = intersection / union if union > 0 else 0.0
        
        # Dice coefficient
        dice_numerator = 2 * intersection
        dice_denominator = np.sum(y_true_binary) + np.sum(y_pred_binary)
        metrics['dice'] = dice_numerator / dice_denominator if dice_denominator > 0 else 0.0
        
        # Pixel accuracy
        metrics['pixel_accuracy'] = accuracy_score(y_true_binary, y_pred_binary)
        
        # Precision and recall for damage pixels
        if np.sum(y_pred_binary) > 0:
            metrics['precision'] = precision_score(y_true_binary, y_pred_binary, zero_division=0)
        else:
            metrics['precision'] = 0.0
            
        if np.sum(y_true_binary) > 0:
            metrics['recall'] = recall_score(y_true_binary, y_pred_binary, zero_division=0)
        else:
            metrics['recall'] = 0.0
        
        return metrics
    
    def calculate_localization_error(
        self, 
        true_centers: np.ndarray, 
        pred_centers: np.ndarray
    ) -> Dict[str, float]:
        """
        Calculate localization error metrics
        
        Args:
            true_centers: True damage centers (N, 2) - (x, y) coordinates
            pred_centers: Predicted damage centers (M, 2)
            
        Returns:
            Dictionary of error metrics
        """
        if len(true_centers) == 0 or len(pred_centers) == 0:
            return {'mean_distance_error': float('inf'), 'detection_rate': 0.0}
        
        # Calculate pairwise distances
        distances = np.linalg.norm(
            true_centers[:, np.newaxis] - pred_centers[np.newaxis, :], 
            axis=2
        )
        
        # Find closest predictions for each true center
        min_distances = np.min(distances, axis=1)
        
        metrics = {
            'mean_distance_error': np.mean(min_distances),
            'max_distance_error': np.max(min_distances),
            'std_distance_error': np.std(min_distances)
        }
        
        # Detection rate (within threshold)
        threshold = 10.0  # pixels
        detected = np.sum(min_distances < threshold)
        metrics['detection_rate'] = detected / len(true_centers)
        
        return metrics


class PrognosticsMetrics:
    """Metrics for prognostics/RUL prediction models"""
    
    def calculate_rul_metrics(
        self, 
        y_true: np.ndarray, 
        y_pred: np.ndarray,
        uncertainty: Optional[np.ndarray] = None
    ) -> Dict[str, float]:
        """
        Calculate RUL prediction metrics
        
        Args:
            y_true: True RUL values
            y_pred: Predicted RUL values
            uncertainty: Prediction uncertainties (optional)
            
        Returns:
            Dictionary of metric values
        """
        metrics = {}
        
        # Basic regression metrics
        errors = y_pred - y_true
        metrics['mae'] = np.mean(np.abs(errors))
        metrics['rmse'] = np.sqrt(np.mean(errors**2))
        metrics['mape'] = np.mean(np.abs(errors / y_true)) * 100  # Percentage
        
        # Prognostics-specific metrics
        # Prognostic Horizon (PH) - how early can we predict failure
        failure_threshold = 50  # cycles
        early_predictions = y_true > failure_threshold
        if np.sum(early_predictions) > 0:
            metrics['prognostic_horizon'] = np.mean(y_true[early_predictions])
        else:
            metrics['prognostic_horizon'] = 0.0
        
        # Alpha-Lambda accuracy (within ±α% at λ fraction of life)
        alpha = 0.2  # 20%
        lambda_val = 0.5  # 50% of life
        lambda_mask = y_true >= lambda_val * np.max(y_true)
        if np.sum(lambda_mask) > 0:
            lambda_errors = np.abs(errors[lambda_mask] / y_true[lambda_mask])
            metrics['alpha_lambda_accuracy'] = np.mean(lambda_errors <= alpha)
        else:
            metrics['alpha_lambda_accuracy'] = 0.0
        
        # Uncertainty calibration (if provided)
        if uncertainty is not None:
            # Coverage probability - fraction of true values within predicted intervals
            z_scores = np.abs(errors) / (uncertainty + 1e-8)
            metrics['coverage_68'] = np.mean(z_scores <= 1.0)  # 1-sigma
            metrics['coverage_95'] = np.mean(z_scores <= 1.96)  # 2-sigma
            
            # Uncertainty quality - correlation between uncertainty and error
            metrics['uncertainty_correlation'] = np.corrcoef(
                np.abs(errors), uncertainty
            )[0, 1]
        
        return metrics
    
    def plot_rul_predictions(
        self, 
        y_true: np.ndarray, 
        y_pred: np.ndarray,
        uncertainty: Optional[np.ndarray] = None,
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """Plot RUL predictions vs true values"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Scatter plot
        ax1.scatter(y_true, y_pred, alpha=0.6)
        
        if uncertainty is not None:
            ax1.errorbar(y_true, y_pred, yerr=uncertainty, 
                        fmt='none', alpha=0.3, capsize=2)
        
        # Perfect prediction line
        min_val, max_val = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
        ax1.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
        
        ax1.set_xlabel('True RUL')
        ax1.set_ylabel('Predicted RUL')
        ax1.set_title('RUL Predictions vs True Values')
        ax1.grid(True, alpha=0.3)
        
        # Error distribution
        errors = y_pred - y_true
        ax2.hist(errors, bins=30, alpha=0.7, edgecolor='black')
        ax2.axvline(0, color='red', linestyle='--', linewidth=2)
        ax2.set_xlabel('Prediction Error')
        ax2.set_ylabel('Frequency')
        ax2.set_title('Error Distribution')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig


# Utility functions
def print_classification_report(y_true: np.ndarray, y_pred: np.ndarray, target_names: Optional[list] = None):
    """Print detailed classification report"""
    if target_names is None:
        target_names = ['Normal', 'Anomaly']
    
    report = classification_report(y_true, y_pred, target_names=target_names)
    print("Classification Report:")
    print("=" * 50)
    print(report)


if __name__ == "__main__":
    # Test metrics with dummy data
    np.random.seed(42)
    
    # Test anomaly detection metrics
    y_true = np.random.randint(0, 2, 100)
    y_scores = np.random.random(100)
    y_pred = (y_scores > 0.5).astype(int)
    
    ad_metrics = AnomalyDetectionMetrics()
    metrics = ad_metrics.calculate_metrics(y_true, y_pred, y_scores)
    
    print("Anomaly Detection Metrics:")
    for metric, value in metrics.items():
        print(f"  {metric}: {value:.4f}")
    
    # Test RUL metrics
    y_true_rul = np.random.uniform(50, 500, 50)
    y_pred_rul = y_true_rul + np.random.normal(0, 20, 50)
    uncertainty = np.random.uniform(10, 30, 50)
    
    prog_metrics = PrognosticsMetrics()
    rul_metrics = prog_metrics.calculate_rul_metrics(y_true_rul, y_pred_rul, uncertainty)
    
    print("\nRUL Prediction Metrics:")
    for metric, value in rul_metrics.items():
        print(f"  {metric}: {value:.4f}")