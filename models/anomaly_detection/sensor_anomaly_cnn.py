"""
1D CNN for real-time sensor anomaly detection
Processes time-series data from FBG sensors, acoustic emission, etc.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, Tuple
import numpy as np

from ..base_model import AnomalyDetectionModel


class SensorAnomalyCNN(AnomalyDetectionModel):
    """
    1D CNN for detecting anomalies in sensor time-series data
    
    Architecture:
    - Multiple 1D convolutional layers with residual connections
    - Temporal attention mechanism
    - Dropout for uncertainty estimation
    """
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        
        # Model hyperparameters
        self.input_channels = config.get('input_channels', 1)  # Number of sensors
        self.sequence_length = config.get('sequence_length', 1024)
        self.hidden_dims = config.get('hidden_dims', [64, 128, 256, 128])
        self.kernel_sizes = config.get('kernel_sizes', [7, 5, 3, 3])
        self.dropout_rate = config.get('dropout_rate', 0.2)
        self.use_attention = config.get('use_attention', True)
        
        # Build the network
        self._build_network()
        
    def _build_network(self):
        """Build the CNN architecture"""
        
        # Convolutional layers
        self.conv_layers = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        self.residual_layers = nn.ModuleList()
        
        in_channels = self.input_channels
        for i, (out_channels, kernel_size) in enumerate(zip(self.hidden_dims, self.kernel_sizes)):
            # Main conv layer
            conv = nn.Conv1d(
                in_channels, out_channels, 
                kernel_size=kernel_size, 
                padding=kernel_size//2,
                bias=False
            )
            self.conv_layers.append(conv)
            self.batch_norms.append(nn.BatchNorm1d(out_channels))
            
            # Residual connection (if dimensions match)
            if in_channels == out_channels:
                self.residual_layers.append(nn.Identity())
            else:
                self.residual_layers.append(
                    nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False)
                )
            
            in_channels = out_channels
        
        # Attention mechanism
        if self.use_attention:
            self.attention = TemporalAttention(self.hidden_dims[-1])
        
        # Classification head
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(self.dropout_rate)
        self.classifier = nn.Sequential(
            nn.Linear(self.hidden_dims[-1], self.hidden_dims[-1] // 2),
            nn.ReLU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(self.hidden_dims[-1] // 2, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        Args:
            x: Input tensor of shape (batch_size, input_channels, sequence_length)
        Returns:
            Anomaly scores of shape (batch_size, 1)
        """
        
        # Convolutional layers with residual connections
        for conv, bn, residual in zip(self.conv_layers, self.batch_norms, self.residual_layers):
            identity = residual(x)
            x = conv(x)
            x = bn(x)
            x = F.relu(x)
            x = x + identity  # Residual connection
            x = F.max_pool1d(x, kernel_size=2, stride=2)
        
        # Temporal attention
        if self.use_attention:
            x = self.attention(x)
        
        # Global pooling and classification
        x = self.global_pool(x)  # (batch_size, hidden_dims[-1], 1)
        x = x.squeeze(-1)        # (batch_size, hidden_dims[-1])
        x = self.dropout(x)
        x = self.classifier(x)   # (batch_size, 1)
        
        return x
    
    def compute_loss(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute binary cross-entropy loss"""
        return F.binary_cross_entropy(predictions.squeeze(), targets.float())
    
    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract feature representations for visualization/analysis"""
        
        # Forward through conv layers
        for conv, bn, residual in zip(self.conv_layers, self.batch_norms, self.residual_layers):
            identity = residual(x)
            x = conv(x)
            x = bn(x)
            x = F.relu(x)
            x = x + identity
            x = F.max_pool1d(x, kernel_size=2, stride=2)
        
        # Apply attention if used
        if self.use_attention:
            x = self.attention(x)
        
        # Global pooling
        features = self.global_pool(x).squeeze(-1)
        return features


class TemporalAttention(nn.Module):
    """Temporal attention mechanism for time-series data"""
    
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.attention = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim // 4, kernel_size=1),
            nn.ReLU(),
            nn.Conv1d(hidden_dim // 4, 1, kernel_size=1),
            nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply temporal attention
        Args:
            x: Input of shape (batch_size, hidden_dim, sequence_length)
        Returns:
            Attended features of same shape
        """
        attention_weights = self.attention(x)  # (batch_size, 1, sequence_length)
        attended = x * attention_weights       # Element-wise multiplication
        return attended


# Example configuration
DEFAULT_CONFIG = {
    'model_name': 'sensor_anomaly_cnn',
    'input_channels': 4,      # 4 FBG sensors
    'sequence_length': 1024,  # 1024 time steps
    'hidden_dims': [64, 128, 256, 128],
    'kernel_sizes': [7, 5, 3, 3],
    'dropout_rate': 0.2,
    'use_attention': True,
    'anomaly_threshold': 0.5,
    'device': 'cuda'
}


if __name__ == "__main__":
    # Test the model
    config = DEFAULT_CONFIG
    model = SensorAnomalyCNN(config)
    
    # Create dummy input
    batch_size = 32
    x = torch.randn(batch_size, config['input_channels'], config['sequence_length'])
    
    # Forward pass
    output = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Model summary: {model.get_model_summary()}")
    
    # Test anomaly detection
    scores, predictions = model.detect_anomalies(x)
    print(f"Anomaly scores shape: {scores.shape}")
    print(f"Binary predictions shape: {predictions.shape}")