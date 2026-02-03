"""
Base model class for DeepSHM framework
Provides common functionality for all model modules
"""

import torch
import torch.nn as nn
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, Tuple
import numpy as np
from pathlib import Path
import json


class BaseModel(nn.Module, ABC):
    """
    Abstract base class for all DeepSHM models
    Provides common functionality for training, evaluation, and explainability
    """
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self.config = config
        self.model_name = config.get('model_name', 'base_model')
        self.device = torch.device(config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu'))
        
    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass - must be implemented by subclasses"""
        pass
    
    @abstractmethod
    def compute_loss(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute loss - must be implemented by subclasses"""
        pass
    
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Make predictions with the model"""
        self.eval()
        with torch.no_grad():
            return self.forward(x)
    
    def predict_with_uncertainty(self, x: torch.Tensor, n_samples: int = 100) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Make predictions with uncertainty estimation using Monte Carlo Dropout
        Returns: (mean_predictions, uncertainty_estimates)
        """
        self.train()  # Enable dropout
        predictions = []
        
        with torch.no_grad():
            for _ in range(n_samples):
                pred = self.forward(x)
                predictions.append(pred)
        
        predictions = torch.stack(predictions)
        mean_pred = predictions.mean(dim=0)
        uncertainty = predictions.std(dim=0)
        
        self.eval()
        return mean_pred, uncertainty
    
    def save_model(self, filepath: Path):
        """Save model state and configuration"""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        # Save model state
        torch.save({
            'model_state_dict': self.state_dict(),
            'config': self.config,
            'model_name': self.model_name
        }, filepath)
        
        # Save config as JSON for easy inspection
        config_path = filepath.with_suffix('.json')
        with open(config_path, 'w') as f:
            json.dump(self.config, f, indent=2)
    
    @classmethod
    def load_model(cls, filepath: Path):
        """Load model from saved state"""
        checkpoint = torch.load(filepath, map_location='cpu')
        model = cls(checkpoint['config'])
        model.load_state_dict(checkpoint['model_state_dict'])
        return model
    
    def get_model_summary(self) -> Dict[str, Any]:
        """Get model summary statistics"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            'model_name': self.model_name,
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'device': str(self.device),
            'config': self.config
        }
    
    def explain_prediction(self, x: torch.Tensor, method: str = 'gradcam') -> np.ndarray:
        """
        Generate explanation for model prediction
        To be implemented by specific model types
        """
        raise NotImplementedError("Explanation method not implemented for this model type")


class AnomalyDetectionModel(BaseModel):
    """Base class for anomaly detection models"""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.threshold = config.get('anomaly_threshold', 0.5)
    
    def detect_anomalies(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Detect anomalies in input data
        Returns: (anomaly_scores, binary_predictions)
        """
        scores = self.predict(x)
        predictions = (scores > self.threshold).float()
        return scores, predictions


class DamageLocalizationModel(BaseModel):
    """Base class for damage localization models"""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.num_classes = config.get('num_classes', 2)  # background + damage
    
    def segment_damage(self, x: torch.Tensor) -> torch.Tensor:
        """Segment damage regions in input images"""
        return self.predict(x)


class PrognosticsModel(BaseModel):
    """Base class for prognostics/RUL prediction models"""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.max_rul = config.get('max_rul', 1000)  # Maximum RUL in cycles
    
    def predict_rul(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Predict Remaining Useful Life with uncertainty
        Returns: (rul_predictions, uncertainty_estimates)
        """
        return self.predict_with_uncertainty(x)