"""
Production Anomaly Detection Service
Real-time anomaly detection with model versioning, A/B testing,
and performance monitoring
"""

import asyncio
import logging
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime, timedelta
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
import joblib
import json

from ..models.production_models import ProductionAnomalyCNN
from ..utils.model_manager import ModelManager
from ..utils.preprocessing import SensorDataPreprocessor
from ..utils.monitoring import ModelPerformanceMonitor

logger = logging.getLogger(__name__)


@dataclass
class AnomalyResult:
    """Anomaly detection result"""
    is_anomaly: bool
    confidence: float
    anomaly_type: str
    severity: str
    affected_sensors: List[str]
    raw_scores: Dict[str, float]
    model_version: str
    processing_time_ms: float
    explanation: Optional[Dict[str, Any]] = None


@dataclass
class ModelMetrics:
    """Model performance metrics"""
    inference_time_ms: float
    memory_usage_mb: float
    cpu_usage_percent: float
    throughput_samples_per_sec: float
    accuracy: Optional[float] = None
    false_positive_rate: Optional[float] = None


class AnomalyDetectionService:
    """
    Production-grade anomaly detection service with:
    - Model versioning and A/B testing
    - Real-time performance monitoring
    - Automatic model retraining triggers
    - Explainable AI integration
    """
    
    def __init__(self, config_path: Optional[str] = None):
        self.config = self._load_config(config_path)
        self.model_manager = ModelManager()
        self.preprocessor = SensorDataPreprocessor()
        self.performance_monitor = ModelPerformanceMonitor()
        
        # Model instances
        self.primary_model = None
        self.shadow_model = None  # For A/B testing
        self.model_metadata = {}
        
        # Performance tracking
        self.inference_count = 0
        self.total_inference_time = 0.0
        self.recent_predictions = []
        
        # Thresholds and configuration
        self.anomaly_threshold = self.config.get('anomaly_threshold', 0.75)
        self.severity_thresholds = self.config.get('severity_thresholds', {
            'low': 0.3,
            'medium': 0.6,
            'high': 0.8,
            'critical': 0.95
        })
        
        logger.info("Anomaly Detection Service initialized")
    
    def _load_config(self, config_path: Optional[str]) -> Dict[str, Any]:
        """Load service configuration"""
        default_config = {
            'model_path': '/models/anomaly_cnn_v2.1.pth',
            'shadow_model_path': '/models/anomaly_cnn_v2.2.pth',
            'anomaly_threshold': 0.75,
            'batch_size': 64,
            'max_inference_time_ms': 100,
            'enable_ab_testing': True,
            'ab_testing_ratio': 0.1,  # 10% traffic to shadow model
            'enable_explanations': True,
            'performance_monitoring': True,
            'auto_retrain_threshold': 0.85  # Retrain if accuracy drops below 85%
        }
        
        if config_path and Path(config_path).exists():
            with open(config_path, 'r') as f:
                user_config = json.load(f)
                default_config.update(user_config)
        
        return default_config
    
    async def load_model(self):
        """Load primary and shadow models"""
        try:
            # Load primary model
            self.primary_model = await self.model_manager.load_model(
                self.config['model_path'],
                model_class=ProductionAnomalyCNN
            )
            
            self.model_metadata['primary'] = {
                'version': self.primary_model.version,
                'loaded_at': datetime.utcnow(),
                'path': self.config['model_path']
            }
            
            # Load shadow model for A/B testing
            if self.config.get('enable_ab_testing') and self.config.get('shadow_model_path'):
                try:
                    self.shadow_model = await self.model_manager.load_model(
                        self.config['shadow_model_path'],
                        model_class=ProductionAnomalyCNN
                    )
                    
                    self.model_metadata['shadow'] = {
                        'version': self.shadow_model.version,
                        'loaded_at': datetime.utcnow(),
                        'path': self.config['shadow_model_path']
                    }
                    
                    logger.info("Shadow model loaded for A/B testing")
                    
                except Exception as e:
                    logger.warning(f"Failed to load shadow model: {e}")
                    self.shadow_model = None
            
            logger.info(f"Primary model loaded: {self.model_metadata['primary']['version']}")
            
        except Exception as e:
            logger.error(f"Failed to load anomaly detection model: {e}")
            raise
    
    async def detect_anomalies(
        self, 
        aircraft_id: int, 
        sensor_data: Dict[str, float],
        flight_id: Optional[str] = None
    ) -> AnomalyResult:
        """
        Detect anomalies in real-time sensor data
        
        Args:
            aircraft_id: Aircraft identifier
            sensor_data: Dictionary of sensor_id -> value
            flight_id: Optional flight identifier
            
        Returns:
            AnomalyResult with detection results
        """
        start_time = datetime.utcnow()
        
        try:
            # Validate input
            if not sensor_data:
                raise ValueError("Empty sensor data")
            
            # Preprocess data
            processed_data = await self.preprocessor.process_realtime_data(
                sensor_data, aircraft_id
            )
            
            # Choose model (A/B testing)
            model_to_use = self._select_model()
            model_name = "shadow" if model_to_use == self.shadow_model else "primary"
            
            # Run inference
            anomaly_result = await self._run_inference(
                model_to_use, processed_data, model_name
            )
            
            # Calculate processing time
            processing_time = (datetime.utcnow() - start_time).total_seconds() * 1000
            anomaly_result.processing_time_ms = processing_time
            
            # Update performance metrics
            await self._update_performance_metrics(processing_time, model_name)
            
            # Generate explanations if enabled
            if self.config.get('enable_explanations') and anomaly_result.is_anomaly:
                anomaly_result.explanation = await self._generate_explanation(
                    model_to_use, processed_data, anomaly_result
                )
            
            # Log result
            logger.info(
                f"Anomaly detection completed - Aircraft: {aircraft_id}, "
                f"Anomaly: {anomaly_result.is_anomaly}, "
                f"Confidence: {anomaly_result.confidence:.3f}, "
                f"Time: {processing_time:.1f}ms"
            )
            
            return anomaly_result
            
        except Exception as e:
            logger.error(f"Anomaly detection failed: {e}")
            # Return safe default
            return AnomalyResult(
                is_anomaly=False,
                confidence=0.0,
                anomaly_type="detection_error",
                severity="unknown",
                affected_sensors=[],
                raw_scores={},
                model_version="error",
                processing_time_ms=(datetime.utcnow() - start_time).total_seconds() * 1000
            )
    
    def _select_model(self) -> torch.nn.Module:
        """Select model for inference (A/B testing)"""
        if (self.shadow_model is not None and 
            self.config.get('enable_ab_testing') and
            np.random.random() < self.config.get('ab_testing_ratio', 0.1)):
            return self.shadow_model
        return self.primary_model
    
    async def _run_inference(
        self, 
        model: torch.nn.Module, 
        data: torch.Tensor,
        model_name: str
    ) -> AnomalyResult:
        """Run model inference"""
        
        model.eval()
        with torch.no_grad():
            # Forward pass
            outputs = model(data)
            
            # Get anomaly scores
            if isinstance(outputs, dict):
                anomaly_scores = outputs['anomaly_scores']
                sensor_contributions = outputs.get('sensor_contributions', {})
            else:
                anomaly_scores = outputs
                sensor_contributions = {}
            
            # Convert to probabilities
            probabilities = torch.sigmoid(anomaly_scores)
            max_prob = torch.max(probabilities).item()
            
            # Determine if anomaly
            is_anomaly = max_prob > self.anomaly_threshold
            
            # Classify anomaly type and severity
            anomaly_type = self._classify_anomaly_type(probabilities, sensor_contributions)
            severity = self._determine_severity(max_prob)
            
            # Identify affected sensors
            affected_sensors = self._identify_affected_sensors(
                probabilities, sensor_contributions
            )
            
            return AnomalyResult(
                is_anomaly=is_anomaly,
                confidence=max_prob,
                anomaly_type=anomaly_type,
                severity=severity,
                affected_sensors=affected_sensors,
                raw_scores={f"score_{i}": score.item() for i, score in enumerate(probabilities)},
                model_version=self.model_metadata.get(model_name, {}).get('version', 'unknown'),
                processing_time_ms=0.0  # Will be set by caller
            )
    
    def _classify_anomaly_type(
        self, 
        probabilities: torch.Tensor, 
        sensor_contributions: Dict[str, float]
    ) -> str:
        """Classify the type of anomaly based on patterns"""
        
        # Simple rule-based classification
        # In production, this could be a separate ML model
        
        max_prob = torch.max(probabilities).item()
        
        if max_prob < 0.3:
            return "normal"
        elif max_prob < 0.6:
            return "sensor_drift"
        elif max_prob < 0.8:
            # Check sensor patterns
            if len(sensor_contributions) > 2:
                return "impact_damage"
            else:
                return "crack_propagation"
        else:
            return "delamination"
    
    def _determine_severity(self, confidence: float) -> str:
        """Determine severity level based on confidence"""
        thresholds = self.severity_thresholds
        
        if confidence >= thresholds['critical']:
            return "critical"
        elif confidence >= thresholds['high']:
            return "high"
        elif confidence >= thresholds['medium']:
            return "medium"
        elif confidence >= thresholds['low']:
            return "low"
        else:
            return "normal"
    
    def _identify_affected_sensors(
        self, 
        probabilities: torch.Tensor,
        sensor_contributions: Dict[str, float]
    ) -> List[str]:
        """Identify which sensors are most affected"""
        
        affected = []
        
        # Use sensor contributions if available
        if sensor_contributions:
            # Sort by contribution and take top contributors
            sorted_sensors = sorted(
                sensor_contributions.items(), 
                key=lambda x: x[1], 
                reverse=True
            )
            
            # Take sensors with contribution > threshold
            threshold = 0.1
            affected = [
                sensor_id for sensor_id, contrib in sorted_sensors 
                if contrib > threshold
            ]
        else:
            # Fallback: use probability distribution
            prob_array = probabilities.cpu().numpy()
            high_prob_indices = np.where(prob_array > 0.5)[0]
            affected = [f"sensor_{i}" for i in high_prob_indices]
        
        return affected[:5]  # Limit to top 5 sensors
    
    async def _generate_explanation(
        self, 
        model: torch.nn.Module,
        data: torch.Tensor,
        result: AnomalyResult
    ) -> Dict[str, Any]:
        """Generate explanation for the anomaly detection"""
        
        try:
            # Use Grad-CAM or similar technique
            explanation = await self._compute_gradcam(model, data)
            
            return {
                "method": "grad_cam",
                "feature_importance": explanation.get("feature_importance", {}),
                "temporal_attention": explanation.get("temporal_attention", []),
                "confidence_intervals": explanation.get("confidence_intervals", {}),
                "similar_cases": await self._find_similar_cases(result)
            }
            
        except Exception as e:
            logger.warning(f"Failed to generate explanation: {e}")
            return {"error": "Explanation generation failed"}
    
    async def _compute_gradcam(self, model: torch.nn.Module, data: torch.Tensor) -> Dict[str, Any]:
        """Compute Grad-CAM explanation"""
        # Simplified Grad-CAM implementation
        # In production, use libraries like Captum
        
        model.eval()
        data.requires_grad_(True)
        
        # Forward pass
        outputs = model(data)
        if isinstance(outputs, dict):
            target_output = outputs['anomaly_scores']
        else:
            target_output = outputs
        
        # Backward pass
        target_output.backward(torch.ones_like(target_output))
        
        # Get gradients
        gradients = data.grad.abs().mean(dim=0)  # Average over batch
        
        return {
            "feature_importance": {
                f"sensor_{i}": grad.item() 
                for i, grad in enumerate(gradients)
            },
            "temporal_attention": gradients.cpu().numpy().tolist()
        }
    
    async def _find_similar_cases(self, result: AnomalyResult) -> List[Dict[str, Any]]:
        """Find similar historical cases"""
        # In production, this would query a vector database
        # or use similarity search on historical anomalies
        
        return [
            {
                "case_id": "CASE_001",
                "similarity": 0.85,
                "outcome": "Maintenance performed",
                "resolution_time": "2 days"
            }
        ]
    
    async def _update_performance_metrics(self, processing_time: float, model_name: str):
        """Update performance monitoring metrics"""
        
        self.inference_count += 1
        self.total_inference_time += processing_time
        
        # Calculate metrics
        avg_inference_time = self.total_inference_time / self.inference_count
        
        # Check performance thresholds
        max_inference_time = self.config.get('max_inference_time_ms', 100)
        if processing_time > max_inference_time:
            logger.warning(
                f"Inference time exceeded threshold: {processing_time:.1f}ms > {max_inference_time}ms"
            )
        
        # Update performance monitor
        await self.performance_monitor.record_inference(
            model_name=model_name,
            inference_time_ms=processing_time,
            timestamp=datetime.utcnow()
        )
    
    async def get_model_performance(self) -> Dict[str, ModelMetrics]:
        """Get current model performance metrics"""
        
        metrics = {}
        
        for model_name in ['primary', 'shadow']:
            if model_name in self.model_metadata:
                perf_data = await self.performance_monitor.get_metrics(model_name)
                
                metrics[model_name] = ModelMetrics(
                    inference_time_ms=perf_data.get('avg_inference_time_ms', 0.0),
                    memory_usage_mb=perf_data.get('memory_usage_mb', 0.0),
                    cpu_usage_percent=perf_data.get('cpu_usage_percent', 0.0),
                    throughput_samples_per_sec=perf_data.get('throughput', 0.0),
                    accuracy=perf_data.get('accuracy'),
                    false_positive_rate=perf_data.get('false_positive_rate')
                )
        
        return metrics
    
    async def update_model(self, new_model_path: str, model_type: str = "primary"):
        """Hot-swap model without downtime"""
        
        try:
            # Load new model
            new_model = await self.model_manager.load_model(
                new_model_path,
                model_class=ProductionAnomalyCNN
            )
            
            # Validate new model
            await self._validate_model(new_model)
            
            # Swap models
            if model_type == "primary":
                old_model = self.primary_model
                self.primary_model = new_model
            else:
                old_model = self.shadow_model
                self.shadow_model = new_model
            
            # Update metadata
            self.model_metadata[model_type] = {
                'version': new_model.version,
                'loaded_at': datetime.utcnow(),
                'path': new_model_path
            }
            
            logger.info(f"Model updated successfully: {model_type} -> {new_model.version}")
            
            # Clean up old model
            if old_model:
                del old_model
                torch.cuda.empty_cache()
            
        except Exception as e:
            logger.error(f"Failed to update model: {e}")
            raise
    
    async def _validate_model(self, model: torch.nn.Module):
        """Validate new model before deployment"""
        
        # Create dummy input
        dummy_input = torch.randn(1, 4, 1024)  # Batch, channels, sequence
        
        try:
            # Test inference
            model.eval()
            with torch.no_grad():
                output = model(dummy_input)
            
            # Validate output shape and type
            if isinstance(output, dict):
                assert 'anomaly_scores' in output
            else:
                assert output.shape[0] == 1  # Batch size
            
            logger.info("Model validation passed")
            
        except Exception as e:
            logger.error(f"Model validation failed: {e}")
            raise ValueError(f"Invalid model: {e}")
    
    async def get_health_status(self) -> Dict[str, Any]:
        """Get service health status"""
        
        return {
            "status": "healthy" if self.primary_model is not None else "unhealthy",
            "models_loaded": {
                "primary": self.primary_model is not None,
                "shadow": self.shadow_model is not None
            },
            "model_metadata": self.model_metadata,
            "inference_count": self.inference_count,
            "avg_inference_time_ms": (
                self.total_inference_time / self.inference_count 
                if self.inference_count > 0 else 0.0
            ),
            "config": {
                "anomaly_threshold": self.anomaly_threshold,
                "ab_testing_enabled": self.config.get('enable_ab_testing', False)
            }
        }