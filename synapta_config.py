#!/usr/bin/env python3
"""
🧠 Synapta Configuration Management
Central configuration for the intelligent aircraft health monitoring platform
"""

from dataclasses import dataclass
from typing import Dict, List, Optional
from pathlib import Path
import os

@dataclass
class SynapSenseConfig:
    """Configuration for SynapSense anomaly detection module"""
    model_type: str = "cnn_1d"
    input_channels: int = 17
    sequence_length: int = 100
    hidden_dims: List[int] = None
    dropout_rate: float = 0.2
    learning_rate: float = 0.001
    batch_size: int = 64
    num_epochs: int = 100
    anomaly_threshold: float = 0.8
    
    def __post_init__(self):
        if self.hidden_dims is None:
            self.hidden_dims = [64, 128, 64]

@dataclass
class SynapVisionConfig:
    """Configuration for SynapVision damage detection module"""
    model_type: str = "cnn_2d"
    input_channels: int = 1
    image_size: tuple = (256, 256)
    hidden_dims: List[int] = None
    dropout_rate: float = 0.2
    learning_rate: float = 0.0005
    batch_size: int = 32
    num_epochs: int = 150
    damage_threshold: float = 0.5
    
    def __post_init__(self):
        if self.hidden_dims is None:
            self.hidden_dims = [32, 64, 128]

@dataclass
class SynapPredictConfig:
    """Configuration for SynapPredict prognostics module"""
    model_type: str = "lstm"
    input_size: int = 21
    hidden_size: int = 64
    num_layers: int = 2
    sequence_length: int = 30
    dropout_rate: float = 0.2
    learning_rate: float = 0.001
    batch_size: int = 128
    num_epochs: int = 200
    rul_warning_threshold: int = 50

@dataclass
class DataConfig:
    """Data processing configuration"""
    data_root: Path = Path("data")
    external_path: Path = Path("data/external")
    processed_path: Path = Path("data/processed")
    models_path: Path = Path("models")
    
    # Dataset limits for processing
    max_flight_files: int = 100
    max_thermal_images: int = 300
    max_cscan_images: int = 500
    max_turbofan_units: int = 50
    
    # Data validation
    min_sensor_channels: int = 8
    min_sequence_length: int = 50
    max_missing_ratio: float = 0.1
    
    # Processing parameters
    train_split: float = 0.8
    validation_split: float = 0.2
    random_seed: int = 42

@dataclass
class ProductionConfig:
    """Production deployment configuration"""
    # API settings
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_workers: int = 4
    
    # Database settings
    database_url: str = "postgresql://synapta:synapta@localhost:5432/synapta"
    redis_url: str = "redis://localhost:6379"
    
    # Kafka settings
    kafka_bootstrap_servers: str = "localhost:9092"
    kafka_topic_sensors: str = "synapta-sensors"
    kafka_topic_alerts: str = "synapta-alerts"
    
    # Monitoring
    prometheus_port: int = 9090
    grafana_port: int = 3000
    
    # Security
    jwt_secret_key: str = "synapta-secret-key-change-in-production"
    jwt_algorithm: str = "HS256"
    jwt_expiration_hours: int = 24
    
    # Performance
    max_concurrent_requests: int = 100
    request_timeout_seconds: int = 30
    model_cache_size: int = 10

@dataclass
class SynaptaConfig:
    """Main Synapta configuration"""
    # Module configurations
    synapsense: SynapSenseConfig = None
    synapvision: SynapVisionConfig = None
    synappredict: SynapPredictConfig = None
    
    # System configurations
    data: DataConfig = None
    production: ProductionConfig = None
    
    # Global settings
    device: str = "auto"  # auto, cpu, cuda
    log_level: str = "INFO"
    log_file: str = "synapta.log"
    
    # Neural network settings
    use_mixed_precision: bool = True
    gradient_clipping: float = 1.0
    early_stopping_patience: int = 10
    
    # Deployment settings
    deployment_mode: str = "development"  # development, staging, production
    enable_monitoring: bool = True
    enable_alerts: bool = True
    
    def __post_init__(self):
        if self.synapsense is None:
            self.synapsense = SynapSenseConfig()
        if self.synapvision is None:
            self.synapvision = SynapVisionConfig()
        if self.synappredict is None:
            self.synappredict = SynapPredictConfig()
        if self.data is None:
            self.data = DataConfig()
        if self.production is None:
            self.production = ProductionConfig()
    
    @classmethod
    def from_env(cls) -> 'SynaptaConfig':
        """Create configuration from environment variables"""
        config = cls()
        
        # Override with environment variables
        if os.getenv("SYNAPTA_DEVICE"):
            config.device = os.getenv("SYNAPTA_DEVICE")
        
        if os.getenv("SYNAPTA_LOG_LEVEL"):
            config.log_level = os.getenv("SYNAPTA_LOG_LEVEL")
        
        if os.getenv("SYNAPTA_DEPLOYMENT_MODE"):
            config.deployment_mode = os.getenv("SYNAPTA_DEPLOYMENT_MODE")
        
        # Production overrides
        if os.getenv("DATABASE_URL"):
            config.production.database_url = os.getenv("DATABASE_URL")
        
        if os.getenv("REDIS_URL"):
            config.production.redis_url = os.getenv("REDIS_URL")
        
        if os.getenv("KAFKA_BOOTSTRAP_SERVERS"):
            config.production.kafka_bootstrap_servers = os.getenv("KAFKA_BOOTSTRAP_SERVERS")
        
        return config
    
    def get_device(self) -> str:
        """Get the appropriate device for training/inference"""
        if self.device == "auto":
            try:
                import torch
                return "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                return "cpu"
        return self.device
    
    def create_directories(self):
        """Create necessary directories"""
        directories = [
            self.data.data_root,
            self.data.external_path,
            self.data.processed_path,
            self.data.models_path,
            self.data.processed_path / "sensor_data",
            self.data.processed_path / "images" / "thermographic",
            self.data.processed_path / "images" / "ultrasonic",
            self.data.processed_path / "nasa_data" / "turbofan",
            self.data.models_path / "synapsense",
            self.data.models_path / "synapvision",
            self.data.models_path / "synappredict"
        ]
        
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)

# Global configuration instance
synapta_config = SynaptaConfig.from_env()

# Configuration presets for different environments
DEVELOPMENT_CONFIG = SynaptaConfig(
    deployment_mode="development",
    log_level="DEBUG",
    enable_monitoring=False,
    synapsense=SynapSenseConfig(num_epochs=30),
    synapvision=SynapVisionConfig(num_epochs=50),
    synappredict=SynapPredictConfig(num_epochs=100)
)

PRODUCTION_CONFIG = SynaptaConfig(
    deployment_mode="production",
    log_level="INFO",
    enable_monitoring=True,
    enable_alerts=True,
    use_mixed_precision=True,
    synapsense=SynapSenseConfig(num_epochs=200),
    synapvision=SynapVisionConfig(num_epochs=300),
    synappredict=SynapPredictConfig(num_epochs=500)
)

AIRBUS_CONFIG = SynaptaConfig(
    deployment_mode="production",
    log_level="INFO",
    enable_monitoring=True,
    enable_alerts=True,
    use_mixed_precision=True,
    synapsense=SynapSenseConfig(
        num_epochs=500,
        batch_size=128,
        learning_rate=0.0005,
        anomaly_threshold=0.9
    ),
    synapvision=SynapVisionConfig(
        num_epochs=800,
        batch_size=64,
        learning_rate=0.0001,
        damage_threshold=0.3
    ),
    synappredict=SynapPredictConfig(
        num_epochs=1000,
        batch_size=256,
        learning_rate=0.0005,
        rul_warning_threshold=100
    ),
    production=ProductionConfig(
        api_workers=16,
        max_concurrent_requests=1000,
        request_timeout_seconds=60
    )
)

def get_config(preset: str = "default") -> SynaptaConfig:
    """Get configuration by preset name"""
    presets = {
        "default": synapta_config,
        "development": DEVELOPMENT_CONFIG,
        "production": PRODUCTION_CONFIG,
        "airbus": AIRBUS_CONFIG
    }
    
    return presets.get(preset, synapta_config)

def print_config_summary(config: SynaptaConfig):
    """Print configuration summary"""
    print("🧠 Synapta Configuration Summary")
    print("=" * 50)
    print(f"Deployment Mode: {config.deployment_mode}")
    print(f"Device: {config.get_device()}")
    print(f"Log Level: {config.log_level}")
    print(f"Monitoring: {'Enabled' if config.enable_monitoring else 'Disabled'}")
    print(f"Alerts: {'Enabled' if config.enable_alerts else 'Disabled'}")
    print()
    print("Neural Modules:")
    print(f"  🔍 SynapSense: {config.synapsense.num_epochs} epochs, batch {config.synapsense.batch_size}")
    print(f"  👁️ SynapVision: {config.synapvision.num_epochs} epochs, batch {config.synapvision.batch_size}")
    print(f"  🔮 SynapPredict: {config.synappredict.num_epochs} epochs, batch {config.synappredict.batch_size}")
    print("=" * 50)

if __name__ == "__main__":
    # Demo configuration usage
    print_config_summary(synapta_config)
    print()
    print("Available presets: development, production, airbus")