"""
Production Model Training Pipeline for DeepSHM
Trains production-ready models using real aircraft data
with MLOps best practices, model versioning, and automated validation
"""

import asyncio
import logging
from typing import Dict, List, Optional, Tuple, Any, Union
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import pandas as pd
from datetime import datetime
import json
import mlflow
import mlflow.pytorch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
import wandb
from dataclasses import dataclass

from ..models.production_models import (
    ProductionAnomalyCNN, 
    ProductionDamageUNet, 
    ProductionPrognosticsLSTM
)
from ..data.real_data_pipeline import create_data_pipeline
from ..utils.model_validation import ModelValidator
from ..utils.monitoring import TrainingMonitor
from ..config.config_manager import get_config_manager

logger = logging.getLogger(__name__)


@dataclass
class TrainingConfig:
    """Training configuration"""
    model_type: str
    dataset_name: str
    batch_size: int = 32
    learning_rate: float = 0.001
    num_epochs: int = 100
    early_stopping_patience: int = 10
    validation_split: float = 0.2
    device: str = "cuda"
    mixed_precision: bool = True
    gradient_clipping: float = 1.0
    weight_decay: float = 1e-5
    scheduler_type: str = "cosine"
    warmup_epochs: int = 5


@dataclass
class TrainingResult:
    """Training result summary"""
    model_name: str
    dataset_name: str
    final_train_loss: float
    final_val_loss: float
    best_val_metric: float
    training_time: float
    model_path: Path
    metrics: Dict[str, float]
    model_version: str


class RealDataset(Dataset):
    """Dataset wrapper for real aircraft data"""
    
    def __init__(self, data_path: Path, dataset_type: str, transform=None):
        self.data_path = data_path
        self.dataset_type = dataset_type
        self.transform = transform
        
        # Load data based on type
        if dataset_type == "sensor_timeseries":
            self.data, self.labels = self._load_sensor_data()
        elif dataset_type == "thermographic":
            self.data, self.labels = self._load_image_data()
        elif dataset_type == "ultrasonic":
            self.data, self.labels = self._load_image_data()
        elif dataset_type == "nasa_turbofan":
            self.data, self.labels = self._load_nasa_data()
        else:
            raise ValueError(f"Unknown dataset type: {dataset_type}")
    
    def _load_sensor_data(self):
        """Load sensor time-series data"""
        data_file = self.data_path / "sequences_train.npz"
        if not data_file.exists():
            raise FileNotFoundError(f"Sensor data not found: {data_file}")
        
        npz_data = np.load(data_file)
        return npz_data['sequences'], npz_data['labels']
    
    def _load_image_data(self):
        """Load image data (thermal or ultrasonic)"""
        if self.dataset_type == "thermographic":
            data_file = self.data_path / "thermal_train.npz"
        else:
            data_file = self.data_path / "cscan_train.npz"
        
        if not data_file.exists():
            raise FileNotFoundError(f"Image data not found: {data_file}")
        
        npz_data = np.load(data_file, allow_pickle=True)
        images = npz_data['images']
        labels = npz_data.get('labels', np.zeros(len(images)))  # Default to no damage
        
        return images, labels
    
    def _load_nasa_data(self):
        """Load NASA prognostics data"""
        data_file = self.data_path / "turbofan_sequences.npz"
        if not data_file.exists():
            raise FileNotFoundError(f"NASA data not found: {data_file}")
        
        npz_data = np.load(data_file)
        return npz_data['sequences'], npz_data['targets']
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        sample = self.data[idx]
        label = self.labels[idx]
        
        if self.transform:
            sample = self.transform(sample)
        
        return torch.FloatTensor(sample), torch.FloatTensor([label])


class ProductionTrainer:
    """
    Production model trainer with MLOps integration
    Handles real data training with monitoring, validation, and deployment
    """
    
    def __init__(self, config: TrainingConfig):
        self.config = config
        self.device = torch.device(config.device if torch.cuda.is_available() else "cpu")
        
        # MLOps setup
        self.experiment_name = f"deepshm_{config.model_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.model_version = f"v{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        # Initialize components
        self.model = None
        self.train_loader = None
        self.val_loader = None
        self.optimizer = None
        self.scheduler = None
        self.scaler = None
        
        # Monitoring
        self.training_monitor = TrainingMonitor()
        self.model_validator = ModelValidator()
        
        # Paths
        self.model_save_path = Path("models") / "production" / config.model_type
        self.model_save_path.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Initialized ProductionTrainer for {config.model_type}")
    
    async def setup_experiment(self):
        """Setup MLOps experiment tracking"""
        
        # MLflow setup
        mlflow.set_experiment(self.experiment_name)
        mlflow.start_run()
        
        # Log configuration
        mlflow.log_params({
            "model_type": self.config.model_type,
            "dataset_name": self.config.dataset_name,
            "batch_size": self.config.batch_size,
            "learning_rate": self.config.learning_rate,
            "num_epochs": self.config.num_epochs,
            "device": str(self.device)
        })
        
        # Weights & Biases setup (optional)
        if wandb.api.api_key:
            wandb.init(
                project="deepshm-production",
                name=self.experiment_name,
                config=self.config.__dict__
            )
        
        logger.info(f"Started experiment: {self.experiment_name}")
    
    async def load_data(self):
        """Load and prepare training data"""
        logger.info(f"Loading data for {self.config.dataset_name}")
        
        # Get data path based on dataset type
        data_root = Path("data/processed")
        
        if self.config.dataset_name == "sensor_timeseries":
            data_path = data_root / "sensor_data"
        elif self.config.dataset_name in ["thermographic", "ultrasonic"]:
            data_path = data_root / "images" / self.config.dataset_name
        elif self.config.dataset_name.startswith("nasa_"):
            nasa_type = self.config.dataset_name.split("_")[1]
            data_path = data_root / "nasa_data" / nasa_type
        else:
            raise ValueError(f"Unknown dataset: {self.config.dataset_name}")
        
        # Create datasets
        train_dataset = RealDataset(data_path, self.config.dataset_name)
        
        # Create validation dataset
        val_data_path = data_path
        if self.config.dataset_name == "sensor_timeseries":
            val_file = "sequences_val.npz"
        elif self.config.dataset_name == "thermographic":
            val_file = "thermal_validation.npz"
        elif self.config.dataset_name == "ultrasonic":
            val_file = "cscan_validation.npz"
        else:
            val_file = None
        
        if val_file and (val_data_path / val_file).exists():
            # Load separate validation data
            val_dataset = RealDataset(val_data_path, self.config.dataset_name + "_val")
        else:
            # Split training data
            train_size = int(0.8 * len(train_dataset))
            val_size = len(train_dataset) - train_size
            train_dataset, val_dataset = torch.utils.data.random_split(
                train_dataset, [train_size, val_size]
            )
        
        # Create data loaders
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=4,
            pin_memory=True
        )
        
        self.val_loader = DataLoader(
            val_dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )
        
        logger.info(f"Loaded {len(train_dataset)} training samples, {len(val_dataset)} validation samples")
    
    def create_model(self):
        """Create model based on configuration"""
        logger.info(f"Creating {self.config.model_type} model")
        
        if self.config.model_type == "anomaly_detection":
            # Get input dimensions from data
            sample_batch = next(iter(self.train_loader))
            input_shape = sample_batch[0].shape
            
            model_config = {
                'input_channels': input_shape[1] if len(input_shape) > 2 else input_shape[-1],
                'sequence_length': input_shape[2] if len(input_shape) > 2 else input_shape[1],
                'hidden_dims': [64, 128, 256, 128],
                'dropout_rate': 0.2,
                'version': self.model_version
            }
            
            self.model = ProductionAnomalyCNN(model_config)
            
        elif self.config.model_type == "damage_localization":
            # U-Net for image segmentation
            sample_batch = next(iter(self.train_loader))
            input_shape = sample_batch[0].shape
            
            model_config = {
                'input_channels': input_shape[1] if len(input_shape) == 4 else 1,
                'num_classes': 2,  # background + damage
                'version': self.model_version
            }
            
            self.model = ProductionDamageUNet(model_config)
            
        elif self.config.model_type == "prognostics":
            # LSTM for RUL prediction
            sample_batch = next(iter(self.train_loader))
            input_shape = sample_batch[0].shape
            
            model_config = {
                'input_size': input_shape[-1],
                'hidden_size': 128,
                'num_layers': 3,
                'dropout': 0.2,
                'version': self.model_version
            }
            
            self.model = ProductionPrognosticsLSTM(model_config)
        
        else:
            raise ValueError(f"Unknown model type: {self.config.model_type}")
        
        self.model.to(self.device)
        
        # Log model info
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        mlflow.log_params({
            "total_parameters": total_params,
            "trainable_parameters": trainable_params
        })
        
        logger.info(f"Created model with {total_params:,} parameters ({trainable_params:,} trainable)")
    
    def setup_training(self):
        """Setup optimizer, scheduler, and other training components"""
        
        # Optimizer
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay
        )
        
        # Learning rate scheduler
        if self.config.scheduler_type == "cosine":
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=self.config.num_epochs
            )
        elif self.config.scheduler_type == "plateau":
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode='min', patience=5, factor=0.5
            )
        
        # Mixed precision training
        if self.config.mixed_precision and torch.cuda.is_available():
            self.scaler = torch.cuda.amp.GradScaler()
        
        logger.info("Training setup completed")
    
    async def train_epoch(self, epoch: int) -> Tuple[float, Dict[str, float]]:
        """Train for one epoch"""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        for batch_idx, (data, targets) in enumerate(self.train_loader):
            data, targets = data.to(self.device), targets.to(self.device)
            
            self.optimizer.zero_grad()
            
            # Mixed precision forward pass
            if self.scaler:
                with torch.cuda.amp.autocast():
                    outputs = self.model(data)
                    loss = self.model.compute_loss(outputs, targets)
                
                self.scaler.scale(loss).backward()
                
                # Gradient clipping
                if self.config.gradient_clipping > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), 
                        self.config.gradient_clipping
                    )
                
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(data)
                loss = self.model.compute_loss(outputs, targets)
                loss.backward()
                
                # Gradient clipping
                if self.config.gradient_clipping > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), 
                        self.config.gradient_clipping
                    )
                
                self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            
            # Log batch metrics
            if batch_idx % 100 == 0:
                logger.info(f"Epoch {epoch}, Batch {batch_idx}/{len(self.train_loader)}, Loss: {loss.item():.4f}")
        
        avg_loss = total_loss / num_batches
        
        # Update learning rate
        if isinstance(self.scheduler, optim.lr_scheduler.CosineAnnealingLR):
            self.scheduler.step()
        
        return avg_loss, {"train_loss": avg_loss}
    
    async def validate_epoch(self, epoch: int) -> Tuple[float, Dict[str, float]]:
        """Validate for one epoch"""
        self.model.eval()
        total_loss = 0.0
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for data, targets in self.val_loader:
                data, targets = data.to(self.device), targets.to(self.device)
                
                outputs = self.model(data)
                loss = self.model.compute_loss(outputs, targets)
                
                total_loss += loss.item()
                
                # Collect predictions for metrics
                if self.config.model_type == "anomaly_detection":
                    predictions = torch.sigmoid(outputs) > 0.5
                elif self.config.model_type == "prognostics":
                    predictions = outputs
                else:
                    predictions = torch.argmax(outputs, dim=1)
                
                all_predictions.extend(predictions.cpu().numpy())
                all_targets.extend(targets.cpu().numpy())
        
        avg_loss = total_loss / len(self.val_loader)
        
        # Calculate metrics
        metrics = self._calculate_metrics(all_predictions, all_targets)
        metrics["val_loss"] = avg_loss
        
        # Update learning rate scheduler
        if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
            self.scheduler.step(avg_loss)
        
        return avg_loss, metrics
    
    def _calculate_metrics(self, predictions: List, targets: List) -> Dict[str, float]:
        """Calculate validation metrics"""
        predictions = np.array(predictions)
        targets = np.array(targets)
        
        metrics = {}
        
        if self.config.model_type == "anomaly_detection":
            # Binary classification metrics
            metrics["accuracy"] = accuracy_score(targets, predictions)
            precision, recall, f1, _ = precision_recall_fscore_support(
                targets, predictions, average='binary'
            )
            metrics["precision"] = precision
            metrics["recall"] = recall
            metrics["f1_score"] = f1
            
            # AUC if we have probabilities
            try:
                metrics["auc_roc"] = roc_auc_score(targets, predictions)
            except:
                pass
                
        elif self.config.model_type == "prognostics":
            # Regression metrics
            mse = np.mean((predictions - targets) ** 2)
            mae = np.mean(np.abs(predictions - targets))
            
            metrics["mse"] = mse
            metrics["mae"] = mae
            metrics["rmse"] = np.sqrt(mse)
            
            # Prognostics-specific metrics
            if np.std(targets) > 0:
                metrics["r2"] = 1 - (mse / np.var(targets))
        
        return metrics
    
    async def train(self) -> TrainingResult:
        """Main training loop"""
        logger.info("Starting training...")
        start_time = datetime.now()
        
        # Setup
        await self.setup_experiment()
        await self.load_data()
        self.create_model()
        self.setup_training()
        
        # Training variables
        best_val_metric = float('inf') if self.config.model_type == "prognostics" else 0.0
        patience_counter = 0
        training_history = {
            "train_losses": [],
            "val_losses": [],
            "val_metrics": []
        }
        
        # Training loop
        for epoch in range(self.config.num_epochs):
            logger.info(f"Epoch {epoch + 1}/{self.config.num_epochs}")
            
            # Train
            train_loss, train_metrics = await self.train_epoch(epoch)
            
            # Validate
            val_loss, val_metrics = await self.validate_epoch(epoch)
            
            # Log metrics
            mlflow.log_metrics({
                "train_loss": train_loss,
                "val_loss": val_loss,
                **val_metrics
            }, step=epoch)
            
            if wandb.run:
                wandb.log({
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    **val_metrics
                })
            
            # Save history
            training_history["train_losses"].append(train_loss)
            training_history["val_losses"].append(val_loss)
            training_history["val_metrics"].append(val_metrics)
            
            # Check for improvement
            current_metric = val_metrics.get("f1_score", val_metrics.get("mae", val_loss))
            is_better = (
                current_metric > best_val_metric if self.config.model_type != "prognostics"
                else current_metric < best_val_metric
            )
            
            if is_better:
                best_val_metric = current_metric
                patience_counter = 0
                
                # Save best model
                model_path = self.model_save_path / f"best_model_{self.model_version}.pth"
                torch.save({
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'config': self.config.__dict__,
                    'epoch': epoch,
                    'val_metric': best_val_metric,
                    'training_history': training_history
                }, model_path)
                
                logger.info(f"New best model saved: {current_metric:.4f}")
            else:
                patience_counter += 1
            
            # Early stopping
            if patience_counter >= self.config.early_stopping_patience:
                logger.info(f"Early stopping at epoch {epoch + 1}")
                break
            
            logger.info(f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, "
                       f"Best Metric: {best_val_metric:.4f}")
        
        # Training completed
        training_time = (datetime.now() - start_time).total_seconds()
        
        # Final model validation
        final_model_path = self.model_save_path / f"final_model_{self.model_version}.pth"
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'config': self.config.__dict__,
            'training_history': training_history,
            'model_version': self.model_version
        }, final_model_path)
        
        # Log model to MLflow
        mlflow.pytorch.log_model(
            self.model,
            "model",
            registered_model_name=f"deepshm_{self.config.model_type}"
        )
        
        # Validate model performance
        validation_results = await self.model_validator.validate_model(
            self.model, self.val_loader, self.device
        )
        
        # Create result
        result = TrainingResult(
            model_name=self.config.model_type,
            dataset_name=self.config.dataset_name,
            final_train_loss=training_history["train_losses"][-1],
            final_val_loss=training_history["val_losses"][-1],
            best_val_metric=best_val_metric,
            training_time=training_time,
            model_path=final_model_path,
            metrics=training_history["val_metrics"][-1],
            model_version=self.model_version
        )
        
        # Cleanup
        mlflow.end_run()
        if wandb.run:
            wandb.finish()
        
        logger.info(f"Training completed in {training_time:.2f} seconds")
        logger.info(f"Best validation metric: {best_val_metric:.4f}")
        
        return result


async def train_production_models():
    """Train all production models with real data"""
    
    # Training configurations
    configs = [
        TrainingConfig(
            model_type="anomaly_detection",
            dataset_name="sensor_timeseries",
            batch_size=64,
            learning_rate=0.001,
            num_epochs=100
        ),
        TrainingConfig(
            model_type="damage_localization",
            dataset_name="thermographic",
            batch_size=32,
            learning_rate=0.0005,
            num_epochs=150
        ),
        TrainingConfig(
            model_type="prognostics",
            dataset_name="nasa_turbofan",
            batch_size=128,
            learning_rate=0.002,
            num_epochs=200
        )
    ]
    
    results = []
    
    for config in configs:
        logger.info(f"Starting training for {config.model_type}")
        
        try:
            trainer = ProductionTrainer(config)
            result = await trainer.train()
            results.append(result)
            
            logger.info(f"Completed training {config.model_type}: "
                       f"Best metric: {result.best_val_metric:.4f}")
        
        except Exception as e:
            logger.error(f"Failed to train {config.model_type}: {e}")
    
    return results


if __name__ == "__main__":
    async def main():
        # Process data first
        pipeline = await create_data_pipeline()
        await pipeline.process_all_datasets()
        
        # Train models
        results = await train_production_models()
        
        print("Training completed!")
        for result in results:
            print(f"{result.model_name}: {result.best_val_metric:.4f} "
                  f"({result.training_time:.1f}s)")
    
    asyncio.run(main())