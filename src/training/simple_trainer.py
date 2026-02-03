"""
Simplified Model Training for DeepSHM
Trains models using real data with minimal dependencies
"""

import logging
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, TensorDataset
import pandas as pd
from datetime import datetime
from dataclasses import dataclass
from sklearn.metrics import accuracy_score, mean_absolute_error

logger = logging.getLogger(__name__)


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


class SimpleAnomalyCNN(nn.Module):
    """Simple CNN for anomaly detection"""
    
    def __init__(self, input_channels=8, sequence_length=100):
        super().__init__()
        
        self.conv1 = nn.Conv1d(input_channels, 64, kernel_size=7, padding=3)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=5, padding=2)
        self.conv3 = nn.Conv1d(128, 64, kernel_size=3, padding=1)
        
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(0.2)
        self.classifier = nn.Linear(64, 1)
        
    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        x = torch.relu(self.conv3(x))
        
        x = self.pool(x)
        x = x.squeeze(-1)
        x = self.dropout(x)
        x = torch.sigmoid(self.classifier(x))
        
        return x
    
    def compute_loss(self, predictions, targets):
        return nn.BCELoss()(predictions.squeeze(), targets.float())


class SimpleDamageCNN(nn.Module):
    """Simple CNN for damage detection in images"""
    
    def __init__(self, input_channels=1):
        super().__init__()
        
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(0.2)
        self.classifier = nn.Linear(128, 1)
        
    def forward(self, x):
        if len(x.shape) == 3:
            x = x.unsqueeze(1)  # Add channel dimension
        
        x = torch.relu(self.conv1(x))
        x = nn.MaxPool2d(2)(x)
        x = torch.relu(self.conv2(x))
        x = nn.MaxPool2d(2)(x)
        x = torch.relu(self.conv3(x))
        
        x = self.pool(x)
        x = x.squeeze(-1).squeeze(-1)
        x = self.dropout(x)
        x = torch.sigmoid(self.classifier(x))
        
        return x
    
    def compute_loss(self, predictions, targets):
        return nn.BCELoss()(predictions.squeeze(), targets.float())


class SimplePrognosticsLSTM(nn.Module):
    """Enhanced LSTM for RUL prediction"""
    
    def __init__(self, input_size=21, hidden_size=128):
        super().__init__()
        
        self.lstm1 = nn.LSTM(input_size, hidden_size, batch_first=True, dropout=0.2)
        self.lstm2 = nn.LSTM(hidden_size, hidden_size//2, batch_first=True, dropout=0.2)
        self.dropout = nn.Dropout(0.3)
        self.fc1 = nn.Linear(hidden_size//2, 32)
        self.fc2 = nn.Linear(32, 1)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        lstm_out1, _ = self.lstm1(x)
        lstm_out2, _ = self.lstm2(lstm_out1)
        last_output = lstm_out2[:, -1, :]  # Take last time step
        
        x = self.dropout(last_output)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        
        # Ensure positive RUL predictions
        x = torch.relu(x)
        
        return x
    
    def compute_loss(self, predictions, targets):
        # Use Huber loss for better robustness to outliers
        return nn.SmoothL1Loss()(predictions.squeeze(), targets.float())


class SimpleTrainer:
    """Simplified trainer for real data"""
    
    def __init__(self, model_type: str, dataset_name: str):
        self.model_type = model_type
        self.dataset_name = dataset_name
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Paths
        self.data_path = Path("data/processed")
        self.model_save_path = Path("models") / "simple"
        self.model_save_path.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Initialized SimpleTrainer for {model_type} on {dataset_name}")
        logger.info(f"Using device: {self.device}")
    
    def load_data(self) -> Tuple[DataLoader, DataLoader]:
        """Load training and validation data"""
        logger.info(f"Loading data for {self.dataset_name}")
        
        if self.dataset_name == "sensor_timeseries":
            return self._load_sensor_data()
        elif self.dataset_name == "thermographic":
            return self._load_image_data()
        elif self.dataset_name == "nasa_turbofan":
            return self._load_nasa_data()
        else:
            raise ValueError(f"Unknown dataset: {self.dataset_name}")
    
    def _load_sensor_data(self) -> Tuple[DataLoader, DataLoader]:
        """Load sensor sequence data"""
        train_file = self.data_path / "sensor_data" / "sequences_train.npz"
        val_file = self.data_path / "sensor_data" / "sequences_val.npz"
        
        if not train_file.exists():
            raise FileNotFoundError(f"Training data not found: {train_file}")
        
        # Load training data
        train_data = np.load(train_file)
        X_train = torch.FloatTensor(train_data['sequences']).transpose(1, 2)  # (N, C, L)
        y_train = torch.FloatTensor(train_data['labels'])
        
        # Load validation data
        if val_file.exists():
            val_data = np.load(val_file)
            X_val = torch.FloatTensor(val_data['sequences']).transpose(1, 2)
            y_val = torch.FloatTensor(val_data['labels'])
        else:
            # Split training data
            split_idx = int(0.8 * len(X_train))
            X_val = X_train[split_idx:]
            y_val = y_train[split_idx:]
            X_train = X_train[:split_idx]
            y_train = y_train[:split_idx]
        
        # Create data loaders
        train_dataset = TensorDataset(X_train, y_train)
        val_dataset = TensorDataset(X_val, y_val)
        
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
        
        logger.info(f"Loaded {len(train_dataset)} training samples, {len(val_dataset)} validation samples")
        return train_loader, val_loader
    
    def _load_image_data(self) -> Tuple[DataLoader, DataLoader]:
        """Load thermal image data"""
        train_file = self.data_path / "images" / "thermographic" / "thermal_train.npz"
        val_file = self.data_path / "images" / "thermographic" / "thermal_validation.npz"
        
        if not train_file.exists():
            raise FileNotFoundError(f"Training data not found: {train_file}")
        
        # Load training data
        train_data = np.load(train_file)
        X_train = torch.FloatTensor(train_data['images'])
        y_train = torch.FloatTensor(train_data['labels'])
        
        # Load validation data
        if val_file.exists():
            val_data = np.load(val_file)
            X_val = torch.FloatTensor(val_data['images'])
            y_val = torch.FloatTensor(val_data['labels'])
        else:
            # Split training data
            split_idx = int(0.8 * len(X_train))
            X_val = X_train[split_idx:]
            y_val = y_train[split_idx:]
            X_train = X_train[:split_idx]
            y_train = y_train[:split_idx]
        
        # Create data loaders
        train_dataset = TensorDataset(X_train, y_train)
        val_dataset = TensorDataset(X_val, y_val)
        
        train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
        
        logger.info(f"Loaded {len(train_dataset)} training images, {len(val_dataset)} validation images")
        return train_loader, val_loader
    
    def _load_nasa_data(self) -> Tuple[DataLoader, DataLoader]:
        """Load NASA turbofan data"""
        data_file = self.data_path / "nasa_data" / "turbofan" / "turbofan_sequences.npz"
        
        if not data_file.exists():
            raise FileNotFoundError(f"NASA data not found: {data_file}")
        
        # Load data
        data = np.load(data_file)
        X = torch.FloatTensor(data['sequences'])
        y = torch.FloatTensor(data['targets'])
        
        # Split data
        split_idx = int(0.8 * len(X))
        X_train, X_val = X[:split_idx], X[split_idx:]
        y_train, y_val = y[:split_idx], y[split_idx:]
        
        # Create data loaders
        train_dataset = TensorDataset(X_train, y_train)
        val_dataset = TensorDataset(X_val, y_val)
        
        train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
        
        logger.info(f"Loaded {len(train_dataset)} training sequences, {len(val_dataset)} validation sequences")
        return train_loader, val_loader
    
    def create_model(self, sample_batch):
        """Create model based on data shape"""
        if self.model_type == "anomaly_detection":
            input_shape = sample_batch[0].shape
            model = SimpleAnomalyCNN(
                input_channels=input_shape[1],
                sequence_length=input_shape[2]
            )
        elif self.model_type == "damage_detection":
            model = SimpleDamageCNN(input_channels=1)
        elif self.model_type == "prognostics":
            input_shape = sample_batch[0].shape
            model = SimplePrognosticsLSTM(
                input_size=input_shape[2],
                hidden_size=128  # Increased hidden size
            )
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
        
        return model.to(self.device)
    
    def train(self, num_epochs: int = 50) -> TrainingResult:
        """Train the model"""
        start_time = datetime.now()
        
        # Load data
        train_loader, val_loader = self.load_data()
        
        # Create model
        sample_batch = next(iter(train_loader))
        model = self.create_model(sample_batch)
        
        # Setup training with improved parameters
        if self.model_type == "prognostics":
            optimizer = optim.Adam(model.parameters(), lr=0.0005)  # Lower learning rate for prognostics
        else:
            optimizer = optim.Adam(model.parameters(), lr=0.001)
        
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
        
        best_val_metric = float('inf') if self.model_type == "prognostics" else 0.0
        
        logger.info(f"Starting training for {num_epochs} epochs...")
        
        # Training loop
        for epoch in range(num_epochs):
            # Train
            model.train()
            train_loss = 0.0
            for batch_data, batch_targets in train_loader:
                batch_data = batch_data.to(self.device)
                batch_targets = batch_targets.to(self.device)
                
                optimizer.zero_grad()
                outputs = model(batch_data)
                loss = model.compute_loss(outputs, batch_targets)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
            
            train_loss /= len(train_loader)
            
            # Validate
            model.eval()
            val_loss = 0.0
            all_predictions = []
            all_targets = []
            
            with torch.no_grad():
                for batch_data, batch_targets in val_loader:
                    batch_data = batch_data.to(self.device)
                    batch_targets = batch_targets.to(self.device)
                    
                    outputs = model(batch_data)
                    loss = model.compute_loss(outputs, batch_targets)
                    val_loss += loss.item()
                    
                    all_predictions.extend(outputs.cpu().numpy())
                    all_targets.extend(batch_targets.cpu().numpy())
            
            val_loss /= len(val_loader)
            
            # Calculate metric
            if self.model_type == "prognostics":
                val_metric = mean_absolute_error(all_targets, all_predictions)
                is_better = val_metric < best_val_metric
            else:
                predictions_binary = (np.array(all_predictions) > 0.5).astype(int)
                val_metric = accuracy_score(all_targets, predictions_binary)
                is_better = val_metric > best_val_metric
            
            if is_better:
                best_val_metric = val_metric
                # Save best model
                model_path = self.model_save_path / f"best_{self.model_type}_{self.dataset_name}.pth"
                torch.save({
                    'model_state_dict': model.state_dict(),
                    'epoch': epoch,
                    'val_metric': best_val_metric
                }, model_path)
            
            scheduler.step(val_loss)
            
            if epoch % 10 == 0:
                logger.info(f"Epoch {epoch}: Train Loss: {train_loss:.4f}, "
                           f"Val Loss: {val_loss:.4f}, Val Metric: {val_metric:.4f}")
        
        training_time = (datetime.now() - start_time).total_seconds()
        
        logger.info(f"Training completed in {training_time:.2f} seconds")
        logger.info(f"Best validation metric: {best_val_metric:.4f}")
        
        return TrainingResult(
            model_name=self.model_type,
            dataset_name=self.dataset_name,
            final_train_loss=train_loss,
            final_val_loss=val_loss,
            best_val_metric=best_val_metric,
            training_time=training_time,
            model_path=model_path
        )


def train_all_models() -> List[TrainingResult]:
    """Train all models with real data"""
    
    configs = [
        ("anomaly_detection", "sensor_timeseries"),
        ("damage_detection", "thermographic"),
        ("prognostics", "nasa_turbofan")
    ]
    
    results = []
    
    for model_type, dataset_name in configs:
        logger.info(f"Training {model_type} on {dataset_name}")
        
        try:
            trainer = SimpleTrainer(model_type, dataset_name)
            result = trainer.train(num_epochs=30)  # Reduced epochs for demo
            results.append(result)
            
            logger.info(f"Completed {model_type}: {result.best_val_metric:.4f}")
            
        except Exception as e:
            logger.error(f"Failed to train {model_type}: {e}")
    
    return results