"""
Baseline experiment for DeepSHM system
Demonstrates the complete pipeline with synthetic data
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys
import json
from datetime import datetime
import logging

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from models.anomaly_detection.sensor_anomaly_cnn import SensorAnomalyCNN, DEFAULT_CONFIG
from utils.data_generator import SyntheticSensorDataGenerator
from utils.metrics import AnomalyDetectionMetrics
from utils.visualization import plot_training_curves, plot_anomaly_detection_results

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BaselineExperiment:
    """
    Baseline experiment for anomaly detection in sensor data
    """
    
    def __init__(self, config: dict):
        self.config = config
        self.device = torch.device(config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu'))
        self.results_dir = Path(config.get('results_dir', 'experiments/results'))
        self.results_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize components
        self.model = None
        self.data_generator = SyntheticSensorDataGenerator(config)
        self.metrics = AnomalyDetectionMetrics()
        
        logger.info(f"Experiment initialized on device: {self.device}")
    
    def generate_data(self):
        """Generate synthetic sensor data for training and testing"""
        logger.info("Generating synthetic sensor data...")
        
        # Training data (mostly normal with some anomalies)
        train_normal = self.data_generator.generate_normal_data(
            n_samples=self.config['train_normal_samples'],
            sequence_length=self.config['sequence_length']
        )
        train_anomalies = self.data_generator.generate_anomaly_data(
            n_samples=self.config['train_anomaly_samples'],
            sequence_length=self.config['sequence_length']
        )
        
        # Test data
        test_normal = self.data_generator.generate_normal_data(
            n_samples=self.config['test_normal_samples'],
            sequence_length=self.config['sequence_length']
        )
        test_anomalies = self.data_generator.generate_anomaly_data(
            n_samples=self.config['test_anomaly_samples'],
            sequence_length=self.config['sequence_length']
        )
        
        # Combine and create labels
        X_train = np.vstack([train_normal, train_anomalies])
        y_train = np.hstack([
            np.zeros(len(train_normal)),
            np.ones(len(train_anomalies))
        ])
        
        X_test = np.vstack([test_normal, test_anomalies])
        y_test = np.hstack([
            np.zeros(len(test_normal)),
            np.ones(len(test_anomalies))
        ])
        
        # Shuffle data
        train_idx = np.random.permutation(len(X_train))
        X_train, y_train = X_train[train_idx], y_train[train_idx]
        
        test_idx = np.random.permutation(len(X_test))
        X_test, y_test = X_test[test_idx], y_test[test_idx]
        
        logger.info(f"Generated data - Train: {X_train.shape}, Test: {X_test.shape}")
        logger.info(f"Anomaly ratio - Train: {y_train.mean():.3f}, Test: {y_test.mean():.3f}")
        
        return X_train, y_train, X_test, y_test
    
    def create_data_loaders(self, X_train, y_train, X_test, y_test):
        """Create PyTorch data loaders"""
        
        # Convert to tensors
        X_train_tensor = torch.FloatTensor(X_train).transpose(1, 2)  # (N, C, L)
        y_train_tensor = torch.FloatTensor(y_train)
        X_test_tensor = torch.FloatTensor(X_test).transpose(1, 2)
        y_test_tensor = torch.FloatTensor(y_test)
        
        # Create datasets
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        test_dataset = TensorDataset(X_test_tensor, y_test_tensor)
        
        # Create data loaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config['batch_size'],
            shuffle=True,
            num_workers=0
        )
        
        test_loader = DataLoader(
            test_dataset,
            batch_size=self.config['batch_size'],
            shuffle=False,
            num_workers=0
        )
        
        return train_loader, test_loader
    
    def train_model(self, train_loader, test_loader):
        """Train the anomaly detection model"""
        logger.info("Starting model training...")
        
        # Initialize model
        self.model = SensorAnomalyCNN(self.config)
        self.model.to(self.device)
        
        # Optimizer and scheduler
        optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.config['learning_rate'],
            weight_decay=self.config['weight_decay']
        )
        
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', patience=5, factor=0.5
        )
        
        # Training loop
        train_losses = []
        val_losses = []
        best_val_loss = float('inf')
        
        for epoch in range(self.config['num_epochs']):
            # Training phase
            self.model.train()
            train_loss = 0.0
            
            for batch_x, batch_y in train_loader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(batch_x)
                loss = self.model.compute_loss(outputs, batch_y)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
            
            train_loss /= len(train_loader)
            train_losses.append(train_loss)
            
            # Validation phase
            self.model.eval()
            val_loss = 0.0
            
            with torch.no_grad():
                for batch_x, batch_y in test_loader:
                    batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                    outputs = self.model(batch_x)
                    loss = self.model.compute_loss(outputs, batch_y)
                    val_loss += loss.item()
            
            val_loss /= len(test_loader)
            val_losses.append(val_loss)
            
            # Learning rate scheduling
            scheduler.step(val_loss)
            
            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(
                    self.model.state_dict(),
                    self.results_dir / 'best_model.pth'
                )
            
            # Logging
            if (epoch + 1) % 10 == 0:
                logger.info(f"Epoch {epoch+1}/{self.config['num_epochs']}: "
                          f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
        
        logger.info("Training completed!")
        return train_losses, val_losses
    
    def evaluate_model(self, test_loader):
        """Evaluate the trained model"""
        logger.info("Evaluating model...")
        
        # Load best model
        self.model.load_state_dict(torch.load(self.results_dir / 'best_model.pth'))
        self.model.eval()
        
        all_predictions = []
        all_targets = []
        all_scores = []
        
        with torch.no_grad():
            for batch_x, batch_y in test_loader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                
                # Get predictions and uncertainty
                scores = self.model(batch_x)
                predictions = (scores > self.model.threshold).float()
                
                all_scores.extend(scores.cpu().numpy())
                all_predictions.extend(predictions.cpu().numpy())
                all_targets.extend(batch_y.cpu().numpy())
        
        # Calculate metrics
        metrics = self.metrics.calculate_metrics(
            np.array(all_targets),
            np.array(all_predictions),
            np.array(all_scores)
        )
        
        logger.info("Evaluation Results:")
        for metric, value in metrics.items():
            logger.info(f"  {metric}: {value:.4f}")
        
        return metrics, all_predictions, all_targets, all_scores
    
    def save_results(self, metrics, train_losses, val_losses):
        """Save experiment results"""
        results = {
            'experiment_config': self.config,
            'metrics': metrics,
            'training_history': {
                'train_losses': train_losses,
                'val_losses': val_losses
            },
            'timestamp': datetime.now().isoformat(),
            'model_summary': self.model.get_model_summary()
        }
        
        results_file = self.results_dir / 'experiment_results.json'
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        logger.info(f"Results saved to {results_file}")
    
    def run_experiment(self):
        """Run the complete baseline experiment"""
        logger.info("Starting baseline experiment...")
        
        # Generate data
        X_train, y_train, X_test, y_test = self.generate_data()
        
        # Create data loaders
        train_loader, test_loader = self.create_data_loaders(X_train, y_train, X_test, y_test)
        
        # Train model
        train_losses, val_losses = self.train_model(train_loader, test_loader)
        
        # Evaluate model
        metrics, predictions, targets, scores = self.evaluate_model(test_loader)
        
        # Save results
        self.save_results(metrics, train_losses, val_losses)
        
        # Create visualizations
        self.create_visualizations(train_losses, val_losses, predictions, targets, scores)
        
        logger.info("Baseline experiment completed successfully!")
        return metrics
    
    def create_visualizations(self, train_losses, val_losses, predictions, targets, scores):
        """Create and save visualizations"""
        
        # Training curves
        plot_training_curves(train_losses, val_losses, save_path=self.results_dir / 'training_curves.png')
        
        # Anomaly detection results
        plot_anomaly_detection_results(
            targets, predictions, scores,
            save_path=self.results_dir / 'detection_results.png'
        )
        
        logger.info("Visualizations saved to results directory")


# Experiment configuration
EXPERIMENT_CONFIG = {
    **DEFAULT_CONFIG,
    'train_normal_samples': 1000,
    'train_anomaly_samples': 200,
    'test_normal_samples': 300,
    'test_anomaly_samples': 100,
    'batch_size': 32,
    'num_epochs': 50,
    'learning_rate': 0.001,
    'weight_decay': 1e-5,
    'results_dir': 'experiments/results/baseline'
}


if __name__ == "__main__":
    # Run baseline experiment
    experiment = BaselineExperiment(EXPERIMENT_CONFIG)
    metrics = experiment.run_experiment()
    
    print("\n" + "="*50)
    print("BASELINE EXPERIMENT COMPLETED")
    print("="*50)
    print(f"Accuracy: {metrics['accuracy']:.3f}")
    print(f"Precision: {metrics['precision']:.3f}")
    print(f"Recall: {metrics['recall']:.3f}")
    print(f"F1-Score: {metrics['f1_score']:.3f}")
    print(f"AUC-ROC: {metrics['auc_roc']:.3f}")
    print("="*50)