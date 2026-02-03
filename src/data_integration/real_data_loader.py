"""
Real Data Integration for DeepSHM Production System
Handles loading and preprocessing of actual aerospace datasets
"""

import pandas as pd
import numpy as np
import h5py
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
import logging
from datetime import datetime, timedelta
import asyncio
from dataclasses import dataclass

from ..utils.preprocessing import SensorDataPreprocessor
from ..core.database import get_database_manager

logger = logging.getLogger(__name__)


@dataclass
class DatasetInfo:
    """Information about a dataset"""
    name: str
    path: Path
    format: str
    description: str
    samples: int
    features: List[str]
    target_variable: Optional[str] = None
    metadata: Optional[Dict] = None


class RealDataLoader:
    """
    Production data loader for real aerospace datasets
    Handles NASA, university, and industry datasets
    """
    
    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir)
        self.external_dir = self.data_dir / "external"
        self.processed_dir = self.data_dir / "processed"
        self.preprocessor = SensorDataPreprocessor()
        
        # Dataset registry
        self.datasets = {}
        self._register_datasets()
    
    def _register_datasets(self):
        """Register all available datasets"""
        
        # NASA Turbofan Engine Dataset (C-MAPSS)
        self.datasets["nasa_turbofan"] = DatasetInfo(
            name="NASA Turbofan Engine Degradation",
            path=self.external_dir / "nasa" / "turbofan_engine",
            format="csv",
            description="Commercial Modular Aero-Propulsion System Simulation",
            samples=20631,
            features=["unit_id", "cycle", "setting1", "setting2", "setting3"] + 
                    [f"sensor_{i}" for i in range(1, 22)],
            target_variable="rul",
            metadata={
                "source": "NASA Prognostics Center of Excellence",
                "url": "https://ti.arc.nasa.gov/c/6/",
                "citation": "Saxena, A. et al. (2008). Damage propagation modeling for aircraft engine run-to-failure simulation"
            }
        )
        
        # NASA Bearing Dataset
        self.datasets["nasa_bearing"] = DatasetInfo(
            name="NASA Bearing Vibration Data",
            path=self.external_dir / "nasa" / "bearing_data",
            format="csv",
            description="Bearing run-to-failure vibration data",
            samples=984,
            features=["acceleration"],
            target_variable="failure_time",
            metadata={
                "source": "NASA Prognostics Center of Excellence",
                "sampling_rate": 20000,
                "bearing_type": "Rexnord ZA-2115"
            }
        )
        
        # Composite Damage Datasets
        self.datasets["composite_ultrasonic"] = DatasetInfo(
            name="Composite Ultrasonic C-scan",
            path=self.external_dir / "composite_damage" / "ultrasonic_cscans",
            format="numpy",
            description="Ultrasonic C-scan images of composite damage",
            samples=500,
            features=["image_data"],
            target_variable="damage_type",
            metadata={
                "image_size": [256, 256],
                "damage_types": ["none", "delamination", "impact", "crack"]
            }
        )
        
        # Flight Sensor Data
        self.datasets["flight_sensors"] = DatasetInfo(
            name="Multi-sensor Flight Data",
            path=self.external_dir / "sensor_timeseries",
            format="csv",
            description="Real-time sensor data from aircraft flights",
            samples=100,
            features=[
                "timestamp", "flight_phase", "altitude", "airspeed", 
                "temperature", "pressure", "strain_sensor_1", "strain_sensor_2",
                "strain_sensor_3", "strain_sensor_4", "fbg_sensor_1", "fbg_sensor_2",
                "fbg_sensor_3", "fbg_sensor_4", "acoustic_emission",
                "vibration_x", "vibration_y", "vibration_z"
            ],
            target_variable="anomaly_flag"
        )
    
    async def load_nasa_turbofan_data(self, subset: str = "FD001") -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Load NASA C-MAPSS turbofan engine dataset
        
        Args:
            subset: Dataset subset (FD001, FD002, FD003, FD004)
            
        Returns:
            Tuple of (training_data, test_data)
        """
        logger.info(f"Loading NASA turbofan dataset: {subset}")
        
        dataset_path = self.datasets["nasa_turbofan"].path
        
        # Load training data
        train_file = dataset_path / f"train_{subset}.txt"
        if not train_file.exists():
            raise FileNotFoundError(f"Training file not found: {train_file}")
        
        # Column names for C-MAPSS dataset
        columns = ['unit_id', 'cycle', 'setting1', 'setting2', 'setting3']
        columns += [f'sensor_{i}' for i in range(1, 22)]
        
        train_df = pd.read_csv(train_file, sep=' ', header=None, names=columns)
        
        # Load RUL labels
        rul_file = dataset_path / f"RUL_{subset}.txt"
        if rul_file.exists():
            rul_data = pd.read_csv(rul_file, header=None, names=['rul'])
            
            # Calculate RUL for training data
            train_rul = []
            for unit_id in train_df['unit_id'].unique():
                unit_data = train_df[train_df['unit_id'] == unit_id]
                max_cycle = unit_data['cycle'].max()
                
                for _, row in unit_data.iterrows():
                    rul = max_cycle - row['cycle']
                    train_rul.append(rul)
            
            train_df['rul'] = train_rul
        
        # Load test data if available
        test_file = dataset_path / f"test_{subset}.txt"
        test_df = None
        
        if test_file.exists():
            test_df = pd.read_csv(test_file, sep=' ', header=None, names=columns)
            
            # Add RUL for test data if available
            if rul_file.exists():
                test_rul = []
                for i, unit_id in enumerate(test_df['unit_id'].unique()):
                    unit_data = test_df[test_df['unit_id'] == unit_id]
                    final_rul = rul_data.iloc[i]['rul']
                    max_cycle = unit_data['cycle'].max()
                    
                    for _, row in unit_data.iterrows():
                        rul = final_rul + (max_cycle - row['cycle'])
                        test_rul.append(rul)
                
                test_df['rul'] = test_rul
        
        logger.info(f"Loaded turbofan data: {len(train_df)} training samples")
        if test_df is not None:
            logger.info(f"Loaded turbofan data: {len(test_df)} test samples")
        
        return train_df, test_df
    
    async def load_bearing_vibration_data(self, test_number: int = 1) -> pd.DataFrame:
        """
        Load NASA bearing vibration dataset
        
        Args:
            test_number: Test number (1, 2, or 3)
            
        Returns:
            DataFrame with vibration data and failure progression
        """
        logger.info(f"Loading NASA bearing dataset: test {test_number}")
        
        dataset_path = self.datasets["nasa_bearing"].path
        test_dir = dataset_path / f"test_{test_number}"
        
        if not test_dir.exists():
            raise FileNotFoundError(f"Test directory not found: {test_dir}")
        
        # Load all vibration files
        vibration_files = sorted(test_dir.glob("acc_*.csv"))
        
        all_data = []
        
        for i, file_path in enumerate(vibration_files):
            # Load vibration data
            vibration_data = pd.read_csv(file_path)
            
            # Add metadata
            vibration_data['file_index'] = i
            vibration_data['time_to_failure'] = len(vibration_files) - i
            vibration_data['failure_progression'] = i / len(vibration_files)
            
            # Calculate statistical features
            vibration_data['rms'] = np.sqrt(np.mean(vibration_data['acceleration']**2))
            vibration_data['peak'] = np.max(np.abs(vibration_data['acceleration']))
            vibration_data['kurtosis'] = vibration_data['acceleration'].kurtosis()
            vibration_data['skewness'] = vibration_data['acceleration'].skew()
            
            all_data.append(vibration_data)
        
        # Combine all data
        combined_df = pd.concat(all_data, ignore_index=True)
        
        logger.info(f"Loaded bearing data: {len(combined_df)} samples from {len(vibration_files)} files")
        
        return combined_df
    
    async def load_composite_damage_images(self, damage_type: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray, List[Dict]]:
        """
        Load composite damage inspection images
        
        Args:
            damage_type: Filter by damage type (optional)
            
        Returns:
            Tuple of (images, labels, metadata)
        """
        logger.info("Loading composite damage images")
        
        dataset_path = self.datasets["composite_ultrasonic"].path
        metadata_file = dataset_path / "metadata.json"
        
        if not metadata_file.exists():
            raise FileNotFoundError(f"Metadata file not found: {metadata_file}")
        
        # Load metadata
        with open(metadata_file, 'r') as f:
            metadata = json.load(f)
        
        # Filter by damage type if specified
        if damage_type:
            metadata = [item for item in metadata if item['damage_type'] == damage_type]
        
        # Load images
        images = []
        labels = []
        
        for item in metadata:
            image_path = dataset_path / item['filename']
            
            if image_path.exists():
                image = np.load(image_path)
                images.append(image)
                
                # Create label (0=no damage, 1=damage)
                label = 1 if item['has_damage'] else 0
                labels.append(label)
        
        images = np.array(images)
        labels = np.array(labels)
        
        logger.info(f"Loaded {len(images)} composite damage images")
        
        return images, labels, metadata
    
    async def load_flight_sensor_data(self, flight_ids: Optional[List[int]] = None) -> pd.DataFrame:
        """
        Load multi-sensor flight data
        
        Args:
            flight_ids: Specific flight IDs to load (optional)
            
        Returns:
            DataFrame with sensor time series data
        """
        logger.info("Loading flight sensor data")
        
        dataset_path = self.datasets["flight_sensors"].path
        
        if not dataset_path.exists():
            raise FileNotFoundError(f"Flight sensor directory not found: {dataset_path}")
        
        # Get flight files
        flight_files = sorted(dataset_path.glob("flight_*.csv"))
        
        if flight_ids:
            # Filter specific flights
            flight_files = [f for f in flight_files 
                          if int(f.stem.split('_')[1]) in flight_ids]
        
        # Load and combine flight data
        all_flights = []
        
        for flight_file in flight_files:
            flight_data = pd.read_csv(flight_file)
            
            # Extract flight ID from filename
            flight_id = int(flight_file.stem.split('_')[1])
            flight_data['flight_id'] = flight_id
            
            # Convert timestamp to datetime
            flight_data['timestamp'] = pd.to_datetime(flight_data['timestamp'])
            
            # Add derived features
            flight_data = self._add_derived_features(flight_data)
            
            all_flights.append(flight_data)
        
        # Combine all flights
        combined_df = pd.concat(all_flights, ignore_index=True)
        
        logger.info(f"Loaded {len(combined_df)} sensor readings from {len(flight_files)} flights")
        
        return combined_df
    
    def _add_derived_features(self, flight_data: pd.DataFrame) -> pd.DataFrame:
        """Add derived features to flight sensor data"""
        
        # Calculate strain magnitude
        strain_cols = [col for col in flight_data.columns if 'strain_sensor' in col]
        if strain_cols:
            flight_data['strain_magnitude'] = np.sqrt(
                sum(flight_data[col]**2 for col in strain_cols)
            )
        
        # Calculate vibration magnitude
        vib_cols = ['vibration_x', 'vibration_y', 'vibration_z']
        if all(col in flight_data.columns for col in vib_cols):
            flight_data['vibration_magnitude'] = np.sqrt(
                flight_data['vibration_x']**2 + 
                flight_data['vibration_y']**2 + 
                flight_data['vibration_z']**2
            )
        
        # Calculate FBG wavelength shift
        fbg_cols = [col for col in flight_data.columns if 'fbg_sensor' in col]
        if fbg_cols:
            flight_data['fbg_mean'] = flight_data[fbg_cols].mean(axis=1)
            flight_data['fbg_std'] = flight_data[fbg_cols].std(axis=1)
        
        # Add time-based features
        if 'timestamp' in flight_data.columns:
            flight_data['hour'] = flight_data['timestamp'].dt.hour
            flight_data['day_of_week'] = flight_data['timestamp'].dt.dayofweek
        
        return flight_data
    
    async def create_training_datasets(self) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """
        Create training datasets for all models
        
        Returns:
            Dictionary of model_name -> (X, y) training data
        """
        logger.info("Creating training datasets for all models")
        
        datasets = {}
        
        # Anomaly detection dataset (bearing + flight sensors)
        try:
            bearing_data = await self.load_bearing_vibration_data(test_number=1)
            flight_data = await self.load_flight_sensor_data()
            
            # Prepare anomaly detection data
            X_anomaly, y_anomaly = self._prepare_anomaly_data(bearing_data, flight_data)
            datasets['anomaly_detection'] = (X_anomaly, y_anomaly)
            
        except Exception as e:
            logger.warning(f"Failed to create anomaly detection dataset: {e}")
        
        # Damage localization dataset (composite images)
        try:
            images, labels, metadata = await self.load_composite_damage_images()
            datasets['damage_localization'] = (images, labels)
            
        except Exception as e:
            logger.warning(f"Failed to create damage localization dataset: {e}")
        
        # Prognostics dataset (turbofan engines)
        try:
            train_df, _ = await self.load_nasa_turbofan_data("FD001")
            X_prog, y_prog = self._prepare_prognostics_data(train_df)
            datasets['prognostics'] = (X_prog, y_prog)
            
        except Exception as e:
            logger.warning(f"Failed to create prognostics dataset: {e}")
        
        logger.info(f"Created {len(datasets)} training datasets")
        
        return datasets
    
    def _prepare_anomaly_data(self, bearing_data: pd.DataFrame, flight_data: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare data for anomaly detection training"""
        
        # Extract features from bearing data
        bearing_features = ['rms', 'peak', 'kurtosis', 'skewness']
        bearing_X = bearing_data[bearing_features].values
        
        # Create labels (last 20% of bearing life is anomalous)
        bearing_y = (bearing_data['failure_progression'] > 0.8).astype(int).values
        
        # Extract features from flight data
        sensor_features = [
            'strain_magnitude', 'vibration_magnitude', 'fbg_mean', 'fbg_std',
            'acoustic_emission', 'temperature', 'pressure'
        ]
        
        # Filter available features
        available_features = [f for f in sensor_features if f in flight_data.columns]
        
        if available_features:
            flight_X = flight_data[available_features].values
            # Assume normal operation (no anomalies in flight data)
            flight_y = np.zeros(len(flight_X))
            
            # Combine datasets
            X = np.vstack([bearing_X, flight_X])
            y = np.hstack([bearing_y, flight_y])
        else:
            X = bearing_X
            y = bearing_y
        
        return X, y
    
    def _prepare_prognostics_data(self, turbofan_data: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare data for prognostics training"""
        
        # Select sensor features
        sensor_cols = [col for col in turbofan_data.columns if col.startswith('sensor_')]
        setting_cols = ['setting1', 'setting2', 'setting3']
        
        feature_cols = sensor_cols + setting_cols
        X = turbofan_data[feature_cols].values
        y = turbofan_data['rul'].values
        
        return X, y
    
    async def get_dataset_statistics(self) -> Dict[str, Dict]:
        """Get statistics for all available datasets"""
        
        stats = {}
        
        for dataset_name, dataset_info in self.datasets.items():
            try:
                if dataset_name == "nasa_turbofan":
                    train_df, test_df = await self.load_nasa_turbofan_data()
                    stats[dataset_name] = {
                        "train_samples": len(train_df),
                        "test_samples": len(test_df) if test_df is not None else 0,
                        "features": len(dataset_info.features),
                        "engines": train_df['unit_id'].nunique(),
                        "max_rul": train_df['rul'].max(),
                        "mean_rul": train_df['rul'].mean()
                    }
                
                elif dataset_name == "nasa_bearing":
                    bearing_df = await self.load_bearing_vibration_data()
                    stats[dataset_name] = {
                        "samples": len(bearing_df),
                        "files": bearing_df['file_index'].nunique(),
                        "features": len([col for col in bearing_df.columns if col not in ['file_index', 'time_to_failure']]),
                        "duration": bearing_df['file_index'].max()
                    }
                
                elif dataset_name == "composite_ultrasonic":
                    images, labels, metadata = await self.load_composite_damage_images()
                    stats[dataset_name] = {
                        "samples": len(images),
                        "image_shape": images[0].shape,
                        "damage_ratio": np.mean(labels),
                        "damage_types": len(set(item['damage_type'] for item in metadata))
                    }
                
                elif dataset_name == "flight_sensors":
                    flight_df = await self.load_flight_sensor_data()
                    stats[dataset_name] = {
                        "samples": len(flight_df),
                        "flights": flight_df['flight_id'].nunique(),
                        "features": len(dataset_info.features),
                        "duration_hours": (flight_df['timestamp'].max() - flight_df['timestamp'].min()).total_seconds() / 3600
                    }
                    
            except Exception as e:
                logger.warning(f"Failed to get statistics for {dataset_name}: {e}")
                stats[dataset_name] = {"error": str(e)}
        
        return stats
    
    async def export_to_database(self, dataset_name: str):
        """Export dataset to production database"""
        logger.info(f"Exporting {dataset_name} to database")
        
        db_manager = await get_database_manager()
        
        try:
            if dataset_name == "flight_sensors":
                flight_data = await self.load_flight_sensor_data()
                
                # Store in time-series database
                for _, row in flight_data.iterrows():
                    sensor_data = {
                        col: row[col] for col in row.index 
                        if col.startswith(('strain_', 'fbg_', 'vibration_', 'acoustic_'))
                    }
                    
                    await db_manager.store_sensor_data(
                        aircraft_id=1,  # Default aircraft for demo
                        sensor_data=sensor_data
                    )
                
                logger.info(f"Exported {len(flight_data)} sensor readings to database")
            
        except Exception as e:
            logger.error(f"Failed to export {dataset_name} to database: {e}")
            raise


if __name__ == "__main__":
    # Test data loading
    async def test_data_loading():
        loader = RealDataLoader()
        
        # Get dataset statistics
        stats = await loader.get_dataset_statistics()
        
        print("\n" + "="*60)
        print("REAL DATASET STATISTICS")
        print("="*60)
        
        for dataset_name, dataset_stats in stats.items():
            print(f"\n{dataset_name.upper()}:")
            for key, value in dataset_stats.items():
                print(f"  {key}: {value}")
        
        print("="*60)
    
    # Run test
    asyncio.run(test_data_loading())