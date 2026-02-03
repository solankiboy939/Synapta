"""
Simplified Data Pipeline for Real DeepSHM Data
Processes real aircraft sensor data and images without complex dependencies
"""

import logging
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path
import pandas as pd
import numpy as np
import json
from datetime import datetime
import cv2
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class ProcessingResult:
    """Data processing result"""
    dataset_name: str
    samples_processed: int
    samples_failed: int
    processing_time: float
    output_path: Path


class SimpleDataPipeline:
    """
    Simplified data pipeline for processing real aircraft data
    """
    
    def __init__(self):
        # Data paths
        self.data_root = Path("data")
        self.external_path = self.data_root / "external"
        self.processed_path = self.data_root / "processed"
        
        # Create output directories
        self.processed_path.mkdir(parents=True, exist_ok=True)
        for subdir in ["sensor_data", "images", "nasa_data"]:
            (self.processed_path / subdir).mkdir(exist_ok=True)
        
        logger.info("Initialized SimpleDataPipeline")
    
    def process_sensor_timeseries(self) -> ProcessingResult:
        """Process real-time sensor data from flights"""
        start_time = datetime.now()
        samples_processed = 0
        samples_failed = 0
        
        logger.info("Processing sensor timeseries data...")
        
        # Output path
        output_path = self.processed_path / "sensor_data"
        
        # Find flight files
        sensor_path = self.external_path / "sensor_timeseries"
        if not sensor_path.exists():
            logger.warning(f"Sensor data path not found: {sensor_path}")
            return ProcessingResult("sensor_timeseries", 0, 0, 0.0, output_path)
        
        flight_files = list(sensor_path.glob("flight_*.csv"))
        logger.info(f"Found {len(flight_files)} flight files")
        
        # Process flight files
        all_data = []
        
        for i, flight_file in enumerate(flight_files[:10]):  # Process first 10 for demo
            try:
                # Load flight data
                df = pd.read_csv(flight_file)
                
                # Basic validation
                required_columns = ['timestamp', 'strain_sensor_1', 'fbg_sensor_1']
                if not all(col in df.columns for col in required_columns):
                    logger.warning(f"Missing columns in {flight_file}")
                    samples_failed += 1
                    continue
                
                # Basic preprocessing
                df['timestamp'] = pd.to_datetime(df['timestamp'])
                df = df.sort_values('timestamp')
                
                # Extract sensor columns
                sensor_columns = [col for col in df.columns if 'sensor' in col]
                
                # Store processed data
                all_data.append(df[['timestamp'] + sensor_columns])
                samples_processed += 1
                
                if i % 5 == 0:
                    logger.info(f"Processed {i+1}/{min(10, len(flight_files))} flights")
                
            except Exception as e:
                logger.error(f"Failed to process {flight_file}: {e}")
                samples_failed += 1
        
        # Combine and save data
        if all_data:
            combined_df = pd.concat(all_data, ignore_index=True)
            
            # Create train/validation splits
            train_size = int(0.8 * len(combined_df))
            train_df = combined_df[:train_size]
            val_df = combined_df[train_size:]
            
            # Save as CSV (simpler than parquet)
            train_df.to_csv(output_path / "sensor_train.csv", index=False)
            val_df.to_csv(output_path / "sensor_validation.csv", index=False)
            
            # Create sequences for ML training
            self._create_sensor_sequences(train_df, output_path / "sequences_train.npz")
            self._create_sensor_sequences(val_df, output_path / "sequences_val.npz")
            
            logger.info(f"Saved {len(train_df)} training samples, {len(val_df)} validation samples")
        
        processing_time = (datetime.now() - start_time).total_seconds()
        
        return ProcessingResult(
            dataset_name="sensor_timeseries",
            samples_processed=samples_processed,
            samples_failed=samples_failed,
            processing_time=processing_time,
            output_path=output_path
        )
    
    def process_thermographic_images(self) -> ProcessingResult:
        """Process thermographic damage detection images"""
        start_time = datetime.now()
        samples_processed = 0
        samples_failed = 0
        
        logger.info("Processing thermographic images...")
        
        # Output path
        output_path = self.processed_path / "images" / "thermographic"
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Find thermal images
        thermal_path = self.external_path / "composite_damage" / "thermographic"
        if not thermal_path.exists():
            logger.warning(f"Thermal data path not found: {thermal_path}")
            return ProcessingResult("thermographic", 0, 0, 0.0, output_path)
        
        # Load metadata
        metadata_file = thermal_path / "metadata.json"
        if not metadata_file.exists():
            logger.warning(f"Metadata file not found: {metadata_file}")
            return ProcessingResult("thermographic", 0, 0, 0.0, output_path)
        
        with open(metadata_file, 'r') as f:
            image_metadata = json.load(f)
        
        logger.info(f"Found {len(image_metadata)} thermal images")
        
        # Process images
        processed_images = []
        labels = []
        
        for i, img_meta in enumerate(image_metadata[:50]):  # Process first 50 for demo
            try:
                # Load image
                img_path = thermal_path / img_meta["filename"]
                if not img_path.exists():
                    samples_failed += 1
                    continue
                
                thermal_image = np.load(img_path)
                
                # Handle different image shapes - thermal images are (320, 240) not (240, 320)
                if len(thermal_image.shape) != 2:
                    logger.warning(f"Unexpected image dimensions: {thermal_image.shape}")
                    samples_failed += 1
                    continue
                
                # Accept both (320, 240) and (240, 320) shapes
                if thermal_image.shape not in [(240, 320), (320, 240)]:
                    logger.warning(f"Unexpected image shape: {thermal_image.shape}")
                    samples_failed += 1
                    continue
                
                # Resize and normalize - handle both orientations
                if thermal_image.shape == (320, 240):
                    # Transpose to standard (height, width) format
                    thermal_image = thermal_image.T
                
                resized_image = cv2.resize(thermal_image, (256, 256))
                normalized_image = (resized_image - resized_image.mean()) / (resized_image.std() + 1e-8)
                
                processed_images.append(normalized_image)
                labels.append(1 if img_meta["has_damage"] else 0)
                samples_processed += 1
                
                if i % 10 == 0:
                    logger.info(f"Processed {i+1}/{min(50, len(image_metadata))} thermal images")
                
            except Exception as e:
                logger.error(f"Failed to process thermal image {img_meta['filename']}: {e}")
                samples_failed += 1
        
        # Save processed data
        if processed_images:
            images_array = np.stack(processed_images)
            labels_array = np.array(labels)
            
            # Create train/validation splits
            n_samples = len(images_array)
            indices = np.random.permutation(n_samples)
            train_size = int(0.8 * n_samples)
            
            train_indices = indices[:train_size]
            val_indices = indices[train_size:]
            
            # Save datasets
            np.savez_compressed(
                output_path / "thermal_train.npz",
                images=images_array[train_indices],
                labels=labels_array[train_indices]
            )
            
            np.savez_compressed(
                output_path / "thermal_validation.npz",
                images=images_array[val_indices],
                labels=labels_array[val_indices]
            )
            
            logger.info(f"Saved {len(train_indices)} training images, {len(val_indices)} validation images")
        
        processing_time = (datetime.now() - start_time).total_seconds()
        
        return ProcessingResult(
            dataset_name="thermographic",
            samples_processed=samples_processed,
            samples_failed=samples_failed,
            processing_time=processing_time,
            output_path=output_path
        )
    
    def process_nasa_turbofan(self) -> ProcessingResult:
        """Process NASA turbofan engine data"""
        start_time = datetime.now()
        
        logger.info("Processing NASA turbofan data...")
        
        # Output path
        output_path = self.processed_path / "nasa_data" / "turbofan"
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Find NASA data
        nasa_path = self.external_path / "nasa" / "turbofan_engine"
        if not nasa_path.exists():
            logger.warning(f"NASA turbofan path not found: {nasa_path}")
            return ProcessingResult("nasa_turbofan", 0, 0, 0.0, output_path)
        
        try:
            # Load training data
            train_file = nasa_path / "train_FD001.txt"
            rul_file = nasa_path / "RUL_FD001.txt"
            
            if not train_file.exists() or not rul_file.exists():
                logger.warning("NASA turbofan files not found")
                return ProcessingResult("nasa_turbofan", 0, 0, 0.0, output_path)
            
            # Read data (space-separated, no headers)
            train_df = pd.read_csv(train_file, sep=' ', header=None)
            train_df.columns = ['unit_id', 'cycle'] + [f'setting_{i}' for i in range(1, 4)] + \
                              [f'sensor_{i}' for i in range(1, 22)]
            
            rul_data = pd.read_csv(rul_file, header=None, names=['rul'])
            
            # Process sequences
            sequences, targets = self._process_turbofan_sequences(train_df, rul_data)
            
            # Save processed data
            np.savez_compressed(
                output_path / "turbofan_sequences.npz",
                sequences=sequences,
                targets=targets
            )
            
            logger.info(f"Processed {len(sequences)} turbofan sequences")
            
            processing_time = (datetime.now() - start_time).total_seconds()
            
            return ProcessingResult(
                dataset_name="nasa_turbofan",
                samples_processed=len(sequences),
                samples_failed=0,
                processing_time=processing_time,
                output_path=output_path
            )
            
        except Exception as e:
            logger.error(f"Failed to process NASA turbofan data: {e}")
            processing_time = (datetime.now() - start_time).total_seconds()
            return ProcessingResult("nasa_turbofan", 0, 1, processing_time, output_path)
    
    def _create_sensor_sequences(self, df: pd.DataFrame, output_path: Path):
        """Create time-series sequences for ML training"""
        sensor_columns = [col for col in df.columns if 'sensor' in col]
        sequence_length = 100
        
        sequences = []
        labels = []
        
        # Create sequences from sensor data
        sensor_data = df[sensor_columns].values
        
        for i in range(0, len(sensor_data) - sequence_length, sequence_length // 2):
            sequence = sensor_data[i:i + sequence_length]
            if len(sequence) == sequence_length:
                sequences.append(sequence)
                # Simple anomaly labeling based on extreme values
                is_anomaly = np.any(np.abs(sequence) > 3 * np.std(sequence))
                labels.append(1 if is_anomaly else 0)
        
        if sequences:
            np.savez_compressed(
                output_path,
                sequences=np.array(sequences),
                labels=np.array(labels)
            )
    
    def _process_turbofan_sequences(self, train_df: pd.DataFrame, rul_data: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Process turbofan data into sequences"""
        sequences = []
        targets = []
        
        sequence_length = 30
        sensor_columns = [f'sensor_{i}' for i in range(1, 22)]
        
        for unit_id in train_df['unit_id'].unique()[:20]:  # Process more units for better training
            unit_data = train_df[train_df['unit_id'] == unit_id]
            unit_sensors = unit_data[sensor_columns].values
            
            # Normalize per unit for better stability
            unit_sensors = (unit_sensors - unit_sensors.mean(axis=0)) / (unit_sensors.std(axis=0) + 1e-8)
            
            max_cycle = len(unit_sensors)
            true_rul = rul_data.iloc[unit_id - 1]['rul']
            
            # Create sequences with better RUL calculation
            for i in range(sequence_length, max_cycle):
                sequence = unit_sensors[i - sequence_length:i]
                # Improved RUL calculation - cap at reasonable maximum
                remaining_cycles = min(max_cycle - i + true_rul, 300)  # Cap at 300 cycles
                
                sequences.append(sequence)
                targets.append(remaining_cycles)
        
        return np.array(sequences), np.array(targets)
    
    def process_all_datasets(self) -> Dict[str, ProcessingResult]:
        """Process all available datasets"""
        results = {}
        
        logger.info("Starting processing of all datasets...")
        
        # Process sensor data
        results["sensor_timeseries"] = self.process_sensor_timeseries()
        
        # Process thermal images
        results["thermographic"] = self.process_thermographic_images()
        
        # Process NASA data
        results["nasa_turbofan"] = self.process_nasa_turbofan()
        
        # Generate summary
        total_processed = sum(r.samples_processed for r in results.values())
        total_failed = sum(r.samples_failed for r in results.values())
        total_time = sum(r.processing_time for r in results.values())
        
        logger.info(f"Processing completed:")
        logger.info(f"  Total samples processed: {total_processed}")
        logger.info(f"  Total samples failed: {total_failed}")
        logger.info(f"  Total processing time: {total_time:.2f} seconds")
        
        return results


def create_data_pipeline():
    """Create data pipeline instance"""
    return SimpleDataPipeline()