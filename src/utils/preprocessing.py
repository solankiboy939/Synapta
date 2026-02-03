"""
Production Data Preprocessing Utilities
Advanced preprocessing for real aircraft sensor data and images
"""

import numpy as np
import pandas as pd
import cv2
from typing import Dict, List, Optional, Tuple, Any
from scipy import signal, stats
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
import logging

logger = logging.getLogger(__name__)


class DataPreprocessor:
    """Advanced data preprocessing for sensor time-series data"""
    
    def __init__(self):
        self.scalers = {}
        self.filters = {}
        
    async def process_realtime_data(
        self, 
        sensor_data: Dict[str, float], 
        aircraft_id: int
    ) -> np.ndarray:
        """Process real-time sensor data for inference"""
        
        # Convert to array
        sensor_values = np.array(list(sensor_data.values()))
        
        # Apply preprocessing pipeline
        processed_data = self._apply_noise_filtering(sensor_values)
        processed_data = self._apply_normalization(processed_data, aircraft_id)
        processed_data = self._detect_outliers(processed_data)
        
        # Reshape for model input (batch_size=1, channels, sequence_length=1)
        processed_data = processed_data.reshape(1, len(sensor_values), 1)
        
        return processed_data
    
    def _apply_noise_filtering(self, data: np.ndarray) -> np.ndarray:
        """Apply noise filtering to sensor data"""
        
        # Butterworth low-pass filter
        nyquist = 0.5 * 1000  # Assuming 1000 Hz sampling rate
        cutoff = 100  # 100 Hz cutoff
        normal_cutoff = cutoff / nyquist
        
        b, a = signal.butter(4, normal_cutoff, btype='low', analog=False)
        filtered_data = signal.filtfilt(b, a, data)
        
        return filtered_data
    
    def _apply_normalization(self, data: np.ndarray, aircraft_id: int) -> np.ndarray:
        """Apply normalization based on aircraft-specific parameters"""
        
        scaler_key = f"aircraft_{aircraft_id}"
        
        if scaler_key not in self.scalers:
            # Initialize robust scaler for new aircraft
            self.scalers[scaler_key] = RobustScaler()
            # For real-time, we'd load pre-computed parameters
            # Here we use the current data for initialization
            normalized_data = stats.zscore(data)
        else:
            scaler = self.scalers[scaler_key]
            normalized_data = scaler.transform(data.reshape(-1, 1)).flatten()
        
        return normalized_data
    
    def _detect_outliers(self, data: np.ndarray) -> np.ndarray:
        """Detect and handle outliers in sensor data"""
        
        # Modified Z-score method
        median = np.median(data)
        mad = np.median(np.abs(data - median))
        modified_z_scores = 0.6745 * (data - median) / mad
        
        # Cap extreme outliers
        outlier_mask = np.abs(modified_z_scores) > 3.5
        data[outlier_mask] = median
        
        return data


class ImagePreprocessor:
    """Advanced image preprocessing for damage detection"""
    
    def __init__(self):
        self.target_size = (256, 256)
        
    async def process_thermal_image(
        self, 
        thermal_image: np.ndarray, 
        base_temperature: float
    ) -> np.ndarray:
        """Process thermographic images for damage detection"""
        
        # Temperature normalization
        normalized_image = (thermal_image - base_temperature) / 10.0  # Normalize to ~[-2, 2] range
        
        # Resize to target size
        resized_image = cv2.resize(normalized_image, self.target_size)
        
        # Apply contrast enhancement
        enhanced_image = self._enhance_contrast(resized_image)
        
        # Noise reduction
        denoised_image = cv2.bilateralFilter(
            enhanced_image.astype(np.float32), 9, 75, 75
        )
        
        # Normalize to [0, 1]
        final_image = (denoised_image - denoised_image.min()) / (denoised_image.max() - denoised_image.min() + 1e-8)
        
        return final_image
    
    async def process_cscan_image(self, cscan_image: np.ndarray) -> np.ndarray:
        """Process ultrasonic C-scan images"""
        
        # Resize to target size
        resized_image = cv2.resize(cscan_image, self.target_size)
        
        # Apply histogram equalization
        if len(resized_image.shape) == 2:
            equalized_image = cv2.equalizeHist((resized_image * 255).astype(np.uint8))
            equalized_image = equalized_image.astype(np.float32) / 255.0
        else:
            equalized_image = resized_image
        
        # Edge enhancement
        enhanced_image = self._enhance_edges(equalized_image)
        
        # Normalize
        final_image = (enhanced_image - enhanced_image.mean()) / (enhanced_image.std() + 1e-8)
        
        return final_image
    
    def _enhance_contrast(self, image: np.ndarray) -> np.ndarray:
        """Enhance image contrast using CLAHE"""
        
        # Convert to uint8 for CLAHE
        image_uint8 = ((image - image.min()) / (image.max() - image.min()) * 255).astype(np.uint8)
        
        # Apply CLAHE
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(image_uint8)
        
        # Convert back to float
        return enhanced.astype(np.float32) / 255.0
    
    def _enhance_edges(self, image: np.ndarray) -> np.ndarray:
        """Enhance edges in the image"""
        
        # Sobel edge detection
        sobel_x = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
        
        # Combine edges
        edges = np.sqrt(sobel_x**2 + sobel_y**2)
        
        # Combine with original image
        enhanced = image + 0.3 * edges
        
        return enhanced


class SensorDataPreprocessor:
    """Specialized preprocessing for different sensor types"""
    
    def __init__(self):
        self.sensor_configs = {
            'strain': {'range': (-1000, 1000), 'units': 'microstrain'},
            'fbg': {'range': (1540, 1560), 'units': 'nm'},
            'acoustic': {'range': (0, 100), 'units': 'dB'},
            'vibration': {'range': (-10, 10), 'units': 'g'},
            'temperature': {'range': (-40, 80), 'units': 'C'},
            'pressure': {'range': (800, 1100), 'units': 'hPa'}
        }
    
    def preprocess_sensor_batch(
        self, 
        sensor_df: pd.DataFrame, 
        sensor_type: str
    ) -> np.ndarray:
        """Preprocess a batch of sensor data"""
        
        if sensor_type not in self.sensor_configs:
            raise ValueError(f"Unknown sensor type: {sensor_type}")
        
        config = self.sensor_configs[sensor_type]
        
        # Extract sensor columns
        sensor_columns = [col for col in sensor_df.columns if sensor_type in col.lower()]
        
        if not sensor_columns:
            raise ValueError(f"No {sensor_type} sensors found in data")
        
        sensor_data = sensor_df[sensor_columns].values
        
        # Apply sensor-specific preprocessing
        if sensor_type == 'strain':
            processed_data = self._preprocess_strain_sensors(sensor_data)
        elif sensor_type == 'fbg':
            processed_data = self._preprocess_fbg_sensors(sensor_data)
        elif sensor_type == 'acoustic':
            processed_data = self._preprocess_acoustic_sensors(sensor_data)
        elif sensor_type == 'vibration':
            processed_data = self._preprocess_vibration_sensors(sensor_data)
        else:
            processed_data = self._preprocess_generic_sensors(sensor_data, config)
        
        return processed_data
    
    def _preprocess_strain_sensors(self, data: np.ndarray) -> np.ndarray:
        """Preprocess strain gauge data"""
        
        # Remove DC offset
        data_centered = data - np.mean(data, axis=0)
        
        # Apply bandpass filter (0.1 - 100 Hz)
        fs = 1000  # Sampling frequency
        lowcut = 0.1
        highcut = 100
        
        nyquist = 0.5 * fs
        low = lowcut / nyquist
        high = highcut / nyquist
        
        b, a = signal.butter(4, [low, high], btype='band')
        filtered_data = signal.filtfilt(b, a, data_centered, axis=0)
        
        # Normalize
        normalized_data = (filtered_data - np.mean(filtered_data)) / (np.std(filtered_data) + 1e-8)
        
        return normalized_data
    
    def _preprocess_fbg_sensors(self, data: np.ndarray) -> np.ndarray:
        """Preprocess Fiber Bragg Grating sensor data"""
        
        # Convert wavelength shifts to strain
        # Typical FBG sensitivity: 1.2 pm/microstrain
        reference_wavelength = 1550.0  # nm
        sensitivity = 1.2e-3  # nm/microstrain
        
        strain_data = (data - reference_wavelength) / sensitivity
        
        # Apply low-pass filter to remove high-frequency noise
        b, a = signal.butter(4, 0.1, btype='low')
        filtered_data = signal.filtfilt(b, a, strain_data, axis=0)
        
        # Normalize
        normalized_data = (filtered_data - np.mean(filtered_data)) / (np.std(filtered_data) + 1e-8)
        
        return normalized_data
    
    def _preprocess_acoustic_sensors(self, data: np.ndarray) -> np.ndarray:
        """Preprocess acoustic emission sensor data"""
        
        # Apply high-pass filter to remove low-frequency noise
        b, a = signal.butter(4, 0.01, btype='high')
        filtered_data = signal.filtfilt(b, a, data, axis=0)
        
        # Calculate RMS values in sliding windows
        window_size = 100
        rms_data = np.zeros_like(filtered_data)
        
        for i in range(window_size, len(filtered_data)):
            window_data = filtered_data[i-window_size:i]
            rms_data[i] = np.sqrt(np.mean(window_data**2, axis=0))
        
        # Normalize
        normalized_data = (rms_data - np.mean(rms_data)) / (np.std(rms_data) + 1e-8)
        
        return normalized_data
    
    def _preprocess_vibration_sensors(self, data: np.ndarray) -> np.ndarray:
        """Preprocess vibration sensor data"""
        
        # Apply bandpass filter (1 - 500 Hz)
        fs = 1000
        lowcut = 1
        highcut = 500
        
        nyquist = 0.5 * fs
        low = lowcut / nyquist
        high = highcut / nyquist
        
        b, a = signal.butter(4, [low, high], btype='band')
        filtered_data = signal.filtfilt(b, a, data, axis=0)
        
        # Calculate vibration features
        # RMS
        rms = np.sqrt(np.mean(filtered_data**2, axis=0))
        
        # Peak-to-peak
        peak_to_peak = np.max(filtered_data, axis=0) - np.min(filtered_data, axis=0)
        
        # Crest factor
        crest_factor = np.max(np.abs(filtered_data), axis=0) / (rms + 1e-8)
        
        # Combine features
        features = np.column_stack([rms, peak_to_peak, crest_factor])
        
        # Normalize
        normalized_data = (features - np.mean(features, axis=0)) / (np.std(features, axis=0) + 1e-8)
        
        return normalized_data
    
    def _preprocess_generic_sensors(self, data: np.ndarray, config: Dict) -> np.ndarray:
        """Generic sensor preprocessing"""
        
        # Clip to expected range
        min_val, max_val = config['range']
        clipped_data = np.clip(data, min_val, max_val)
        
        # Normalize to [-1, 1]
        normalized_data = 2 * (clipped_data - min_val) / (max_val - min_val) - 1
        
        # Apply smoothing
        b, a = signal.butter(4, 0.1, btype='low')
        smoothed_data = signal.filtfilt(b, a, normalized_data, axis=0)
        
        return smoothed_data


def create_feature_windows(
    data: np.ndarray, 
    window_size: int, 
    overlap: float = 0.5
) -> np.ndarray:
    """Create overlapping windows from time-series data"""
    
    step_size = int(window_size * (1 - overlap))
    n_windows = (len(data) - window_size) // step_size + 1
    
    windows = np.zeros((n_windows, window_size, data.shape[1]))
    
    for i in range(n_windows):
        start_idx = i * step_size
        end_idx = start_idx + window_size
        windows[i] = data[start_idx:end_idx]
    
    return windows


def extract_statistical_features(data: np.ndarray) -> np.ndarray:
    """Extract statistical features from sensor data"""
    
    features = []
    
    # Time domain features
    features.extend([
        np.mean(data, axis=0),      # Mean
        np.std(data, axis=0),       # Standard deviation
        np.var(data, axis=0),       # Variance
        np.min(data, axis=0),       # Minimum
        np.max(data, axis=0),       # Maximum
        np.median(data, axis=0),    # Median
        stats.skew(data, axis=0),   # Skewness
        stats.kurtosis(data, axis=0) # Kurtosis
    ])
    
    # Peak-to-peak
    features.append(np.max(data, axis=0) - np.min(data, axis=0))
    
    # RMS
    features.append(np.sqrt(np.mean(data**2, axis=0)))
    
    # Crest factor
    rms = np.sqrt(np.mean(data**2, axis=0))
    features.append(np.max(np.abs(data), axis=0) / (rms + 1e-8))
    
    return np.concatenate(features)


def extract_frequency_features(data: np.ndarray, fs: float = 1000) -> np.ndarray:
    """Extract frequency domain features"""
    
    features = []
    
    for i in range(data.shape[1]):
        # FFT
        fft_data = np.fft.fft(data[:, i])
        freqs = np.fft.fftfreq(len(data), 1/fs)
        
        # Power spectral density
        psd = np.abs(fft_data)**2
        
        # Frequency domain features
        features.extend([
            np.mean(psd),           # Mean power
            np.std(psd),            # Power standard deviation
            np.max(psd),            # Peak power
            freqs[np.argmax(psd)]   # Dominant frequency
        ])
    
    return np.array(features)