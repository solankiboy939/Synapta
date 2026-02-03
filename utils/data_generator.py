"""
Synthetic data generator for DeepSHM experiments
Creates realistic sensor data with various types of anomalies
"""

import numpy as np
from typing import Tuple, List, Optional
import scipy.signal as signal
from dataclasses import dataclass


@dataclass
class SensorConfig:
    """Configuration for individual sensor characteristics"""
    baseline_freq: float = 50.0      # Hz
    noise_level: float = 0.1
    drift_rate: float = 0.001
    sensitivity: float = 1.0


class SyntheticSensorDataGenerator:
    """
    Generate synthetic sensor data for structural health monitoring
    Simulates FBG sensors, acoustic emission, strain gauges, etc.
    """
    
    def __init__(self, config: dict):
        self.config = config
        self.n_sensors = config.get('input_channels', 4)
        self.sampling_rate = config.get('sampling_rate', 1000)  # Hz
        self.sensor_configs = self._create_sensor_configs()
        
    def _create_sensor_configs(self) -> List[SensorConfig]:
        """Create individual sensor configurations"""
        configs = []
        for i in range(self.n_sensors):
            config = SensorConfig(
                baseline_freq=50.0 + i * 10,  # Different frequencies
                noise_level=0.05 + i * 0.02,
                drift_rate=0.001 * (1 + i * 0.5),
                sensitivity=1.0 + i * 0.1
            )
            configs.append(config)
        return configs
    
    def generate_normal_data(self, n_samples: int, sequence_length: int) -> np.ndarray:
        """
        Generate normal (healthy) sensor data
        
        Args:
            n_samples: Number of sequences to generate
            sequence_length: Length of each sequence
            
        Returns:
            Array of shape (n_samples, n_sensors, sequence_length)
        """
        data = np.zeros((n_samples, self.n_sensors, sequence_length))
        
        for sample_idx in range(n_samples):
            for sensor_idx, sensor_config in enumerate(self.sensor_configs):
                # Time vector
                t = np.linspace(0, sequence_length / self.sampling_rate, sequence_length)
                
                # Base signal (combination of sinusoids)
                signal_data = (
                    np.sin(2 * np.pi * sensor_config.baseline_freq * t) +
                    0.3 * np.sin(2 * np.pi * sensor_config.baseline_freq * 2 * t) +
                    0.1 * np.sin(2 * np.pi * sensor_config.baseline_freq * 3 * t)
                )
                
                # Add slow drift
                drift = sensor_config.drift_rate * t
                signal_data += drift
                
                # Add noise
                noise = sensor_config.noise_level * np.random.randn(sequence_length)
                signal_data += noise
                
                # Apply sensitivity
                signal_data *= sensor_config.sensitivity
                
                data[sample_idx, sensor_idx, :] = signal_data
        
        return data
    
    def generate_anomaly_data(self, n_samples: int, sequence_length: int) -> np.ndarray:
        """
        Generate anomalous sensor data with various types of defects
        
        Args:
            n_samples: Number of sequences to generate
            sequence_length: Length of each sequence
            
        Returns:
            Array of shape (n_samples, n_sensors, sequence_length)
        """
        data = np.zeros((n_samples, self.n_sensors, sequence_length))
        
        anomaly_types = [
            'impact_damage',
            'crack_propagation', 
            'delamination',
            'sensor_drift',
            'frequency_shift'
        ]
        
        for sample_idx in range(n_samples):
            # Start with normal data
            normal_sample = self.generate_normal_data(1, sequence_length)[0]
            
            # Choose random anomaly type
            anomaly_type = np.random.choice(anomaly_types)
            
            # Apply anomaly
            if anomaly_type == 'impact_damage':
                anomalous_sample = self._add_impact_damage(normal_sample, sequence_length)
            elif anomaly_type == 'crack_propagation':
                anomalous_sample = self._add_crack_propagation(normal_sample, sequence_length)
            elif anomaly_type == 'delamination':
                anomalous_sample = self._add_delamination(normal_sample, sequence_length)
            elif anomaly_type == 'sensor_drift':
                anomalous_sample = self._add_sensor_drift(normal_sample, sequence_length)
            elif anomaly_type == 'frequency_shift':
                anomalous_sample = self._add_frequency_shift(normal_sample, sequence_length)
            else:
                anomalous_sample = normal_sample
            
            data[sample_idx] = anomalous_sample
        
        return data
    
    def _add_impact_damage(self, normal_data: np.ndarray, sequence_length: int) -> np.ndarray:
        """Simulate impact damage - sudden spike followed by oscillations"""
        data = normal_data.copy()
        
        # Random impact location
        impact_time = np.random.randint(sequence_length // 4, 3 * sequence_length // 4)
        impact_duration = np.random.randint(10, 50)
        
        # Impact affects multiple sensors with different intensities
        for sensor_idx in range(self.n_sensors):
            impact_strength = np.random.uniform(2.0, 5.0)
            
            # Sudden spike
            data[sensor_idx, impact_time] += impact_strength
            
            # Decaying oscillations
            decay_length = min(impact_duration, sequence_length - impact_time)
            t_decay = np.arange(decay_length)
            decay_signal = (
                impact_strength * 0.5 * 
                np.exp(-t_decay / 10) * 
                np.sin(2 * np.pi * 100 * t_decay / self.sampling_rate)
            )
            
            end_idx = min(impact_time + decay_length, sequence_length)
            data[sensor_idx, impact_time:end_idx] += decay_signal[:end_idx - impact_time]
        
        return data
    
    def _add_crack_propagation(self, normal_data: np.ndarray, sequence_length: int) -> np.ndarray:
        """Simulate crack propagation - gradual amplitude increase"""
        data = normal_data.copy()
        
        # Crack starts at random time and grows
        crack_start = np.random.randint(0, sequence_length // 2)
        growth_rate = np.random.uniform(0.001, 0.005)
        
        for sensor_idx in range(self.n_sensors):
            # Some sensors more affected than others
            if np.random.random() < 0.7:  # 70% chance sensor is affected
                sensitivity = np.random.uniform(0.5, 2.0)
                
                for t in range(crack_start, sequence_length):
                    # Gradual amplitude increase
                    amplitude_factor = 1 + growth_rate * (t - crack_start) * sensitivity
                    data[sensor_idx, t] *= amplitude_factor
        
        return data
    
    def _add_delamination(self, normal_data: np.ndarray, sequence_length: int) -> np.ndarray:
        """Simulate delamination - frequency content changes"""
        data = normal_data.copy()
        
        # Delamination affects frequency response
        for sensor_idx in range(self.n_sensors):
            if np.random.random() < 0.6:  # 60% chance sensor is affected
                # Apply low-pass filter to simulate stiffness reduction
                cutoff_freq = np.random.uniform(0.3, 0.7)  # Normalized frequency
                b, a = signal.butter(4, cutoff_freq, btype='low')
                data[sensor_idx] = signal.filtfilt(b, a, data[sensor_idx])
                
                # Add some high-frequency noise
                noise_amplitude = np.random.uniform(0.1, 0.3)
                high_freq_noise = noise_amplitude * np.random.randn(sequence_length)
                data[sensor_idx] += high_freq_noise
        
        return data
    
    def _add_sensor_drift(self, normal_data: np.ndarray, sequence_length: int) -> np.ndarray:
        """Simulate sensor drift - baseline shift"""
        data = normal_data.copy()
        
        # Random sensor experiences drift
        affected_sensor = np.random.randint(0, self.n_sensors)
        
        # Linear or exponential drift
        t = np.linspace(0, 1, sequence_length)
        if np.random.random() < 0.5:
            # Linear drift
            drift_rate = np.random.uniform(-2.0, 2.0)
            drift = drift_rate * t
        else:
            # Exponential drift
            drift_rate = np.random.uniform(0.5, 2.0)
            drift = drift_rate * (np.exp(t) - 1)
        
        data[affected_sensor] += drift
        
        return data
    
    def _add_frequency_shift(self, normal_data: np.ndarray, sequence_length: int) -> np.ndarray:
        """Simulate frequency shift due to structural changes"""
        data = normal_data.copy()
        
        # Frequency shift affects all sensors
        shift_factor = np.random.uniform(0.8, 1.2)  # ±20% frequency shift
        
        for sensor_idx in range(self.n_sensors):
            # Apply frequency domain manipulation
            fft_data = np.fft.fft(data[sensor_idx])
            freqs = np.fft.fftfreq(sequence_length, 1/self.sampling_rate)
            
            # Shift frequencies
            shifted_freqs = freqs * shift_factor
            
            # Interpolate to new frequency grid (simplified approach)
            # In practice, would use more sophisticated frequency shifting
            data[sensor_idx] *= shift_factor
        
        return data
    
    def generate_mixed_dataset(
        self, 
        n_normal: int, 
        n_anomalous: int, 
        sequence_length: int,
        anomaly_ratio: float = 0.1
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate a mixed dataset with specified normal/anomalous ratio
        
        Returns:
            Tuple of (data, labels) where labels are 0=normal, 1=anomalous
        """
        # Generate data
        normal_data = self.generate_normal_data(n_normal, sequence_length)
        anomaly_data = self.generate_anomaly_data(n_anomalous, sequence_length)
        
        # Combine data
        X = np.vstack([normal_data, anomaly_data])
        y = np.hstack([np.zeros(n_normal), np.ones(n_anomalous)])
        
        # Shuffle
        indices = np.random.permutation(len(X))
        X, y = X[indices], y[indices]
        
        return X, y


if __name__ == "__main__":
    # Test the data generator
    config = {
        'input_channels': 4,
        'sampling_rate': 1000
    }
    
    generator = SyntheticSensorDataGenerator(config)
    
    # Generate test data
    normal_data = generator.generate_normal_data(10, 1024)
    anomaly_data = generator.generate_anomaly_data(10, 1024)
    
    print(f"Normal data shape: {normal_data.shape}")
    print(f"Anomaly data shape: {anomaly_data.shape}")
    print(f"Normal data range: [{normal_data.min():.3f}, {normal_data.max():.3f}]")
    print(f"Anomaly data range: [{anomaly_data.min():.3f}, {anomaly_data.max():.3f}]")