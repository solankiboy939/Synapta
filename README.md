# Data Directory Structure

## Overview
This directory contains all datasets used in the DeepSHM project, organized by processing stage and data type.

## Directory Structure

### `/raw`
Original, immutable datasets as downloaded/received:
- Sensor time-series data (FBG, acoustic emission)
- Ultrasonic C-scan images
- Thermographic inspection images
- Flight operational data (ACARS/QAR)

### `/external`
External datasets and benchmarks:
- NASA PCoE datasets
- IASC-ASD SHM benchmark data
- IEEE DataPort composite damage datasets
- Academic research datasets

### `/interim`
Intermediate data that has been transformed:
- Cleaned sensor signals
- Preprocessed images
- Feature-engineered datasets
- Synchronized multi-modal data

### `/processed`
Final datasets ready for model training:
- Train/validation/test splits
- Normalized and scaled features
- Augmented datasets
- Model-ready tensors

## Key Datasets to Acquire

### 1. NASA Prognostics Center of Excellence (PCoE)
- **URL**: https://www.nasa.gov/content/prognostics-center-of-excellence-data-set-repository
- **Focus**: Bearing datasets, turbofan engine degradation
- **Relevance**: Time-series prognostics methodologies

### 2. IASC-ASCE Structural Health Monitoring
- **URL**: http://www.iasc-asce.org/
- **Focus**: Benchmark problems for SHM
- **Relevance**: Structural damage detection algorithms

### 3. Composite Damage Datasets
- **Sources**: Academic papers, IEEE DataPort
- **Types**: Ultrasonic C-scans, impact damage images
- **Labels**: Damage type, size, location

### 4. Simulated Data Generation
For missing data types, consider:
- Physics-based FEM simulations (ANSYS, Abaqus)
- Synthetic sensor data generation
- GANs for image augmentation

## Data Preprocessing Pipeline

1. **Raw Data Ingestion** → `/raw`
2. **Quality Assessment** → Data validation, missing value analysis
3. **Cleaning & Filtering** → `/interim`
4. **Feature Engineering** → Domain-specific features
5. **Normalization & Scaling** → `/processed`
6. **Train/Test Splitting** → Ready for ML models

## Usage Examples

```python
# Load processed sensor data
import pandas as pd
sensor_data = pd.read_csv('processed/sensor_timeseries_train.csv')

# Load damage images
from PIL import Image
damage_img = Image.open('processed/damage_images/sample_001.png')
```