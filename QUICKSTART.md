# DeepSHM Quick Start Guide

## 🚀 Getting Started

### 1. Environment Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Verify installation
python -c "import torch; print(f'PyTorch version: {torch.__version__}')"
```

### 2. Run Baseline Experiment

```bash
# Run the baseline anomaly detection experiment
python experiments/baseline_experiment.py
```

This will:
- Generate synthetic sensor data
- Train a 1D CNN for anomaly detection
- Evaluate the model and save results
- Create visualizations in `experiments/results/baseline/`

### 3. Launch Interactive Dashboard

```bash
# Start the Streamlit dashboard
streamlit run visualization/dashboard/streamlit_app.py
```

Navigate to `http://localhost:8501` to see the real-time monitoring interface.

## 📊 Understanding the Results

### Baseline Experiment Output
- **Model Performance**: Check `experiments/results/baseline/experiment_results.json`
- **Training Curves**: View `experiments/results/baseline/training_curves.png`
- **Detection Results**: See `experiments/results/baseline/detection_results.png`

### Key Metrics to Watch
- **Accuracy**: Overall classification accuracy
- **Precision**: How many detected anomalies are real
- **Recall**: How many real anomalies are detected
- **F1-Score**: Harmonic mean of precision and recall
- **AUC-ROC**: Area under ROC curve (higher is better)

## 🔧 Customization

### Modify Model Architecture
Edit `models/anomaly_detection/sensor_anomaly_cnn.py`:
```python
# Change network depth
'hidden_dims': [32, 64, 128, 64],  # Smaller network
'hidden_dims': [128, 256, 512, 256],  # Larger network

# Adjust input parameters
'input_channels': 8,  # More sensors
'sequence_length': 2048,  # Longer sequences
```

### Generate Different Anomaly Types
Modify `utils/data_generator.py`:
```python
# Focus on specific anomaly types
anomaly_types = ['impact_damage', 'crack_propagation']  # Only these types

# Adjust anomaly severity
impact_strength = np.random.uniform(5.0, 10.0)  # Stronger impacts
```

### Dashboard Customization
Edit `visualization/dashboard/streamlit_app.py`:
```python
# Change refresh rate
refresh_interval = st.sidebar.slider("Refresh Interval (seconds)", 1, 30, 5)

# Add new metrics
st.metric(label="Custom Metric", value="123", delta="5")
```

## 📈 Next Steps

### 1. Real Data Integration
- Replace synthetic data with actual sensor readings
- Implement data preprocessing pipelines
- Add data validation and quality checks

### 2. Advanced Models
- Implement damage localization (2D CNN for images)
- Add prognostics module (LSTM + Bayesian NN)
- Create multi-modal fusion architecture

### 3. Explainable AI
- Add Grad-CAM visualization
- Implement SHAP explanations
- Create attention mechanism visualizations

### 4. Production Deployment
- Add model versioning and MLOps
- Implement real-time data streaming
- Create alerting and notification systems

## 🛠️ Development Workflow

### Adding New Models
1. Create model class inheriting from `BaseModel`
2. Implement required methods (`forward`, `compute_loss`)
3. Add configuration in experiment scripts
4. Create unit tests in `tests/`

### Data Pipeline
1. Add new data sources in `data/external/`
2. Create preprocessing scripts in `preprocessing/`
3. Update data generators in `utils/data_generator.py`
4. Validate with unit tests

### Visualization
1. Add plotting functions in `utils/visualization.py`
2. Update dashboard in `visualization/dashboard/`
3. Create static reports in `visualization/reports/`

## 🎯 Project Goals Alignment

This framework directly addresses Airbus's needs:

- **Real Industrial Problem**: CFRP damage detection and prognosis
- **Cost Impact**: Reduces AOG time and maintenance costs
- **Technical Innovation**: Multi-modal AI with uncertainty quantification
- **Regulatory Compliance**: Explainable AI for aviation certification
- **Scalability**: Modular architecture for different aircraft types

## 📚 Additional Resources

- **NASA PCoE Data**: https://www.nasa.gov/content/prognostics-center-of-excellence-data-set-repository
- **IASC-ASCE SHM**: http://www.iasc-asce.org/
- **Composite Materials**: Research papers in `docs/papers/`
- **Aviation Standards**: DO-178C, ARP4754A for software certification

## 🤝 Contributing

1. Fork the repository
2. Create feature branch: `git checkout -b feature/new-model`
3. Add tests for new functionality
4. Submit pull request with detailed description

## 📞 Support

For questions or issues:
1. Check existing documentation in `docs/`
2. Review example notebooks in `notebooks/`
3. Create GitHub issue with detailed description

---

**Ready to revolutionize aircraft maintenance with AI? Let's build the future of structural health monitoring! ✈️🤖**