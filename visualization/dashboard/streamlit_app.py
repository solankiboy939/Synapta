"""
Streamlit dashboard for DeepSHM system
Real-time monitoring and visualization of structural health
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import time
from pathlib import Path
import sys

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

# Configure page
st.set_page_config(
    page_title="DeepSHM - Structural Health Monitor",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .alert-critical {
        background-color: #ffebee;
        border-left: 4px solid #f44336;
        padding: 1rem;
        border-radius: 0.5rem;
    }
    .alert-warning {
        background-color: #fff3e0;
        border-left: 4px solid #ff9800;
        padding: 1rem;
        border-radius: 0.5rem;
    }
    .alert-normal {
        background-color: #e8f5e8;
        border-left: 4px solid #4caf50;
        padding: 1rem;
        border-radius: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)


def generate_mock_sensor_data(n_points=100):
    """Generate mock sensor data for demonstration"""
    timestamps = pd.date_range(
        start=datetime.now() - timedelta(minutes=n_points),
        end=datetime.now(),
        periods=n_points
    )
    
    # Simulate 4 FBG sensors with some anomalies
    np.random.seed(42)
    base_signal = np.sin(np.linspace(0, 4*np.pi, n_points))
    
    data = {
        'timestamp': timestamps,
        'sensor_1': base_signal + 0.1 * np.random.randn(n_points),
        'sensor_2': base_signal * 0.8 + 0.15 * np.random.randn(n_points),
        'sensor_3': base_signal * 1.2 + 0.12 * np.random.randn(n_points),
        'sensor_4': base_signal * 0.9 + 0.08 * np.random.randn(n_points),
    }
    
    # Add some anomalies
    anomaly_indices = [70, 75, 80]
    for idx in anomaly_indices:
        if idx < n_points:
            data['sensor_1'][idx] += 2.0
            data['sensor_2'][idx] += 1.5
    
    return pd.DataFrame(data)


def generate_mock_damage_data():
    """Generate mock damage detection results"""
    return {
        'damage_detected': True,
        'damage_type': 'Delamination',
        'confidence': 0.87,
        'location': {'x': 150, 'y': 200},
        'size_mm': 12.5,
        'severity': 'Medium',
        'rul_cycles': 450,
        'rul_uncertainty': 75
    }


def create_sensor_plot(df):
    """Create real-time sensor data plot"""
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=['FBG Sensor 1', 'FBG Sensor 2', 'FBG Sensor 3', 'FBG Sensor 4'],
        vertical_spacing=0.1
    )
    
    sensors = ['sensor_1', 'sensor_2', 'sensor_3', 'sensor_4']
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    
    for i, (sensor, color) in enumerate(zip(sensors, colors)):
        row = i // 2 + 1
        col = i % 2 + 1
        
        fig.add_trace(
            go.Scatter(
                x=df['timestamp'],
                y=df[sensor],
                mode='lines',
                name=f'Sensor {i+1}',
                line=dict(color=color, width=2),
                showlegend=False
            ),
            row=row, col=col
        )
        
        # Highlight anomalies
        anomaly_threshold = 1.5
        anomalies = df[abs(df[sensor]) > anomaly_threshold]
        if not anomalies.empty:
            fig.add_trace(
                go.Scatter(
                    x=anomalies['timestamp'],
                    y=anomalies[sensor],
                    mode='markers',
                    name=f'Anomalies {i+1}',
                    marker=dict(color='red', size=8, symbol='x'),
                    showlegend=False
                ),
                row=row, col=col
            )
    
    fig.update_layout(
        title="Real-Time Sensor Monitoring",
        height=400,
        showlegend=False
    )
    
    return fig


def create_damage_visualization():
    """Create damage localization visualization"""
    # Mock aircraft wing section
    wing_x = np.array([0, 100, 300, 400, 300, 100, 0])
    wing_y = np.array([50, 0, 0, 50, 100, 100, 50])
    
    fig = go.Figure()
    
    # Wing outline
    fig.add_trace(go.Scatter(
        x=wing_x, y=wing_y,
        mode='lines',
        fill='toself',
        fillcolor='lightblue',
        line=dict(color='blue', width=2),
        name='Wing Section'
    ))
    
    # Damage location
    damage_data = generate_mock_damage_data()
    if damage_data['damage_detected']:
        fig.add_trace(go.Scatter(
            x=[damage_data['location']['x']],
            y=[damage_data['location']['y']],
            mode='markers',
            marker=dict(
                color='red',
                size=20,
                symbol='x',
                line=dict(color='darkred', width=2)
            ),
            name=f"{damage_data['damage_type']}"
        ))
        
        # Damage area circle
        theta = np.linspace(0, 2*np.pi, 50)
        radius = damage_data['size_mm']
        circle_x = damage_data['location']['x'] + radius * np.cos(theta)
        circle_y = damage_data['location']['y'] + radius * np.sin(theta)
        
        fig.add_trace(go.Scatter(
            x=circle_x, y=circle_y,
            mode='lines',
            line=dict(color='red', width=2, dash='dash'),
            name='Damage Area',
            showlegend=False
        ))
    
    fig.update_layout(
        title="Damage Localization",
        xaxis_title="Position X (mm)",
        yaxis_title="Position Y (mm)",
        height=300,
        showlegend=True
    )
    
    return fig


def main():
    """Main dashboard application"""
    
    # Header
    st.markdown('<h1 class="main-header">🛩️ DeepSHM - Aircraft Structural Health Monitor</h1>', 
                unsafe_allow_html=True)
    
    # Sidebar controls
    st.sidebar.header("System Controls")
    
    # Auto-refresh toggle
    auto_refresh = st.sidebar.checkbox("Auto Refresh", value=True)
    refresh_interval = st.sidebar.slider("Refresh Interval (seconds)", 1, 10, 3)
    
    # Aircraft selection
    aircraft_id = st.sidebar.selectbox(
        "Aircraft ID",
        ["A350-001", "A350-002", "A320-101", "A380-001"]
    )
    
    # System status
    st.sidebar.header("System Status")
    st.sidebar.success("✅ All sensors online")
    st.sidebar.success("✅ AI models loaded")
    st.sidebar.info("📡 Data streaming active")
    
    # Main dashboard
    col1, col2, col3, col4 = st.columns(4)
    
    # Generate mock data
    sensor_df = generate_mock_sensor_data()
    damage_data = generate_mock_damage_data()
    
    # Key metrics
    with col1:
        st.metric(
            label="Flight Hours",
            value="1,247",
            delta="12 (today)"
        )
    
    with col2:
        st.metric(
            label="Anomaly Score",
            value="0.23",
            delta="-0.05",
            delta_color="inverse"
        )
    
    with col3:
        st.metric(
            label="RUL Estimate",
            value=f"{damage_data['rul_cycles']} cycles",
            delta=f"±{damage_data['rul_uncertainty']}"
        )
    
    with col4:
        st.metric(
            label="Confidence",
            value=f"{damage_data['confidence']:.1%}",
            delta="High"
        )
    
    # Alert section
    st.header("🚨 Active Alerts")
    
    if damage_data['damage_detected']:
        if damage_data['severity'] == 'Critical':
            alert_class = "alert-critical"
            icon = "🔴"
        elif damage_data['severity'] == 'Medium':
            alert_class = "alert-warning"
            icon = "🟡"
        else:
            alert_class = "alert-normal"
            icon = "🟢"
        
        st.markdown(f"""
        <div class="{alert_class}">
            <strong>{icon} {damage_data['damage_type']} Detected</strong><br>
            Location: ({damage_data['location']['x']}, {damage_data['location']['y']}) mm<br>
            Size: {damage_data['size_mm']} mm<br>
            Severity: {damage_data['severity']}<br>
            Confidence: {damage_data['confidence']:.1%}
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="alert-normal">
            <strong>🟢 No Critical Issues Detected</strong><br>
            All systems operating within normal parameters.
        </div>
        """, unsafe_allow_html=True)
    
    # Sensor monitoring
    st.header("📊 Real-Time Sensor Data")
    sensor_plot = create_sensor_plot(sensor_df)
    st.plotly_chart(sensor_plot, use_container_width=True)
    
    # Damage visualization
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("🎯 Damage Localization")
        damage_plot = create_damage_visualization()
        st.plotly_chart(damage_plot, use_container_width=True)
    
    with col2:
        st.header("📈 Prognostics")
        
        # RUL trend (mock data)
        rul_days = pd.date_range(start=datetime.now(), periods=30, freq='D')
        rul_values = np.linspace(damage_data['rul_cycles'], 
                                damage_data['rul_cycles'] - 100, 30)
        rul_values += np.random.normal(0, 10, 30)  # Add noise
        
        rul_fig = go.Figure()
        rul_fig.add_trace(go.Scatter(
            x=rul_days,
            y=rul_values,
            mode='lines+markers',
            name='RUL Prediction',
            line=dict(color='orange', width=3)
        ))
        
        rul_fig.update_layout(
            title="RUL Trend (30 days)",
            xaxis_title="Date",
            yaxis_title="Remaining Cycles",
            height=300
        )
        
        st.plotly_chart(rul_fig, use_container_width=True)
    
    # Data table
    st.header("📋 Recent Sensor Readings")
    st.dataframe(
        sensor_df.tail(10).round(3),
        use_container_width=True
    )
    
    # Auto-refresh
    if auto_refresh:
        time.sleep(refresh_interval)
        st.rerun()


if __name__ == "__main__":
    main()