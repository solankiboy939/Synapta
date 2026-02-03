#!/usr/bin/env python3
"""
Project structure setup script for DeepSHM
Creates the complete directory structure and initial files
"""

import os
from pathlib import Path

def create_project_structure():
    """Create the complete project directory structure"""
    
    # Define the project structure
    structure = {
        'data': [
            'raw',
            'processed', 
            'external',
            'interim'
        ],
        'models': [
            'anomaly_detection',
            'damage_localization', 
            'prognostics',
            'fusion'
        ],
        'preprocessing': [
            'sensor_data',
            'image_data',
            'operational_data'
        ],
        'experiments': [
            'configs',
            'results',
            'logs'
        ],
        'visualization': [
            'dashboard',
            'plots',
            'reports'
        ],
        'tests': [
            'unit',
            'integration'
        ],
        'docs': [
            'api',
            'tutorials',
            'papers'
        ],
        'notebooks': [],
        'scripts': [],
        'utils': []
    }
    
    # Create directories
    for main_dir, subdirs in structure.items():
        Path(main_dir).mkdir(exist_ok=True)
        print(f"Created directory: {main_dir}/")
        
        for subdir in subdirs:
            subdir_path = Path(main_dir) / subdir
            subdir_path.mkdir(exist_ok=True)
            print(f"Created directory: {subdir_path}/")
            
            # Create __init__.py for Python packages
            if main_dir in ['models', 'preprocessing', 'utils', 'tests']:
                init_file = subdir_path / '__init__.py'
                init_file.touch()
    
    # Create root __init__.py files
    for root_dir in ['models', 'preprocessing', 'utils', 'tests', 'visualization']:
        init_file = Path(root_dir) / '__init__.py'
        init_file.touch()
    
    print("\nProject structure created successfully!")
    print("\nNext steps:")
    print("1. Run: pip install -r requirements.txt")
    print("2. Start with data collection in data/external/")
    print("3. Begin with baseline models in models/")
    print("4. Use notebooks/ for exploratory analysis")

if __name__ == "__main__":
    create_project_structure()