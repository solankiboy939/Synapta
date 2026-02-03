#!/usr/bin/env python3
"""
Simple script to run DeepSHM with real data
"""

import asyncio
import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent))

from scripts.run_production_training import main

if __name__ == "__main__":
    print("🚀 Starting DeepSHM Production Training with Real Data")
    print("=" * 60)
    
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n⚠️  Training interrupted by user")
    except Exception as e:
        print(f"❌ Training failed: {e}")
        sys.exit(1)