#!/usr/bin/env python3
"""
🧠 Synapta: Intelligent Aircraft Health Monitoring Platform
Main execution script for production-ready neural intelligence system
"""

import sys
import logging
from pathlib import Path
from datetime import datetime

# Setup basic logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - 🧠 Synapta - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)

def main():
    """Main Synapta execution function"""
    print("🧠 Starting Synapta Intelligence Platform")
    print("=" * 60)
    print("🔗 Connecting Data • Insights • Decisions")
    print("=" * 60)
    
    start_time = datetime.now()
    
    try:
        # Import Synapta modules
        from src.data.simple_data_pipeline import create_data_pipeline
        from src.training.simple_trainer import train_all_models
        
        # Step 1: Neural Data Processing
        print("\n🔗 STEP 1: SYNAPTA NEURAL DATA PROCESSING")
        print("-" * 40)
        
        pipeline = create_data_pipeline()
        processing_results = pipeline.process_all_datasets()
        
        # Show processing results
        total_processed = sum(r.samples_processed for r in processing_results.values())
        total_failed = sum(r.samples_failed for r in processing_results.values())
        
        print(f"✅ Synapta Data Processing Completed:")
        print(f"   • Total samples processed: {total_processed:,}")
        print(f"   • Total samples failed: {total_failed:,}")
        print(f"   • Success rate: {total_processed/(total_processed+total_failed)*100:.1f}%")
        
        for name, result in processing_results.items():
            print(f"   • {name}: {result.samples_processed} samples ({result.processing_time:.1f}s)")
        
        # Step 2: Neural Network Training
        print("\n🤖 STEP 2: SYNAPTA NEURAL NETWORK TRAINING")
        print("-" * 40)
        
        training_results = train_all_models()
        
        # Show training results with Synapta module names
        module_names = {
            "anomaly_detection": "🔍 SynapSense (Anomaly Detection)",
            "damage_detection": "👁️ SynapVision (Damage Detection)", 
            "prognostics": "🔮 SynapPredict (Prognostics)"
        }
        
        print(f"✅ Synapta Neural Training Completed:")
        for result in training_results:
            module_name = module_names.get(result.model_name, result.model_name)
            print(f"   • {module_name}: {result.best_val_metric:.4f} ({result.training_time:.1f}s)")
            print(f"     Dataset: {result.dataset_name}")
            print(f"     Model saved: {result.model_path}")
        
        # Summary
        total_time = (datetime.now() - start_time).total_seconds()
        
        print("\n🎉 SYNAPTA INTELLIGENCE PLATFORM ACTIVATED!")
        print("=" * 60)
        print(f"Total execution time: {total_time:.2f} seconds")
        print(f"Neural modules trained: {len(training_results)}")
        print(f"Data samples processed: {total_processed:,}")
        
        print("\n📈 SYNAPTA PERFORMANCE SUMMARY:")
        for result in training_results:
            if result.model_name == "anomaly_detection":
                print(f"   • 🔍 SynapSense Accuracy: {result.best_val_metric:.1%}")
            elif result.model_name == "damage_detection":
                print(f"   • 👁️ SynapVision Accuracy: {result.best_val_metric:.1%}")
            elif result.model_name == "prognostics":
                print(f"   • 🔮 SynapPredict MAE: {result.best_val_metric:.2f} cycles")
        
        print("\n🎯 PRODUCTION READINESS:")
        for result in training_results:
            if result.model_name in ["anomaly_detection", "damage_detection"]:
                if result.best_val_metric > 0.85:
                    status = "✅ READY FOR PRODUCTION"
                elif result.best_val_metric > 0.75:
                    status = "⚠️  NEEDS IMPROVEMENT"
                else:
                    status = "❌ NOT READY"
            else:  # prognostics
                if result.best_val_metric < 20:
                    status = "✅ READY FOR PRODUCTION"
                elif result.best_val_metric < 50:
                    status = "⚠️  NEEDS IMPROVEMENT"
                else:
                    status = "❌ NOT READY"
            
            module_name = module_names.get(result.model_name, result.model_name)
            print(f"   • {module_name}: {status}")
        
        print("\n🛩️ Synapta ready for Airbus deployment!")
        print("🧠 Neural connections established. Intelligence activated.")
        
    except ImportError as e:
        print(f"❌ Missing Synapta dependencies: {e}")
        print("\n💡 Please install required packages:")
        print("   pip install torch numpy pandas scikit-learn opencv-python matplotlib")
        sys.exit(1)
        
    except FileNotFoundError as e:
        print(f"❌ Synapta data files not found: {e}")
        print("\n💡 Make sure your data is in the correct location:")
        print("   data/external/sensor_timeseries/")
        print("   data/external/composite_damage/thermographic/")
        print("   data/external/nasa/turbofan_engine/")
        sys.exit(1)
        
    except Exception as e:
        print(f"❌ Synapta training failed: {e}")
        logger.error(f"Synapta training failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()