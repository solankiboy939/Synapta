#!/usr/bin/env python3
"""
🧠 Synapta: Intelligent Aircraft Health Monitoring Platform
Main execution script for production-ready AI system
"""

import sys
import logging
from pathlib import Path
from datetime import datetime
import time

# ASCII Art for Synapta
SYNAPTA_LOGO = """
╔═══════════════════════════════════════════════════════════════╗
║                                                               ║
║   ███████╗██╗   ██╗███╗   ██╗ █████╗ ██████╗ ████████╗ █████╗ ║
║   ██╔════╝╚██╗ ██╔╝████╗  ██║██╔══██╗██╔══██╗╚══██╔══╝██╔══██╗║
║   ███████╗ ╚████╔╝ ██╔██╗ ██║███████║██████╔╝   ██║   ███████║║
║   ╚════██║  ╚██╔╝  ██║╚██╗██║██╔══██║██╔═══╝    ██║   ██╔══██║║
║   ███████║   ██║   ██║ ╚████║██║  ██║██║        ██║   ██║  ██║║
║   ╚══════╝   ╚═╝   ╚═╝  ╚═══╝╚═╝  ╚═╝╚═╝        ╚═╝   ╚═╝  ╚═╝║
║                                                               ║
║           🧠 Intelligent Aircraft Health Monitoring           ║
║              Connecting Data • Insights • Decisions          ║
╚═══════════════════════════════════════════════════════════════╝
"""

# Setup enhanced logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - 🧠 Synapta - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('synapta.log')
    ]
)

logger = logging.getLogger(__name__)

def print_synapta_header():
    """Display Synapta branding"""
    print(SYNAPTA_LOGO)
    print("🚀 Starting Synapta Intelligence Platform")
    print("=" * 80)
    print(f"⏰ Launch Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"🖥️  System: Production-Ready AI for Aircraft Health Monitoring")
    print("=" * 80)

def main():
    """Main Synapta execution function"""
    print_synapta_header()
    
    start_time = datetime.now()
    
    try:
        # Import Synapta modules
        from src.data.simple_data_pipeline import create_data_pipeline
        from src.training.simple_trainer import train_all_models
        
        # Phase 1: Neural Data Processing
        print("\n🔗 PHASE 1: SYNAPTA NEURAL DATA PROCESSING")
        print("-" * 60)
        print("🧠 Activating multi-modal data fusion...")
        
        pipeline = create_data_pipeline()
        processing_results = pipeline.process_all_datasets()
        
        # Enhanced results display
        total_processed = sum(r.samples_processed for r in processing_results.values())
        total_failed = sum(r.samples_failed for r in processing_results.values())
        success_rate = total_processed/(total_processed+total_failed)*100 if (total_processed+total_failed) > 0 else 0
        
        print(f"✅ Synapta Data Processing Completed:")
        print(f"   🔢 Total samples processed: {total_processed:,}")
        print(f"   ❌ Total samples failed: {total_failed:,}")
        print(f"   📊 Success rate: {success_rate:.1f}%")
        print(f"   ⚡ Neural efficiency: {'EXCELLENT' if success_rate > 95 else 'GOOD' if success_rate > 85 else 'NEEDS IMPROVEMENT'}")
        
        print("\n📈 Dataset Processing Results:")
        for name, result in processing_results.items():
            status = "🟢" if result.samples_processed > 0 else "🔴"
            print(f"   {status} {name}: {result.samples_processed} samples ({result.processing_time:.1f}s)")
        
        # Phase 2: Neural Network Training
        print("\n🤖 PHASE 2: SYNAPTA NEURAL NETWORK TRAINING")
        print("-" * 60)
        print("🧠 Training Synapta intelligence modules...")
        
        training_results = train_all_models()
        
        # Enhanced training results
        print(f"✅ Synapta Neural Training Completed:")
        
        module_names = {
            "anomaly_detection": "🔍 SynapSense (Anomaly Detection)",
            "damage_detection": "👁️ SynapVision (Damage Detection)", 
            "prognostics": "🔮 SynapPredict (Prognostics)"
        }
        
        for result in training_results:
            module_name = module_names.get(result.model_name, result.model_name)
            performance = f"{result.best_val_metric:.1%}" if result.model_name != "prognostics" else f"{result.best_val_metric:.2f} MAE"
            
            print(f"   ✨ {module_name}")
            print(f"      📊 Performance: {performance}")
            print(f"      📁 Dataset: {result.dataset_name}")
            print(f"      ⏱️ Training time: {result.training_time:.1f}s")
            print(f"      💾 Model saved: {result.model_path}")
        
        # Phase 3: Synapta Intelligence Summary
        total_time = (datetime.now() - start_time).total_seconds()
        
        print("\n🎉 SYNAPTA INTELLIGENCE PLATFORM ACTIVATED!")
        print("=" * 80)
        print(f"⏱️  Total execution time: {total_time:.2f} seconds")
        print(f"🧠 Neural modules trained: {len(training_results)}")
        print(f"📊 Data samples processed: {total_processed:,}")
        
        print("\n🎯 SYNAPTA PERFORMANCE DASHBOARD:")
        print("-" * 50)
        
        for result in training_results:
            if result.model_name == "anomaly_detection":
                accuracy = result.best_val_metric
                status = "🟢 PRODUCTION READY" if accuracy > 0.95 else "🟡 GOOD" if accuracy > 0.85 else "🔴 NEEDS IMPROVEMENT"
                print(f"   🔍 SynapSense Accuracy: {accuracy:.1%} - {status}")
                
            elif result.model_name == "damage_detection":
                accuracy = result.best_val_metric
                status = "🟢 PRODUCTION READY" if accuracy > 0.90 else "🟡 GOOD" if accuracy > 0.80 else "🔴 NEEDS IMPROVEMENT"
                print(f"   👁️ SynapVision Accuracy: {accuracy:.1%} - {status}")
                
            elif result.model_name == "prognostics":
                mae = result.best_val_metric
                status = "🟢 PRODUCTION READY" if mae < 20 else "🟡 GOOD" if mae < 50 else "🔴 NEEDS IMPROVEMENT"
                print(f"   🔮 SynapPredict MAE: {mae:.2f} cycles - {status}")
        
        print("\n🚀 SYNAPTA DEPLOYMENT STATUS:")
        print("-" * 40)
        
        # Calculate overall readiness
        ready_modules = 0
        total_modules = len(training_results)
        
        for result in training_results:
            if result.model_name in ["anomaly_detection", "damage_detection"]:
                if result.best_val_metric > 0.85:
                    ready_modules += 1
            else:  # prognostics
                if result.best_val_metric < 50:
                    ready_modules += 1
        
        readiness_percentage = (ready_modules / total_modules) * 100 if total_modules > 0 else 0
        
        if readiness_percentage >= 100:
            deployment_status = "🟢 FULLY READY FOR AIRBUS DEPLOYMENT"
        elif readiness_percentage >= 66:
            deployment_status = "🟡 MOSTLY READY - MINOR OPTIMIZATIONS NEEDED"
        else:
            deployment_status = "🔴 NEEDS IMPROVEMENT BEFORE DEPLOYMENT"
        
        print(f"   📊 Overall Readiness: {readiness_percentage:.0f}%")
        print(f"   🎯 Status: {deployment_status}")
        
        print("\n🛩️ SYNAPTA: READY TO REVOLUTIONIZE AIRCRAFT MAINTENANCE!")
        print("🧠 Neural connections established. Intelligence activated.")
        print("✨ The future of aviation safety is here.")
        
        # Save execution summary
        summary = {
            "execution_time": total_time,
            "samples_processed": total_processed,
            "success_rate": success_rate,
            "modules_trained": len(training_results),
            "readiness_percentage": readiness_percentage,
            "timestamp": datetime.now().isoformat()
        }
        
        import json
        with open("synapta_execution_summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        
        print(f"\n📄 Execution summary saved to: synapta_execution_summary.json")
        
    except ImportError as e:
        print(f"❌ Synapta Neural Dependencies Missing: {e}")
        print("\n💡 Install Synapta requirements:")
        print("   pip install torch numpy pandas scikit-learn opencv-python matplotlib")
        print("   pip install streamlit plotly fastapi uvicorn")
        sys.exit(1)
        
    except FileNotFoundError as e:
        print(f"❌ Synapta Data Not Found: {e}")
        print("\n💡 Ensure your aircraft data is properly located:")
        print("   data/external/sensor_timeseries/")
        print("   data/external/composite_damage/thermographic/")
        print("   data/external/nasa/turbofan_engine/")
        sys.exit(1)
        
    except Exception as e:
        print(f"❌ Synapta Neural Training Failed: {e}")
        logger.error(f"Synapta training failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()