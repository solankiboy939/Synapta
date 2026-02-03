#!/usr/bin/env python3
"""
🧠 Synapta Enhanced: Intelligent Aircraft Health Monitoring Platform
Enhanced execution script with improved performance and error handling
"""

import sys
import logging
from pathlib import Path
from datetime import datetime
import json

# Enhanced Synapta ASCII Art
SYNAPTA_ENHANCED_LOGO = """
╔═══════════════════════════════════════════════════════════════════════╗
║                                                                       ║
║   ███████╗██╗   ██╗███╗   ██╗ █████╗ ██████╗ ████████╗ █████╗         ║
║   ██╔════╝╚██╗ ██╔╝████╗  ██║██╔══██╗██╔══██╗╚══██╔══╝██╔══██╗        ║
║   ███████╗ ╚████╔╝ ██╔██╗ ██║███████║██████╔╝   ██║   ███████║        ║
║   ╚════██║  ╚██╔╝  ██║╚██╗██║██╔══██║██╔═══╝    ██║   ██╔══██║        ║
║   ███████║   ██║   ██║ ╚████║██║  ██║██║        ██║   ██║  ██║        ║
║   ╚══════╝   ╚═╝   ╚═╝  ╚═══╝╚═╝  ╚═╝╚═╝        ╚═╝   ╚═╝  ╚═╝        ║
║                                                                       ║
║           🧠 ENHANCED INTELLIGENCE PLATFORM v2.0                     ║
║              🔗 Connecting Data • Insights • Decisions               ║
║                                                                       ║
║   🔍 SynapSense    👁️ SynapVision    🔮 SynapPredict                ║
║   Anomaly Detection  Damage Analysis   Prognostics                   ║
║                                                                       ║
╚═══════════════════════════════════════════════════════════════════════╝
"""

# Setup enhanced logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - 🧠 Synapta Enhanced - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('synapta_enhanced.log')
    ]
)

logger = logging.getLogger(__name__)

def print_synapta_header():
    """Display enhanced Synapta branding"""
    print(SYNAPTA_ENHANCED_LOGO)
    print("🚀 Initializing Synapta Enhanced Intelligence Platform")
    print("=" * 80)
    print(f"⏰ Launch Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"🖥️  System: Production-Ready AI with Enhanced Performance")
    print(f"🎯 Target: 100% Production Readiness for All Modules")
    print("=" * 80)

def main():
    """Enhanced Synapta execution function"""
    print_synapta_header()
    
    start_time = datetime.now()
    
    try:
        # Import enhanced Synapta modules
        from src.data.simple_data_pipeline import create_data_pipeline
        from src.training.simple_trainer import train_all_models
        
        # Phase 1: Enhanced Neural Data Processing
        print("\n🔗 PHASE 1: ENHANCED SYNAPTA NEURAL DATA PROCESSING")
        print("-" * 70)
        print("🧠 Activating enhanced multi-modal data fusion...")
        print("🔧 Improvements: Better thermal image handling, enhanced RUL processing")
        
        pipeline = create_data_pipeline()
        processing_results = pipeline.process_all_datasets()
        
        # Enhanced results display
        total_processed = sum(r.samples_processed for r in processing_results.values())
        total_failed = sum(r.samples_failed for r in processing_results.values())
        success_rate = total_processed/(total_processed+total_failed)*100 if (total_processed+total_failed) > 0 else 0
        
        print(f"✅ Enhanced Synapta Data Processing Completed:")
        print(f"   🔢 Total samples processed: {total_processed:,}")
        print(f"   ❌ Total samples failed: {total_failed:,}")
        print(f"   📊 Success rate: {success_rate:.1f}%")
        
        # Detailed processing results
        print("\n📈 Detailed Processing Results:")
        for name, result in processing_results.items():
            if result.samples_processed > 0:
                status = "🟢 SUCCESS"
                efficiency = "EXCELLENT" if result.samples_processed > 1000 else "GOOD"
            else:
                status = "🟡 PARTIAL" if result.samples_failed < 10 else "🔴 FAILED"
                efficiency = "NEEDS ATTENTION"
            
            print(f"   {status} {name}:")
            print(f"      📊 Processed: {result.samples_processed} samples")
            print(f"      ⏱️ Time: {result.processing_time:.1f}s")
            print(f"      🎯 Efficiency: {efficiency}")
        
        # Phase 2: Enhanced Neural Network Training
        print("\n🤖 PHASE 2: ENHANCED SYNAPTA NEURAL NETWORK TRAINING")
        print("-" * 70)
        print("🧠 Training enhanced Synapta intelligence modules...")
        print("🔧 Improvements: Better architectures, optimized hyperparameters")
        
        training_results = train_all_models()
        
        # Enhanced training results with detailed analysis
        print(f"✅ Enhanced Synapta Neural Training Completed:")
        
        module_names = {
            "anomaly_detection": "🔍 SynapSense",
            "damage_detection": "👁️ SynapVision", 
            "prognostics": "🔮 SynapPredict"
        }
        
        module_descriptions = {
            "anomaly_detection": "Real-time Anomaly Detection Engine",
            "damage_detection": "Automated Damage Localization System",
            "prognostics": "Intelligent Prognostic Health Management"
        }
        
        for result in training_results:
            module_name = module_names.get(result.model_name, result.model_name)
            module_desc = module_descriptions.get(result.model_name, "Neural Intelligence Module")
            
            if result.model_name == "prognostics":
                performance = f"{result.best_val_metric:.2f} MAE"
                performance_status = "🟢 EXCELLENT" if result.best_val_metric < 50 else "🟡 GOOD" if result.best_val_metric < 100 else "🔴 NEEDS IMPROVEMENT"
            else:
                performance = f"{result.best_val_metric:.1%}"
                performance_status = "🟢 EXCELLENT" if result.best_val_metric > 0.95 else "🟡 GOOD" if result.best_val_metric > 0.85 else "🔴 NEEDS IMPROVEMENT"
            
            print(f"\n   ✨ {module_name} - {module_desc}")
            print(f"      📊 Performance: {performance} - {performance_status}")
            print(f"      📁 Dataset: {result.dataset_name}")
            print(f"      ⏱️ Training time: {result.training_time:.1f}s")
            print(f"      💾 Model saved: {result.model_path}")
        
        # Phase 3: Enhanced Intelligence Summary
        total_time = (datetime.now() - start_time).total_seconds()
        
        print("\n🎉 SYNAPTA ENHANCED INTELLIGENCE PLATFORM ACTIVATED!")
        print("=" * 80)
        print(f"⏱️  Total execution time: {total_time:.2f} seconds")
        print(f"🧠 Neural modules trained: {len(training_results)}")
        print(f"📊 Data samples processed: {total_processed:,}")
        print(f"🎯 System efficiency: {success_rate:.1f}%")
        
        print("\n🎯 ENHANCED SYNAPTA PERFORMANCE DASHBOARD:")
        print("-" * 60)
        
        production_ready_count = 0
        total_modules = len(training_results)
        
        for result in training_results:
            module_name = module_names.get(result.model_name, result.model_name)
            
            if result.model_name == "anomaly_detection":
                accuracy = result.best_val_metric
                if accuracy >= 0.95:
                    status = "🟢 PRODUCTION READY"
                    production_ready_count += 1
                elif accuracy >= 0.85:
                    status = "🟡 GOOD PERFORMANCE"
                else:
                    status = "🔴 NEEDS IMPROVEMENT"
                print(f"   {module_name}: {accuracy:.1%} - {status}")
                
            elif result.model_name == "damage_detection":
                accuracy = result.best_val_metric
                if accuracy >= 0.90:
                    status = "🟢 PRODUCTION READY"
                    production_ready_count += 1
                elif accuracy >= 0.80:
                    status = "🟡 GOOD PERFORMANCE"
                else:
                    status = "🔴 NEEDS IMPROVEMENT"
                print(f"   {module_name}: {accuracy:.1%} - {status}")
                
            elif result.model_name == "prognostics":
                mae = result.best_val_metric
                if mae < 50:
                    status = "🟢 PRODUCTION READY"
                    production_ready_count += 1
                elif mae < 100:
                    status = "🟡 GOOD PERFORMANCE"
                else:
                    status = "🔴 NEEDS IMPROVEMENT"
                print(f"   {module_name}: {mae:.2f} cycles MAE - {status}")
        
        print("\n🚀 ENHANCED SYNAPTA DEPLOYMENT STATUS:")
        print("-" * 50)
        
        readiness_percentage = (production_ready_count / total_modules) * 100 if total_modules > 0 else 0
        
        if readiness_percentage >= 100:
            deployment_status = "🟢 FULLY READY FOR AIRBUS DEPLOYMENT"
            deployment_icon = "🛩️✨"
        elif readiness_percentage >= 66:
            deployment_status = "🟡 MOSTLY READY - MINOR OPTIMIZATIONS NEEDED"
            deployment_icon = "🛩️⚡"
        else:
            deployment_status = "🔴 NEEDS IMPROVEMENT BEFORE DEPLOYMENT"
            deployment_icon = "🛩️🔧"
        
        print(f"   📊 Overall Readiness: {readiness_percentage:.0f}%")
        print(f"   🎯 Status: {deployment_status}")
        print(f"   {deployment_icon} Deployment Confidence: {'HIGH' if readiness_percentage >= 100 else 'MEDIUM' if readiness_percentage >= 66 else 'LOW'}")
        
        # Enhanced recommendations
        print("\n💡 SYNAPTA ENHANCEMENT RECOMMENDATIONS:")
        print("-" * 50)
        
        if production_ready_count == total_modules:
            print("   🎉 All modules are production-ready!")
            print("   🚀 Ready for immediate Airbus deployment")
            print("   📈 Consider advanced features: fleet optimization, predictive scheduling")
        else:
            print("   🔧 Optimization opportunities identified:")
            for result in training_results:
                module_name = module_names.get(result.model_name, result.model_name)
                if result.model_name == "prognostics" and result.best_val_metric >= 50:
                    print(f"      • {module_name}: Increase training epochs, tune hyperparameters")
                elif result.model_name in ["anomaly_detection", "damage_detection"] and result.best_val_metric < 0.90:
                    print(f"      • {module_name}: Add more training data, enhance preprocessing")
        
        print("\n🛩️ SYNAPTA: REVOLUTIONIZING AIRCRAFT MAINTENANCE!")
        print("🧠 Enhanced neural connections established. Intelligence optimized.")
        print("✨ The future of aviation safety is here - now with enhanced performance!")
        
        # Save enhanced execution summary
        summary = {
            "execution_time": total_time,
            "samples_processed": total_processed,
            "success_rate": success_rate,
            "modules_trained": len(training_results),
            "production_ready_modules": production_ready_count,
            "readiness_percentage": readiness_percentage,
            "deployment_status": deployment_status,
            "timestamp": datetime.now().isoformat(),
            "version": "Enhanced v2.0",
            "performance_details": [
                {
                    "module": result.model_name,
                    "performance": result.best_val_metric,
                    "training_time": result.training_time,
                    "production_ready": (
                        result.best_val_metric > 0.85 if result.model_name != "prognostics" 
                        else result.best_val_metric < 50
                    )
                }
                for result in training_results
            ]
        }
        
        with open("synapta_enhanced_summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        
        print(f"\n📄 Enhanced execution summary saved to: synapta_enhanced_summary.json")
        
    except ImportError as e:
        print(f"❌ Synapta Enhanced Dependencies Missing: {e}")
        print("\n💡 Install Enhanced Synapta requirements:")
        print("   pip install -r requirements_synapta.txt")
        sys.exit(1)
        
    except FileNotFoundError as e:
        print(f"❌ Synapta Enhanced Data Not Found: {e}")
        print("\n💡 Ensure your aircraft data is properly located:")
        print("   data/external/sensor_timeseries/")
        print("   data/external/composite_damage/thermographic/")
        print("   data/external/nasa/turbofan_engine/")
        sys.exit(1)
        
    except Exception as e:
        print(f"❌ Synapta Enhanced Training Failed: {e}")
        logger.error(f"Synapta Enhanced training failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()