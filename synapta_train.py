#!/usr/bin/env python3
"""
🧠 Synapta Neural Training System
Advanced training script for Synapta intelligence modules
"""

import argparse
import sys
import logging
from pathlib import Path
from datetime import datetime
import json

from synapta_config import get_config, print_config_summary

# Synapta branding
SYNAPTA_TRAIN_LOGO = """
╔══════════════════════════════════════════════════════════════════╗
║  🧠 SYNAPTA NEURAL TRAINING SYSTEM                               ║
║  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━  ║
║  🔍 SynapSense  │  👁️ SynapVision  │  🔮 SynapPredict          ║
║  Anomaly        │  Damage          │  Prognostics              ║
║  Detection      │  Localization    │  & RUL                    ║
╚══════════════════════════════════════════════════════════════════╝
"""

def setup_logging(log_level: str = "INFO"):
    """Setup enhanced logging for Synapta"""
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format='%(asctime)s - 🧠 Synapta - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler('synapta_training.log')
        ]
    )

def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description="🧠 Synapta Neural Training System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train all modules with default settings
  python synapta_train.py
  
  # Train specific module
  python synapta_train.py --module synapsense
  python synapta_train.py --module synapvision --epochs 200
  python synapta_train.py --module synappredict --batch-size 256
  
  # Use configuration presets
  python synapta_train.py --config airbus
  python synapta_train.py --config production --module synapsense
  
  # Custom training parameters
  python synapta_train.py --module synapvision --epochs 300 --lr 0.0001 --device cuda
        """
    )
    
    # Module selection
    parser.add_argument(
        "--module", "-m",
        choices=["synapsense", "synapvision", "synappredict", "all"],
        default="all",
        help="Neural module to train (default: all)"
    )
    
    # Configuration preset
    parser.add_argument(
        "--config", "-c",
        choices=["default", "development", "production", "airbus"],
        default="default",
        help="Configuration preset (default: default)"
    )
    
    # Training parameters
    parser.add_argument(
        "--epochs", "-e",
        type=int,
        help="Number of training epochs (overrides config)"
    )
    
    parser.add_argument(
        "--batch-size", "-b",
        type=int,
        help="Batch size (overrides config)"
    )
    
    parser.add_argument(
        "--learning-rate", "--lr",
        type=float,
        help="Learning rate (overrides config)"
    )
    
    parser.add_argument(
        "--device", "-d",
        choices=["auto", "cpu", "cuda"],
        help="Training device (overrides config)"
    )
    
    # Data options
    parser.add_argument(
        "--data-only",
        action="store_true",
        help="Only process data, skip training"
    )
    
    parser.add_argument(
        "--train-only",
        action="store_true",
        help="Only train models, skip data processing"
    )
    
    # Output options
    parser.add_argument(
        "--output-dir", "-o",
        type=Path,
        default=Path("models/synapta"),
        help="Output directory for trained models"
    )
    
    parser.add_argument(
        "--save-results",
        action="store_true",
        default=True,
        help="Save training results to JSON"
    )
    
    # Logging
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Logging level"
    )
    
    parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="Suppress progress output"
    )
    
    return parser.parse_args()

def train_synapsense(config, args):
    """Train SynapSense anomaly detection module"""
    from src.training.simple_trainer import SimpleTrainer
    
    print("🔍 Training SynapSense (Anomaly Detection)")
    print("-" * 50)
    
    # Override config with command line arguments
    if args.epochs:
        config.synapsense.num_epochs = args.epochs
    if args.batch_size:
        config.synapsense.batch_size = args.batch_size
    if args.learning_rate:
        config.synapsense.learning_rate = args.learning_rate
    
    trainer = SimpleTrainer("anomaly_detection", "sensor_timeseries")
    result = trainer.train(num_epochs=config.synapsense.num_epochs)
    
    print(f"✅ SynapSense Training Complete:")
    print(f"   📊 Accuracy: {result.best_val_metric:.1%}")
    print(f"   ⏱️ Training time: {result.training_time:.1f}s")
    print(f"   💾 Model saved: {result.model_path}")
    
    return result

def train_synapvision(config, args):
    """Train SynapVision damage detection module"""
    from src.training.simple_trainer import SimpleTrainer
    
    print("👁️ Training SynapVision (Damage Detection)")
    print("-" * 50)
    
    # Override config with command line arguments
    if args.epochs:
        config.synapvision.num_epochs = args.epochs
    if args.batch_size:
        config.synapvision.batch_size = args.batch_size
    if args.learning_rate:
        config.synapvision.learning_rate = args.learning_rate
    
    trainer = SimpleTrainer("damage_detection", "thermographic")
    result = trainer.train(num_epochs=config.synapvision.num_epochs)
    
    print(f"✅ SynapVision Training Complete:")
    print(f"   📊 Accuracy: {result.best_val_metric:.1%}")
    print(f"   ⏱️ Training time: {result.training_time:.1f}s")
    print(f"   💾 Model saved: {result.model_path}")
    
    return result

def train_synappredict(config, args):
    """Train SynapPredict prognostics module"""
    from src.training.simple_trainer import SimpleTrainer
    
    print("🔮 Training SynapPredict (Prognostics)")
    print("-" * 50)
    
    # Override config with command line arguments
    if args.epochs:
        config.synappredict.num_epochs = args.epochs
    if args.batch_size:
        config.synappredict.batch_size = args.batch_size
    if args.learning_rate:
        config.synappredict.learning_rate = args.learning_rate
    
    trainer = SimpleTrainer("prognostics", "nasa_turbofan")
    result = trainer.train(num_epochs=config.synappredict.num_epochs)
    
    print(f"✅ SynapPredict Training Complete:")
    print(f"   📊 MAE: {result.best_val_metric:.2f} cycles")
    print(f"   ⏱️ Training time: {result.training_time:.1f}s")
    print(f"   💾 Model saved: {result.model_path}")
    
    return result

def process_data():
    """Process Synapta data"""
    from src.data.simple_data_pipeline import create_data_pipeline
    
    print("🔗 Processing Synapta Neural Data")
    print("-" * 50)
    
    pipeline = create_data_pipeline()
    results = pipeline.process_all_datasets()
    
    total_processed = sum(r.samples_processed for r in results.values())
    total_failed = sum(r.samples_failed for r in results.values())
    success_rate = total_processed/(total_processed+total_failed)*100 if (total_processed+total_failed) > 0 else 0
    
    print(f"✅ Data Processing Complete:")
    print(f"   📊 Samples processed: {total_processed:,}")
    print(f"   ❌ Samples failed: {total_failed:,}")
    print(f"   📈 Success rate: {success_rate:.1f}%")
    
    return results

def main():
    """Main Synapta training function"""
    args = parse_arguments()
    
    if not args.quiet:
        print(SYNAPTA_TRAIN_LOGO)
        print("🚀 Initializing Synapta Neural Training System")
        print("=" * 70)
    
    # Setup logging
    setup_logging(args.log_level)
    logger = logging.getLogger(__name__)
    
    # Load configuration
    config = get_config(args.config)
    
    # Override device if specified
    if args.device:
        config.device = args.device
    
    # Create output directory
    args.output_dir.mkdir(parents=True, exist_ok=True)
    
    if not args.quiet:
        print_config_summary(config)
        print()
    
    start_time = datetime.now()
    results = []
    
    try:
        # Process data if needed
        if not args.train_only:
            data_results = process_data()
            if args.data_only:
                print("\n🎉 Synapta Data Processing Complete!")
                return
        
        # Train modules
        if args.module in ["synapsense", "all"]:
            result = train_synapsense(config, args)
            results.append(result)
        
        if args.module in ["synapvision", "all"]:
            result = train_synapvision(config, args)
            results.append(result)
        
        if args.module in ["synappredict", "all"]:
            result = train_synappredict(config, args)
            results.append(result)
        
        # Training summary
        total_time = (datetime.now() - start_time).total_seconds()
        
        if not args.quiet:
            print("\n🎉 SYNAPTA NEURAL TRAINING COMPLETE!")
            print("=" * 70)
            print(f"⏱️  Total training time: {total_time:.2f} seconds")
            print(f"🧠 Modules trained: {len(results)}")
            
            print("\n📊 Training Results Summary:")
            for result in results:
                module_names = {
                    "anomaly_detection": "🔍 SynapSense",
                    "damage_detection": "👁️ SynapVision",
                    "prognostics": "🔮 SynapPredict"
                }
                
                module_name = module_names.get(result.model_name, result.model_name)
                if result.model_name == "prognostics":
                    metric = f"{result.best_val_metric:.2f} MAE"
                else:
                    metric = f"{result.best_val_metric:.1%} accuracy"
                
                print(f"   {module_name}: {metric}")
        
        # Save results
        if args.save_results:
            results_data = {
                "training_time": total_time,
                "modules_trained": len(results),
                "config_preset": args.config,
                "device": config.get_device(),
                "timestamp": datetime.now().isoformat(),
                "results": [
                    {
                        "module": result.model_name,
                        "metric": result.best_val_metric,
                        "training_time": result.training_time,
                        "model_path": str(result.model_path)
                    }
                    for result in results
                ]
            }
            
            results_file = args.output_dir / f"synapta_training_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            with open(results_file, "w") as f:
                json.dump(results_data, f, indent=2)
            
            if not args.quiet:
                print(f"\n📄 Results saved to: {results_file}")
        
        if not args.quiet:
            print("\n🛩️ Synapta neural networks ready for aircraft deployment!")
            print("🧠 Intelligence activated. The future of aviation safety is here.")
    
    except Exception as e:
        logger.error(f"Synapta training failed: {e}", exc_info=True)
        print(f"❌ Synapta training failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()