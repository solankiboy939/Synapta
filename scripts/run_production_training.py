#!/usr/bin/env python3
"""
Production Training Script for DeepSHM
Processes real data and trains production models
"""

import asyncio
import logging
import sys
from pathlib import Path
import argparse
from datetime import datetime
import json

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from src.data.real_data_pipeline import create_data_pipeline
from src.training.production_trainer import train_production_models, TrainingConfig, ProductionTrainer
from src.utils.logging_config import setup_logging

logger = logging.getLogger(__name__)


async def main():
    """Main execution function"""
    parser = argparse.ArgumentParser(description="DeepSHM Production Training")
    parser.add_argument("--data-only", action="store_true", help="Only process data, skip training")
    parser.add_argument("--train-only", action="store_true", help="Only train models, skip data processing")
    parser.add_argument("--model-type", choices=["anomaly_detection", "damage_localization", "prognostics"], 
                       help="Train specific model type only")
    parser.add_argument("--dataset", help="Use specific dataset only")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--learning-rate", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--device", default="cuda", help="Training device")
    parser.add_argument("--output-dir", default="results", help="Output directory")
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(level=logging.INFO)
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    
    start_time = datetime.now()
    logger.info("Starting DeepSHM Production Training Pipeline")
    logger.info(f"Arguments: {vars(args)}")
    
    results = {
        "start_time": start_time.isoformat(),
        "arguments": vars(args),
        "data_processing": {},
        "model_training": {},
        "summary": {}
    }
    
    try:
        # Step 1: Data Processing
        if not args.train_only:
            logger.info("=" * 60)
            logger.info("STEP 1: PROCESSING REAL DATA")
            logger.info("=" * 60)
            
            pipeline = await create_data_pipeline()
            
            # Get dataset info
            dataset_info = await pipeline.get_dataset_info()
            logger.info("Available datasets:")
            for name, info in dataset_info.items():
                logger.info(f"  {name}: {info['samples']} samples ({info['use_case']})")
            
            # Process all datasets
            processing_results = await pipeline.process_all_datasets()
            
            # Log processing results
            total_processed = sum(r.samples_processed for r in processing_results.values())
            total_failed = sum(r.samples_failed for r in processing_results.values())
            total_time = sum(r.processing_time for r in processing_results.values())
            
            logger.info(f"Data processing completed:")
            logger.info(f"  Total samples processed: {total_processed:,}")
            logger.info(f"  Total samples failed: {total_failed:,}")
            logger.info(f"  Total processing time: {total_time:.2f} seconds")
            logger.info(f"  Success rate: {total_processed/(total_processed+total_failed)*100:.1f}%")
            
            # Store results
            results["data_processing"] = {
                "total_samples_processed": total_processed,
                "total_samples_failed": total_failed,
                "processing_time": total_time,
                "success_rate": total_processed/(total_processed+total_failed) if (total_processed+total_failed) > 0 else 0,
                "datasets": {
                    name: {
                        "samples_processed": result.samples_processed,
                        "samples_failed": result.samples_failed,
                        "processing_time": result.processing_time,
                        "output_path": str(result.output_path)
                    } for name, result in processing_results.items()
                }
            }
            
            if args.data_only:
                logger.info("Data processing completed. Exiting (--data-only flag)")
                return
        
        # Step 2: Model Training
        if not args.data_only:
            logger.info("=" * 60)
            logger.info("STEP 2: TRAINING PRODUCTION MODELS")
            logger.info("=" * 60)
            
            if args.model_type:
                # Train specific model
                logger.info(f"Training {args.model_type} model only")
                
                # Determine dataset based on model type
                dataset_mapping = {
                    "anomaly_detection": "sensor_timeseries",
                    "damage_localization": "thermographic", 
                    "prognostics": "nasa_turbofan"
                }
                
                dataset_name = args.dataset or dataset_mapping.get(args.model_type)
                if not dataset_name:
                    raise ValueError(f"No dataset specified for {args.model_type}")
                
                config = TrainingConfig(
                    model_type=args.model_type,
                    dataset_name=dataset_name,
                    batch_size=args.batch_size,
                    learning_rate=args.learning_rate,
                    num_epochs=args.epochs,
                    device=args.device
                )
                
                trainer = ProductionTrainer(config)
                training_result = await trainer.train()
                training_results = [training_result]
                
            else:
                # Train all models
                logger.info("Training all production models")
                training_results = await train_production_models()
            
            # Log training results
            logger.info("Model training completed:")
            for result in training_results:
                logger.info(f"  {result.model_name}:")
                logger.info(f"    Dataset: {result.dataset_name}")
                logger.info(f"    Best validation metric: {result.best_val_metric:.4f}")
                logger.info(f"    Training time: {result.training_time:.1f} seconds")
                logger.info(f"    Model saved: {result.model_path}")
            
            # Store results
            results["model_training"] = {
                "models_trained": len(training_results),
                "total_training_time": sum(r.training_time for r in training_results),
                "models": {
                    result.model_name: {
                        "dataset_name": result.dataset_name,
                        "final_train_loss": result.final_train_loss,
                        "final_val_loss": result.final_val_loss,
                        "best_val_metric": result.best_val_metric,
                        "training_time": result.training_time,
                        "model_path": str(result.model_path),
                        "model_version": result.model_version,
                        "metrics": result.metrics
                    } for result in training_results
                }
            }
        
        # Step 3: Summary
        end_time = datetime.now()
        total_time = (end_time - start_time).total_seconds()
        
        logger.info("=" * 60)
        logger.info("PIPELINE COMPLETED SUCCESSFULLY")
        logger.info("=" * 60)
        logger.info(f"Total execution time: {total_time:.2f} seconds")
        
        if not args.train_only and "data_processing" in results:
            logger.info(f"Data processing: {results['data_processing']['total_samples_processed']:,} samples")
        
        if not args.data_only and "model_training" in results:
            logger.info(f"Models trained: {results['model_training']['models_trained']}")
            logger.info("Model performance:")
            for model_name, model_info in results["model_training"]["models"].items():
                logger.info(f"  {model_name}: {model_info['best_val_metric']:.4f}")
        
        # Store summary
        results["summary"] = {
            "end_time": end_time.isoformat(),
            "total_execution_time": total_time,
            "status": "success"
        }
        
        # Save results
        results_file = output_dir / f"training_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        logger.info(f"Results saved to: {results_file}")
        
        # Production deployment recommendations
        if not args.data_only and "model_training" in results:
            logger.info("=" * 60)
            logger.info("PRODUCTION DEPLOYMENT RECOMMENDATIONS")
            logger.info("=" * 60)
            
            for model_name, model_info in results["model_training"]["models"].items():
                logger.info(f"{model_name.upper()}:")
                logger.info(f"  Model Version: {model_info['model_version']}")
                logger.info(f"  Performance: {model_info['best_val_metric']:.4f}")
                logger.info(f"  Model Path: {model_info['model_path']}")
                
                # Deployment readiness assessment
                if model_info['best_val_metric'] > 0.85:
                    logger.info(f"  Status: ✅ READY FOR PRODUCTION")
                elif model_info['best_val_metric'] > 0.75:
                    logger.info(f"  Status: ⚠️  NEEDS IMPROVEMENT")
                else:
                    logger.info(f"  Status: ❌ NOT READY FOR PRODUCTION")
                
                logger.info("")
        
        logger.info("🎉 DeepSHM Production Training Pipeline Completed Successfully!")
        
    except Exception as e:
        logger.error(f"Pipeline failed: {e}", exc_info=True)
        
        results["summary"] = {
            "end_time": datetime.now().isoformat(),
            "total_execution_time": (datetime.now() - start_time).total_seconds(),
            "status": "failed",
            "error": str(e)
        }
        
        # Save error results
        results_file = output_dir / f"training_results_failed_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())