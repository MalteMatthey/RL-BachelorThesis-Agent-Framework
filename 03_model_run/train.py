"""
Enhanced model training script with modular architecture.
Provides professional experiment tracking and clean separation of concerns.
"""
import sys
import json
import logging
from pathlib import Path
from typing import Dict, Any, Optional

# Add project root to path
sys.path.append(str(Path(__file__).parent))

# Custom imports
from src.config.loaders import load_model_params, load_household_config, validate_config_compatibility
from src.data.data_source import DataSource
from src.training.experiment import ExperimentTracker
from src.training.factories import create_environment, create_model, create_wandb_config
from src.training.trainer import Trainer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main(
    run_folder_name: str = "run_recipe", 
    config_file_name: str = "model_params.json", 
    use_wandb: bool = True,
    checkpoint_path: Optional[str] = None
) -> Dict[str, Any]:
    """
    Main training function to orchestrate the RL training pipeline.
    
    Args:
        run_folder_name: Path to the run folder containing configs and data
        config_file_name: Name of the model parameters file
        use_wandb: Whether to use Weights & Biases logging
        checkpoint_path: Optional path to a checkpoint file to resume training from
        
    Returns:
        Dictionary containing training results and metadata
    """
    # Parse run folder path
    config_path = Path(run_folder_name)
    if config_path.is_file():
        config_file_name = config_path.name
        run_path = config_path.parent
    else:
        run_path = config_path

    results_dir = run_path / "results"
    tracker = None
    trainer = None
    
    logger.info("=== Starting RL Training Pipeline ===")
    logger.info(f"Run folder: {run_path}")
    logger.info(f"Config file: {config_file_name}")
    
    try:
        # 1. Load Configurations and Data
        logger.info("1. Loading configurations and data...")
        model_params_path = run_path / config_file_name
        model_params = load_model_params(model_params_path)
        household_config = load_household_config(run_path / "household_config.json")
        
        # Validate compatibility
        validate_config_compatibility(model_params, household_config)
        
        # Load data
        features_file = run_path / "processed_features_train.parquet"
        if not features_file.exists():
            features_file = run_path / "features.parquet"
        
        if not features_file.exists():
            raise FileNotFoundError(f"No features file found in {run_path}")
        
        data_source = DataSource(features_file)
        logger.info(f"Loaded data with {len(data_source)} timesteps")
        
        # 2. Initialize Experiment Tracker (W&B)
        logger.info("2. Initializing experiment tracker...")
        wandb_config = create_wandb_config(model_params, household_config, data_source)
        
        # Check if we should resume an existing W&B run when loading from checkpoint
        resume_run_id = None
        if checkpoint_path:
            resume_run_id = extract_wandb_run_id_from_checkpoint(checkpoint_path)
            if resume_run_id:
                logger.info(f"Found existing W&B run ID: {resume_run_id}")
        
        tracker = ExperimentTracker(
            use_wandb=use_wandb,
            project_name="household-battery-rl",
            config=wandb_config,
            tags=["reinforcement-learning", "battery-control", "household-energy"],
            notes=f"Training {model_params['algorithm']['name']} agent for household battery control",
            resume_run_id=resume_run_id
        )

        # 3. Create Environment and Model
        logger.info("3. Creating environment and model...")
        results_dir.mkdir(exist_ok=True)
        log_dir = results_dir / "training_logs"
        log_dir.mkdir(exist_ok=True)
        env = create_environment(data_source, household_config, model_params['environment'], log_dir)
        checkpoint_path_obj = Path(checkpoint_path) if checkpoint_path else None
        model = create_model(env, model_params, checkpoint_path_obj)

        # 4. Initialize and Run Trainer
        logger.info("4. Setting up trainer...")
        is_resuming = checkpoint_path is not None
        trainer = Trainer(
            model=model,
            env=env,
            config=model_params,
            results_dir=results_dir,
            tracker=tracker,
            is_resuming=is_resuming
        )
        
        logger.info("5. Starting training...")
        trainer.train()

        # 6. Final Evaluation and Saving
        logger.info("6. Finalizing run...")
        model_path = trainer.evaluate_and_save()

        logger.info("=== Training completed successfully! ===")
        if tracker.url:
            logger.info(f"📊 View results at: {tracker.url}")
        
        return {
            "success": True, 
            "model_path": str(model_path), 
            "wandb_url": tracker.url,
            "total_timesteps": model_params["training"]["total_timesteps"],
            "algorithm": model_params["algorithm"]["name"]
        }

    except Exception as e:
        logger.error(f"Training pipeline failed: {e}", exc_info=True)
        if tracker:
            tracker.finish(exit_code=1)
        return {"success": False, "error": str(e)}
    
    finally:
        # Cleanup resources
        if trainer:
            trainer.cleanup()
        if tracker:
            tracker.finish()


def extract_wandb_run_id_from_checkpoint(checkpoint_path: str) -> Optional[str]:
    """
    Extract W&B run ID from checkpoint metadata to enable resuming the same run.
    
    Args:
        checkpoint_path: Path to the checkpoint file
        
    Returns:
        W&B run ID if found, None otherwise
    """
    try:
        # Look for training_metadata.json in the results directory
        # Metadata is at: results/training_metadata.json
        checkpoint_path_obj = Path(checkpoint_path)
        
        # Navigate to results directory (parent of checkpoints)
        results_dir = checkpoint_path_obj.parent.parent
        
        metadata_path = results_dir / "training_metadata.json"
        
        if metadata_path.exists():
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
            wandb_run_id = metadata.get('wandb_run_id')
            if wandb_run_id:
                logger.info(f"📁 Found W&B run ID in metadata: {wandb_run_id}")
                return wandb_run_id
        else:
            logger.warning(f"No training metadata found at: {metadata_path}")
        
    except Exception as e:
        logger.warning(f"Could not extract W&B run ID from checkpoint: {e}")
    
    return None


if __name__ == "__main__":
    # Parse command line arguments
    if len(sys.argv) >= 2:
        run_folder = sys.argv[1]
        config_file = sys.argv[2] if len(sys.argv) >= 3 else "model_params.json"
        use_wandb = "--no-wandb" not in sys.argv
        result = main(run_folder, config_file, use_wandb)
    else:
        result = main()

    if result["success"]:
        print("\n🎉 Training pipeline completed successfully!")
        if result.get("wandb_url"):
            print(f"📊 Results: {result['wandb_url']}")
        sys.exit(0)
    else:
        print(f"\n❌ Training failed: {result.get('error', 'Unknown error')}")
        sys.exit(1)
