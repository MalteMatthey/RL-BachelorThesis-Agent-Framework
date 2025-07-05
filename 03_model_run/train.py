"""
Enhanced model training script with modular architecture.
Provides experiment tracking and clean separation of concerns.
"""
import sys
import os
import json
import logging
from pathlib import Path
from typing import Dict, Any, Optional
from stable_baselines3.common.logger import configure

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

# Add src directory to path for module imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "src")))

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
    checkpoint_path: Optional[str] = None,
    wandb_group: Optional[str] = None,
    wandb_job_type: Optional[str] = None,
    wandb_run_name: Optional[str] = None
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
        
        # Get n_envs from config
        n_envs = model_params.get("training", {}).get("n_envs", 1)
        logger.info(f"Using {n_envs} parallel environments for this training run.")
        
        # Load data sources
        train_features_file = run_path / "processed_features_train.parquet"
        validation_features_file = run_path / "processed_features_val.parquet"
        
        if not train_features_file.exists() or not validation_features_file.exists():
            raise FileNotFoundError(f"Training or validation features file not found in {run_path}")

        train_data_source = DataSource(train_features_file)
        validation_data_source = DataSource(validation_features_file)
        logger.info(f"Loaded training data with {len(train_data_source)} timesteps")
        logger.info(f"Loaded validation data with {len(validation_data_source)} timesteps")
        
        # 2. Initialize Experiment Tracker (W&B)
        logger.info("2. Initializing experiment tracker...")
        wandb_config = create_wandb_config(model_params, household_config, train_data_source)
        
        resume_run_id = extract_wandb_run_id_from_checkpoint(checkpoint_path) if checkpoint_path else None
        
        tracker = ExperimentTracker(
            use_wandb=use_wandb,
            project_name="household-battery-rl",
            config=wandb_config,
            group=wandb_group,
            job_type=wandb_job_type,
            run_name=wandb_run_name,
            tags=["reinforcement-learning", "battery-control", "household-energy"],
            notes=f"Training {model_params['algorithm']['name']} agent for household battery control",
            resume_run_id=resume_run_id
        )
        # Configure SB3 logger to automatically log to W&B
        # This must be done after wandb.init() (called in ExperimentTracker)
        # and before the model is used for training.
        custom_logger = None
        if use_wandb and tracker.use_wandb:
            logger.info("Configuring SB3 logger for W&B integration.")
            sb3_log_dir = results_dir / "sb3_logs"
            sb3_log_dir.mkdir(parents=True, exist_ok=True)
            
            # Configure basic SB3 logger - our custom WandbEvalCallback will handle W&B logging
            custom_logger = configure(str(sb3_log_dir), ["stdout", "csv", "tensorboard"])
            logger.info("SB3 logger configured. W&B logging will be handled by custom callbacks.")
            
        # 3. Create Environments and Model
        logger.info("3. Creating environments and model...")
        results_dir.mkdir(parents=True, exist_ok=True)
        log_dir = results_dir / "training_logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        eval_log_dir = results_dir / "evaluation_logs"
        eval_log_dir.mkdir(parents=True, exist_ok=True)

        # Create a separate config for the validation environment to enforce sequential evaluation
        validation_env_params = model_params['environment'].copy()
        # Ensure episode_management exists, defaulting to an empty dict if not
        if 'episode_management' not in validation_env_params:
            validation_env_params['episode_management'] = {}
        
        # Create a deep copy of episode_management to avoid mutating the original
        validation_env_params['episode_management'] = validation_env_params['episode_management'].copy()
        validation_env_params['episode_management']['mode'] = 'sequential'
        # Add an explicit flag to identify this as the special evaluation environment
        validation_env_params['is_evaluation_env'] = True
        
        logger.info("Creating training environment...")
        train_env = create_environment(train_data_source, household_config, model_params['environment'], log_dir, n_envs=n_envs)
        
        logger.info("Creating validation environment with sequential mode and n_envs=1...")
        # IMPORTANT: Eval env should always be n_envs=1 for deterministic evaluation
        validation_env = create_environment(validation_data_source, household_config, validation_env_params, eval_log_dir, n_envs=1)
        
        # Handle case where validation environment has empty dataset
        if validation_env is None:
            logger.warning("Validation environment skipped due to empty dataset (0 data points)")
        
        checkpoint_path_obj = Path(checkpoint_path) if checkpoint_path else None
        model = create_model(train_env, model_params, checkpoint_path_obj)

        # Set the logger on the model so that EvalCallback uses it
        if custom_logger:
            model.set_logger(custom_logger)
            logger.info("SB3 logger configured and set on the model.")

        # 4. Initialize and Run Trainer
        logger.info("4. Setting up trainer...")
        trainer = Trainer(
            model=model,
            env=train_env,
            validation_env=validation_env,
            config=model_params,
            results_dir=results_dir,
            tracker=tracker,
            is_resuming=checkpoint_path is not None
        )
        
        logger.info("5. Starting training...")
        trainer.train()
        # 6. Finalize Run
        logger.info("6. Finalizing run...")
        best_model_path = trainer.evaluate_and_save()
        best_validation_score = trainer.get_best_validation_score()

        logger.info("=== Training completed successfully! ===")
        if tracker.url:
            logger.info(f"📊 View training results at: {tracker.url}")
        
        result = {
            "success": True, 
            "best_model_path": str(best_model_path), 
            "wandb_url": tracker.url,
            "total_timesteps": model_params["training"]["total_timesteps"],
            "algorithm": model_params["algorithm"]["name"]
        }
        
        if best_validation_score is not None:
            result["best_validation_score"] = best_validation_score
            logger.info(f"Best validation score (per step): {best_validation_score:.6f}")
            print(f"FINAL_VALIDATION_SCORE_PER_STEP: {best_validation_score:.6f}")
            
        return result

    except Exception as e:
        logger.error(f"Training pipeline failed: {e}", exc_info=True)
        if tracker:
            tracker.finish(exit_code=1)
        return {"success": False, "error": str(e)}
    
    finally:
        # Cleanup resources
        if trainer:
            trainer.cleanup()
        if tracker and not tracker.is_finished:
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
        if result.get("best_model_path"):
            print(f"🏆 Best model saved at: {result['best_model_path']}")
        if result.get("wandb_url"):
            print(f"📊 Results: {result['wandb_url']}")
        sys.exit(0)
    else:
        print(f"\n❌ Training failed: {result.get('error', 'Unknown error')}")
        sys.exit(1)
