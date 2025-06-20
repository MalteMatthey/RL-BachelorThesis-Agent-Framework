"""
Main training orchestrator for RL agents.
Handles the complete training lifecycle including callbacks, evaluation, and saving.
"""
import json
import logging
from pathlib import Path
from typing import Dict, Any, List

from stable_baselines3.common.callbacks import CheckpointCallback
from src.callbacks.wandb_callback import WandbCallback
from src.training.experiment import ExperimentTracker

logger = logging.getLogger(__name__)


class Trainer:
    """
    Orchestrates the RL training process.
    
    Handles training setup, execution, evaluation, and model saving.
    """
    
    def __init__(
        self, 
        model, 
        env, 
        config: Dict[str, Any], 
        results_dir: Path, 
        tracker: ExperimentTracker,
        is_resuming: bool = False
    ):
        """
        Initialize the trainer.
        
        Args:
            model: The RL model to train
            env: The training environment
            config: Training configuration parameters
            results_dir: Directory to save results and checkpoints
            tracker: Experiment tracker for logging
            is_resuming: Whether this is resuming from a checkpoint
        """
        self.model = model
        self.env = env
        self.config = config
        self.results_dir = results_dir
        self.tracker = tracker
        self.is_resuming = is_resuming

    def _setup_callbacks(self) -> List:
        """
        Configures and returns a list of training callbacks.
        
        Returns:
            List of configured callbacks for training
        """
        callbacks = []
        
        # Checkpoint callback for saving model during training
        checkpoint_callback = CheckpointCallback(
            save_freq=50000,
            save_path=str(self.results_dir / "checkpoints"),
            name_prefix="model_checkpoint"
        )
        callbacks.append(checkpoint_callback)

        # W&B callback for experiment tracking
        if self.tracker.use_wandb:
            wandb_callback = WandbCallback()
            callbacks.append(wandb_callback)
        
        logger.info(f"Setup {len(callbacks)} training callbacks")
        return callbacks

    def _save_initial_metadata(self):
        """
        Saves initial training metadata early in the process to enable resume functionality.
        This will be overwritten with final results at the end of training.
        """
        metadata = {
            "run_name": self.config['run_name'],
            "algorithm": self.config['algorithm']['name'],
            "total_timesteps": self.config['training']['total_timesteps'],
            "wandb_run_id": self.tracker.id,
            "wandb_run_url": self.tracker.url,
            "status": "training_in_progress",
            "created_at": None  # Will be filled with timestamp if needed
        }
        
        metadata_path = self.results_dir / "training_metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(f"Initial training metadata saved to: {metadata_path}")

    def train(self):
        """
        Starts the model training process.
        
        Configures callbacks and begins the training loop.
        """
        total_timesteps = self.config["training"]["total_timesteps"]
        callbacks = self._setup_callbacks()
        
        logger.info(f"Starting training for {total_timesteps:,} timesteps...")
        logger.info(f"Estimated episodes: {total_timesteps / len(self.env.unwrapped.data_source):.1f}")
        
        if self.tracker.url:
            logger.info(f"Track progress at: {self.tracker.url}")
              # Save initial metadata for resume functionality
        self._save_initial_metadata()

        # Start training
        # When resuming from checkpoint, don't reset timesteps to continue from where we left off
        reset_timesteps = not self.is_resuming
        if self.is_resuming:
            logger.info("🔄 Resuming training - continuing timestep counter from checkpoint")
        
        self.model.learn(
            total_timesteps=total_timesteps,
            callback=callbacks,
            progress_bar=True,
            reset_num_timesteps=reset_timesteps
        )
        
        logger.info("Training completed successfully!")

    def evaluate_and_save(self) -> Path:
        """
        Evaluates the final model and saves it with metadata.
        
        Returns:
            Path to the saved model file
        """
        logger.info("Saving trained model...")
        model_save_path = self.results_dir / f"{self.config['run_name']}.zip"
        self.model.save(model_save_path)

        logger.info("Running final evaluation...")
        obs, _ = self.env.reset()
        total_reward = 0.0
        eval_steps = min(1000, len(self.env.unwrapped.data_source))
        
        for step in range(eval_steps):
            action, _ = self.model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = self.env.step(action)
            total_reward += reward
            
            if terminated or truncated:
                break
        
        # Log final results to experiment tracker
        final_metrics = {
            "final/evaluation_reward": total_reward,
            "final/evaluation_steps": step + 1,
            "model/save_path": str(model_save_path),
        }
        
        # Add episode stats if available
        if 'episode_stats' in info:
            stats = info['episode_stats']
            final_metrics.update({
                "final/total_cost": stats['total_cost'],
                "final/grid_import_kwh": stats['grid_import_kwh'],
                "final/grid_export_kwh": stats['grid_export_kwh'],
                "final/battery_cycles": stats['battery_cycles'],
            })
        
        self.tracker.log_metrics(final_metrics)

        # Save model as W&B artifact
        self.tracker.log_artifact(
            model_path=str(model_save_path),
            name=f"model-{self.config['run_name']}",
            description=f"Trained {self.config['algorithm']['name']} model for household battery control"
        )

        # Save training metadata
        self._save_metadata(model_save_path, total_reward)

        logger.info(f"Model saved to: {model_save_path}")
        return model_save_path

    def _save_metadata(self, model_path: Path, final_reward: float):
        """
        Saves a JSON file with training run metadata.
        
        Args:
            model_path: Path to the saved model
            final_reward: Final evaluation reward
        """
        metadata = {
            "run_name": self.config['run_name'],
            "algorithm": self.config['algorithm']['name'],
            "total_timesteps": self.config['training']['total_timesteps'],
            "final_evaluation_reward": float(final_reward),
            "wandb_run_id": self.tracker.id,
            "wandb_run_url": self.tracker.url,
            "model_path": str(model_path)
        }
        
        metadata_path = self.results_dir / "training_metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(f"Training metadata saved to: {metadata_path}")

    def cleanup(self):
        """Clean up resources after training."""
        try:
            if self.env:
                self.env.close()
        except Exception as e:
            logger.warning(f"Error closing environment: {e}")
