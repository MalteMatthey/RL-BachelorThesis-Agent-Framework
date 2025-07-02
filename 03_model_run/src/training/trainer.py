"""
Main training orchestrator for RL agents.
Handles the complete training lifecycle including callbacks, evaluation, and saving.
"""
import json
import logging
import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Optional

from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback, CallbackList, BaseCallback, StopTrainingOnNoModelImprovement
from callbacks.wandb_callback import WandbCallback
from callbacks.wandb_eval_callback import WandbEvalCallback
from training.experiment import ExperimentTracker

logger = logging.getLogger(__name__)


class Trainer:
    """
    Orchestrates the RL training process.
    
    Handles training setup, execution, evaluation, and model saving.
    """
    def __init__(
        self, 
        model: BaseAlgorithm, 
        env, 
        validation_env: Optional[Any], 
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
            validation_env: The environment for periodic validation (None to skip validation)
            config: Training configuration parameters
            results_dir: Directory to save results and checkpoints
            tracker: Experiment tracker for logging
            is_resuming: Whether this is resuming from a checkpoint
        """
        self.model = model
        self.env = env
        self.validation_env = validation_env
        self.config = config
        self.results_dir = results_dir
        self.tracker = tracker
        self.is_resuming = is_resuming
        self.best_model_path: Optional[Path] = None
        self.eval_callback: Optional[BaseCallback] = None

    def _setup_callbacks(self) -> CallbackList:
        """
        Configures and returns a list of training callbacks.
        
        Returns:
            A CallbackList containing configured callbacks for training
        """
        callbacks: List[BaseCallback] = []
        training_config = self.config['training']
        
        # Checkpoint callback for saving model during training
        checkpoint_callback = CheckpointCallback(
            save_freq=training_config.get('save_freq', 50000),
            save_path=str(self.results_dir / "checkpoints"),
            name_prefix="model_checkpoint",
            save_replay_buffer=True,
            save_vecnormalize=True,
        )
        callbacks.append(checkpoint_callback)
        
        # W&B callback for experiment tracking
        if self.tracker.use_wandb:
            wandb_callback = WandbCallback()
            callbacks.append(wandb_callback)
        
        # Set default patience to a very large value (no early stopping by default)
        max_no_improvement = training_config.get('early_stopping_patience', 5)
        min_evals_before_stop = training_config.get('early_stopping_min_evals', 2147483647)

        stop_training_callback = StopTrainingOnNoModelImprovement(
            max_no_improvement_evals=max_no_improvement,
            min_evals=min_evals_before_stop,
            verbose=1
        )
        
        # Evaluation Callback to periodically evaluate on validation_env and save the best model
        # Only add eval callback if we have a validation environment
        if self.validation_env is not None:
            best_model_save_path = self.results_dir / "best_model"
            best_model_save_path.mkdir(exist_ok=True)
            # Create a custom eval callback that also logs to W&B
            if self.tracker.use_wandb:
                self.eval_callback = WandbEvalCallback(
                    self.validation_env,
                    best_model_save_path=str(best_model_save_path),
                    log_path=str(self.results_dir / "evaluation_logs"),
                    eval_freq=training_config.get('eval_freq', 10000),
                    callback_after_eval=stop_training_callback,
                    n_eval_episodes=training_config.get('n_eval_episodes', 1),
                    deterministic=True,
                    render=False,
                    verbose=1,
                )
            else:
                self.eval_callback = EvalCallback(
                    self.validation_env,
                    best_model_save_path=str(best_model_save_path),
                    log_path=str(self.results_dir / "evaluation_logs"),
                    eval_freq=training_config.get('eval_freq', 10000),
                    callback_after_eval=stop_training_callback,
                    n_eval_episodes=training_config.get('n_eval_episodes', 1),
                    deterministic=True,
                    render=False,
                    verbose=1,
                )
            callbacks.append(self.eval_callback)
            logger.info("Added evaluation callback for validation environment")
        else:
            logger.warning("No validation environment provided. Skipping evaluation callback.")
        
        logger.info(f"Setup {len(callbacks)} training callbacks: {[type(c).__name__ for c in callbacks]}")
        return CallbackList(callbacks)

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
        
        # Use get_attr to safely access attributes from the underlying environments in a VecEnv
        # It returns a list of the attribute values from each environment. We only need the first one.
        try:
            data_sources = self.env.get_attr('data_source')
            if data_sources and data_sources[0] is not None:
                # Get the data_source from the first environment in the VecEnv
                data_source_len = len(data_sources[0])
                if data_source_len > 0:
                    logger.info(f"Estimated episodes: {total_timesteps / data_source_len:.1f}")
        except AttributeError:
            # Fallback for non-VecEnv environments (backward compatibility)
            if hasattr(self.env, 'unwrapped') and hasattr(self.env.unwrapped, 'data_source'):
                if self.env.unwrapped.data_source:
                    logger.info(f"Estimated episodes: {total_timesteps / len(self.env.unwrapped.data_source):.1f}")
        
        if self.tracker.url:
            logger.info(f"Track progress at: {self.tracker.url}")
        
        # Save initial metadata for resume functionality
        self._save_initial_metadata()

        # Start training
        reset_timesteps = not self.is_resuming
        if self.is_resuming:
            logger.info("🔄 Resuming training - continuing timestep counter from checkpoint")
        
        self.model.learn(
            total_timesteps=total_timesteps,
            callback=callbacks,
            progress_bar=True,
            reset_num_timesteps=reset_timesteps
        )
        
        # The best model path is determined by the EvalCallback
        self.best_model_path = self.results_dir / "best_model" / "best_model.zip"
        logger.info(f"🏆 Best model identified during training: {self.best_model_path}")
        logger.info("Training completed successfully!")

    
    
    def get_best_validation_score(self) -> Optional[float]:
        """
        Gets the best validation score PER STEP from the evaluation callback.
        This is crucial for hyperparameter tuning since episode length varies.
        
        The normalized score is calculated and tracked directly in the WandbEvalCallback
        to avoid floating-point comparison issues and ensure correctness.
        
        Returns:
            The best validation score per step if available, None otherwise
        """
        if self.eval_callback is not None:
            if hasattr(self.eval_callback, 'best_normalized_score'):
                score = self.eval_callback.best_normalized_score
                if score != -np.inf:
                    logger.info(f"Best validation score per step: {score:.6f}")
                    return float(score)
                else:
                    logger.warning("No valid normalized validation score found (score is -inf)")
            else:
                logger.warning("Evaluation callback does not have best_normalized_score attribute")
        else:
            logger.warning("No evaluation callback available")
        
        return None

    def evaluate_and_save(self) -> Path:
        """
        Identifies the best model from the training run and logs final metadata.
        The best model is determined by the EvalCallback.
        
        Returns:
            Path to the best saved model file
        """
        logger.info("Finalizing run and saving metadata...")
        
        if not self.best_model_path or not self.best_model_path.exists():
            logger.warning(
                "Best model not found from EvalCallback. "
                "This can happen on very short runs. Saving the final model state as a fallback."
            )
            fallback_path = self.results_dir / "final_model.zip"
            self.model.save(fallback_path)
            self.best_model_path = fallback_path

        # Log final results to experiment tracker
        final_metrics = {
            "final/best_model_path": str(self.best_model_path),
        }
        self.tracker.log_metrics(final_metrics)

        # Save model as W&B artifact
        if self.tracker.use_wandb:
            self.tracker.log_artifact(
                model_path=str(self.best_model_path),
                name=f"model-{self.config['run_name']}-best",
                description=f"Best performing {self.config['algorithm']['name']} model from run."
            )

        # Save final training metadata
        self._save_metadata(self.best_model_path)

        logger.info(f"Best model from run is at: {self.best_model_path}")
        return self.best_model_path

    def _save_metadata(self, model_path: Path):
        """
        Saves a JSON file with training run metadata.
        
        Args:
            model_path: Path to the saved model
        """
        metadata = {
            "run_name": self.config['run_name'],
            "algorithm": self.config['algorithm']['name'],
            "total_timesteps": self.config['training']['total_timesteps'],
            "wandb_run_id": self.tracker.id,
            "wandb_run_url": self.tracker.url,
            "status": "completed",
            "best_model_path": str(model_path)
        }
        
        metadata_path = self.results_dir / "training_metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(f"Final training metadata saved to: {metadata_path}")

    def cleanup(self):
        """Clean up resources after training."""
        try:
            if self.env:
                self.env.close()
        except Exception as e:
            logger.warning(f"Error closing environment: {e}")
