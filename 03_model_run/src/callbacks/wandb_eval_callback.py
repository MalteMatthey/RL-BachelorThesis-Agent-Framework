"""
Custom evaluation callback that logs evaluation metrics to Weights & Biases.
Extends the standard EvalCallback to ensure eval metrics appear in W&B.
"""
import logging
import numpy as np
import wandb
from stable_baselines3.common.callbacks import EvalCallback

logger = logging.getLogger(__name__)

# Number of timesteps per year (15-min intervals)
TIMESTEPS_PER_YEAR = 365 * 24 * 4


class WandbEvalCallback(EvalCallback):
    """
    Custom evaluation callback that logs evaluation metrics to W&B.
    
    This extends the standard EvalCallback to ensure that evaluation metrics
    (eval/mean_reward, eval/mean_ep_length) are properly logged to Weights & Biases.
    """
    
    def __init__(self, *args, **kwargs):
        """
        Initialize the WandbEvalCallback.
        
        Accepts all parameters that EvalCallback accepts and passes them to the parent class.
        """
        super().__init__(*args, **kwargs)
        # Track the best normalized score (reward per step) for hyperparameter optimization
        self.best_normalized_score = -np.inf
        # Initialize an evaluation counter for proper WandB x-axis tracking
        self.eval_count = 0
    
    def _on_step(self) -> bool:
        """
        Override the parent _on_step to add W&B logging.
        """
        # First call the parent class's _on_step method to handle all standard evaluation logic
        # This ensures that callback_after_eval and callback_on_new_best are properly called
        result = super()._on_step()
        
        # If it's time to evaluate, add our custom W&B logging
        if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
            logger.info(f"Running evaluation at step {self.num_timesteps} with eval_freq={self.eval_freq}")
            logger.info(f"n_eval_episodes: {self.n_eval_episodes}")
            logger.info(f"episode_length: {self.evaluations_length[-1] if self.evaluations_length else 'N/A'}")
            
            # Increment the evaluation event counter
            self.eval_count += 1
            
            # Get the evaluation results that were just computed by the parent class
            if len(self.evaluations_results) > 0:
                # Get the most recent evaluation results
                episode_rewards = self.evaluations_results[-1]
                episode_lengths = self.evaluations_length[-1]
                mean_reward = np.mean(episode_rewards)
                mean_ep_length = np.mean(episode_lengths)
                std_ep_length = np.std(episode_lengths)
                
                # Calculate normalized score (reward per step) for this evaluation
                if len(episode_lengths) > 0 and mean_ep_length > 0:
                    # Calculate per-episode normalized scores (the mathematically correct approach)
                    normalized_scores = [reward / length for reward, length in zip(episode_rewards, episode_lengths) if length > 0]
                    current_normalized_score = np.mean(normalized_scores) if normalized_scores else -np.inf
                    
                    # Track the best normalized score for hyperparameter optimization
                    if current_normalized_score > self.best_normalized_score:
                        self.best_normalized_score = current_normalized_score
                        logger.info(f"New best normalized validation score: {self.best_normalized_score:.6f} per step")
                        
                        # Save the best model based on normalized score (this is the better metric)
                        if self.best_model_save_path is not None:
                            import os
                            best_model_path = os.path.join(self.best_model_save_path, "best_model.zip")
                            self.model.save(best_model_path)
                            logger.info(f"Saved new best model to {best_model_path}")
                    
                    # Calculate annualized metrics using the same per-episode approach
                    normalized_yearly_scores = [score * TIMESTEPS_PER_YEAR for score in normalized_scores]
                    mean_reward_per_year = np.mean(normalized_yearly_scores)
                    std_reward_per_year = np.std(normalized_yearly_scores)
                else:
                    current_normalized_score = -np.inf
                    mean_reward_per_year = 0
                    std_reward_per_year = 0
                
                eval_metrics = {
                    "eval/mean_reward": float(mean_reward),
                    "eval/mean_ep_length": float(mean_ep_length),
                    "eval/std_ep_length": float(std_ep_length),
                    
                    # Normalized metrics using the mathematically correct per-episode approach
                    "eval/normalized_score_current": float(current_normalized_score),
                    "eval/normalized_score_best": float(self.best_normalized_score),
                    "eval/mean_reward_per_year": float(mean_reward_per_year),
                    "eval/std_reward_per_year": float(std_reward_per_year),
                    
                    # Add evaluation counter for proper WandB x-axis tracking
                    "eval/eval_count": self.eval_count,
                }
                
                if len(self.evaluations_successes) > 0 and len(self.evaluations_successes[-1]) > 0:
                    eval_metrics["eval/success_rate"] = float(np.mean(self.evaluations_successes[-1]))
                
                # Log to W&B with the current timestep
                wandb.log(eval_metrics, step=self.num_timesteps)
                logger.info(f"Normalized score this eval: {current_normalized_score:.6f}, Best so far: {self.best_normalized_score:.6f}")
        
        return result
