"""
Custom evaluation callback that logs evaluation metrics to Weights & Biases.
Extends the standard EvalCallback to ensure eval metrics appear in W&B.
"""
import logging
import numpy as np
import wandb
from stable_baselines3.common.callbacks import EvalCallback

logger = logging.getLogger(__name__)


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
    
    def _on_step(self) -> bool:
        """
        Override the parent _on_step to add W&B logging.
        """
        # First call the parent class's _on_step method to handle all standard evaluation logic
        # This ensures that callback_after_eval and callback_on_new_best are properly called
        result = super()._on_step()
        
        # If it's time to evaluate, add our custom W&B logging
        if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
            # Get the evaluation results that were just computed by the parent class
            if len(self.evaluations_results) > 0:
                # Get the most recent evaluation results
                episode_rewards = self.evaluations_results[-1]
                episode_lengths = self.evaluations_length[-1]
                
                mean_reward = np.mean(episode_rewards)
                std_reward = np.std(episode_rewards)
                mean_ep_length = np.mean(episode_lengths)
                std_ep_length = np.std(episode_lengths)
                
                # Additional logging to W&B
                # Calculate normalized rewards per year for better comparison
                timesteps_per_year = 365 * 24 * 4  # 35,040 timesteps per year (15-min intervals)
                
                # Calculate annualized rewards
                mean_reward_per_year = (mean_reward / mean_ep_length) * timesteps_per_year if mean_ep_length > 0 else 0
                std_reward_per_year = (std_reward / mean_ep_length) * timesteps_per_year if mean_ep_length > 0 else 0
                
                eval_metrics = {
                    "eval/mean_reward": float(mean_reward),
                    "eval/mean_ep_length": float(mean_ep_length),
                    "eval/std_ep_length": float(std_ep_length),
                    
                    # Normalized rewards per year for better comparison with training episodes
                    "eval/mean_reward_per_year": float(mean_reward_per_year),
                    "eval/std_reward_per_year": float(std_reward_per_year),
                    "eval/reward_per_timestep": float(mean_reward / mean_ep_length) if mean_ep_length > 0 else 0,
                }
                
                if len(self.evaluations_successes) > 0 and len(self.evaluations_successes[-1]) > 0:
                    eval_metrics["eval/success_rate"] = float(np.mean(self.evaluations_successes[-1]))
                
                # Log to W&B with the current timestep
                wandb.log(eval_metrics, step=self.num_timesteps)
                logger.info(f"Logged evaluation metrics to W&B: {eval_metrics}")
        
        return result
