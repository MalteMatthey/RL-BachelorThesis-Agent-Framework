"""
Custom evaluation callback that logs evaluation metrics to Weights & Biases.
Extends the standard EvalCallback to ensure eval metrics appear in W&B.
"""
import logging
import os
import numpy as np
import wandb
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.evaluation import evaluate_policy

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
        # Check if it's time to evaluate
        if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
            # Perform evaluation using the parent class method
            # But capture the results and log them to W&B
            
            # Evaluate the model
            episode_rewards, episode_lengths = evaluate_policy(
                self.model,
                self.eval_env,
                n_eval_episodes=self.n_eval_episodes,
                render=self.render,
                deterministic=self.deterministic,
                return_episode_rewards=True,
                warn=self.warn,
                callback=self._log_success_callback,
            )
            
            if self.log_path is not None:
                self.evaluations_timesteps.append(self.num_timesteps)
                self.evaluations_results.append(episode_rewards)
                self.evaluations_length.append(episode_lengths)

                kwargs = {}
                # Save success log if present
                if len(self._is_success_buffer) > 0:
                    self.evaluations_successes.append(self._is_success_buffer)
                    kwargs = dict(successes=self.evaluations_successes)

                np.savez(
                    self.log_path,
                    timesteps=self.evaluations_timesteps,
                    results=self.evaluations_results,
                    ep_lengths=self.evaluations_length,
                    **kwargs,
                )

            
            mean_reward, std_reward = np.mean(episode_rewards), np.std(episode_rewards)
            mean_ep_length, std_ep_length = np.mean(episode_lengths), np.std(episode_lengths)
            self.last_mean_reward = mean_reward

            if self.verbose >= 1:
                print(f"Eval num_timesteps={self.num_timesteps}, "
                      f"episode_reward={mean_reward:.2f} +/- {std_reward:.2f}")
                print(f"Episode length: {mean_ep_length:.2f} +/- {std_ep_length:.2f}")

            # Log to the model's logger (standard SB3 logging)
            self.logger.record("eval/mean_reward", float(mean_reward))
            self.logger.record("eval/mean_ep_length", mean_ep_length)

            if len(self._is_success_buffer) > 0:
                success_rate = np.mean(self._is_success_buffer)
                if self.verbose >= 1:
                    print(f"Success rate: {100 * success_rate:.2f}%")
                
                    self.logger.record("eval/success_rate", success_rate)
            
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
            
            if len(self._is_success_buffer) > 0:
                eval_metrics["eval/success_rate"] = float(np.mean(self._is_success_buffer))
            
            # Log to W&B with the current timestep
            wandb.log(eval_metrics, step=self.num_timesteps)
            logger.info(f"Logged evaluation metrics to W&B: {eval_metrics}")

            # Check for new best model
            if mean_reward > self.best_mean_reward:
                if self.verbose >= 1:
                    print("New best mean reward!")
                if self.best_model_save_path is not None:
                    self.model.save(os.path.join(self.best_model_save_path, "best_model"))
                self.best_mean_reward = mean_reward
                # Trigger callback after saving the new best model
                if self.callback_on_new_best is not None:
                    return self.callback_on_new_best.on_step()
            
            # Trigger callback after each evaluation
            if self.callback_after_eval is not None:
                return self.callback_after_eval.on_step()

        return True
