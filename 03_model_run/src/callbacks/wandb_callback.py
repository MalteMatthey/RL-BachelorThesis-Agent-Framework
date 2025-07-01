"""
Custom Weights & Biases callback for RL training.
Provides comprehensive logging of episode and step-level metrics.
"""
import logging
import numpy as np
import wandb
from stable_baselines3.common.callbacks import BaseCallback

logger = logging.getLogger(__name__)


class WandbCallback(BaseCallback):
    """
    Custom callback for logging training metrics to Weights & Biases.
    It handles both environments wrapped with stable-baselines3's Monitor
    and unwrapped environments that provide 'episode_stats' in the info dict.
    Only logs episodes from the training environment, not evaluation episodes.
    """
    
    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_rewards = []
        self.episode_lengths = []
        self.episode_costs = []
        self.step_count = 0
        self.last_episode_step = 0
        self._training_env_ref = None  # Will be set when callback is initialized
    
    def _on_training_start(self) -> None:
        """Called when training starts - store reference to training environment."""
        self._training_env_ref = self.model.env
        
    def _on_step(self) -> bool:
        """Called at each step of the training."""
        self.step_count += 1
        
        # Use the model's actual timestep count for W&B logging (handles resume correctly)
        actual_timestep = self.model.num_timesteps
        
        # Check for episode completion (works for all algorithms)
        infos = self.locals.get('infos', [])
        if infos and len(infos) > 0:
            info = infos[0]
            # Only log episodes from the training environment, not evaluation episodes
            # We can identify evaluation episodes by checking if we're in an eval callback context
            # or by checking environment attributes
            current_env = self.locals.get('env', self._training_env_ref)
            
            # Skip logging if this appears to be from an evaluation environment
            # EvalCallback episodes should be handled by the SB3 logger
            if hasattr(info, '_eval_episode') or 'eval' in str(type(current_env)).lower():
                return True
            
            # Monitor wrapper puts episode info in '_episode' key when episode completes
            # Also check for direct episode_stats (for non-Monitor wrapped environments)
            episode_completed = False
            episode_reward = None
            episode_length = None
            episode_stats = None
            
            # Check Monitor wrapper episode completion
            if '_episode' in info:
                episode_completed = True
                episode_reward = info['_episode']['r']
                episode_length = info['_episode']['l']
                # Note: Monitor doesn't preserve custom episode_stats, so we need to track differently
            elif 'episode_stats' in info:
                # Direct episode stats from unwrapped environment
                episode_completed = True
                episode_stats = info['episode_stats']
                episode_reward = episode_stats.get('total_reward', 0)
                # Use the same episode length calculation as Monitor for consistency
                episode_length = self.step_count - self.last_episode_step
            
            if episode_completed:
                episode_num = len(self.episode_rewards)
                
                # For Monitor wrapper, estimate cost from reward (reward = -cost in your env)
                if episode_stats is None:
                    episode_cost = -episode_reward  # Since reward = -cost
                    # Create minimal stats for logging
                    episode_stats = {
                        'total_cost': episode_cost,
                        'total_reward': episode_reward,
                        'grid_import_kwh': 0,  # Not available from Monitor
                        'grid_export_kwh': 0,  # Not available from Monitor
                        'battery_cycles': 0    # Not available from Monitor
                    }
                else:
                    episode_cost = episode_stats.get('total_cost', 0)
                
                # Store episode data
                self.episode_rewards.append(episode_reward)
                self.episode_costs.append(episode_cost)
                self.episode_lengths.append(episode_length)
                self.last_episode_step = self.step_count
                
                # Log episode metrics using actual timestep
                # Calculate normalized metrics for year comparison
                timesteps_per_year = 365 * 24 * 4  # 35,040 timesteps per year (15-min intervals)
                reward_per_timestep = episode_reward / episode_length if episode_length > 0 else 0
                
                wandb.log({
                    "episode/reward": episode_reward,
                    "episode/cost_eur": episode_cost,
                    "episode/length": episode_length,
                    "episode/number": episode_num,
                    "episode/grid_import_kwh": episode_stats.get('grid_import_kwh', 0),
                    "episode/grid_export_kwh": episode_stats.get('grid_export_kwh', 0),
                    "episode/battery_cycles": episode_stats.get('battery_cycles', 0),
                    
                    # Running averages
                    "episode/avg_reward_last_10": np.mean(self.episode_rewards[-10:]) if len(self.episode_rewards) >= 10 else episode_reward,
                    "episode/avg_cost_last_10": np.mean(self.episode_costs[-10:]) if len(self.episode_costs) >= 10 else episode_cost,
                    
                    # Normalized metrics for comparison with evaluation
                    "episode/reward_per_timestep": reward_per_timestep,
                    "episode/reward_per_year_normalized": reward_per_timestep * timesteps_per_year,
                    
                    # Performance metrics (episode is one year)
                    "performance/cost_per_kwh": episode_cost / max(episode_stats.get('grid_import_kwh', 0) or 0.1, 0.1),
                    "performance/annual_cost_eur": episode_cost,
                    "performance/daily_cost_estimate": episode_cost / 365,
                }, step=actual_timestep)
                
                logger.info(f"Episode {episode_num}: Reward={episode_reward:.2f}, Cost={episode_cost:.2f} EUR")
        
        # Log step-level metrics every 1000 steps using actual timestep
        if actual_timestep % 1000 == 0:
            # Get current info if available
            if infos and len(infos) > 0:
                info = infos[0]
                
                # Log step metrics
                wandb.log({
                    "step/global_step": actual_timestep,
                    "step/battery_soc": info.get('battery_soc_percent', 0),
                    "step/grid_power_kw": info.get('grid_power_kw', 0),
                    "step/cost_eur": info.get('cost_eur', 0),
                    "step/action": info.get('action_name', 'unknown'),
                }, step=actual_timestep)
        
        return True
