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

    LOG_STEP_INTERVAL = 2500  # Interval for logging step-level and action frequency metrics
    MAX_ACTION_TYPES = 100 # Pre-allocate for a reasonable number of unique action types
    COMMIT_EVERY_N_STEP_LOGS = 10  # Commit every N step log intervals (e.g., 10 * 2500 = every 25000 steps)
    
    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_rewards = []
        self.episode_lengths = []
        self.episode_costs = []
        self.step_count = 0
        self.last_episode_step = 0
        self._training_env_ref = None  # Will be set when callback is initialized
        
        # Track step logs for commit timing
        self.step_logs_since_commit = 0
        
        # --- OPTIMIZED ACTION FREQUENCY TRACKING ---
        # We map string action names to integer IDs for fast counting in numpy arrays,
        # which is much faster than dictionary operations in a hot loop.
        self.action_name_to_id = {}
        self.id_to_action_name = []
        self.next_action_id = 0
        self.action_counts = np.zeros(self.MAX_ACTION_TYPES, dtype=np.int32)
        self.episode_action_counts = np.zeros(self.MAX_ACTION_TYPES, dtype=np.int32)
        self.last_action_log_step = 0  # Track when we last logged action frequencies
    
    def _on_training_start(self) -> None:
        """Called when training starts - store reference to training environment."""
        self._training_env_ref = self.model.env
    
    def _on_training_end(self) -> None:
        """Called when training ends - commit any remaining logs."""
        logger.info("Training ended, committing any pending wandb logs...")
        if wandb.run:
            wandb.log({}, commit=True)  # Commit any pending logs
    
    def _bin_continuous_action(self, action_value):
        """
        Bin continuous action values into discrete categories for frequency tracking.
        Assumes action values are normalized between -1 and 1 (common for RL).
        Adjust bins based on your action space range.
        """
        if action_value < -0.8:
            return "continuous_large_negative"
        elif action_value < -0.4:
            return "continuous_medium_negative"
        elif action_value < -0.1:
            return "continuous_small_negative"
        elif action_value < 0.1:
            return "continuous_near_zero"
        elif action_value < 0.4:
            return "continuous_small_positive"
        elif action_value < 0.8:
            return "continuous_medium_positive"
        else:
            return "continuous_large_positive"
        
    def _on_step(self) -> bool:
        """Called at each step of the training."""
        self.step_count += 1
        
        # Use the model's actual timestep count for W&B logging (handles resume correctly)
        actual_timestep = self.model.num_timesteps
        
        # Get data from the step
        infos = self.locals.get('infos', [])
        actions = self.locals.get('actions', None)
        
        # Process actions from all parallel environments
        if infos and len(infos) > 0:
            for env_idx, info in enumerate(infos):
                action_name = info.get('action_name', None)
                
                # Handle continuous actions if action_name is not provided
                if action_name is None and actions is not None:
                    # Get action for this specific environment
                    if hasattr(actions, '__len__') and len(actions) > env_idx:
                        action_value = actions[env_idx]
                        
                        # For continuous actions, create bins to categorize them
                        if isinstance(action_value, (int, float)):
                            # Single continuous value - bin it
                            action_name = self._bin_continuous_action(action_value)
                        elif hasattr(action_value, '__len__'):
                            # Multi-dimensional continuous action - use first dimension
                            action_name = self._bin_continuous_action(float(action_value[0])) if len(action_value) >= 1 else 'continuous_empty'
                        else:
                            action_name = 'continuous_unknown'
                    else:
                        action_name = 'unknown'
                
                if action_name is None:
                    action_name = 'unknown'
                
                # Optimized action counting
                if action_name not in self.action_name_to_id:
                    if self.next_action_id >= self.MAX_ACTION_TYPES:
                        logger.warning(f"Exceeded max action types ({self.MAX_ACTION_TYPES}). Some actions may not be tracked.")
                        action_id = -1
                    else:
                        action_id = self.next_action_id
                        self.action_name_to_id[action_name] = action_id
                        self.id_to_action_name.append(action_name)
                        self.next_action_id += 1
                else:
                    action_id = self.action_name_to_id[action_name]

                if action_id != -1:
                    self.action_counts[action_id] += 1
                    self.episode_action_counts[action_id] += 1
        
        # Check for episode completion (works for all algorithms)
        if infos and len(infos) > 0:
            info = infos[0] # Note: This only checks the first env, which is a bug for parallel envs but preserved from original code.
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
            episode_completed, episode_reward, episode_length, episode_stats = False, None, None, None
            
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
                    episode_cost = -episode_reward
                    episode_stats = {'total_cost': episode_cost, 'total_reward': episode_reward}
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
                
                # Calculate action distribution for this episode
                total_episode_actions = self.episode_action_counts.sum()
                episode_action_percentages = {}
                for action_id in range(self.next_action_id):
                    count = self.episode_action_counts[action_id]
                    if count > 0:
                        action_name = self.id_to_action_name[action_id]
                        episode_action_percentages[f"episode/action_pct_{action_name}"] = (count / total_episode_actions * 100) if total_episode_actions > 0 else 0
                
                # Prepare episode metrics
                episode_metrics = {
                    "episode/reward": episode_reward, "episode/cost_eur": episode_cost, "episode/length": episode_length,
                    "episode/number": episode_num, "episode/grid_import_kwh": episode_stats.get('grid_import_kwh', 0),
                    "episode/grid_export_kwh": episode_stats.get('grid_export_kwh', 0), "episode/battery_cycles": episode_stats.get('battery_cycles', 0),
                    "episode/avg_reward_last_10": np.mean(self.episode_rewards[-10:]), "episode/avg_cost_last_10": np.mean(self.episode_costs[-10:]),
                    "episode/reward_per_timestep": reward_per_timestep, "episode/reward_per_year_normalized": reward_per_timestep * timesteps_per_year,
                    "performance/cost_per_kwh": episode_cost / max(episode_stats.get('grid_import_kwh', 0) or 0.1, 0.1),
                    "performance/annual_cost_eur": episode_cost, "performance/daily_cost_estimate": episode_cost / 365,
                }
                
                # Add episode action percentages to metrics
                episode_metrics.update(episode_action_percentages)
                
                # Always log episode metrics without committing (commit happens on step intervals)
                if wandb.run:
                    wandb.log(episode_metrics, step=actual_timestep, commit=False)
                
                # Reset episode action counts for next episode
                self.episode_action_counts.fill(0) # Reset episode counts
                
                logger.info(f"Episode {episode_num}: Reward={episode_reward:.2f}, Cost={episode_cost:.2f} EUR")
        
        # Log step-level metrics every 2500 training steps (2500/n_envs steps per environment)
        n_envs = len(infos) if infos else 1
        
        # Calculate the closest multiple of n_envs to LOG_STEP_INTERVAL
        # With 512 envs and LOG_STEP_INTERVAL=2500, we need to find a multiple of 512 close to 2500
        # 2500 / 512 = 4.88, so we round to 5 steps per env = 5 * 512 = 2560 total timesteps
        steps_per_env = max(1, round(self.LOG_STEP_INTERVAL / n_envs))
        actual_log_interval = steps_per_env * n_envs
        
        # Log when we reach the calculated interval
        should_log = actual_timestep % actual_log_interval == 0 and actual_timestep > 0
        
        if should_log:
            # Get current info if available
            if infos and len(infos) > 0:
                info = infos[0]
                
                # Log step metrics without committing (will be committed with action frequency metrics)
                step_metrics = {
                    "step/global_step": actual_timestep, "step/timesteps_per_env": actual_timestep // n_envs,
                    "step/battery_soc": info.get('battery_soc_percent', 0), "step/grid_power_kw": info.get('grid_power_kw', 0),
                    "step/cost_eur": info.get('cost_eur', 0), "step/action": info.get('action_name', 'unknown'),
                }
                if wandb.run:
                    wandb.log(step_metrics, step=actual_timestep, commit=False)
        
        # Log action frequency statistics using the same interval as step logging
        if should_log and actual_timestep > self.last_action_log_step:
            self.last_action_log_step = actual_timestep
            total_actions = self.action_counts.sum()
            
            # Increment step log counter for commit timing
            self.step_logs_since_commit += 1
            should_commit = self.step_logs_since_commit >= self.COMMIT_EVERY_N_STEP_LOGS
            
            if total_actions > 0:
                # Calculate global action percentages
                action_frequency_metrics = {}
                for action_id in range(self.next_action_id):
                    count = self.action_counts[action_id]
                    if count > 0:
                        action_name = self.id_to_action_name[action_id]
                        percentage = (count / total_actions) * 100
                        action_frequency_metrics[f"actions/global_pct_{action_name}"] = percentage
                        action_frequency_metrics[f"actions/global_count_{action_name}"] = count
                
                # Add total action count and environment info
                action_frequency_metrics["actions/total_actions"] = total_actions
                action_frequency_metrics["actions/n_envs"] = n_envs
                
                # Log most and least used actions
                counts_with_names = [(self.id_to_action_name[i], self.action_counts[i]) for i in range(self.next_action_id) if self.action_counts[i] > 0]
                sorted_actions = sorted(counts_with_names, key=lambda x: x[1], reverse=True)
                if sorted_actions:
                    action_stats_metrics = {
                        "actions/most_used_action": sorted_actions[0][0],
                        "actions/most_used_percentage": (sorted_actions[0][1] / total_actions) * 100,
                        "actions/least_used_action": sorted_actions[-1][0],
                        "actions/least_used_percentage": (sorted_actions[-1][1] / total_actions) * 100,
                    }
                    # Combine all action metrics
                    action_frequency_metrics.update(action_stats_metrics)
                
                # Decide whether to commit or not
                if should_commit:
                    if wandb.run:
                        wandb.log(action_frequency_metrics, step=actual_timestep, commit=True)
                    self.step_logs_since_commit = 0  # Reset counter
                    logger.debug(f"Committed step and action metrics at step {actual_timestep} (every {self.COMMIT_EVERY_N_STEP_LOGS * self.LOG_STEP_INTERVAL} steps)")
                else:
                    if wandb.run:
                        wandb.log(action_frequency_metrics, step=actual_timestep, commit=False)
                
                logger.info(f"Action frequencies at step {actual_timestep}: {dict(sorted_actions[:3])}")
            
            elif should_commit:
                # No action data but we should commit pending logs anyway
                if wandb.run:
                    wandb.log({}, commit=True)
                self.step_logs_since_commit = 0
                logger.debug(f"Committed pending logs at step {actual_timestep}")
        
        return True
