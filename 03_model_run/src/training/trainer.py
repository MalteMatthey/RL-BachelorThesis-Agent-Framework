"""
Training loop for RL agents.
"""

import time
import numpy as np
from typing import Dict, Any, Optional, List
import logging
from pathlib import Path
import json
import csv

from ..agents.base_agent import BaseAgent
from ..environment.base_env import BaseEnv
from ..config.loaders import TrainingConfig

logger = logging.getLogger(__name__)


class Trainer:
    """
    Training loop manager for RL agents.
    Handles episode execution, logging, checkpointing, and evaluation.
    """
    
    def __init__(self, agent: BaseAgent, env: BaseEnv, config: TrainingConfig,
                 save_dir: Optional[str] = None):
        """
        Initialize the trainer.
        
        Args:
            agent: RL agent to train
            env: Environment to train in
            config: Training configuration
            save_dir: Directory to save models and logs
        """
        self.agent = agent
        self.env = env
        self.config = config
        
        # Setup save directory
        if save_dir:
            self.save_dir = Path(save_dir)
            self.save_dir.mkdir(parents=True, exist_ok=True)
        else:
            self.save_dir = None
        
        # Training state
        self.episode = 0
        self.total_steps = 0
        self.best_avg_reward = float('-inf')
        self.episodes_without_improvement = 0
        
        # Tracking
        self.episode_rewards = []
        self.episode_lengths = []
        self.episode_costs = []
        self.training_stats = []
        
        # Timing
        self.start_time = None
        self.episode_start_time = None
        
        logger.info(f"Trainer initialized for {config.num_episodes} episodes")
        if self.save_dir:
            logger.info(f"Saving to: {self.save_dir}")
    
    def run(self) -> Dict[str, Any]:
        """
        Run the complete training loop.
        
        Returns:
            Dictionary with final training statistics
        """
        logger.info("Starting training...")
        self.start_time = time.time()
        
        try:
            for episode in range(self.config.num_episodes):
                self.episode = episode
                
                # Run episode
                episode_stats = self._run_episode()
                
                # Update tracking
                self._update_tracking(episode_stats)
                
                # Logging
                if episode % self.config.log_frequency_episodes == 0:
                    self._log_progress()
                
                # Save model
                if (self.save_dir and 
                    episode % self.config.save_frequency_episodes == 0 and 
                    episode > 0):
                    self._save_checkpoint(episode)
                
                # Validation/evaluation
                if episode % self.config.validation_frequency_episodes == 0:
                    self._run_validation()
                
                # Early stopping check
                if self._check_early_stopping():
                    logger.info(f"Early stopping triggered at episode {episode}")
                    break
            
            # Final save
            if self.save_dir:
                self._save_final_model()
                self._save_training_log()
            
            training_time = time.time() - self.start_time
            logger.info(f"Training completed in {training_time:.2f} seconds")
            
            return self._get_final_stats(training_time)
            
        except KeyboardInterrupt:
            logger.info("Training interrupted by user")
            if self.save_dir:
                self._save_checkpoint(self.episode, suffix="_interrupted")
            return self._get_final_stats(time.time() - self.start_time)
        
        except Exception as e:
            logger.error(f"Training failed with error: {e}")
            raise
    
    def _run_episode(self) -> Dict[str, Any]:
        """
        Run a single training episode.
        
        Returns:
            Episode statistics
        """
        self.episode_start_time = time.time()
        
        # Reset environment and agent
        state = self.env.reset()
        self.agent.reset_episode()
        
        episode_reward = 0.0
        episode_cost = 0.0
        episode_steps = 0
        learning_stats = []
        
        while True:
            # Select and execute action
            action = self.agent.select_action(state, deterministic=False)
            next_state, reward, done, info = self.env.step(action)
            
            # Store transition (if agent supports it)
            if hasattr(self.agent, 'store_transition'):
                self.agent.store_transition(state, action, reward, next_state, done)
            
            # Learn (if agent supports it)
            if hasattr(self.agent, 'learn'):
                learn_stats = self.agent.learn()
                if learn_stats:
                    learning_stats.append(learn_stats)
            
            # Update episode stats
            episode_reward += reward
            episode_cost += info.get('cost_eur', 0.0)
            episode_steps += 1
            self.total_steps += 1
            
            state = next_state
            
            if done:
                break
        
        # Update agent episode stats
        self.agent.update_episode_stats(episode_reward)
        
        # Compile episode statistics
        episode_time = time.time() - self.episode_start_time
        
        episode_stats = {
            'episode': self.episode,
            'reward': episode_reward,
            'cost': episode_cost,
            'steps': episode_steps,
            'time': episode_time,
            'total_steps': self.total_steps
        }
        
        # Add episode summary from environment if available
        if 'episode_summary' in info:
            episode_stats.update(info['episode_summary'])
        
        # Add learning statistics
        if learning_stats:
            # Average learning stats over the episode
            avg_learning_stats = {}
            for key in learning_stats[0].keys():
                values = [stats[key] for stats in learning_stats if key in stats]
                if values:
                    avg_learning_stats[f'avg_{key}'] = np.mean(values)
                    avg_learning_stats[f'final_{key}'] = values[-1]
            
            episode_stats.update(avg_learning_stats)
        
        return episode_stats
    
    def _update_tracking(self, episode_stats: Dict[str, Any]) -> None:
        """
        Update training tracking with episode statistics.
        
        Args:
            episode_stats: Statistics from completed episode
        """
        self.episode_rewards.append(episode_stats['reward'])
        self.episode_lengths.append(episode_stats['steps'])
        self.episode_costs.append(episode_stats['cost'])
        self.training_stats.append(episode_stats)
        
        # Update best average reward for early stopping
        if len(self.episode_rewards) >= 100:
            avg_reward = np.mean(self.episode_rewards[-100:])
            if avg_reward > self.best_avg_reward + self.config.early_stopping.min_delta:
                self.best_avg_reward = avg_reward
                self.episodes_without_improvement = 0
            else:
                self.episodes_without_improvement += 1
    
    def _log_progress(self) -> None:
        """Log training progress."""
        recent_rewards = self.episode_rewards[-self.config.log_frequency_episodes:]
        recent_costs = self.episode_costs[-self.config.log_frequency_episodes:]
        recent_lengths = self.episode_lengths[-self.config.log_frequency_episodes:]
        
        # Calculate averages
        avg_reward = np.mean(recent_rewards)
        avg_cost = np.mean(recent_costs)
        avg_length = np.mean(recent_lengths)
        
        # Get agent statistics
        agent_stats = self.agent.get_statistics()
        
        elapsed_time = time.time() - self.start_time
        
        logger.info(f"Episode {self.episode:4d} | "
                   f"Avg Reward: {avg_reward:8.2f} | "
                   f"Avg Cost: {avg_cost:8.2f} EUR | "
                   f"Avg Steps: {avg_length:6.1f} | "
                   f"Total Steps: {self.total_steps:8d} | "
                   f"Time: {elapsed_time:6.1f}s")
        
        # Log agent-specific stats
        if 'epsilon' in agent_stats:
            logger.info(f"         Epsilon: {agent_stats['epsilon']:.4f} | "
                       f"Replay Buffer: {agent_stats.get('replay_buffer_size', 0):5d} | "
                       f"Recent Loss: {agent_stats.get('recent_loss', 0.0):.4f}")
    
    def _save_checkpoint(self, episode: int, suffix: str = "") -> None:
        """
        Save training checkpoint.
        
        Args:
            episode: Current episode number
            suffix: Optional suffix for filename
        """
        if not self.save_dir:
            return
        
        checkpoint_path = self.save_dir / f"checkpoint_episode_{episode}{suffix}.pth"
        self.agent.save_model(str(checkpoint_path))        # Save training metadata
        metadata = {
            'episode': int(episode),
            'total_steps': int(self.total_steps),
            'best_avg_reward': float(self.best_avg_reward),
            'episode_rewards': [float(reward) for reward in self.episode_rewards],
            'episode_costs': [float(cost) for cost in self.episode_costs],
            'episode_lengths': [int(length) for length in self.episode_lengths]
        }
        
        metadata_path = self.save_dir / f"training_metadata_episode_{episode}{suffix}.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(f"Checkpoint saved: {checkpoint_path}")
    
    def _save_final_model(self) -> None:
        """Save the final trained model."""
        if not self.save_dir:
            return
        
        final_model_path = self.save_dir / "final_model.pth"
        self.agent.save_model(str(final_model_path))
        logger.info(f"Final model saved: {final_model_path}")
    
    def _save_training_log(self) -> None:
        """Save detailed training log as CSV."""
        if not self.save_dir or not self.training_stats:
            return
        
        log_path = self.save_dir / "training_log.csv"
        
        # Get all possible keys from training stats
        all_keys = set()
        for stats in self.training_stats:
            all_keys.update(stats.keys())
        
        # Write CSV
        with open(log_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=sorted(all_keys))
            writer.writeheader()
            for stats in self.training_stats:
                writer.writerow(stats)
        
        logger.info(f"Training log saved: {log_path}")
    
    def _run_validation(self) -> None:
        """Run validation episodes."""
        # Simple validation: just log current performance
        if len(self.episode_rewards) >= 10:
            recent_avg = np.mean(self.episode_rewards[-10:])
            logger.info(f"Validation | Recent 10-episode average reward: {recent_avg:.2f}")
    
    def _check_early_stopping(self) -> bool:
        """
        Check if early stopping criteria are met.
        
        Returns:
            True if training should stop early
        """
        if not self.config.early_stopping.enabled:
            return False
        
        if len(self.episode_rewards) < 100:  # Need at least 100 episodes
            return False
        
        return self.episodes_without_improvement >= self.config.early_stopping.patience
    
    def _get_final_stats(self, training_time: float) -> Dict[str, Any]:
        """
        Get final training statistics.
        
        Args:
            training_time: Total training time in seconds
            
        Returns:
            Dictionary with final statistics
        """
        if not self.episode_rewards:
            return {'training_time': training_time}
        
        final_stats = {
            'total_episodes': len(self.episode_rewards),
            'total_steps': self.total_steps,
            'training_time': training_time,
            'final_avg_reward': np.mean(self.episode_rewards[-100:]) if len(self.episode_rewards) >= 100 else np.mean(self.episode_rewards),
            'best_avg_reward': self.best_avg_reward,
            'total_reward': sum(self.episode_rewards),
            'avg_episode_length': np.mean(self.episode_lengths),
            'avg_episode_cost': np.mean(self.episode_costs),
            'agent_stats': self.agent.get_statistics()
        }
        
        return final_stats
