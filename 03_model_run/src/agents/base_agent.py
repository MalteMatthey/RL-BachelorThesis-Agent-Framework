"""
Base agent class for RL algorithms.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional
import numpy as np
import logging

logger = logging.getLogger(__name__)


class BaseAgent(ABC):
    """
    Abstract base class for RL agents.
    Defines the interface that all agents must implement.
    """
    
    def __init__(self, state_dim: int, action_dim: int, **kwargs):
        """
        Initialize the base agent.
        
        Args:
            state_dim: Dimension of state space
            action_dim: Dimension of action space
            **kwargs: Additional agent-specific parameters
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        # Training state
        self.training_step = 0
        self.episode_count = 0
        self.total_reward = 0.0
        
        logger.info(f"Agent initialized: state_dim={state_dim}, action_dim={action_dim}")
    
    @abstractmethod
    def select_action(self, state: np.ndarray, deterministic: bool = False) -> int:
        """
        Select an action given the current state.
        
        Args:
            state: Current state observation
            deterministic: Whether to use deterministic policy
            
        Returns:
            Selected action
        """
        pass
    
    @abstractmethod
    def learn(self) -> Dict[str, Any]:
        """
        Perform one learning step.
        
        Returns:
            Dictionary with learning statistics
        """
        pass
    
    @abstractmethod
    def save_model(self, filepath: str) -> None:
        """
        Save the agent's model to file.
        
        Args:
            filepath: Path to save the model
        """
        pass
    
    @abstractmethod
    def load_model(self, filepath: str) -> None:
        """
        Load the agent's model from file.
        
        Args:
            filepath: Path to load the model from
        """
        pass
    
    def update_episode_stats(self, episode_reward: float) -> None:
        """
        Update episode statistics.
        
        Args:
            episode_reward: Total reward for the completed episode
        """
        self.episode_count += 1
        self.total_reward += episode_reward
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get training statistics.
        
        Returns:
            Dictionary with training statistics
        """
        avg_reward = self.total_reward / max(self.episode_count, 1)
        
        return {
            'training_step': self.training_step,
            'episode_count': self.episode_count,
            'total_reward': self.total_reward,
            'average_reward': avg_reward
        }
    
    def reset_episode(self) -> None:
        """Reset any episode-specific state in the agent."""
        pass
    
    def set_training_mode(self, training: bool = True) -> None:
        """
        Set the agent's training mode.
        
        Args:
            training: Whether agent is in training mode
        """
        # Default implementation does nothing
        # Override in subclasses that need this functionality
        pass
