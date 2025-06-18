"""
Base environment class for RL training.
"""

from abc import ABC, abstractmethod
from typing import Tuple, Any, Dict, Optional
import numpy as np


class BaseEnv(ABC):
    """
    Abstract base class for RL environments.
    Follows the OpenAI Gym interface.
    """
    
    def __init__(self):
        """Initialize the base environment."""
        self.observation_space = None
        self.action_space = None
        self.current_step = 0
        self.episode_length = 0
        self.done = False
    
    @abstractmethod
    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        """
        Reset the environment to initial state.
        
        Args:
            seed: Random seed for reproducibility
            
        Returns:
            Initial observation
        """
        pass
    
    @abstractmethod
    def step(self, action: Any) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        """
        Take a step in the environment.
        
        Args:
            action: Action to take
            
        Returns:
            Tuple of (observation, reward, done, info)
        """
        pass
    
    @abstractmethod
    def render(self, mode: str = 'human') -> Any:
        """
        Render the environment.
        
        Args:
            mode: Rendering mode
            
        Returns:
            Rendered output (depends on mode)
        """
        pass
    
    def close(self) -> None:
        """Close the environment and clean up resources."""
        pass
    
    def seed(self, seed: Optional[int] = None) -> None:
        """
        Set random seed for the environment.
        
        Args:
            seed: Random seed
        """
        if seed is not None:
            np.random.seed(seed)


class ActionSpace:
    """Simple action space implementation."""
    
    def __init__(self, n: int):
        """
        Initialize discrete action space.
        
        Args:
            n: Number of discrete actions
        """
        self.n = n
    
    def sample(self) -> int:
        """Sample a random action."""
        return np.random.randint(0, self.n)
    
    def contains(self, action: int) -> bool:
        """Check if action is valid."""
        return 0 <= action < self.n


class ObservationSpace:
    """Simple observation space implementation."""
    
    def __init__(self, shape: Tuple[int, ...], dtype: np.dtype = np.float32):
        """
        Initialize observation space.
        
        Args:
            shape: Shape of observations
            dtype: Data type of observations
        """
        self.shape = shape
        self.dtype = dtype
    
    def sample(self) -> np.ndarray:
        """Sample a random observation."""
        return np.random.random(self.shape).astype(self.dtype)
    
    def contains(self, observation: np.ndarray) -> bool:
        """Check if observation is valid."""
        return (observation.shape == self.shape and 
                observation.dtype == self.dtype)
