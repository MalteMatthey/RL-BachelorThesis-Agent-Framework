"""
Experience replay buffer for off-policy RL algorithms.
"""

import numpy as np
from collections import deque
from typing import Tuple, List, Optional
import random
import logging

logger = logging.getLogger(__name__)


class ReplayBuffer:
    """
    Experience replay buffer for storing and sampling transitions.
    Used by off-policy algorithms like DQN.
    """
    
    def __init__(self, capacity: int, seed: Optional[int] = None):
        """
        Initialize the replay buffer.
        
        Args:
            capacity: Maximum number of transitions to store
            seed: Random seed for sampling
        """
        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)
        self.position = 0
        
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
        
        logger.info(f"Replay buffer initialized with capacity {capacity}")
    
    def push(self, state: np.ndarray, action: int, reward: float, 
             next_state: np.ndarray, done: bool) -> None:
        """
        Add a transition to the buffer.
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Whether episode is done
        """
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        
        self.buffer[self.position] = (
            state.copy(),
            action,
            reward,
            next_state.copy(),
            done
        )
        
        self.position = (self.position + 1) % self.capacity
    
    def sample(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, 
                                             np.ndarray, np.ndarray]:
        """
        Sample a batch of transitions.
        
        Args:
            batch_size: Number of transitions to sample
            
        Returns:
            Tuple of (states, actions, rewards, next_states, dones) as numpy arrays
        """
        if len(self.buffer) < batch_size:
            raise ValueError(f"Buffer contains {len(self.buffer)} transitions, "
                           f"cannot sample {batch_size}")
        
        # Sample batch
        batch = random.sample(self.buffer, batch_size)
        
        # Unpack batch
        states, actions, rewards, next_states, dones = zip(*batch)
        
        # Convert to numpy arrays
        states = np.array(states, dtype=np.float32)
        actions = np.array(actions, dtype=np.int64)
        rewards = np.array(rewards, dtype=np.float32)
        next_states = np.array(next_states, dtype=np.float32)
        dones = np.array(dones, dtype=np.bool_)
        
        return states, actions, rewards, next_states, dones
    
    def __len__(self) -> int:
        """Return current size of buffer."""
        return len(self.buffer)
    
    def is_ready(self, min_size: int) -> bool:
        """
        Check if buffer has enough samples for training.
        
        Args:
            min_size: Minimum number of samples required
            
        Returns:
            True if buffer is ready for sampling
        """
        return len(self.buffer) >= min_size
    
    def clear(self) -> None:
        """Clear all transitions from buffer."""
        self.buffer.clear()
        self.position = 0
        logger.info("Replay buffer cleared")
    
    def get_statistics(self) -> dict:
        """
        Get statistics about the replay buffer.
        
        Returns:
            Dictionary with buffer statistics
        """
        if len(self.buffer) == 0:
            return {
                'size': 0,
                'capacity': self.capacity,
                'utilization': 0.0,
                'avg_reward': 0.0,
                'reward_std': 0.0
            }
        
        # Extract rewards for statistics
        rewards = [transition[2] for transition in self.buffer]
        
        return {
            'size': len(self.buffer),
            'capacity': self.capacity,
            'utilization': len(self.buffer) / self.capacity,
            'avg_reward': np.mean(rewards),
            'reward_std': np.std(rewards),
            'min_reward': np.min(rewards),
            'max_reward': np.max(rewards)
        }


class PrioritizedReplayBuffer(ReplayBuffer):
    """
    Prioritized Experience Replay buffer.
    Samples transitions with probability proportional to their TD error.
    """
    
    def __init__(self, capacity: int, alpha: float = 0.6, beta: float = 0.4,
                 beta_increment: float = 0.001, seed: Optional[int] = None):
        """
        Initialize the prioritized replay buffer.
        
        Args:
            capacity: Maximum number of transitions to store
            alpha: Prioritization exponent (0 = uniform, 1 = full prioritization)
            beta: Importance sampling exponent (0 = no correction, 1 = full correction)
            beta_increment: Increment for beta per sampling step
            seed: Random seed for sampling
        """
        super().__init__(capacity, seed)
        
        self.alpha = alpha
        self.beta = beta
        self.beta_increment = beta_increment
        
        # Priority tree (simplified implementation using list)
        self.priorities = deque(maxlen=capacity)
        self.max_priority = 1.0
        
        logger.info(f"Prioritized replay buffer initialized with capacity {capacity}, "
                   f"alpha={alpha}, beta={beta}")
    
    def push(self, state: np.ndarray, action: int, reward: float,
             next_state: np.ndarray, done: bool, priority: float = None) -> None:
        """
        Add a transition to the buffer with priority.
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Whether episode is done
            priority: Priority value (uses max priority if None)
        """
        super().push(state, action, reward, next_state, done)
        
        if priority is None:
            priority = self.max_priority
        
        if len(self.priorities) < self.capacity:
            self.priorities.append(priority)
        else:
            # Update priority at the same position as the transition
            self.priorities[self.position - 1] = priority
        
        # Update max priority
        self.max_priority = max(self.max_priority, priority)
    
    def sample(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray,
                                             np.ndarray, np.ndarray, np.ndarray, List[int]]:
        """
        Sample a batch of transitions using prioritized sampling.
        
        Args:
            batch_size: Number of transitions to sample
            
        Returns:
            Tuple of (states, actions, rewards, next_states, dones, weights, indices)
        """
        if len(self.buffer) < batch_size:
            raise ValueError(f"Buffer contains {len(self.buffer)} transitions, "
                           f"cannot sample {batch_size}")
        
        # Calculate sampling probabilities
        priorities = np.array(self.priorities)
        priorities = priorities ** self.alpha
        probabilities = priorities / np.sum(priorities)
        
        # Sample indices
        indices = np.random.choice(len(self.buffer), batch_size, p=probabilities)
        
        # Sample transitions
        batch = [self.buffer[idx] for idx in indices]
        states, actions, rewards, next_states, dones = zip(*batch)
        
        # Calculate importance sampling weights
        weights = (len(self.buffer) * probabilities[indices]) ** (-self.beta)
        weights = weights / np.max(weights)  # Normalize
        
        # Increment beta
        self.beta = min(1.0, self.beta + self.beta_increment)
        
        # Convert to numpy arrays
        states = np.array(states, dtype=np.float32)
        actions = np.array(actions, dtype=np.int64)
        rewards = np.array(rewards, dtype=np.float32)
        next_states = np.array(next_states, dtype=np.float32)
        dones = np.array(dones, dtype=np.bool_)
        weights = np.array(weights, dtype=np.float32)
        
        return states, actions, rewards, next_states, dones, weights, indices.tolist()
    
    def update_priorities(self, indices: List[int], priorities: np.ndarray) -> None:
        """
        Update priorities for sampled transitions.
        
        Args:
            indices: Indices of transitions to update
            priorities: New priority values
        """
        for idx, priority in zip(indices, priorities):
            self.priorities[idx] = priority
            self.max_priority = max(self.max_priority, priority)


def create_replay_buffer(capacity: int, prioritized: bool = False, 
                        seed: Optional[int] = None, **kwargs) -> ReplayBuffer:
    """
    Factory function to create replay buffer.
    
    Args:
        capacity: Buffer capacity
        prioritized: Whether to use prioritized replay
        seed: Random seed
        **kwargs: Additional arguments for prioritized buffer
        
    Returns:
        Replay buffer instance
    """
    if prioritized:
        return PrioritizedReplayBuffer(capacity, seed=seed, **kwargs)
    else:
        return ReplayBuffer(capacity, seed=seed)
