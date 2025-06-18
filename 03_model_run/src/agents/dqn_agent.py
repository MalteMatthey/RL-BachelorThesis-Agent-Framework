"""
Deep Q-Network (DQN) agent implementation.
"""

import torch
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from typing import Dict, Any, Optional
import logging
from pathlib import Path
import copy

from .base_agent import BaseAgent
from .replay_buffer import ReplayBuffer, create_replay_buffer
from .networks.q_network import create_q_network
from ..config.loaders import AlgorithmParams, NetworkConfig

logger = logging.getLogger(__name__)


class DQNAgent(BaseAgent):
    """
    Deep Q-Network agent with experience replay and target network.
    Supports Double DQN and Dueling DQN variants.
    """
    
    def __init__(self, state_dim: int, action_dim: int, network_config: NetworkConfig,
                 params: AlgorithmParams, device: str = 'cpu'):
        """
        Initialize the DQN agent.
        
        Args:
            state_dim: Dimension of state space
            action_dim: Dimension of action space
            network_config: Neural network configuration
            params: Algorithm parameters
            device: Device to run on ('cpu' or 'cuda')
        """
        super().__init__(state_dim, action_dim)
        
        self.params = params
        self.device = device
        
        # Exploration parameters
        self.epsilon = params.epsilon_start
        self.epsilon_start = params.epsilon_start
        self.epsilon_end = params.epsilon_end
        self.epsilon_decay = params.epsilon_decay
        
        # Training parameters
        self.learning_rate = params.learning_rate
        self.gamma = params.gamma
        self.batch_size = params.batch_size
        self.target_update_frequency = params.target_update_frequency
        
        # Algorithm variants
        self.double_dqn = params.double_dqn
        self.dueling_dqn = params.dueling_dqn
        
        # Create networks
        self.q_network = create_q_network(
            state_dim, action_dim, network_config, dueling=self.dueling_dqn
        ).to(device)
        
        self.target_network = create_q_network(
            state_dim, action_dim, network_config, dueling=self.dueling_dqn
        ).to(device)
        
        # Initialize target network with same weights
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()
        
        # Optimizer
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=self.learning_rate)
        
        # Replay buffer
        self.replay_buffer = create_replay_buffer(
            capacity=params.replay_buffer_size,
            prioritized=False  # Can be extended to support prioritized replay
        )
        
        # Training tracking
        self.target_update_counter = 0
        self.loss_history = []
        
        logger.info(f"DQN Agent initialized on {device}")
        logger.info(f"Double DQN: {self.double_dqn}, Dueling DQN: {self.dueling_dqn}")
        logger.info(f"Network parameters: {sum(p.numel() for p in self.q_network.parameters())}")
    
    def select_action(self, state: np.ndarray, deterministic: bool = False) -> int:
        """
        Select action using epsilon-greedy policy.
        
        Args:
            state: Current state observation
            deterministic: Whether to use deterministic policy (ignores epsilon)
            
        Returns:
            Selected action index
        """
        if not deterministic and np.random.random() < self.epsilon:
            # Random action
            action = np.random.randint(0, self.action_dim)
        else:
            # Greedy action
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
                q_values = self.q_network(state_tensor)
                action = q_values.argmax().item()
        
        return action
    
    def store_transition(self, state: np.ndarray, action: int, reward: float,
                        next_state: np.ndarray, done: bool) -> None:
        """
        Store a transition in the replay buffer.
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Whether episode is done
        """
        self.replay_buffer.push(state, action, reward, next_state, done)
    
    def learn(self) -> Dict[str, Any]:
        """
        Perform one learning step using experience replay.
        
        Returns:
            Dictionary with learning statistics
        """
        if not self.replay_buffer.is_ready(self.batch_size):
            return {'loss': 0.0, 'q_mean': 0.0, 'epsilon': self.epsilon}
        
        # Sample batch from replay buffer
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)
        
        # Convert to tensors
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.BoolTensor(dones).to(self.device)
        
        # Current Q values
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1))
        
        # Next Q values
        with torch.no_grad():
            if self.double_dqn:
                # Double DQN: use main network to select actions, target network to evaluate
                next_actions = self.q_network(next_states).argmax(1, keepdim=True)
                next_q_values = self.target_network(next_states).gather(1, next_actions)
            else:
                # Standard DQN: use target network for both selection and evaluation
                next_q_values = self.target_network(next_states).max(1)[0].unsqueeze(1)
            
            # Calculate target Q values
            target_q_values = rewards.unsqueeze(1) + (self.gamma * next_q_values * ~dones.unsqueeze(1))
        
        # Compute loss
        loss = F.mse_loss(current_q_values, target_q_values)
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), max_norm=1.0)
        
        self.optimizer.step()
        
        # Update target network
        self.target_update_counter += 1
        if self.target_update_counter >= self.target_update_frequency:
            self.target_network.load_state_dict(self.q_network.state_dict())
            self.target_update_counter = 0
        
        # Update epsilon
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
        
        # Update training step
        self.training_step += 1
        
        # Store loss for tracking
        self.loss_history.append(loss.item())
        if len(self.loss_history) > 1000:  # Keep only recent losses
            self.loss_history = self.loss_history[-1000:]
        
        # Return statistics
        stats = {
            'loss': loss.item(),
            'q_mean': current_q_values.mean().item(),
            'q_std': current_q_values.std().item(),
            'target_q_mean': target_q_values.mean().item(),
            'epsilon': self.epsilon,
            'replay_buffer_size': len(self.replay_buffer),
            'training_step': self.training_step
        }
        
        return stats
    
    def save_model(self, filepath: str) -> None:
        """
        Save the agent's model and training state.
        
        Args:
            filepath: Path to save the model
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        checkpoint = {
            'q_network_state_dict': self.q_network.state_dict(),
            'target_network_state_dict': self.target_network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'training_step': self.training_step,
            'episode_count': self.episode_count,
            'total_reward': self.total_reward,
            'params': self.params,
            'loss_history': self.loss_history
        }
        
        torch.save(checkpoint, filepath)
        logger.info(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str) -> None:
        """
        Load the agent's model and training state.
        
        Args:
            filepath: Path to load the model from
        """
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        checkpoint = torch.load(filepath, map_location=self.device)
        
        self.q_network.load_state_dict(checkpoint['q_network_state_dict'])
        self.target_network.load_state_dict(checkpoint['target_network_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        self.epsilon = checkpoint['epsilon']
        self.training_step = checkpoint['training_step']
        self.episode_count = checkpoint['episode_count']
        self.total_reward = checkpoint['total_reward']
        self.loss_history = checkpoint.get('loss_history', [])
        
        logger.info(f"Model loaded from {filepath}")
        logger.info(f"Training step: {self.training_step}, Episodes: {self.episode_count}")
    
    def set_training_mode(self, training: bool = True) -> None:
        """
        Set the agent's training mode.
        
        Args:
            training: Whether agent is in training mode
        """
        if training:
            self.q_network.train()
        else:
            self.q_network.eval()
    
    def get_q_values(self, state: np.ndarray) -> np.ndarray:
        """
        Get Q-values for a given state.
        
        Args:
            state: State observation
            
        Returns:
            Q-values for all actions
        """
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.q_network(state_tensor)
            return q_values.cpu().numpy().flatten()
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get comprehensive training statistics.
        
        Returns:
            Dictionary with training statistics
        """
        base_stats = super().get_statistics()
        
        # Add DQN-specific statistics
        dqn_stats = {
            'epsilon': self.epsilon,
            'replay_buffer_size': len(self.replay_buffer),
            'replay_buffer_capacity': self.replay_buffer.capacity,
            'target_update_counter': self.target_update_counter,
            'recent_loss': np.mean(self.loss_history[-100:]) if self.loss_history else 0.0,
            'loss_std': np.std(self.loss_history[-100:]) if self.loss_history else 0.0
        }
        
        # Combine statistics
        base_stats.update(dqn_stats)
        return base_stats
    
    def reset_episode(self) -> None:
        """Reset any episode-specific state in the agent."""
        # DQN doesn't need episode-specific resets
        pass
