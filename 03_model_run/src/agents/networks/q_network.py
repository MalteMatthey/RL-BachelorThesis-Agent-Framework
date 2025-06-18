"""
Neural network architectures for RL agents.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Any
import logging

from ...config.loaders import NetworkConfig, NetworkLayer

logger = logging.getLogger(__name__)


class QNetwork(nn.Module):
    """
    Deep Q-Network for DQN agent.
    Configurable architecture based on NetworkConfig.
    """
    
    def __init__(self, input_dim: int, output_dim: int, config: NetworkConfig):
        """
        Initialize the Q-network.
        
        Args:
            input_dim: Input feature dimension
            output_dim: Output action dimension
            config: Network configuration
        """
        super(QNetwork, self).__init__()
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.config = config
        
        # Build network layers
        self.layers = nn.ModuleList()
        current_dim = input_dim
        
        for layer_config in config.layers:
            layer = self._create_layer(layer_config, current_dim)
            if layer is not None:
                self.layers.append(layer)
                if hasattr(layer, 'out_features'):
                    current_dim = layer.out_features
        
        # Output layer
        self.output_layer = nn.Linear(current_dim, output_dim)
        
        # Initialize weights
        self._initialize_weights()
        
        logger.info(f"Q-Network created: {input_dim} -> {output_dim}, "
                   f"{sum(p.numel() for p in self.parameters())} parameters")
    
    def _create_layer(self, layer_config: NetworkLayer, input_dim: int) -> nn.Module:
        """
        Create a layer based on configuration.
        
        Args:
            layer_config: Layer configuration
            input_dim: Input dimension for the layer
            
        Returns:
            PyTorch layer module
        """
        layer_type = layer_config.type.lower()
        
        if layer_type == 'linear':
            if layer_config.units is None:
                raise ValueError("Linear layer requires 'units' parameter")
            return nn.Linear(input_dim, layer_config.units)
        
        elif layer_type == 'relu':
            return nn.ReLU()
        
        elif layer_type == 'tanh':
            return nn.Tanh()
        
        elif layer_type == 'sigmoid':
            return nn.Sigmoid()
        
        elif layer_type == 'leakyrelu':
            return nn.LeakyReLU()
        
        elif layer_type == 'dropout':
            dropout_rate = layer_config.dropout_rate or 0.5
            return nn.Dropout(dropout_rate)
        
        elif layer_type == 'batchnorm':
            return nn.BatchNorm1d(input_dim)
        
        else:
            raise ValueError(f"Unsupported layer type: {layer_type}")
    
    def _initialize_weights(self):
        """Initialize network weights using Xavier initialization."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.
        
        Args:
            x: Input tensor (batch_size, input_dim)
            
        Returns:
            Q-values tensor (batch_size, output_dim)
        """
        # Pass through all layers
        for layer in self.layers:
            x = layer(x)
        
        # Output layer
        q_values = self.output_layer(x)
        
        # Apply output activation if specified
        if self.config.output_activation:
            activation = self.config.output_activation.lower()
            if activation == 'tanh':
                q_values = torch.tanh(q_values)
            elif activation == 'sigmoid':
                q_values = torch.sigmoid(q_values)
            elif activation == 'softmax':
                q_values = F.softmax(q_values, dim=-1)
        
        return q_values


class DuelingQNetwork(nn.Module):
    """
    Dueling Deep Q-Network with separate value and advantage streams.
    """
    
    def __init__(self, input_dim: int, output_dim: int, config: NetworkConfig):
        """
        Initialize the Dueling Q-network.
        
        Args:
            input_dim: Input feature dimension
            output_dim: Output action dimension
            config: Network configuration
        """
        super(DuelingQNetwork, self).__init__()
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.config = config
        
        # Shared feature layers
        self.feature_layers = nn.ModuleList()
        current_dim = input_dim
        
        # Build shared features (use half the specified layers)
        shared_layers = config.layers[:len(config.layers)//2] if config.layers else []
        for layer_config in shared_layers:
            layer = self._create_layer(layer_config, current_dim)
            if layer is not None:
                self.feature_layers.append(layer)
                if hasattr(layer, 'out_features'):
                    current_dim = layer.out_features
        
        # Value stream
        self.value_stream = nn.ModuleList()
        value_dim = current_dim
        
        # Build value stream (use remaining layers)
        value_layers = config.layers[len(config.layers)//2:] if config.layers else []
        for layer_config in value_layers:
            layer = self._create_layer(layer_config, value_dim)
            if layer is not None:
                self.value_stream.append(layer)
                if hasattr(layer, 'out_features'):
                    value_dim = layer.out_features
        
        self.value_head = nn.Linear(value_dim, 1)
        
        # Advantage stream
        self.advantage_stream = nn.ModuleList()
        advantage_dim = current_dim
        
        # Build advantage stream (same architecture as value stream)
        for layer_config in value_layers:
            layer = self._create_layer(layer_config, advantage_dim)
            if layer is not None:
                self.advantage_stream.append(layer)
                if hasattr(layer, 'out_features'):
                    advantage_dim = layer.out_features
        
        self.advantage_head = nn.Linear(advantage_dim, output_dim)
        
        # Initialize weights
        self._initialize_weights()
        
        logger.info(f"Dueling Q-Network created: {input_dim} -> {output_dim}, "
                   f"{sum(p.numel() for p in self.parameters())} parameters")
    
    def _create_layer(self, layer_config: NetworkLayer, input_dim: int) -> nn.Module:
        """Create a layer based on configuration (same as QNetwork)."""
        layer_type = layer_config.type.lower()
        
        if layer_type == 'linear':
            if layer_config.units is None:
                raise ValueError("Linear layer requires 'units' parameter")
            return nn.Linear(input_dim, layer_config.units)
        
        elif layer_type == 'relu':
            return nn.ReLU()
        
        elif layer_type == 'tanh':
            return nn.Tanh()
        
        elif layer_type == 'sigmoid':
            return nn.Sigmoid()
        
        elif layer_type == 'leakyrelu':
            return nn.LeakyReLU()
        
        elif layer_type == 'dropout':
            dropout_rate = layer_config.dropout_rate or 0.5
            return nn.Dropout(dropout_rate)
        
        elif layer_type == 'batchnorm':
            return nn.BatchNorm1d(input_dim)
        
        else:
            raise ValueError(f"Unsupported layer type: {layer_type}")
    
    def _initialize_weights(self):
        """Initialize network weights using Xavier initialization."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the dueling network.
        
        Args:
            x: Input tensor (batch_size, input_dim)
            
        Returns:
            Q-values tensor (batch_size, output_dim)
        """
        # Shared features
        features = x
        for layer in self.feature_layers:
            features = layer(features)
        
        # Value stream
        value = features
        for layer in self.value_stream:
            value = layer(value)
        value = self.value_head(value)
        
        # Advantage stream
        advantage = features
        for layer in self.advantage_stream:
            advantage = layer(advantage)
        advantage = self.advantage_head(advantage)
        
        # Combine value and advantage
        # Q(s,a) = V(s) + (A(s,a) - mean(A(s,a)))
        q_values = value + (advantage - advantage.mean(dim=-1, keepdim=True))
        
        return q_values


def create_q_network(input_dim: int, output_dim: int, config: NetworkConfig, 
                    dueling: bool = False) -> nn.Module:
    """
    Factory function to create Q-network based on configuration.
    
    Args:
        input_dim: Input feature dimension
        output_dim: Output action dimension
        config: Network configuration
        dueling: Whether to use dueling architecture
        
    Returns:
        Q-network module
    """
    if dueling:
        return DuelingQNetwork(input_dim, output_dim, config)
    else:
        return QNetwork(input_dim, output_dim, config)


def get_network_info(network: nn.Module) -> Dict[str, Any]:
    """
    Get information about a neural network.
    
    Args:
        network: PyTorch network module
        
    Returns:
        Dictionary with network information
    """
    total_params = sum(p.numel() for p in network.parameters())
    trainable_params = sum(p.numel() for p in network.parameters() if p.requires_grad)
    
    info = {
        'total_parameters': total_params,
        'trainable_parameters': trainable_params,
        'model_size_mb': total_params * 4 / 1024 / 1024,  # Assuming float32
        'architecture': str(network)
    }
    
    return info
