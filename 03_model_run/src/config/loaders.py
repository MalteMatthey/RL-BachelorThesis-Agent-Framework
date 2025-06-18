"""
Configuration loading and validation for the RL training module.
"""

import json
from pathlib import Path
from typing import Dict, Any
from dataclasses import dataclass, field
from typing import List, Optional, Union


@dataclass
class AlgorithmParams:
    """Parameters for RL algorithms"""
    learning_rate: float = 0.001
    gamma: float = 0.99
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay: float = 0.995
    target_update_frequency: int = 100
    replay_buffer_size: int = 10000
    batch_size: int = 64
    double_dqn: bool = True
    dueling_dqn: bool = False


@dataclass
class NetworkLayer:
    """Definition of a neural network layer"""
    type: str  # "Linear", "ReLU", "Dropout", etc.
    units: Optional[int] = None
    dropout_rate: Optional[float] = None


@dataclass
class NetworkConfig:
    """Neural network architecture configuration"""
    layers: List[NetworkLayer] = field(default_factory=list)
    output_activation: Optional[str] = None


@dataclass
class ActionSpaceConfig:
    """Action space configuration"""
    type: str = "discrete"  # "discrete" or "continuous"
    actions: Optional[List[str]] = None  # For discrete
    low: Optional[List[float]] = None    # For continuous
    high: Optional[List[float]] = None   # For continuous


@dataclass
class RewardConfig:
    """Reward function configuration"""
    type: str = "cost_minimization"
    cost_penalty_multiplier: float = 1.0
    battery_degradation_cost_per_cycle: float = 0.0


@dataclass
class EpisodeConfig:
    """Episode configuration"""
    episode_length_hours: int = 168  # 1 week
    random_start: bool = True
    allow_early_termination: bool = False


@dataclass
class EnvironmentConfig:
    """Environment configuration"""
    action_space: ActionSpaceConfig = field(default_factory=ActionSpaceConfig)
    reward_config: RewardConfig = field(default_factory=RewardConfig)
    episode_config: EpisodeConfig = field(default_factory=EpisodeConfig)


@dataclass
class EarlyStoppingConfig:
    """Early stopping configuration"""
    enabled: bool = True
    patience: int = 50
    min_delta: float = 0.01


@dataclass
class TrainingConfig:
    """Training configuration"""
    num_episodes: int = 1000
    max_steps_per_episode: int = 672  # 168 hours * 4 (15min intervals)
    log_frequency_episodes: int = 10
    save_frequency_episodes: int = 50
    validation_frequency_episodes: int = 100
    early_stopping: EarlyStoppingConfig = field(default_factory=EarlyStoppingConfig)


@dataclass
class EvaluationConfig:
    """Evaluation configuration"""
    num_episodes: int = 10
    deterministic: bool = True
    render: bool = False


@dataclass
class ModelParams:
    """Complete model parameters configuration"""
    run_name: str = "DQN_battery_control"
    algorithm_name: str = "DQN"
    algorithm_params: AlgorithmParams = field(default_factory=AlgorithmParams)
    network: NetworkConfig = field(default_factory=NetworkConfig)
    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)


@dataclass
class BatteryConfig:
    """Battery configuration from household_config.json"""
    capacity_kwh: float
    efficiency: float = 0.95
    max_charge_power: float = 1.0
    max_discharge_power: float = 1.0
    initial_soc_percent: float = 50.0


@dataclass
class HouseholdConfig:
    """Household configuration"""
    household_info: Dict[str, Any] = field(default_factory=dict)
    pv_configuration: Dict[str, Any] = field(default_factory=dict)
    battery_configuration: BatteryConfig = field(default_factory=lambda: BatteryConfig(capacity_kwh=10.0))
    location_info: Dict[str, Any] = field(default_factory=dict)


def load_model_params(config_path: Union[str, Path]) -> ModelParams:
    """
    Load and validate model parameters from JSON file.
    
    Args:
        config_path: Path to model_params.json
        
    Returns:
        ModelParams object with validated configuration
        
    Raises:
        FileNotFoundError: If config file doesn't exist
        ValueError: If configuration is invalid
    """
    config_path = Path(config_path)
    
    if not config_path.exists():
        raise FileNotFoundError(f"Model parameters file not found: {config_path}")
    
    try:
        with open(config_path, 'r') as f:
            config_dict = json.load(f)
        
        # Extract and validate algorithm parameters
        algorithm_info = config_dict.get('algorithm', {})
        algorithm_name = algorithm_info.get('name', 'DQN')
        algorithm_params = AlgorithmParams(**algorithm_info.get('params', {}))
          # Extract and validate network configuration
        network_dict = config_dict.get('network', {})
        layers = []
        for layer_dict in network_dict.get('layers', []):
            # Filter out comment fields from layer config
            clean_layer_dict = {k: v for k, v in layer_dict.items() if not k.startswith('_')}
            layers.append(NetworkLayer(**clean_layer_dict))
        
        network = NetworkConfig(
            layers=layers,
            output_activation=network_dict.get('output_activation')
        )
          # Extract and validate environment configuration
        env_dict = config_dict.get('environment', {})
        
        # Filter out comment fields before creating configs
        action_space_dict = {k: v for k, v in env_dict.get('action_space', {}).items() 
                            if not k.startswith('_')}
        reward_config_dict = {k: v for k, v in env_dict.get('reward_config', {}).items() 
                             if not k.startswith('_')}
        episode_config_dict = {k: v for k, v in env_dict.get('episode_config', {}).items() 
                              if not k.startswith('_')}
        
        action_space = ActionSpaceConfig(**action_space_dict)
        reward_config = RewardConfig(**reward_config_dict)
        episode_config = EpisodeConfig(**episode_config_dict)
        environment = EnvironmentConfig(
            action_space=action_space,
            reward_config=reward_config,
            episode_config=episode_config
        )
          # Extract and validate training configuration
        training_dict = config_dict.get('training', {})
        early_stopping_dict = {k: v for k, v in training_dict.get('early_stopping', {}).items() 
                               if not k.startswith('_')}
        early_stopping = EarlyStoppingConfig(**early_stopping_dict)
        
        # Filter out comment fields and early_stopping (handled separately)
        training_config_dict = {k: v for k, v in training_dict.items() 
                               if k != 'early_stopping' and not k.startswith('_')}
        training = TrainingConfig(
            **training_config_dict,
            early_stopping=early_stopping
        )
        
        # Extract and validate evaluation configuration
        evaluation = EvaluationConfig(**config_dict.get('evaluation', {}))
        
        return ModelParams(
            run_name=config_dict.get('run_name', 'DQN_battery_control'),
            algorithm_name=algorithm_name,
            algorithm_params=algorithm_params,
            network=network,
            environment=environment,
            training=training,
            evaluation=evaluation
        )
        
    except Exception as e:
        raise ValueError(f"Error loading model parameters from {config_path}: {e}")


def load_household_config(config_path: Union[str, Path]) -> HouseholdConfig:
    """
    Load and validate household configuration from JSON file.
    
    Args:
        config_path: Path to household_config.json
        
    Returns:
        HouseholdConfig object with validated configuration
        
    Raises:
        FileNotFoundError: If config file doesn't exist
        ValueError: If configuration is invalid
    """
    config_path = Path(config_path)
    
    if not config_path.exists():
        raise FileNotFoundError(f"Household config file not found: {config_path}")
    
    try:
        with open(config_path, 'r') as f:
            config_dict = json.load(f)
        
        # Extract battery configuration
        battery_dict = config_dict.get('battery_configuration', {})
        battery_config = BatteryConfig(
            capacity_kwh=battery_dict.get('battery_capacity_kwh', 10.0),
            efficiency=battery_dict.get('battery_efficiency', 0.95),
            max_charge_power=battery_dict.get('battery_max_charge_power', 1.0),
            max_discharge_power=battery_dict.get('battery_max_discharge_power', 1.0),
            initial_soc_percent=battery_dict.get('initial_soc_percent', 50.0)
        )
        
        return HouseholdConfig(
            household_info=config_dict.get('household_info', {}),
            pv_configuration=config_dict.get('pv_configuration', {}),
            battery_configuration=battery_config,
            location_info=config_dict.get('location_info', {})
        )
        
    except Exception as e:
        raise ValueError(f"Error loading household config from {config_path}: {e}")


def validate_configs(model_params: ModelParams, household_config: HouseholdConfig) -> None:
    """
    Validate that model and household configurations are compatible.
    
    Args:
        model_params: Model parameters configuration
        household_config: Household configuration
        
    Raises:
        ValueError: If configurations are incompatible
    """
    # Validate algorithm is supported
    supported_algorithms = ['DQN']
    if model_params.algorithm_name not in supported_algorithms:
        raise ValueError(f"Unsupported algorithm: {model_params.algorithm_name}. "
                        f"Supported: {supported_algorithms}")
    
    # Validate action space
    if model_params.environment.action_space.type == "discrete":
        if not model_params.environment.action_space.actions:
            raise ValueError("Discrete action space requires 'actions' list")
    elif model_params.environment.action_space.type == "continuous":
        if not (model_params.environment.action_space.low and 
                model_params.environment.action_space.high):
            raise ValueError("Continuous action space requires 'low' and 'high' bounds")
    
    # Validate battery configuration
    if household_config.battery_configuration.capacity_kwh <= 0:
        raise ValueError("Battery capacity must be positive")
    
    if household_config.battery_configuration.max_charge_power <= 0:
        raise ValueError("Battery max charge power must be positive")
    
    if household_config.battery_configuration.max_discharge_power <= 0:
        raise ValueError("Battery max discharge power must be positive")
