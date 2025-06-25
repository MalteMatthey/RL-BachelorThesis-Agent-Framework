"""
Factory functions for creating RL environments and models.
Centralizes object creation logic and makes it reusable across the project.
"""
from pathlib import Path
from typing import Dict, Any, Optional
import torch
import logging

from stable_baselines3 import DQN, PPO, A2C, SAC, TD3
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor

from src.data.data_source import DataSource
from src.environment.battery import Battery
from src.environment.battery_control_env import BatteryControlEnv

logger = logging.getLogger(__name__)

# Algorithm mapping for Stable-Baselines3
ALGO_MAP = {
    'DQN': DQN,
    'PPO': PPO,
    'A2C': A2C,
    'SAC': SAC,
    'TD3': TD3
}

# Activation function mapping
ACTIVATION_MAP = {
    "relu": torch.nn.ReLU,
    "tanh": torch.nn.Tanh,
    "sigmoid": torch.nn.Sigmoid,
    "leaky_relu": torch.nn.LeakyReLU,
    "elu": torch.nn.ELU,
    "selu": torch.nn.SELU,
    "gelu": torch.nn.GELU,
}


def create_environment(
    data_source: DataSource, 
    household_config: Dict[str, Any], 
    env_config: Dict[str, Any], 
    log_dir: Path
):
    """
    Creates, validates, and wraps the RL environment.
    
    Args:
        data_source: The data source for the environment
        household_config: Configuration for the household setup
        env_config: Environment-specific configuration
        log_dir: Directory for logging environment data
        
    Returns:
        Wrapped and validated environment ready for training, or None if the dataset is empty
    """
    # Create battery instance
    battery = Battery(
        config=household_config['battery_configuration'],
        initial_soc_percent=50.0
    )
    
    # Create base environment
    base_env = BatteryControlEnv(
        data_source=data_source,
        battery=battery,
        config=env_config
    )
    
    # Check if this environment should be skipped (empty dataset)
    if base_env.should_skip_validation():
        logger.warning("Environment has empty dataset (0 data points). Skipping environment creation for validation.")
        return None
    
    # Wrap with Monitor for SB3 compatibility and basic logging
    env: Monitor = Monitor(base_env, str(log_dir))
    
    # Validate the environment
    try:
        check_env(env, warn=True)
        logger.info("Environment validation passed!")
    except Exception as e:
        logger.warning(f"Environment validation warning: {e}")
        
    return env


def create_model(env, model_params: Dict[str, Any], checkpoint_path: Optional[Path] = None):
    """
    Initializes a Stable-Baselines3 RL model from configuration.
    
    Args:
        env: The environment to train on
        model_params: Configuration parameters for the model
        checkpoint_path: Optional path to a checkpoint file to load from
        
    Returns:
        Initialized RL model ready for training
        
    Raises:
        ValueError: If unknown algorithm or activation function is specified
    """
    algo_name = model_params['algorithm']['name'].upper()
    if algo_name not in ALGO_MAP:
        raise ValueError(f"Unknown algorithm: {algo_name}. Available: {list(ALGO_MAP.keys())}")
    
    AlgorithmClass = ALGO_MAP[algo_name]
    # If checkpoint_path is provided, load from checkpoint
    if checkpoint_path:
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")
        logger.info(f"Loading {algo_name} model from checkpoint: {checkpoint_path}")
        
        # Load model with replay buffer if available
        # The load method can automatically load replay buffer if it exists in the checkpoint
        model = AlgorithmClass.load(str(checkpoint_path), env=env)  # type: ignore
        
        # Load replay buffer separately if it exists
        # Checkpoint callback saves replay buffer as separate files
        checkpoint_dir = checkpoint_path.parent
        replay_buffer_path = checkpoint_dir / f"{checkpoint_path.stem}_replay_buffer.pkl"
        
        if replay_buffer_path.exists() and hasattr(model, 'replay_buffer') and model.replay_buffer is not None:
            try:
                model.load_replay_buffer(str(replay_buffer_path))
                logger.info(f"🔄 Successfully loaded replay buffer from: {replay_buffer_path.name}")
                logger.info(f"Replay buffer size: {len(model.replay_buffer)} experiences")
            except Exception as e:
                logger.warning(f"Failed to load replay buffer: {e}")
                logger.warning("Continuing with empty replay buffer")
        elif hasattr(model, 'replay_buffer'):
            logger.info("No replay buffer file found, starting with empty buffer")
        
        # Extract step count from checkpoint filename and set it on the model
        # Filename format: model_checkpoint_XXXXX_steps.zip
        try:
            filename = checkpoint_path.stem  # Remove .zip extension
            parts = filename.split("_")
            for i, part in enumerate(parts):
                if part.isdigit() and i + 1 < len(parts) and parts[i + 1] == "steps":
                    checkpoint_steps = int(part)
                    model.num_timesteps = checkpoint_steps
                    logger.info(f"🔄 Set model timestep counter to {checkpoint_steps:,} steps from checkpoint")
                    break
            else:
                logger.warning("Could not extract step count from checkpoint filename")
        except Exception as e:
            logger.warning(f"Error extracting step count from checkpoint: {e}")
        
        logger.info("Successfully loaded model from checkpoint")
        return model

    # Handle activation function strings
    policy_kwargs = model_params.get("policy_kwargs", {}).copy()
    if "activation_fn" in policy_kwargs and isinstance(policy_kwargs["activation_fn"], str):
        act_str = policy_kwargs["activation_fn"].lower()
        if act_str in ACTIVATION_MAP:
            policy_kwargs["activation_fn"] = ACTIVATION_MAP[act_str]
        else:
            raise ValueError(f"Unknown activation function string: {act_str}. Available: {list(ACTIVATION_MAP.keys())}")

    # Create and return the model
    model = AlgorithmClass(
        env=env,
        policy_kwargs=policy_kwargs,
        **model_params["sb3_params"]
    )
    
    logger.info(f"Created {algo_name} model with policy architecture: {policy_kwargs.get('net_arch', 'default')}")
    return model


def create_wandb_config(model_params: Dict[str, Any], household_config: Dict[str, Any], data_source: DataSource) -> Dict[str, Any]:
    """
    Creates a comprehensive configuration dictionary for W&B logging.
    
    Args:
        model_params: Model configuration parameters
        household_config: Household setup configuration
        data_source: Data source for feature information
        
    Returns:
        Dictionary containing all relevant configuration for W&B
    """
    # Determine action space size
    action_space_config = model_params.get("environment", {}).get("action_space", {})
    action_space_type = action_space_config.get("type", "discrete")
    
    if action_space_type == "discrete":
        action_space_size = len(action_space_config.get("actions", ["charge", "idle", "discharge"]))
    else:
        action_space_size = -1  # Use -1 to indicate continuous action space
    
    return {
        # Model parameters
        **model_params["sb3_params"],
        "algorithm": model_params["algorithm"]["name"],
        "total_timesteps": model_params["training"]["total_timesteps"],
        "run_name": model_params["run_name"],
        
        # Environment parameters
        "episode_length": len(data_source),
        "battery_capacity_kwh": household_config["battery_configuration"]["battery_capacity_kwh"],
        "battery_max_power_kw": household_config["battery_configuration"]["battery_max_charge_power"],
        "data_timesteps": len(data_source),
        "observation_dim": len(data_source.get_observation_feature_names()) + 1,  # +1 for battery SOC
        "action_space_type": action_space_type,
        "action_space_size": action_space_size,
        
        # Policy architecture
        "policy_net_arch": model_params.get("policy_kwargs", {}).get("net_arch", []),
        "features": data_source.get_observation_feature_names(),
        
        # Environment configuration
        **model_params.get("environment", {}),
    }
