"""
Factory functions for creating RL environments and models.
Centralizes object creation logic and makes it reusable across the project.
"""
from pathlib import Path
from typing import Dict, Any, Optional
import torch
import logging

# --- Standard SB3 Imports ---
from stable_baselines3 import DQN, PPO, A2C, SAC, TD3
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.vec_env import VecEnv, DummyVecEnv
from stable_baselines3.common.env_util import make_vec_env

# --- Recurrent RL Imports (from sb3-contrib) ---
try:
    from sb3_contrib import RecurrentPPO
    SB3_CONTRIB_AVAILABLE = True
except ImportError:
    RecurrentPPO = None
    SB3_CONTRIB_AVAILABLE = False
    
from data.data_source import DataSource
from environment.battery import Battery
from environment.battery_control_env import BatteryControlEnv

logger = logging.getLogger(__name__)

# Algorithm mapping for Stable-Baselines3
ALGO_MAP = {
    'DQN': DQN,
    'PPO': PPO,
    'A2C': A2C,
    'SAC': SAC,
    'TD3': TD3,
    # Add RecurrentPPO to the map for convenience, though we'll select it logically
    'RecurrentPPO': RecurrentPPO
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
    log_dir: Path,
    n_envs: int = 1,
    should_validate: bool = True
) -> Optional[VecEnv]:
    """
    Creates, validates, and wraps the RL environment in a VecEnv.
    
    Args:
        ...
        n_envs (int): The number of parallel environments.
        should_validate (bool): If True, runs check_env on a sample instance.
        
    Returns:
        A Stable Baselines 3 VecEnv, or None if the dataset is empty.
    """
    if len(data_source) == 0:
        logger.warning("Environment has empty dataset (0 data points). Skipping environment creation.")
        return None
    
    def make_env():
        battery = Battery(config=household_config['battery_configuration'])
        env = BatteryControlEnv(data_source=data_source, battery=battery, config=env_config)
        return env

    if should_validate:
        logger.info("Validating a sample environment instance before vectorization...")
        sample_env = make_env()
        try:
            # Run check_env on the single, raw environment instance
            check_env(sample_env, warn=True)
            logger.info("Environment validation passed!")
        except Exception as e:
            # Making this an error is safer to catch bugs early.
            logger.error(f"Environment validation failed: {e}", exc_info=True)
            # You might want to raise the exception to stop a faulty run immediately.
            raise e
        finally:
            # Ensure the temporary environment is closed.
            sample_env.close()
    
    # Now that the base environment is validated, create the VecEnv.
    # vec_env_class = DummyVecEnv if n_envs == 1 else SubprocVecEnv
    # LEGACY: Use DummyVecEnv for single environment, SubprocVecEnv for multiple
    # NOW: Always use DummyVecEnv and run one agent per thread
    vec_env_class = DummyVecEnv
    logger.info(f"Creating {n_envs} environment(s) using {vec_env_class.__name__}...")
    
    # make_vec_env will automatically wrap each environment in a Monitor.
    env = make_vec_env(make_env, n_envs=n_envs, vec_env_cls=vec_env_class, monitor_dir=str(log_dir))
    
    return env


def create_model(env, model_params: Dict[str, Any], checkpoint_path: Optional[Path] = None):
    """
    Initializes a Stable-Baselines3 RL model from configuration,
    intelligently selecting RecurrentPPO when MlpLstmPolicy is used.
    
    Args:
        env: The environment to train on
        model_params: Configuration parameters for the model
        checkpoint_path: Optional path to a checkpoint file to load from
        
    Returns:
        Initialized RL model ready for training
        
    Raises:
        ValueError: If unknown algorithm or activation function is specified
        ImportError: If sb3_contrib is not available for RecurrentPPO
    """
    algo_name = model_params['algorithm']['name'].upper()
    
    # Get the policy string from sb3_params
    sb3_params = model_params.get("sb3_params", {}).copy()
    policy_name = sb3_params.get("policy", "MlpPolicy") # Default to MlpPolicy if not specified

    AlgorithmClass = None

    # Intelligent selection for PPO vs RecurrentPPO
    if algo_name == 'PPO':
        if policy_name == 'MlpLstmPolicy':
            if not SB3_CONTRIB_AVAILABLE:
                raise ImportError("sb3_contrib is not installed. Please install it to use MlpLstmPolicy: pip install sb3_contrib")
            AlgorithmClass = RecurrentPPO
            logger.info("MlpLstmPolicy detected for PPO. Switching to RecurrentPPO algorithm.")
        else:
            AlgorithmClass = PPO
            logger.info(f"{policy_name} detected for PPO. Using standard PPO algorithm.")
    else:
        # Standard logic for all other algorithms
        if algo_name not in ALGO_MAP:
            raise ValueError(f"Unknown algorithm: {algo_name}. Available: {list(ALGO_MAP.keys())}")
        AlgorithmClass = ALGO_MAP[algo_name]

    if AlgorithmClass is None:
        raise ValueError(f"Could not determine the algorithm class for '{algo_name}'.")
    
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
    # The policy is passed as a string directly to the algorithm
    
    # Ensure policy is not duplicated in sb3_params
    if 'policy' in sb3_params:
        del sb3_params['policy']
        
    model = AlgorithmClass(
        policy=policy_name,
        env=env,
        policy_kwargs=policy_kwargs,
        **sb3_params
    )
    
    logger.info(f"Created {AlgorithmClass.__name__} model with policy {policy_name}")
    logger.info(f"Policy network architecture: {policy_kwargs.get('net_arch', 'default')}")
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
    
    # Make a copy of sb3_params to avoid modifying the original dict
    sb3_params_log = model_params.get("sb3_params", {}).copy()
    # Add policy to wandb config for clarity, even if it's removed for model creation
    if "policy" not in sb3_params_log:
        sb3_params_log["policy"] = model_params.get("sb3_params", {}).get("policy", "MlpPolicy")

    return {
        # Model parameters
        **sb3_params_log,
        "algorithm": model_params["algorithm"]["name"],
        "total_timesteps": model_params["training"]["total_timesteps"],
        "run_name": model_params["run_name"],
        
        # Environment parameters
        "episode_duration_steps": model_params["environment"]["episode_management"]["duration_steps"],  # Actual episode duration
        "total_dataset_timesteps": len(data_source),  # Total available data timesteps in dataset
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
