"""
Configuration loading and validation utilities.
"""
import json
from pathlib import Path
from typing import Dict, Any
import logging

logger = logging.getLogger(__name__)

def load_model_params(path: Path) -> Dict[str, Any]:
    """
    Load and validate model parameters from JSON file.
    
    Args:
        path: Path to the model_params.json file
        
    Returns:
        Dictionary containing model parameters
        
    Raises:
        FileNotFoundError: If the file doesn't exist
        json.JSONDecodeError: If the file is not valid JSON
        ValueError: If required parameters are missing
    """
    if not path.exists():
        raise FileNotFoundError(f"Model parameters file not found: {path}")
    
    try:
        with open(path, 'r') as f:
            params = json.load(f)
    except json.JSONDecodeError as e:
        raise json.JSONDecodeError(f"Invalid JSON in model parameters file: {e.msg}", e.doc, e.pos)
    
    # Remove comment fields from sb3_params to avoid conflicts
    if 'sb3_params' in params:
        params['sb3_params'] = {k: v for k, v in params['sb3_params'].items() if not k.startswith('_')}
    
    # Remove comment fields from policy_kwargs
    if 'policy_kwargs' in params:
        params['policy_kwargs'] = {k: v for k, v in params['policy_kwargs'].items() if not k.startswith('_')}
    
    # Validate required parameters
    required_keys = ['algorithm', 'sb3_params', 'training', 'environment']
    for key in required_keys:
        if key not in params:
            raise ValueError(f"Missing required parameter: {key}")
    
    # Validate algorithm configuration
    if 'name' not in params['algorithm']:
        raise ValueError("Algorithm name is required")
    
    # Validate environment configuration
    env_config = params['environment']
    if 'action_space' not in env_config:
        raise ValueError("Environment action_space configuration is required")
    
    logger.info(f"Loaded model parameters for algorithm: {params['algorithm']['name']}")
    return params


def load_household_config(path: Path) -> Dict[str, Any]:
    """
    Load and validate household configuration from JSON file.
    
    Args:
        path: Path to the household_config.json file
        
    Returns:
        Dictionary containing household configuration
        
    Raises:
        FileNotFoundError: If the file doesn't exist
        json.JSONDecodeError: If the file is not valid JSON
        ValueError: If required parameters are missing
    """
    if not path.exists():
        raise FileNotFoundError(f"Household configuration file not found: {path}")
    
    try:
        with open(path, 'r') as f:
            config = json.load(f)
    except json.JSONDecodeError as e:
        raise json.JSONDecodeError(f"Invalid JSON in household configuration file: {e.msg}", e.doc, e.pos)
    
    # Validate required battery configuration
    if 'battery_configuration' not in config:
        raise ValueError("Battery configuration is required")
    
    battery_config = config['battery_configuration']
    required_battery_keys = [
        'battery_capacity_kwh', 
        'battery_efficiency', 
        'battery_max_charge_power', 
        'battery_max_discharge_power'
    ]
    
    for key in required_battery_keys:
        if key not in battery_config:
            raise ValueError(f"Missing required battery parameter: {key}")
    
    logger.info(f"Loaded household configuration with battery capacity: {battery_config['battery_capacity_kwh']} kWh")
    return config


def validate_config_compatibility(model_params: Dict[str, Any], household_config: Dict[str, Any]) -> None:
    """
    Validate that model parameters and household configuration are compatible.
    
    Args:
        model_params: Model parameters dictionary
        household_config: Household configuration dictionary
        
    Raises:
        ValueError: If configurations are incompatible
    """
    # Validate action space compatibility with battery configuration
    action_space = model_params['environment']['action_space']
    battery_config = household_config['battery_configuration']
    
    if action_space['type'] == 'discrete':
        # For discrete action space, validate actions if specified
        if 'actions' in action_space:
            # Validate each action is a recognized format
            valid_action_patterns = [
                'idle',  # Idle action
                'charge_surplus', 'discharge_to_load',  # Smart actions
            ]
            
            for action in action_space['actions']:
                # Check idle and smart actions
                if action in valid_action_patterns:
                    continue
                    
                # Check granular actions (charge_X/8, discharge_X/8)
                if (action.startswith('charge_') and action.endswith('/8') and 
                    action.replace('charge_', '').replace('/8', '').isdigit()):
                    continue
                    
                if (action.startswith('discharge_') and action.endswith('/8') and 
                    action.replace('discharge_', '').replace('/8', '').isdigit()):
                    continue
                    
                logger.warning(f"Unrecognized action format: {action}")
    
    elif action_space['type'] == 'continuous':
        # For continuous action space, validate idle threshold if specified
        idle_threshold = action_space.get('idle_threshold', 0.05)
        if not (0 <= idle_threshold <= 1.0):
            raise ValueError(f"Idle threshold must be between 0 and 1, got: {idle_threshold}")
    
    else:
        raise ValueError(f"Unsupported action space type: {action_space['type']}. Supported: 'discrete', 'continuous'")
    
    # Validate battery power limits
    if battery_config['battery_max_charge_power'] <= 0:
        raise ValueError("Battery max charge power must be positive")
    
    if battery_config['battery_max_discharge_power'] <= 0:
        raise ValueError("Battery max discharge power must be positive")
    
    if battery_config['battery_capacity_kwh'] <= 0:
        raise ValueError("Battery capacity must be positive")
    
    if not (0 < battery_config['battery_efficiency'] <= 1):
        raise ValueError("Battery efficiency must be between 0 and 1")
    
    # Validate algorithm compatibility with action space
    algorithm = model_params['algorithm']['name'].upper()
    if action_space['type'] == 'continuous' and algorithm == 'DQN':
        raise ValueError("DQN does not support continuous action spaces. Use PPO or A2C instead.")
    
    logger.info("Configuration compatibility validation passed")
