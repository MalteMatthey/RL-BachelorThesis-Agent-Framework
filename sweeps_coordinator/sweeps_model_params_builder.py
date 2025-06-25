import yaml
import json
import logging
from typing import Dict, Any, Optional

# Configure basic logging for clear output
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Define algorithm categories for easier validation
CONTINUOUS_ONLY_ALGS = ['SAC', 'TD3']
DISCRETE_ONLY_ALGS = ['DQN']
ACTOR_CRITIC_ALGS = ['PPO', 'SAC', 'TD3']
OFF_POLICY_ALGS = ['DQN', 'SAC', 'TD3']

def validate_hparams(hparams: Dict[str, Any]) -> bool:
    """
    Validates a set of hyperparameters for semantic consistency.
    """
    is_valid = True
    algo = hparams.get('algorithm')
    action_strategy = hparams.get('action_strategy')

    if not algo or not action_strategy:
        logger.error("Validation Error: 'algorithm' or 'action_strategy' not found in hyperparameters.")
        return False

    is_continuous_action = (action_strategy == "continuous")
    if algo in DISCRETE_ONLY_ALGS and is_continuous_action:
        logger.error(f"Validation Error: Algorithm '{algo}' supports only discrete actions, but 'continuous' action_strategy was selected.")
        is_valid = False

    if algo in CONTINUOUS_ONLY_ALGS and not is_continuous_action:
        logger.error(f"Validation Error: Algorithm '{algo}' is designed for continuous actions, but a discrete action_strategy was selected.")
        is_valid = False

    if not is_valid:
        logger.error("Invalid hyperparameter combination detected for trial.")

    return is_valid


def build_model_params(sweep_config: Dict[str, Any], hparams: Dict[str, Any], run_name: str, validation_sets: Optional[list] = None) -> Dict[str, Any]:
    """
    Builds the nested JSON configuration for the training script from the
    flat sweep config and hyperparameters.
    """
    algo = hparams['algorithm']
    algo_prefix = algo.lower() # Create a prefix like "dqn", "ppo", etc.

    # --- 1. Dynamically build the network architecture ---
    # Get the algorithm-specific network parameters
    net_arch_layers = hparams[f"{algo_prefix}_net_arch_layers"]
    net_arch_size = hparams[f"{algo_prefix}_net_arch_size"]
    base_net_arch = [net_arch_size] * net_arch_layers

    # Handle shared vs. separate networks for actor-critic algorithms
    if algo in ACTOR_CRITIC_ALGS:
        if hparams.get('use_shared_network', True): # Default to shared
            final_net_arch = base_net_arch
        else:
            final_net_arch = dict(pi=base_net_arch, vf=base_net_arch)
    else: # For DQN, it's always a simple list structure
        final_net_arch = base_net_arch


    # --- 2. Build `sb3_params` dictionary based on the selected algorithm ---
    sb3_params = {
        "_comment": f"Parameters passed directly to the SB3 {algo} constructor",
        "policy": sweep_config['policy_name'],
        # Select the correct learning rate for the chosen algorithm
        "learning_rate": hparams[f"{algo_prefix}_learning_rate"],
        "gamma": hparams['gamma'],
        "max_grad_norm": hparams['max_grad_norm'],
        "verbose": sweep_config['training_params']['verbose'],
    }

    # Add shared off-policy parameters
    if algo in OFF_POLICY_ALGS:
        sb3_params.update({
            "buffer_size": hparams['off_policy_buffer_size'],
            "learning_starts": hparams['learning_starts'],
            "batch_size": hparams['off_policy_batch_size'],
            "train_freq": hparams['off_policy_train_freq'],
            "gradient_steps": hparams['off_policy_gradient_steps'],
        })
        # Tau is only used by SAC and TD3, not DQN
        if algo in ['SAC', 'TD3']:
            sb3_params['tau'] = hparams['off_policy_tau']

    # Add algorithm-specific parameters
    if algo == 'DQN':
        sb3_params.update({
            "target_update_interval": hparams['dqn_target_update_interval'],
            "exploration_fraction": hparams['dqn_exploration_fraction'],
            "exploration_initial_eps": 1.0, # This is a fixed value from the YAML
            "exploration_final_eps": hparams['dqn_exploration_final_eps']
        })
    elif algo == 'PPO':
        sb3_params.update({
            "n_steps": hparams['ppo_n_steps'],
            "batch_size": hparams['ppo_batch_size'],
            "n_epochs": hparams['ppo_n_epochs'],
            "clip_range": hparams['ppo_clip_range'],
            "gae_lambda": hparams['ppo_gae_lambda'],
            "ent_coef": hparams['ppo_ent_coef'],
            "vf_coef": hparams['ppo_vf_coef'],
            "use_sde": hparams.get('use_sde', False),
        })
    elif algo == 'SAC':
        sb3_params.update({
            "use_sde": hparams.get('use_sde', False),
            "ent_coef": hparams['sac_ent_coef'],
        })
    elif algo == 'TD3':
         sb3_params.update({
            "use_sde": hparams.get('use_sde', False),
            "policy_delay": hparams['td3_policy_delay'],
            "target_policy_noise": hparams['td3_target_policy_noise'],
            "target_noise_clip": hparams['td3_target_noise_clip'],
        })

    # --- 3. Build the final configuration dictionary ---
    model_params = {
        "run_name": run_name,
        "_comment": f"Generated configuration for {algo} training run.",
        "data_folder_name": sweep_config['data_folder_name'],
        
        # Matched the structure of your target JSON
        "standardize_features": hparams.get('standardize_features', True),

        "split": {
            "_comment": "Data splitting. Validation sets are managed by the k-fold sweep coordinator.",
            "validation_sets": validation_sets if validation_sets is not None else [],
            "test_sets": sweep_config.get('test_sets', [])
        },

        "algorithm": {
            "name": algo,
            "_comment": "The RL algorithm to use from Stable-Baselines3"
        },
        
        "sb3_params": sb3_params,

        "policy_kwargs": {
            "_comment": "Network architecture for the policy.",
            # Use the dynamically constructed network architecture
            "net_arch": final_net_arch,
            "activation_fn": hparams['activation_fn']
        },

        "training": {
            "_comment": "Parameters for the model's .learn() method",
            "total_timesteps": sweep_config['training_params']['total_timesteps'],
            "save_freq": sweep_config['training_params']['save_freq'],
            "eval_freq": sweep_config['training_params']['eval_freq'],
            "n_eval_episodes": sweep_config['training_params']['n_eval_episodes'],
            "early_stopping_patience": sweep_config['training_params']['early_stopping']['patience'],
            "early_stopping_min_evals": sweep_config['training_params']['early_stopping']['min_evals'],
        },

        "environment": {
            "_comment": "Environment configuration",
            "action_space": {
                "type": "continuous" if hparams['action_strategy'] == "continuous" else "discrete",
                "actions": hparams['action_strategy']
            },
            "episode_management": sweep_config['environment_params']['episode_management']
        }
    }
    
    # Clean up action space representation
    if model_params["environment"]["action_space"]["type"] == "continuous":
        del model_params["environment"]["action_space"]["actions"]

    return model_params

# Example usage (for testing purposes)
if __name__ == '__main__':
    # Load the sweep configuration from the YAML file
    with open('sweep.yaml', 'r') as f:
        # Note: Using SafeLoader is best practice
        full_sweep_config = yaml.safe_load(f)

    # Simulate a set of hyperparameters that a sweep agent might provide for a DQN run
    simulated_hparams_dqn = {
        'algorithm': 'DQN',
        'action_strategy': ["idle", "charge_surplus", "discharge_to_load"],
        'activation_fn': 'leaky_relu',
        'gamma': 0.99,
        'max_grad_norm': 10,
        'dqn_learning_rate': 0.0005,
        'dqn_net_arch_layers': 3,
        'dqn_net_arch_size': 128,
        'dqn_target_update_interval': 1000,
        'dqn_exploration_fraction': 0.3,
        'dqn_exploration_final_eps': 0.05,
        'off_policy_buffer_size': 100000,
        'off_policy_batch_size': 64,
        'learning_starts': 1000,
        'off_policy_train_freq': 4,
        'off_policy_gradient_steps': 1,
        'standardize_features': True
        # ... other params would be here
    }

    # Simulate validation sets from a k-fold split
    simulated_validation_sets = [
      {"start": "2023-07-01T00:00:00Z", "end": "2023-07-31T23:59:59Z"},
      {"start": "2023-09-01T00:00:00Z", "end": "2023-09-30T23:59:59Z"}
    ]
    
    # Build the final parameters
    final_params = build_model_params(full_sweep_config, simulated_hparams_dqn, "ExampleDQNRun", simulated_validation_sets)

    # Print the resulting JSON to verify its structure
    print(json.dumps(final_params, indent=2))