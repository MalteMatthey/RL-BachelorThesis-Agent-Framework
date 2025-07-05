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
    Validates a set of hyperparameters for semantic and logical consistency.
    Catches common errors before the training run is launched.
    """
    is_valid = True
    algo = hparams.get('algorithm')
    policy = hparams.get('policy_name')
    action_strategy = hparams.get('action_strategy')
    use_sde = hparams.get('use_sde', False)

    if not all([algo, policy, action_strategy]):
        logger.error("Validation Error: 'algorithm', 'policy_name', or 'action_strategy' not found in hyperparameters.")
        return False

    # --- Action Space Validation ---
    is_continuous_action = (action_strategy == "continuous")
    if algo in DISCRETE_ONLY_ALGS and is_continuous_action:
        logger.error(f"Validation Error: Algorithm '{algo}' supports only discrete actions, but 'continuous' action_strategy was selected.")
        is_valid = False

    if algo in CONTINUOUS_ONLY_ALGS and not is_continuous_action:
        logger.error(f"Validation Error: Algorithm '{algo}' is designed for continuous actions, but a discrete action_strategy was selected.")
        is_valid = False
        
    if use_sde and not is_continuous_action:
        logger.error(f"Validation Error: 'use_sde' can only be enabled for continuous action spaces.")
        is_valid = False

    # --- Policy and Algorithm Compatibility Validation ---
    if policy == 'MlpLstmPolicy':
        if algo in DISCRETE_ONLY_ALGS:
            logger.error(f"Validation Error: Algorithm '{algo}' is not compatible with 'MlpLstmPolicy'. Use PPO, SAC, or TD3.")
            is_valid = False
        
        if hparams.get('enable_critic_lstm') and algo in DISCRETE_ONLY_ALGS:
            logger.error(f"Validation Error: 'enable_critic_lstm' is not applicable to non-actor-critic algorithm '{algo}'.")
            is_valid = False

    if not is_valid:
        logger.error("Invalid hyperparameter combination detected for trial. Skipping run.")

    return is_valid


def build_model_params(hparams: Dict[str, Any], run_name: str, validation_sets: Optional[list] = None) -> Dict[str, Any]:
    """
    Builds the nested JSON configuration for the training script from the
    flat sweep config and hyperparameters.
    """
    algo = hparams['algorithm']
    policy_name = hparams['policy_name']
    algo_prefix = algo.lower() # Create a prefix like "dqn", "ppo", etc.

    # --- 1. Build the `policy_kwargs` dictionary ---
    policy_kwargs = {
        "_comment": f"Network architecture and activation function for the {policy_name} policy.",
        "activation_fn": hparams['activation_fn']
    }
    
    # --- 1a. Dynamically build the core network architecture ---
    net_arch_layers = hparams[f"{algo_prefix}_net_arch_layers"]
    net_arch_size = hparams[f"{algo_prefix}_net_arch_size"]
    base_net_arch = [net_arch_size] * net_arch_layers

    # Handle shared vs. separate networks for actor-critic algorithms
    if algo in ACTOR_CRITIC_ALGS:
        if algo in ['SAC', 'TD3']: # SAC/TD3 require a dict with 'pi' and 'qf' keys
            final_net_arch = dict(pi=base_net_arch, qf=base_net_arch)
        elif hparams.get('use_shared_network', True): # PPO can use shared or separate
            final_net_arch = base_net_arch
        else: # PPO with separate networks
            final_net_arch = dict(pi=base_net_arch, vf=base_net_arch)
    else: # For DQN, it's a simple list structure
        final_net_arch = base_net_arch
        
    policy_kwargs['net_arch'] = final_net_arch
    
    # --- 1b. Add LSTM-specific parameters if using MlpLstmPolicy ---
    if policy_name == 'MlpLstmPolicy':
        policy_kwargs.update({
            "lstm_hidden_size": hparams['lstm_hidden_size'],
            "n_lstm_layers": hparams['n_lstm_layers'],
            # enable_critic_lstm is only relevant for Actor-Critic algorithms
            "enable_critic_lstm": hparams['enable_critic_lstm'] if algo in ACTOR_CRITIC_ALGS else False
        })

    # --- 2. Build `sb3_params` dictionary based on the selected algorithm ---
    sb3_params = {
        "_comment": f"Parameters passed directly to the SB3 {algo} constructor",
        "policy": policy_name,
        "learning_rate": hparams[f"{algo_prefix}_learning_rate"],
        "gamma": hparams['gamma'],
        "verbose": hparams['training_params']['verbose'],
        # "policy_kwargs": policy_kwargs, # This will be a top-level key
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
        # Tau is only used by SAC and TD3
        if algo in ['SAC', 'TD3']:
            sb3_params['tau'] = hparams['off_policy_tau']

    # Add algorithm-specific parameters
    if algo == 'DQN':
        sb3_params.update({
            "max_grad_norm": hparams["dqn_max_grad_norm"],
            "target_update_interval": hparams['dqn_target_update_interval'],
            "exploration_fraction": hparams['dqn_exploration_fraction'],
            "exploration_final_eps": hparams['dqn_exploration_final_eps']
        })
    elif algo == 'PPO':
        sb3_params.update({
            "n_steps": hparams['ppo_n_steps'],
            "batch_size": hparams['ppo_batch_size'],
            "n_epochs": hparams['ppo_n_epochs'],
            "gae_lambda": hparams['ppo_gae_lambda'],
            "clip_range": hparams['ppo_clip_range'],
            "ent_coef": hparams['ppo_ent_coef'],
            "vf_coef": hparams['ppo_vf_coef'],
            "max_grad_norm": hparams["ppo_max_grad_norm"],
            "use_sde": hparams.get('use_sde', False)
        })
    elif algo == 'SAC':
        sb3_params.update({
            "use_sde": hparams.get('use_sde', False),
            "ent_coef": hparams['sac_ent_coef'],
        })
    elif algo == 'TD3':
        sb3_params.update({
            "policy_delay": hparams['td3_policy_delay'],
            "target_policy_noise": hparams['td3_target_policy_noise'],
            "target_noise_clip": hparams['td3_target_noise_clip'],
        })

    # --- 3. Build the final configuration dictionary ---
    model_params = {
        "run_name": run_name,
        "_comment": f"Generated configuration for {algo} with {policy_name} training run.",
        "data_folder_name": hparams['data_folder_name'],
        "standardize_features": hparams.get('standardize_features', True),

        "split": {
            "_comment": "Data splitting. Validation sets are managed by the k-fold sweep coordinator.",
            "validation_sets": validation_sets if validation_sets is not None else [],
            "test_sets": hparams.get('test_sets', [])
        },

        "algorithm": {
            "name": algo,
            "_comment": "The RL algorithm to use from Stable-Baselines3"
        },
        
        "sb3_params": sb3_params,

        "policy_kwargs": policy_kwargs,
        
        "training": {
            "_comment": "Parameters for the model's .learn() method",
            "total_timesteps": hparams['training_params']['total_timesteps'],
            "n_envs": hparams['training_params'].get('n_envs', 1),
            "save_freq": hparams['training_params']['save_freq'],
            "eval_freq": hparams['training_params']['eval_freq'],
            "early_stopping_patience": hparams['training_params'].get('early_stopping', {}).get('patience', 999999),
            "early_stopping_min_evals": hparams['training_params'].get('early_stopping', {}).get('min_evals', 999999),
        },

        "environment": {
            "_comment": "Environment configuration",
            "action_space": {
                "type": "continuous" if hparams['action_strategy'] == "continuous" else "discrete",
                "actions": hparams['action_strategy']
            },
            "episode_management": {
                "mode": hparams['environment_params']['episode_management']['mode'],
                "duration_steps": hparams['episode_duration_steps']
            }
        }
    }
    
    # Clean up action space representation for continuous case
    if model_params["environment"]["action_space"]["type"] == "continuous":
        del model_params["environment"]["action_space"]["actions"]

    return model_params
