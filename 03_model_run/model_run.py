import json
import sys
from pathlib import Path
import logging

# Stable-Baselines3 imports
from stable_baselines3 import DQN, PPO, A2C
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor

# Custom imports
from src.config.loaders import load_model_params, load_household_config, validate_config_compatibility
from src.data.data_source import DataSource
from src.environment.battery import Battery
from src.environment.battery_control_env import BatteryControlEnv

# Default constant defining the folder name to look for (can be overridden)
DEFAULT_RUN_FOLDER_NAME = "run_recipe"

# Algorithm mapping for Stable-Baselines3
ALGO_MAP = {
    'DQN': DQN,
    'PPO': PPO,
    'A2C': A2C
}

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def main(run_folder_name: str = None, config_file_name: str = "model_params.json"):
    """
    Orchestrates the model training run by:
    1. Loading configurations and data.
    2. Instantiating the custom Gymnasium environment.
    3. Instantiating the appropriate Stable-Baselines3 model.
    4. Launching the training process with callbacks.
    5. Saving the trained model and results.
    
    Args:
        run_folder_name: Path to the run folder containing configs and data
        config_file_name: Name of the model parameters file (default: "model_params.json")
    """
    # Use defaults if not provided
    if run_folder_name is None:
        run_folder_name = DEFAULT_RUN_FOLDER_NAME
    
    # If the provided path is a file, we extract the directory and the filename
    config_path = Path(run_folder_name)
    if config_path.is_file():
        config_file_name = config_path.name
        run_path = config_path.parent
    else:
        run_path = config_path

    print(f"=== Starting RL training run from folder: {run_path} ===")
    print(f"=== Using config file: {config_file_name} ===")
    
    try:
        # 1. Load Configurations and Data
        print("1. Loading configurations and data...")
        model_params_path = run_path / config_file_name
        model_params = load_model_params(model_params_path)
        household_config = load_household_config(run_path / "household_config.json")
        
        # Validate compatibility
        validate_config_compatibility(model_params, household_config)
        
        # Load data
        features_file = run_path / "processed_features.parquet"
        if not features_file.exists():
            # Try alternative name
            features_file = run_path / "features.parquet"
        
        data_source = DataSource(features_file)
        
        # Print data statistics
        stats = data_source.get_stats()
        print(f"   Data loaded: {stats['num_timesteps']} timesteps, {stats['num_features']} features")
        print(f"   Episode length: {stats['num_timesteps']} steps (full year)")
        
        # 2. Initialize Battery and Environment
        print("2. Initializing battery and environment...")
        battery = Battery(
            config=household_config['battery_configuration'],
            initial_soc_percent=50.0  # Start at 50% SOC
        )
        
        print(f"   Battery: {battery}")
          # Create environment
        env = BatteryControlEnv(
            data_source=data_source,
            battery=battery,
            config=model_params['environment']
        )
        
        # Store reference to unwrapped environment for metadata
        unwrapped_env = env
        
        # Wrap environment with Monitor for logging
        log_dir = run_path / "training_logs"
        log_dir.mkdir(exist_ok=True)
        env = Monitor(env, str(log_dir))
        
        # 3. Validate Environment
        print("3. Validating environment...")
        try:
            check_env(env, warn=True)
            print("   Environment validation passed!")
        except Exception as e:
            logger.warning(f"Environment validation warning: {e}")
        
        # 4. Initialize RL Algorithm
        algo_name = model_params['algorithm']['name'].upper()
        print(f"4. Initializing Stable-Baselines3 model: {algo_name}")
        
        if algo_name not in ALGO_MAP:
            raise NotImplementedError(f"Algorithm '{algo_name}' not supported. Available: {list(ALGO_MAP.keys())}")
        
        AlgorithmClass = ALGO_MAP[algo_name]
        
        # Create model
        model = AlgorithmClass(
            env=env,
            policy_kwargs=model_params.get("policy_kwargs", {}),
            **model_params["sb3_params"]
        )
        
        print(f"   Model created with policy: {model_params['sb3_params']['policy']}")
        
        # 5. Setup Training Callbacks
        print("5. Setting up training callbacks...")
        callbacks = []
        
        # Checkpoint callback - save model periodically
        checkpoint_callback = CheckpointCallback(
            save_freq=50000,  # Save every 50k steps
            save_path=str(run_path / "checkpoints"),
            name_prefix="model_checkpoint"
        )
        callbacks.append(checkpoint_callback)
        
        # 6. Start Training
        total_timesteps = model_params["training"]["total_timesteps"]
        print(f"6. Starting training for {total_timesteps:,} timesteps...")
        print(f"   This corresponds to approximately {total_timesteps / len(data_source):.1f} full yearly episodes")
        
        # Train the model
        model.learn(
            total_timesteps=total_timesteps,
            callback=callbacks,
            progress_bar=True,
            reset_num_timesteps=True
        )
        
        # 7. Save Final Model and Results
        print("7. Saving trained model and results...")
        
        # Save the model
        model_save_path = run_path / f"{model_params['run_name']}.zip"
        model.save(model_save_path)
        print(f"   Model saved to: {model_save_path}")
          # Save training metadata
        training_metadata = {
            "run_name": model_params['run_name'],
            "algorithm": algo_name,
            "total_timesteps": int(total_timesteps),
            "episode_length": int(len(data_source)),
            "estimated_episodes": float(total_timesteps / len(data_source)),
            "data_features": data_source.get_feature_names(),
            "battery_config": household_config['battery_configuration'],
            "observation_space_dim": int(env.observation_space.shape[0]),
            "action_space_size": int(env.action_space.n),
            "actions": unwrapped_env.get_action_meanings()
        }
        
        metadata_path = run_path / "training_metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(training_metadata, f, indent=2)
        print(f"   Training metadata saved to: {metadata_path}")
        
        # 8. Run a Quick Evaluation
        print("8. Running quick evaluation...")
        try:
            obs, info = env.reset()
            total_reward = 0.0
            steps = 0
            max_eval_steps = min(1000, len(data_source))  # Evaluate first 1000 steps or full episode
            
            for _ in range(max_eval_steps):
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                steps += 1
                
                if terminated or truncated:
                    break
            
            print(f"   Evaluation completed: {steps} steps, total reward: {total_reward:.4f}")
            
            if 'episode_stats' in info:
                stats = info['episode_stats']
                print(f"   Total cost: {stats['total_cost']:.4f} EUR")
                print(f"   Grid import: {stats['grid_import_kwh']:.2f} kWh")
                print(f"   Grid export: {stats['grid_export_kwh']:.2f} kWh")
                print(f"   Battery cycles: {stats['battery_cycles']:.2f}")
        
        except Exception as e:
            logger.warning(f"Evaluation failed: {e}")
        
        print("=== Training completed successfully! ===")
        
        return {
            "success": True,
            "model_path": str(model_save_path),
            "metadata_path": str(metadata_path),
            "total_timesteps": total_timesteps,
            "algorithm": algo_name
        }
    except Exception as e:
        logger.error(f"Training failed: {e}", exc_info=True)
        print(f"=== Training failed: {e} ===")
        return {
            "success": False,
            "error": str(e)
        }
    
    finally:
        # Clean up
        try:
            env.close()
        except Exception:
            pass


if __name__ == "__main__":
    # Parse command line arguments
    if len(sys.argv) >= 2:
        run_folder = sys.argv[1]
        config_file = sys.argv[2] if len(sys.argv) >= 3 else "model_params.json"
        result = main(run_folder, config_file)
    else:
        result = main()
    
    if result["success"]:
        print("Pipeline execution completed successfully!")
        sys.exit(0)
    else:
        print(f"Pipeline execution failed: {result.get('error', 'Unknown error')}")
        sys.exit(1)