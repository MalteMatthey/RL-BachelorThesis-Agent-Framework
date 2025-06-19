"""
Enhanced model training script with Weights & Biases integration.
Provides professional experiment tracking and real-time monitoring.
"""
import json
import sys
from pathlib import Path
import logging
import wandb
import numpy as np
import torch

# Stable-Baselines3 imports
from stable_baselines3 import DQN, PPO, A2C
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.callbacks import CheckpointCallback, BaseCallback
from stable_baselines3.common.monitor import Monitor

# Custom imports
sys.path.append(str(Path(__file__).parent))
from src.config.loaders import load_model_params, load_household_config, validate_config_compatibility
from src.data.data_source import DataSource
from src.environment.battery import Battery
from src.environment.battery_control_env import BatteryControlEnv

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

class WandbCallback(BaseCallback):
    """
    Custom callback for logging training metrics to Weights & Biases.
    """
    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_rewards = []
        self.episode_lengths = []
        self.episode_costs = []
        self.step_count = 0
        self.last_episode_step = 0
    
    def _on_step(self) -> bool:
        """
        Called at each step of the training.
        """
        self.step_count += 1
        
        # Check for episode completion (works for all algorithms)
        infos = self.locals.get('infos', [])
        if infos and len(infos) > 0:
            info = infos[0]
            
            # Monitor wrapper puts episode info in '_episode' key when episode completes
            # Also check for direct episode_stats (for non-Monitor wrapped environments)
            episode_completed = False
            episode_reward = None
            episode_length = None
            episode_stats = None
            
            # Check Monitor wrapper episode completion
            if '_episode' in info:
                episode_completed = True
                episode_reward = info['_episode']['r']
                episode_length = info['_episode']['l']
                # Note: Monitor doesn't preserve custom episode_stats, so we need to track differently
            elif 'episode_stats' in info:
                # Direct episode stats from unwrapped environment
                episode_completed = True
                episode_stats = info['episode_stats']
                episode_reward = episode_stats.get('total_reward', 0)
                episode_length = self.step_count - getattr(self, 'last_episode_step', 0)
            
            if episode_completed:
                episode_num = len(self.episode_rewards)
                
                # For Monitor wrapper, estimate cost from reward (reward = -cost in your env)
                if episode_stats is None:
                    episode_cost = -episode_reward  # Since reward = -cost
                    # Create minimal stats for logging
                    episode_stats = {
                        'total_cost': episode_cost,
                        'total_reward': episode_reward,
                        'grid_import_kwh': 0,  # Not available from Monitor
                        'grid_export_kwh': 0,  # Not available from Monitor
                        'battery_cycles': 0    # Not available from Monitor
                    }
                else:
                    episode_cost = episode_stats.get('total_cost', 0)
                
                # Store episode data
                self.episode_rewards.append(episode_reward)
                self.episode_costs.append(episode_cost)
                self.episode_lengths.append(episode_length)
                self.last_episode_step = self.step_count
                
                # Log episode metrics
                wandb.log({
                    "episode/reward": episode_reward,
                    "episode/cost_eur": episode_cost,
                    "episode/length": episode_length,
                    "episode/number": episode_num,
                    "episode/grid_import_kwh": episode_stats.get('grid_import_kwh', 0),
                    "episode/grid_export_kwh": episode_stats.get('grid_export_kwh', 0),
                    "episode/battery_cycles": episode_stats.get('battery_cycles', 0),
                    
                    # Running averages
                    "episode/avg_reward_last_10": np.mean(self.episode_rewards[-10:]) if len(self.episode_rewards) >= 10 else episode_reward,
                    "episode/avg_cost_last_10": np.mean(self.episode_costs[-10:]) if len(self.episode_costs) >= 10 else episode_cost,
                    
                    # Performance metrics
                    "performance/cost_per_kwh": episode_cost / max(episode_stats.get('grid_import_kwh', 1), 0.1),
                    "performance/daily_cost_estimate": episode_cost * (24 * 4) / max(episode_length, 1),
                    "performance/annual_cost_estimate": episode_cost * (365 * 24 * 4) / max(episode_length, 1),
                }, step=self.step_count)
                
                logger.info(f"Episode {episode_num}: Reward={episode_reward:.2f}, Cost={episode_cost:.2f} EUR")
        
        # Log step-level metrics every 1000 steps
        if self.step_count % 1000 == 0:
            # Get current info if available
            if infos and len(infos) > 0:
                info = infos[0]
                
                # Log step metrics
                wandb.log({
                    "step/global_step": self.step_count,
                    "step/battery_soc": info.get('battery_soc_percent', 0),
                    "step/grid_power_kw": info.get('grid_power_kw', 0),
                    "step/cost_eur": info.get('cost_eur', 0),
                    "step/action": info.get('action_name', 'unknown'),
                }, step=self.step_count)
        return True

def main(run_folder_name: str = None, config_file_name: str = "model_params.json", use_wandb: bool = True):
    """
    Enhanced training function with W&B integration.
    
    Args:
        run_folder_name: Path to the run folder containing configs and data
        config_file_name: Name of the model parameters file
        use_wandb: Whether to use Weights & Biases logging
    """
    # Parse run folder path
    if run_folder_name is None:
        run_folder_name = "run_recipe"
    
    config_path = Path(run_folder_name)
    if config_path.is_file():
        config_file_name = config_path.name
        run_path = config_path.parent
    else:
        run_path = config_path

    print(f"=== Starting RL training with W&B tracking ===")
    print(f"Run folder: {run_path}")
    print(f"Config file: {config_file_name}")
    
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
            features_file = run_path / "features.parquet"
        
        data_source = DataSource(features_file)
        
        # 2. Initialize W&B
        if use_wandb:
            print("2. Initializing Weights & Biases...")
            
            # W&B configuration
            wandb_config = {
                **model_params["sb3_params"],
                "algorithm": model_params["algorithm"]["name"],
                "total_timesteps": model_params["training"]["total_timesteps"],
                "episode_length": len(data_source),
                "battery_capacity_kwh": household_config["battery_configuration"]["battery_capacity_kwh"],
                "battery_max_power_kw": household_config["battery_configuration"]["battery_max_charge_power"],
                "data_timesteps": len(data_source),
                "observation_dim": len(data_source.get_feature_names()) + 1,  # +1 for battery SOC
                "action_space_size": 3,
            }
            
            # Initialize W&B
            wandb.init(
                project="household-battery-rl",
                name=f"{model_params['run_name']}_{model_params['algorithm']['name']}",
                config=wandb_config,
                tags=["reinforcement-learning", "battery-control", "household-energy"],
                notes=f"Training {model_params['algorithm']['name']} agent for household battery control"
            )
            
            # Log model architecture
            wandb.config.update({
                "policy_net_arch": model_params.get("policy_kwargs", {}).get("net_arch", []),
                "features": data_source.get_feature_names()
            })
        # 3. Create results directory and initialize environment
        print("3. Creating results directory and initializing environment...")
        results_dir = run_path / "results"
        results_dir.mkdir(exist_ok=True)
        
        battery = Battery(
            config=household_config['battery_configuration'],
            initial_soc_percent=50.0
        )
        
        env = BatteryControlEnv(
            data_source=data_source,
            battery=battery,
            config=model_params['environment']
        )
        
        # Store reference and wrap with Monitor
        unwrapped_env = env
        log_dir = results_dir / "training_logs"
        log_dir.mkdir(exist_ok=True)
        env = Monitor(env, str(log_dir))
        
        # 4. Validate Environment
        print("4. Validating environment...")
        try:
            check_env(env, warn=True)
            print("   Environment validation passed!")
        except Exception as e:
            logger.warning(f"Environment validation warning: {e}")
        
        # 5. Initialize RL Algorithm
        algo_name = model_params['algorithm']['name'].upper()
        print(f"5. Initializing {algo_name} model...")
        
        AlgorithmClass = ALGO_MAP[algo_name]
        
        # --- Activation function mapping fix ---
        policy_kwargs = model_params.get("policy_kwargs", {}).copy()
        if "activation_fn" in policy_kwargs and isinstance(policy_kwargs["activation_fn"], str):
            activation_map = {
                "relu": torch.nn.ReLU,
                "tanh": torch.nn.Tanh,
                "sigmoid": torch.nn.Sigmoid,
                "leaky_relu": torch.nn.LeakyReLU,
                "elu": torch.nn.ELU,
                "selu": torch.nn.SELU,
                "gelu": torch.nn.GELU,
            }
            act_str = policy_kwargs["activation_fn"].lower()
            if act_str in activation_map:
                policy_kwargs["activation_fn"] = activation_map[act_str]
            else:
                raise ValueError(f"Unknown activation function string: {policy_kwargs['activation_fn']}")
        # --- End activation function mapping fix ---

        model = AlgorithmClass(
            env=env,
            policy_kwargs=policy_kwargs,
            **model_params["sb3_params"]
        )
        
        # 6. Setup Callbacks
        print("6. Setting up training callbacks...")
        callbacks = []
        # Checkpoint callback
        checkpoint_callback = CheckpointCallback(
            save_freq=50000,
            save_path=str(results_dir / "checkpoints"),
            name_prefix="model_checkpoint"
        )
        callbacks.append(checkpoint_callback)
        
        # W&B callback
        if use_wandb:
            wandb_callback = WandbCallback()
            callbacks.append(wandb_callback)
        
        # 7. Start Training
        total_timesteps = model_params["training"]["total_timesteps"]
        print(f"7. Starting training for {total_timesteps:,} timesteps...")
        print(f"   Estimated episodes: {total_timesteps / len(data_source):.1f}")
        
        if use_wandb and wandb.run:
            print(f"   Track progress at: {wandb.run.url}")
        
        # Train the model
        model.learn(
            total_timesteps=total_timesteps,
            callback=callbacks,
            progress_bar=True,
            reset_num_timesteps=True
        )
        
        # 8. Save Final Model
        print("8. Saving trained model...")
        model_save_path = results_dir / f"{model_params['run_name']}.zip"
        model.save(model_save_path)
        
        # 9. Final Evaluation
        print("9. Running final evaluation...")
        obs, info = env.reset()
        total_reward = 0.0
        eval_steps = min(1000, len(data_source))
        
        for step in range(eval_steps):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            
            if terminated or truncated:
                break
        
        # Log final results to W&B
        if use_wandb:
            final_metrics = {
                "final/evaluation_reward": total_reward,
                "final/evaluation_steps": step + 1,
                "model/save_path": str(model_save_path),
            }
            
            if 'episode_stats' in info:
                stats = info['episode_stats']
                final_metrics.update({
                    "final/total_cost": stats['total_cost'],
                    "final/grid_import_kwh": stats['grid_import_kwh'],
                    "final/grid_export_kwh": stats['grid_export_kwh'],
                    "final/battery_cycles": stats['battery_cycles'],
                })
            
            wandb.log(final_metrics)
            
            # Save model as W&B artifact
            artifact = wandb.Artifact(
                name=f"model-{model_params['run_name']}",
                type="model",
                description=f"Trained {algo_name} model for household battery control"
            )
            artifact.add_file(str(model_save_path))
            wandb.log_artifact(artifact)
        
        # 10. Save metadata
        training_metadata = {
            "run_name": model_params['run_name'],
            "algorithm": algo_name,
            "total_timesteps": int(total_timesteps),
            "final_evaluation_reward": float(total_reward),
            "wandb_run_id": wandb.run.id if use_wandb and wandb.run else None,
            "wandb_run_url": wandb.run.url if use_wandb and wandb.run else None,
        }
        
        metadata_path = results_dir / "training_metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(training_metadata, f, indent=2)
        print("=== Training completed successfully! ===")
        if use_wandb and wandb.run:
            print(f"📊 View results at: {wandb.run.url}")
            wandb.finish()
        
        return {
            "success": True,
            "model_path": str(model_save_path),
            "wandb_url": wandb.run.url if use_wandb and wandb.run else None,
            "total_timesteps": total_timesteps,
            "algorithm": algo_name
        }
        
    except Exception as e:
        logger.error(f"Training failed: {e}", exc_info=True)
        if use_wandb:
            wandb.finish(exit_code=1)
        return {"success": False, "error": str(e)}
    
    finally:
        try:
            env.close()
        except Exception:
            pass

if __name__ == "__main__":
    # Parse command line arguments
    if len(sys.argv) >= 2:
        run_folder = sys.argv[1]
        config_file = sys.argv[2] if len(sys.argv) >= 3 else "model_params.json"
        use_wandb = "--no-wandb" not in sys.argv
        result = main(run_folder, config_file, use_wandb)
    else:
        result = main()
    
    if result["success"]:
        print("🎉 Training pipeline completed successfully!")
        if result.get("wandb_url"):
            print(f"📊 Results: {result['wandb_url']}")
        sys.exit(0)
    else:
        print(f"❌ Training failed: {result.get('error', 'Unknown error')}")
        sys.exit(1)
