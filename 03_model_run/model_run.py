"""
Main entry point for RL model training.
Orchestrates the training process using the modular architecture.
"""

import json
import logging
from pathlib import Path
import torch

# Import the new modules from the 'src' directory
from src.config.loaders import load_model_params, load_household_config, validate_configs
from src.data.data_source import DataSource
from src.environment.battery import Battery
from src.environment.battery_control_env import BatteryControlEnv
from src.agents.dqn_agent import DQNAgent
from src.training.trainer import Trainer

# Default constant defining the folder name to look for (can be overridden)
DEFAULT_RUN_FOLDER_NAME = "run_recipe"

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def setup_device() -> str:
    """
    Setup and return the best available device for training.
    
    Returns:
        Device string ('cuda' or 'cpu')
    """
    if torch.cuda.is_available():
        device = 'cuda'
        logger.info(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = 'cpu'
        logger.info("Using CPU for training")
    
    return device


def create_agent(model_params, state_dim: int, action_dim: int, device: str):
    """
    Factory function to create RL agent based on configuration.
    
    Args:
        model_params: Model parameters configuration
        state_dim: State space dimension
        action_dim: Action space dimension
        device: Device to run on
        
    Returns:
        Initialized RL agent
    """
    algorithm_name = model_params.algorithm_name.upper()
    
    if algorithm_name == 'DQN':
        return DQNAgent(
            state_dim=state_dim,
            action_dim=action_dim,
            network_config=model_params.network,
            params=model_params.algorithm_params,
            device=device
        )
    else:
        raise NotImplementedError(f"Algorithm {algorithm_name} is not implemented yet. "
                                f"Supported algorithms: DQN")


def main(run_folder_name: str = None) -> dict:
    """
    Main function to orchestrate the RL model training.
    
    Args:
        run_folder_name: Name of the run folder containing configurations
        
    Returns:
        Dictionary with training results
    """
    # Use defaults if not provided
    if run_folder_name is None:
        run_folder_name = DEFAULT_RUN_FOLDER_NAME
    
    # Get project root and run path
    project_root = Path(__file__).parent.parent
    run_path = project_root / "runs" / run_folder_name
    
    logger.info(f"Starting RL training from run folder: {run_path}")
    
    # Check if run folder exists
    if not run_path.exists():
        raise FileNotFoundError(f"Run folder not found: {run_path}")
    
    try:
        # 1. Load Configurations
        logger.info("Loading configurations...")
        
        # Load model parameters
        model_params_path = run_path / "model_params.json"
        model_params = load_model_params(model_params_path)
        logger.info(f"Algorithm: {model_params.algorithm_name}")
        logger.info(f"Run name: {model_params.run_name}")
        
        # Load household configuration
        household_config_path = run_path / "household_config.json"
        household_config = load_household_config(household_config_path)
        logger.info(f"Battery capacity: {household_config.battery_configuration.capacity_kwh} kWh")
        
        # Validate configurations
        validate_configs(model_params, household_config)
        logger.info("Configuration validation passed")
        
        # 2. Load Data
        logger.info("Loading processed features...")
        features_path = run_path / "processed_features.parquet"
        
        if not features_path.exists():
            raise FileNotFoundError(f"Processed features file not found: {features_path}. "
                                  f"Please run feature engineering first.")
        
        data_source = DataSource(features_path)
        logger.info(f"Loaded {len(data_source)} timesteps with {data_source.get_num_features()} features")
        
        # 3. Setup Device
        device = setup_device()
        
        # 4. Initialize Environment Components
        logger.info("Initializing environment...")
          # Create battery simulation
        battery_config = household_config.battery_configuration
        battery = Battery(battery_config)
        
        # Create environment
        env = BatteryControlEnv(
            data_source=data_source,
            battery=battery,
            config=model_params.environment
        )
        
        logger.info(f"Environment created with {env.observation_space.shape[0]} state dimensions")
        logger.info(f"Action space: {env.get_action_meanings()}")
        
        # 5. Initialize Agent
        logger.info(f"Initializing {model_params.algorithm_name} agent...")
        
        # State dimension includes all features + battery SoC
        state_dim = env.observation_space.shape[0]
        action_dim = env.action_space.n
        
        agent = create_agent(model_params, state_dim, action_dim, device)
        
        # 6. Setup Training
        logger.info("Setting up trainer...")
        
        # Create save directory for this training run
        save_dir = run_path / "training_results"
        save_dir.mkdir(exist_ok=True)
        
        trainer = Trainer(
            agent=agent,
            env=env,
            config=model_params.training,
            save_dir=str(save_dir)
        )
        
        # 7. Start Training
        logger.info("=" * 60)
        logger.info("STARTING TRAINING")
        logger.info("=" * 60)
        
        training_results = trainer.run()
        
        logger.info("=" * 60)
        logger.info("TRAINING COMPLETED")
        logger.info("=" * 60)
        
        # 8. Log Final Results
        logger.info("Final Training Results:")
        logger.info(f"Total episodes: {training_results['total_episodes']}")
        logger.info(f"Total steps: {training_results['total_steps']}")
        logger.info(f"Training time: {training_results['training_time']:.2f} seconds")
        logger.info(f"Final average reward: {training_results['final_avg_reward']:.4f}")
        logger.info(f"Best average reward: {training_results['best_avg_reward']:.4f}")
        logger.info(f"Average episode cost: {training_results['avg_episode_cost']:.4f} EUR")
        
        # Save final configuration and results summary
        results_summary = {
            'run_folder': run_folder_name,
            'model_params': {
                'algorithm': model_params.algorithm_name,
                'run_name': model_params.run_name,
                'num_episodes': model_params.training.num_episodes
            },
            'environment': {
                'battery_capacity_kwh': battery_config.capacity_kwh,
                'num_features': data_source.get_num_features(),
                'data_timesteps': len(data_source),
                'action_space': env.get_action_meanings()
            },
            'training_results': training_results
        }
        
        # Save results summary
        results_path = save_dir / "results_summary.json"
        with open(results_path, 'w') as f:
            json.dump(results_summary, f, indent=2, default=str)
        
        logger.info(f"Results summary saved to: {results_path}")
        logger.info("Training pipeline completed successfully!")
        
        return training_results
        
    except Exception as e:
        logger.error(f"Training failed with error: {e}")
        logger.exception("Full traceback:")
        raise

if __name__ == "__main__":
    # Handle command line arguments
    import sys
    
    run_folder = sys.argv[1] if len(sys.argv) > 1 else None
    main(run_folder)
    print("Pipeline execution completed successfully!")