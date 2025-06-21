
import yaml
import json
import wandb
import shutil
from pathlib import Path
from start_run import run_pipeline

def create_run_config(sweep_run_folder: Path, sweep_config: dict):
    """
    Create model_params.json and features.json for a sweep run.
    """
    # Create model_params.json
    model_params = {
        "run_name": sweep_run_folder.name,
        "data_folder_name": "estonia2023_household_id_2_001",
        "algorithm": {
            "name": sweep_config["algorithm"]
        },
        "sb3_params": {
            "policy": "MlpPolicy",
            "learning_rate": sweep_config["learning_rate"],
            "buffer_size": sweep_config["buffer_size"],
            "batch_size": sweep_config["batch_size"],
            "gamma": sweep_config["gamma"],
            "tau": 1.0,
            "train_freq": 4,
            "gradient_steps": 1,
            "target_update_interval": 1000,
            "exploration_fraction": 0.3,
            "exploration_initial_eps": 1.0,
            "exploration_final_eps": 0.05,
            "max_grad_norm": 10,
            "verbose": 0
        },
        "policy_kwargs": {
            "net_arch": [
                sweep_config["layer_1_size"],
                sweep_config["layer_2_size"],
                sweep_config["layer_3_size"]
            ],
            "activation_fn": sweep_config["activation_fn"]
        },
        "training": {
            "total_timesteps": 3500000
        },
        "environment": {
            "action_space": {
                "type": "discrete",
                "actions": [
                    "idle", "charge_1/8", "charge_2/8", "charge_3/8", "charge_4/8",
                    "charge_5/8", "charge_6/8", "charge_7/8", "charge_8/8",
                    "discharge_1/8", "discharge_2/8", "discharge_3/8", "discharge_4/8",
                    "discharge_5/8", "discharge_6/8", "discharge_7/8", "discharge_8/8",
                    "charge_surplus", "discharge_to_load"
                ]
            },
            "episode_config": {
                "episode_type": "yearly",
                "timestep_duration_minutes": 15
            }
        }
    }
    
    with open(sweep_run_folder / "model_params.json", 'w') as f:
        json.dump(model_params, f, indent=2)

    # Create features.json (can be extended to be part of the sweep)
    # For now, we'll copy a template
    shutil.copyfile(
        Path(__file__).parent / "runs" / "run_recipe" / "features.json",
        sweep_run_folder / "features.json"
    )


def sweep_run():
    """
    A single run of a sweep.
    """
    with wandb.init() as run:
        sweep_config = run.config
        
        # Create a unique run folder
        project_root = Path(__file__).parent
        sweep_run_folder = project_root / "runs" / f"sweep_{run.id}"
        sweep_run_folder.mkdir(parents=True, exist_ok=True)
        
        # Create config files
        create_run_config(sweep_run_folder, sweep_config)
        
        # Start the pipeline
        run_pipeline(use_wandb=True, run_folder_name=sweep_run_folder.name, resume=False)

if __name__ == "__main__":
    # Load sweep config from a YAML file
    with open("sweep.yaml", 'r') as f:
        sweep_configuration = yaml.safe_load(f)
        
    # Initialize the sweep
    sweep_id = wandb.sweep(sweep=sweep_configuration, project="household-battery-rl-sweeps")
    
    # Start the sweep agent
    wandb.agent(sweep_id, function=sweep_run, count=10)
