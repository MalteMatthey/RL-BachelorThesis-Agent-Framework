import sys
import json
import logging
import shutil
import yaml
from pathlib import Path
import argparse
import pandas as pd
import numpy as np
import wandb
from sklearn.model_selection import TimeSeriesSplit
import subprocess
import os
import time

from sweeps_feature_builder import build_features_config
from sweeps_model_params_builder import validate_hparams, build_model_params

# Adding the folder to the path and importing the module directly.
sys.path.append(str(Path(__file__).resolve().parents[1] / '02_feature_engineering'))
from feature_engineering import main as feature_engineering_main

sys.path.append(str(Path(__file__).resolve().parents[1]))
from start_run import start_b2_sync_and_wait


logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# --- CONFIGURATION ---
BASE_RUN_CONFIG_DIR = Path("runs/run_recipe") # Folder with base configs
NUM_FOLDS = 4
INVALID_CONFIG_PENALTY = -3000.0
FAILED_RUN_PENALTY = -3000.0

def run_sweep_trial(sweep_dir: Path):
    # Create temporary run for getting group name and sweep ID
    temp_run = wandb.init(settings=wandb.Settings(silent=True))
    trial_name = temp_run.name
    sweep_id = temp_run.sweep_id
    temp_run.finish()

    # Define a unique group name for all fold runs
    group_name = f"sweep_{sweep_id}_{trial_name}"

    aggregator_run = wandb.init(
        group=group_name,
        job_type="aggregator",
        name=f"{trial_name}_aggregator"
    )
    hparams = aggregator_run.config

    with open(sweep_dir / "sweep.yaml", 'r') as f:
        sweep_config = yaml.safe_load(f)

    if validate_hparams(hparams) is False:
        logger.error("Invalid hyperparameters detected. Exiting trial.")
        aggregator_run.tags = aggregator_run.tags + ("invalid-config",)
        aggregator_run.log({"avg_cv_score": INVALID_CONFIG_PENALTY})
        aggregator_run.finish(exit_code=1)
        return

    # 1. Create a unique directory for this trial
    trial_dir = Path.cwd() / sweep_dir / f"run_{aggregator_run.name}"
    trial_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Created output directory for trial: {trial_dir}")

    # 4. Dynamically create config files for this trial
    # features.json
    trial_features_config = build_features_config(hparams, sweep_dir / "feature_configs")
    trial_features_path = trial_dir / "features.json"
    with open(trial_features_path, 'w') as f:
        json.dump(trial_features_config, f, indent=4)
    
    # model_params.json
    trial_model_params_config = build_model_params(sweep_config, hparams, aggregator_run.name)
    trial_model_params_path = trial_dir / "model_params.json"
    with open(trial_model_params_path, 'w') as f:
        json.dump(trial_model_params_config, f, indent=4)
    logger.info(f"Generated dynamic config files for trial {aggregator_run.name}")
    
    # 5. Run the feature engineering pipeline ONCE for the trial
    logger.info("--- Starting Feature Engineering for Trial ---")
    try:
        # Use relative path from project root to avoid double "runs" directory
        relative_trial_dir = trial_dir.relative_to(Path.cwd())
        logger.info(f"Using relative trial directory: {relative_trial_dir}")
        
        # Directly and cleanly call the feature engineering main function
        feature_engineering_main(
            data_folder_name=trial_model_params_config['data_folder_name'], # From base config
            run_folder_name=str(trial_dir.relative_to(Path.cwd() / 'runs')), # Output to the new trial directory
            standardize=hparams.standardize_features,
            split=trial_model_params_config['split']
        )
        logger.info(f"Feature Engineering complete for trial. Results are in {trial_dir}")
    except Exception as e:
        logger.error(f"Feature engineering failed for trial {aggregator_run.name}: {e}", exc_info=True)
        aggregator_run.log({"avg_cv_score": FAILED_RUN_PENALTY})
        aggregator_run.finish(exit_code=1)
        return

    # 6. Prepare K-Fold subdirectories
    dev_df = pd.read_parquet(trial_dir / "processed_features_combined_train_val.parquet")
    tscv = TimeSeriesSplit(n_splits=NUM_FOLDS)
    
    fold_dirs = []
    for i, (train_idx, val_idx) in enumerate(tscv.split(dev_df)):
        fold_dir = trial_dir / f"fold_{i+1}"
        fold_dir.mkdir(parents=True, exist_ok=True)  # Ensure directory exists
        
        # Copy configs to the fold directory
        # -- Update model_params.json with unique run name for this fold
        with open(trial_model_params_path, 'r') as f:
            model_params = json.load(f)
        # Set run_name for this fold using trial_name + fold_i
        model_params["run_name"] = f"{trial_name}_fold_{i+1}"
        with open(fold_dir / "model_params.json", 'w') as f:
            json.dump(model_params, f, indent=4)

        shutil.copy(trial_features_path, fold_dir / "features.json")
        if (trial_dir / "household_config.json").exists():
            shutil.copy(trial_dir / "household_config.json", fold_dir / "household_config.json")
        
        # Create fold-specific data
        dev_df.iloc[train_idx].to_parquet(fold_dir / "processed_features_train.parquet")
        dev_df.iloc[val_idx].to_parquet(fold_dir / "processed_features_val.parquet")
        
        fold_dirs.append(fold_dir)

    
    
    # 7. Launch training for each fold
    fold_scores = []
    for fold_dir in fold_dirs:
        logger.info(f"--- Launching Training for {fold_dir.name} ---")
        try:
            # Prepare environment for independent worker run
            process_env = os.environ.copy()
            process_env["WANDB_GROUP"] = group_name
            process_env["WANDB_JOB_TYPE"] = f"fold_{fold_dir.name[-1]}"
            # Unset any parent run ID to force new run
            process_env.pop("WANDB_RUN_ID", None)
            # Launch subprocess
            process = subprocess.run(
                [sys.executable, "start_run.py", "--run-folder", str(fold_dir), "--skip-feature-engineering"],
                env=process_env, capture_output=True, text=True, check=True
            )
            # Parse final score
            score = FAILED_RUN_PENALTY
            logger.info(f"Subprocess stdout for {fold_dir.name}:")
            for line in process.stdout.splitlines():
                logger.info(f"  {line}")
                if "FINAL_VALIDATION_SCORE_PER_STEP:" in line:
                    score = float(line.split(":")[1].strip())
                    logger.info(f"Extracted per-step score for {fold_dir.name}: {score}")
                    break
            
            if score == FAILED_RUN_PENALTY:
                logger.warning(f"No FINAL_VALIDATION_SCORE_PER_STEP found in output for {fold_dir.name}")
                
            fold_scores.append(score)
            # Log individual fold score without committing
            aggregator_run.log({f"fold_{fold_dir.name[-1]}_score": score}, commit=False)
        except subprocess.CalledProcessError as e:
            logger.error(f"Training failed for {fold_dir.name}:\n{e.stderr}")
            fold_scores.append(FAILED_RUN_PENALTY)

    # 8. Aggregate and log final results in aggregator run
    if fold_scores:
        avg_cv_score = np.mean(fold_scores)
        std_cv_score = np.std(fold_scores)
        logger.info(f"--- CV Complete --- Avg Score: {avg_cv_score:.4f}, Std: {std_cv_score:.4f}")
        aggregator_run.log({"avg_cv_score": avg_cv_score, "std_cv_score": std_cv_score})
    aggregator_run.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep_dir", type=str, required=True)
    args, _ = parser.parse_known_args()

    sync_handler = start_b2_sync_and_wait(initial_only=True)
    time.sleep(3)  # Allow some time for sync to stabilize
    try:
        run_sweep_trial(Path(args.sweep_dir))
    finally:
        sync_handler.stop_sync()