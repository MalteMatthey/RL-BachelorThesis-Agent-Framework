import sys
import json
import logging
import shutil
import yaml
from pathlib import Path
import argparse
import pandas as pd
import wandb
from sklearn.model_selection import TimeSeriesSplit
import time
import hashlib
import uuid
import cProfile
import pstats
import signal

from sweep_executors import SequentialExecutor, HyperbandExecutor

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

def _flatten_hparams(raw_hparams):
    """
    Flattens hyperparameters from the new wandb sweep format.
    Handles parameters that have 'value' keys (static params) and those that don't (tuned params).
    """
    flattened = {}
    for key, value in raw_hparams.items():
        if isinstance(value, dict) and 'value' in value:
            # This is a static parameter with the new format
            flattened[key] = value['value']
        else:
            # This is a regular hyperparameter being tuned
            flattened[key] = value
    return flattened

def run_sweep_trial(sweep_dir: Path, profile: bool = False):
    """
    Runs a single sweep trial.
    
    Args:
        sweep_dir: Path to the sweep directory containing configuration
        profile: If True, enables cProfile for the trial.
        
    Returns:
        dict: Execution result dictionary with status, reason, and best_score
    """
    profiler = None
    if profile:
        logger.info("--- PROFILING ENABLED ---")
        profiler = cProfile.Profile()
        profiler.enable()

    # Create a unique group name using hash to ensure uniqueness
    group_seed = f"trial_{uuid.uuid4().hex[:8]}"
    group_hash = hashlib.md5(group_seed.encode()).hexdigest()[:12]
    group_name = f"trial_{group_hash}"
    
    # This variable will hold the path to the trial directory once it's created
    trial_dir = None
    aggregator_run = None
    execution_result = None
    wandb_metric_to_optimize = 'reward' # Default value

    try:
        # Initialize the main sweep run with the group - this is the run that Wandb hyperband will track
        # This run will serve as both the sweep trial run AND the aggregator run
        aggregator_run = wandb.init(group=group_name)
        
        trial_name = aggregator_run.name
        
        raw_hparams = aggregator_run.config

        with open(sweep_dir / "sweep.yaml", 'r') as f:
            sweep_config = yaml.safe_load(f)
        
        # Get the metric to optimize from the sweep configuration
        wandb_metric_to_optimize = sweep_config['metric']['name']
        
        # Flatten the hyperparameters to handle the new nested format
        hparams = _flatten_hparams(raw_hparams)

        if not validate_hparams(hparams):
            logger.error("Invalid hyperparameters detected. Exiting trial.")
            # Handle case where tags might be None
            current_tags = aggregator_run.tags if aggregator_run.tags else []
            aggregator_run.tags = tuple(current_tags) + ("invalid-config",)
            aggregator_run.log({wandb_metric_to_optimize: INVALID_CONFIG_PENALTY})
            # No finish here, finally block will handle it.
            return {
                'status': 'failed',
                'reason': 'Invalid hyperparameters detected',
                'best_score': INVALID_CONFIG_PENALTY
            }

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
        trial_model_params_config = build_model_params(hparams, aggregator_run.name)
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
                data_folder_name=hparams['data_folder_name'], # Now from hparams (sweep parameters)
                run_folder_name=str(trial_dir.relative_to(Path.cwd() / 'runs')), # Output to the new trial directory
                standardize=hparams['standardize_features'],
                split=trial_model_params_config['split']
            )
            logger.info(f"Feature Engineering complete for trial. Results are in {trial_dir}")
        except Exception as e:
            logger.error(f"Feature engineering failed for trial {aggregator_run.name}: {e}", exc_info=True)
            aggregator_run.log({wandb_metric_to_optimize: FAILED_RUN_PENALTY})
            return {
                'status': 'failed',
                'reason': f'Feature engineering failed: {str(e)}',
                'best_score': FAILED_RUN_PENALTY
            }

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

        # Select and run the appropriate executor
        early_terminate_config = sweep_config.get('early_terminate', {})
        execution_method = early_terminate_config.get('type') # This will be 'hyperband' or None

        if execution_method == 'hyperband':
            logger.info("Hyperband early termination detected. Using parallel live-aggregation executor.")
            executor = HyperbandExecutor(aggregator_run, fold_dirs, group_name, sweep_config, True)
        else:
            logger.info("No Hyperband termination detected. Using sequential fold executor.")
            executor = SequentialExecutor(aggregator_run, fold_dirs, group_name, sweep_config, True)

        execution_result = executor.execute()
        logger.info(f"Execution completed with status: {execution_result['status']}")
        logger.info(f"Termination reason: {execution_result['reason']}")
        logger.info(f"Best score achieved: {execution_result['best_score']}")
        
        # Log the execution result to W&B for visibility
        aggregator_run.log({
            "execution_status": execution_result['status'],
            "termination_reason": execution_result['reason'],
            "final_best_score": execution_result['best_score']
        }, commit=True)
        
        # Add tags based on termination reason for easier filtering
        current_tags = list(aggregator_run.tags) if aggregator_run.tags else []
        if execution_result['status'] == 'hyperband_terminated':
            current_tags.append("hyperband-terminated")
        elif execution_result['status'] == 'early_stopped':
            current_tags.append("early-stopped")
        elif execution_result['status'] == 'interrupted':
            current_tags.append("interrupted")
        elif execution_result['status'] == 'failed':
            current_tags.append("failed")
        elif execution_result['status'] == 'completed':
            current_tags.append("completed")
        
        aggregator_run.tags = tuple(current_tags)
        
    except KeyboardInterrupt:
        logger.warning("Trial execution was interrupted (likely by agent stop command).")
        execution_result = {
            'status': 'interrupted',
            'reason': 'Trial execution interrupted by agent stop command',
            'best_score': FAILED_RUN_PENALTY
        }
        if aggregator_run:
            current_tags = list(aggregator_run.tags) if aggregator_run.tags else []
            aggregator_run.tags = tuple(current_tags + ["interrupted"])
        # The executor's finally block will handle cleanup.
    except SystemExit:
        logger.warning("Trial execution was terminated (likely by Wandb hyperband).")
        execution_result = {
            'status': 'hyperband_terminated',
            'reason': 'Trial terminated by Wandb Hyperband algorithm (SystemExit)',
            'best_score': FAILED_RUN_PENALTY
        }
        if aggregator_run:
            current_tags = list(aggregator_run.tags) if aggregator_run.tags else []
            aggregator_run.tags = tuple(current_tags + ["hyperband-terminated"])
        # The executor's finally block will handle cleanup.
    except Exception as e:
        logger.critical(f"An unhandled exception occurred during execution: {e}", exc_info=True)
        execution_result = {
            'status': 'failed',
            'reason': f'Unhandled exception during execution: {str(e)}',
            'best_score': FAILED_RUN_PENALTY
        }
        if aggregator_run:
            aggregator_run.log({wandb_metric_to_optimize: FAILED_RUN_PENALTY})
            current_tags = list(aggregator_run.tags) if aggregator_run.tags else []
            aggregator_run.tags = tuple(current_tags + ["failed"])
    finally:
        if profiler:
            profiler.disable()
            if trial_dir:
                profile_output_path = trial_dir / "performance_profile.prof"
                try:
                    profiler.dump_stats(profile_output_path)
                    logger.info("--- PROFILING COMPLETE ---")
                    
                    # Print top stats
                    ps = pstats.Stats(str(profile_output_path)).sort_stats('cumulative')
                    print("=" * 60)
                    print("TOP 30 PROFILED FUNCTIONS (by cumulative time)")
                    print("=" * 60)
                    ps.print_stats(30)
                    
                    # Print analysis instructions
                    print_profiler_instructions(profile_output_path)

                except Exception as profile_err:
                    logger.error(f"Failed to save or print profiler stats: {profile_err}")
            else:
                logger.error("Profiler was enabled, but trial directory was not created. Cannot save profile.")

        # Log final execution result summary
        if execution_result:
            logger.info("=" * 80)
            logger.info("FINAL EXECUTION SUMMARY")
            logger.info("=" * 80)
            logger.info(f"Status: {execution_result['status']}")
            logger.info(f"Reason: {execution_result['reason']}")
            logger.info(f"Best Score: {execution_result['best_score']}")
            logger.info("=" * 80)
        
        # Finish the run here, but the executor cleans up its own processes
        if aggregator_run:
             # Using wandb.finish() is more idiomatic and ensures proper cleanup
             wandb.finish(exit_code=0 if (execution_result and execution_result['status'] == 'completed') else 1)
        
        return execution_result

def get_execution_summary(execution_result):
    """
    Returns a formatted summary of the execution result.
    
    Args:
        execution_result: Dictionary containing execution status and details
        
    Returns:
        str: Formatted summary string
    """
    if not execution_result:
        return "No execution result available"
    
    status_descriptions = {
        'completed': 'Successfully completed all folds',
        'hyperband_terminated': 'Terminated by Wandb Hyperband algorithm',
        'early_stopped': 'Stopped early due to lack of improvement',
        'failed': 'Failed due to an error',
        'interrupted': 'Interrupted by user or system'
    }
    
    status = execution_result['status']
    reason = execution_result['reason']
    score = execution_result['best_score']
    
    summary = f"""
Execution Summary:
- Status: {status.upper()}
- Description: {status_descriptions.get(status, 'Unknown status')}
- Reason: {reason}
- Best Score: {score:.4f}
"""
    return summary

def print_profiler_instructions(profile_path):
    """Prints instructions for analyzing the profiler output."""
    print("\n" + "=" * 60)
    print("ANALYSIS INSTRUCTIONS")
    print("=" * 60)
    print(f"📊 Profile data saved to: {profile_path}")
    print("\n🔍 To analyze the profile interactively:")
    print("1. Install snakeviz: pip install snakeviz")
    print(f'2. Run: snakeviz "{profile_path}"')
    print("3. If on remote server, use SSH tunneling:")
    print("   ssh -N -L 8080:localhost:8080 your_username@your_server")
    print("4. Open http://127.0.0.1:8080 in your local browser")
    print("=" * 60)

def signal_handler(sig, frame, profiler, sync_handler, sweep_dir):
    """Custom signal handler to save profiler data on interrupt."""
    logger.warning(f"Signal {sig} received. Shutting down gracefully.")
    if profiler:
        profiler.disable()
        logger.info("--- SAVING PROFILER STATS (INTERRUPT) ---")
        profile_dir = Path(sweep_dir) if sweep_dir else Path.cwd()
        profile_output_path = profile_dir / "main_performance_profile_interrupt.prof"
        try:
            profiler.dump_stats(profile_output_path)
            logger.info(f"Profiler stats saved to {profile_output_path}")
            print_profiler_instructions(profile_output_path)
        except Exception as profile_err:
            logger.error(f"Failed to save profiler stats on interrupt: {profile_err}")
    
    if sync_handler:
        sync_handler.stop_sync()
        
    sys.exit(0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep_dir", type=str, required=True, help="Directory containing sweep.yaml")
    parser.add_argument("--profile", action="store_true", help="Enable cProfile for the executor.")
    args, _ = parser.parse_known_args()

    sync_handler = start_b2_sync_and_wait(initial_only=True)
    time.sleep(3)  # Allow some time for sync to stabilize
    
    execution_result = None
    profiler = None  # Define profiler in the main scope

    # Set up the signal handler
    # We need to wrap it in a function to pass our arguments
    def create_signal_handler(profiler, sync_handler, sweep_dir):
        def handler(sig, frame):
            signal_handler(sig, frame, profiler, sync_handler, sweep_dir)
        return handler
    
    handler = create_signal_handler(profiler, sync_handler, args.sweep_dir)
    signal.signal(signal.SIGINT, handler)
    signal.signal(signal.SIGTERM, handler)


    try:
        # Enable profiler if requested
        if args.profile:
            logger.info("--- PROFILING ENABLED (MAIN) ---")
            profiler = cProfile.Profile()
            profiler.enable()

        execution_result = run_sweep_trial(Path(args.sweep_dir), profile=True)
        
        # Print execution summary for visibility in logs
        if execution_result:
            summary = get_execution_summary(execution_result)
            print("\n" + "="*80)
            print("SWEEP TRIAL EXECUTION SUMMARY")
            print("="*80)
            print(summary)
            print("="*80)
            
    except Exception as e:
        logger.error(f"Sweep trial failed with unhandled exception: {e}", exc_info=True)
        execution_result = {
            'status': 'failed',
            'reason': f'Unhandled exception in main: {str(e)}',
            'best_score': FAILED_RUN_PENALTY
        }
    finally:
        # This block will run even on KeyboardInterrupt or other exceptions
        if profiler:
            profiler.disable()
            logger.info("--- SAVING MAIN PROFILER STATS ---")
            # Use a fallback path if sweep_dir isn't available
            profile_dir = Path(args.sweep_dir) if args.sweep_dir else Path.cwd()
            profile_output_path = profile_dir / "main_performance_profile.prof"
            try:
                profiler.dump_stats(profile_output_path)
                logger.info(f"Main profiler stats saved to {profile_output_path}")
                ps = pstats.Stats(str(profile_output_path)).sort_stats('cumulative')
                print("=" * 60)
                print("TOP 30 MAIN PROFILED FUNCTIONS (by cumulative time)")
                print("=" * 60)
                ps.print_stats(30)
                print_profiler_instructions(profile_output_path)
            except Exception as profile_err:
                logger.error(f"Failed to save main profiler stats: {profile_err}")

        sync_handler.stop_sync()
        
        # Final log message for easy grep-ability
        if execution_result:
            logger.info(f"SWEEP_TRIAL_FINAL_STATUS: {execution_result['status']} | {execution_result['reason']} | Score: {execution_result['best_score']}")
        else:
            logger.info("SWEEP_TRIAL_FINAL_STATUS: unknown | No execution result available | Score: N/A")