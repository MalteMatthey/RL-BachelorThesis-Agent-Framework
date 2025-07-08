"""
Interactive command line tool for the household battery RL training pipeline with B2 cloud sync.

Usage:
    python start_run.py

The tool will:
1. Start B2 synchronization to download all run folders
2. Display available runs for selection
3. Allow you to choose a run number and set flags
4. Download results for the selected run
5. Execute the training pipeline

Interactive flags during run selection:
    --no-wandb: Disable Weights & Biases tracking
    --resume: Resume training from the latest checkpoint
"""
import json
import sys
import os
import re
import time
from pathlib import Path
import argparse
import subprocess
import cProfile
import pstats
import signal

# Add the B2 sync functionality
sys.path.append(str(Path(__file__).parent / "runs"))
from b2_sync import B2SyncHandler  # type: ignore

# Add the feature engineering directory to the path for clean imports
sys.path.append(str(Path(__file__).parent / "02_feature_engineering"))
from feature_engineering import main as feature_engineering_main  # type: ignore

# Add the model run directory to the path for clean imports
sys.path.append(str(Path(__file__).parent / "03_model_run"))
from train import main as train_main  # type: ignore

# Constant defining the default run folder name
DEFAULT_RUN_FOLDER_NAME = "run_001_initial_minimal_dqn_test"

def normalize_model_params(model_params: dict) -> dict:
    """
    Normalizes step-based hyperparameters in a model_params dictionary
    based on the number of parallel environments (n_envs).
    This ensures that training and evaluation cadences are consistent
    regardless of whether the run is vectorized.
    Also calculates the final n_eval_episodes.

    The function modifies the dictionary in-place and also returns it.
    """
    # Get n_envs, default to 1 if not specified for backward compatibility
    training_params = model_params.get("training", {})
    n_envs = training_params.get("n_envs", 1)

    if n_envs <= 1:
        # No normalization needed if not vectorized
        return model_params
    
    print(f"Normalizing step-based frequencies for n_envs={n_envs}.")

    def normalize_freq(value: int, n_envs: int) -> int:
        """Adjusts a frequency by dividing by n_envs, ensuring it's at least 1."""
        if n_envs <= 1:
            return value
        return max(1, round(value / n_envs))

    # Normalize parameters in the 'training' section
    if "save_freq" in training_params:
        original_save_freq = training_params["save_freq"]
        training_params["save_freq"] = normalize_freq(original_save_freq, n_envs)
        print(f"Normalized save_freq from {original_save_freq} to {training_params['save_freq']}")

    if "eval_freq" in training_params:
        original_eval_freq = training_params["eval_freq"]
        training_params["eval_freq"] = normalize_freq(original_eval_freq, n_envs)
        print(f"Normalized eval_freq from {original_eval_freq} to {training_params['eval_freq']}")
        

    # Normalize algorithm-specific parameters in the 'sb3_params' section
    sb3_params = model_params.get("sb3_params", {})
    algo = model_params.get("algorithm", {}).get("name", "").upper()

    if "learning_starts" in sb3_params:
        original_learning_starts = sb3_params["learning_starts"]
        sb3_params["learning_starts"] = normalize_freq(original_learning_starts, n_envs)
        print(f"Normalized learning_starts from {original_learning_starts} to {sb3_params['learning_starts']}")
        
    if algo == 'PPO' and "n_steps" in sb3_params:
        original_n_steps = sb3_params["n_steps"]
        sb3_params["n_steps"] = normalize_freq(original_n_steps, n_envs)
        print(f"Normalized n_steps from {original_n_steps} to {sb3_params['n_steps']}")
        
    if algo == 'DQN' and "target_update_interval" in sb3_params:
        original_target_update_interval = sb3_params["target_update_interval"]
        sb3_params["target_update_interval"] = normalize_freq(original_target_update_interval, n_envs)
        print(f"Normalized target_update_interval from {original_target_update_interval} to {sb3_params['target_update_interval']}")
    
    return model_params

def load_model_params(run_folder_name: str) -> dict:
    """
    Load the model parameters from model_params.json in the specified run folder
    
    Parameters:
    - run_folder_name: Name of the run folder containing the configuration
    
    Returns:
    - Model parameters dictionary containing run configuration
    """
    project_root = Path(__file__).parent
    model_params_path = project_root / "runs" / run_folder_name / "model_params.json"
    
    if not model_params_path.exists():
        raise FileNotFoundError(f"Model parameters file not found: {model_params_path}")
    
    with open(model_params_path, 'r') as f:
        model_params = json.load(f)
    
    return model_params

def find_latest_checkpoint(run_folder_name: str) -> str:
    """
    Find the latest checkpoint in the run folder's checkpoints directory.
    
    Parameters:
    - run_folder_name: Name of the run folder containing configurations
    
    Returns:
    - Path to the latest checkpoint file
    
    Raises:
    - FileNotFoundError: If no checkpoints are found
    """
    project_root = Path(__file__).parent
    checkpoints_dir = project_root / "runs" / run_folder_name / "results" / "checkpoints"
    
    if not checkpoints_dir.exists():
        raise FileNotFoundError(f"Checkpoints directory not found: {checkpoints_dir}")
    
    # Find all checkpoint files matching the pattern
    checkpoint_files = list(checkpoints_dir.glob("model_checkpoint_*_steps.zip"))
    
    if not checkpoint_files:
        raise FileNotFoundError(f"No checkpoint files found in: {checkpoints_dir}")
    
    # Sort by step number (extract number from filename)
    def extract_steps(filepath: Path) -> int:
        # Extract number from "model_checkpoint_XXXXX_steps.zip"
        match = re.search(r"model_checkpoint_(\d+)_steps", filepath.name)
        if match:
            return int(match.group(1))
        return 0
    
    latest_checkpoint = max(checkpoint_files, key=extract_steps)
    latest_steps = extract_steps(latest_checkpoint)
    
    print(f"Found latest checkpoint: {latest_checkpoint.name} ({latest_steps:,} steps)")
    return str(latest_checkpoint)

def run_model_training(run_folder_name: str, use_wandb: bool = True, resume: bool = False):
    """
    Execute the model training pipeline with optional W&B tracking and checkpoint resuming.
    
    Parameters:
    - run_folder_name: Name of the run folder containing configurations
    - use_wandb: Whether to use Weights & Biases tracking
    - resume: Whether to resume from the latest checkpoint
    """
    print(f"Starting model training with run folder: {run_folder_name}")
    
    # Get the full path to the run folder
    project_root = Path(__file__).parent
    run_folder_path = project_root / "runs" / run_folder_name
    
    # Check if model_params.json exists
    model_params_path = run_folder_path / "model_params_normalized.json"
    if not model_params_path.exists():
        raise FileNotFoundError(f"Model parameters file not found: {model_params_path}")
    
    # Handle checkpoint resuming
    checkpoint_path = None
    if resume:
        try:
            checkpoint_path = find_latest_checkpoint(run_folder_name)
            print(f"Resuming training from checkpoint: {Path(checkpoint_path).name}")
        except FileNotFoundError as e:
            print(f"Resume requested but no checkpoints found: {e}")
            print("Starting fresh training instead...")
    
    # Use W&B version if available and requested
    if use_wandb:
        
        # Check for W&B environment variables
        # This allows the script to detect W&B settings if run in a W&B environment
        group = os.getenv("WANDB_GROUP")
        job_type = os.getenv("WANDB_JOB_TYPE")
        run_name = os.getenv("WANDB_RUN_NAME")

        if group:
            print(f"Detected W&B Group from environment: {group}")
        if job_type:
            print(f"Detected W&B Job Type from environment: {job_type}")
        if run_name:
            print(f"Detected W&B Run Name from environment: {run_name}")
        
        print("Using Weights & Biases for advanced tracking!")
        result = train_main(
            run_folder_name=str(run_folder_path),
            config_file_name="model_params_normalized.json",
            use_wandb=True,
            checkpoint_path=checkpoint_path,
            wandb_group=group,
            wandb_job_type=job_type,
            wandb_run_name=run_name
        )
    else:
        print("Using local model run without W&B tracking.")
        result = train_main(str(run_folder_path), "model_params_normalized.json", use_wandb=False, checkpoint_path=checkpoint_path)
    return result

def start_b2_sync_and_wait(initial_only: bool = False) -> B2SyncHandler:
    """
    Start B2 synchronization and wait for initial sync to complete.
    
    Returns:
        B2SyncHandler: The initialized and started sync handler
    """
    print("Initializing B2 cloud synchronization...")
    
    # Initialize B2 sync handler
    project_root = Path(__file__).parent
    runs_folder = project_root / "runs"
    sync_handler = B2SyncHandler(local_runs_folder=str(runs_folder), quiet=True)
    
    # Start synchronization in background
    sync_handler.start_sync(initial_only)
    
    print("Downloading run folders from B2 cloud storage...")
    print("   This may take a moment for the initial sync...")
    
    # Wait for initial sync to complete with progress updates
    dots = 0
    while not sync_handler.is_initial_sync_complete():
        time.sleep(2)
        
        # Show progress dots
        dots = (dots + 1) % 4
        progress_text = "   Syncing" + "." * dots + " " * (3 - dots)
        
        # Get sync progress
        progress = sync_handler.get_sync_progress()
        if progress['remote_runs'] > 0:
            progress_text += f" [{progress['local_runs']}/{progress['remote_runs']} runs]"
        
        print(f"\r{progress_text}", end="", flush=True)
    
    print("\rInitial B2 sync completed!" + " " * 30)  # Clear the line
    return sync_handler

def get_available_runs() -> list:
    """
    Get all available run folders in the runs directory.
    
    Returns:
        List of tuples (run_number, full_folder_name) sorted by run number
    """
    project_root = Path(__file__).parent
    runs_folder = project_root / "runs"
    
    if not runs_folder.exists():
        return []
    
    runs = []
    for folder in runs_folder.iterdir():
        if folder.is_dir() and folder.name.startswith('run_') and folder.name != 'run_recipe':
            # Extract run number using regex
            match = re.match(r'run_(\d{3})_(.+)', folder.name)
            if match:
                run_number = int(match.group(1))
                runs.append((run_number, folder.name))
    
    # Sort by run number
    runs.sort(key=lambda x: x[0])
    return runs

def display_available_runs(runs: list):
    """
    Display available runs to the user.
    
    Parameters:
        runs: List of tuples (run_number, full_folder_name)
    """
    print("\n" + "="*60)
    print("AVAILABLE RUNS")
    print("="*60)
    
    if not runs:
        print("No run folders found.")
        return
    
    for run_number, folder_name in runs:
        # Extract suffix (everything after run_XXX_)
        suffix = folder_name[8:]  # Remove "run_XXX_" prefix
        print(f"  {run_number:3d}: {suffix}")
    
    print("="*60)

def get_user_choice(runs: list) -> tuple:
    """
    Get user's choice of run number and flags.
    
    Parameters:
        runs: List of available runs
        
    Returns:
        Tuple of (run_folder_name, use_wandb, resume)
    """
    if not runs:
        raise ValueError("No runs available for selection")
    
    # Create lookup dictionary
    run_lookup = {run_number: folder_name for run_number, folder_name in runs}
    
    while True:
        print(f"\nSelect a run number (1-{max(run_lookup.keys())}) and optional flags:")
        print("Format: <run_number> [--no-wandb] [--resume]")
        print("Example: 1 --resume")
        print("Example: 3 --no-wandb")
        print("Example: 5")
        
        user_input = input("\nYour choice: ").strip()
        
        if not user_input:
            print("❌ Please enter a run number.")
            continue
        
        # Parse input
        parts = user_input.split()
        
        try:
            run_number = int(parts[0])
        except ValueError:
            print("❌ Please enter a valid run number.")
            continue
        
        if run_number not in run_lookup:
            print(f"❌ Run number {run_number} not found. Available: {list(run_lookup.keys())}")
            continue
        
        # Parse flags
        use_wandb = "--no-wandb" not in parts
        resume = "--resume" in parts
        
        run_folder_name = run_lookup[run_number]
        
        # Confirm selection
        print(f"\n📁 Selected: {run_folder_name}")
        print(f"🔬 W&B tracking: {'Enabled' if use_wandb else 'Disabled'}")
        print(f"🔄 Resume mode: {'Enabled' if resume else 'Disabled'}")
        
        confirm = input("\nConfirm selection? (y/n): ").strip().lower()
        if confirm in ['y', 'yes']:
            return run_folder_name, use_wandb, resume
        
        print("Selection cancelled, please choose again.\n")

def run_pipeline(run_folder_name: str, use_wandb: bool = True, resume: bool = False, skip_feature_engineering: bool = False):
    """
    Main orchestration function with W&B support and checkpoint resuming.
    
    Args:
        use_wandb: Whether to use Weights & Biases for experiment tracking
        run_folder_name: Name of the run folder containing configurations
        resume: Whether to resume training from the latest checkpoint
    """
    try:
        print(f"Starting orchestrated run with folder: {run_folder_name}")
        if resume:
            print("Resume mode enabled - will attempt to continue from latest checkpoint")
        if skip_feature_engineering:
            print("Skipping feature engineering as requested by caller.")
        
        # Load model parameters (which now includes run configuration)
        print("Loading model parameters and run configuration...")
        model_params = load_model_params(run_folder_name)

        print("Normalizing model parameters for vectorized environments...")
        model_params = normalize_model_params(model_params)
        
        # Save the normalized config
        debug_config_path = Path(__file__).parent / "runs" / run_folder_name / "model_params_normalized.json"
        with open(debug_config_path, 'w') as f:
            json.dump(model_params, f, indent=4)

        data_folder_name = model_params.get("data_folder_name")
        if not data_folder_name:
            raise ValueError("data_folder_name not found in model parameters")
        
        standardize = model_params.get("standardize_features", False)
        if standardize:
            print("Standardizing features as per configuration")
        else:
            print("Skipping feature standardization as per configuration or default")
        
        split = model_params.get("split")
        if not split:
            raise ValueError("Split configuration not found in model parameters")
        
        print(f"Run name: {model_params.get('run_name', 'No name provided')}")
        print(f"Data folder: {data_folder_name}")
        
        # Execute feature engineering only if not resuming and not skipped
        if not resume and not skip_feature_engineering:
            # Execute feature engineering
            print("\n" + "="*50)
            print("STARTING FEATURE ENGINEERING")
            print("="*50)
            print(f"Run folder: {run_folder_name}; Data folder: {data_folder_name}")
            feature_engineering_main(data_folder_name=data_folder_name, run_folder_name=run_folder_name, standardize=standardize, split=split)
            print("\n" + "="*50)
            print("FEATURE ENGINEERING COMPLETED")
            print("="*50)
        else:
            print("\n" + "="*50)
            print("SKIPPING FEATURE ENGINEERING")
            print("="*50)

        print("\n" + "="*50)
        print("STARTING MODEL RUN")
        print("="*50)
        
        # Execute model run with W&B and optional resume
        model_result = run_model_training(run_folder_name, use_wandb=use_wandb, resume=resume)
        
        print("\n" + "="*50)
        print("MODEL RUN COMPLETED")
        print("="*50)
        # Print final results
        print("\nPipeline Results:")
        
        if model_result and model_result.get('success', False):
            print(f"  Model saved to: {model_result.get('model_path', 'Unknown')}")
            print(f"  Training algorithm: {model_result.get('algorithm', 'Unknown')}")
            print(f"  Total timesteps: {model_result.get('total_timesteps', 'Unknown'):,}")
            
            # Show W&B link if available
            if model_result.get('wandb_url'):
                print(f"  W&B Dashboard: {model_result['wandb_url']}")
            # Make sure to print the final score for the sweep coordinator to capture
            best_score = model_result.get('best_validation_score')
            if best_score is not None:
                # This is the structured output the sweep coordinator will look for
                print(f"FINAL_VALIDATION_SCORE_PER_STEP: {best_score}")
        return model_result
        
    except Exception as e:
        print(f"Error in orchestrated run: {e}")
        raise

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

def signal_handler(sig, frame, profiler, output_path):
    """Signal handler to save profiler data before exiting."""
    print(f"Signal {sig} received. Saving profiler data...")
    if profiler:
        profiler.disable()
        try:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            profiler.dump_stats(str(output_path))
            print(f"Profiler data saved to: {output_path}")
            print_profiler_instructions(output_path)
        except Exception as e:
            print(f"Error saving profiler data: {e}", file=sys.stderr)
    sys.exit(0)

def main():
    """
    Interactive command line tool main function.
    Handles B2 sync, run selection, and pipeline execution.
    """
    parser = argparse.ArgumentParser(description="Household Battery RL Training Pipeline")
    parser.add_argument("--run-folder", type=str, help="Specify a run folder to execute directly (non-interactive).")
    parser.add_argument("--no-wandb", action="store_true", help="Disable W&B tracking.")
    parser.add_argument("--resume", action="store_true", help="Resume training from latest checkpoint.")
    parser.add_argument("--skip-feature-engineering", action="store_true", help="Force skipping of the feature engineering step.")
    parser.add_argument("--profile", action="store_true", help="Enable cProfile for this run.")
    args = parser.parse_args()

    profiler = None
    if args.profile:
        print("--- PROFILING ENABLED for start_run.py ---")
        profiler = cProfile.Profile()
        
        if args.run_folder:
            # Define profile output path within the run's results directory
            run_folder_path = Path.cwd() / "runs" / args.run_folder
            profile_output_path = run_folder_path / "results" / "performance_profile.prof"
            
            # Setup signal handler to save profile on interrupt
            def create_signal_handler(profiler, output_path):
                def handler(sig, frame):
                    signal_handler(sig, frame, profiler, output_path)
                return handler
            
            handler = create_signal_handler(profiler, profile_output_path)
            signal.signal(signal.SIGINT, handler)
            signal.signal(signal.SIGTERM, handler)
        else:
            print("Warning: Profiling in interactive mode does not support saving on interrupt.")

    try:
        if profiler:
            profiler.enable()

        if args.run_folder:
            # Non-interactive mode (used by sweeps)
            run_pipeline(
                run_folder_name=args.run_folder,
                use_wandb=not args.no_wandb,
                resume=args.resume,
                skip_feature_engineering=args.skip_feature_engineering
            )
        else:
            # Interactive mode
            print("🚀 Household Battery RL Training Pipeline")
            print("=========================================")
            sync_handler = start_b2_sync_and_wait()
            try:
                available_runs = get_available_runs()
                display_available_runs(available_runs)
                run_folder_name, use_wandb, resume = get_user_choice(available_runs)
                run_pipeline(run_folder_name, use_wandb, resume)
            except KeyboardInterrupt:
                print("\nOperation cancelled by user.")
            except Exception as e:
                print(f"\nAn error occurred: {e}")
            finally:
                sync_handler.stop_sync()
    
    finally:
        if profiler:
            profiler.disable()
            if args.run_folder:
                # This is the same path as in the signal handler.
                run_folder_path = Path.cwd() / "runs" / args.run_folder
                profile_output_path = run_folder_path / "results" / "performance_profile.prof"
                profile_output_path.parent.mkdir(parents=True, exist_ok=True)
                
                print(f"--- SAVING PROFILER STATS (NORMAL EXIT) to {profile_output_path} ---")
                profiler.dump_stats(str(profile_output_path))
                
                # Print stats to console
                ps = pstats.Stats(str(profile_output_path)).sort_stats('cumulative')
                print("=" * 60)
                print(f"TOP 30 PROFILED FUNCTIONS for {args.run_folder}")
                print("=" * 60)
                ps.print_stats(30)
                print_profiler_instructions(profile_output_path)

if __name__ == "__main__":
    main()