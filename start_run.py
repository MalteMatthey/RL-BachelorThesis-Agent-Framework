"""
Orchestration script for the household battery RL training pipeline.

Usage:
    python start_run.py [run_folder_name] [--no-wandb] [--resume]

Options:
    run_folder_name: Name of the run folder (default: run_001_initial_minimal_dqn_test)
    --no-wandb: Disable Weights & Biases tracking
    --resume: Resume training from the latest checkpoint in run_folder/results/checkpoints/
              When using --resume, feature engineering is skipped and training continues
              from the latest model_checkpoint_XXXXX_steps.zip file found.

Examples:
    python start_run.py                           # Run default folder with W&B
    python start_run.py run_002_ppo_test          # Run specific folder with W&B
    python start_run.py run_001 --no-wandb        # Run without W&B tracking
    python start_run.py run_001 --resume          # Resume from latest checkpoint
    python start_run.py run_001 --resume --no-wandb  # Resume without W&B
"""
import json
import sys
from pathlib import Path

# Add the feature engineering directory to the path for clean imports
sys.path.append(str(Path(__file__).parent / "02_feature_engineering"))
from feature_engineering import main as feature_engineering_main

# Add the model run directory to the path for clean imports
sys.path.append(str(Path(__file__).parent / "03_model_run"))
from train import main as train_main

# Constant defining the default run folder name
DEFAULT_RUN_FOLDER_NAME = "run_001_initial_minimal_dqn_test"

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

def run_feature_engineering(run_folder_name: str, data_folder_name: str):
    """
    Execute the feature engineering pipeline with the specified parameters
    
    Parameters:
    - run_folder_name: Name of the run folder containing configurations
    - data_folder_name: Name of the data folder to process
    """
    print(f"Starting feature engineering with run folder: {run_folder_name}")
    print(f"Data folder: {data_folder_name}")
    
    # Call the feature engineering main function directly
    result = feature_engineering_main(data_folder_name=data_folder_name, run_folder_name=run_folder_name)
    
    return result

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
        filename = filepath.stem  # Remove .zip extension
        parts = filename.split("_")
        for i, part in enumerate(parts):
            if part.isdigit() and i + 1 < len(parts) and parts[i + 1] == "steps":
                return int(part)
        return 0
    
    latest_checkpoint = max(checkpoint_files, key=extract_steps)
    latest_steps = extract_steps(latest_checkpoint)
    
    print(f"📂 Found latest checkpoint: {latest_checkpoint.name} ({latest_steps:,} steps)")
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
    model_params_path = run_folder_path / "model_params.json"
    if not model_params_path.exists():
        raise FileNotFoundError(f"Model parameters file not found: {model_params_path}")
    
    # Handle checkpoint resuming
    checkpoint_path = None
    if resume:
        try:
            checkpoint_path = find_latest_checkpoint(run_folder_name)
            print(f"🔄 Resuming training from checkpoint: {Path(checkpoint_path).name}")
        except FileNotFoundError as e:
            print(f"❌ Resume requested but no checkpoints found: {e}")
            print("Starting fresh training instead...")
    
    # Use W&B version if available and requested
    if use_wandb:
        print("🚀 Using Weights & Biases for advanced tracking!")
        result = train_main(str(run_folder_path), "model_params.json", use_wandb=True, checkpoint_path=checkpoint_path)
    else:
        print("Using local model run without W&B tracking.")
        result = train_main(str(run_folder_path), "model_params.json", use_wandb=False, checkpoint_path=checkpoint_path)
    
    return result

def main(use_wandb: bool = True, run_folder_name: str = DEFAULT_RUN_FOLDER_NAME, resume: bool = False):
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
            print("🔄 Resume mode enabled - will attempt to continue from latest checkpoint")
        
        # Load model parameters (which now includes run configuration)
        print("Loading model parameters and run configuration...")
        model_params = load_model_params(run_folder_name)
        
        data_folder_name = model_params.get("data_folder_name")
        if not data_folder_name:
            raise ValueError("data_folder_name not found in model parameters")
        
        print(f"Run name: {model_params.get('run_name', 'No name provided')}")
        print(f"Data folder: {data_folder_name}")
          # Skip feature engineering if resuming (features should already exist)
        if not resume:
            # Execute feature engineering
            print("\n" + "="*50)
            print("STARTING FEATURE ENGINEERING")
            print("="*50)
            
            run_feature_engineering(run_folder_name, data_folder_name)
            print("\n" + "="*50)
            print("FEATURE ENGINEERING COMPLETED")
            print("="*50)
        else:
            print("\n" + "="*50)
            print("SKIPPING FEATURE ENGINEERING (RESUME MODE)")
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
                print(f"  📊 W&B Dashboard: {model_result['wandb_url']}")
        
        return model_result
        
    except Exception as e:
        print(f"Error in orchestrated run: {e}")
        raise

if __name__ == "__main__":
    # Check for command line arguments
    use_wandb = "--no-wandb" not in sys.argv
    resume = "--resume" in sys.argv

    # Accept run folder name as an argument (first non-flag argument)
    run_folder_name = None
    for arg in sys.argv[1:]:
        if not arg.startswith("--"):
            run_folder_name = arg
            break
    if run_folder_name is None:
        run_folder_name = DEFAULT_RUN_FOLDER_NAME
    
    main(use_wandb=use_wandb, run_folder_name=run_folder_name, resume=resume)
    print("All pipeline steps completed successfully!")