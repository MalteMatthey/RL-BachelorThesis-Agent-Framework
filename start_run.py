import json
import sys
from pathlib import Path

# Add the feature engineering directory to the path for clean imports
sys.path.append(str(Path(__file__).parent / "02_feature_engineering"))
from feature_engineering import main as feature_engineering_main

# Add the model run directory to the path for clean imports
sys.path.append(str(Path(__file__).parent / "03_model_run"))
from model_run import main as model_run_main
try:
    from model_run_wandb import main as model_run_wandb_main
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    print("W&B not available, falling back to standard training")

# Constant defining the default run folder name
DEFAULT_RUN_FOLDER_NAME = "run_001_initial_minimal_dqn_test"

def load_run_config(run_folder_name: str) -> dict:
    """
    Load the run configuration from run_config.json in the specified run folder
    
    Parameters:
    - run_folder_name: Name of the run folder containing the configuration
    
    Returns:
    - Run configuration dictionary
    """
    project_root = Path(__file__).parent
    run_config_path = project_root / "runs" / run_folder_name / "run_config.json"
    
    if not run_config_path.exists():
        raise FileNotFoundError(f"Run configuration file not found: {run_config_path}")
    
    with open(run_config_path, 'r') as f:
        run_config = json.load(f)
    
    return run_config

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

def run_model_training(run_folder_name: str, use_wandb: bool = True):
    """
    Execute the model training pipeline with optional W&B tracking.
    
    Parameters:
    - run_folder_name: Name of the run folder containing configurations
    - use_wandb: Whether to use Weights & Biases tracking
    """
    print(f"Starting model training with run folder: {run_folder_name}")
    
    # Get the full path to the run folder
    project_root = Path(__file__).parent
    run_folder_path = project_root / "runs" / run_folder_name
    
    # Check if model_params.json exists
    model_params_path = run_folder_path / "model_params.json"
    if not model_params_path.exists():
        raise FileNotFoundError(f"Model parameters file not found: {model_params_path}")
    
    # Use W&B version if available and requested
    if use_wandb and WANDB_AVAILABLE:
        print("🚀 Using Weights & Biases for advanced tracking!")
        result = model_run_wandb_main(str(run_folder_path), "model_params.json", use_wandb=True)
    else:
        if use_wandb:
            print("⚠️  W&B requested but not available, using standard training")
        result = model_run_main(str(run_folder_path), "model_params.json")
    
    return result

def main(use_wandb: bool = True, run_folder_name: str = DEFAULT_RUN_FOLDER_NAME):
    """
    Main orchestration function with W&B support.
    
    Args:
        use_wandb: Whether to use Weights & Biases for experiment tracking
        run_folder_name: Name of the run folder containing configurations
    """
    try:
        print(f"Starting orchestrated run with folder: {run_folder_name}")
        
        # Load run configuration
        print("Loading run configuration...")
        run_config = load_run_config(run_folder_name)
        
        data_folder_name = run_config.get("data_folder_name")
        if not data_folder_name:
            raise ValueError("data_folder_name not found in run configuration")
        
        print(f"Run description: {run_config.get('description', 'No description provided')}")
        
        # Execute feature engineering
        print("\n" + "="*50)
        print("STARTING FEATURE ENGINEERING")
        print("="*50)
        
        feature_result = run_feature_engineering(run_folder_name, data_folder_name)
        print("\n" + "="*50)
        print("FEATURE ENGINEERING COMPLETED")
        print("="*50)

        print("\n" + "="*50)
        print("STARTING MODEL RUN WITH ADVANCED TRACKING")
        print("="*50)
        
        # Execute model run with W&B
        model_result = run_model_training(run_folder_name, use_wandb=use_wandb)
        
        print("\n" + "="*50)
        print("MODEL RUN COMPLETED")
        print("="*50)
        # Print final results
        print("\nPipeline Results:")
        # Check if feature_result is a DataFrame (success) or None/error (failure)
        feature_success = feature_result is not None and hasattr(feature_result, 'shape')
        print(f"  Feature Engineering: {'✓ Success' if feature_success else '✗ Failed'}")
        print(f"  Model Training: {'✓ Success' if model_result and model_result.get('success', False) else '✗ Failed'}")
        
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
    # Accept run folder name as an argument (first non-flag argument)
    run_folder_name = None
    for arg in sys.argv[1:]:
        if not arg.startswith("--"):
            run_folder_name = arg
            break
    if run_folder_name is None:
        run_folder_name = DEFAULT_RUN_FOLDER_NAME
    main(use_wandb=use_wandb, run_folder_name=run_folder_name)
    print("All pipeline steps completed successfully!")