import json
import sys
from pathlib import Path

# Add the feature engineering directory to the path for clean imports
sys.path.append(str(Path(__file__).parent / "02_feature_engineering"))
from feature_engineering import main as feature_engineering_main

sys.path.append(str(Path(__file__).parent / "03_model_run"))
from model_run import main as model_run_main

# Constant defining the run folder name
RUN_FOLDER_NAME = "run_001_initial_minimal_dqn_test"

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

def run_model_run(run_folder_name: str):
    """
    Execute the model run with the specified run folder

    Parameters:
    - run_folder_name: Name of the run folder containing configurations
    """
    print(f"Starting model run with run folder: {run_folder_name}")

    # Call the model run main function directly
    model_run_main(run_folder_name=run_folder_name)

def main():
    """
    Main orchestration function that:
    1. Loads the run configuration
    2. Executes feature engineering with the configured data folder
    3. Prepares for model run (future implementation)
    """
    try:
        print(f"Starting orchestrated run with folder: {RUN_FOLDER_NAME}")
        
        # Load run configuration
        print("Loading run configuration...")
        run_config = load_run_config(RUN_FOLDER_NAME)
        
        data_folder_name = run_config.get("data_folder_name")
        if not data_folder_name:
            raise ValueError("data_folder_name not found in run configuration")
        
        print(f"Run description: {run_config.get('description', 'No description provided')}")
        
        # Execute feature engineering
        print("\n" + "="*50)
        print("STARTING FEATURE ENGINEERING")
        print("="*50)
        
        run_feature_engineering(RUN_FOLDER_NAME, data_folder_name)
        
        print("\n" + "="*50)
        print("FEATURE ENGINEERING COMPLETED")
        print("="*50)

        print("\n" + "="*50)
        print("STARTING MODEL RUN")
        print("="*50)
        
        run_model_run(RUN_FOLDER_NAME)
        
        print("\n" + "="*50)
        print("MODEL RUN COMPLETED")
        print("="*50)
        
    except Exception as e:
        print(f"Error in orchestrated run: {e}")
        raise

if __name__ == "__main__":
    main()
    print("All pipeline steps completed successfully!")