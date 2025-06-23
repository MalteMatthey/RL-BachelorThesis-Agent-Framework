import json
import sys
import pandas as pd
import shutil
from pathlib import Path
from typing import Optional

# Add the project root to the path so we can import from utility
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from utility.b2_handler import B2Handler
from pipeline import FeaturePipeline

# Default constant defining the folder name to look for (can be overridden)
DEFAULT_DATA_FOLDER_NAME = "estonia2023_household_id_2_001"
DEFAULT_RUN_FOLDER_NAME = "run_recipe"

def load_parquet_from_folder(folder_path: Path) -> Optional[pd.DataFrame]:
    """
    Load 'household_data.parquet' from a folder and return as DataFrame.

    Parameters:
    - folder_path: Path to the folder containing 'household_data.parquet'

    Returns:
    - DataFrame with the loaded data, or None if the file is not found
    """
    parquet_file = folder_path / "household_data.parquet"

    if not parquet_file.exists():
        print(f"'household_data.parquet' not found in {folder_path}")
        return None

    print(f"Loading parquet file: {parquet_file}")
    return pd.read_parquet(parquet_file)

def ensure_data_folder_exists(data_folder_name: str) -> Path:
    """
    Ensure the data folder exists locally. If not, download it from B2 bucket.
    
    Parameters:
    - data_folder_name: Name of the folder to check/download
    
    Returns:
    - Path to the local data folder
    """
    # Define paths
    project_root = Path(__file__).parent.parent
    data_dir = project_root / "raw_data"
    local_folder_path = data_dir / data_folder_name
    
    # Check if folder exists and has parquet files
    if local_folder_path.exists():
        parquet_files = list(local_folder_path.glob("*.parquet"))
        if parquet_files:
            print(f"Data folder '{data_folder_name}' already exists with parquet files")
            return local_folder_path
        else:
            print(f"Data folder '{data_folder_name}' exists but contains no parquet files")
    else:
        print(f"Data folder '{data_folder_name}' not found locally")
    
    # Try to download from B2 bucket
    print(f"Attempting to download '{data_folder_name}' from B2 bucket...")
    
    try:
        b2_handler = B2Handler()
        
        # Add trailing slash to ensure we're looking for a folder
        remote_folder_prefix = f"{data_folder_name}/"
        
        # List files to check if the folder exists in B2
        files = b2_handler.list_files(remote_folder_prefix)
        if not files:
            raise ValueError(f"Folder '{data_folder_name}' not found in B2 bucket")
          # Download the folder
        b2_handler.download_folder(remote_folder_prefix, local_folder_path)
        
        # Verify download was successful
        parquet_files = list(local_folder_path.glob("*.parquet"))
        if not parquet_files:
            raise ValueError("Downloaded folder contains no parquet files")
        
        print(f"Successfully downloaded '{data_folder_name}' from B2 bucket")
        return local_folder_path
        
    except Exception as e:
        print(f"Error downloading from B2 bucket: {e}")
        raise

def load_config(run_folder_name: str = None) -> dict:
    """
    Load the feature engineering configuration from features.json
    
    Parameters:
    - run_folder_name: Name of the run folder containing features.json. 
                      If None, defaults to project root for backwards compatibility.
    
    Returns:
    - Configuration dictionary
    """
    project_root = Path(__file__).parent.parent
    
    if run_folder_name:
        # Load from run folder
        config_path = project_root / "runs" / run_folder_name / "features.json"
    else:
        # Default behavior - load from project root
        config_path = project_root / "features.json"
    
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    return config

def load_household_config(data_folder_path: Path) -> dict:
    """
    Load the household configuration from household_config.json in the data folder
    
    Parameters:
    - data_folder_path: Path to the data folder containing household_config.json
    
    Returns:
    - Household configuration dictionary
    """
    household_config_path = data_folder_path / "household_config.json"
    if not household_config_path.exists():
        raise FileNotFoundError(f"Household configuration file not found: {household_config_path}")
    
    with open(household_config_path, 'r') as f:
        household_config = json.load(f)
    
    return household_config

def main(data_folder_name: str = None, run_folder_name: str = None, standardize: bool = False, split: dict = {}) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Main function that:
    1. Ensures the data folder exists (downloads from B2 if needed)
    2. Loads parquet file(s) into a DataFrame
    3. Runs the feature engineering pipeline
    4. Returns the processed DataFrames (train & val, train, val, test)
    
    Parameters:
    - data_folder_name: Name of the data folder to process. If None, uses default.
    - run_folder_name: Name of the run folder containing configurations. If None, uses default.
    
    Returns:
    - Tuple of DataFrames: (train_val_combined_df, train_df, val_df, test_df)
    """
    # Use defaults if not provided
    if data_folder_name is None:
        data_folder_name = DEFAULT_DATA_FOLDER_NAME
    if run_folder_name is None:
        run_folder_name = DEFAULT_RUN_FOLDER_NAME
    
    try:
        print(f"Starting feature engineering pipeline for folder: {data_folder_name}")
        print(f"Using run configuration from: {run_folder_name}")
        
        # Ensure data folder exists locally
        data_folder_path = ensure_data_folder_exists(data_folder_name)
        
        # Load parquet file(s) into DataFrame
        print("Loading parquet data...")
        df = load_parquet_from_folder(data_folder_path)
        
        if df is None:
            raise ValueError("Failed to load data from parquet files")
        
        print(f"Loaded DataFrame with shape: {df.shape}")
        # print("DataFrame columns:", list(df.columns))
        # Load configuration
        print("Loading feature engineering configuration...")
        config = load_config(run_folder_name)
        # Load household configuration
        print("Loading household configuration...")
        household_config = load_household_config(data_folder_path)
        
        # Copy household_config.json to run folder
        print("Copying household configuration to run folder...")
        project_root = Path(__file__).parent.parent
        run_folder_path = project_root / "runs" / run_folder_name
        run_folder_path.mkdir(parents=True, exist_ok=True)  # Ensure run folder exists
        
        source_config_path = data_folder_path / "household_config.json"
        dest_config_path = run_folder_path / "household_config.json"
        shutil.copy2(source_config_path, dest_config_path)
        print(f"Household configuration copied to: {dest_config_path}")
        
        # Initialize and run feature pipeline
        print("Running feature engineering pipeline...")
        pipeline = FeaturePipeline(config, household_config)
        train_val_combined_df, train_df, val_df, test_df = pipeline.run(df, standardize, split)
        
        print(f"Feature engineering completed. Train: {train_df.shape}, Val: {val_df.shape}, Test: {test_df.shape}")

        # save to parquet files in the run folder
        project_root = Path(__file__).parent.parent
        run_folder_path = project_root / "runs" / run_folder_name
        output_train_val = run_folder_path / "processed_features_combined_train_val.parquet"
        output_train = run_folder_path / "processed_features_train.parquet"
        output_val = run_folder_path / "processed_features_val.parquet"
        output_test = run_folder_path / "processed_features_test.parquet"
        print(f"Saving processed DataFrames to: {output_train_val}, {output_train}, {output_val}, {output_test}")
        train_val_combined_df.to_parquet(output_train_val, index=False, engine='pyarrow')
        train_df.to_parquet(output_train, index=False, engine='pyarrow')
        val_df.to_parquet(output_val, index=False, engine='pyarrow')
        test_df.to_parquet(output_test, index=False, engine='pyarrow')
        print("Processed DataFrames saved successfully.")
        
        return train_val_combined_df, train_df, val_df, test_df
        
    except Exception as e:
        print(f"Error in main pipeline: {e}")
        raise

if __name__ == "__main__":
    result_df = main()
    print("Pipeline execution completed successfully!")