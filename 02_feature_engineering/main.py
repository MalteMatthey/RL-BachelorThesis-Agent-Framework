import json
import sys
import pandas as pd
from pathlib import Path
from typing import Optional

# Add the project root to the path so we can import from utility
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from utility.b2_handler import B2Handler
from pipeline import FeaturePipeline

# Constant defining the folder name to look for
DATA_FOLDER_NAME = "estonia2023_household_id_2_001"

def load_parquet_from_folder(folder_path: Path) -> Optional[pd.DataFrame]:
    """
    Load parquet file(s) from a folder and return as DataFrame.
    
    Parameters:
    - folder_path: Path to the folder containing parquet files
    
    Returns:
    - DataFrame with the loaded data, or None if no parquet files found
    """
    parquet_files = list(folder_path.glob("*.parquet"))
    
    if not parquet_files:
        print(f"No parquet files found in {folder_path}")
        return None
    
    # Only load the first parquet file found
    if len(parquet_files) > 1:
        print(f"Multiple parquet files found in {folder_path}, loading the first one: {parquet_files[0]}")
    else:
        print(f"Loading parquet file: {parquet_files[0]}")
    return pd.read_parquet(parquet_files[0])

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
    data_dir = project_root / "data"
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

def load_config() -> dict:
    """
    Load the feature engineering configuration from feature_recipe.json
    
    Returns:
    - Configuration dictionary
    """
    project_root = Path(__file__).parent.parent
    config_path = project_root / "feature_recipe.json"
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

def main():
    """
    Main function that:
    1. Ensures the data folder exists (downloads from B2 if needed)
    2. Loads parquet file(s) into a DataFrame
    3. Runs the feature engineering pipeline
    4. Returns the processed DataFrame
    """
    try:
        print(f"Starting feature engineering pipeline for folder: {DATA_FOLDER_NAME}")
        
        # Ensure data folder exists locally
        data_folder_path = ensure_data_folder_exists(DATA_FOLDER_NAME)
        
        # Load parquet file(s) into DataFrame
        print("Loading parquet data...")
        df = load_parquet_from_folder(data_folder_path)
        
        if df is None:
            raise ValueError("Failed to load data from parquet files")
        
        print(f"Loaded DataFrame with shape: {df.shape}")
        # print("DataFrame columns:", list(df.columns))
        # Load configuration
        print("Loading feature engineering configuration...")
        config = load_config()
        
        # Load household configuration
        print("Loading household configuration...")
        household_config = load_household_config(data_folder_path)
        
        # Initialize and run feature pipeline
        print("Running feature engineering pipeline...")
        pipeline = FeaturePipeline(config, household_config)
        processed_df = pipeline.run(df)
        
        print(f"Feature engineering completed. Final DataFrame shape: {processed_df.shape}")
        # print("Final DataFrame columns:", list(processed_df.columns))

        # save to parquet file
        output_file = data_folder_path / "processed_features.parquet"
        print(f"Saving processed DataFrame to: {output_file}")
        processed_df.to_parquet(output_file, index=False, engine='pyarrow')
        print("Processed DataFrame saved successfully.")
        
        return processed_df
        
    except Exception as e:
        print(f"Error in main pipeline: {e}")
        raise

if __name__ == "__main__":
    result_df = main()
    print("Pipeline execution completed successfully!")