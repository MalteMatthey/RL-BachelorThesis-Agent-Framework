"""
Data Processing Manager for Household Data - Single File Output
Optimized for Deep RL training with one parquet file per household.
"""

import json
import tempfile
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Any
from pathlib import Path
import sys
import os
import re
from api_client import HouseholdAPIClient
from json_to_parquet_converter import JsonToParquetConverter

# Add the parent directory to sys.path to import from utility
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utility.b2_handler import B2Handler


class DataProcessor:
    """Manages the data processing workflow - creates single parquet file."""
    
    def __init__(self, api_client: HouseholdAPIClient, verbose: bool = True, upload_to_b2: bool = True):
        """
        Initialize the data processor.
        
        Args:
            api_client: API client instance
            verbose: Whether to print progress messages
            upload_to_b2: Whether to upload processed data to B2 storage
        """
        self.api_client = api_client
        self.verbose = verbose
        self.upload_to_b2 = upload_to_b2
        self.converter = JsonToParquetConverter(verbose=verbose)
        
        # Initialize B2Handler if upload is enabled
        if self.upload_to_b2:
            try:
                self.b2_handler = B2Handler()
            except Exception as e:
                self._log(f"Warning: Could not initialize B2 handler: {e}")
                self.upload_to_b2 = False
    
    def _log(self, message: str):
        """Log a message if verbose mode is enabled."""
        if self.verbose:
            print(f"[PROCESSOR] {message}")
    
    def _sanitize_folder_name(self, name: str) -> str:
        """
        Sanitize a household name for use in folder names.
        Removes or replaces characters that are not suitable for folder names.
        
        Args:
            name: The household name to sanitize
            
        Returns:
            Sanitized folder name
        """
        if not name:
            return ""
        
        # Replace spaces and special characters with underscores
        sanitized = re.sub(r'[^\w\-_]', '_', str(name))
        # Remove multiple consecutive underscores
        sanitized = re.sub(r'_+', '_', sanitized)
        # Remove leading/trailing underscores
        sanitized = sanitized.strip('_')
        # Limit length to reasonable size
        if len(sanitized) > 50:
            sanitized = sanitized[:50].rstrip('_')
        
        return sanitized.lower() if sanitized else "unnamed"
 
    def create_output_folder(self, household_id: int, household_name: str = None) -> Path:
        """
        Create output folder with household name and ID, plus incremental number in the data directory.
        Checks both local and B2 storage to avoid conflicts.
        
        Args:
            household_id: ID of the household
            household_name: Name of the household (optional, falls back to ID only)
            
        Returns:
            Path to the created folder
        """
        # Get the repository root (one level up from 01_data_preperation)
        repo_root = Path(__file__).parent.parent
        data_dir = repo_root / "raw_data"
        
        # Create data directory if it doesn't exist
        data_dir.mkdir(parents=True, exist_ok=True)
        
        # Create base name using household name if available
        if household_name:
            # Sanitize household name for folder naming
            sanitized_name = self._sanitize_folder_name(household_name)
            base_name = f"{sanitized_name}_household_id_{household_id}"
        else:
            base_name = f"household_id_{household_id}"
        counter = 1
        
        # Get existing folders from B2 if B2 upload is enabled
        existing_b2_folders = set()
        if self.upload_to_b2 and hasattr(self, 'b2_handler'):
            try:
                self._log("Checking existing folders in B2...")
                b2_files = self.b2_handler.list_files()
                # Extract folder names from B2 file paths
                for file_path in b2_files:
                    if f"{base_name}_" in file_path and "/" in file_path:
                        folder_part = file_path.split("/")[0]
                        if folder_part.startswith(f"{base_name}_"):
                            existing_b2_folders.add(folder_part)
                self._log(f"Found {len(existing_b2_folders)} existing folders in B2: {existing_b2_folders}")
            except Exception as e:
                self._log(f"Warning: Could not check B2 for existing folders: {e}")
        
        while True:
            folder_name = f"{base_name}_{counter:03d}"
            folder_path = data_dir / folder_name
            
            # Check both local and B2 existence
            local_exists = folder_path.exists()
            b2_exists = folder_name in existing_b2_folders
            
            if not local_exists and not b2_exists:
                folder_path.mkdir(parents=True, exist_ok=True)
                self._log(f"Created folder: {folder_path} (counter: {counter})")
                return folder_path
            
            if local_exists:
                self._log(f"Folder {folder_name} already exists locally, trying next number...")
            if b2_exists:
                self._log(f"Folder {folder_name} already exists in B2, trying next number...")
            
            counter += 1
    def save_config(self, folder_path: Path, household_metadata: Dict, location_metadata: Dict = None):
        """
        Save household configuration to household_config.json.
        
        Args:
            folder_path: Path to the output folder
            household_metadata: Household metadata from API
            location_metadata: Location metadata from API (optional)
        """
        config = {
            "household_info": {
                "household_id": household_metadata["household_id"],
                "location_id": household_metadata["location_id"],
                "name": household_metadata["name"],
                "enduser_price_formula": household_metadata["enduser_price_formula"],
                "enduser_feed_in_formula": household_metadata["enduser_feed_in_formula"]
            },
            "pv_configuration": {
                "pv_tilt": household_metadata["pv_tilt"],
                "pv_azimuth": household_metadata["pv_azimuth"],
                "pv_capacity_kw": household_metadata["pv_capacity_kw"],
                "pv_performance_ratio": household_metadata["pv_performance_ratio"],
                "pv_temp_model_key": household_metadata["pv_temp_model_key"],
                "pv_module_temp_coeff_power": household_metadata["pv_module_temp_coeff_power"]
            },
            "battery_configuration": {
                "battery_capacity_kwh": household_metadata["battery_capacity_kwh"],
                "battery_efficiency": household_metadata["battery_efficiency"],
                "battery_max_charge_power": household_metadata["battery_max_charge_power"],
                "battery_max_discharge_power": household_metadata["battery_max_discharge_power"]
            }
        }
        
        # Add location information if available
        if location_metadata:
            config["location_info"] = {
                "location_id": location_metadata["location_id"],
                "price_region_id": location_metadata["price_region_id"],
                "name": location_metadata["name"],
                "latitude": location_metadata["latitude"],
                "longitude": location_metadata["longitude"]
            }
        
        config_path = folder_path / "household_config.json"
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
        self._log(f"Saved configuration to: {config_path}")

    
    def upload_folder_to_b2(self, folder_path: Path) -> None:
        """
        Upload the entire output folder to B2 storage.
        
        Args:
            folder_path: Path to the folder to upload
        """
        if not self.upload_to_b2:
            self._log("B2 upload is disabled, skipping upload")
            return
            
        self._log(f"Starting B2 upload for folder: {folder_path}")
        
        try:
            # Use the folder name as the remote prefix to maintain structure
            folder_name = folder_path.name + "/"
            self._log(f"Uploading folder to B2 with prefix: {folder_name}")
            
            # Use B2Handler's upload_folder method for efficient upload
            self.b2_handler.upload_folder(folder_path, folder_name)
            
            self._log(f"Successfully uploaded folder {folder_path} to B2")
            
        except Exception as e:
            self._log(f"Error uploading folder to B2: {e}")
    
    def generate_weekly_ranges(self, start_date: datetime, end_date: datetime) -> List[Dict[str, Any]]:
        """
        Generate weekly date ranges for API requests.
        All data will be collected into a single parquet file.
        
        Args:
            start_date: Start date
            end_date: End date
            
        Returns:
            List of dictionaries with weekly ranges for API requests
        """
        weekly_ranges = []
        current_date = start_date
        
        while current_date < end_date:
            # Calculate end of week (max 7 days or end_date)
            week_end = min(current_date + timedelta(days=6, hours=23, minutes=59, seconds=59), end_date)
            
            weekly_ranges.append({
                'start': current_date.strftime('%Y-%m-%dT%H:%M:%SZ'),
                'end': week_end.strftime('%Y-%m-%dT%H:%M:%SZ')
            })
            
            # Move to next week
            current_date = week_end + timedelta(seconds=1)
        
        return weekly_ranges
    
    def process_household_data(self, household_id: int, start_time: str, end_time: str) -> Path:
        """
        Process all household data for the given time range.
        Creates ONE SINGLE parquet file with all data - optimal for RL training.
        
        Args:
            household_id: ID of the household
            start_time: Start time in UTC format
            end_time: End time in UTC format
            
        Returns:
            Path to the output folder
        """
        self._log(f"Starting data processing for household {household_id}")
        self._log(f"Time range: {start_time} to {end_time}")        # Get household metadata
        self._log("Fetching household metadata...")
        household_metadata = self.api_client.get_household_metadata(household_id)
        
        # Get location metadata using location_id from household metadata
        location_metadata = None
        if "location_id" in household_metadata:
            try:
                self._log(f"Fetching location metadata for location_id: {household_metadata['location_id']}")
                location_metadata = self.api_client.get_location_metadata(household_metadata["location_id"])
            except Exception as e:
                self._log(f"Warning: Could not fetch location metadata: {e}")
        
        # Create output folder using household name from metadata
        household_name = household_metadata.get("name", None)
        output_folder = self.create_output_folder(household_id, household_name)
        
        # Generate weekly date ranges for API requests
        start_date = datetime.fromisoformat(start_time.replace('Z', '+00:00'))
        end_date = datetime.fromisoformat(end_time.replace('Z', '+00:00'))
        weekly_ranges = self.generate_weekly_ranges(start_date, end_date)
        
        self._log(f"Generated {len(weekly_ranges)} weekly API request ranges")
        
        # Use temporary files to collect all data efficiently
        temp_files = []
        total_records = 0
        
        try:
            # Process each week and save to temporary parquet files
            for i, week_info in enumerate(weekly_ranges):
                self._log(f"Fetching data for week {i+1}/{len(weekly_ranges)}: {week_info['start']} to {week_info['end']}")
                
                # Fetch weekly data
                week_data = self.api_client.get_rl_agent_state(
                    household_id, 
                    week_info['start'], 
                    week_info['end']
                )
                
                if week_data:  # Only process if we have data
                    # Create temporary file for this week
                    temp_file = tempfile.NamedTemporaryFile(suffix='.parquet', delete=False)
                    temp_file.close()
                    temp_files.append(temp_file.name)
                    
                    # Convert to parquet immediately to avoid memory issues
                    self.converter.convert_json_data_to_parquet(week_data, temp_file.name)
                    total_records += len(week_data)
                    self._log(f"Saved {len(week_data)} records to temporary file (total so far: {total_records})")
            
            # Combine all temporary files into ONE SINGLE parquet file
            if temp_files:
                self._log(f"Combining {len(temp_files)} weekly files into household_data.parquet")
                
                # Read and combine all temporary parquet files
                dfs = []
                for temp_file in temp_files:
                    df = pd.read_parquet(temp_file, engine='pyarrow')
                    dfs.append(df)
                
                # Combine all dataframes
                self._log("Combining all dataframes...")
                combined_df = pd.concat(dfs, ignore_index=True)
                
                # Sort by timestamp if available for better locality
                if 'timestamp' in combined_df.columns:
                    self._log("Sorting by timestamp...")
                    combined_df = combined_df.sort_values('timestamp').reset_index(drop=True)
                
                # Save final single file
                final_path = output_folder / "household_data.parquet"
                self._log(f"Saving final dataset to {final_path}")
                combined_df.to_parquet(final_path, index=False, engine='pyarrow')
                
                self._log(f"SUCCESS! Saved {len(combined_df)} total records to single parquet file")
                self._log(f"File size: ~{final_path.stat().st_size / (1024*1024):.1f} MB")
                
            else:
                self._log("No data was retrieved from API")
                
        finally:
            # Clean up temporary files
            for temp_file in temp_files:
                try:
                    Path(temp_file).unlink()
                except Exception as e:
                    self._log(f"Warning: Could not delete temporary file {temp_file}: {e}")        # Save configuration
        self.save_config(output_folder, household_metadata, location_metadata)
        
        # Upload to B2 if enabled
        self.upload_folder_to_b2(output_folder)
        
        self._log(f"Data processing complete! Output saved to: {output_folder}")
        return output_folder
