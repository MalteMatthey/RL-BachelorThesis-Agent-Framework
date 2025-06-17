"""
JSON to Parquet Converter Utility Class for Household Data API
"""

import json
import pandas as pd
from pathlib import Path
from typing import Dict, List, Any, Union
import numpy as np


class JsonToParquetConverter:
    """
    A utility class for converting nested JSON data to flattened Parquet format.
    
    This class is specifically designed for weather forecast data with nested structures
    that need to be flattened into a tabular format suitable for Parquet storage.
    """
    
    def __init__(self, verbose: bool = True):
        """
        Initialize the converter.
        
        Args:
            verbose: Whether to print progress messages during conversion
        """
        self.verbose = verbose
    
    def _log(self, message: str):
        """Log a message if verbose mode is enabled."""
        if self.verbose:
            print(message)
            
    def _flatten_forecasts(self, forecasts: List[Dict]) -> Dict[str, Any]:
        """
        Flatten forecast data into separate columns for each time step and weather variable.
        
        Args:
            forecasts: List of forecast dictionaries
            
        Returns:
            Dictionary with flattened forecast data
        """
        flattened = {}
          # Limit forecast horizon to avoid null values
        # Since forecast runs happen every 24h at 00 UTC, use 167-24=143 hours
        # This ensures even 24h old forecasts still have complete data
        MAX_FORECAST_HOURS = 144  # 168 - 24 = 144 hours to avoid null values (6 days instead of 7)
        
        # Get all unique weather variables from the first forecast
        # Filter out non-numerical fields like 'conditions'
        if forecasts:
            weather_vars = [key for key in forecasts[0].keys() 
                          if key not in ['forecast_run', 'target_time', 'conditions', 'sunrise', 'sunset']]
            
            # Create columns for each weather variable at each forecast hour
            # Only process up to MAX_FORECAST_HOURS to avoid null values
            max_hours = min(len(forecasts), MAX_FORECAST_HOURS)
            for i in range(max_hours):
                forecast = forecasts[i]
                hour = i + 1  # Hour ahead (1, 2, 3, etc.)
                for var in weather_vars:
                    column_name = f"forecast_h{hour:02d}_{var}"
                    flattened[column_name] = forecast.get(var, np.nan)
        
        return flattened
    
    def _flatten_day_ahead_prices(self, prices: List[Dict]) -> Dict[str, Any]:
        """
        Flatten day-ahead electricity price data into separate columns for each hour.
        
        Args:
            prices: List of price dictionaries
            
        Returns:
            Dictionary with flattened price data
        """
        flattened = {}
        
        if prices:
            price_vars = [key for key in prices[0].keys() if key != 'time']
            
            # Create columns for each price variable at each hour
            for i, price_data in enumerate(prices):
                hour = i  # Hour ahead (0, 1, 2, etc.)
                for var in price_vars:
                    column_name = f"price_h{hour:02d}_{var}"
                    flattened[column_name] = price_data.get(var, np.nan)
        
        return flattened
    
    def _flatten_record(self, record: Dict) -> Dict[str, Any]:
        """
        Flatten a single JSON record containing forecasts, prices, and observations.
        
        Args:
            record: Dictionary containing the record data
            
        Returns:
            Flattened dictionary
        """
        flattened_record = {}
        
        # Add timestamp and other scalar fields (observation data is already flat)
        # Filter out non-numerical fields like 'obs_conditions'
        for key, value in record.items():
            if (not isinstance(value, list) and 
                key not in ['forecasts', 'day_ahead_prices', 'obs_conditions', 'obs_sunrise', 'obs_sunset']):
                flattened_record[key] = value
        
        # Flatten forecasts
        if 'forecasts' in record and record['forecasts']:
            forecast_data = self._flatten_forecasts(record['forecasts'])
            flattened_record.update(forecast_data)
        
        # Flatten day-ahead prices
        if 'day_ahead_prices' in record and record['day_ahead_prices']:
            price_data = self._flatten_day_ahead_prices(record['day_ahead_prices'])
            flattened_record.update(price_data)
        
        return flattened_record
    
    def _print_statistics(self, df: pd.DataFrame):
        """Print statistics about the converted DataFrame."""
        self._log(f"Output shape: {df.shape}")
        self._log(f"Columns: {len(df.columns)}")
        
        # Display column breakdown
        self._log("\nColumn breakdown:")
        forecast_cols = [col for col in df.columns if col.startswith('forecast_')]
        price_cols = [col for col in df.columns if col.startswith('price_')]
        obs_cols = [col for col in df.columns if col.startswith('obs_') or col in ['pv_generation_kwh', 'load_consumption_kwh']]
        other_cols = [col for col in df.columns if col not in forecast_cols + price_cols + obs_cols]
        
        self._log(f"  - Forecast columns: {len(forecast_cols)}")
        self._log(f"  - Price columns: {len(price_cols)}")
        self._log(f"  - Observation columns: {len(obs_cols)}")
        self._log(f"  - Other columns: {len(other_cols)}")
    
    def convert_json_data_to_parquet(self, json_data: Union[List[Dict], Dict], output_file: str) -> pd.DataFrame:
        """
        Convert JSON data to flattened Parquet format.
        
        Args:
            json_data: JSON data as a list of dictionaries or a single dictionary
            output_file: Path to output Parquet file
            
        Returns:
            pandas DataFrame with flattened data
            
        Raises:
            ValueError: If json_data is not in expected format
        """
        # Ensure data is a list
        if isinstance(json_data, dict):
            data = [json_data]
        elif isinstance(json_data, list):
            data = json_data
        else:
            raise ValueError("Expected JSON data to be a dictionary or list of dictionaries")
        
        self._log(f"Processing {len(data)} records...")
        
        # Process each record
        flattened_records = []
        
        for i, record in enumerate(data):
            if i % 100 == 0 and len(data) > 100:
                self._log(f"Processing record {i+1}/{len(data)}")
            
            flattened_record = self._flatten_record(record)
            flattened_records.append(flattened_record)
        
        # Create DataFrame
        self._log("Creating DataFrame...")
        df = pd.DataFrame(flattened_records)
        
        # Convert timestamp to datetime if present
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        # Save to Parquet
        self._log(f"Saving to Parquet file: {output_file}")
        df.to_parquet(output_file, index=False, engine='pyarrow')
        
        # Print statistics
        self._log("Conversion complete!")
        self._print_statistics(df)
        
        return df
    
    def convert_json_file_to_parquet(self, input_file: str, output_file: str = None) -> pd.DataFrame:
        """
        Convert JSON file to flattened Parquet format.
        
        Args:
            input_file: Path to input JSON file
            output_file: Path to output Parquet file (optional, will be auto-generated if not provided)
            
        Returns:
            pandas DataFrame with flattened data
        """
        # Read JSON data
        self._log(f"Reading JSON file: {input_file}")
        with open(input_file, 'r', encoding='utf-8') as f:
            json_data = json.load(f)
        
        # Generate output filename if not provided
        if output_file is None:
            input_path = Path(input_file)
            output_file = input_path.with_suffix('.parquet')
        
        return self.convert_json_data_to_parquet(json_data, output_file)
