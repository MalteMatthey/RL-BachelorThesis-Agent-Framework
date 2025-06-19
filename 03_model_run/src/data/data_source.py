"""
Data source management for time series feature data.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Tuple
import logging

logger = logging.getLogger(__name__)

class DataSource:
    """
    Manages access to the time series feature data from parquet files.
    Provides methods to access data by timestep and handles data validation.
    """
    
    def __init__(self, path: Path):
        """
        Initialize the data source.
        
        Args:
            path: Path to the features parquet file
            
        Raises:
            FileNotFoundError: If the parquet file doesn't exist
            ValueError: If the data is invalid or missing required columns
        """
        self.path = path
        if not path.exists():
            raise FileNotFoundError(f"Features file not found: {path}")
        
        # Load the data
        try:
            self.data = pd.read_parquet(path)
        except Exception as e:
            raise ValueError(f"Failed to load parquet file: {e}")
        
        # Validate data
        self._validate_data()
        
        # Store metadata
        self.feature_names = self.data.columns.tolist()
        self.num_timesteps = len(self.data)
        self.current_index = 0
        
        logger.info(f"Loaded data with {self.num_timesteps} timesteps and {len(self.feature_names)} features")
        logger.info(f"All Features (required not part of state space): {self.feature_names}")
    
    def _validate_data(self) -> None:
        """
        Validate that the data contains required columns and is properly formatted.
        """
        # Columns for observation (what the agent sees)
        required_observation_columns = [
            'required_price_h00_calculated_price_eur_mwh',
            'required_price_h00_calculated_feed_in_eur_mwh',
            'required_pv_generation_kwh_lag_0.25h',
            'required_load_consumption_kwh_lag_0.25h'
        ]
        
        # Columns for ground truth (what actually happens)
        required_ground_truth_columns = [
            'required_pv_generation_kwh',
            'required_load_consumption_kwh'
        ]
        
        required_columns = required_observation_columns + required_ground_truth_columns
        
        missing_columns = [col for col in required_columns if col not in self.data.columns]
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}. "
                             "Ensure your dataset has both lagged columns for observations "
                             "and non-lagged (actual) columns for reward calculation.")
        
        # Check for NaN values in critical columns
        for col in required_columns:
            if self.data[col].isna().any():
                logger.warning(f"Found NaN values in column: {col}")
                # Fill NaN with forward fill then backward fill
                self.data[col] = self.data[col].ffill().bfill()
        
        # Ensure data is sorted by index (assuming index represents time)
        if not self.data.index.is_monotonic_increasing:
            logger.warning("Data index is not sorted, sorting by index")
            self.data = self.data.sort_index()
        
        # Validate data ranges
        if (self.data[['required_pv_generation_kwh_lag_0.25h', 'required_load_consumption_kwh_lag_0.25h']] < 0).any().any():
            logger.warning("Found negative PV generation or load consumption values")
    
    def get_timestep(self, index: int) -> Dict[str, float]:
        """
        Get data for a specific timestep.
        
        Args:
            index: The timestep index (0-based)
            
        Returns:
            Dictionary mapping feature names to values
            
        Raises:
            IndexError: If index is out of range
        """
        if not (0 <= index < self.num_timesteps):
            raise IndexError(f"Index {index} out of range [0, {self.num_timesteps})")
        
        row = self.data.iloc[index]
        return row.to_dict()
    
    def get_timestep_array(self, index: int) -> np.ndarray:
        """
        Get data for a specific timestep as numpy array.
        
        Args:
            index: The timestep index (0-based)
            
        Returns:
            Numpy array of feature values
            
        Raises:
            IndexError: If index is out of range
        """
        if not (0 <= index < self.num_timesteps):
            raise IndexError(f"Index {index} out of range [0, {self.num_timesteps})")
        
        return self.data.iloc[index].values
    
    def get_batch(self, start_index: int, length: int) -> pd.DataFrame:
        """
        Get a batch of consecutive timesteps.
        
        Args:
            start_index: Starting timestep index
            length: Number of timesteps to retrieve
            
        Returns:
            DataFrame with the requested timesteps
            
        Raises:
            IndexError: If the requested range is out of bounds
        """
        end_index = start_index + length
        if not (0 <= start_index < self.num_timesteps):
            raise IndexError(f"Start index {start_index} out of range [0, {self.num_timesteps})")
        if end_index > self.num_timesteps:
            raise IndexError(f"End index {end_index} out of range [0, {self.num_timesteps}]")
        
        return self.data.iloc[start_index:end_index].copy()
    
    def get_feature_names(self) -> List[str]:
        """
        Get all feature names (including required_ features for internal use).
        
        Returns:
            List of all feature column names
        """
        return self.feature_names.copy()
    
    def get_observation_feature_names(self) -> List[str]:
        """
        Get the list of feature names that should be used for agent observations.
        Excludes features with 'required_' prefix which are only used for environment simulation.
        
        Returns:
            List of observation feature column names (without required_ prefix features)
        """
        return [name for name in self.feature_names if not name.startswith('required_')]
    
    def get_observation_timestep_array(self, index: int) -> np.ndarray:
        """
        Get observation features for a specific timestep as numpy array.
        Excludes features with 'required_' prefix which are only used for environment simulation.
        
        Args:
            index: The timestep index (0-based)
            
        Returns:
            Numpy array of observation feature values (excluding required_ features)
            
        Raises:
            IndexError: If index is out of range
        """
        if not (0 <= index < self.num_timesteps):
            raise IndexError(f"Index {index} out of range [0, {self.num_timesteps})")
        # Get only observation features (not required_ features)
        observation_features = self.get_observation_feature_names()
        return self.data.iloc[index][observation_features].values
    
    def get_price_data(self, index: int) -> Tuple[float, float]:
        """
        Get electricity price and feed-in price for a specific timestep.
        
        Args:
            index: The timestep index
            
        Returns:
            Tuple of (electricity_price, feed_in_price) in EUR/MWh
        """
        if not (0 <= index < self.num_timesteps):
            raise IndexError(f"Index {index} out of range [0, {self.num_timesteps})")
        
        row = self.data.iloc[index]
        electricity_price = row['required_price_h00_calculated_price_eur_mwh']
        feed_in_price = row['required_price_h00_calculated_feed_in_eur_mwh']
        
        return electricity_price, feed_in_price
    
    def get_pv_load_data(self, index: int) -> Tuple[float, float]:
        """
        Get LAGGED PV generation and load consumption for a specific timestep's observation.
        
        Args:
            index: The timestep index
            
        Returns:
            Tuple of (pv_generation_kwh_lagged, load_consumption_kwh_lagged)
        """
        if not (0 <= index < self.num_timesteps):
            raise IndexError(f"Index {index} out of range [0, {self.num_timesteps})")
        
        row = self.data.iloc[index]
        pv_generation = row['required_pv_generation_kwh_lag_0.25h']
        load_consumption = row['required_load_consumption_kwh_lag_0.25h']
        
        return pv_generation, load_consumption

    def get_ground_truth_pv_load(self, index: int) -> Tuple[float, float]:
        """
        Get ACTUAL (non-lagged) PV generation and load for reward calculation.
        
        Args:
            index: The timestep index
            
        Returns:
            Tuple of (actual_pv_generation_kwh, actual_load_consumption_kwh)
        """
        if not (0 <= index < self.num_timesteps):
            raise IndexError(f"Index {index} out of range [0, {self.num_timesteps})")
        
        row = self.data.iloc[index]
        # Use the non-lagged columns for ground truth
        pv_generation = row['required_pv_generation_kwh']
        load_consumption = row['required_load_consumption_kwh']
        
        return pv_generation, load_consumption
    
    def __len__(self) -> int:
        """
        Get the total number of timesteps.
        
        Returns:
            Number of timesteps in the dataset
        """
        return self.num_timesteps
