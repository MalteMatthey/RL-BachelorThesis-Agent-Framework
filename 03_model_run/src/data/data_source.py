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
        logger.info(f"Features: {self.feature_names}")
    
    def _validate_data(self) -> None:
        """
        Validate that the data contains required columns and is properly formatted.
        
        Raises:
            ValueError: If required columns are missing or data is invalid
        """
        required_columns = [
            'price_h00_calculated_price_eur_mwh',
            'price_h00_calculated_feed_in_eur_mwh',
            'pv_generation_kwh_lag_0.25h',
            'load_consumption_kwh_lag_0.25h'
        ]
        
        missing_columns = [col for col in required_columns if col not in self.data.columns]
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")
        
        # Check for NaN values in critical columns
        for col in required_columns:
            if self.data[col].isna().any():
                logger.warning(f"Found NaN values in column: {col}")
                # Fill NaN with forward fill then backward fill
                self.data[col] = self.data[col].fillna(method='ffill').fillna(method='bfill')
        
        # Ensure data is sorted by index (assuming index represents time)
        if not self.data.index.is_monotonic_increasing:
            logger.warning("Data index is not sorted, sorting by index")
            self.data = self.data.sort_index()
        
        # Validate data ranges
        if (self.data['price_h00_calculated_price_eur_mwh'] < 0).any():
            logger.warning("Found negative electricity prices")
        
        if (self.data[['pv_generation_kwh_lag_0.25h', 'load_consumption_kwh_lag_0.25h']] < 0).any().any():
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
        Get the list of feature names.
        
        Returns:
            List of feature column names
        """
        return self.feature_names.copy()
    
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
        electricity_price = row['price_h00_calculated_price_eur_mwh']
        feed_in_price = row['price_h00_calculated_feed_in_eur_mwh']
        
        return electricity_price, feed_in_price
    
    def get_pv_load_data(self, index: int) -> Tuple[float, float]:
        """
        Get PV generation and load consumption for a specific timestep.
        
        Args:
            index: The timestep index
            
        Returns:
            Tuple of (pv_generation_kwh, load_consumption_kwh)
        """
        if not (0 <= index < self.num_timesteps):
            raise IndexError(f"Index {index} out of range [0, {self.num_timesteps})")
        
        row = self.data.iloc[index]
        pv_generation = row['pv_generation_kwh_lag_0.25h']
        load_consumption = row['load_consumption_kwh_lag_0.25h']
        
        return pv_generation, load_consumption
    
    def __len__(self) -> int:
        """
        Get the total number of timesteps.
        
        Returns:
            Number of timesteps in the dataset
        """
        return self.num_timesteps
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get statistical summary of the data.
        
        Returns:
            Dictionary with data statistics
        """
        stats = {
            'num_timesteps': self.num_timesteps,
            'num_features': len(self.feature_names),
            'feature_names': self.feature_names,
            'data_range': {
                'electricity_price': {
                    'min': self.data['price_h00_calculated_price_eur_mwh'].min(),
                    'max': self.data['price_h00_calculated_price_eur_mwh'].max(),
                    'mean': self.data['price_h00_calculated_price_eur_mwh'].mean()
                },
                'feed_in_price': {
                    'min': self.data['price_h00_calculated_feed_in_eur_mwh'].min(),
                    'max': self.data['price_h00_calculated_feed_in_eur_mwh'].max(),
                    'mean': self.data['price_h00_calculated_feed_in_eur_mwh'].mean()
                },
                'pv_generation': {
                    'min': self.data['pv_generation_kwh_lag_0.25h'].min(),
                    'max': self.data['pv_generation_kwh_lag_0.25h'].max(),
                    'mean': self.data['pv_generation_kwh_lag_0.25h'].mean()
                },
                'load_consumption': {
                    'min': self.data['load_consumption_kwh_lag_0.25h'].min(),
                    'max': self.data['load_consumption_kwh_lag_0.25h'].max(),
                    'mean': self.data['load_consumption_kwh_lag_0.25h'].mean()
                }
            }
        }
        
        return stats
