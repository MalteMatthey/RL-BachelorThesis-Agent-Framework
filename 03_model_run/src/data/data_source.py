"""
Data source for loading and managing processed features from parquet files.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, List, Tuple, Union
import logging

logger = logging.getLogger(__name__)


class DataSource:
    """
    Handles loading and accessing processed features from parquet files.
    Provides timestep-based access to feature data for RL training.
    """
    
    def __init__(self, data_path: Union[str, Path], required_columns: Optional[List[str]] = None):
        """
        Initialize the data source.
        
        Args:
            data_path: Path to the processed_features.parquet file
            required_columns: List of required columns (None = use all)
        """
        self.data_path = Path(data_path)
        self.required_columns = required_columns
        self.data = None
        self.feature_names = None
        self.timesteps = 0
        
        self._load_data()
        self._validate_data()
    
    def _load_data(self) -> None:
        """Load data from parquet file."""
        try:
            logger.info(f"Loading data from {self.data_path}")
            self.data = pd.read_parquet(self.data_path)
            logger.info(f"Loaded data with shape: {self.data.shape}")
            
            # Store original feature names
            self.feature_names = list(self.data.columns)
            self.timesteps = len(self.data)
            
            # Filter to required columns if specified
            if self.required_columns:
                missing_cols = set(self.required_columns) - set(self.data.columns)
                if missing_cols:
                    raise ValueError(f"Required columns missing from data: {missing_cols}")
                
                self.data = self.data[self.required_columns]
                self.feature_names = self.required_columns
                logger.info(f"Filtered to {len(self.feature_names)} required columns")
                
        except Exception as e:
            raise FileNotFoundError(f"Error loading data from {self.data_path}: {e}")
    
    def _validate_data(self) -> None:
        """Validate loaded data for RL training."""
        if self.data is None or self.data.empty:
            raise ValueError("No data loaded")
        
        # Check for essential columns
        essential_columns = [
            'price_h00_calculated_price_eur_mwh',
            'price_h00_calculated_feed_in_eur_mwh',
            'pv_generation_kwh_lag_0.25h',
            'load_consumption_kwh_lag_0.25h'
        ]
        
        # Check if lagged columns exist, if not check for non-lagged versions
        missing_essential = []
        for col in essential_columns:
            if col not in self.data.columns:
                # Check for non-lagged version
                non_lagged = col.replace('_lag_0.25h', '')
                if non_lagged not in self.data.columns:
                    missing_essential.append(col)
                else:
                    logger.warning(f"Using non-lagged column {non_lagged} instead of {col}")
        
        if missing_essential:
            logger.warning(f"Essential columns missing: {missing_essential}")
            logger.info(f"Available columns: {self.data.columns.tolist()[:20]}...")  # Show first 20
        
        # Check for NaN values
        nan_counts = self.data.isnull().sum()
        if nan_counts.sum() > 0:
            logger.warning(f"Found NaN values in columns: {nan_counts[nan_counts > 0].to_dict()}")
            # Fill NaN values with forward fill then backward fill
            self.data = self.data.fillna(method='ffill').fillna(method='bfill')
            logger.info("NaN values filled using forward/backward fill")
        
        # Ensure all values are finite
        if not np.isfinite(self.data.values).all():
            logger.warning("Found infinite values in data, clipping to finite range")
            self.data = self.data.clip(-1e10, 1e10)
        
        logger.info("Data validation completed successfully")
    
    def get_timestep(self, index: int) -> np.ndarray:
        """
        Get feature vector for a specific timestep.
        
        Args:
            index: Timestep index (0-based)
            
        Returns:
            Feature vector as numpy array
        """
        if index < 0 or index >= self.timesteps:
            raise IndexError(f"Timestep index {index} out of range [0, {self.timesteps})")
        
        return self.data.iloc[index].values.astype(np.float32)
    
    def get_batch(self, indices: List[int]) -> np.ndarray:
        """
        Get batch of feature vectors for multiple timesteps.
        
        Args:
            indices: List of timestep indices
            
        Returns:
            Batch of feature vectors as numpy array (batch_size, features)
        """
        if not indices:
            raise ValueError("Indices list cannot be empty")
        
        # Validate indices
        for idx in indices:
            if idx < 0 or idx >= self.timesteps:
                raise IndexError(f"Timestep index {idx} out of range [0, {self.timesteps})")
        
        return self.data.iloc[indices].values.astype(np.float32)
    
    def get_sequence(self, start_idx: int, length: int) -> np.ndarray:
        """
        Get a sequence of consecutive timesteps.
        
        Args:
            start_idx: Starting timestep index
            length: Number of timesteps to retrieve
            
        Returns:
            Sequence of feature vectors as numpy array (sequence_length, features)
        """
        if start_idx < 0 or start_idx >= self.timesteps:
            raise IndexError(f"Start index {start_idx} out of range [0, {self.timesteps})")
        
        end_idx = min(start_idx + length, self.timesteps)
        actual_length = end_idx - start_idx
        
        if actual_length < length:
            logger.warning(f"Requested sequence length {length} but only {actual_length} timesteps available")
        
        return self.data.iloc[start_idx:end_idx].values.astype(np.float32)
    
    def get_feature_names(self) -> List[str]:
        """Get list of feature names."""
        return self.feature_names.copy()
    
    def get_num_features(self) -> int:
        """Get number of features."""
        return len(self.feature_names)
    
    def __len__(self) -> int:
        """Get total number of timesteps."""
        return self.timesteps
    
    def get_data_info(self) -> dict:
        """
        Get comprehensive information about the loaded data.
        
        Returns:
            Dictionary with data statistics and info
        """
        info = {
            'file_path': str(self.data_path),
            'shape': self.data.shape,
            'num_timesteps': self.timesteps,
            'num_features': len(self.feature_names),
            'feature_names': self.feature_names,
            'data_types': self.data.dtypes.to_dict(),
            'memory_usage_mb': self.data.memory_usage(deep=True).sum() / 1024 / 1024,
            'statistics': {
                'mean': self.data.mean().to_dict(),
                'std': self.data.std().to_dict(),
                'min': self.data.min().to_dict(),
                'max': self.data.max().to_dict()
            }
        }
        
        return info
    
    def get_column_if_exists(self, column_name: str, default_value: float = 0.0) -> np.ndarray:
        """
        Get column values if column exists, otherwise return default values.
        
        Args:
            column_name: Name of the column to retrieve
            default_value: Default value if column doesn't exist
            
        Returns:
            Column values as numpy array
        """
        if column_name in self.data.columns:
            return self.data[column_name].values.astype(np.float32)
        else:
            logger.warning(f"Column {column_name} not found, returning default value {default_value}")
            return np.full(self.timesteps, default_value, dtype=np.float32)
    
    def has_column(self, column_name: str) -> bool:
        """Check if a column exists in the data."""
        return column_name in self.data.columns
    
    def get_price_columns(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get the electricity price and feed-in price columns.
        
        Returns:
            Tuple of (electricity_prices, feed_in_prices) as numpy arrays
        """
        price_col = 'price_h00_calculated_price_eur_mwh'
        feed_in_col = 'price_h00_calculated_feed_in_eur_mwh'
        
        if not self.has_column(price_col):
            raise ValueError(f"Required price column not found: {price_col}")
        
        if not self.has_column(feed_in_col):
            raise ValueError(f"Required feed-in price column not found: {feed_in_col}")
        
        return (
            self.data[price_col].values.astype(np.float32),
            self.data[feed_in_col].values.astype(np.float32)
        )
    
    def get_pv_load_columns(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get the PV generation and load consumption columns (lagged versions).
        
        Returns:
            Tuple of (pv_generation, load_consumption) as numpy arrays
        """
        # Try lagged versions first
        pv_col_lagged = 'pv_generation_kwh_lag_0.25h'
        load_col_lagged = 'load_consumption_kwh_lag_0.25h'
        pv_col = 'pv_generation_kwh'
        load_col = 'load_consumption_kwh'
        
        # Use lagged versions if available, otherwise use non-lagged
        if self.has_column(pv_col_lagged):
            pv_values = self.data[pv_col_lagged].values.astype(np.float32)
        elif self.has_column(pv_col):
            pv_values = self.data[pv_col].values.astype(np.float32)
            logger.warning(f"Using non-lagged PV column: {pv_col}")
        else:
            raise ValueError(f"Neither {pv_col_lagged} nor {pv_col} found in data")
        
        if self.has_column(load_col_lagged):
            load_values = self.data[load_col_lagged].values.astype(np.float32)
        elif self.has_column(load_col):
            load_values = self.data[load_col].values.astype(np.float32)
            logger.warning(f"Using non-lagged load column: {load_col}")
        else:
            raise ValueError(f"Neither {load_col_lagged} nor {load_col} found in data")
        
        return pv_values, load_values
