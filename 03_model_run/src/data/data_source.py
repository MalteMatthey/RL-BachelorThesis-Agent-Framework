import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Tuple
import logging

logger = logging.getLogger(__name__)

class DataSource:
    """
    Manages access to the time series feature data from parquet files.
    
    This version pre-loads all data columns into NumPy arrays during initialization
    to avoid slow, repeated Pandas indexing during environment steps, while maintaining
    the exact same public API and data handling logic as the original.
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
        
        # Load the data into a temporary dataframe
        try:
            data_df = pd.read_parquet(path)
        except Exception as e:
            raise ValueError(f"Failed to load parquet file: {e}")
        
        self._validate_data(data_df)
        
        # Store metadata
        self.num_timesteps = len(data_df)
        self.feature_names = data_df.columns.tolist() # Store original column order
        self.current_index = 0
                
        # 1. Identify all required feature groups based on your original logic
        self._observation_feature_names = [name for name in self.feature_names if not name.startswith('required_')]
        
        # 2. Convert all necessary data columns to NumPy arrays ONCE.
        # We store these in private attributes.
        self._observation_data_np = data_df[self._observation_feature_names].to_numpy(dtype=np.float32)
        
        self._price_data_np = data_df[
            ['required_price_h00_calculated_price_eur_mwh', 'required_price_h00_calculated_feed_in_eur_mwh']
        ].to_numpy(dtype=np.float32)

        self._lagged_pv_load_data_np = data_df[
            ['required_pv_generation_kwh_lag_0.25h', 'required_load_consumption_kwh_lag_0.25h']
        ].to_numpy(dtype=np.float32)
        
        self._ground_truth_data_np = data_df[
            ['required_pv_generation_kwh', 'required_load_consumption_kwh']
        ].to_numpy(dtype=np.float32)

        # We also convert the entire dataframe for the few methods that might need it.
        # This is for full API compatibility.
        self._full_data_np = data_df.to_numpy(dtype=np.float32)

        # The original dataframe can now be discarded to save memory.
        del data_df
                
        logger.info(f"Loaded data with {self.num_timesteps} timesteps and {len(self.feature_names)} features (Optimized to NumPy)")
        logger.info(f"All Features (required not part of state space): {self.feature_names}")

    def _validate_data(self, data_df: pd.DataFrame) -> None:
        """
        Validate that the data contains required columns and is properly formatted.
        This method now operates on a temporary DataFrame passed to it.
        """
        required_observation_columns = [
            'required_price_h00_calculated_price_eur_mwh',
            'required_price_h00_calculated_feed_in_eur_mwh',
            'required_pv_generation_kwh_lag_0.25h',
            'required_load_consumption_kwh_lag_0.25h'
        ]
        required_ground_truth_columns = ['required_pv_generation_kwh', 'required_load_consumption_kwh']
        required_columns = required_observation_columns + required_ground_truth_columns
        
        missing_columns = [col for col in required_columns if col not in data_df.columns]
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}. "
                             "Ensure your dataset has both lagged columns for observations "
                             "and non-lagged (actual) columns for reward calculation.")
        
        for col in required_columns:
            if data_df[col].isna().any():
                logger.warning(f"Found NaN values in column: {col}, applying ffill/bfill.")
                data_df[col] = data_df[col].ffill().bfill()
        
        if not data_df.index.is_monotonic_increasing:
            logger.warning("Data index is not sorted, sorting by index")
            data_df.sort_index(inplace=True)
        
        if (data_df[['required_pv_generation_kwh_lag_0.25h', 'required_load_consumption_kwh_lag_0.25h']] < 0).any().any():
            logger.warning("Found negative PV generation or load consumption values")

    def get_observation_feature_names(self) -> List[str]:
        """Get the list of feature names for agent observations. (Unchanged)"""
        return self._observation_feature_names.copy() # Use the pre-calculated list

    def get_observation_timestep_array(self, index: int) -> np.ndarray:
        """Get observation features for a specific timestep as numpy array. (Optimized)"""
        if not (0 <= index < self.num_timesteps):
            raise IndexError(f"Index {index} out of range [0, {self.num_timesteps})")
        return np.asarray(self._observation_data_np[index], dtype=np.float32)

    def get_price_data(self, index: int) -> Tuple[float, float]:
        """Get electricity price and feed-in price for a specific timestep. (Optimized)"""
        if not (0 <= index < self.num_timesteps):
            raise IndexError(f"Index {index} out of range [0, {self.num_timesteps})")
        price, feed_in = self._price_data_np[index]
        return float(price), float(feed_in)

    def get_ground_truth_pv_load(self, index: int) -> Tuple[float, float]:
        """Get ACTUAL (non-lagged) PV generation and load for reward calculation. (Optimized)"""
        if not (0 <= index < self.num_timesteps):
            raise IndexError(f"Index {index} out of range [0, {self.num_timesteps})")
        pv, load = self._ground_truth_data_np[index]
        return float(pv), float(load)

    def __len__(self) -> int:
        """Get the total number of timesteps. (Unchanged)"""
        return self.num_timesteps