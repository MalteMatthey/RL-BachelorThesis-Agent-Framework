import pandas as pd
import numpy as np
import re
from .base import BaseTransformer

class AggregationFeatures(BaseTransformer):
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        print("Creating aggregation features...")
        
        features_config = self.params.get('features', {})
        for base_feature, config in features_config.items():
            if 'aggregations' in config:
                aggregations_config = config.get('aggregations', {})
            else:
                print(f"Warning: Invalid configuration for '{base_feature}'. Skipping.")
                continue
            
            # 1. Find all columns that match the general pattern
            all_matching_columns = self._find_matching_columns(df, base_feature)
            
            if not all_matching_columns:
                print(f"Warning: No columns found matching pattern for base '{base_feature}'. Skipping.")
                continue

            # 2. Determine the specific starting hour from the config key
            start_hour = self._extract_hour_number(base_feature)
            
            # 3. Filter the found columns to start from the specified hour
            #    This is the key fix to comply with the requirement.
            cols_for_aggregation = [
                col for col in all_matching_columns 
                if self._extract_hour_number(col) >= start_hour
            ]

            if not cols_for_aggregation:
                print(f"Warning: Found pattern for '{base_feature}' but no columns at or after hour {start_hour}. Skipping.")
                continue

            # 4. Create features using this correctly filtered list of columns
            for agg_func, agg_config in aggregations_config.items():
                windows = agg_config.get('windows', [])
                if not windows:
                    print(f"Warning: No windows defined for '{base_feature}' with '{agg_func}'. Skipping.")
                    continue
                    
                print(f"  - Aggregating '{base_feature}' with '{agg_func}' for windows: {windows}")
                for window in windows:
                    self._create_aggregation_feature(
                        df, base_feature, cols_for_aggregation, agg_func, window
                    )
        
        return df

    def _find_matching_columns(self, df: pd.DataFrame, base_feature: str) -> list:
        """Finds and sorts all columns matching the base feature pattern using regex."""
        
        if base_feature.startswith("obs_"):
            # Assumes obs_myfeature corresponds to forecast_hXX_myfeature
            attribute_name = base_feature[4:] # Get "myfeature" from "obs_myfeature"
            escaped_attribute = re.escape(attribute_name)
            # Regex to match obs_myfeature OR forecast_hDD_myfeature
            pattern_str = f"^(obs_{escaped_attribute}|forecast_h\\d+_{escaped_attribute})$"
        else:
            # Original logic for base_features like "forecast_h01_myfeature" or "price_h00_myfeature"
            # This assumes base_feature contains an _hXX component to be generalized
            pattern_str = re.sub(r'_h\d+', r'_h\\d+', re.escape(base_feature))
            pattern_str = f"^{pattern_str}$" # Ensure it matches the whole column name

        matching_columns = df.filter(regex=pattern_str).columns.tolist()
        
        # Sort, ensuring obs_ comes before forecast_h01_, etc.
        # _extract_hour_number already handles obs_ as 0.0
        matching_columns.sort(key=lambda col: self._extract_hour_number(col))
        return matching_columns
    
    def _extract_hour_number(self, column_name: str) -> float:
        """
        Extracts the effective hour number from a column name.
        'obs_' prefixed columns are treated as hour 0.
        '_hXX' patterns are extracted as XX.
        Returns np.nan for invalid inputs or non-matching patterns.
        """
        if not isinstance(column_name, str):
            return np.nan
        if column_name.startswith('obs_'):
            return 0.0
        match = re.search(r'_h(\d+)', column_name)
        if match:
            return float(match.group(1))
        return np.nan

    def _get_relative_column_index(self, column_name_to_find: str, column_list: list) -> float:
        """
        Gets the 0-indexed position of a column name within a list of columns.

        Args:
            column_name_to_find: The column name whose index is sought.
            column_list: The list of column names to search within.

        Returns:
            The 0-indexed position as a float, or np.nan if not found or input is invalid.
        """
        if not isinstance(column_name_to_find, str):  # Handles NaN from idxmax/idxmin
            return np.nan
        try:
            return float(column_list.index(column_name_to_find))
        except ValueError:  # column_name_to_find is not in column_list
            return np.nan

    def _create_aggregation_feature(self, df: pd.DataFrame, base_feature: str, matching_columns: list, agg_func: str, window: int):
        """Creates a single aggregation feature and adds it to the DataFrame."""
        feature_name = f"{base_feature}_lookahead_{agg_func}_{window}h"
        
        relevant_columns = matching_columns[:window]
        if not relevant_columns:
            print(f"Warning: Not enough columns for window {window} on base '{base_feature}'. Skipping feature {feature_name}.")
            return

        try:
            if agg_func == 'sum':
                df[feature_name] = df[relevant_columns].sum(axis=1)
            elif agg_func == 'mean':
                df[feature_name] = df[relevant_columns].mean(axis=1)
            elif agg_func == 'max':
                df[feature_name] = df[relevant_columns].max(axis=1)
            elif agg_func == 'min':
                df[feature_name] = df[relevant_columns].min(axis=1)
            elif agg_func == 'std':
                df[feature_name] = df[relevant_columns].std(axis=1)
            elif agg_func == 'median':
                df[feature_name] = df[relevant_columns].median(axis=1)
            elif agg_func == 'hours_to_max':
                max_cols = df[relevant_columns].idxmax(axis=1)
                df[feature_name] = max_cols.apply(lambda col: self._get_relative_column_index(col, relevant_columns))
                df.loc[df[relevant_columns].isnull().all(axis=1), feature_name] = np.nan
            elif agg_func == 'hours_to_min':
                min_cols = df[relevant_columns].idxmin(axis=1)
                df[feature_name] = min_cols.apply(lambda col: self._get_relative_column_index(col, relevant_columns))
                df.loc[df[relevant_columns].isnull().all(axis=1), feature_name] = np.nan
            else:
                print(f"Warning: Unknown aggregation function '{agg_func}'. Skipping.")
        except Exception as e:
            print(f"Error creating feature {feature_name}: {e}")