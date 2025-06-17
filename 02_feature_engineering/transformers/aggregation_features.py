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
        # This regex replaces the hour number (e.g., _h01) with a general pattern (_h\d+)
        # to find all columns of the same family.
        pattern_str = re.sub(r'_h\d+', r'_h\\d+', re.escape(base_feature))
        
        matching_columns = df.filter(regex=f"^{pattern_str}$").columns.tolist()
        matching_columns.sort(key=lambda col: self._extract_hour_number(col))
        return matching_columns

    def _extract_hour_number(self, column_name) -> float:
        """
        Extracts the hour number from a column name, returning it as a float.
        Handles non-string inputs (like np.nan) gracefully.
        """
        # 1. Handle non-string inputs, which occur for rows with all NaNs.
        if not isinstance(column_name, str):
            return np.nan

        # 2. Use regex to find the hour number if the input is a valid string.
        match = re.search(r'_h(\d+)', column_name)
        if match:
            # 3. Return the hour number as a float for dtype consistency.
            return float(match.group(1))
        
        # 4. Return np.nan if the column name doesn't match the pattern.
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
            elif agg_func == 'hours_to_max':
                max_cols = df[relevant_columns].idxmax(axis=1)
                df[feature_name] = max_cols.apply(self._extract_hour_number)
                df.loc[df[relevant_columns].isnull().all(axis=1), feature_name] = np.nan
            elif agg_func == 'hours_to_min':
                min_cols = df[relevant_columns].idxmin(axis=1)
                df[feature_name] = min_cols.apply(self._extract_hour_number)
                df.loc[df[relevant_columns].isnull().all(axis=1), feature_name] = np.nan
            else:
                print(f"Warning: Unknown aggregation function '{agg_func}'. Skipping.")
        except Exception as e:
            print(f"Error creating feature {feature_name}: {e}")