import pandas as pd
from .base import BaseTransformer

class LagFeatures(BaseTransformer):
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df_out = df.copy() # Operate on a copy
        print("Creating lag features...")

        points_per_hour = 4 # Default
        timestamp_column_name = 'timestamp' # Standard column name to check

        if timestamp_column_name in df_out.columns:
            timestamps_series = df_out[timestamp_column_name]
            
            if timestamps_series is not None and not timestamps_series.isnull().all():
                # Filter out NaNs for delta calculation and use the first two valid points
                valid_timestamps = timestamps_series.dropna()
                if len(valid_timestamps) > 1:
                    try:
                        time_delta = valid_timestamps.iloc[1] - valid_timestamps.iloc[0]
                        if isinstance(time_delta, pd.Timedelta) and time_delta.total_seconds() > 0:
                            calculated_pph = pd.Timedelta(hours=1).total_seconds() / time_delta.total_seconds()
                            if calculated_pph > 0 and float(calculated_pph).is_integer():
                                points_per_hour = int(calculated_pph)
                            else:
                                print(f"Warning: Calculated points per hour ({calculated_pph:.2f}) from column '{timestamp_column_name}' (delta: {time_delta}) is not a positive integer. Defaulting to 4 pph.")
                        else:
                            print(f"Warning: Time delta from column '{timestamp_column_name}' is zero, negative, or not a Timedelta ({time_delta}). Defaulting to 4 pph.")
                    except Exception as e:
                         print(f"Warning: Error calculating time_delta from '{timestamp_column_name}': {e}. Defaulting to 4 pph.")
                else:
                    print(f"Warning: Insufficient valid data points (<=1) in column '{timestamp_column_name}' to determine resolution. Defaulting to 4 pph.")
            else:
                 print(f"Warning: Column '{timestamp_column_name}' is all NaNs after datetime conversion or conversion failed. Defaulting to 4 pph.")
        else:
            print(f"Warning: Timestamp column '{timestamp_column_name}' not found. Defaulting to 4 pph for lags.")
        print(f"  - Using data resolution: {points_per_hour} points per hour for lag calculation.")
        
        # Create required lag features (always one timestep lag)
        required_features = ['pv_generation_kwh', 'load_consumption_kwh']
        lag_hours_required = 1 / points_per_hour  # One timestep lag
        
        print(f"  - Creating required lag features for {lag_hours_required:.2f}h lag:")
        for base_feature in required_features:
            if base_feature in df_out.columns:
                shift_periods = 1  # Always one timestep
                feature_name = f"required_{base_feature}_lag_{lag_hours_required:.2f}h"
                shifted_series = df_out[base_feature].shift(shift_periods)
                df_out[feature_name] = shifted_series.fillna(0)
                print(f"    - Created '{feature_name}'")
            else:
                print(f"Warning: Required base feature '{base_feature}' not found in DataFrame. Skipping required lag.")
        
        features_config = self.params.get('features', {})
        for base_feature, config in features_config.items():
            if 'lags' not in config:
                print(f"Warning: No 'lags' configured for base feature '{base_feature}'. Skipping.")
                continue

            lags = config.get('lags', [])
            if not lags:
                print(f"Warning: Empty 'lags' list for base feature '{base_feature}'. Skipping.")
                continue

            if base_feature not in df_out.columns:
                print(f"Warning: Base feature '{base_feature}' not found in DataFrame. Skipping.")
                continue
                
            print(f"  - Creating lags for '{base_feature}' for hours: {lags}")
            for lag_hours in lags:
                if not isinstance(lag_hours, (int, float)):
                    print(f"Warning: Invalid lag_hours type '{type(lag_hours)}' for base feature '{base_feature}'. Skipping.")
                    continue
                if lag_hours <= 0:
                    print(f"Warning: Non-positive lag_hours value '{lag_hours}' for base feature '{base_feature}'. Skipping.")
                    continue
                
                shift_periods_float = lag_hours * points_per_hour
                
                if not (isinstance(shift_periods_float, int) or shift_periods_float.is_integer()):
                    min_lag_step_str = f"{1/points_per_hour:.3f}" if points_per_hour > 0 else "N/A"
                    print(f"Warning: lag_hours '{lag_hours}' for base_feature '{base_feature}' "
                          f"with {points_per_hour} points_per_hour results in non-integer "
                          f"shift_periods ({shift_periods_float:.3f}). Minimum lag step is {min_lag_step_str} hours. "
                          f"Skipping this lag.")
                    continue
                
                shift_periods = int(shift_periods_float)
                
                if shift_periods == 0: 
                    print(f"Warning: lag_hours '{lag_hours}' for base_feature '{base_feature}' "
                          f"with {points_per_hour} points_per_hour results in zero shift_periods. "
                          f"This lag is too small or data resolution too coarse. Skipping.")
                    continue
                
                feature_name = f"{base_feature}_lag_{lag_hours}h"
                shifted_series = df_out[base_feature].shift(shift_periods)
                df_out[feature_name] = shifted_series.fillna(0)
        
        return df_out
