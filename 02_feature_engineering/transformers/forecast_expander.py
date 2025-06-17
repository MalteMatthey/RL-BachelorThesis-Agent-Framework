import pandas as pd
import re
from .base import BaseTransformer

class ForecastExpander(BaseTransformer):
    """
    Fills missing forecast values using forward fill across forecast hours for all weather attributes.
    
    This transformer identifies forecast columns and fills missing values by propagating the last known 
    forecast value forward across forecast hours within each timestamp. For attributes where even the 
    first forecast hour is missing, it uses the observed value as a fallback when available.
    """

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Applies forward fill imputation across forecast hours for all forecast columns.
        """        
        print("Expanding forecast data using forward fill across forecast hours...")
        
        # Work on a copy to avoid modifying the original DataFrame
        df_transformed = df.copy()
        
        # 1. Identify all forecast columns (exclude observed data and price data)
        forecast_columns = [col for col in df_transformed.columns if col.startswith('forecast_h')]
        
        if not forecast_columns:
            print("No forecast columns found to expand. Returning original DataFrame.")
            return df_transformed
        
        print(f"Found {len(forecast_columns)} forecast columns to process.")
        
        # 2. Group forecast columns by attribute type
        def extract_hour_and_attribute(col_name):
            # Pattern: forecast_h{digits}_{attribute}
            match = re.search(r'forecast_h(\d+)_(.+)', col_name)
            if match:
                return int(match.group(1)), match.group(2)
            else:
                print(f"Warning: Could not extract hour and attribute from column: {col_name}")
                return float('inf'), None
        
        # Group columns by attribute
        attributes = {}
        for col in forecast_columns:
            hour, attribute = extract_hour_and_attribute(col)
            if attribute:
                if attribute not in attributes:
                    attributes[attribute] = []
                attributes[attribute].append((hour, col))
        
        print(f"Found {len(attributes)} forecast attributes: {list(attributes.keys())}")
        
        # 3. Process each attribute separately
        for attribute, cols_with_hours in attributes.items():
            # Sort columns by hour
            cols_with_hours_sorted = sorted(cols_with_hours, key=lambda x: x[0])
            attribute_columns = [col for hour, col in cols_with_hours_sorted]
            
            if not attribute_columns:
                continue
                
            print(f"Processing {attribute} with {len(attribute_columns)} columns...")
            
            # 4. Check if corresponding observed column exists for fallback
            obs_col = f'obs_{attribute}'
            has_obs_col = obs_col in df_transformed.columns
            
            if has_obs_col:
                # Count rows where forecast_h01 is null but obs column has a value
                first_forecast_col = attribute_columns[0] if attribute_columns else None
                if first_forecast_col:
                    null_h01_mask = df_transformed[first_forecast_col].isnull()
                    valid_obs_mask = df_transformed[obs_col].notna()
                    fallback_rows = null_h01_mask & valid_obs_mask
                    
                    if fallback_rows.sum() > 0:
                        print(f"  Found {fallback_rows.sum()} rows where {first_forecast_col} is null but {obs_col} has values. Using observed values as fallback.")
                        
                        # For rows where first forecast is null, fill all forecast columns with observed value
                        for col in attribute_columns:
                            df_transformed.loc[fallback_rows, col] = df_transformed.loc[fallback_rows, obs_col]
            
            # 5. Apply forward fill across forecast hours (row-wise, left to right)
            # This fills missing later forecast hours with the last available forecast
            df_transformed[attribute_columns] = df_transformed[attribute_columns].ffill(axis=1)
            
            # 6. Final fallback based on attribute type
            if attribute in ['snowdepth', 'snow', 'precip', 'precipcover']:
                # For precipitation/snow attributes, use 0 as default
                df_transformed[attribute_columns] = df_transformed[attribute_columns].fillna(0)
            elif attribute in ['precipprob']:
                # For precipitation probability, use 0 as default
                df_transformed[attribute_columns] = df_transformed[attribute_columns].fillna(0)            
            elif attribute in ['temp', 'tempmin', 'tempmax', 'feelslike', 'feelslikemin', 'feelslikemax']:
                # For temperature attributes, forward fill from previous valid values or use a reasonable default
                df_transformed[attribute_columns] = df_transformed[attribute_columns].ffill().fillna(10)  # 10°C as fallback
            elif attribute in ['humidity']:
                # For humidity, use 50% as default
                df_transformed[attribute_columns] = df_transformed[attribute_columns].fillna(50)
            elif attribute in ['cloudcover']:
                # For cloud cover, use 50% as default
                df_transformed[attribute_columns] = df_transformed[attribute_columns].fillna(50)
            elif attribute in ['windspeed', 'windgust', 'windspeedmax', 'windspeedmean', 'windspeedmin']:
                # For wind speed attributes, use 0 as default
                df_transformed[attribute_columns] = df_transformed[attribute_columns].fillna(0)
            elif attribute in ['pressure']:
                # For pressure, use standard atmospheric pressure as default
                df_transformed[attribute_columns] = df_transformed[attribute_columns].fillna(1013.25)
            else:
                # For other attributes, use 0 as default
                df_transformed[attribute_columns] = df_transformed[attribute_columns].fillna(0)
        
        print("Forecast expansion completed.")
        return df_transformed
    