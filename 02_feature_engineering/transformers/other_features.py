import pandas as pd
from .base import BaseTransformer

class OtherFeatures(BaseTransformer):
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        # Create a copy to avoid modifying the original DataFrame
        df = df.copy()
        
        # Get list of features to generate from params
        features_to_generate = self.params.get('features', [])
        if not features_to_generate:
            # If no features specified, return the original dataframe
            return df
        
        # Generate only the requested features
        if 'battery_capacity_kwh' in features_to_generate:
            # Extract battery capacity from household config
            battery_config = self.household_config.get('battery_configuration', {})
            battery_capacity = battery_config.get('battery_capacity_kwh', 0.0)
            
            # Add the battery capacity as a constant feature for all rows
            df['battery_capacity_kwh'] = battery_capacity
        
        return df