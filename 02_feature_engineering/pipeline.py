import pandas as pd
from transformers.day_ahead_prices_expander import DayAheadPricesExpander
from transformers.forecast_expander import ForecastExpander
from transformers.time_features import TimeFeatures
from transformers.aggregation_features import AggregationFeatures
from transformers.raw_feature_selector import RawFeatureSelector
from transformers.lag_features import LagFeatures
from transformers.other_features import OtherFeatures

class FeaturePipeline:
    TRANSFORMER_MAPPING = {
        'DayAheadPricesExpander': DayAheadPricesExpander,
        'ForecastExpander': ForecastExpander,
        'TimeFeatures': TimeFeatures,
        'AggregationFeatures': AggregationFeatures,
        'RawFeatureSelector': RawFeatureSelector,
        'LagFeatures': LagFeatures,
        'OtherFeatures': OtherFeatures
    }
    
    def __init__(self, config: dict, household_config: dict = None):
        self.pipeline_steps = config['feature_engineering_pipeline']
        self.final_features = config.get('final_feature_selection')
        self.household_config = household_config

    def run(self, df: pd.DataFrame) -> pd.DataFrame:
        """Runs the entire feature engineering pipeline."""
        for step in self.pipeline_steps:
            transformer_name = step['name']
            params = step.get('params', {})
            
            if transformer_name not in self.TRANSFORMER_MAPPING:
                raise ValueError(f"Unknown transformer: {transformer_name}")            
            
            # Create an instance of the correct transformer
            transformer = self.TRANSFORMER_MAPPING[transformer_name](
                household_config=self.household_config,
                **params
            )
            
            # Apply the transformation
            df = transformer.transform(df)

        # Final column selection, if defined in the config
        if self.final_features:
            # Ensure all required columns are present
            # (e.g., the raw features you want to keep)
            required_cols = [col for col in self.final_features if col in df.columns]
            df = df[required_cols]

        # Ensure no null values in the final DataFrame
        if df.isnull().values.any():
            raise ValueError("Final DataFrame contains null values. Please check the transformations.")
        else:
            print("No null values found in the final DataFrame.")
            
        return df