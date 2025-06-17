import pandas as pd
from .base import BaseTransformer

class RawFeatureSelector(BaseTransformer):
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        # Create a copy to avoid modifying the original DataFrame
        df = df.copy()
        
        # TODO
        
        print("Creating lag features...")
        
        return df
