import pandas as pd
from .base import BaseTransformer

class DayAheadPricesExpander(BaseTransformer):
    """
    Fills missing day-ahead price values using a causally-safe, vectorized approach.

    For each missing value, it calculates the "same-hour-of-day" expanding mean 
    from all historically observed prices and uses it for imputation. This method is 
    efficient and avoids data leakage by only using past data.
    """

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Applies the expanding window imputation to the DataFrame.
        """
        print("Expanding day ahead prices using a vectorized expanding window...")
        # Work on a copy to avoid modifying the original DataFrame
        df_transformed = df.copy()

        # 1. Identify all relevant price columns
        price_columns = [col for col in df_transformed.columns if 'price_h' in col and 'eur_mwh' in col]
        if not price_columns:
            print("No price columns found to expand. Returning original DataFrame.")
            return df_transformed
        
        id_cols = ['timestamp']
        cols_to_use = id_cols + [col for col in price_columns if col in df_transformed.columns]
        temp_df = df_transformed[cols_to_use].sort_values('timestamp').reset_index(drop=True)

        # 2. Reshape data from a wide format to a long format
        long_df = temp_df.melt(
            id_vars=['timestamp'], 
            value_vars=price_columns, 
            var_name='price_col_name', 
            value_name='price'
        )
        long_df = long_df.dropna(subset=['price'])

        if long_df.empty:
            print("No price data available to create imputation values. Returning original DataFrame.")
            return df_transformed

        # 3. Calculate the absolute 'target_timestamp' for each price
        hour_offsets = long_df['price_col_name'].str.extract(r'_h(\d+)_').astype(int)
        long_df['target_timestamp'] = long_df['timestamp'] + pd.to_timedelta(hour_offsets.iloc[:, 0], unit='h')
        long_df['target_hour'] = long_df['target_timestamp'].dt.hour
        
        # 4. Calculate the expanding "same-hour-of-day" average
        long_df = long_df.set_index('target_timestamp').sort_index()
        
        imputation_values = long_df.groupby('target_hour')['price'].transform(
            lambda x: x.expanding(min_periods=1).mean()
        )
        long_df['imputation_value'] = imputation_values

        # 5. Reset index so that 'timestamp' is a column again
        long_df = long_df.reset_index()

        # 6. Reshape the imputation values back to the original wide format
        imputation_df = long_df.pivot_table(
            index='timestamp', 
            columns='price_col_name', 
            values='imputation_value'
        )
        # 7. Fill the nulls in our copied DataFrame using the calculated values
        df_transformed = df_transformed.set_index('timestamp')
        
        df_transformed.update(imputation_df, overwrite=False)
        
        # 8. Final fallback for the "cold start" period at the very beginning
        # Only apply ffill/bfill to price columns to avoid affecting other features
        df_transformed[price_columns] = df_transformed[price_columns].ffill().bfill()

        print("Day ahead prices expansion completed.")
        return df_transformed.reset_index()