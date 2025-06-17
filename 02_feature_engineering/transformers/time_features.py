import pandas as pd
import numpy as np
from .base import BaseTransformer
from timezonefinder import TimezoneFinder
import pytz

class TimeFeatures(BaseTransformer):    
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        # Create a copy to avoid modifying the original DataFrame
        df = df.copy()
        
        # Get list of features to generate from params
        features_to_generate = self.params.get('features', [])
        if not features_to_generate:
            # If no features specified, return the original dataframe
            return df
        
        # Extract latitude and longitude from household config
        location_info = self.household_config.get('location_info', {})
        latitude = location_info.get('latitude')
        longitude = location_info.get('longitude')
        
        # Determine timezone from coordinates
        if latitude is not None and longitude is not None:
            tf = TimezoneFinder()
            timezone = tf.timezone_at(lat=latitude, lng=longitude)
            if timezone is None:
                # Fallback to default timezone if coordinates don't resolve
                timezone = 'Europe/Berlin'
        else:
            # Fallback to default timezone if coordinates are not available
            timezone = 'Europe/Berlin'
        
        # Convert timestamp column to datetime if it's not already
        if 'timestamp' not in df.columns:
            raise ValueError("DataFrame must contain a 'timestamp' column")
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        # Convert timestamps to local timezone for household-relevant features
        if df['timestamp'].dt.tz is None:
            # If timezone-naive, assume UTC and localize first
            local_timestamp = df['timestamp'].dt.tz_localize('UTC').dt.tz_convert(timezone)
        else:
            # If already timezone-aware, just convert to target timezone
            local_timestamp = df['timestamp'].dt.tz_convert(timezone)
        
        # Generate only the requested features
        # Cyclical features with sine/cosine encoding using LOCAL timezone
        # This is important for RL as household behavior follows local time patterns
        
        if 'hour_sin' in features_to_generate:
            # Hour: 0-23, period = 24
            df['hour_sin'] = np.sin(2 * np.pi * local_timestamp.dt.hour / 24)
        
        if 'hour_cos' in features_to_generate:
            df['hour_cos'] = np.cos(2 * np.pi * local_timestamp.dt.hour / 24)
        
        if 'day_of_week_sin' in features_to_generate:
            # Day of week: 0-6 (Monday=0), period = 7
            df['day_of_week_sin'] = np.sin(2 * np.pi * local_timestamp.dt.dayofweek / 7)
        
        if 'day_of_week_cos' in features_to_generate:
            df['day_of_week_cos'] = np.cos(2 * np.pi * local_timestamp.dt.dayofweek / 7)
        
        if 'day_of_year_sin' in features_to_generate:
            # Day of year: 1-365/366, period = 365.25 (accounting for leap years)
            df['day_of_year_sin'] = np.sin(2 * np.pi * local_timestamp.dt.dayofyear / 365.25)
        
        if 'day_of_year_cos' in features_to_generate:
            df['day_of_year_cos'] = np.cos(2 * np.pi * local_timestamp.dt.dayofyear / 365.25)
        
        if 'is_weekend' in features_to_generate:
            # Discrete features using LOCAL timezone
            # Weekend: Saturday (5) and Sunday (6)
            df['is_weekend'] = (local_timestamp.dt.dayofweek >= 5).astype(int)
        
        if 'is_daylight_saving_time' in features_to_generate:
            # Check if timestamp is in daylight saving time using the native timezone
            try:
                tz = pytz.timezone(timezone)
                # Get the timezone offset for each timestamp
                utc_offset = local_timestamp.apply(lambda x: tz.utcoffset(x).total_seconds() / 3600)
                # Get the standard time offset (non-DST offset)
                std_offset = tz.localize(pd.Timestamp('2023-01-15')).utcoffset().total_seconds() / 3600
                # DST is active when offset is different from standard offset
                df['is_daylight_saving_time'] = (utc_offset != std_offset).astype(int)
            except (pytz.exceptions.UnknownTimeZoneError, AttributeError, TypeError, ValueError):
                # Fallback: set to 0 (no DST information available)
                df['is_daylight_saving_time'] = 0
        
        return df