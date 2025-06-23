import pandas as pd
from typing import Tuple
from sklearn.preprocessing import StandardScaler, MinMaxScaler

# --- CONSTANTS ---
SCALER_MAPPING = {
    'StandardScaler': StandardScaler,
    'MinMaxScaler': MinMaxScaler
}
FEATURES_TO_DUPLICATE = [
    'pv_generation_kwh',
    'load_consumption_kwh',
    'price_h00_calculated_price_eur_mwh',
    'price_h00_calculated_feed_in_eur_mwh'
]
# Define per-feature scaling groups: each group has a feature_range and a list of features to apply it to
FEATURE_SCALING_RANGES = [
    # Group 1: Percent-based humidity and precipitation and cloud cover [0,100]
    {
        'feature_range': (0, 100),
        'features': [
            'obs_humidity', 'forecast_humidity',
            'obs_precipprob', 'forecast_precipprob',
            'obs_precipcover', 'forecast_precipcover',
            'obs_cloudcover', 'forecast_cloudcover'
        ]
    },
    # Group 2: UV index [0,15]
    {
        'feature_range': (0, 15),
        'features': ['obs_uvindex', 'forecast_uvindex']
    },
    # Group 3: Sun elevation [-90,90]
    {
        'feature_range': (-90, 90),
        'features': ['obs_sunelevation', 'forecast_sunelevation']
    }
]
# Features to bypass any scaling
NO_SCALING_FEATURES = {
    'obs_moonphase',
    'hour_sin', 'hour_cos',
    'day_of_week_sin', 'day_of_week_cos',
    'day_of_year_sin', 'day_of_year_cos',
    'is_weekend', 'is_daylight_saving_time',
}

# --- HELPERS ---
def create_required_feature_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Create required_ prefixed duplicates of specific features. 
    There are also some lagged features that are required, but they are created in the LagFeatures transformer."""
    print("Creating required_ feature duplicates...")

    for feature in FEATURES_TO_DUPLICATE:
        if feature in df.columns:
            required_feature_name = f"required_{feature}"
            df[required_feature_name] = df[feature].copy()
            print(f"  - Created '{required_feature_name}' from '{feature}'")
        else:
            print(f"Warning: Feature '{feature}' not found for required duplication.")
    return df

def filter_and_validate(df: pd.DataFrame, raw_features_to_keep: set, generated_features: set) -> pd.DataFrame:
    """Filters features based on raw, generated, and required prefixes and validates no nulls."""
    # Combine raw and generated features
    final_features_to_select = set(raw_features_to_keep)
    final_features_to_select.update(generated_features)

    # Include required_ prefixed features
    required_features = [col for col in df.columns if col.startswith('required_')]
    final_features_to_select.update(required_features)

    # Preserve original column order and filter DataFrame
    current_cols = df.columns.tolist()
    cols_to_keep = [col for col in current_cols if col in final_features_to_select]
    filtered_df = df[cols_to_keep]

    # Validate no null values
    if filtered_df.isnull().values.any():
        null_counts = filtered_df.isnull().sum()
        cols_with_nulls = null_counts[null_counts > 0].index.tolist()
        raise ValueError(f"Final DataFrame contains null values in columns: {cols_with_nulls}. Please check transformations.")
    else:
        print("No null values found in the final DataFrame.")
        
    return filtered_df

def split_data(df: pd.DataFrame, split_config: dict) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Splits data into train, validation, test sets, and train+validation combined based on time intervals."""
    val_sets = split_config.get('validation_sets', [])
    test_sets = split_config.get('test_sets', [])

    val_indices = pd.Index([])
    test_indices = pd.Index([])

    for time_set in val_sets:
        start = pd.to_datetime(time_set['start'])
        end = pd.to_datetime(time_set['end'])
        
        current_indices = df.loc[start:end].index
        if current_indices.empty:
            raise ValueError(f"Validation interval from {start} to {end} not found in the dataset or is empty.")
        
        val_indices = val_indices.union(current_indices)

    for time_set in test_sets:
        start = pd.to_datetime(time_set['start'])
        end = pd.to_datetime(time_set['end'])

        current_indices = df.loc[start:end].index
        if current_indices.empty:
            raise ValueError(f"Test interval from {start} to {end} not found in the dataset or is empty.")

        test_indices = test_indices.union(current_indices)

    if not val_indices.intersection(test_indices).empty:
        raise ValueError("Overlap detected between validation and test sets.")

    val_df = df.loc[val_indices].sort_index()
    test_df = df.loc[test_indices].sort_index()

    specified_indices = val_indices.union(test_indices)
    train_indices = df.index.difference(specified_indices)
    train_df = df.loc[train_indices].sort_index()
    
    # Create combined train+validation dataset
    train_val_indices = train_indices.union(val_indices)
    train_val_combined_df = df.loc[train_val_indices].sort_index()

    return train_val_combined_df, train_df, val_df, test_df

def standardize_features(train_val_combined_df: pd.DataFrame, train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Apply per-feature scaling: MinMax for specified features, StandardScaler for others."""
    train_val_combined_df, train_df, val_df, test_df = train_val_combined_df.copy(), train_df.copy(), val_df.copy(), test_df.copy()
    
    # Identify all feature columns (exclude index)
    all_cols = train_df.columns.tolist()
    # Skip any features that should not be scaled
    no_scale_cols = [col for col in all_cols if col in NO_SCALING_FEATURES or col.startswith('required_')]
    # Build a flat map of feature -> feature_range from FEATURE_SCALING_RANGES
    minmax_map = {}
    for group in FEATURE_SCALING_RANGES:
        fr = tuple(group.get('feature_range', (0, 1)))
        for feat in group.get('features', []):
            minmax_map[feat] = fr
    # Features with custom MinMax settings
    minmax_cols = [col for col in all_cols if col in minmax_map]
    # Remaining features for standard scaling (excluding no-scale)
    standard_cols = [col for col in all_cols if col not in minmax_cols and col not in no_scale_cols]
    
    # Apply StandardScaler to standard_cols
    if standard_cols:
        std_scaler = StandardScaler()
        train_df[standard_cols] = std_scaler.fit_transform(train_df[standard_cols])
        train_val_combined_df[standard_cols] = std_scaler.transform(train_val_combined_df[standard_cols])
        if not val_df.empty:
            val_df[standard_cols] = std_scaler.transform(val_df[standard_cols])
        if not test_df.empty:
            test_df[standard_cols] = std_scaler.transform(test_df[standard_cols])
            
    # Apply MinMaxScaler to each mapped feature with its own range
    for col, feature_range in minmax_map.items():
        # Only scale if present in DataFrame
        if col in train_df.columns:
            mm_scaler = MinMaxScaler(feature_range=feature_range)
            train_df[[col]] = mm_scaler.fit_transform(train_df[[col]])
            train_val_combined_df[[col]] = mm_scaler.transform(train_val_combined_df[[col]])
            if not val_df.empty and col in val_df.columns:
                val_df[[col]] = mm_scaler.transform(val_df[[col]])
            if not test_df.empty and col in test_df.columns:
                test_df[[col]] = mm_scaler.transform(test_df[[col]])
                
    return train_val_combined_df, train_df, val_df, test_df