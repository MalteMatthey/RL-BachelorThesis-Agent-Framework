import json
from pathlib import Path
from typing import Dict, Any

def build_features_config(
    base_config_path: Path,
    use_time_features: bool,
    use_aggregation_features: bool,
    use_lag_features: bool
) -> Dict[str, Any]:
    """
    Constructs a feature configuration dictionary based on boolean flags.

    Args:
        base_config_path: Path to the base features.json file.
        use_time_features: Flag to include time-based features.
        use_aggregation_features: Flag to include aggregation features.
        use_lag_features: Flag to include lag features.

    Returns:
        A dictionary representing the new features.json content.
    """
    with open(base_config_path, 'r') as f:
        config = json.load(f)

    # Filter the pipeline based on the flags
    pipeline = config.get("feature_engineering_pipeline", [])
    
    if not use_time_features:
        pipeline = [step for step in pipeline if step["name"] != "TimeFeatures"]
    if not use_aggregation_features:
        pipeline = [step for step in pipeline if step["name"] != "AggregationFeatures"]
    if not use_lag_features:
        pipeline = [step for step in pipeline if step["name"] != "LagFeatures"]
        
    config["feature_engineering_pipeline"] = pipeline
    
    return config