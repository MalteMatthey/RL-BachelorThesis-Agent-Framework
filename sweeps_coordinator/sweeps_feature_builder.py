import json
import os
from copy import deepcopy
from collections.abc import MutableMapping
from pathlib import Path


def deep_merge_dicts(base_dict, merge_dict):
    """
    Recursively merges dicts.
    - Dictionaries are merged recursively.
    - Lists are extended.
    - Other types from merge_dict overwrite base_dict.
    """
    for key, value in merge_dict.items():
        if isinstance(value, MutableMapping) and key in base_dict and isinstance(base_dict[key], MutableMapping):
            base_dict[key] = deep_merge_dicts(base_dict[key], value)
        elif isinstance(value, list) and key in base_dict and isinstance(base_dict[key], list):
            base_dict[key].extend(value)
        else:
            base_dict[key] = value
    return base_dict


def construct_feature_config(
    use_subset_1_market: bool,
    use_subset_2_weather: bool,
    use_subset_3_history: bool,
    use_subset_4_observations: bool,
    use_subset_5_comprehensive: bool,
    use_subset_6_time: bool,
    config_dir: Path = Path("feature_configs")
) -> dict:
    """
    Constructs a feature configuration JSON by merging subsets into a base config.

    Args:
        use_subset_1_market: Flag to include market dynamics features.
        use_subset_2_weather: Flag to include rich weather forecast features.
        use_subset_3_history: Flag to include historical context.
        use_subset_4_observations: Flag to include all raw observation features.
        use_subset_5_comprehensive: Flag to include comprehensive and interaction features.
        use_subset_6_time: Flag to include time-based features.
        config_dir: The directory where configuration files are stored.

    Returns:
        A dictionary representing the final, merged JSON configuration.
    """
    # --- 1. Load the base configuration ---
    base_path = os.path.join(config_dir, "base_config.json")
    with open(base_path, 'r') as f:
        final_config = json.load(f)

    # Use deepcopy to avoid modifying the original dict in memory across calls
    final_config = deepcopy(final_config)

    # --- 2. Define subsets and their corresponding flags ---
    subsets_to_process = [
        (use_subset_1_market, "subset_1_market.json"),
        (use_subset_2_weather, "subset_2_weather.json"),
        (use_subset_3_history, "subset_3_history.json"),
        (use_subset_4_observations, "subset_4_observations.json"),
        (use_subset_5_comprehensive, "subset_5_comprehensive.json"),
        (use_subset_6_time, "subset_6_time.json")
    ]

    # Create a map of existing pipeline steps for efficient merging
    pipeline_map = {step['name']: step for step in final_config['feature_engineering_pipeline']}

    # --- 3. Iterate and merge active subsets ---
    for use_subset, filename in subsets_to_process:
        if not use_subset:
            continue

        subset_path = os.path.join(config_dir, filename)
        with open(subset_path, 'r') as f:
            subset_data = json.load(f)

        # Merge raw feature selection (simple list extension)
        if 'raw_feature_selection' in subset_data:
            final_config['raw_feature_selection'].extend(subset_data['raw_feature_selection'])

        # Merge feature engineering pipeline (complex deep merge)
        if 'feature_engineering_pipeline' in subset_data:
            for subset_step in subset_data['feature_engineering_pipeline']:
                step_name = subset_step['name']
                if step_name in pipeline_map:
                    # The step type exists, so deep merge its params
                    existing_step = pipeline_map[step_name]
                    deep_merge_dicts(existing_step['params'], subset_step['params'])
                else:
                    # This is a new step type, so append it and add to map
                    final_config['feature_engineering_pipeline'].append(subset_step)
                    pipeline_map[step_name] = subset_step

    # --- 4. Deduplicate list-based features for cleanliness ---
    for step in final_config['feature_engineering_pipeline']:
        if 'features' in step['params'] and isinstance(step['params']['features'], list):
            step['params']['features'] = sorted(list(set(step['params']['features'])))

    final_config['raw_feature_selection'] = sorted(list(set(final_config['raw_feature_selection'])))

    return final_config


def build_features_config(hparams: dict, config_dir: Path = "feature_configs") -> dict:
    """
    Build feature configuration dictionary based on hyperparameters.

    Args:
        hparams: Dictionary of hyperparameters including boolean flags for subsets.

    Returns:
        Merged feature configuration as a dict.
    """
    return construct_feature_config(
        use_subset_1_market=hparams.get("features_use_subset_1_market", False),
        use_subset_2_weather=hparams.get("features_use_subset_2_weather", False),
        use_subset_3_history=hparams.get("features_use_subset_3_history", False),
        use_subset_4_observations=hparams.get("features_use_subset_4_observations", False),
        use_subset_5_comprehensive=hparams.get("features_use_subset_5_comprehensive", False),
        use_subset_6_time=hparams.get("features_use_subset_6_time", False),
        config_dir=config_dir
    )