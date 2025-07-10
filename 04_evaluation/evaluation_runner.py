import sys
from pathlib import Path

# Add src to sys.path for data and other imports
sys.path.append(str(Path(__file__).parent.parent / "03_model_run" / "src"))

# Add project root to path to allow importing from 'src' and handle agents import
sys.path.append(str(Path(__file__).resolve().parent.parent))

import pandas as pd
import numpy as np
import logging
from typing import Union, List, Any
from stable_baselines3.common.base_class import BaseAlgorithm

from src.environment.battery_control_env import BatteryControlEnv # type: ignore
from src.data.data_source import DataSource # type: ignore
from agents import RuleBasedAgent

logger = logging.getLogger(__name__)

def _translate_power_to_action(
    power_kw: float, battery: Any, use_continuous: bool, action_meanings: List[str]
) -> Any:
    """Translates a raw power value (kW) into a valid environment action,
    including the original script's fallback logic."""
    
    # --- Idle Action ---
    idle_action = action_meanings.index('idle') if 'idle' in action_meanings else 0

    if use_continuous:
        # --- Continuous Action Translation ---
        if power_kw > 0: # Charging
            action_value = power_kw / battery.max_charge_power_kw
        else: # Discharging or Idle
            action_value = power_kw / battery.max_discharge_power_kw # power_kw is negative
        return np.array([np.clip(action_value, -1.0, 1.0)], dtype=np.float32)

    else:
        # --- Discrete Action Translation ---
        if power_kw > 0: # Charge
            return action_meanings.index('charge_surplus')
        elif power_kw < 0: # Discharge
            return action_meanings.index('discharge_to_load')
        else: # Idle
            return idle_action

def run_evaluation_episode(
    agent: Union[BaseAlgorithm, RuleBasedAgent],
    env: BatteryControlEnv,
    data_source: DataSource,
    agent_type: str,
    is_recurrent: bool,
    use_continuous: bool,
    action_meanings: List[str]
) -> pd.DataFrame:
    """Runs a full-episode evaluation, preserving the original script's logic."""
    logger.info(f"--- Starting evaluation for: {agent_type} ---")
    
    obs = env.reset()[0]
    lstm_states, results = None, []
    episode_starts = np.ones((1,), dtype=bool)

    for step in range(len(data_source)):
        action_for_env = None
        action_for_log = None
        
        # --- This block now perfectly mirrors the original script's logic ---
        if isinstance(agent, RuleBasedAgent):
            pv_kwh, load_kwh = data_source.get_ground_truth_pv_load(step)
            pv_power_kw = pv_kwh * 4
            load_power_kw = load_kwh * 4
            
            action_tuple, lstm_states = agent.predict(obs, pv_power_kw=pv_power_kw, load_power_kw=load_power_kw)
            power_kw = action_tuple[1]
            
            action_for_log = power_kw # Log the raw kW value for plotting
            action_for_env = _translate_power_to_action(
                power_kw, agent.battery, use_continuous, action_meanings
            )
        else: # RL Agent
            action_for_env, lstm_states = agent.predict(obs, state=lstm_states, episode_start=episode_starts, deterministic=True)
            # Log the raw action from the agent, robust to scalar, 0-d array, or list
            if isinstance(action_for_env, np.ndarray):
                if action_for_env.ndim == 0:
                    action_for_log = action_for_env.item()
                else:
                    action_for_log = action_for_env[0]
            elif isinstance(action_for_env, list):
                action_for_log = action_for_env[0]
            else:
                action_for_log = action_for_env

        # Ensure action is a 1D array for VecEnv
        if not isinstance(action_for_env, np.ndarray):
            action_for_env = np.array([action_for_env])
        elif action_for_env.ndim == 0:
            action_for_env = np.expand_dims(action_for_env, axis=0)
            
        step_result_tuple = env.step(action_for_env)
        if len(step_result_tuple) == 5:
            obs, reward, terminated, truncated, info = step_result_tuple
            episode_starts = np.array([terminated or truncated])
        else:
            obs, reward, done, info = step_result_tuple
            terminated = done
            truncated = False
            episode_starts = np.array([done])
        info_dict = info[0]

        step_result = {
            'step': step,
            'cost_eur': info_dict['cost_eur'],
            'reward': reward[0],
            'battery_soc_percent': info_dict['battery_soc_percent'],
            'grid_power_kw': info_dict['grid_power_kw'],
            'battery_power_kw': info_dict['battery_power_kw'],
            'pv_generation_kwh': info_dict['pv_generation_kwh'],
            'load_consumption_kwh': info_dict['load_consumption_kwh'],
            'price_eur_mwh': info_dict['electricity_price'],
            'action': action_for_log  # This is the crucial fix for the plot
        }
        results.append(step_result)
        
        # Robustly handle terminated/truncated as array or bool
        if isinstance(terminated, (np.ndarray, list)):
            term = terminated[0]
        else:
            term = terminated
        if isinstance(truncated, (np.ndarray, list)):
            trunc = truncated[0]
        else:
            trunc = truncated
        episode_starts = np.array([term or trunc])
        if episode_starts[0]:
            logger.info(f"[{agent_type}] Episode finished at step {step + 1}.")
            break
            
    return pd.DataFrame(results)