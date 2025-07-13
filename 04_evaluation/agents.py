import numpy as np
import logging
from typing import Any
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent / "03_model_run"))
from src.environment.battery import Battery  # type: ignore

logger = logging.getLogger(__name__)

class RuleBasedAgent:
    """
    Rule-based agent that implements a simple self-consumption strategy
    based on lagged values from the data source.
    Implements the following rules for household battery management:
    1. Self-consumption: Use PV power directly in the household first
    2. Battery charging: Store surplus in the battery (if not full)
    3. Feed into grid: Only when the battery is full
    4. Battery discharging: Discharge when needed, if there is no PV power
    5. Draw from grid: Only when the battery is empty & no PV
    Its `predict` method returns a special command tuple with the desired power in kW.
    """
    def __init__(
        self,
        battery: Battery,
        data_source,
        **kwargs
    ):
        """
        Args:
            battery: The battery object.
            data_source: The DataSource object to get lagged PV/load values from.
        """
        self.battery = battery
        self.data_source = data_source
        self.current_step = 0  # Track current timestep
        logger.info(
            "Initialized rule-based agent using non-standardized lagged data from DataSource."
        )

    def predict(self, obs: np.ndarray, deterministic: bool = True, **kwargs) -> Any:
        """
        Determines the target power (kW) based on lagged PV/load data from DataSource.
        The obs parameter is used only to extract battery SOC from the last element.
        Lagged PV/load values are obtained directly from the DataSource to ensure
        we get non-standardized values.
        """
        # For recurrent models, the observation might be nested.
        actual_obs = obs[0].flatten() if obs.ndim > 1 else obs.flatten()
        
        # Get battery SOC from observation (last element)
        battery_soc_percent = actual_obs[-1]
        
        # Get NON-STANDARDIZED lagged PV and load values from DataSource
        # This ensures we get actual kWh values, not normalized features
        pv_kwh, load_kwh = self._get_lagged_pv_load()
        
        # Convert from kWh to kW (multiply by 4 for 15-minute intervals)
        pv_power_kw = pv_kwh * 4
        load_power_kw = load_kwh * 4
        
        # Calculate PV surplus/deficit based on the *lagged values*
        pv_surplus = pv_power_kw - load_power_kw  # Positive = surplus, negative = deficit
        power_kw = 0.0

        # Decision logic based on the 5 rules
        if pv_surplus > 0:  # Surplus PV
            # We have PV surplus after covering household load (Rule 1 already satisfied)
            # Check if battery is full (Rule 3: feed into grid only when battery full)
            if battery_soc_percent < self.battery.max_soc_percent - 1.0:
                # Battery not full, charge with surplus (Rule 2)
                power_kw = min(pv_surplus, self.battery.max_charge_power_kw)
            # else: battery is full, let surplus feed into grid (idle action)
        elif pv_surplus < 0:  # Deficit
            # We have a deficit (load > PV), need additional power (Rule 4 & 5)
            if battery_soc_percent > self.battery.min_soc_percent + 1.0:
                # Battery has energy, discharge to meet deficit (Rule 4)
                deficit = abs(pv_surplus)
                power_kw = -min(deficit, self.battery.max_discharge_power_kw)
            # else: battery is empty, grid power will be used automatically (Rule 5)
        # else: perfect balance (pv_surplus == 0), no action needed

        # Update step counter for next call
        self.current_step += 1
        
        action_tuple = ('direct_power_control', power_kw)
        dummy_state = (np.zeros((1, int(self.battery.capacity_kwh))),)
        
        return action_tuple, dummy_state
    
    def _get_lagged_pv_load(self) -> tuple[float, float]:
        """
        Get lagged PV and load values from the DataSource.
        These are non-standardized values that represent actual kWh.
        """
        # Access the lagged data directly from DataSource's internal array
        if hasattr(self.data_source, '_lagged_pv_load_data_np'):
            if self.current_step < len(self.data_source):
                pv_kwh, load_kwh = self.data_source._lagged_pv_load_data_np[self.current_step]
                return float(pv_kwh), float(load_kwh)
            else:
                logger.warning(f"Step {self.current_step} out of range, using last available data")
                pv_kwh, load_kwh = self.data_source._lagged_pv_load_data_np[-1]
                return float(pv_kwh), float(load_kwh)
        else:
            # Fallback: try to find the features in the full dataframe
            logger.warning("DataSource doesn't have _lagged_pv_load_data_np, using fallback")
            return 0.0, 0.0
            
    def reset(self):
        """Reset the agent's step counter for a new episode."""
        self.current_step = 0