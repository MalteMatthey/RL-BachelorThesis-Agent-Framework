import numpy as np
import logging
from typing import List, Any
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent / "03_model_run"))
from src.environment.battery import Battery  # type: ignore

logger = logging.getLogger(__name__)

class RuleBasedAgent:
    """
    Rule-based agent that implements a simple self-consumption strategy.
    Implements the following rules for household battery management:
    1. Self-consumption: Use PV power directly in the household first
    2. Battery charging: Store surplus in the battery (if not full)
    3. Feed into grid: Only when the battery is full
    4. Battery discharging: Discharge when needed, if there is no PV power
    5. Draw from grid: Only when the battery is empty & no PV
    Its `predict` method returns a special command tuple with the desired power in kW.
    """
    def __init__(self, battery: Battery, **kwargs):
        self.battery = battery
        logger.info("Initialized rule-based agent for direct power control.")

    def predict(self, obs: np.ndarray, deterministic: bool = True, **kwargs) -> Any:
        """
        Determines the target power (kW) and returns it in a command tuple.
        """
        pv_power_kw = kwargs.get('pv_power_kw', 0.0)
        load_power_kw = kwargs.get('load_power_kw', 0.0)
        
        # For recurrent models, the observation might be nested.
        actual_obs = obs[0].flatten() if obs.ndim > 1 else obs.flatten()
        battery_soc_percent = actual_obs[-1]

        # Calculate PV surplus/deficit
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
        
        action_tuple = ('direct_power_control', power_kw)
        dummy_state = (np.zeros((1, int(self.battery.capacity_kwh))),)
        
        return action_tuple, dummy_state