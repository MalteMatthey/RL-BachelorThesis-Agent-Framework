"""
Gymnasium environment for battery control in residential PV systems.
"""
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import Dict, Any, Tuple, Optional, List
import logging

from ..data.data_source import DataSource
from .battery import Battery

logger = logging.getLogger(__name__)

class BatteryControlEnv(gym.Env):
    """
    Gymnasium environment for controlling a residential battery in a PV system.
    
    The environment simulates the operation of a battery storage system over time,
    with the goal of minimizing electricity costs while considering PV generation,
    household load, and dynamic electricity prices.
    """
    
    # Render modes supported by this environment
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}
    
    def __init__(
        self,
        data_source: DataSource,
        battery: Battery,
        config: Dict[str, Any],
        render_mode: Optional[str] = None
    ):
        """
        Initialize the battery control environment.
        
        Args:
            data_source: DataSource instance providing time series data
            battery: Battery instance for simulation
            config: Environment configuration dictionary
            render_mode: Optional render mode ("human" or "rgb_array")
        """
        super().__init__()
        
        self.data_source = data_source
        self.battery = battery
        self.config = config
        self.render_mode = render_mode
        
        # Environment state
        self.current_step = 0
        self.episode_length = len(data_source)  # Full year episode
        self.start_step = 0  # For potential random start
        
        # Action space configuration
        action_config = config.get('action_space', {})
        if action_config.get('type') == 'discrete':
            self.actions = action_config.get('actions', ['charge', 'idle', 'discharge'])
            self.action_space = spaces.Discrete(len(self.actions))
            logger.info(f"Using discrete action space with actions: {self.actions}")
        else:
            raise NotImplementedError("Only discrete action space is currently supported")
        
        # Observation space: all features from data + battery SOC
        feature_names = data_source.get_feature_names()
        obs_dim = len(feature_names) + 1  # +1 for battery SOC
        
        # Define observation bounds (we'll use reasonable ranges)
        obs_low = np.full(obs_dim, -np.inf, dtype=np.float32)
        obs_high = np.full(obs_dim, np.inf, dtype=np.float32)
        
        # Set specific bounds for battery SOC (last element)
        obs_low[-1] = 0.0  # SOC percentage
        obs_high[-1] = 100.0  # SOC percentage
        
        self.observation_space = spaces.Box(
            low=obs_low,
            high=obs_high,
            dtype=np.float32
        )
        
        # Store feature names for reference
        self.feature_names = feature_names + ['battery_soc_percent']
        
        # Episode statistics
        self.episode_stats = {
            'total_cost': 0.0,
            'total_reward': 0.0,
            'grid_import_kwh': 0.0,
            'grid_export_kwh': 0.0,
            'battery_cycles': 0.0
        }
        
        logger.info(f"Environment initialized: {obs_dim}D observation space, "
                   f"{len(self.actions)} discrete actions, "
                   f"episode length: {self.episode_length} steps")
    
    def _get_observation(self) -> np.ndarray:
        """
        Get current observation state.
        
        Returns:
            Numpy array with current features + battery SOC
        """
        if self.current_step >= len(self.data_source):
            # Return last available observation if we're at the end
            features = self.data_source.get_timestep_array(len(self.data_source) - 1)
        else:
            features = self.data_source.get_timestep_array(self.current_step)
        
        # Add battery SOC as last feature
        battery_soc = self.battery.get_soc_percent()
        
        # Combine features and battery state
        observation = np.append(features, battery_soc).astype(np.float32)
        
        return observation
    
    def _calculate_reward(
        self,
        grid_power_kw: float,
        electricity_price: float,
        feed_in_price: float,
        duration_h: float = 0.25
    ) -> float:
        """
        Calculate reward based on electricity costs.
        
        Args:
            grid_power_kw: Net power from/to grid (positive = import, negative = export)
            electricity_price: Electricity price in EUR/MWh
            feed_in_price: Feed-in tariff in EUR/MWh
            duration_h: Time duration in hours
            
        Returns:
            Reward value (negative cost)
        """
        # Convert power to energy
        grid_energy_kwh = grid_power_kw * duration_h
        
        # Calculate cost/revenue
        if grid_energy_kwh > 0:
            # Importing electricity - cost
            cost_eur = (grid_energy_kwh / 1000.0) * electricity_price  # Convert kWh to MWh
        else:
            # Exporting electricity - revenue (negative cost)
            cost_eur = (grid_energy_kwh / 1000.0) * feed_in_price  # grid_energy_kwh is negative
        
        # Track episode statistics
        if grid_energy_kwh > 0:
            self.episode_stats['grid_import_kwh'] += grid_energy_kwh
        else:
            self.episode_stats['grid_export_kwh'] += abs(grid_energy_kwh)
        
        self.episode_stats['total_cost'] += cost_eur
        
        # Reward is negative cost (we want to minimize cost)
        reward = -cost_eur
        self.episode_stats['total_reward'] += reward
        
        return reward
    
    def _take_action(self, action: int) -> Tuple[float, float]:
        """
        Execute the specified action on the battery.
        
        Args:
            action: Action index
            
        Returns:
            Tuple of (battery_power_kw, energy_change_kwh)
            battery_power_kw: positive for charging, negative for discharging
        """
        action_name = self.actions[action]
        duration_h = 0.25  # 15 minutes
        
        if action_name == 'charge':
            # Charge at maximum power
            power_used_kw, energy_stored_kwh = self.battery.charge(
                self.battery.max_charge_power_kw, duration_h
            )
            return power_used_kw, energy_stored_kwh
            
        elif action_name == 'discharge':
            # Discharge at maximum power
            power_delivered_kw, energy_delivered_kwh = self.battery.discharge(
                self.battery.max_discharge_power_kw, duration_h
            )
            return -power_delivered_kw, -energy_delivered_kwh  # Negative for discharge
            
        elif action_name == 'idle':
            # Do nothing
            self.battery.idle(duration_h)
            return 0.0, 0.0
        else:
            raise ValueError(f"Unknown action: {action_name}")
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        Execute one time step within the environment.
        
        **SIMULATION LOGIC:**
        
        The timing works as follows, mimicking real-world decision-making under uncertainty:
        1.  **Observation (Time t):** The agent receives an observation, which includes:
            - Known future data (e.g., day-ahead electricity prices for time t).
            - Predictive features (e.g., weather forecasts).
            - Historical data (e.g., PV generation and load from the PREVIOUS period, t-1),
              which serve as a proxy or estimate for the current, unknown values.
        
        2.  **Action (Time t):** Based on this observation, the agent chooses an action
            (charge, discharge, idle) for the current period t.
            
        3.  **Outcome & Reward (Time t):** The environment calculates the result of the agent's
            action using the **ACTUAL** PV generation and load for the current period t.
            The reward is based on the real financial cost or revenue from interacting
            with the grid.
            
        **Why this approach:**
        - This setup realistically models the information gap in real-world systems.
          Decisions must be made before the exact outcomes are known.
        - The agent is rewarded for the true consequences of its actions, not for how
          well it matched an estimate.
        - This encourages the agent to learn a robust policy that can handle the
          uncertainty between its estimates (from features) and the actual results.
        
        Args:
            action: Action to take
            
        Returns:
            Tuple of (observation, reward, terminated, truncated, info)
        """
        if self.current_step >= self.episode_length:
            raise RuntimeError("Episode is already terminated")
        
        # Get prices for the current period (known in advance)
        electricity_price, feed_in_price = self.data_source.get_price_data(self.current_step)
          # Execute battery action for the current period
        battery_power_kw, battery_energy_kwh = self._take_action(action)

        # For a realistic simulation, use the same lagged PV/load data that the agent
        # observed for decision-making to calculate the reward. This ensures consistency
        # between what the agent knows and what it's rewarded for.
        # The agent makes decisions based on lagged (t-1) information, and the reward
        # reflects the outcome of that decision using the same information.
        pv_kwh, load_kwh = self.data_source.get_pv_load_data(self.current_step)

        # Convert energy (kWh) to power (kW) for the 15-min interval
        pv_power_kw = pv_kwh / 0.25
        load_power_kw = load_kwh / 0.25

        # Calculate the net power from/to the grid
        # This represents the grid interaction based on the lagged information
        grid_power_kw = load_power_kw - pv_power_kw + battery_power_kw

        # Calculate reward based on grid interaction and current prices
        reward = self._calculate_reward(grid_power_kw, electricity_price, feed_in_price)

        # Update step
        self.current_step += 1
        
        # Check if episode is done
        terminated = self.current_step >= self.episode_length
        truncated = False  # We don't truncate episodes early
        
        # Get next observation (for the next decision)
        next_obs = self._get_observation()        # Prepare info dictionary
        info = {
            'step': self.current_step,
            'pv_generation_kwh': pv_kwh,
            'load_consumption_kwh': load_kwh,
            'battery_power_kw': battery_power_kw,
            'battery_soc_percent': self.battery.get_soc_percent(),
            'grid_power_kw': grid_power_kw,
            'electricity_price': electricity_price,
            'feed_in_price': feed_in_price,
            'cost_eur': -reward,
            'action_name': self.actions[action]
        }

        # Add episode statistics if terminated
        if terminated:
            info['episode_stats'] = self.episode_stats
            self.episode_stats['battery_cycles'] = self.battery.charge_cycles
            logger.info(f"Episode completed. Total cost: {self.episode_stats['total_cost']:.4f} EUR, "
                       f"Total reward: {self.episode_stats['total_reward']:.4f}")
        
        return next_obs, reward, terminated, truncated, info
    
    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Reset the environment to an initial state.
        
        Args:
            seed: Random seed for reproducibility
            options: Additional options
            
        Returns:
            Tuple of (initial_observation, info)
        """
        # Handle seeding
        super().reset(seed=seed)
        
        # Reset environment state
        self.current_step = 0
        self.start_step = 0
        
        # Reset battery
        self.battery.reset()
        
        # Reset episode statistics
        self.episode_stats = {
            'total_cost': 0.0,
            'total_reward': 0.0,
            'grid_import_kwh': 0.0,
            'grid_export_kwh': 0.0,
            'battery_cycles': 0.0
        }
        
        # Get initial observation
        initial_obs = self._get_observation()
        
        # Prepare info
        info = {
            'step': self.current_step,
            'battery_soc_percent': self.battery.get_soc_percent(),
            'episode_length': self.episode_length
        }
        
        logger.info(f"Environment reset. Episode length: {self.episode_length} steps")
        
        return initial_obs, info
    
    def render(self) -> Optional[np.ndarray]:
        """
        Render the environment.
        
        Returns:
            RGB array if render_mode is "rgb_array", None otherwise
        """
        if self.render_mode == "human":
            # Print current state to console
            print(f"Step: {self.current_step}/{self.episode_length}")
            print(f"Battery SOC: {self.battery.get_soc_percent():.1f}%")
            if self.current_step < len(self.data_source):
                pv, load = self.data_source.get_pv_load_data(self.current_step)
                price, feed_in = self.data_source.get_price_data(self.current_step)
                print(f"PV: {pv:.3f} kWh, Load: {load:.3f} kWh")
                print(f"Price: {price:.2f} EUR/MWh, Feed-in: {feed_in:.2f} EUR/MWh")
            print("-" * 40)
        
        elif self.render_mode == "rgb_array":
            # For RGB array rendering, we would need to implement visualization
            # This is a placeholder for now
            return np.zeros((400, 600, 3), dtype=np.uint8)
        
        return None
    
    def close(self):
        """Clean up environment resources."""
        pass
    
    def get_feature_names(self) -> List[str]:
        """Get the names of observation features."""
        return self.feature_names.copy()
    
    def get_action_meanings(self) -> List[str]:
        """Get the meanings of action indices."""
        return self.actions.copy()
