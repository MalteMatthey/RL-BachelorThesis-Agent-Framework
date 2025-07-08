"""
Gymnasium environment for battery control in residential PV systems.
"""
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import Dict, Any, Tuple, Optional, List
import logging

from data.data_source import DataSource
from environment.battery import Battery

logger = logging.getLogger(__name__)

class BatteryControlEnv(gym.Env):
    """
    Gymnasium environment for controlling a residential battery in a PV system.
    
    The environment simulates the operation of a battery storage system over time,
    with the goal of minimizing electricity costs while considering PV generation,
    household load, and dynamic electricity prices.
    """

    def __init__(
        self,
        data_source: DataSource,
        battery: Battery,
        config: Dict[str, Any]
    ):
        """
        Initialize the battery control environment.
        
        Args:
            data_source: DataSource instance providing time series data
            battery: Battery instance for simulation
            config: Environment configuration dictionary
        """
        super().__init__()
        
        self.data_source = data_source
        self.battery = battery
        self.config = config
        # Episode management configuration
        self.total_data_steps = len(data_source)
        episode_config = config.get('episode_management', {})
        self.is_evaluation_env = config.get('is_evaluation_env', False)
        
        # Handle validation datasets with 0 data (skip validation)
        if self.total_data_steps == 0:
            logger.warning("Dataset is empty (0 data points). This environment cannot be used for training or evaluation.")
            self.episode_length = 0
            self.episode_mode = 'skip'
            self._is_empty_dataset = True
        else:
            self._is_empty_dataset = False
            self.episode_mode = episode_config.get('mode', 'random')

            # For a designated evaluation environment, the episode must span the entire dataset for a true backtest.
            if self.is_evaluation_env:
                self.episode_length = self.total_data_steps
                logger.info(f"Evaluation environment detected. Setting episode length to full dataset: {self.episode_length} steps.")
            else:
                # Standard training logic
                # Get desired episode length from config, default to 1 year
                # If 'max', use the entire dataset
                duration_steps = episode_config.get('duration_steps', 365 * 24 * 4)
                if isinstance(duration_steps, str) and duration_steps.lower() == 'max':
                    self.episode_length = self.total_data_steps
                else:
                    self.episode_length = int(duration_steps)
                
                # Ensure the episode is not longer than the available data
                if self.episode_length > self.total_data_steps:
                    logger.warning(
                        f"Configured episode_length ({self.episode_length}) is greater than the total available data steps ({self.total_data_steps}). "
                        f"Falling back to use the maximum available data steps."
                    )
                    self.episode_length = self.total_data_steps
        
        # For sequential training mode, to track progress through the dataset
        self._next_sequential_start_step = 0
        
        # Environment state
        self.current_step = 0
        self.start_step = 0
        # Action space configuration
        action_config = config.get('action_space', {})
        self.action_type = action_config.get('type', 'discrete')
        
        if self.action_type == 'discrete':
            # Default expanded discrete actions with granular power levels and smart actions
            default_actions = [
                'idle',
                'charge_1/8', 'charge_2/8', 'charge_3/8', 'charge_4/8',
                'charge_5/8', 'charge_6/8', 'charge_7/8', 'charge_8/8',
                'discharge_1/8', 'discharge_2/8', 'discharge_3/8', 'discharge_4/8',
                'discharge_5/8', 'discharge_6/8', 'discharge_7/8', 'discharge_8/8',
                'charge_surplus', 'discharge_to_load'
            ]
            self.actions = action_config.get('actions', default_actions)
            self.action_space = spaces.Discrete(len(self.actions))
            logger.info(f"Using discrete action space with {len(self.actions)} actions: {self.actions}")
            
        elif self.action_type == 'continuous':
            # Continuous action space: -1.0 = max discharge, 0.0 = idle, +1.0 = max charge
            self.action_space = spaces.Box(
                low=-1.0, high=1.0, shape=(1,), dtype=np.float32
            )
            # Idle zone threshold for continuous actions
            self.idle_threshold = action_config.get('idle_threshold', 0.05)
            logger.info(f"Using continuous action space [-1.0, 1.0] with idle threshold: ±{self.idle_threshold}")
            
        else:
            raise NotImplementedError(f"Action space type '{self.action_type}' is not supported")
        
        # Observation space: observation features from data + battery SOC (excluding required_ features)
        feature_names = data_source.get_observation_feature_names()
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
        
        # Pre-allocate a buffer for observations to avoid new array creation on every step.
        self.observation_buffer = np.zeros(self.observation_space.shape, dtype=np.float32)
        
        # Store feature names for reference
        self.feature_names = feature_names + ['battery_soc_percent']
        # Episode statistics
        self.episode_stats: Dict[str, float] = {
            'total_cost': 0.0,
            'total_reward': 0.0,
            'grid_import_kwh': 0.0,
            'grid_export_kwh': 0.0,
            'battery_cycles': 0.0
            }
        action_count = len(self.actions) if self.action_type == 'discrete' else 'continuous'
        if self._is_empty_dataset:
            logger.info("Environment initialized with EMPTY dataset (0 data points). "
                       "This environment should be skipped during validation.")
        else:
            logger.info(f"Environment initialized: {obs_dim}D observation space, "
                       f"{action_count} {self.action_type} actions, "
                       f"Total data steps: {self.total_data_steps}, "
                       f"Episode length: {self.episode_length} steps, "
                       f"Episode mode: '{self.episode_mode}'")

    def _get_observation(self) -> np.ndarray:
        """
        Get current observation state by updating a pre-allocated buffer and returning a copy.
        
        Returns:
            A copy of the numpy array with current observation features + battery SOC
        """
        if self.current_step >= len(self.data_source):
            # Return last available observation if we're at the end
            features = self.data_source.get_observation_timestep_array(len(self.data_source) - 1)
        else:
            features = self.data_source.get_observation_timestep_array(self.current_step)
        
        # Update the buffer in-place. This is still very fast.
        self.observation_buffer[:-1] = features
        self.observation_buffer[-1] = self.battery.get_soc_percent()
        
        # Return a COPY of the buffer. This is the critical fix.
        # .copy() is highly optimized and prevents the pass-by-reference bug.
        return self.observation_buffer.copy()
    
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
    
    def _take_action(self, action, pv_power_kw: Optional[float] = None, load_power_kw: Optional[float] = None) -> Tuple[float, float]:
        """
        Execute the specified action on the battery.
        
        Args:
            action: Action (int for discrete, float for continuous)
            pv_power_kw: Current PV power (for smart actions)
            load_power_kw: Current load power (for smart actions)
            
        Returns:
            Tuple of (battery_power_kw, energy_change_kwh)
            battery_power_kw: positive for charging, negative for discharging
        """
        duration_h = 0.25  # 15 minutes
        
        if self.action_type == 'discrete':
            return self._take_discrete_action(action, duration_h, pv_power_kw, load_power_kw)
        elif self.action_type == 'continuous':
            return self._take_continuous_action(action, duration_h)
        else:
            raise ValueError(f"Unknown action type: {self.action_type}")
    
    def _take_discrete_action(self, action_idx: int, duration_h: float, 
                            pv_power_kw: Optional[float] = None, load_power_kw: Optional[float] = None) -> Tuple[float, float]:
        """Handle discrete actions."""
        action_name = self.actions[action_idx]
        
        if action_name == 'idle':
            self.battery.idle(duration_h)
            return 0.0, 0.0
            
        elif action_name.startswith('charge_') and action_name.endswith('/8'):
            # Parse fraction (e.g., 'charge_3/8' -> 3/8)
            fraction_str = action_name.split('_')[1]  # '3/8'
            numerator = int(fraction_str.split('/')[0])  # 3
            fraction = numerator / 8.0  # 0.375
            
            # Calculate power as fraction of max power
            charge_power = self.battery.max_charge_power_kw * fraction
            power_used_kw, energy_stored_kwh = self.battery.charge(charge_power, duration_h)
            return power_used_kw, energy_stored_kwh
            
        elif action_name.startswith('discharge_') and action_name.endswith('/8'):
            # Parse fraction (e.g., 'discharge_5/8' -> 5/8)
            fraction_str = action_name.split('_')[1]  # '5/8'
            numerator = int(fraction_str.split('/')[0])  # 5
            fraction = numerator / 8.0  # 0.625
            
            # Calculate power as fraction of max power
            discharge_power = self.battery.max_discharge_power_kw * fraction
            power_delivered_kw, energy_delivered_kwh = self.battery.discharge(discharge_power, duration_h)
            return -power_delivered_kw, -energy_delivered_kwh  # Negative for discharge
            
        elif action_name == 'charge_surplus':
            # Smart action: charge only with available PV surplus
            if pv_power_kw is None or load_power_kw is None:
                # Fallback to idle if no PV/load info
                self.battery.idle(duration_h)
                return 0.0, 0.0
                
            pv_surplus = max(0, pv_power_kw - load_power_kw)
            if pv_surplus <= 0:
                # No surplus, idle
                self.battery.idle(duration_h)
                return 0.0, 0.0
            else:
                # Charge with available surplus, limited by battery max power
                charge_power = min(pv_surplus, self.battery.max_charge_power_kw)
                power_used_kw, energy_stored_kwh = self.battery.charge(charge_power, duration_h)
                return power_used_kw, energy_stored_kwh
                
        elif action_name == 'discharge_to_load':
            # Smart action: discharge only what's needed to meet load
            if pv_power_kw is None or load_power_kw is None:
                # Fallback to idle if no PV/load info
                self.battery.idle(duration_h)
                return 0.0, 0.0
                
            load_deficit = max(0, load_power_kw - pv_power_kw)
            if load_deficit <= 0:
                # No deficit, PV covers load, idle
                self.battery.idle(duration_h)
                return 0.0, 0.0
            else:
                # Discharge to meet deficit, limited by battery max power
                discharge_power = min(load_deficit, self.battery.max_discharge_power_kw)
                power_delivered_kw, energy_delivered_kwh = self.battery.discharge(discharge_power, duration_h)
                return -power_delivered_kw, -energy_delivered_kwh  # Negative for discharge            
        else:
            raise ValueError(f"Unknown discrete action: {action_name}")
    
    def _take_continuous_action(self, action_value: float, duration_h: float) -> Tuple[float, float]:
        """Handle continuous actions."""
        # action_value is expected to be a single float or array with one element
        if isinstance(action_value, np.ndarray):
            action_value = action_value[0]
        
        # Clamp action to valid range
        action_value = np.clip(action_value, -1.0, 1.0)
        
        # Check for idle zone
        if abs(action_value) <= self.idle_threshold:
            self.battery.idle(duration_h)
            return 0.0, 0.0
        
        if action_value > 0:
            # Positive action = charging
            # Map [idle_threshold, 1.0] to [min_charge_power, max_charge_power]
            normalized_action = (action_value - self.idle_threshold) / (1.0 - self.idle_threshold)
            charge_power = (self.battery.min_charge_power_kw + 
                          normalized_action * (self.battery.max_charge_power_kw - self.battery.min_charge_power_kw))
            
            power_used_kw, energy_stored_kwh = self.battery.charge(charge_power, duration_h)
            return power_used_kw, energy_stored_kwh
        else:
            # Negative action = discharging
            # Map [-1.0, -idle_threshold] to [max_discharge_power, min_discharge_power]
            normalized_action = (abs(action_value) - self.idle_threshold) / (1.0 - self.idle_threshold)
            discharge_power = (self.battery.min_discharge_power_kw + 
                             normalized_action * (self.battery.max_discharge_power_kw - self.battery.min_discharge_power_kw))
            
            power_delivered_kw, energy_delivered_kwh = self.battery.discharge(discharge_power, duration_h)
            return -power_delivered_kw, -energy_delivered_kwh  # Negative for discharge
    
    def step(self, action) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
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
            action using the **ACTUAL (non-lagged)** PV generation and load for the current 
            period t. The reward is based on the real financial cost or revenue from interacting
            with the grid.
            
        **Why this approach:**
        - This setup realistically models the information gap in real-world systems.
          Decisions must be made before the exact outcomes are known.
        - The agent is rewarded for the true consequences of its actions, not for how
          well it matched an estimate.
        - This encourages the agent to learn a robust policy that can handle the
          uncertainty between its estimates (from features) and the actual results.
        Args:
            action: Action to take (int for discrete, float/array for continuous)
            
        Returns:
            Tuple of (observation, reward, terminated, truncated, info)
        """
        if self._is_empty_dataset:
            raise RuntimeError("Cannot step in an environment with empty dataset. This should have been skipped during validation.")
            
        # Check if episode is already done (terminated or truncated)
        steps_taken = self.current_step - self.start_step
        if steps_taken >= self.episode_length or self.current_step >= self.total_data_steps:
            raise RuntimeError("Episode is already done and should be reset.")
        # 1. Get prices for the current period (t), which are known in advance.
        electricity_price, feed_in_price = self.data_source.get_price_data(self.current_step)
        
        # 3. Get the ACTUAL (ground truth) PV generation and load for the current period (t).
        #    This is used to calculate the real outcome of the agent's action.
        actual_pv_kwh, actual_load_kwh = self.data_source.get_ground_truth_pv_load(self.current_step)

        # 4. Convert actual energy (kWh) to average power (kW) over the 15-minute interval.
        pv_power_kw = actual_pv_kwh / 0.25
        load_power_kw = actual_load_kwh / 0.25

        # 2. Execute the agent's chosen battery action for the current period (t).
        battery_power_kw, _ = self._take_action(action, pv_power_kw, load_power_kw)

        # 5. Calculate the actual net power from/to the grid based on the true outcome.
        #    Grid Power = Household Load - PV Generation + Battery Power
        #    (Positive grid power means import, negative means export)
        grid_power_kw = load_power_kw - pv_power_kw + battery_power_kw

        # 6. Calculate the reward based on this actual grid interaction and current prices.
        reward = self._calculate_reward(grid_power_kw, electricity_price, feed_in_price)
        # Ensure reward is a native Python float
        reward = float(reward)

        # 7. Advance the simulation to the next timestep.
        self.current_step += 1
        
        # 8. Check if the episode has concluded.
        steps_taken = self.current_step - self.start_step
        
        # Termination condition: The agent has run for the desired episode length.
        terminated = bool(steps_taken >= self.episode_length)
        
        # Truncation condition: The agent has run out of data.
        truncated = bool(self.current_step >= self.total_data_steps)
        
        # 9. Get the observation for the NEXT timestep (t+1).
        #    This observation will contain lagged data from period t, preparing the agent
        #    for its next decision.
        next_obs = self._get_observation()
        
        # 10. Prepare the info dictionary with data from the completed step.
        info: Dict[str, Any] = {
            'step': self.current_step,
            'pv_generation_kwh': actual_pv_kwh,      # Report the actual values used for reward
            'load_consumption_kwh': actual_load_kwh, # Report the actual values used for reward
            'battery_power_kw': battery_power_kw,
            'battery_soc_percent': self.battery.get_soc_percent(),
            'grid_power_kw': grid_power_kw,
            'electricity_price': electricity_price,
            'feed_in_price': feed_in_price,
            'cost_eur': -reward,
        }
        # Add action information based on action type
        if self.action_type == 'discrete':
            info['action_name'] = self.actions[action]
        else:
            info['action_value'] = action

        if terminated or truncated:
            self.episode_stats['battery_cycles'] = self.battery.charge_cycles
            # Create a copy of episode_stats to prevent reset() from affecting the callback
            info['episode_stats'] = self.episode_stats.copy()
            if terminated:
                logger.info(f"Episode completed (terminated). Total cost: {self.episode_stats['total_cost']:.4f} EUR, "
                           f"Total reward: {self.episode_stats['total_reward']:.4f}")
            else:
                logger.info(f"Episode completed (truncated by data boundary). Total cost: {self.episode_stats['total_cost']:.4f} EUR, "
                           f"Total reward: {self.episode_stats['total_reward']:.4f}")
        
        return next_obs, reward, terminated, truncated, info
    
    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Reset the environment to an initial state.
        
        In 'random' mode, it picks a random starting point for the episode.
        In 'sequential' mode, it iterates through the dataset in contiguous blocks.
        
        Args:
            seed: Random seed for reproducibility
            options: Additional options
            
        Returns:
            Tuple of (initial_observation, info)
        """
        # Handle seeding
        super().reset(seed=seed)
        
        # Handle empty datasets
        if self._is_empty_dataset:
            raise RuntimeError("Cannot reset an environment with empty dataset. This should have been skipped during validation.")
        
        # Reset environment state
        if self.episode_mode == 'random':
            # For training: Allow episodes to start at ANY point in the dataset,
            # even if the full episode_length can't be completed from there.
            # The episode will just be shorter in that case (truncated by the data boundary).
            max_start_step = self.total_data_steps - 1  # Can start on the very last step
            
            # Use the environment's random number generator for reproducibility
            self.start_step = int(self.np_random.integers(0, max_start_step + 1))
        
        elif self.episode_mode == 'sequential':
            # For a full backtest (evaluation), always start at the beginning.
            # For sequential training, iterate through the data in contiguous blocks.
            if self.is_evaluation_env:
                self.start_step = 0
            else:
                self.start_step = self._next_sequential_start_step
                # Update the next start for the subsequent reset
                self._next_sequential_start_step += self.episode_length
                # If we run out of data, loop back to the beginning
                if self._next_sequential_start_step >= self.total_data_steps - self.episode_length:
                    self._next_sequential_start_step = 0

        else:
            # Default to starting at the beginning
            self.start_step = 0

        self.current_step = self.start_step

        # Reset battery
        # For evaluation, we want a consistent starting point. For training, we randomize.
        if self.is_evaluation_env:
            self.battery.reset() # Always start evaluation with default SOC
        else:
            # Randomize the starting SOC for each new training episode
            # Use the environment's random number generator for reproducibility
            random_starting_soc_percent = self.np_random.uniform(
                low=self.battery.min_soc_percent, 
                high=self.battery.max_soc_percent
            )
            self.battery.reset(soc_percent=random_starting_soc_percent)

        # Reset episode statistics
        self.episode_stats['total_cost'] = 0.0
        self.episode_stats['total_reward'] = 0.0
        self.episode_stats['grid_import_kwh'] = 0.0
        self.episode_stats['grid_export_kwh'] = 0.0
        self.episode_stats['battery_cycles'] = 0.0
        
        # Get initial observation
        initial_obs = self._get_observation()
        # Prepare info
        info: Dict[str, Any] = {
            'start_step': self.start_step,
            'current_step': self.current_step,
            'battery_soc_percent': self.battery.get_soc_percent(),
            'episode_length': self.episode_length
        }
        
        logger.info(
            f"Environment reset. Episode starts at step {self.start_step}, "
            f"length: {self.episode_length} steps, "
            f"initial SOC: {self.battery.get_soc_percent():.1f}%, "
            f"mode: {self.episode_mode}, "
            f"is_eval: {self.is_evaluation_env}"
        )
        
        return initial_obs, info
    
    def close(self):
        """Clean up environment resources."""
        pass
    
    def get_feature_names(self) -> List[str]:
        """Get the names of observation features."""
        return self.feature_names.copy()
    
    def get_action_meanings(self) -> List[str]:
        """Get the meanings of action indices."""
        if self.action_type == 'discrete':
            return self.actions.copy()
        else:
            return ['continuous: -1.0=max_discharge, 0.0=idle, +1.0=max_charge']
    
    def is_empty_dataset(self) -> bool:
        """Check if the dataset is empty (has 0 data points)."""
        return self._is_empty_dataset
    
    def should_skip_validation(self) -> bool:
        """Check if this environment should be skipped during validation (empty dataset)."""
        return self._is_empty_dataset
