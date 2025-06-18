"""
Battery control environment for RL training.
"""

import numpy as np
from typing import Tuple, Dict, Any, Optional, List
import logging

from .base_env import BaseEnv, ActionSpace, ObservationSpace
from .battery import Battery
from ..data.data_source import DataSource
from ..config.loaders import EnvironmentConfig

logger = logging.getLogger(__name__)


class BatteryControlEnv(BaseEnv):
    """
    Environment for residential battery control using renewable energy.
    
    State space: All features from processed_features.parquet + battery SoC
    Action space: Discrete actions (charge, idle, discharge) or continuous control
    Reward: Negative electricity cost (cost minimization)
    """
    
    def __init__(self, data_source: DataSource, battery: Battery, config: EnvironmentConfig):
        """
        Initialize the battery control environment.
        
        Args:
            data_source: Data source for features
            battery: Battery simulation instance
            config: Environment configuration
        """
        super().__init__()
        
        self.data_source = data_source
        self.battery = battery
        self.config = config
        
        # Episode configuration
        self.episode_length_hours = config.episode_config.episode_length_hours
        self.episode_length_steps = int(self.episode_length_hours * 4)  # 15min intervals
        self.random_start = config.episode_config.random_start
        self.allow_early_termination = config.episode_config.allow_early_termination
        
        # Action space setup
        self.action_space_config = config.action_space
        if self.action_space_config.type == "discrete":
            self.action_names = self.action_space_config.actions
            self.action_space = ActionSpace(len(self.action_names))
        else:
            raise NotImplementedError("Continuous action space not yet implemented")
        
        # Observation space setup (features + battery SoC)
        self.num_features = data_source.get_num_features()
        self.observation_space = ObservationSpace(
            shape=(self.num_features + 1,),  # +1 for battery SoC
            dtype=np.float32
        )
        
        # State variables
        self.current_timestep = 0
        self.episode_start_timestep = 0
        self.current_step = 0
        self.done = False
        
        # Episode tracking
        self.episode_reward = 0.0
        self.episode_cost = 0.0
        self.episode_energy_charged = 0.0
        self.episode_energy_discharged = 0.0
        self.episode_grid_energy = 0.0
        
        # Get price and consumption data
        self.electricity_prices, self.feed_in_prices = data_source.get_price_columns()
        self.pv_generation, self.load_consumption = data_source.get_pv_load_columns()
        
        logger.info(f"Environment initialized with {self.num_features} features")
        logger.info(f"Action space: {self.action_names}")
        logger.info(f"Episode length: {self.episode_length_hours} hours ({self.episode_length_steps} steps)")
    
    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        """
        Reset the environment to start a new episode.
        
        Args:
            seed: Random seed for reproducibility
            
        Returns:
            Initial observation
        """
        if seed is not None:
            np.random.seed(seed)
        
        # Reset battery to initial state
        self.battery.reset()
        
        # Choose episode start point
        if self.random_start:
            max_start = len(self.data_source) - self.episode_length_steps
            if max_start <= 0:
                raise ValueError(f"Data too short for episode length {self.episode_length_steps}")
            self.episode_start_timestep = np.random.randint(0, max_start)
        else:
            self.episode_start_timestep = 0
        
        self.current_timestep = self.episode_start_timestep
        self.current_step = 0
        self.done = False
        
        # Reset episode tracking
        self.episode_reward = 0.0
        self.episode_cost = 0.0
        self.episode_energy_charged = 0.0
        self.episode_energy_discharged = 0.0
        self.episode_grid_energy = 0.0
        
        # Get initial observation
        observation = self._get_observation()
        
        logger.debug(f"Episode reset at timestep {self.episode_start_timestep}, "
                    f"battery SoC: {self.battery.get_soc_percent():.1f}%")
        
        return observation
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        """
        Take a step in the environment.
        
        Args:
            action: Action index (0=charge, 1=idle, 2=discharge for discrete)
            
        Returns:
            Tuple of (observation, reward, done, info)
        """
        if self.done:
            raise RuntimeError("Environment is done. Call reset() to start new episode.")
        
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action {action}. Must be in range [0, {self.action_space.n})")
        
        # Execute action and calculate reward
        reward, info = self._execute_action(action)
        
        # Update state
        self.current_step += 1
        self.current_timestep += 1
        self.episode_reward += reward
        
        # Check if episode is done
        self.done = (self.current_step >= self.episode_length_steps or 
                    self.current_timestep >= len(self.data_source))
        
        # Get next observation
        if not self.done:
            observation = self._get_observation()
        else:
            # Return final observation (same as current)
            observation = self._get_observation()
            info['episode_summary'] = self._get_episode_summary()
        
        return observation, reward, self.done, info
    
    def _execute_action(self, action: int) -> Tuple[float, Dict[str, Any]]:
        """
        Execute the chosen action and calculate reward.
        
        Args:
            action: Action index
            
        Returns:
            Tuple of (reward, info_dict)
        """
        action_name = self.action_names[action]
        duration_h = 0.25  # 15 minutes
        
        # Get current market data
        current_price = self.electricity_prices[self.current_timestep] / 1000  # EUR/kWh
        current_feed_in = self.feed_in_prices[self.current_timestep] / 1000  # EUR/kWh
        current_pv = self.pv_generation[self.current_timestep]  # kWh
        current_load = self.load_consumption[self.current_timestep]  # kWh
        
        # Execute battery action
        battery_power = 0.0
        if action_name == "charge":
            # Charge at maximum power
            max_charge_power = self.battery.max_charge_power
            energy_from_grid = self.battery.charge(max_charge_power, duration_h)
            battery_power = -energy_from_grid  # Negative = consuming from grid
            self.episode_energy_charged += energy_from_grid
            
        elif action_name == "discharge":
            # Discharge at maximum power
            max_discharge_power = self.battery.max_discharge_power
            energy_to_grid = self.battery.discharge(max_discharge_power, duration_h)
            battery_power = energy_to_grid  # Positive = providing to grid
            self.episode_energy_discharged += energy_to_grid
            
        elif action_name == "idle":
            # Do nothing
            battery_power = 0.0
        
        # Calculate net grid interaction
        # Positive = selling to grid, Negative = buying from grid
        net_grid_power = current_pv - current_load + battery_power
        
        # Calculate cost/income
        cost = 0.0
        if net_grid_power < 0:
            # Buying from grid
            cost = abs(net_grid_power) * current_price
        else:
            # Selling to grid (negative cost = income)
            cost = -net_grid_power * current_feed_in
        
        # Reward is negative cost (cost minimization)
        reward = -cost * self.config.reward_config.cost_penalty_multiplier
        
        # Add battery degradation cost if configured
        if self.config.reward_config.battery_degradation_cost_per_cycle > 0:
            cycle_cost = (abs(battery_power) / self.battery.capacity_kwh * 
                         self.config.reward_config.battery_degradation_cost_per_cycle)
            reward -= cycle_cost
        
        # Update episode tracking
        self.episode_cost += cost
        self.episode_grid_energy += abs(net_grid_power) if net_grid_power < 0 else 0
        
        # Prepare info dictionary
        info = {
            'action_name': action_name,
            'battery_power_kw': battery_power / duration_h,
            'battery_soc_percent': self.battery.get_soc_percent(),
            'electricity_price_eur_kwh': current_price,
            'feed_in_price_eur_kwh': current_feed_in,
            'pv_generation_kwh': current_pv,
            'load_consumption_kwh': current_load,
            'net_grid_power_kwh': net_grid_power,
            'cost_eur': cost,
            'reward': reward,
            'timestep': self.current_timestep
        }
        
        return reward, info
    
    def _get_observation(self) -> np.ndarray:
        """
        Get current observation (features + battery SoC).
        
        Returns:
            Observation vector
        """
        if self.current_timestep >= len(self.data_source):
            # Return last available observation
            features = self.data_source.get_timestep(len(self.data_source) - 1)
        else:
            features = self.data_source.get_timestep(self.current_timestep)
        
        # Add battery SoC as additional feature (normalized to 0-1)
        battery_soc_normalized = self.battery.get_soc_percent() / 100.0
        
        # Combine features and battery SoC
        observation = np.concatenate([features, [battery_soc_normalized]])
        
        return observation.astype(np.float32)
    
    def _get_episode_summary(self) -> Dict[str, Any]:
        """
        Get summary statistics for the completed episode.
        
        Returns:
            Episode summary dictionary
        """
        return {
            'episode_length_steps': self.current_step,
            'episode_reward': self.episode_reward,
            'episode_cost_eur': self.episode_cost,
            'episode_energy_charged_kwh': self.episode_energy_charged,
            'episode_energy_discharged_kwh': self.episode_energy_discharged,
            'episode_grid_energy_kwh': self.episode_grid_energy,
            'final_battery_soc_percent': self.battery.get_soc_percent(),
            'battery_cycles': self.battery.charge_cycles,
            'average_reward_per_step': self.episode_reward / max(self.current_step, 1),
            'cost_per_kwh_consumed': (self.episode_cost / max(self.episode_grid_energy, 1) 
                                     if self.episode_grid_energy > 0 else 0)
        }
    
    def render(self, mode: str = 'human') -> Any:
        """
        Render the current state of the environment.
        
        Args:
            mode: Rendering mode ('human' or 'array')
            
        Returns:
            Rendered output
        """
        if mode == 'human':
            battery_state = self.battery.get_state_dict()
            print(f"Step: {self.current_step}/{self.episode_length_steps}")
            print(f"Timestep: {self.current_timestep}")
            print(f"Battery SoC: {battery_state['soc_percent']:.1f}% "
                  f"({battery_state['soc_kwh']:.2f} kWh)")
            print(f"Episode reward: {self.episode_reward:.4f}")
            print(f"Episode cost: {self.episode_cost:.4f} EUR")
            print("-" * 50)
        
        elif mode == 'array':
            return {
                'step': self.current_step,
                'timestep': self.current_timestep,
                'battery_soc': self.battery.get_soc_percent(),
                'episode_reward': self.episode_reward,
                'episode_cost': self.episode_cost
            }
    
    def get_action_meanings(self) -> List[str]:
        """Get human-readable action meanings."""
        return self.action_names.copy()
    
    def get_random_action(self) -> int:
        """Get a random valid action."""
        return self.action_space.sample()
    
    def get_state_dict(self) -> Dict[str, Any]:
        """
        Get complete environment state as dictionary.
        
        Returns:
            Dictionary with environment state
        """
        return {
            'current_step': self.current_step,
            'current_timestep': self.current_timestep,
            'episode_start_timestep': self.episode_start_timestep,
            'done': self.done,
            'episode_reward': self.episode_reward,
            'episode_cost': self.episode_cost,
            'battery_state': self.battery.get_state_dict(),
            'observation_space_shape': self.observation_space.shape,
            'action_space_size': self.action_space.n,
            'action_names': self.action_names
        }
