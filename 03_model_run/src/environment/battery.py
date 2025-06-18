"""
Battery simulation class for the RL environment.
"""

import numpy as np
from typing import Tuple, Dict, Any, Union
import logging

logger = logging.getLogger(__name__)


class Battery:
    """
    Simulates a residential battery for energy storage.
    Handles charging, discharging, and state of charge management.
    """
    
    def __init__(self, config_or_capacity, max_charge_power: float = None, 
                 max_discharge_power: float = None, efficiency: float = None, 
                 initial_soc_percent: float = None):
        """
        Initialize the battery simulation.
        
        Args:
            config_or_capacity: Either a BatteryConfig object or capacity_kwh float
            max_charge_power: Maximum charging power in kW (if not using config)
            max_discharge_power: Maximum discharging power in kW (if not using config)
            efficiency: Round-trip efficiency (0-1) (if not using config)
            initial_soc_percent: Initial state of charge as percentage (0-100) (if not using config)
        """        # Handle both BatteryConfig object and individual parameters
        if hasattr(config_or_capacity, 'capacity_kwh'):
            # BatteryConfig object
            config = config_or_capacity
            self.capacity_kwh = config.capacity_kwh
            self.max_charge_power = config.max_charge_power
            self.max_discharge_power = config.max_discharge_power
            self.efficiency = config.efficiency
            self.initial_soc_percent = config.initial_soc_percent
        else:
            # Individual parameters (backward compatibility)
            self.capacity_kwh = config_or_capacity
            self.max_charge_power = max_charge_power
            self.max_discharge_power = max_discharge_power
            self.efficiency = efficiency if efficiency is not None else 0.95
            self.initial_soc_percent = initial_soc_percent if initial_soc_percent is not None else 50.0
        
        # Current state
        self.soc_kwh = (self.initial_soc_percent / 100.0) * self.capacity_kwh
        self.total_energy_charged = 0.0
        self.total_energy_discharged = 0.0
        self.charge_cycles = 0.0
        
        # Validate parameters
        self._validate_parameters()
        
        logger.info(f"Battery initialized: {self.capacity_kwh:.2f} kWh capacity, "
                   f"{self.max_charge_power:.2f} kW max charge, "
                   f"{self.max_discharge_power:.2f} kW max discharge, "
                   f"{self.efficiency:.2%} efficiency")
    
    def _validate_parameters(self) -> None:
        """Validate battery parameters."""
        if self.capacity_kwh <= 0:
            raise ValueError("Battery capacity must be positive")
        
        if self.max_charge_power <= 0:
            raise ValueError("Max charge power must be positive")
        
        if self.max_discharge_power <= 0:
            raise ValueError("Max discharge power must be positive")
        
        if not 0 < self.efficiency <= 1:
            raise ValueError("Efficiency must be between 0 and 1")
        
        if not 0 <= self.initial_soc_percent <= 100:
            raise ValueError("Initial SoC percent must be between 0 and 100")
    
    def charge(self, power_kw: float, duration_h: float) -> float:
        """
        Charge the battery for a given duration.
        
        Args:
            power_kw: Charging power in kW (positive value)
            duration_h: Duration in hours
            
        Returns:
            Actual energy charged in kWh
        """
        if power_kw < 0:
            raise ValueError("Charging power must be non-negative")
        
        if duration_h <= 0:
            raise ValueError("Duration must be positive")
        
        # Limit charging power to maximum
        actual_power = min(power_kw, self.max_charge_power)
        
        # Calculate energy to charge (considering efficiency)
        energy_to_charge = actual_power * duration_h * self.efficiency
        
        # Limit by available capacity
        available_capacity = self.capacity_kwh - self.soc_kwh
        actual_energy_charged = min(energy_to_charge, available_capacity)
        
        # Update state
        self.soc_kwh += actual_energy_charged
        self.total_energy_charged += actual_energy_charged / self.efficiency  # Grid energy
        
        # Update charge cycles (simplified: each kWh charged = 1/capacity cycles)
        self.charge_cycles += (actual_energy_charged / self.efficiency) / self.capacity_kwh
        
        return actual_energy_charged / self.efficiency  # Return grid energy consumed
    
    def discharge(self, power_kw: float, duration_h: float) -> float:
        """
        Discharge the battery for a given duration.
        
        Args:
            power_kw: Discharging power in kW (positive value)
            duration_h: Duration in hours
            
        Returns:
            Actual energy discharged in kWh
        """
        if power_kw < 0:
            raise ValueError("Discharging power must be non-negative")
        
        if duration_h <= 0:
            raise ValueError("Duration must be positive")
        
        # Limit discharging power to maximum
        actual_power = min(power_kw, self.max_discharge_power)
        
        # Calculate energy to discharge
        energy_to_discharge = actual_power * duration_h
        
        # Limit by available energy
        available_energy = self.soc_kwh
        actual_energy_discharged = min(energy_to_discharge, available_energy)
        
        # Update state
        self.soc_kwh -= actual_energy_discharged
        self.total_energy_discharged += actual_energy_discharged * self.efficiency
        
        return actual_energy_discharged * self.efficiency  # Return usable energy
    
    def get_soc_kwh(self) -> float:
        """Get current state of charge in kWh."""
        return self.soc_kwh
    
    def get_soc_percent(self) -> float:
        """Get current state of charge as percentage (0-100)."""
        return (self.soc_kwh / self.capacity_kwh) * 100.0
    
    def get_available_charge_capacity(self) -> float:
        """Get available charging capacity in kWh."""
        return self.capacity_kwh - self.soc_kwh
    
    def get_available_discharge_capacity(self) -> float:
        """Get available discharging capacity in kWh."""
        return self.soc_kwh
    
    def can_charge(self, energy_kwh: float) -> bool:
        """Check if battery can accept the given energy."""
        return energy_kwh <= self.get_available_charge_capacity()
    
    def can_discharge(self, energy_kwh: float) -> bool:
        """Check if battery can provide the given energy."""
        return energy_kwh <= self.get_available_discharge_capacity()
    
    def reset(self, soc_percent: float = None) -> None:
        """
        Reset battery to initial or specified state.
        
        Args:
            soc_percent: State of charge percentage (uses initial if None)
        """
        if soc_percent is None:
            soc_percent = self.initial_soc_percent
        
        if not 0 <= soc_percent <= 100:
            raise ValueError("SoC percent must be between 0 and 100")
        
        self.soc_kwh = (soc_percent / 100.0) * self.capacity_kwh
        self.total_energy_charged = 0.0
        self.total_energy_discharged = 0.0
        self.charge_cycles = 0.0
        
        logger.debug(f"Battery reset to {soc_percent:.1f}% SoC ({self.soc_kwh:.2f} kWh)")
    
    def get_max_charge_energy(self, duration_h: float) -> float:
        """
        Get maximum energy that can be charged in given duration.
        
        Args:
            duration_h: Duration in hours
            
        Returns:
            Maximum energy that can be charged in kWh
        """
        max_energy_by_power = self.max_charge_power * duration_h * self.efficiency
        max_energy_by_capacity = self.get_available_charge_capacity()
        return min(max_energy_by_power, max_energy_by_capacity)
    
    def get_max_discharge_energy(self, duration_h: float) -> float:
        """
        Get maximum energy that can be discharged in given duration.
        
        Args:
            duration_h: Duration in hours
            
        Returns:
            Maximum energy that can be discharged in kWh
        """
        max_energy_by_power = self.max_discharge_power * duration_h
        max_energy_by_capacity = self.get_available_discharge_capacity()
        return min(max_energy_by_power, max_energy_by_capacity)
    
    def get_state_dict(self) -> Dict[str, Any]:
        """
        Get complete battery state as dictionary.
        
        Returns:
            Dictionary with all battery state information
        """
        return {
            'soc_kwh': self.soc_kwh,
            'soc_percent': self.get_soc_percent(),
            'capacity_kwh': self.capacity_kwh,
            'max_charge_power': self.max_charge_power,
            'max_discharge_power': self.max_discharge_power,
            'efficiency': self.efficiency,
            'available_charge_capacity': self.get_available_charge_capacity(),
            'available_discharge_capacity': self.get_available_discharge_capacity(),
            'total_energy_charged': self.total_energy_charged,
            'total_energy_discharged': self.total_energy_discharged,
            'charge_cycles': self.charge_cycles
        }
    
    def __str__(self) -> str:
        """String representation of battery state."""
        return (f"Battery(SoC: {self.get_soc_percent():.1f}% "
                f"({self.soc_kwh:.2f}/{self.capacity_kwh:.2f} kWh))")
    
    def __repr__(self) -> str:
        """Detailed representation of battery."""
        return (f"Battery(capacity={self.capacity_kwh:.2f}kWh, "
                f"soc={self.get_soc_percent():.1f}%, "
                f"max_charge={self.max_charge_power:.2f}kW, "
                f"max_discharge={self.max_discharge_power:.2f}kW, "
                f"efficiency={self.efficiency:.2%})")
