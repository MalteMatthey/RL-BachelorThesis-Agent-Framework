"""
Battery simulation module for residential energy storage systems.
"""
from typing import Dict, Any, Tuple
import logging

logger = logging.getLogger(__name__)

class Battery:
    """
    Simulates a residential battery energy storage system.
    
    Handles charging/discharging operations with realistic constraints including:
    - Capacity limits (configurable min/max SOC, default 15%-90%)
    - Power limits (max charge/discharge rates)
    - Efficiency losses
    - Energy balance calculations
    """
    
    def __init__(self, config: Dict[str, Any], initial_soc_percent: float = 50.0):
        """
        Initialize the battery with configuration parameters.
        Args:
            config: Battery configuration dictionary with keys:
                - battery_capacity_kwh: Total battery capacity in kWh
                - battery_efficiency: Round-trip efficiency (0-1)
                - battery_max_charge_power: Maximum charging power in kW
                - battery_max_discharge_power: Maximum discharging power in kW
                - battery_min_soc_percent: Minimum allowed SOC (default 15%)
                - battery_max_soc_percent: Maximum allowed SOC (default 90%)
            initial_soc_percent: Initial state of charge as percentage (0-100)
            
        Raises:
            ValueError: If configuration parameters are invalid
        """
        # Validate configuration
        required_keys = [
            'battery_capacity_kwh',
            'battery_efficiency', 
            'battery_max_charge_power',
            'battery_max_discharge_power'
        ]
        
        for key in required_keys:
            if key not in config:
                raise ValueError(f"Missing required battery configuration: {key}")
        # Store configuration
        self.capacity_kwh = float(config['battery_capacity_kwh'])
        self.efficiency = float(config['battery_efficiency'])
        self.max_charge_power_kw = float(config['battery_max_charge_power'])
        self.max_discharge_power_kw = float(config['battery_max_discharge_power'])
        
        # Minimum power levels (default to 10% of max power)
        self.min_charge_power_kw = float(config.get('battery_min_charge_power', self.max_charge_power_kw * 0.1))
        self.min_discharge_power_kw = float(config.get('battery_min_discharge_power', self.max_discharge_power_kw * 0.1))
        
        # SOC limits (default to 15%-90% for battery longevity)
        self.min_soc_percent = float(config.get('battery_min_soc_percent', 15.0))
        self.max_soc_percent = float(config.get('battery_max_soc_percent', 90.0))
        
        # Convert SOC limits to kWh
        self.min_soc_kwh = (self.min_soc_percent / 100.0) * self.capacity_kwh
        self.max_soc_kwh = (self.max_soc_percent / 100.0) * self.capacity_kwh
        
        # Validate parameters
        if self.capacity_kwh <= 0:
            raise ValueError("Battery capacity must be positive")
        if not (0 < self.efficiency <= 1):
            raise ValueError("Battery efficiency must be between 0 and 1")
        if self.max_charge_power_kw <= 0:
            raise ValueError("Max charge power must be positive")
        if self.max_discharge_power_kw <= 0:
            raise ValueError("Max discharge power must be positive")
        if self.min_charge_power_kw <= 0 or self.min_charge_power_kw > self.max_charge_power_kw:
            raise ValueError("Min charge power must be positive and <= max charge power")
        if self.min_discharge_power_kw <= 0 or self.min_discharge_power_kw > self.max_discharge_power_kw:
            raise ValueError("Min discharge power must be positive and <= max discharge power")
        if not (0 <= self.min_soc_percent < self.max_soc_percent <= 100):
            raise ValueError("SOC limits must satisfy: 0 <= min_soc < max_soc <= 100")
        if not (self.min_soc_percent <= initial_soc_percent <= self.max_soc_percent):
            raise ValueError(f"Initial SOC must be between {self.min_soc_percent}% and {self.max_soc_percent}%")
        
        # Initialize state
        self.soc_kwh = (initial_soc_percent / 100.0) * self.capacity_kwh
        self.initial_soc_kwh = self.soc_kwh
        
        # Statistics tracking
        self.total_energy_charged = 0.0
        self.total_energy_discharged = 0.0
        self.charge_cycles = 0.0
        
        logger.info(f"Initialized battery: {self.capacity_kwh:.1f} kWh capacity, "
                   f"{self.max_charge_power_kw:.1f} kW max charge ({self.min_charge_power_kw:.1f} kW min), "
                   f"{self.max_discharge_power_kw:.1f} kW max discharge ({self.min_discharge_power_kw:.1f} kW min), "
                   f"SOC limits: {self.min_soc_percent:.1f}%-{self.max_soc_percent:.1f}%, "
                   f"{initial_soc_percent:.1f}% initial SOC")
    
    def charge(self, power_kw: float, duration_h: float = 0.25) -> Tuple[float, float]:
        """
        Charge the battery with specified power for given duration.
        
        Args:
            power_kw: Charging power in kW (positive value)
            duration_h: Duration in hours (default 0.25h = 15 minutes)
            
        Returns:
            Tuple of (actual_power_used_kw, energy_stored_kwh)
        """
        if power_kw < 0:
            raise ValueError("Charging power must be non-negative")
        
        if duration_h <= 0:
            raise ValueError("Duration must be positive")
        
        # Limit charging power to maximum
        actual_power_kw = min(power_kw, self.max_charge_power_kw)
        
        # Calculate energy to be added (before efficiency losses)
        energy_input_kwh = actual_power_kw * duration_h
        
        # Apply charging efficiency
        energy_stored_kwh = energy_input_kwh * self.efficiency
        # Check capacity constraints (respect max SOC limit)
        available_capacity = self.max_soc_kwh - self.soc_kwh
        energy_stored_kwh = min(energy_stored_kwh, available_capacity)
        
        # Recalculate actual power based on constraints
        if energy_input_kwh > 0:
            actual_power_kw = (energy_stored_kwh / self.efficiency) / duration_h
        else:
            actual_power_kw = 0.0
        
        # Update state
        self.soc_kwh += energy_stored_kwh
        self.total_energy_charged += energy_stored_kwh
        
        # Track charging cycles (simplified: count full cycles)
        self.charge_cycles += energy_stored_kwh / self.capacity_kwh
        
        return actual_power_kw, energy_stored_kwh
    
    def discharge(self, power_kw: float, duration_h: float = 0.25) -> Tuple[float, float]:
        """
        Discharge the battery with specified power for given duration.
        
        Args:
            power_kw: Discharging power in kW (positive value)
            duration_h: Duration in hours (default 0.25h = 15 minutes)
            
        Returns:
            Tuple of (actual_power_delivered_kw, energy_delivered_kwh)
        """
        if power_kw < 0:
            raise ValueError("Discharging power must be non-negative")
        
        if duration_h <= 0:
            raise ValueError("Duration must be positive")
        
        # Limit discharging power to maximum
        actual_power_kw = min(power_kw, self.max_discharge_power_kw)
        
        # Calculate energy to be delivered
        energy_output_kwh = actual_power_kw * duration_h
        # Check available energy (account for discharge efficiency and min SOC limit)
        available_energy = max(0, (self.soc_kwh - self.min_soc_kwh) * self.efficiency)
        energy_output_kwh = min(energy_output_kwh, available_energy)
        
        # Calculate actual energy removed from battery (before efficiency)
        energy_removed_kwh = energy_output_kwh / self.efficiency
        
        # Recalculate actual power based on constraints
        if energy_output_kwh > 0:
            actual_power_kw = energy_output_kwh / duration_h
        else:
            actual_power_kw = 0.0
        
        # Update state
        self.soc_kwh -= energy_removed_kwh
        self.total_energy_discharged += energy_output_kwh
        
        # Track discharge cycles
        self.charge_cycles += energy_removed_kwh / self.capacity_kwh
        
        return actual_power_kw, energy_output_kwh
    
    def idle(self, duration_h: float = 0.25) -> Tuple[float, float]:
        """
        Keep battery idle (no charging or discharging).
        
        Args:
            duration_h: Duration in hours (for consistency with other methods)
            
        Returns:
            Tuple of (0.0, 0.0) representing no power and no energy change
        """
        # In a more sophisticated model, we could add self-discharge here
        return 0.0, 0.0
    
    def get_soc_percent(self) -> float:
        """
        Get current state of charge as percentage.
        
        Returns:
            SOC as percentage (0-100)
        """
        return (self.soc_kwh / self.capacity_kwh) * 100.0
    
    def get_soc_kwh(self) -> float:
        """
        Get current state of charge in kWh.
        
        Returns:
            SOC in kWh
        """
        return self.soc_kwh
    
    def get_available_charge_power(self) -> float:
        """
        Get maximum power available for charging.
        
        Returns:
            Available charging power in kW
        """
        if self.soc_kwh >= self.max_soc_kwh:
            return 0.0
        return self.max_charge_power_kw
    
    def get_available_discharge_power(self) -> float:
        """
        Get maximum power available for discharging.
        
        Returns:
            Available discharging power in kW
        """
        if self.soc_kwh <= self.min_soc_kwh:
            return 0.0
        return self.max_discharge_power_kw
    
    def reset(self, soc_percent: float = None) -> None:
        """
        Reset battery to initial or specified state.
        
        Args:
            soc_percent: Target SOC percentage. If None, use initial SOC.
        """

        if soc_percent is None:
            self.soc_kwh = self.initial_soc_kwh
        else:
            if not (self.min_soc_percent <= soc_percent <= self.max_soc_percent):
                raise ValueError(f"SOC must be between {self.min_soc_percent}% and {self.max_soc_percent}%")
            self.soc_kwh = (soc_percent / 100.0) * self.capacity_kwh
        
        # Reset statistics
        self.total_energy_charged = 0.0
        self.total_energy_discharged = 0.0
        self.charge_cycles = 0.0
    
    def __str__(self) -> str:
        """String representation of battery state."""
        return (f"Battery({self.capacity_kwh:.1f}kWh, "
                f"SOC={self.get_soc_percent():.1f}%, "
                f"P_charge={self.max_charge_power_kw:.1f}kW, "
                f"P_discharge={self.max_discharge_power_kw:.1f}kW)")
    
    def __repr__(self) -> str:
        """Detailed representation of battery state."""
        return self.__str__()
