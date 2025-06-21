"""
Rule-based battery control test script.

Implements the following rules for household battery management:
1. Self-consumption: Use PV power directly in the household first
2. Battery charging: Store surplus in the battery (if not full)
3. Feed into grid: Only when the battery is full
4. Battery discharging: Discharge when needed, if there is no PV power
5. Draw from grid: Only when the battery is empty & no PV

This script uses the existing environment logic and data from run_001_initial_minimal_dqn_test
to test a simple rule-based approach against the RL agents.
"""
import sys
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, Optional
import matplotlib.pyplot as plt

# Add project root to path
sys.path.append(str(Path(__file__).parent))

# Custom imports
from src.config.loaders import load_household_config
from src.data.data_source import DataSource
from src.training.factories import create_environment
from src.environment.battery import Battery

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

SET_PARQUET_NAME = "processed_features.parquet_train"


class RuleBasedAgent:
    """
    Rule-based agent that implements simple battery control rules.
    """
    
    def __init__(self, battery: Battery, use_continuous: bool = False):
        """
        Initialize the rule-based agent.
        
        Args:
            battery: Battery instance to get state information
            use_continuous: Whether to use continuous action space (True) or discrete (False)
        """
        self.battery = battery
        self.use_continuous = use_continuous
        logger.info(f"Initialized rule-based agent with {'continuous' if use_continuous else 'discrete'} actions")
    
    def get_action(self, observation: np.ndarray, pv_power_kw: float, load_power_kw: float) -> Any:
        """
        Get the rule-based action based on current state.
        
        Rules implemented:
        1. Self-consumption: Use PV power directly in the household first
        2. Battery charging: Store surplus in the battery (if not full)
        3. Feed into grid: Only when the battery is full
        4. Battery discharging: Discharge when needed, if there is no PV power
        5. Draw from grid: Only when the battery is empty & no PV power 
        
        Args:
            observation: Current observation from environment
            pv_power_kw: Current PV generation power
            load_power_kw: Current household load power
            
        Returns:
            Action (int for discrete, float for continuous)
        """
        battery_soc_percent = observation[-1]  # Battery SOC is last element
        
        # Calculate PV surplus/deficit
        pv_surplus = pv_power_kw - load_power_kw  # Positive = surplus, negative = deficit
        
        # Decision logic based on the 5 rules
        if pv_surplus > 0:
            # We have PV surplus after covering household load (Rule 1 already satisfied)
            
            # Check if battery is full (Rule 3: feed into grid only when battery full)
            if battery_soc_percent >= self.battery.max_soc_percent:
                # Battery is full, let surplus feed into grid (idle action)
                return self._get_idle_action()
            else:
                # Battery not full, charge with surplus (Rule 2)
                charge_power = min(pv_surplus, self.battery.max_charge_power_kw)
                return self._get_charge_action(charge_power)
        
        elif pv_surplus < 0:
            # We have a deficit (load > PV), need additional power (Rule 4 & 5)
            deficit = abs(pv_surplus)
            
            # Check if we can discharge from battery (Rule 4: discharge when needed, no PV)
            if battery_soc_percent > self.battery.min_soc_percent:
                # Battery has energy, discharge to meet deficit
                discharge_power = min(deficit, self.battery.max_discharge_power_kw)
                return self._get_discharge_action(discharge_power)
            else:
                # Battery is empty, grid power will be used automatically (Rule 5)
                return self._get_idle_action()
        
        else:
            # Perfect balance (pv_surplus == 0), no action needed
            return self._get_idle_action()
    
    def _get_idle_action(self) -> Any:
        """Get idle action for the configured action space."""
        if self.use_continuous:
            return np.array([0.0], dtype=np.float32)
        else:
            return 0  # 'idle' is typically index 0
    
    def _get_charge_action(self, power_kw: float) -> Any:
        """Get charge action for the specified power."""
        if self.use_continuous:
            # Map power to [-1, 1] range where +1 = max_charge_power
            action_value = power_kw / self.battery.max_charge_power_kw
            return np.array([action_value], dtype=np.float32)
        else:
            # Use charge_surplus action for intelligent charging
            return self._get_discrete_action_index('charge_surplus')
    
    def _get_discharge_action(self, power_kw: float) -> Any:
        """Get discharge action for the specified power."""
        if self.use_continuous:
            # Map power to [-1, 1] range where -1 = max_discharge_power
            action_value = -power_kw / self.battery.max_discharge_power_kw
            return np.array([action_value], dtype=np.float32)
        else:
            # Use discharge_to_load action for intelligent discharging
            return self._get_discrete_action_index('discharge_to_load')
    
    def _get_discrete_action_index(self, action_name: str) -> int:
        """Get the index for a discrete action name."""
        # Standard discrete actions for the environment
        actions = [
            'idle',
            'charge_1/8', 'charge_2/8', 'charge_3/8', 'charge_4/8',
            'charge_5/8', 'charge_6/8', 'charge_7/8', 'charge_8/8',
            'discharge_1/8', 'discharge_2/8', 'discharge_3/8', 'discharge_4/8',
            'discharge_5/8', 'discharge_6/8', 'discharge_7/8', 'discharge_8/8',
            'charge_surplus', 'discharge_to_load'
        ]
        
        try:
            return actions.index(action_name)
        except ValueError:
            logger.warning(f"Action '{action_name}' not found, using idle")
            return 0


def run_rule_based_simulation(
    run_folder_name: str = "run_001_initial_minimal_dqn_test",
    use_continuous: bool = False,
    max_steps: Optional[int] = None
) -> Dict[str, Any]:
    """
    Run the rule-based simulation on the specified dataset.
    
    Args:
        run_folder_name: Name of the run folder containing data and configs
        use_continuous: Whether to use continuous action space
        max_steps: Maximum number of steps to run (None for full episode)
        
    Returns:
        Dictionary containing simulation results
    """
    logger.info("=== Starting Rule-Based Battery Control Simulation ===")
    logger.info(f"Run folder: {run_folder_name}")
    logger.info(f"Action space: {'continuous' if use_continuous else 'discrete'}")
    
    # Load configurations and data
    run_path = Path(run_folder_name)
    if not run_path.is_absolute():
        run_path = Path(__file__).parent.parent / "runs" / run_folder_name
    logger.info("Loading configurations and data...")
    # Load household config (battery specs, etc.)
    household_config = load_household_config(run_path / "household_config.json")
    # Create our own environment config independent of the original RL algorithm
    action_space_type = 'continuous' if use_continuous else 'discrete'
    env_config: Dict[str, Any] = {
        'action_space': {
            'type': action_space_type,
            'idle_threshold': 0.05
        },
        'episode_config': {
            'episode_type': 'yearly',
            'timestep_duration_minutes': 15
        }
    }
    
    # We don't need to validate compatibility since we're using our own config
    logger.info(f"Using rule-based environment config: {action_space_type} action space")
    
    # Load data
    features_file = run_path / SET_PARQUET_NAME
    
    if not features_file.exists():
        raise FileNotFoundError(f"No features file found in {run_path}")
    data_source = DataSource(features_file)
    logger.info(f"Loaded data with {len(data_source)} timesteps")
    
    # Create environment
    logger.info("Creating environment...")
    results_dir = run_path / "rule_based_results"
    results_dir.mkdir(exist_ok=True)
    log_dir = results_dir / "logs"
    log_dir.mkdir(exist_ok=True)
    
    env = create_environment(data_source, household_config, env_config, log_dir)
    
    # Access the actual battery from the unwrapped environment
    battery_env = env.unwrapped if hasattr(env, 'unwrapped') else env
    while hasattr(battery_env, 'env') and not hasattr(battery_env, 'battery'):
        battery_env = battery_env.env
    
    # Create rule-based agent
    agent = RuleBasedAgent(battery_env.battery, use_continuous=use_continuous)
    
    # Run simulation
    logger.info("Starting simulation...")
    obs, info = env.reset()
    
    # Track results
    step_results = []
    total_steps = min(max_steps, len(data_source)) if max_steps else len(data_source)
    
    for step in range(total_steps):
        # Get current PV and load data (ground truth for decision making)
        pv_power_kw, load_power_kw = data_source.get_ground_truth_pv_load(step)
        
        # Convert from kWh (15-min intervals) to kW power
        pv_power_kw = pv_power_kw * 4  # kWh * 4 = kW for 15-min intervals
        load_power_kw = load_power_kw * 4
        
        # Get rule-based action
        action = agent.get_action(obs, pv_power_kw, load_power_kw)
        
        # Take step in environment
        obs, reward, terminated, truncated, info = env.step(action)
        
        # Store step results
        step_data = {
            'step': step,
            'pv_power_kw': pv_power_kw,
            'load_power_kw': load_power_kw,
            'battery_soc_percent': info['battery_soc_percent'],
            'battery_power_kw': info['battery_power_kw'],
            'grid_power_kw': info['grid_power_kw'],
            'reward': reward,
            'cost_eur': -reward,  # Reward is negative cost
            'action': action if use_continuous else action
        }
        step_results.append(step_data)
        
        # Log progress
        if step % 1000 == 0:
            logger.info(f"Step {step}/{total_steps} - SOC: {info['battery_soc_percent']:.1f}% - Reward: {reward:.4f}")
        
        if terminated or truncated:
            break
    
    # Create results DataFrame
    results_df = pd.DataFrame(step_results)
    
    # Calculate summary statistics
    total_cost = results_df['cost_eur'].sum()
    total_grid_import = results_df[results_df['grid_power_kw'] > 0]['grid_power_kw'].sum() * 0.25  # Convert to kWh
    total_grid_export = abs(results_df[results_df['grid_power_kw'] < 0]['grid_power_kw'].sum()) * 0.25
    avg_battery_soc = results_df['battery_soc_percent'].mean()
    summary = {
        'total_steps': len(results_df),
        'total_cost_eur': float(total_cost),
        'total_grid_import_kwh': float(total_grid_import),
        'total_grid_export_kwh': float(total_grid_export),
        'avg_battery_soc_percent': float(avg_battery_soc),
        'final_battery_soc_percent': float(results_df['battery_soc_percent'].iloc[-1]),
        'action_space': 'continuous' if use_continuous else 'discrete'
    }
    
    logger.info("=== Simulation Results ===")
    logger.info(f"Total steps: {summary['total_steps']}")
    logger.info(f"Total cost: {summary['total_cost_eur']:.2f} EUR")
    logger.info(f"Grid import: {summary['total_grid_import_kwh']:.2f} kWh")
    logger.info(f"Grid export: {summary['total_grid_export_kwh']:.2f} kWh")
    logger.info(f"Average battery SOC: {summary['avg_battery_soc_percent']:.1f}%")
    logger.info(f"Final battery SOC: {summary['final_battery_soc_percent']:.1f}%")
    
    # Save results
    results_df.to_parquet(results_dir / "simulation_results.parquet")
    
    with open(results_dir / "summary.json", 'w') as f:
        import json
        json.dump(summary, f, indent=2)
    
    logger.info(f"Results saved to {results_dir}")
    
    return {
        'success': True,
        'results_df': results_df,
        'summary': summary,
        'results_dir': str(results_dir)
    }


def plot_results(results_df: pd.DataFrame, output_dir: Path):
    """
    Create plots to visualize the rule-based simulation results.
    
    Args:
        results_df: DataFrame with simulation results
        output_dir: Directory to save plots
    """
    logger.info("Creating result plots...")
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Rule-Based Battery Control Simulation Results', fontsize=16)
    
    # Plot 1: Power flows over time (first 1000 steps for clarity)
    ax1 = axes[0, 0]
    plot_steps = min(1000, len(results_df))
    x = results_df['step'][:plot_steps]
    
    ax1.plot(x, results_df['pv_power_kw'][:plot_steps], label='PV Generation', color='orange', alpha=0.7)
    ax1.plot(x, results_df['load_power_kw'][:plot_steps], label='Household Load', color='blue', alpha=0.7)
    ax1.plot(x, results_df['battery_power_kw'][:plot_steps], label='Battery Power', color='green')
    ax1.plot(x, results_df['grid_power_kw'][:plot_steps], label='Grid Power', color='red', alpha=0.7)
    ax1.set_xlabel('Time Step')
    ax1.set_ylabel('Power (kW)')
    ax1.set_title('Power Flows Over Time (First 1000 Steps)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Battery State of Charge
    ax2 = axes[0, 1]
    ax2.plot(results_df['step'], results_df['battery_soc_percent'], color='purple')
    ax2.set_xlabel('Time Step')
    ax2.set_ylabel('Battery SOC (%)')
    ax2.set_title('Battery State of Charge Over Time')
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Cumulative costs
    ax3 = axes[1, 0]
    ax3.plot(results_df['step'], results_df['cost_eur'].cumsum(), color='red')
    ax3.set_xlabel('Time Step')
    ax3.set_ylabel('Cumulative Cost (EUR)')
    ax3.set_title('Cumulative Electricity Costs')
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Daily cost distribution (assuming 96 steps per day for 15-min intervals)
    ax4 = axes[1, 1]
    daily_steps = 96  # 24 hours * 4 (15-min intervals)
    if len(results_df) >= daily_steps:
        daily_costs = []
        for day in range(len(results_df) // daily_steps):
            day_start = day * daily_steps
            day_end = (day + 1) * daily_steps
            daily_cost = results_df['cost_eur'][day_start:day_end].sum()
            daily_costs.append(daily_cost)
        
        ax4.hist(daily_costs, bins=30, alpha=0.7, color='blue')
        ax4.set_xlabel('Daily Cost (EUR)')
        ax4.set_ylabel('Frequency')
        ax4.set_title('Distribution of Daily Electricity Costs')
        ax4.grid(True, alpha=0.3)
    else:
        ax4.text(0.5, 0.5, 'Not enough data\nfor daily analysis', 
                ha='center', va='center', transform=ax4.transAxes)
        ax4.set_title('Daily Cost Distribution')
    
    plt.tight_layout()
    
    # Save plot
    plot_path = output_dir / "simulation_plots.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    logger.info(f"Plots saved to {plot_path}")
    
    plt.show()


def main(
    run_folder_name: str = "run_001_initial_minimal_dqn_test",
    use_continuous: bool = False,
    max_steps: Optional[int] = None,
    create_plots: bool = True
):
    """
    Main function to run the rule-based simulation.
    
    Args:
        run_folder_name: Name of the run folder to use
        use_continuous: Whether to use continuous action space
        max_steps: Maximum number of steps (None for full simulation)
        create_plots: Whether to create result plots
    """
    try:
        # Run simulation
        result = run_rule_based_simulation(run_folder_name, use_continuous, max_steps)
        
        if result['success']:
            # Create plots if requested
            if create_plots:
                plot_results(result['results_df'], Path(result['results_dir']))
            
            print("\n🎉 Rule-based simulation completed successfully!")
            print(f"📊 Total cost: {result['summary']['total_cost_eur']:.2f} EUR")
            print(f"📁 Results: {result['results_dir']}")
            
            return result
        else:
            print(f"\n❌ Simulation failed: {result.get('error', 'Unknown error')}")
            return result
            
    except Exception as e:
        logger.error(f"Rule-based simulation failed: {e}", exc_info=True)
        print(f"\n❌ Simulation failed: {e}")
        return {"success": False, "error": str(e)}


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Rule-based battery control simulation")
    parser.add_argument("--run-folder", default="run_001_initial_minimal_dqn_test", 
                       help="Run folder name (default: run_001_initial_minimal_dqn_test)")
    parser.add_argument("--continuous", action="store_true", 
                       help="Use continuous action space instead of discrete")
    parser.add_argument("--max-steps", type=int, default=None,
                       help="Maximum number of simulation steps")
    parser.add_argument("--no-plots", action="store_true",
                       help="Skip creating result plots")
    
    args = parser.parse_args()
    
    main(
        run_folder_name=args.run_folder,
        use_continuous=args.continuous,
        max_steps=args.max_steps,
        create_plots=not args.no_plots
    )
