import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Optional
import logging

logger = logging.getLogger(__name__)

def generate_summary_report(rl_df: pd.DataFrame, rule_df: pd.DataFrame, output_dir: Path):
    """Calculates summary metrics, prints a comparison table, and saves a JSON report."""
    
    def summarize(df: pd.DataFrame) -> Dict[str, float]:
        """Calculates key performance indicators for a single agent's results."""
        total_cost = df['cost_eur'].sum()
        # Convert power (kW) over 15-min intervals to energy (kWh) by multiplying by 0.25h
        grid_import_kwh = df.loc[df['grid_power_kw'] > 0, 'grid_power_kw'].sum() * 0.25
        grid_export_kwh = abs(df.loc[df['grid_power_kw'] < 0, 'grid_power_kw'].sum()) * 0.25
        battery_charge_kwh = df.loc[df['battery_power_kw'] > 0, 'battery_power_kw'].sum() * 0.25
        battery_discharge_kwh = abs(df.loc[df['battery_power_kw'] < 0, 'battery_power_kw'].sum()) * 0.25
        
        return {
            "Total Cost (€)": total_cost,
            "Total Grid Import (kWh)": grid_import_kwh,
            "Total Grid Export (kWh)": grid_export_kwh,
            "Total Battery Charge (kWh)": battery_charge_kwh,
            "Total Battery Discharge (kWh)": battery_discharge_kwh,
            "Average SOC (%)": df['battery_soc_percent'].mean(),
            "Final SOC (%)": df['battery_soc_percent'].iloc[-1]
        }

    rl_summary = summarize(rl_df)
    rule_summary = summarize(rule_df)

    # Handle division by zero if the rule-based cost is zero
    if rule_summary["Total Cost (€)"] != 0:
        cost_improvement = (rule_summary["Total Cost (€)"] - rl_summary["Total Cost (€)"]) / abs(rule_summary["Total Cost (€)"])
    else:
        cost_improvement = float('inf') if rl_summary["Total Cost (€)"] < 0 else 0.0

    summary_df = pd.DataFrame({'RL Agent': rl_summary, 'Rule-Based Agent': rule_summary})
    
    # --- Print and Save Report ---
    report_str = f"""
======================================================
                 EVALUATION SUMMARY
======================================================
{summary_df.round(2).to_string()}
------------------------------------------------------
Cost Reduction (RL vs. Rule-Based): {cost_improvement:.2%}
======================================================
"""
    print(report_str)
    
    summary_path = output_dir / "summary_report.json"
    report_path = output_dir / "summary_report.txt"
    
    with open(summary_path, 'w') as f:
        json.dump({
            "rl_agent_summary": rl_summary,
            "rule_based_agent_summary": rule_summary,
            "cost_improvement_vs_rule_based_percent": cost_improvement * 100
        }, f, indent=4)
        
    with open(report_path, 'w') as f:
        f.write(report_str)
        
    logger.info(f"Summary report saved to {summary_path} and {report_path}")

def generate_comparison_plots(
    rl_df: pd.DataFrame, 
    rule_df: pd.DataFrame, 
    action_type: str, 
    output_dir: Path, 
    action_meanings: Optional[List[str]] = None
):
    """Generates and saves a suite of comparison plots."""
    logger.info("Generating plots...")
    sns.set_theme(style="whitegrid", palette="colorblind")

    # Add day and hour columns for temporal analysis
    for df in [rl_df, rule_df]:
        df['hour'] = (df['step'] % 96) / 4
        df['day'] = df['step'] // 96

    # --- Generate All Plots ---
    plot_functions = {
        "1_cumulative_cost": (_plot_cumulative_cost, {}),
        "2_power_flows_rl": (_plot_power_flows, {'agent_name': "RL Agent", 'df': rl_df}),
        "3_power_flows_rule": (_plot_power_flows, {'agent_name': "Rule-Based Agent", 'df': rule_df}),
        "4_action_distribution": (_plot_action_distribution, {'action_type': action_type, 'action_meanings': action_meanings}),
        "5_daily_soc_profile": (_plot_daily_soc_profile, {}),
        "6_soc_timeseries": (_plot_soc_timeseries, {'smoothing_window': 96}),
        "7_cumulative_grid_flow": (_plot_cumulative_grid_flow, {}),
        "8_daily_cost_distribution": (_plot_daily_cost_distribution, {}),
        "9_grid_power_distribution": (_plot_power_distribution, {'column': 'grid_power_kw', 'title': 'Grid Power Distribution'}),
        "10_battery_power_distribution": (_plot_power_distribution, {'column': 'battery_power_kw', 'title': 'Battery Power Distribution'}),
        "11_price_vs_action": (_plot_price_vs_action, {'action_type': action_type, 'action_meanings': action_meanings})
    }

    for name, (func, kwargs) in plot_functions.items():
        try:
            logger.info(f"Generating plot: {name}...")
            func(rl_df, rule_df, output_dir / f"{name}.png", **kwargs)
        except Exception as e:
            logger.error(f"Failed to generate plot {name}: {e}", exc_info=True)

    logger.info(f"All plots saved to {output_dir}")

# --- Individual Plotting Functions ---

def _plot_cumulative_cost(rl_df: pd.DataFrame, rule_df: pd.DataFrame, output_path: Path, **kwargs):
    plt.figure(figsize=(14, 7))
    plt.plot(rl_df.index, rl_df['cost_eur'].cumsum(), label='RL Agent', color='blue')
    plt.plot(rule_df.index, rule_df['cost_eur'].cumsum(), label='Rule-Based Agent', color='orange', linestyle='--')
    plt.title('Cumulative Electricity Cost Comparison', fontsize=16)
    plt.xlabel('Time Step (15-min intervals)')
    plt.ylabel('Cumulative Cost (€)')
    plt.legend()
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()

def _plot_power_flows(rl_df: pd.DataFrame, rule_df: pd.DataFrame, output_path: Path, agent_name: str, df: pd.DataFrame, sample_days: int = 3):
    df_sample = df.head(96 * sample_days).copy()
    df_sample['pv_power_kw'] = df_sample['pv_generation_kwh'] * 4
    df_sample['load_power_kw'] = df_sample['load_consumption_kwh'] * 4

    plt.figure(figsize=(20, 9))
    plt.plot(df_sample.index, df_sample['pv_power_kw'], label='PV Generation', color='gold', linewidth=2)
    plt.plot(df_sample.index, df_sample['load_power_kw'], label='Household Load', color='navy', linewidth=2)
    plt.plot(df_sample.index, df_sample['battery_power_kw'], label='Battery Power (+charge)', color='green', linestyle='-', marker='o', markersize=2, alpha=0.8)
    plt.plot(df_sample.index, df_sample['grid_power_kw'], label='Grid Power (+import)', color='red', linestyle=':', linewidth=2.5)
    
    plt.title(f'Power Flows for {agent_name} (First {sample_days} Days)', fontsize=16)
    plt.xlabel('Time Step (15-min intervals)')
    plt.ylabel('Power (kW)')
    plt.legend(loc='upper right')
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.axhline(0, color='black', linewidth=1)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()

def _plot_action_distribution(rl_df: pd.DataFrame, rule_df: pd.DataFrame, output_path: Path, action_type: str, action_meanings: Optional[List[str]] = None, **kwargs):
    fig, axes = plt.subplots(1, 2, figsize=(18, 7), sharey=False)
    fig.suptitle('Action Distribution Comparison', fontsize=16)

    # RL Agent Plot
    ax1 = axes[0]
    if action_type == 'discrete':
        action_labels = rl_df['action'].map(lambda x: action_meanings[x] if action_meanings and x < len(action_meanings) else x)
        order = action_meanings if action_meanings else sorted(action_labels.unique())
        sns.countplot(y=action_labels, ax=ax1, color='blue', order=order)
        ax1.set_xlabel('Count')
        ax1.set_ylabel('Action')
    else:  # continuous
        sns.histplot(data=rl_df, x='action', ax=ax1, color='blue', bins=50, kde=True)
        ax1.set_xlabel('Action Value (-1: max discharge, 1: max charge)')
        ax1.set_ylabel('Count')
    ax1.set_title('RL Agent')

    # Rule-Based Agent Plot
    ax2 = axes[1]
    sns.histplot(data=rule_df, x='action', ax=ax2, color='orange', bins=50, kde=True)
    ax2.set_title('Rule-Based Agent')
    ax2.set_xlabel('Action Value (Resulting Power kW)')
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(output_path, dpi=300)
    plt.close()

def _plot_daily_soc_profile(rl_df: pd.DataFrame, rule_df: pd.DataFrame, output_path: Path, **kwargs):
    plt.figure(figsize=(14, 7))
    rl_soc = rl_df.groupby('hour')['battery_soc_percent'].mean()
    rule_soc = rule_df.groupby('hour')['battery_soc_percent'].mean()
    
    plt.plot(rl_soc.index, rl_soc.values, label='RL Agent', color='blue', marker='.', markersize=8)
    plt.plot(rule_soc.index, rule_soc.values, label='Rule-Based Agent', color='orange', linestyle='--', marker='x')
    
    plt.title('Average Daily Battery SOC Profile', fontsize=16)
    plt.xlabel('Hour of Day')
    plt.ylabel('Average State of Charge (%)')
    plt.xticks(np.arange(0, 25, 2))
    plt.legend()
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()

def _plot_soc_timeseries(rl_df: pd.DataFrame, rule_df: pd.DataFrame, output_path: Path, smoothing_window: int, **kwargs):
    """Plots the battery SOC over time, with a smoothed trendline for readability."""
    plt.figure(figsize=(20, 8))
    
    # Plot raw data with high transparency
    plt.plot(rl_df.index, rl_df['battery_soc_percent'], color='blue', alpha=0.2, linewidth=0.5)
    plt.plot(rule_df.index, rule_df['battery_soc_percent'], color='orange', alpha=0.2, linewidth=0.5)

    # Calculate and plot smoothed data
    rl_smooth = rl_df['battery_soc_percent'].rolling(window=smoothing_window, center=True, min_periods=1).mean()
    rule_smooth = rule_df['battery_soc_percent'].rolling(window=smoothing_window, center=True, min_periods=1).mean()
    
    plt.plot(rl_smooth.index, rl_smooth, color='blue', linewidth=2, label='RL Agent (Smoothed)')
    plt.plot(rule_smooth.index, rule_smooth, color='darkorange', linewidth=2, linestyle='--', label='Rule-Based Agent (Smoothed)')

    plt.title('Battery SOC Over Full Evaluation Period (with 24-Hour Rolling Average)', fontsize=16)
    plt.xlabel('Time Step (15-min intervals)')
    plt.ylabel('State of Charge (%)')
    plt.legend()
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()

def _plot_cumulative_grid_flow(rl_df: pd.DataFrame, rule_df: pd.DataFrame, output_path: Path, **kwargs):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), sharex=True)
    fig.suptitle('Cumulative Grid Interaction', fontsize=16)
    
    for ax, df, name in [(ax1, rl_df, 'RL Agent'), (ax2, rule_df, 'Rule-Based Agent')]:
        import_kwh = df.loc[df['grid_power_kw'] > 0, 'grid_power_kw'].cumsum() * 0.25
        export_kwh = abs(df.loc[df['grid_power_kw'] < 0, 'grid_power_kw']).cumsum() * 0.25
        ax.plot(import_kwh, label='Cumulative Import (kWh)', color='red')
        ax.plot(export_kwh, label='Cumulative Export (kWh)', color='green')
        ax.set_title(name)
        ax.set_ylabel('Energy (kWh)')
        ax.legend()
        ax.grid(True, which='both', linestyle='--', linewidth=0.5)

    ax2.set_xlabel('Time Step (15-min intervals)')
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(output_path, dpi=300)
    plt.close()

def _plot_daily_cost_distribution(rl_df: pd.DataFrame, rule_df: pd.DataFrame, output_path: Path, **kwargs):
    rl_daily_cost = rl_df.groupby('day')['cost_eur'].sum()
    rule_daily_cost = rule_df.groupby('day')['cost_eur'].sum()
    
    plot_df = pd.concat([
        pd.DataFrame({'Daily Cost (€)': rl_daily_cost, 'Agent': 'RL Agent'}),
        pd.DataFrame({'Daily Cost (€)': rule_daily_cost, 'Agent': 'Rule-Based Agent'})
    ])
    
    plt.figure(figsize=(10, 7))
    sns.boxplot(x='Agent', y='Daily Cost (€)', data=plot_df)
    plt.title('Distribution of Daily Electricity Costs', fontsize=16)
    plt.grid(True, axis='y', linestyle='--', linewidth=0.5)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()

def _plot_power_distribution(rl_df: pd.DataFrame, rule_df: pd.DataFrame, output_path: Path, column: str, title: str, **kwargs):
    plot_df = pd.concat([
        pd.DataFrame({column: rl_df[column], 'Agent': 'RL Agent'}),
        pd.DataFrame({column: rule_df[column], 'Agent': 'Rule-Based Agent'})
    ])

    plt.figure(figsize=(12, 7))
    sns.violinplot(x='Agent', y=column, data=plot_df, inner='quartile', cut=0)
    plt.title(title, fontsize=16)
    plt.ylabel('Power (kW)')
    plt.axhline(0, color='black', linewidth=0.8, linestyle='--')
    plt.grid(True, axis='y', linestyle='--', linewidth=0.5)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()

def _plot_price_vs_action(rl_df: pd.DataFrame, rule_df: pd.DataFrame, output_path: Path, action_type: str, action_meanings: List[str], **kwargs):
    """Visualizes the relationship between electricity price and agent actions."""
    
    if action_type == 'discrete':
        plt.figure(figsize=(14, 7))
        rl_df['action_name'] = rl_df['action'].apply(lambda x: action_meanings[x] if x < len(action_meanings) else 'unknown')
        sns.boxplot(x='action_name', y='price_eur_mwh', data=rl_df, order=action_meanings, showfliers=False)
        plt.title('RL Agent: Electricity Price Distribution per Action', fontsize=16)
        plt.xlabel('Action Taken')
        plt.ylabel('Electricity Price (€/MWh)')
        plt.xticks(rotation=45, ha='right')
        plt.grid(True, axis='y', linestyle='--', linewidth=0.5)
        plt.tight_layout()
        plt.savefig(output_path, dpi=300)
        plt.close()
        
    else: # continuous action space
        g = sns.jointplot(
            data=rl_df, 
            x='price_eur_mwh', 
            y='action', 
            kind='hex', # 'hex' is great for large datasets
            height=8,
            color='blue'
        )
        g.fig.suptitle('RL Agent: Continuous Action vs. Electricity Price', y=1.02, fontsize=16)
        g.set_axis_labels('Electricity Price (€/MWh)', 'Action (-1: Discharge, 1: Charge)')
        plt.tight_layout()
        plt.savefig(output_path, dpi=300)
        plt.close()