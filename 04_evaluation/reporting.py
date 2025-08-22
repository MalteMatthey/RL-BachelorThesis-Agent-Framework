import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Optional
import logging

logger = logging.getLogger(__name__)

# =============================================================================
# --- THESIS PLOT SETUP ---
# =============================================================================

def get_fig_size(width, fraction=1.0, height_scale=0.5):
    """
    Set figure dimensions to avoid scaling in LaTeX.

    Parameters
    ----------
    width : float
            Document textwidth in points.
    fraction : float, optional
            Fraction of the width which you wish the figure to occupy.
    height_scale : float, optional
            Fraction of the figure width to use as the height.
    Returns
    -------
    (float, float)
            Dimensions of figure in inches.
    """
    fig_width_pt = width * fraction
    inches_per_pt = 1 / 72.27
    fig_width_in = fig_width_pt * inches_per_pt
    fig_height_in = fig_width_in * height_scale
    return (fig_width_in, fig_height_in)


def setup_matplotlib_for_thesis(use_latex=False):
    """
    Sets up Matplotlib parameters and returns thesis-specific settings.

    This function configures Matplotlib for a consistent, professional look
    across all plots in a thesis, based on the document's specifications.
    It centralizes font sizes, families, and a custom color palette.
    """
    # --- Document-Specific Configuration ---
    TEXTWIDTH_PT = 455.24411  # Your LaTeX document's \textwidth
    BASE_FONT_SIZE = 12       # Your document's main font size

    # --- Your Custom Color Palette ---
    THESIS_COLORS = {
        'primary':       '#4664AA', # Main Blue
        'primary_light': '#BDDAFF', # Light Blue
        'secondary':     '#DF9B1B', # Golden Orange
        'tertiary':      '#009682', # Teal
    }

    # --- Font Size Configuration ---
    font_sizes = {
        'font.size': BASE_FONT_SIZE,
        'axes.labelsize': BASE_FONT_SIZE - 1,
        'axes.titlesize': BASE_FONT_SIZE,
        'xtick.labelsize': BASE_FONT_SIZE - 2,
        'ytick.labelsize': BASE_FONT_SIZE - 2,
        'legend.fontsize': BASE_FONT_SIZE - 2,
        'figure.titlesize': BASE_FONT_SIZE,
    }

    # --- LaTeX Font Rendering (Recommended for consistency) ---
    if use_latex:
        plt.rcParams.update({
            "text.usetex": True,
            "font.family": "serif",
            "font.serif": ["Latin Modern Roman"],
            "text.latex.preamble": r"\usepackage{lmodern}\usepackage{amsmath}",
        })
    else:
        plt.rcParams.update({
            "text.usetex": False,
            "font.family": "serif",
            "font.serif": ["Latin Modern Roman", "Times New Roman"], # Fallback
        })
        
    # --- Apply All Other Styling Parameters ---
    plt.rcParams.update(font_sizes)
    plt.rcParams.update({
        'axes.grid': True,
        'grid.linestyle': ':', # Dotted grid line style
        'grid.color': 'grey',
        'grid.alpha': 0.6,
        'lines.linewidth': 1.5,
        'lines.markersize': 4,
        'savefig.dpi': 300,
        'savefig.format': 'pdf',
        'savefig.bbox': 'tight',
    })
    
    # Return both the textwidth and the color palette for use in plotting functions
    return TEXTWIDTH_PT, THESIS_COLORS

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
    
    # Setup thesis styling
    textwidth_pt, thesis_colors = setup_matplotlib_for_thesis()

    # Add day and hour columns for temporal analysis
    for df in [rl_df, rule_df]:
        df['hour'] = (df['step'] % 96) / 4
        df['day'] = df['step'] // 96

    # --- Generate All Plots ---
    plot_functions = {
        "1_cumulative_cost": (_plot_cumulative_cost, {'textwidth_pt': textwidth_pt, 'thesis_colors': thesis_colors}),
        "2_power_flows_rl": (_plot_power_flows, {'agent_name': "RL Agent", 'df': rl_df, 'textwidth_pt': textwidth_pt, 'thesis_colors': thesis_colors}),
        "3_power_flows_rule": (_plot_power_flows, {'agent_name': "Rule-Based Agent", 'df': rule_df, 'textwidth_pt': textwidth_pt, 'thesis_colors': thesis_colors}),
        "4_action_distribution": (_plot_action_distribution, {'action_type': action_type, 'action_meanings': action_meanings, 'textwidth_pt': textwidth_pt, 'thesis_colors': thesis_colors}),
        "5_daily_soc_profile": (_plot_daily_soc_profile, {'textwidth_pt': textwidth_pt, 'thesis_colors': thesis_colors}),
        "6_soc_timeseries": (_plot_soc_timeseries, {'smoothing_window': 96, 'textwidth_pt': textwidth_pt, 'thesis_colors': thesis_colors}),
        "7_cumulative_grid_flow": (_plot_cumulative_grid_flow, {'textwidth_pt': textwidth_pt, 'thesis_colors': thesis_colors}),
        "8_daily_cost_distribution": (_plot_daily_cost_distribution, {'textwidth_pt': textwidth_pt, 'thesis_colors': thesis_colors}),
        "9_grid_power_distribution": (_plot_power_distribution, {'column': 'grid_power_kw', 'title': 'Grid Power Distribution', 'textwidth_pt': textwidth_pt, 'thesis_colors': thesis_colors}),
        "10_battery_power_distribution": (_plot_power_distribution, {'column': 'battery_power_kw', 'title': 'Battery Power Distribution', 'textwidth_pt': textwidth_pt, 'thesis_colors': thesis_colors}),
        "11_price_vs_action": (_plot_price_vs_action, {'action_type': action_type, 'action_meanings': action_meanings, 'textwidth_pt': textwidth_pt, 'thesis_colors': thesis_colors})
    }

    for name, (func, kwargs) in plot_functions.items():
        try:
            logger.info(f"Generating plot: {name}...")
            # Change extension to .pdf
            output_path = output_dir / f"{name}.pdf"
            func(rl_df, rule_df, output_path, **kwargs)
        except Exception as e:
            logger.error(f"Failed to generate plot {name}: {e}", exc_info=True)

    logger.info(f"All plots saved to {output_dir}")

# --- Individual Plotting Functions ---

def _plot_cumulative_cost(rl_df: pd.DataFrame, rule_df: pd.DataFrame, output_path: Path, textwidth_pt: float, thesis_colors: Dict[str, str], **kwargs):
    fig_width, fig_height = get_fig_size(width=textwidth_pt, fraction=0.8, height_scale=0.6)
    fig, ax = plt.subplots(figsize=(fig_width, fig_height), constrained_layout=True)
    
    ax.plot(rl_df.index, rl_df['cost_eur'].cumsum(), label='RL Agent', color=thesis_colors['primary'], linewidth=1.5)
    ax.plot(rule_df.index, rule_df['cost_eur'].cumsum(), label='Rule-Based Agent', color=thesis_colors['secondary'], linestyle='--', linewidth=1.5)
    
    ax.set_xlabel('Time Step (15-min intervals)')
    ax.set_ylabel('Cumulative Cost (€)')
    ax.legend(frameon=True, fancybox=False, framealpha=0.9, edgecolor='lightgray')
    ax.grid(True)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.savefig(output_path)
    plt.close(fig)

def _plot_power_flows(rl_df: pd.DataFrame, rule_df: pd.DataFrame, output_path: Path, agent_name: str, df: pd.DataFrame, textwidth_pt: float, thesis_colors: Dict[str, str], sample_days: int = 3, **kwargs):
    df_sample = df.head(96 * sample_days).copy()
    df_sample['pv_power_kw'] = df_sample['pv_generation_kwh'] * 4
    df_sample['load_power_kw'] = df_sample['load_consumption_kwh'] * 4

    fig_width, fig_height = get_fig_size(width=textwidth_pt, fraction=0.9, height_scale=0.4)
    fig, ax = plt.subplots(figsize=(fig_width, fig_height), constrained_layout=True)
    
    ax.plot(df_sample.index, df_sample['pv_power_kw'], label='PV Generation', color=thesis_colors['secondary'], linewidth=1.5)
    ax.plot(df_sample.index, df_sample['load_power_kw'], label='Household Load', color=thesis_colors['primary'], linewidth=1.5)
    ax.plot(df_sample.index, df_sample['battery_power_kw'], label='Battery Power (+charge)', color=thesis_colors['tertiary'], linestyle='-', marker='o', markersize=2, alpha=0.8)
    ax.plot(df_sample.index, df_sample['grid_power_kw'], label='Grid Power (+import)', color='red', linestyle=':', linewidth=2)
    
    ax.set_title(f'Power Flows for {agent_name} (First {sample_days} Days)')
    ax.set_xlabel('Time Step (15-min intervals)')
    ax.set_ylabel('Power (kW)')
    ax.legend(loc='upper right', frameon=True, fancybox=False, framealpha=0.9, edgecolor='lightgray')
    ax.grid(True)
    ax.axhline(0, color='black', linewidth=1)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.savefig(output_path)
    plt.close(fig)

def _plot_action_distribution(rl_df: pd.DataFrame, rule_df: pd.DataFrame, output_path: Path, action_type: str, textwidth_pt: float, thesis_colors: Dict[str, str], action_meanings: Optional[List[str]] = None, **kwargs):
    fig_width, fig_height = get_fig_size(width=textwidth_pt, fraction=1.0, height_scale=0.6)
    fig, axes = plt.subplots(1, 2, figsize=(fig_width, fig_height), sharey=False, constrained_layout=True)
    fig.suptitle('Action Distribution Comparison')

    # RL Agent Plot
    ax1 = axes[0]
    if action_type == 'discrete':
        action_labels = rl_df['action'].map(lambda x: action_meanings[x] if action_meanings and x < len(action_meanings) else x)
        order = action_meanings if action_meanings else sorted(action_labels.unique())
        sns.countplot(y=action_labels, ax=ax1, color=thesis_colors['primary'], order=order)
        ax1.set_xlabel('Count')
        ax1.set_ylabel('Action')
    else:  # continuous
        ax1.hist(rl_df['action'], color=thesis_colors['primary'], bins=50, alpha=0.7, density=True)
        ax1.set_xlabel('Action Value (-1: max discharge, 1: max charge)')
        ax1.set_ylabel('Density')
    ax1.set_title('RL Agent')
    ax1.grid(True)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)

    # Rule-Based Agent Plot
    ax2 = axes[1]
    ax2.hist(rule_df['action'], color=thesis_colors['secondary'], bins=50, alpha=0.7, density=True)
    ax2.set_title('Rule-Based Agent')
    ax2.set_xlabel('Action Value (Resulting Power kW)')
    ax2.set_ylabel('Density')
    ax2.grid(True)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    
    plt.savefig(output_path)
    plt.close(fig)

def _plot_daily_soc_profile(rl_df: pd.DataFrame, rule_df: pd.DataFrame, output_path: Path, textwidth_pt: float, thesis_colors: Dict[str, str], **kwargs):
    fig_width, fig_height = get_fig_size(width=textwidth_pt, fraction=0.8, height_scale=0.6)
    fig, ax = plt.subplots(figsize=(fig_width, fig_height), constrained_layout=True)
    
    rl_soc = rl_df.groupby('hour')['battery_soc_percent'].mean()
    rule_soc = rule_df.groupby('hour')['battery_soc_percent'].mean()
    
    ax.plot(rl_soc.index, rl_soc.values, label='RL Agent', color=thesis_colors['primary'], linewidth=1.5)
    ax.plot(rule_soc.index, rule_soc.values, label='Rule-Based Agent', color=thesis_colors['secondary'], linestyle='--', linewidth=1.5)
    
    ax.set_xlabel('Hour of Day')
    ax.set_ylabel('Average State of Charge (%)')
    ax.set_xticks(np.arange(0, 25, 2))
    ax.legend(frameon=True, fancybox=False, framealpha=0.9, edgecolor='lightgray')
    ax.grid(True)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.savefig(output_path)
    plt.close(fig)

def _plot_soc_timeseries(rl_df: pd.DataFrame, rule_df: pd.DataFrame, output_path: Path, smoothing_window: int, textwidth_pt: float, thesis_colors: Dict[str, str], **kwargs):
    """Plots the battery SOC over time, with a smoothed trendline for readability."""
    fig_width, fig_height = get_fig_size(width=textwidth_pt, fraction=1.0, height_scale=0.5)
    fig, ax = plt.subplots(figsize=(fig_width, fig_height), constrained_layout=True)
    
    # Plot raw data with high transparency
    ax.plot(rl_df.index, rl_df['battery_soc_percent'], color=thesis_colors['primary'], alpha=0.2, linewidth=0.5)
    ax.plot(rule_df.index, rule_df['battery_soc_percent'], color=thesis_colors['secondary'], alpha=0.2, linewidth=0.5)

    # Calculate and plot smoothed data
    rl_smooth = rl_df['battery_soc_percent'].rolling(window=smoothing_window, center=True, min_periods=1).mean()
    rule_smooth = rule_df['battery_soc_percent'].rolling(window=smoothing_window, center=True, min_periods=1).mean()
    
    ax.plot(rl_smooth.index, rl_smooth, color=thesis_colors['primary'], linewidth=1.5, label='RL Agent (Smoothed)')
    ax.plot(rule_smooth.index, rule_smooth, color=thesis_colors['secondary'], linewidth=1.5, linestyle='--', label='Rule-Based Agent (Smoothed)')

    ax.set_title('Battery SOC Over Full Evaluation Period (with 24-Hour Rolling Average)')
    ax.set_xlabel('Time Step (15-min intervals)')
    ax.set_ylabel('State of Charge (%)')
    ax.legend(frameon=True, fancybox=False, framealpha=0.9, edgecolor='lightgray')
    ax.grid(True)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.savefig(output_path)
    plt.close(fig)

def _plot_cumulative_grid_flow(rl_df: pd.DataFrame, rule_df: pd.DataFrame, output_path: Path, textwidth_pt: float, thesis_colors: Dict[str, str], **kwargs):
    fig_width, fig_height = get_fig_size(width=textwidth_pt, fraction=0.8, height_scale=0.8)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(fig_width, fig_height), sharex=True, constrained_layout=True)
    fig.suptitle('Cumulative Grid Interaction')
    
    for ax, df, name in [(ax1, rl_df, 'RL Agent'), (ax2, rule_df, 'Rule-Based Agent')]:
        import_kwh = df.loc[df['grid_power_kw'] > 0, 'grid_power_kw'].cumsum() * 0.25
        export_kwh = abs(df.loc[df['grid_power_kw'] < 0, 'grid_power_kw']).cumsum() * 0.25
        ax.plot(import_kwh, label='Cumulative Import (kWh)', color='red', linewidth=1.5)
        ax.plot(export_kwh, label='Cumulative Export (kWh)', color=thesis_colors['tertiary'], linewidth=1.5)
        ax.set_title(name)
        ax.set_ylabel('Energy (kWh)')
        ax.legend(frameon=True, fancybox=False, framealpha=0.9, edgecolor='lightgray')
        ax.grid(True)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    ax2.set_xlabel('Time Step (15-min intervals)')
    plt.savefig(output_path)
    plt.close(fig)

def _plot_daily_cost_distribution(rl_df: pd.DataFrame, rule_df: pd.DataFrame, output_path: Path, textwidth_pt: float, thesis_colors: Dict[str, str], **kwargs):
    rl_daily_cost = rl_df.groupby('day')['cost_eur'].sum()
    rule_daily_cost = rule_df.groupby('day')['cost_eur'].sum()
    
    fig_width, fig_height = get_fig_size(width=textwidth_pt, fraction=0.6, height_scale=0.8)
    fig, ax = plt.subplots(figsize=(fig_width, fig_height), constrained_layout=True)
    
    # Create custom boxplot with thesis colors
    box_data = [rl_daily_cost.values, rule_daily_cost.values]
    box_plot = ax.boxplot(box_data, labels=['RL Agent', 'Rule-Based Agent'], patch_artist=True)
    
    # Color the boxes with thesis colors
    colors = [thesis_colors['primary'], thesis_colors['secondary']]
    for patch, color in zip(box_plot['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax.set_ylabel('Daily Cost (€)')
    ax.grid(True, axis='y')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.savefig(output_path)
    plt.close(fig)

def _plot_power_distribution(rl_df: pd.DataFrame, rule_df: pd.DataFrame, output_path: Path, column: str, title: str, textwidth_pt: float, thesis_colors: Dict[str, str], **kwargs):
    fig_width, fig_height = get_fig_size(width=textwidth_pt, fraction=0.7, height_scale=0.8)
    fig, ax = plt.subplots(figsize=(fig_width, fig_height), constrained_layout=True)
    
    # Create violin plots manually with thesis colors
    rl_data = rl_df[column].values
    rule_data = rule_df[column].values
    
    parts = ax.violinplot([rl_data, rule_data], positions=[1, 2], showmedians=True, showextrema=True)
    
    # Color the violin plots with thesis colors
    colors = [thesis_colors['primary'], thesis_colors['secondary']]
    for pc, color in zip(parts['bodies'], colors):
        pc.set_facecolor(color)
        pc.set_alpha(0.7)
    
    ax.set_xticks([1, 2])
    ax.set_xticklabels(['RL Agent', 'Rule-Based Agent'])
    ax.set_title(title)
    ax.set_ylabel('Power (kW)')
    ax.axhline(0, color='black', linewidth=0.8, linestyle='--')
    ax.grid(True, axis='y')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.savefig(output_path)
    plt.close(fig)

def _plot_price_vs_action(rl_df: pd.DataFrame, rule_df: pd.DataFrame, output_path: Path, action_type: str, textwidth_pt: float, thesis_colors: Dict[str, str], action_meanings: List[str], **kwargs):
    """Visualizes the relationship between electricity price and agent actions."""
    
    if action_type == 'discrete':
        fig_width, fig_height = get_fig_size(width=textwidth_pt, fraction=0.8, height_scale=0.6)
        fig, ax = plt.subplots(figsize=(fig_width, fig_height), constrained_layout=True)
        
        rl_df['action_name'] = rl_df['action'].apply(lambda x: action_meanings[x] if x < len(action_meanings) else 'unknown')
        
        # Create boxplot data manually
        action_groups = rl_df.groupby('action_name')['price_eur_mwh']
        box_data = [group.values for name, group in action_groups]
        labels = [name for name, group in action_groups]
        
        box_plot = ax.boxplot(box_data, labels=labels, patch_artist=True, showfliers=False)
        
        # Color boxes with thesis primary color
        for patch in box_plot['boxes']:
            patch.set_facecolor(thesis_colors['primary'])
            patch.set_alpha(0.7)
        
        ax.set_title('RL Agent: Electricity Price Distribution per Action')
        ax.set_xlabel('Action Taken')
        ax.set_ylabel('Electricity Price (€/MWh)')
        plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
        ax.grid(True, axis='y')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        plt.savefig(output_path)
        plt.close(fig)
        
    else: # continuous action space
        fig_width, fig_height = get_fig_size(width=textwidth_pt, fraction=0.7, height_scale=1.0)
        fig, ax = plt.subplots(figsize=(fig_width, fig_height), constrained_layout=True)
        
        # Create hexbin plot manually
        hb = ax.hexbin(rl_df['price_eur_mwh'], rl_df['action'], gridsize=30, cmap='Blues', mincnt=1)
        cb = plt.colorbar(hb, ax=ax)
        cb.set_label('Count')
        
        ax.set_title('RL Agent: Continuous Action vs. Electricity Price')
        ax.set_xlabel('Electricity Price (€/MWh)')
        ax.set_ylabel('Action (-1: Discharge, 1: Charge)')
        ax.grid(True)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        plt.savefig(output_path)
        plt.close(fig)