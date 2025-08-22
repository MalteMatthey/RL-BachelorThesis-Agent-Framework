import wandb
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path

# =============================================================================
# --- THESIS PLOT SETUP ---
# =============================================================================

def get_fig_size(width, fraction=1.0, height_scale=0.5):
    """Set figure dimensions to avoid scaling in LaTeX."""
    fig_width_pt = width * fraction
    inches_per_pt = 1 / 72.27
    fig_width_in = fig_width_pt * inches_per_pt
    fig_height_in = fig_width_in * height_scale
    return (fig_width_in, fig_height_in)


def setup_matplotlib_for_thesis(use_latex=True):
    """Sets up Matplotlib parameters and returns thesis-specific settings."""
    TEXTWIDTH_PT = 455.24411
    BASE_FONT_SIZE = 12

    # --- Your Custom Color Palette ---
    THESIS_COLORS = {
        'primary':       '#4664AA',
        'primary_light': '#BDDAFF',
        'secondary':     '#DF9B1B',
        'tertiary':      '#009682',
        'neutral_error': 'dimgray',
    }

    font_sizes = {
        'font.size': BASE_FONT_SIZE,
        'axes.labelsize': BASE_FONT_SIZE - 1,
        'axes.titlesize': BASE_FONT_SIZE,
        'xtick.labelsize': BASE_FONT_SIZE - 2,
        'ytick.labelsize': BASE_FONT_SIZE - 2,
        'legend.fontsize': BASE_FONT_SIZE - 2,
        'figure.titlesize': BASE_FONT_SIZE,
    }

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
            "font.serif": ["Latin Modern Roman", "Times New Roman"],
        })
        
    plt.rcParams.update(font_sizes)
    plt.rcParams.update({
        'axes.grid': True,
        'grid.linestyle': ':',
        'grid.color': 'grey',
        'grid.alpha': 0.6,
        'lines.linewidth': 1.5,
        'lines.markersize': 5,
        'savefig.dpi': 300,
        'savefig.format': 'pdf',
        'savefig.bbox': 'tight',
    })
    
    return TEXTWIDTH_PT, THESIS_COLORS

# =============================================================================
# --- DATA FETCHING AND PROCESSING LOGIC ---
# =============================================================================

def fetch_and_process_wandb_data(entity, project, sweep_ids, n_envs_hyperparam):
    """Fetches run data from W&B API, processes it, and returns a clean DataFrame."""
    api = wandb.Api()
    all_run_data = []

    for sweep_id in sweep_ids:
        try:
            sweep = api.sweep(f"{entity}/{project}/{sweep_id}")
            runs = sweep.runs
            print(f"Found runs in sweep '{sweep_id}': {len(runs)}")
        except Exception as e:
            print(f"Could not find or access sweep '{sweep_id}'. Trying to filter runs via the project.")
            print(f"Error: {e}")
            runs = api.runs(f"{entity}/{project}", filters={"sweep": sweep_id})
            print(f"Found runs via project filter: {len(runs)}")

        if not runs:
            print(f"No runs found for sweep {sweep_id}. Skipping.")
            continue

        for run in runs:
            if "_fold_" not in run.name:
                print(f"Skipping run {run.name} ({run.id}): Name does not contain '_fold_'.")
                continue

            n_envs = run.config.get(n_envs_hyperparam)
            if n_envs is None or not isinstance(n_envs, (int, float)):
                print(f"Skipping run {run.name} ({run.id}): '{n_envs_hyperparam}' not found in config.")
                continue

            history = run.history(keys=["_step", "_runtime"], samples=2000)
            if history.empty or "_step" not in history.columns or "_runtime" not in history.columns:
                print(f"Skipping run {run.name} ({run.id}): Missing '_step' or '_runtime'.")
                continue

            valid_history = history.dropna(subset=["_step", "_runtime"]).reset_index(drop=True)
            if valid_history.empty:
                print(f"Skipping run {run.name} ({run.id}): No valid history entries.")
                continue

            initial_runtime = valid_history["_runtime"].iloc[0]
            initial_step = valid_history["_step"].iloc[0]
            final_runtime = valid_history["_runtime"].iloc[-1]
            final_step = valid_history["_step"].iloc[-1]

            if final_step < 4000:
                print(f"Skipping run {run.name} ({run.id}): Too few steps ({final_step}).")
                continue

            runtime_diff = final_runtime - initial_runtime
            step_diff = final_step - initial_step
            if pd.isna(runtime_diff) or pd.isna(step_diff) or step_diff == 0:
                avg_time_per_step_overall = np.nan
            else:
                avg_time_per_step_overall = runtime_diff / step_diff

            avg_time_per_step_per_env = avg_time_per_step_overall * n_envs if pd.notna(avg_time_per_step_overall) else np.nan

            all_run_data.append({
                "run_id": run.id, "run_name": run.name, n_envs_hyperparam: n_envs,
                "avg_time_per_step_overall": avg_time_per_step_overall,
                "avg_time_per_step_per_env": avg_time_per_step_per_env,
                "final_step": final_step, "final_runtime": final_runtime,
                "step_diff": step_diff, "runtime_diff": runtime_diff,
                "sweep_id": sweep_id
            })

    df = pd.DataFrame(all_run_data)
    df_clean = df.dropna(subset=["avg_time_per_step_overall"]).copy()
    return df_clean

# =============================================================================
# --- MAIN SCRIPT ---
# =============================================================================

def main():
    """Main function to control data fetching, caching, and plotting."""
    # --- Setup Thesis Plotting ---
    textwidth_pt, thesis_colors = setup_matplotlib_for_thesis()

    # --- Configuration ---
    ENTITY = "mlte_-karlsruhe-institute-of-technology"
    PROJECT = "rl-agent-household-battery-control-sweeps_coordinator"
    SWEEP_IDS = [
        "ns4dwp68",   # n_envs: 1
        "e7kb9ia4",   # n_envs: 2
        "7ye61oyh",   # n_envs: 4
        "37yiecdu",   # n_envs: 8
        "wcpbk3qx",   # n_envs: 16
        "qj2ddhkb",   # n_envs: 32
        "wmi9sjdp",   # n_envs: 64
        "0f9nz0yl",   # n_envs: 128
        "4o4hcgpv",   # n_envs: 256
        "gox0qx5d",   # n_envs: 512 
        "kikuqtwk",   # n_envs: 1024
    ]
    
    """
    # PPO Sweep IDs
        "ns4dwp68",   # n_envs: 1
        "e7kb9ia4",   # n_envs: 2
        "7ye61oyh",   # n_envs: 4
        "37yiecdu",   # n_envs: 8
        "wcpbk3qx",   # n_envs: 16
        "qj2ddhkb",   # n_envs: 32
        "wmi9sjdp",   # n_envs: 64
        "0f9nz0yl",   # n_envs: 128
        "4o4hcgpv",   # n_envs: 256
        "gox0qx5d",   # n_envs: 512 
        "kikuqtwk",   # n_envs: 1024
    """

    """
    # Off-Policy Sweep IDs
        "bat1s3ho",   # n_envs: 1
        "02koxu7x",   # n_envs: 2
        "pk6csvxt",   # n_envs: 4
        "knthftaw",   # n_envs: 8
        "aejyrzyn",   # n_envs: 16
        "pyhkhjh6",   # n_envs: 32
        "b72ruv5h",   # n_envs: 64
        "bu36c5hp",   # n_envs: 128
        "sfs2zey7",   # n_envs: 256
        "24r3ckfy",   # n_envs: 512 
        "umjrzfcg",   # n_envs: 1024
        "xq3wztmj",   # n_envs: 2048
    """
    N_ENVS_HYPERPARAM = "n_envs"
    
    # --- Caching and Output Configuration ---
    OUTPUT_FOLDER = Path(__file__).parent / "results"
    OUTPUT_FOLDER.mkdir(exist_ok=True)
    CACHE_FILE = OUTPUT_FOLDER / "wandb_processed_data_cache.csv"

    # --- NEW: Caching Logic ---
    if CACHE_FILE.exists():
        print(f"Cache file found at '{CACHE_FILE}'. Loading data directly from file.")
        df_clean = pd.read_csv(CACHE_FILE)
    else:
        print(f"Cache file not found. Fetching fresh data from WandB API...")
        df_clean = fetch_and_process_wandb_data(ENTITY, PROJECT, SWEEP_IDS, N_ENVS_HYPERPARAM)
        
        # Save the processed data to the cache file for future runs
        if not df_clean.empty:
            print(f"Saving processed data to '{CACHE_FILE}' for future use.")
            df_clean.to_csv(CACHE_FILE, index=False)
        else:
            print("Warning: No valid data was fetched from W&B. No cache file will be created.")

    if df_clean.empty:
        print("No valid data available for analysis. Exiting.")
        return

    # --- Aggregate data ---
    grouped_data = df_clean.groupby(N_ENVS_HYPERPARAM).agg(
        Mean_Time_Per_Step=('avg_time_per_step_overall', 'mean'),
        Std_Dev_Time_Per_Step=('avg_time_per_step_overall', 'std'),
        Mean_Time_Per_Step_per_Env=('avg_time_per_step_per_env', 'mean'),
        Std_Dev_Time_Per_Step_per_Env=('avg_time_per_step_per_env', 'std'),
        Num_Runs=('avg_time_per_step_overall', 'count')
    ).reset_index()

    print("\n--- Average time per step per n_envs configuration ---")
    print(grouped_data)

    # --- Visualization ---
    fig_width, fig_height = get_fig_size(textwidth_pt, fraction=0.8, height_scale=0.6)
    fig, ax1 = plt.subplots(figsize=(fig_width, fig_height), constrained_layout=True)
    ax2 = ax1.twinx()

    ax1.plot(grouped_data[N_ENVS_HYPERPARAM], grouped_data['Mean_Time_Per_Step'], 
             marker='o', label='Mean (All Envs)', color=thesis_colors['primary'])
    ax1.errorbar(grouped_data[N_ENVS_HYPERPARAM], grouped_data['Mean_Time_Per_Step'],
                 yerr=grouped_data['Std_Dev_Time_Per_Step'], fmt='none', capsize=5,
                 color=thesis_colors['neutral_error'], alpha=0.7)

    ax2.plot(grouped_data[N_ENVS_HYPERPARAM], grouped_data['Mean_Time_Per_Step_per_Env'], 
             marker='s', label='Mean per Env', color=thesis_colors['secondary'])
    ax2.errorbar(grouped_data[N_ENVS_HYPERPARAM], grouped_data['Mean_Time_Per_Step_per_Env'],
                 yerr=grouped_data['Std_Dev_Time_Per_Step_per_Env'], fmt='none', capsize=5,
                 color=thesis_colors['neutral_error'], alpha=0.7)

    ax1.set_xscale('log')
    ax1.set_xlabel(f'Number of Parallel Environments ({N_ENVS_HYPERPARAM})')
    ax1.set_ylabel(r'Avg. Time per Step (All Envs) [s]')
    ax2.set_ylabel(r'Avg. Time per Step per Env [s]')

    ax1.yaxis.label.set_color(thesis_colors['primary'])
    ax2.yaxis.label.set_color(thesis_colors['secondary'])
    ax1.tick_params(axis='y', colors=thesis_colors['primary'])
    ax2.tick_params(axis='y', colors=thesis_colors['secondary'])
    
    ax1.set_xticks(grouped_data[N_ENVS_HYPERPARAM])
    ax1.set_xticklabels(grouped_data[N_ENVS_HYPERPARAM])
    ax1.minorticks_off()

    custom_lines = [
        Line2D([0], [0], color=thesis_colors['primary'], marker='o', label='Mean (All Envs)'),
        Line2D([0], [0], color=thesis_colors['secondary'], marker='s', label='Mean per Env'),
        Line2D([0], [0], color=thesis_colors['neutral_error'], lw=2, label='Standard Deviation'),
    ]
    ax1.legend(custom_lines, [l.get_label() for l in custom_lines], loc='upper left')

    ax1.grid(True, which='major', ls='--', alpha=0.7)
    ax1.spines['top'].set_visible(False)
    ax2.spines['top'].set_visible(False)
    
    output_path = OUTPUT_FOLDER / 'time_per_step_vs_envs.pdf'
    plt.savefig(output_path)
    print(f"\nPlot saved to: {output_path}")

if __name__ == "__main__":
    main()