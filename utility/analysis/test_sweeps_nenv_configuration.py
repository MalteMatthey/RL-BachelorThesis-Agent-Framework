import wandb
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# --- Configuration ---
# Replace these with your actual W&B username, project name, and sweep IDs
ENTITY = "mlte_-karlsruhe-institute-of-technology"
PROJECT = "rl-agent-household-battery-control-sweeps_coordinator"
# List of sweep IDs, each corresponding to a different n_envs config

# List of sweep IDs, each corresponding to a different n_envs config
# The n_envs value for each sweep will be fetched from the run config.
SWEEP_IDS = [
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
    # Add more sweep IDs here, with comments for n_envs as needed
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

# Name of the hyperparameter for the environment configuration
N_ENVS_HYPERPARAM = "n_envs"



# --- 1. Retrieve runs from all sweeps ---
api = wandb.Api()
all_run_data = []

for sweep_id in SWEEP_IDS:
    try:
        sweep = api.sweep(f"{ENTITY}/{PROJECT}/{sweep_id}")
        runs = sweep.runs
        print(f"Found runs in sweep '{sweep_id}': {len(runs)}")
    except Exception as e:
        print(f"Could not find or access sweep '{sweep_id}'. Trying to filter runs via the project.")
        print(f"Error: {e}")
        runs = api.runs(f"{ENTITY}/{PROJECT}", filters={"sweep": sweep_id})
        print(f"Found runs via project filter: {len(runs)}")

    if not runs:
        print(f"No runs found for sweep {sweep_id}. Skipping.")
        continue

    # --- 2 & 3. Extract and process data ---
    for run in runs:
        # Filter out runs that are not folds
        if "_fold_" not in run.name:
            print(f"Skipping run {run.name} ({run.id}): Name does not contain '_fold_'.")
            continue

        # Always get n_envs from run config
        n_envs = run.config.get(N_ENVS_HYPERPARAM)
        # Skip if the hyperparameter is not found or not numeric
        if n_envs is None or not isinstance(n_envs, (int, float)):
            print(f"Skipping run {run.name} ({run.id}): '{N_ENVS_HYPERPARAM}' not found or not numeric in config.")
            continue

        # Retrieve metric history
        history = run.history(keys=["_step", "_runtime"], samples=2000)

        if history.empty or "_step" not in history.columns or "_runtime" not in history.columns:
            print(f"Skipping run {run.name} ({run.id}): Missing '_step' or '_runtime' in history.")
            continue

        valid_history = history.dropna(subset=["_step", "_runtime"]).reset_index(drop=True)
        if valid_history.empty:
            print(f"Skipping run {run.name} ({run.id}): No entries with both '_step' and '_runtime'.")
            continue

        initial_runtime = valid_history["_runtime"].iloc[0]
        initial_step = valid_history["_step"].iloc[0]
        final_runtime = valid_history["_runtime"].iloc[-1]
        final_step = valid_history["_step"].iloc[-1]

        if final_step < 4000:
            print(f"Skipping run {run.name} ({run.id}): Too few steps ({final_step}) to be meaningful.")
            continue

        runtime_diff = final_runtime - initial_runtime
        step_diff = final_step - initial_step
        if pd.isna(runtime_diff) or pd.isna(step_diff) or step_diff == 0:
            avg_time_per_step_overall = np.nan
        else:
            avg_time_per_step_overall = runtime_diff / step_diff

        avg_time_per_step_per_env = avg_time_per_step_overall * n_envs if pd.notna(avg_time_per_step_overall) else np.nan

        all_run_data.append({
            "run_id": run.id,
            "run_name": run.name,
            N_ENVS_HYPERPARAM: n_envs,
            "avg_time_per_step_overall": avg_time_per_step_overall,
            "avg_time_per_step_per_env": avg_time_per_step_per_env,
            "final_step": final_step,
            "final_runtime": final_runtime,
            "step_diff": step_diff,
            "runtime_diff": runtime_diff,
            "sweep_id": sweep_id
        })


df = pd.DataFrame(all_run_data)

# --- 5. Aggregate data ---
# Remove runs where the calculation failed
df_clean = df.dropna(subset=["avg_time_per_step_overall"]).copy()

if df_clean.empty:
    print("No valid data for analysis after calculating 'avg_time_per_step_overall'.")
    exit()

# Group by n_envs and calculate the mean for both metrics
grouped_data = df_clean.groupby(N_ENVS_HYPERPARAM).agg(
    Mean_Time_Per_Step=('avg_time_per_step_overall', 'mean'),
    Std_Dev_Time_Per_Step=('avg_time_per_step_overall', 'std'),
    Mean_Time_Per_Step_per_Env=('avg_time_per_step_per_env', 'mean'),
    Std_Dev_Time_Per_Step_per_Env=('avg_time_per_step_per_env', 'std'),
    Num_Runs=('avg_time_per_step_overall', 'count')
).reset_index()

print("\n--- Average time per step per n_envs configuration ---")
print(grouped_data)

# --- Optional: Visualization ---
# Twin-axis plot for better scaling
fig, ax1 = plt.subplots(figsize=(12, 7))
ax2 = ax1.twinx()
ax1.set_xscale('log')
ax1.set_xlabel(f'Number of Environments ({N_ENVS_HYPERPARAM}) [log scale]')
ax1.set_ylabel('Time per Step (All Envs) (seconds)')
ax2.set_ylabel('Time per Step per Env (seconds)')

# Plot overall metrics on ax1
line1, = ax1.plot(grouped_data[N_ENVS_HYPERPARAM], grouped_data['Mean_Time_Per_Step'], marker='o', label='Mean (All Envs)', color='tab:blue')
err1 = ax1.errorbar(
    grouped_data[N_ENVS_HYPERPARAM], grouped_data['Mean_Time_Per_Step'],
    yerr=grouped_data['Std_Dev_Time_Per_Step'], fmt='none', capsize=5,
    color='gray', alpha=0.7)

# Plot per-env metrics on ax2
line2, = ax2.plot(grouped_data[N_ENVS_HYPERPARAM], grouped_data['Mean_Time_Per_Step_per_Env'], marker='s', label='Mean per Env', color='tab:orange')
err2 = ax2.errorbar(
    grouped_data[N_ENVS_HYPERPARAM], grouped_data['Mean_Time_Per_Step_per_Env'],
    yerr=grouped_data['Std_Dev_Time_Per_Step_per_Env'], fmt='none', capsize=5,
    color='lightcoral', alpha=0.7)

plt.title('Average Time per Step vs. Number of Environments')
ax1.set_xticks(grouped_data[N_ENVS_HYPERPARAM])
ax1.set_xticklabels(grouped_data[N_ENVS_HYPERPARAM])

# Combine legends
custom_lines = [
    Line2D([0], [0], color='tab:blue', marker='o', label='Mean (All Envs)'),
    Line2D([0], [0], color='tab:orange', marker='s', label='Mean per Env'),
    Line2D([0], [0], color='gray', lw=2, label='Std Dev (All Envs)'),
    Line2D([0], [0], color='lightcoral', lw=2, label='Std Dev per Env'),
]
ax1.legend(custom_lines, [l.get_label() for l in custom_lines], loc='upper left')

ax1.grid(True, which='both', ls='--', alpha=0.7)
plt.show()

# --- Additional analysis: Show individual runs ---
print("\n--- Details per run (calculated avg_time_per_step_overall and per-env) ---")
print(df_clean[[
    N_ENVS_HYPERPARAM,
    'run_name',
    'avg_time_per_step_overall',
    'avg_time_per_step_per_env',
    'step_diff',
    'runtime_diff',
    'final_step'
]].sort_values(by=N_ENVS_HYPERPARAM))