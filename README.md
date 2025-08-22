# RL Agent for Household Battery Control

This project implements a complete pipeline for training and evaluating a Reinforcement Learning (RL) agent to control a residential battery energy storage system. The primary objective of the agent is to minimize the household's electricity costs by making intelligent decisions about when to charge, discharge, or hold the battery's state. It leverages real-world data for PV generation, household load, and electricity prices to learn an optimal control policy.

The pipeline is designed for reproducibility and scalability, integrating cloud storage for data and configurations, enabling a "train-anywhere" workflow suitable for local machines or HPC clusters.

## Project Structure

The repository is organized into a sequential pipeline, with modules for each stage of the process:

| Directory | Purpose |
| :--- | :--- |
| **`01_data_preparation/`** | Fetches, processes, and converts raw household data from an API into Parquet format. |
| **`02_feature_engineering/`** | Applies a configurable sequence of transformations to the raw data to generate features for the RL agent. |
| **`03_model_run/`** | Contains the core RL training logic, including the custom Gym environment, model factories (using Stable Baselines 3), and training orchestration. |
| **`04_evaluation/`** | Provides scripts to evaluate a trained agent against a rule-based baseline, generating comparative reports and plots. |
| **`sweeps_coordinator/`** | Manages hyperparameter tuning sweeps with Weights & Biases, including k-fold cross-validation and dynamic configuration generation. |
| **`runs/`** | Central directory for storing all experiment configurations (single runs and sweeps). This folder is synchronized with B2 cloud storage. |
| **`raw_data/`** | Local cache for the initial dataset downloaded by the data preparation step. |
| **`utility/`** | Contains helper modules, including the Backblaze B2 cloud storage handler. |

## Setup and Installation

1.  **Clone the Repository:**
    ```bash
    git clone https://gitlab.kit.edu/kit/aifb/BIS/abschlussarbeiten/2025/ba_matthey_rl/rl-agent-household-battery-control.git
    cd rl-agent-household-battery-control
    ```

2.  **Install Dependencies:**
    It is recommended to use a virtual environment.
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    pip install -r requirements.txt
    ```

3.  **Configure Environment Variables:**
    Copy the example `.env` file and fill in your credentials.
    ```bash
    cp .env.example .env
    ```
    You will need to populate the `.env` file with the following keys:
    *   `HOUSEHOLD_API_KEY`: API key for the [household data service](https://gitlab.kit.edu/kit/aifb/BIS/abschlussarbeiten/2025/ba_matthey_rl/household_data_server.git).
    *   `B2_KEY_ID`: Backblaze B2 Key ID for cloud storage.
    *   `B2_APPLICATION_KEY`: Backblaze B2 Application Key.
    *   `B2_BUCKET_NAME`: The name of the B2 bucket used for synchronization.

## Workflow

The project follows a four-step workflow: data preparation, configuration, training, and evaluation.

### Step 1: Data Preparation

This step involves fetching data for a specific household and time range and saving it locally.

1.  **Navigate to the directory:**
    ```bash
    cd 01_data_preparation/
    ```
2.  **Configure the Script:**
    Open `main.py` and set the `HOUSEHOLD_ID`, `START_TIME`, and `END_TIME` constants to define the dataset you want to retrieve.
3.  **Run the Script:**
    ```bash
    python main.py
    ```
4.  **Output:**
    The script will create a new folder in the `raw_data/` directory (e.g., `raw_data/estonia2023_household_id_2_001/`). This folder will contain:
    *   `household_data.parquet`: A single Parquet file with all the time-series data for the household, optimized for RL training.
    *   `household_config.json`: A JSON file containing metadata about the household (e.g., battery capacity, PV system details).

### Step 2: Adding and Synchronizing Run Configurations

All experiments are defined by configuration files located in the `runs/` directory. This directory is synchronized with B2 cloud storage, allowing you to define configurations on one machine and execute them on another.

#### Adding a New Single Run

A "single run" is a one-off training experiment with a fixed set of hyperparameters.

1.  **Use the Recipe:** Copy the `runs/run_recipe/` directory to a new folder within `runs/`. The naming convention `run_XXX_description` is recommended (e.g., `run_001_initial_dqn_test`).
2.  **Configure `model_params.json`:** This file defines the algorithm, hyperparameters, network architecture, and training duration.
3.  **Configure `features.json`:** This file controls the feature engineering pipeline, specifying which raw features to select and which transformations (lags, aggregations, etc.) to apply.

#### Adding a New Sweep Configuration

A "sweep" is a hyperparameter optimization experiment managed by Weights & Biases.

1.  **Use the Recipe:** Copy the `runs/sweep_recipe/` directory to a new folder within `runs/`.
2.  **Configure `sweep.yaml`:** This is the master configuration file for the sweep. Here you define the hyperparameter search space (e.g., ranges for learning rate, network size) and the optimization metric (e.g., `eval/normalized_score_best`).
3.  **Configure Feature Subsets:** The `feature_configs/` directory contains modular JSON files for different feature sets. The `sweep.yaml` can include boolean flags to dynamically combine these subsets, allowing the sweep to test different feature combinations.

#### Synchronizing Configurations to the Cloud

After adding or modifying run configurations, you must upload them to the B2 cloud storage. This makes them accessible to any training machine.

1.  **Run the Sync Tool:**
    ```bash
    python runs/sync_continuous_cmd_tool.py sync
    ```
    This tool will scan the local `runs/` directory and upload any new or changed configurations to your B2 bucket. It can be left running to provide continuous synchronization.

### Step 3: Training

Training can be initiated for a single run or as part of a sweep. The system automatically downloads the required data and configurations from B2.

#### Training a Single Run

Use the `03_model_run/start_run.py` script to launch a single experiment. It can be run interactively or non-interactively.

1.  **Launch the Tool:**
    ```bash
    cd 03_model_run/
    python start_run.py
    ```
2.  **Interactive Mode:**
    If run without arguments, the script enters interactive mode:
    *   It synchronizes with B2 to fetch the latest run configurations.
    *   It displays a list of available single runs.
    *   You can select a run by its number and provide optional flags.

3.  **Non-Interactive Mode:**
    To run a specific configuration directly, use the `--run-folder` argument:
    ```bash
    python 03_model_run/start_run.py --run-folder runs/run_001_initial_dqn_test
    ```

The script first runs the feature engineering pipeline (unless skipped) and then proceeds to model training. All results, including checkpoints, logs, and the best model, are saved back to the run's folder and synchronized to B2 if continuous sync is enabled.

**Available Flags:**

| Flag | Description |
| :--- | :--- |
| `--run-folder <folder_path>` | Executes a specific run non-interactively. |
| `--no-wandb` | Disables logging to Weights & Biases. |
| `--resume` | Resumes training from the latest saved checkpoint. |
| `--skip-feature-engineering` | Skips the feature engineering step and uses existing features. |
| `--continuous-sync` | Enables continuous synchronization of results to B2 cloud storage during the run. |

#### Running a Sweep

Sweeps are executed by `wandb` agents. You can launch multiple agents in parallel, and each will request a set of hyperparameters from the W&B server and run a trial.

1.  **Launch Agents:** The `launch_agents.sh` script is provided as a template for launching multiple agents on a machine with one or more GPUs.
    *   Edit the script to set your `SWEEP_ID` and `WANDB_API_KEY`.
    *   Adjust `AGENTS_PER_GPU` and the `GPUS` array to match your hardware.
2.  **Execute the script:**
    ```bash
    ./launch_agents.sh
    ```
    Each agent will execute the `sweeps_coordinator/run_sweep.py` script, which performs k-fold cross-validation for the given set of hyperparameters and reports the aggregated validation score back to W&B.

### Step 4: Evaluation

After a model is trained, you can evaluate its performance against a simple rule-based agent on a hold-out test set.

1.  **Run the Evaluation Script:**
    ```bash
    python 04_evaluation/run_evaluation.py --run-folder runs/<your_run_folder_name>
    ```
    By default, it evaluates `best_model.zip`. You can specify another model file with the `--model-filename` argument.

2.  **Output:**
    The script creates a `test_analysis/` directory inside your run folder containing:
    *   `summary_report.json` and `summary_report.txt`: Key performance metrics comparing the RL agent to the rule-based agent.
    *   `rl_agent_results.csv` and `rule_based_agent_results.csv`: Detailed step-by-step data for each agent's performance during the evaluation episode.
    *   A series of `.png` plots visualizing the comparison, including cumulative costs, power flows, and action distributions.