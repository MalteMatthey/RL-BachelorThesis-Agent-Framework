import logging
import subprocess
import sys
import os
import time
import json
import numpy as np
import pandas as pd
import wandb.apis.public as public_api
from wandb.sdk import wandb_run
from pathlib import Path
from typing import List, Dict, Any

logger = logging.getLogger(__name__)

# --- CONSTANTS ---
FAILED_RUN_PENALTY = -3000.0
API_POLLING_INTERVAL = 20  # seconds
STALLED_RUN_TIMEOUT = 1800 # seconds (30 minutes)
METRIC_TO_MONITOR = "eval/normalized_score_current"  # Default metric for Hyperband

class BaseExecutor:
    """Abstract base class for sweep trial execution strategies."""
    def __init__(self, aggregator_run: wandb_run.Run, fold_dirs: List[Path], group_name: str, sweep_config: Dict[str, Any]):
        self.aggregator_run = aggregator_run
        self.fold_dirs = fold_dirs
        self.group_name = group_name
        self.sweep_config = sweep_config
        self.num_folds = len(fold_dirs)

    def execute(self):
        """Executes the cross-validation strategy."""
        raise NotImplementedError

class SequentialExecutor(BaseExecutor):
    """Executes folds one by one and aggregates the final score at the end."""
    def execute(self):
        logger.info("--- Starting Sequential Fold Execution ---")
        fold_scores = []
        for i, fold_dir in enumerate(self.fold_dirs):
            logger.info(f"--- Launching Training for {fold_dir.name} ({i+1}/{self.num_folds}) ---")
            try:
                process_env = os.environ.copy()
                process_env["WANDB_GROUP"] = self.group_name
                process_env["WANDB_JOB_TYPE"] = f"fold_{fold_dir.name[-1]}"
                process_env.pop("WANDB_RUN_ID", None)

                process = subprocess.run(
                    [sys.executable, "start_run.py", "--run-folder", str(fold_dir), "--skip-feature-engineering"],
                    env=process_env, capture_output=True, text=True, check=True
                )

                score = FAILED_RUN_PENALTY
                for line in process.stdout.splitlines():
                    if "FINAL_VALIDATION_SCORE_PER_STEP:" in line:
                        score = float(line.split(":")[1].strip())
                        logger.info(f"Extracted final score for {fold_dir.name}: {score}")
                        break
                
                if score == FAILED_RUN_PENALTY:
                    logger.warning(f"No FINAL_VALIDATION_SCORE_PER_STEP found in output for {fold_dir.name}")
                    
                fold_scores.append(score)
                self.aggregator_run.log({f"fold_{fold_dir.name[-1]}_score": score}, commit=True)
            except subprocess.CalledProcessError as e:
                logger.error(f"Training failed for {fold_dir.name}:\n{e.stderr}")
                fold_scores.append(FAILED_RUN_PENALTY)

        if fold_scores:
            avg_cv_score = np.mean(fold_scores)
            std_cv_score = np.std(fold_scores)
            logger.info(f"--- CV Complete --- Avg Score: {avg_cv_score:.4f}, Std: {std_cv_score:.4f}")
            self.aggregator_run.log({"avg_cv_score": avg_cv_score, "std_cv_score": std_cv_score})

class HyperbandExecutor(BaseExecutor):
    """
    Executes folds in parallel, monitoring them via the W&B API to provide
    live, per-step aggregated metrics for Hyperband early stopping.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.api = public_api.Api()
        self.metric_to_monitor =  METRIC_TO_MONITOR
        # Initialize processes attribute for cleanup management
        self.processes = {}

    def _launch_fold_processes(self) -> Dict[str, subprocess.Popen]:
        """Launches all fold training scripts as non-blocking subprocesses."""
        self.processes = {}  # Clear processes dictionary
        self.fold_run_paths = []
        
        entity = self.aggregator_run.entity
        project = self.aggregator_run.project
        
        for i, fold_dir in enumerate(self.fold_dirs):
            with open(fold_dir / "model_params.json", 'r') as f:
                model_params = json.load(f)
            run_name = model_params["run_name"]
            run_path = f"{entity}/{project}/{run_name}"
            self.fold_run_paths.append(run_path)

            logger.info(f"--- Launching Training for {fold_dir.name} (Run Name: {run_name}) ---")
            process_env = os.environ.copy()
            process_env["WANDB_GROUP"] = self.group_name
            process_env["WANDB_JOB_TYPE"] = f"fold_{i+1}"
            process_env["WANDB_RUN_NAME"] = run_name # Explicitly set run name
            
            # Ensure W&B authentication is passed to child processes
            if hasattr(self.aggregator_run, 'settings') and self.aggregator_run.settings:
                if hasattr(self.aggregator_run.settings, 'api_key') and self.aggregator_run.settings.api_key:
                    process_env["WANDB_API_KEY"] = self.aggregator_run.settings.api_key
            
            # Also try to get from wandb module directly
            try:
                import wandb
                if wandb.api.api_key:
                    process_env["WANDB_API_KEY"] = wandb.api.api_key
            except Exception:
                pass
            
            # Ensure project and entity are set
            process_env["WANDB_PROJECT"] = self.aggregator_run.project
            process_env["WANDB_ENTITY"] = self.aggregator_run.entity
            process_env.pop("WANDB_RUN_ID", None)
            
            p = subprocess.Popen(
                [sys.executable, "start_run.py", "--run-folder", str(fold_dir), "--skip-feature-engineering"],
                env=process_env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL
            )
            self.processes[run_path] = p
            logger.info(f"Launched process {p.pid} for {run_name}")
        
        # Give processes a moment to start
        time.sleep(2)
        
        return self.processes

    def _check_for_stalled_runs(self, last_logged_step):
        """Check if any run has stalled and log an error if so."""
        if not hasattr(self, '_last_log_time'):
            self._last_log_time = time.time()

        if time.time() - self._last_log_time > STALLED_RUN_TIMEOUT:
            logger.error(f"No new steps logged for over {STALLED_RUN_TIMEOUT}s. Trial might be stalled.")
            # Reset timer to avoid spamming logs
            self._last_log_time = time.time()

    def _cleanup_processes(self):
        """Forcefully terminates all child fold processes."""
        logger.info("Cleaning up child fold processes...")
        for run_path, p in self.processes.items():
            if p.poll() is None:  # If the process is still running
                logger.warning(f"Process for {run_path} (PID: {p.pid}) is still running. Terminating.")
                try:
                    p.terminate()  # Send SIGTERM
                    p.wait(timeout=10) # Wait for it to die gracefully
                except subprocess.TimeoutExpired:
                    logger.error(f"Process {p.pid} did not terminate gracefully. Sending SIGKILL.")
                    p.kill() # The forceful option
                except Exception as e:
                    logger.error(f"Error during cleanup of process {p.pid}: {e}")
        logger.info("Cleanup complete.")


    def execute(self):
        try:
            logger.info("--- Starting Hyperband Parallel Fold Execution ---")
            self.aggregator_run.define_metric("live_avg_score", step_metric="step")
            self.aggregator_run.define_metric("live_std_score", step_metric="step")

            self._launch_fold_processes()
            monitored_steps = set()
            last_logged_step = -1

            while True:
                time.sleep(API_POLLING_INTERVAL)
                
                # Check process status and capture any early failures
                running_processes = 0
                for run_path, p in self.processes.items():
                    return_code = p.poll()
                    if return_code is not None and return_code != 0:
                        if run_path not in getattr(self, '_logged_failures', set()):
                            stdout, stderr = p.communicate()
                            logger.error(f"Process for {run_path} failed with return code {return_code}")
                            logger.error(f"STDERR: {stderr}")
                            # Track that we've logged this failure
                            if not hasattr(self, '_logged_failures'):
                                self._logged_failures = set()
                            self._logged_failures.add(run_path)
                    elif return_code is None:
                        running_processes += 1
                    elif return_code == 0:
                        # Process completed successfully
                        if run_path not in getattr(self, '_logged_completions', set()):
                            logger.info(f"Process for {run_path} completed successfully")
                            if not hasattr(self, '_logged_completions'):
                                self._logged_completions = set()
                            self._logged_completions.add(run_path)
                
                all_folds_finished = all(p.poll() is not None for p in self.processes.values())
                
                try:
                    # Use a filter to fetch only the runs we care about
                    run_names = [os.path.basename(path) for path in self.fold_run_paths]
                    fold_runs = self.api.runs(path=f"{self.aggregator_run.entity}/{self.aggregator_run.project}", filters={
                        "display_name": {"$in": run_names}
                    })
                    
                    # If no runs found with display_name filter, try without filter and match manually
                    if len(fold_runs) == 0:
                        all_runs = self.api.runs(path=f"{self.aggregator_run.entity}/{self.aggregator_run.project}")
                        fold_runs = [run for run in all_runs if run.name in run_names or run.display_name in run_names]
                except Exception as e:
                    logger.error(f"W&B API call failed: {e}. Retrying...")
                    continue

                scores_by_step = {}
                for run in fold_runs:
                    # Fetch both the custom step for the metric and the internal wandb step
                    history = run.history(keys=["_step", self.metric_to_monitor, "train/step"], pandas=True, x_axis="_step")
                    for _, row in history.iterrows():
                        # The index of the returned dataframe is the x_axis, which we set to _step.
                        # This gives us the actual training step.
                        score = row[self.metric_to_monitor]
                        if pd.notna(score):
                            # Use 'train/step' if available, otherwise fall back to the history index (_step)
                            step = int(row.get("train/step", row.name))
                            scores_by_step.setdefault(step, []).append(score)
                
                new_steps_logged = False
                # Sort by the actual training step
                for step, scores in sorted(scores_by_step.items()):
                    # Check if all folds have reported for this specific training step
                    if len(scores) == self.num_folds and step not in monitored_steps:
                        avg_score = np.mean(scores)
                        std_score = np.std(scores)
                        
                        self.aggregator_run.log({
                            "live_avg_score": avg_score,
                            "live_std_score": std_score,
                            "step": step
                        }, commit=True)
                        
                        logger.info(f"Aggregated Step {step}: Avg Score={avg_score:.4f} (from {len(scores)} folds)")
                        monitored_steps.add(step)
                        last_logged_step = step
                        new_steps_logged = True

                if new_steps_logged:
                    self._last_log_time = time.time()
                else:
                    self._check_for_stalled_runs(last_logged_step)

                if all_folds_finished:
                    logger.info("All fold processes have terminated.")
                    break

            # Log final summary metric for the sweep controller
            if monitored_steps:
                final_step = max(monitored_steps)
                final_scores = scores_by_step.get(final_step, [FAILED_RUN_PENALTY])
                final_avg = np.mean(final_scores)
                final_std = np.std(final_scores)
                logger.info(f"--- CV Complete --- Final Avg Score @ step {final_step}: {final_avg:.4f}")
                self.aggregator_run.log({"avg_cv_score": final_avg, "std_cv_score": final_std})
            else:
                logger.error("No steps were aggregated. Logging failure.")
                self.aggregator_run.log({"avg_cv_score": FAILED_RUN_PENALTY})

        finally:
            self._cleanup_processes()