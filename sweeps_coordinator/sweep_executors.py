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
import signal

logger = logging.getLogger(__name__)

# --- CONSTANTS ---
FAILED_RUN_PENALTY = -3000.0
API_POLLING_INTERVAL = 20  # seconds
STALLED_RUN_TIMEOUT = 1800 # seconds (30 minutes)
METRIC_TO_MONITOR = "eval/normalized_score_current"  # Default metric for Hyperband

class BaseExecutor:
    """Abstract base class for sweep trial execution strategies."""
    def __init__(self, aggregator_run: wandb_run.Run, fold_dirs: List[Path], group_name: str, sweep_config: Dict[str, Any], profile: bool = False):
        self.aggregator_run = aggregator_run
        self.fold_dirs = fold_dirs
        self.group_name = group_name
        self.sweep_config = sweep_config
        self.num_folds = len(fold_dirs)
        self.profile = profile

    def execute(self):
        """
        Executes the cross-validation strategy.
        
        Returns:
            Dict[str, Any]: Dictionary containing execution status and details:
                - 'status': str - One of 'completed', 'hyperband_terminated', 'early_stopped', 'failed', 'interrupted'
                - 'reason': str - Human-readable description of why execution ended
                - 'best_score': float - Best score achieved (if any)
        """
        raise NotImplementedError

class SequentialExecutor(BaseExecutor):
    """Executes folds one by one and aggregates the final score at the end."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        logger.info("SequentialExecutor initialized.")
        self.stderr_files = {}

    def _get_crash_details(self, run_name: str, max_lines: int = 10) -> str:
        """Get the last few lines of stderr from a crashed process for debugging."""
        try:
            stderr_path = self.stderr_files.get(run_name)
            if not stderr_path or not stderr_path.exists():
                return "No stderr log available"
            
            with open(stderr_path, 'r') as f:
                lines = f.readlines()
                if not lines:
                    return "Empty stderr log"
                
                # Get last few lines, removing empty lines
                relevant_lines = [line.strip() for line in lines[-max_lines:] if line.strip()]
                if not relevant_lines:
                    return "No error output in stderr"
                
                return " | ".join(relevant_lines)
        except Exception as e:
            return f"Error reading stderr: {e}"

    def execute(self):
        logger.info("--- Starting Sequential Fold Execution ---")
        fold_scores = []
        
        try:
            for i, fold_dir in enumerate(self.fold_dirs):
                logger.info(f"--- Launching Training for {fold_dir.name} ({i+1}/{self.num_folds}) ---")
                try:
                    process_env = os.environ.copy()
                    process_env["WANDB_GROUP"] = self.group_name
                    process_env["WANDB_JOB_TYPE"] = f"fold_{fold_dir.name[-1]}"
                    process_env.pop("WANDB_RUN_ID", None)

                    # Base command to run the training script for a fold
                    base_command = [
                        sys.executable, 
                        str(Path(__file__).resolve().parents[1] / 'start_run.py'),
                        '--run-folder',
                        str(fold_dir.relative_to(Path.cwd() / 'runs')),
                    ]
                    
                    # Add profiling flag if enabled
                    if self.profile:
                        base_command.append('--profile')

                    # Disable wandb for fold runs if configured
                    if self.sweep_config.get("disable_wandb", False):
                        logger.info("Wandb logging is disabled for this sweep. Adding --disable-wandb flag.")
                        base_command.append("--disable-wandb")

                    process = subprocess.run(
                        base_command,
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
                best_avg_score = np.mean(fold_scores)
                std_cv_score = np.std(fold_scores)
                logger.info(f"--- CV Complete --- Avg Score: {best_avg_score:.4f}, Std: {std_cv_score:.4f}")
                self.aggregator_run.log({"best_avg_score": best_avg_score, "std_cv_score": std_cv_score})
                
                return {
                    'status': 'completed',
                    'reason': 'All folds completed successfully',
                    'best_score': best_avg_score
                }
            else:
                return {
                    'status': 'failed',
                    'reason': 'No valid fold scores obtained',
                    'best_score': FAILED_RUN_PENALTY
                }
        except KeyboardInterrupt:
            logger.warning("Sequential execution interrupted by user")
            return {
                'status': 'interrupted',
                'reason': 'Execution interrupted by user (KeyboardInterrupt)',
                'best_score': np.mean(fold_scores) if fold_scores else FAILED_RUN_PENALTY
            }
        except Exception as e:
            logger.error(f"Sequential execution failed with exception: {e}")
            return {
                'status': 'failed',
                'reason': f'Execution failed with exception: {str(e)}',
                'best_score': np.mean(fold_scores) if fold_scores else FAILED_RUN_PENALTY
            }

class HyperbandExecutor(BaseExecutor):
    """
    Executes folds in parallel, monitoring them via the W&B API to provide
    live, per-step aggregated metrics for Hyperband early stopping.
    Includes an additional, internal early stopping mechanism for the aggregator run itself.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.api = public_api.Api(timeout=60)
        self.step_metric = "training_step"  # Use a custom name for the step metric
        self.metric_to_monitor = METRIC_TO_MONITOR
        self.processes = {}
        self.stderr_files = {}

        # Aggregator Early Stopping Initialization
        self.es_config = self.sweep_config.get("aggregator_early_stopping")
        self.es_enabled = isinstance(self.es_config, dict)

        if self.es_enabled:
            # Goal is always to maximize the score for this executor
            self.es_patience = int(self.es_config.get("patience", 10))
            self.es_min_delta = float(self.es_config.get("min_delta", 0.0))
            self.es_min_evals = int(self.es_config.get("min_evals", 0))
            self.es_patience_counter = 0
            self.es_best_metric_val = -float('inf')
            self.es_evals_observed = 0
            logger.info(
                f"Aggregator early stopping enabled: "
                f"patience={self.es_patience}, min_delta={self.es_min_delta}, min_evals={self.es_min_evals}."
            )

    def _launch_fold_processes(self) -> Dict[str, subprocess.Popen]:
        """Launches all fold training scripts as non-blocking subprocesses."""
        self.processes = {}
        self.fold_run_names = []
        self.stderr_files = {}  # Track stderr log files
        
        for i, fold_dir in enumerate(self.fold_dirs):
            with open(fold_dir / "model_params.json", 'r') as f:
                model_params = json.load(f)
            run_name = model_params["run_name"]
            self.fold_run_names.append(run_name)

            logger.info(f"--- Launching Training for {fold_dir.name} (Run Name: {run_name}) ---")
            process_env = os.environ.copy()
            process_env["WANDB_GROUP"] = self.group_name
            process_env["WANDB_JOB_TYPE"] = f"fold_{i+1}"
            process_env["WANDB_RUN_NAME"] = run_name 
            process_env["WANDB_PROJECT"] = self.aggregator_run.project
            process_env["WANDB_ENTITY"] = self.aggregator_run.entity
            process_env.pop("WANDB_RUN_ID", None)
            
            # Pass auth credentials
            if hasattr(self.aggregator_run, 'settings') and hasattr(self.aggregator_run.settings, 'api_key'):
                if self.aggregator_run.settings.api_key:
                    process_env["WANDB_API_KEY"] = self.aggregator_run.settings.api_key
            
            # Also try to get from wandb module directly
            try:
                import wandb
                if wandb.api.api_key:
                    process_env["WANDB_API_KEY"] = wandb.api.api_key
            except Exception:
                pass
            
            # Create stderr log file for this process
            stderr_log_path = fold_dir / f"{run_name}_stderr.log"
            self.stderr_files[run_name] = stderr_log_path
            
            # Build command with optional profiling flag
            command = [sys.executable, str(Path(__file__).resolve().parents[1] / 'start_run.py'), "--run-folder", str(fold_dir), "--skip-feature-engineering"]
            if self.profile:
                command.append("--profile")
            
            with open(stderr_log_path, 'w') as stderr_file:
                # On Unix-like systems, start the process in a new session
                # to become the leader of a new process group. This allows
                # sending signals to the entire group, including subprocesses
                # spawned by the child (e.g., by RL libraries).
                # On Windows, we use CREATE_NEW_PROCESS_GROUP for a similar effect.
                preexec_fn = os.setsid if sys.platform != "win32" else None
                creation_flags = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
                
                p = subprocess.Popen(
                    command,
                    env=process_env,
                    stdout=subprocess.DEVNULL,
                    stderr=stderr_file,
                    preexec_fn=preexec_fn,
                    creationflags=creation_flags
                )
                self.processes[run_name] = p
                logger.info(f"Launched process {p.pid} for {run_name}, stderr logged to {stderr_log_path}")
        
        time.sleep(5) # Give processes a moment to initialize and appear in the API
        return self.processes

    def _get_crash_details(self, run_name: str, max_lines: int = 10) -> str:
        """Get the last few lines of stderr from a crashed process for debugging."""
        try:
            stderr_path = self.stderr_files.get(run_name)
            if not stderr_path or not stderr_path.exists():
                return "No stderr log available"
            
            with open(stderr_path, 'r') as f:
                lines = f.readlines()
                if not lines:
                    return "Empty stderr log"
                
                # Get last few lines, removing empty lines
                relevant_lines = [line.strip() for line in lines[-max_lines:] if line.strip()]
                if not relevant_lines:
                    return "No error output in stderr"
                
                return " | ".join(relevant_lines)
        except Exception as e:
            return f"Error reading stderr log: {str(e)}"

    def _check_for_stalled_runs(self, last_logged_step_time):
        """Check if any run has stalled and log an error if so."""
        if time.time() - last_logged_step_time > STALLED_RUN_TIMEOUT:
            logger.error(f"No new steps logged for over {STALLED_RUN_TIMEOUT}s. Trial might be stalled.")
            return True
        return False

    def _cleanup_processes(self):
        """Forcefully terminates all child fold processes and their subprocesses."""
        logger.info("Cleaning up child fold processes...")
        for run_name, p in self.processes.items():
            if p.poll() is None:
                logger.warning(f"Process for {run_name} (PID: {p.pid}) is still running. Terminating group.")
                try:
                    # On Unix, send SIGTERM to the entire process group.
                    # On Windows, send CTRL_C_EVENT to the process group, which is
                    # handled by the child's SIGINT handler.
                    if sys.platform != "win32":
                        os.killpg(os.getpgid(p.pid), signal.SIGTERM)
                    else:
                        # On Windows, use taskkill to terminate the entire process tree.
                        # This sends a CTRL+C signal to the process, allowing it to shut down gracefully.
                        # The /T flag ensures child processes are also terminated.
                        subprocess.run(f"taskkill /PID {p.pid} /T", check=False, capture_output=True)
                    
                    # Wait for a longer period to allow graceful shutdown and profile saving
                    p.wait(timeout=30) 
                except subprocess.TimeoutExpired:
                    logger.error(f"Process group for {p.pid} did not terminate gracefully. Sending SIGKILL.")
                    if sys.platform != "win32":
                        os.killpg(os.getpgid(p.pid), signal.SIGKILL)
                    else:
                        # Force kill the process tree if graceful shutdown fails.
                        # The /F flag forcefully terminates the process.
                        subprocess.run(f"taskkill /F /PID {p.pid} /T", check=False, capture_output=True)
                except ProcessLookupError:
                    logger.info(f"Process {p.pid} for {run_name} already terminated.")
                except Exception as e:
                    logger.error(f"Error during cleanup of process {p.pid}: {e}")
        logger.info("Cleanup complete.")

    def _check_aggregator_early_stopping(self, current_score: float) -> bool:
        """
        Checks if the aggregator run should be stopped early based on its own performance.
        This is an additional check to the Hyperband algorithm itself.

        Args:
            current_score: The live average score for the current step.

        Returns:
            True if the trial should be stopped, False otherwise.
        """
        self.es_evals_observed += 1

        # Always track the best score seen so far. The goal is to maximize.
        if current_score > self.es_best_metric_val + self.es_min_delta:
            self.es_best_metric_val = current_score
            self.es_patience_counter = 0
        else:
            # Only increment patience if we are past the warmup period
            if self.es_evals_observed > self.es_min_evals:
                self.es_patience_counter += 1

        # Check for stopping condition only after the minimum number of evals have been observed
        if self.es_evals_observed > self.es_min_evals and self.es_patience_counter >= self.es_patience:
            logger.info(
                f"--- AGGREGATOR EARLY STOPPING TRIGGERED --- "
                f"No improvement > {self.es_min_delta} for {self.es_patience} evals (after {self.es_min_evals} initial evals). "
                f"Best score achieved: {self.es_best_metric_val:.4f}"
            )
            return True

        return False

    def execute(self):
        termination_status = {
            'status': 'failed',
            'reason': 'Unknown termination reason',
            'best_score': FAILED_RUN_PENALTY
        }
        
        try:
            logger.info("--- Starting Hyperband Parallel Fold Execution ---")
            # Define the custom step metric itself to encourage the UI to use it as the default x-axis
            self.aggregator_run.define_metric(self.step_metric, hidden=True)
            # Use a custom step metric for aggregation to ensure correct x-axis in W&B
            self.aggregator_run.define_metric("live_avg_score", step_metric=self.step_metric)
            self.aggregator_run.define_metric("live_std_score", step_metric=self.step_metric)
            self.aggregator_run.define_metric("best_avg_score", step_metric=self.step_metric)

            self._launch_fold_processes()
            monitored_steps = set()
            last_log_time = time.time()
            best_avg_score = -float('inf')
            early_stop_triggered = False
            stalled_run_detected = False

            try:
                while True:
                    time.sleep(API_POLLING_INTERVAL)

                    # Check if early stopping was triggered in a previous iteration
                    if early_stop_triggered:
                        logger.info("Early stopping was triggered in a previous iteration, breaking loop.")
                        termination_status = {
                            'status': 'early_stopped',
                            'reason': 'Aggregator early stopping triggered (no improvement detected)',
                            'best_score': best_avg_score
                        }
                        break

                    # Check for failed or completed processes
                    running_processes = 0
                    crashed_processes = 0
                    crashed_details = []
                    for run_name, p in self.processes.items():
                        poll_result = p.poll()
                        if poll_result is None:
                            running_processes += 1
                        elif poll_result != 0:
                            logger.error(f"Child process for {run_name} (PID: {p.pid}) crashed with exit code {poll_result}.")
                            crashed_processes += 1
                            # Get stderr details for debugging
                            stderr_details = self._get_crash_details(run_name)
                            crashed_details.append(f"{run_name}(PID:{p.pid},exit:{poll_result}): {stderr_details}")
                    
                    if crashed_processes > 0:
                        logger.error(f"{crashed_processes} child process(es) crashed. Terminating trial.")
                        crashed_info = " || ".join(crashed_details)
                        termination_status = {
                            'status': 'failed',
                            'reason': f'{crashed_processes} child process(es) crashed: {crashed_info}',
                            'best_score': FAILED_RUN_PENALTY
                        }
                        break

                    all_folds_finished = (running_processes == 0)

                    try:
                        # Fetch runs using a filter for efficiency
                        fold_runs = self.api.runs(
                            path=f"{self.aggregator_run.entity}/{self.aggregator_run.project}",
                            filters={"display_name": {"$in": self.fold_run_names}}
                        )
                        # Ensure we have found the runs for all folds before proceeding
                        if len(fold_runs) < self.num_folds and not all_folds_finished:
                            continue

                    except Exception as e:
                        logger.error(f"W&B API call failed: {e}. Retrying...")
                        continue

                    # Use Pandas to align scores
                    all_histories = []
                    for run in fold_runs:
                        # Fetch raw history to get the actual training step
                        history = run.history(keys=[self.metric_to_monitor, "_step"], pandas=True)

                        # Ensure the run has logged the metrics we need
                        if not history.empty and self.metric_to_monitor in history.columns and "_step" in history.columns:
                            # Use the real training step as the index
                            history_clean = history[[self.metric_to_monitor, "_step"]].dropna()
                            history_clean = history_clean.set_index("_step")
                            history_clean = history_clean.rename(columns={self.metric_to_monitor: f"score_{run.name}"})
                            
                            # Ensure the index is int
                            history_clean.index = history_clean.index.astype(int)
                            
                            # Remove duplicate steps, keeping the last score reported for a step
                            history_clean = history_clean[~history_clean.index.duplicated(keep='last')]
                            all_histories.append(history_clean)

                    if len(all_histories) < self.num_folds and not all_folds_finished:
                        continue

                    if not all_histories:
                        if all_folds_finished:
                            logger.error("All fold processes finished but no history was found.")
                            termination_status = {
                                'status': 'failed',
                                'reason': 'All fold processes finished but no metrics were logged',
                                'best_score': FAILED_RUN_PENALTY
                            }
                            break
                        else:
                            continue # Wait for runs to appear

                    # Combine all individual fold histories into one DataFrame
                    combined_df = pd.concat(all_histories, axis=1)
                    combined_df = combined_df.sort_index()

                    # Implement conservative "high-water mark" aggregation
                    
                    # 1. Find the latest step reported by each fold
                    last_step_per_fold = {f"score_{run.name}": history.index.max() for run, history in zip(fold_runs, all_histories) if not history.empty}

                    # Ensure we have data from all folds before proceeding
                    if len(last_step_per_fold) < self.num_folds:
                        if all_folds_finished:
                            logger.error(f"Some folds finished without reporting any metrics. Found data for {len(last_step_per_fold)}/{self.num_folds} folds.")
                            termination_status = {
                                'status': 'failed',
                                'reason': f'Some folds finished without reporting metrics ({len(last_step_per_fold)}/{self.num_folds} folds reported)',
                                'best_score': FAILED_RUN_PENALTY
                            }
                            break
                        else:
                            continue

                    # 2. Determine the "high-water mark": the highest step completed by the SLOWEST fold
                    high_water_mark = min(last_step_per_fold.values())
                    
                    # 3. Forward-fill to get the last-reported-value for each fold at each step
                    aligned_df = combined_df.ffill()

                    # 4. Trim the dataframe to only include steps up to the high-water mark
                    aligned_df = aligned_df[aligned_df.index <= high_water_mark]
                    
                    # 5. Drop any rows at the very beginning before all folds have a value
                    aligned_df.dropna(inplace=True)

                    new_steps_logged = False
                    if not aligned_df.empty:
                        # Calculate mean and std across folds for each step
                        mean_scores = aligned_df.mean(axis=1)
                        std_scores = aligned_df.std(axis=1)

                        # Log any new steps that have been aggregated
                        for step, avg_score in mean_scores.items():
                            if step not in monitored_steps:
                                if avg_score > best_avg_score:
                                    best_avg_score = avg_score
                                std_score = std_scores.get(step, 0.0)
                                # Log aggregated metrics against the custom training step
                                self.aggregator_run.log({
                                    "live_avg_score": avg_score,
                                    "live_std_score": std_score,
                                    "best_avg_score": best_avg_score,
                                    self.step_metric: int(step) # Use the custom step metric here
                                }, commit=True)
                                
                                monitored_steps.add(step)
                                new_steps_logged = True
                    
                                # Early Stopping Check
                                if self.es_enabled:
                                    if self._check_aggregator_early_stopping(avg_score):
                                        early_stop_triggered = True
                                        break  # Exit for-loop over new steps
                        

                    if new_steps_logged:
                        last_log_time = time.time()
                    elif self._check_for_stalled_runs(last_log_time):
                        logger.error("Stalled run detected. Terminating trial.")
                        stalled_run_detected = True
                        termination_status = {
                            'status': 'failed',
                            'reason': 'Stalled run detected (no new steps logged for extended period)',
                            'best_score': best_avg_score
                        }
                        break 

                    if all_folds_finished:
                        logger.info("All fold processes have terminated. Finalizing aggregation.")
                        termination_status = {
                            'status': 'completed',
                            'reason': 'All folds completed successfully',
                            'best_score': best_avg_score
                        }
                        break
                        
            except KeyboardInterrupt:
                logger.warning("KeyboardInterrupt received. Terminating trial gracefully.")
                termination_status = {
                    'status': 'interrupted',
                    'reason': 'Execution interrupted by user (KeyboardInterrupt)',
                    'best_score': best_avg_score
                }
            except SystemExit:
                logger.warning("SystemExit received. Likely terminated by Wandb hyperband.")
                termination_status = {
                    'status': 'hyperband_terminated',
                    'reason': 'Trial terminated by Wandb Hyperband algorithm',
                    'best_score': best_avg_score
                }
            
            # --- Final Summary ---
            if not monitored_steps and termination_status['status'] not in ['interrupted', 'hyperband_terminated']:
                logger.error("No steps were aggregated. Logging failure for the trial.")
                self.aggregator_run.log({"best_avg_score": FAILED_RUN_PENALTY})
                termination_status = {
                    'status': 'failed',
                    'reason': 'No steps were successfully aggregated',
                    'best_score': FAILED_RUN_PENALTY
                }
            else:
                # After the loop, aligned_df holds the last valid state
                if not early_stop_triggered and not stalled_run_detected and monitored_steps:
                    logger.info("--- CV Complete ---")
                    # The best_avg_score is already logged live, no need to log a final one.
                elif not monitored_steps:
                    logger.error("No steps were ever fully aligned. Logging failure.")
                    self.aggregator_run.log({"best_avg_score": FAILED_RUN_PENALTY})
                    if termination_status['status'] not in ['interrupted', 'hyperband_terminated']:
                        termination_status = {
                            'status': 'failed',
                            'reason': 'No steps were successfully aligned across folds',
                            'best_score': FAILED_RUN_PENALTY
                        }
        except Exception as e:
            logger.error(f"Hyperband execution failed with unexpected exception: {e}", exc_info=True)
            termination_status = {
                'status': 'failed',
                'reason': f'Unexpected exception during execution: {str(e)}',
                'best_score': best_avg_score if 'best_avg_score' in locals() else FAILED_RUN_PENALTY
            }
        finally:
            self._cleanup_processes()
            
        return termination_status