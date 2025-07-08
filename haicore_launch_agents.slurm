#!/bin/bash

#==============================================================================
# Slurm SBATCH Directives
#==============================================================================
#SBATCH --job-name=wandb-sweep          # A name for your job
#SBATCH --output=wandb-sweep-%j.out     # Standard output file
#SBATCH --error=wandb-sweep-%j.err      # Standard error file

# --- Resource Requests ---
# Based on the 'normal' partition documentation and your request.
#SBATCH --partition=normal              # Queue (partition) to submit to
#SBATCH --nodes=1                       # Request 1 node
#SBATCH --ntasks=1                      # Run a single task (your script) on the node
#SBATCH --cpus-per-task=76              # Request 76 CPU threads for that task
#SBATCH --mem=250G                      # Request 250GB of RAM (500000M would also work)
#SBATCH --gres=gpu:full:1               # Request one full GPU
#SBATCH --time=72:00:00                 # Maximum wall-clock time (HH:MM:SS). Max for normal is 3 days.

#==============================================================================
# User Configuration
#==============================================================================

# The total number of agent processes you want to run on the single requested GPU.
AGENTS_PER_GPU=12

# The Sweep ID from your wandb project.
# Example: your_username/your_project/abcdef12
SWEEP_ID="YOUR_USERNAME/YOUR_PROJECT/YOUR_SWEEP_ID"

# Get this from your authorize page: https://wandb.ai/authorize
# NOTE: It is good practice to export this in your .bashrc or load it from a
# secure module, but setting it here also works.
export WANDB_API_KEY="YOUR_API_KEY_HERE"

# The path to your python virtual environment's activate script.
# Update this path to match your environment.
VENV_PATH="~/my-rl-env/bin/activate"

pip install -r requirements.txt

#==============================================================================
# Job Execution
#==============================================================================

# --- Validation Checks ---
if [[ "$SWEEP_ID" == "YOUR_USERNAME/YOUR_PROJECT/YOUR_SWEEP_ID" ]]; then
    echo "ERROR: Please set your SWEEP_ID in the 'User Configuration' section of this script."
    exit 1
fi
if [[ "$WANDB_API_KEY" == "YOUR_API_KEY_HERE" ]]; then
    echo "ERROR: Please set your WANDB_API_KEY in the 'User Configuration' section of this script."
    exit 1
fi

# --- Environment Setup ---
echo "=========================================================="
echo "Starting Slurm Job: $SLURM_JOB_NAME"
echo "Job ID: $SLURM_JOB_ID"
echo "Running on nodes: $SLURM_JOB_NODELIST"
echo "Allocated CPUs: $SLURM_CPUS_PER_TASK"
echo "Allocated Memory: $SLURM_MEM_PER_NODE MB"
echo "Allocated GPU(s): $CUDA_VISIBLE_DEVICES"
echo "=========================================================="

# Activate your Python virtual environment
echo "Activating Python environment: ${VENV_PATH}"
source ${VENV_PATH}

# IMPORTANT: SETTINGS TO PREVENT THREAD OVER-SUBSCRIPTION
# These are crucial for running many agents in parallel without performance loss.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

# --- Launch WandB Agents ---
echo "Starting a total of ${AGENTS_PER_GPU} agents for sweep ${SWEEP_ID}..."

# Launch the specified number of agent processes in the background
# Slurm automatically sets CUDA_VISIBLE_DEVICES to the allocated GPU,
# so all background processes will inherit it and use the correct GPU.
for (( i=1; i<=$AGENTS_PER_GPU; i++ )); do
    echo "Launching agent ${i} on GPU controlled by CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
    python -m wandb agent ${SWEEP_ID} &
done

# --- Wait for all background agents to finish ---
# This is a CRITICAL step. Without 'wait', the script would finish
# immediately after launching the agents, and Slurm would kill the job,
# terminating all your background processes.
echo "All agents launched. The job will now wait for them to complete."
echo "To monitor agents, check your WandB project page."
echo "To stop the job early, use 'scancel $SLURM_JOB_ID'"
wait

echo "All background wandb agents have finished. Job complete."