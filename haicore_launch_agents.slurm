#!/bin/bash

#SBATCH --job-name=wandb_sweep_agents # Name for your job
#SBATCH --partition=normal            # The partition (queue) to submit to
#SBATCH --nodes=1                     # Request 1 node
#SBATCH --ntasks=1                    # Run a single task
#SBATCH --gres=gpu:full:2             # Request 2 full GPUs. Change the '2' to the number of GPUs you need.
#SBATCH --cpus-per-task=76            # Request CPUs. The 'normal' queue has 38 CPUs per GPU. 2 GPUs * 38 CPUs/GPU = 76 CPUs.
#SBATCH --mem-per-gpu=125400          # Memory per GPU in MB. Default for 'normal' queue.
#SBATCH --time=72:00:00               # Maximum job run time (HH:MM:SS). Max for 'normal' is 3 days.
#SBATCH --output=wandb_agent_%j.out   # Standard output and error log, %j expands to job ID

# --- USER CONFIGURATION ---
# The Sweep ID from your wandb project.
# Example: your_username/your_project/abcdef12
SWEEP_ID="YOUR_USERNAME/YOUR_PROJECT/YOUR_SWEEP_ID"

# Get this from your authorize page: https://wandb.ai/authorize
# It's recommended to load this from a secure file or environment variable on the cluster
# rather than hardcoding it in the script.
export WANDB_API_KEY="YOUR_API_KEY_HERE"

# The number of agent processes you want to run PER GPU.
AGENTS_PER_GPU=12
# --- END CONFIGURATION ---


# --- ENVIRONMENT SETUP ---
echo "Setting up the environment..."

# IMPORTANT: SETTINGS TO PREVENT THREAD OVER-SUBSCRIPTION
# These are crucial for running many agents in parallel without performance loss.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

# IMPORTANT: The Python environment on compute nodes is separate from the login nodes.
# You need to set up your environment here.
# For example, if you are using a virtual environment (venv):
# 1. Create it on the login node: python -m venv /path/to/your/venv
# 2. Activate it: source /path/to/your/venv/bin/activate
# 3. Install packages: pip install -r requirements.txt
# Then, in this script, you must activate it again:
#
# source /path/to/your/venv/bin/activate
#
# If you use Conda, you would do something similar:
#
# source activate your_conda_environment_name

# Add the command to activate your environment below:
# e.g., source /path/to/your/venv/bin/activate

source ~/my-rl-env/bin/activate



# --- VALIDATION CHECKS ---
if [[ "$SWEEP_ID" == "YOUR_USERNAME/YOUR_PROJECT/YOUR_SWEEP_ID" ]]; then
    echo "ERROR: Please set your SWEEP_ID in the script."
    exit 1
fi
if [[ "$WANDB_API_KEY" == "YOUR_API_KEY_HERE" ]]; then
    echo "ERROR: Please set your WANDB_API_KEY in the script."
    exit 1
fi


# --- AGENT LAUNCHING ---
# Slurm provides the allocated GPU IDs in the CUDA_VISIBLE_DEVICES variable.
# We will parse this variable to launch agents on the correct GPUs.

if [ -z "$CUDA_VISIBLE_DEVICES" ]; then
    echo "ERROR: Slurm did not provide CUDA_VISIBLE_DEVICES. Cannot launch GPU agents."
    exit 1
fi

# Split the comma-separated list of GPU IDs into an array
IFS=',' read -r -a GPUS <<< "$CUDA_VISIBLE_DEVICES"

echo "Slurm allocated GPUs: ${GPUS[@]}"
echo "Starting a total of $((${#GPUS[@]} * AGENTS_PER_GPU)) agents..."

# Loop over each allocated GPU ID
for gpu_id in "${GPUS[@]}"; do
    echo "--- Preparing to launch agents for GPU ${gpu_id} ---"
    
    # For each GPU, launch the specified number of agent processes in the background
    for (( i=1; i<=$AGENTS_PER_GPU; i++ )); do
        
        # The WANDB_API_KEY is already exported.
        # We set CUDA_VISIBLE_DEVICES for this specific agent process
        # to ensure it only sees one GPU.
        echo "Launching agent ${i} on GPU ${gpu_id}..."
        CUDA_VISIBLE_DEVICES=${gpu_id} wandb agent ${SWEEP_ID} &
        
    done
done

echo "All agents have been launched in the background."
echo "The job will wait for them to complete."

# The 'wait' command waits for all background jobs started in this script to finish.
# This is crucial for Slurm to know when your job is actually done.
wait

echo "All agent processes have finished."
