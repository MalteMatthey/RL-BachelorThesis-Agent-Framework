#!/bin/bash

# --- CONFIGURATION ---
# The total number of agent processes you want to run PER GPU.
AGENTS_PER_GPU=12

# The Sweep ID from your wandb project.
# Example: your_username/your_project/abcdef12
SWEEP_ID="YOUR_USERNAME/YOUR_PROJECT/YOUR_SWEEP_ID"

# ******************************************************************************
# Get this from your authorize page: https://wandb.ai/authorize
# ******************************************************************************
export WANDB_API_KEY="YOUR_API_KEY_HERE"

# IMPORTANT: SETTINGS TO PREVENT THREAD OVER-SUBSCRIPTION
# These are crucial for running many agents in parallel without performance loss.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

# The list of GPU IDs you want to use.
GPUS=(0)
# --- END CONFIGURATION ---

# --- VALIDATION CHECKS ---
if [[ "$SWEEP_ID" == "YOUR_USERNAME/YOUR_PROJECT/YOUR_SWEEP_ID" ]]; then
    echo "ERROR: Please set your SWEEP_ID in the script."
    exit 1
fi
if [[ "$WANDB_API_KEY" == "YOUR_API_KEY_HERE" ]]; then
    echo "ERROR: Please set your WANDB_API_KEY in the script."
    exit 1
fi

echo "Starting a total of $((${#GPUS[@]} * AGENTS_PER_GPU)) agents..."

source ~/my-rl-env/bin/activate

# Loop over each GPU ID
for gpu_id in "${GPUS[@]}"; do
    echo "--- Preparing to launch agents for GPU ${gpu_id} ---"
    
    # For each GPU, launch the specified number of agent processes in the background
    for (( i=1; i<=$AGENTS_PER_GPU; i++ )); do
        
        # The WANDB_API_KEY is already exported, so it will be inherited.
        # We only need to set the CUDA_VISIBLE_DEVICES for this command.
        echo "Launching agent ${i} on GPU ${gpu_id}..."
        CUDA_VISIBLE_DEVICES=${gpu_id} python -m wandb agent ${SWEEP_ID} &
        
    done
done

echo "All agents have been launched in the background."
echo "To stop all agents, you can use 'killall wandb-agent'."