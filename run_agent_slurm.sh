#!/bin/bash
#
# Usage:
#   sbatch run_agent_slurm.sh aerial-cactus-identification
#   SKIP_IF_PROCESSED=1 sbatch run_agent_slurm.sh aerial-cactus-identification
#   KEEP_PREPROCESSED=0 sbatch run_agent_slurm.sh aerial-cactus-identification
#
# Environment variables:
#   SKIP_IF_PROCESSED=1  - Skip competitions that already have submissions
#   KEEP_PREPROCESSED=1  - Keep preprocessed data across runs (default: enabled)

#SBATCH -p gpu_quad
#SBATCH -c 4
#SBATCH -t 24:00:00
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --job-name="aide_agent"
#SBATCH -o ./logs/aide_agent.%j.out # STDOUT
#SBATCH -e ./logs/aide_agent.%j.err # STDERR

# Load required modules
module load gcc/14.2.0
module load cuda/12.8
module load conda/miniforge3

# Activate the mle conda environment
conda activate mle

# Set working directory
cd /home/rok687/rajpurkarlab/home/rok687/mle-bench

# Create logs directory if it doesn't exist
mkdir -p ./logs

# Get competition ID from command line argument
COMPETITION_ID="${1:-aerial-cactus-identification}"

# Set SKIP_IF_PROCESSED=1 to skip competitions that have already been processed
export SKIP_IF_PROCESSED="${SKIP_IF_PROCESSED:-0}"

# Set KEEP_PREPROCESSED=1 to keep preprocessed data across runs (default: enabled)
export KEEP_PREPROCESSED="${KEEP_PREPROCESSED:-1}"

echo "Starting AIDE agent for competition: $COMPETITION_ID"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "GPU: $CUDA_VISIBLE_DEVICES"
echo "Time limit: 24 hours"
echo "Skip if processed: $SKIP_IF_PROCESSED"
echo "Keep preprocessed data: $KEEP_PREPROCESSED"
echo "Started at: $(date)"

# Set time limit to 24 hours (86400 seconds)
export TIME_LIMIT_SECS=86400

# Use SLURM_JOB_ID to create unique port for this job (5000 + last 3 digits of job ID)
GRADING_PORT=$((5000 + (SLURM_JOB_ID % 1000)))

# Start grading server in background with unique log file
# Pass FLASK_PORT as environment variable to the wrapper script
echo "Starting grading server on port $GRADING_PORT..."
nohup env FLASK_PORT=$GRADING_PORT ./start_grading_server_wrapper.sh > ./logs/grading_server.$SLURM_JOB_ID.log 2>&1 &
SERVER_PID=$!
export FLASK_PORT=$GRADING_PORT

# Wait for server to be ready
echo "Waiting for grading server to be ready..."
for i in {1..30}; do
    if curl -s http://localhost:$GRADING_PORT/health > /dev/null 2>&1; then
        echo "Grading server is ready on port $GRADING_PORT!"
        break
    fi
    echo "Waiting for server... ($i/30)"
    sleep 1
done

# Run the agent
./run_agent_local.sh "$COMPETITION_ID"

# Clean up: stop the grading server
echo "Stopping grading server..."
kill $SERVER_PID 2>/dev/null || true

echo "Job completed at: $(date)"
