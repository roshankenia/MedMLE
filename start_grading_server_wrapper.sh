#!/bin/bash

# Wrapper script to start grading server with proper environment
module load gcc/14.2.0
module load cuda/12.8
module load conda/miniforge3

eval "$(conda shell.bash hook)"
conda activate mleb

# Set environment variables
export DATA_PATH="/home/rok687/rajpurkarlab/datasets/mle-bench/data/mle-bench/data"
export PRIVATE_DATA_DIR="$DATA_PATH"
export LOGS_DIR="./logs"
export SUBMISSION_DIR="./submission"
export CODE_DIR="./code"

# Use FLASK_PORT from environment if set, otherwise default to 5001
export FLASK_PORT="${FLASK_PORT:-5001}"
echo "Starting grading server on port $FLASK_PORT"
python environment/grading_server.py
