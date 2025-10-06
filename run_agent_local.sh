#!/bin/bash

# Local runner script for MLE-bench that bypasses Docker
# Usage: ./run_agent_local.sh <competition_id> [agent_args...]

set -e

# Load required modules for server environment
echo "Loading required modules..."
module load gcc/14.2.0
module load cuda/12.8
module load conda/miniforge3
echo "Modules loaded successfully"

if [ $# -lt 1 ]; then
    echo "Usage: $0 <competition_id> [agent_args...]"
    echo "Example: $0 aerial-cactus-identification"
    echo "Available competitions:"
    ls -1 /home/rok687/rajpurkarlab/datasets/mle-bench/data/mle-bench/data/ 2>/dev/null || echo "No competitions found in data directory"
    exit 1
fi

COMPETITION_ID="$1"
shift # Remove competition_id from arguments, pass rest to agent

# Configuration
DATA_PATH="/home/rok687/rajpurkarlab/datasets/mle-bench/data/mle-bench/data"
COMPETITION_DATA_PATH="${DATA_PATH}/${COMPETITION_ID}"
AGENT_DIR="$(pwd)/agents/aide"
TIME_LIMIT_SECS="${TIME_LIMIT_SECS:-86400}"
LOGS_DIR="./logs"
CODE_DIR="./code"
SUBMISSION_DIR="./submission"

# Preprocessed data directory - persists across runs
PREPROCESSED_DATA_DIR="$(pwd)/preprocessed_data"
COMPETITION_PREPROCESSED_PATH="${PREPROCESSED_DATA_DIR}/${COMPETITION_ID}"

# Check if competition data exists
if [ ! -d "$COMPETITION_DATA_PATH" ]; then
    echo "Error: Competition data not found at $COMPETITION_DATA_PATH"
    echo "Available competitions:"
    ls -1 "$DATA_PATH" 2>/dev/null || echo "No competitions found"
    exit 1
fi

# Check if grading server is running on the expected port
GRADING_PORT="${FLASK_PORT:-5001}"
if ! curl -s http://localhost:$GRADING_PORT/health > /dev/null 2>&1; then
    # Fallback: try port 5000 if FLASK_PORT is not set
    if ! curl -s http://localhost:5000/health > /dev/null 2>&1; then
        echo "Error: Grading server is not running on port $GRADING_PORT or 5000"
        echo "Please start the grading server first: ./start_grading_server.sh"
        exit 1
    fi
    GRADING_PORT=5000
fi
echo "Using grading server on port $GRADING_PORT"

# Preprocess dataset if needed
# Set KEEP_PREPROCESSED=1 to keep preprocessed data across runs
if [ "${KEEP_PREPROCESSED:-1}" = "1" ]; then
    if [ ! -d "$COMPETITION_PREPROCESSED_PATH" ]; then
        echo "Preprocessing dataset (extracting archives, cleaning up)..."
        mkdir -p "$COMPETITION_PREPROCESSED_PATH"

        # Copy data to preprocessed directory
        cp -r "$COMPETITION_DATA_PATH"/* "$COMPETITION_PREPROCESSED_PATH/"

        # Extract any zip files
        python3 << EOF
import sys
import logging
from pathlib import Path
sys.path.insert(0, "${AGENT_DIR}")
from aide.utils import preproc_data

logging.basicConfig(level=logging.INFO)
preproc_data(Path("${COMPETITION_PREPROCESSED_PATH}"))
EOF
        echo "Dataset preprocessing complete: $COMPETITION_PREPROCESSED_PATH"
    else
        echo "Using existing preprocessed data: $COMPETITION_PREPROCESSED_PATH"
    fi
    # Use preprocessed data path - point to 'prepared' subdirectory to avoid confusion
    # The agent should only see the prepared train/test split, not the original Kaggle data
    if [ -d "$COMPETITION_PREPROCESSED_PATH/prepared" ]; then
        COMPETITION_DATA_PATH="$COMPETITION_PREPROCESSED_PATH/prepared"
        echo "Using prepared data directory: $COMPETITION_DATA_PATH"
    else
        COMPETITION_DATA_PATH="$COMPETITION_PREPROCESSED_PATH"
        echo "Warning: No 'prepared' subdirectory found, using full preprocessed path"
    fi
else
    echo "Preprocessed data persistence disabled (KEEP_PREPROCESSED=0)"
fi

echo "Running MLE-bench locally..."
echo "Competition: $COMPETITION_ID"
echo "Data path: $COMPETITION_DATA_PATH"
echo "Agent directory: $AGENT_DIR"
echo "Time limit: $TIME_LIMIT_SECS seconds"
echo ""

# Check if this competition has already been processed
# Set SKIP_IF_PROCESSED=1 to skip if the competition has already been processed
if [ "${SKIP_IF_PROCESSED:-0}" = "1" ]; then
    # Look for any existing successful run for this competition
    EXISTING_RUN=$(find ./runs -maxdepth 1 -type d -name "*_${COMPETITION_ID}" -exec test -f {}/submission/submission.csv \; -print | head -1)
    if [ -n "$EXISTING_RUN" ]; then
        echo "Competition $COMPETITION_ID has already been processed"
        echo "Existing run: $EXISTING_RUN"
        echo "Submission found at: $EXISTING_RUN/submission/submission.csv"
        echo "Skipping... (unset SKIP_IF_PROCESSED to force rerun)"
        exit 0
    fi
fi

# Create run directory with timestamp
RUN_DIR="./runs/$(date +%Y%m%d_%H%M%S)_${COMPETITION_ID}"
mkdir -p "$RUN_DIR"

# Set environment variables for the agent
export DATA_PATH="$COMPETITION_DATA_PATH"
export AGENT_DIR="$AGENT_DIR"
export TIME_LIMIT_SECS="$TIME_LIMIT_SECS"
export LOGS_DIR="$RUN_DIR/logs"
export CODE_DIR="$RUN_DIR/code"
export SUBMISSION_DIR="$RUN_DIR/submission"

# Create directories
mkdir -p "$LOGS_DIR"
mkdir -p "$CODE_DIR"
mkdir -p "$SUBMISSION_DIR"

echo "Run directory: $RUN_DIR"
echo "Starting agent..."

# Pass workspace name to the agent
export WORKSPACE_NAME="$COMPETITION_ID"

# Change to agent directory and run the local start script
cd "$AGENT_DIR"
bash start_local.sh "$@"

# Check if submission was created
if [ -f "$SUBMISSION_DIR/submission.csv" ]; then
    echo ""
    echo "Submission created successfully!"
    echo "Location: $SUBMISSION_DIR/submission.csv"
    
    # Validate submission using the same port we checked earlier
    echo "Validating submission..."
    curl -X POST -F "file=@$SUBMISSION_DIR/submission.csv" -F "competition_id=$COMPETITION_ID" http://localhost:$GRADING_PORT/validate
else
    echo ""
    echo "Warning: No submission.csv found in $SUBMISSION_DIR"
fi

echo ""
echo "Run completed. Results saved in: $RUN_DIR"

