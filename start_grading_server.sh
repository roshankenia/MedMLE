#!/bin/bash

# Start the grading server locally without Docker
# This script starts the Flask grading server that agents use to validate submissions

set -e

# Configuration
DATA_PATH="/home/rok687/rajpurkarlab/datasets/mle-bench/data/mle-bench/data"
LOGS_DIR="./logs"
SUBMISSION_DIR="./submission"
CODE_DIR="./code"

# Create necessary directories
mkdir -p "$LOGS_DIR"
mkdir -p "$SUBMISSION_DIR"
mkdir -p "$CODE_DIR"

echo "Starting grading server..."
echo "Data path: $DATA_PATH"
echo "Logs directory: $LOGS_DIR"
echo "Submission directory: $SUBMISSION_DIR"
echo "Code directory: $CODE_DIR"
echo ""

# Set environment variables for the grading server
export PRIVATE_DATA_DIR="$DATA_PATH"
export DATA_PATH="$DATA_PATH"
export LOGS_DIR="$LOGS_DIR"
export SUBMISSION_DIR="$SUBMISSION_DIR"
export CODE_DIR="$CODE_DIR"

# Start the grading server
echo "Activating mleb environment and starting server..."
eval "$(conda shell.bash hook)"
conda activate mleb

# Start the grading server in the background
python environment/grading_server.py &
SERVER_PID=$!

echo "Grading server started with PID: $SERVER_PID"
echo "Server should be available at: http://localhost:5000"
echo ""
echo "To stop the server, run: kill $SERVER_PID"
echo "Or use Ctrl+C to stop this script"

# Wait for the server to be ready
echo "Waiting for server to be ready..."
for i in {1..30}; do
    if curl -s http://localhost:5000/health > /dev/null 2>&1; then
        echo "Server is ready!"
        break
    fi
    echo "Waiting... ($i/30)"
    sleep 1
done

# Keep the script running
wait $SERVER_PID

