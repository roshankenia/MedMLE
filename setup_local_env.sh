#!/bin/bash

# Setup script for running MLE-bench locally without Docker
# This script creates the necessary conda environments and installs dependencies

set -e

echo "Setting up local MLE-bench environment..."

# Check if conda is available
if ! command -v conda &> /dev/null; then
    echo "Error: conda is not installed or not in PATH"
    echo "Please install Miniconda or Anaconda first"
    exit 1
fi

# Create agent environment
echo "Creating 'agent' conda environment..."
conda create -n agent python=3.11 -y

# Install requirements in agent environment
echo "Installing requirements in agent environment..."
conda run -n agent pip install -r environment/requirements.txt

# Install heavy dependencies (TensorFlow and PyTorch)
echo "Installing TensorFlow and PyTorch..."
conda run -n agent pip install tensorflow[and-cuda]==2.17
conda run -n agent pip install torch==2.2.0 torchaudio==2.2.0 torchtext==0.17.0 torchvision==0.17.0

# Create mleb environment for grading server
echo "Creating 'mleb' conda environment..."
conda create -n mleb python=3.11 -y

# Install Flask and mlebench package
echo "Installing Flask and mlebench package..."
conda run -n mleb pip install flask
conda run -n mleb pip install -e .

echo "Environment setup complete!"
echo ""
echo "To activate the agent environment: conda activate agent"
echo "To activate the mleb environment: conda activate mleb"
echo ""
echo "Next steps:"
echo "1. Start the grading server: ./start_grading_server.sh"
echo "2. Run an agent: ./run_agent_local.sh <competition_id>"

