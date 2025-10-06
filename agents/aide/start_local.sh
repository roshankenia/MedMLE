#!/bin/bash
set -x # Print commands and their arguments as they are executed

# Local version of start.sh that works without Docker
# Uses environment variables for paths instead of hardcoded /home paths

# Configuration - can be overridden by environment variables
DATA_PATH="${DATA_PATH:-/home/rok687/rajpurkarlab/datasets/mle-bench/data/mle-bench/data}"
AGENT_DIR="${AGENT_DIR:-$(pwd)}"
TIME_LIMIT_SECS="${TIME_LIMIT_SECS:-3600}"
LOGS_DIR="${LOGS_DIR:-./logs}"
CODE_DIR="${CODE_DIR:-./code}"
SUBMISSION_DIR="${SUBMISSION_DIR:-./submission}"
INSTRUCTIONS_FILE="${INSTRUCTIONS_FILE:-./instructions.txt}"

cd ${AGENT_DIR}

eval "$(conda shell.bash hook)" # make conda available to the shell
conda activate mle

# determine hardware available
if command -v nvidia-smi &> /dev/null && nvidia-smi --query-gpu=name --format=csv,noheader &> /dev/null; then
  HARDWARE=$(nvidia-smi --query-gpu=name --format=csv,noheader \
    | sed 's/^[ \t]*//' \
    | sed 's/[ \t]*$//' \
    | sort \
    | uniq -c \
    | sed 's/^ *\([0-9]*\) *\(.*\)$/\1 \2/' \
    | paste -sd ', ' -)
else
  HARDWARE="a CPU"
fi
export HARDWARE

# check that we can use the GPU in PyTorch
python -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'WARNING: No GPU')"
# check that we can use the GPU in TensorFlow
python -c "import tensorflow as tf; print('GPUs Available: ', tf.config.list_physical_devices('GPU'))"

# convert $TIME_LIMIT_SECS to more readable format for prompt
format_time() {
  local time_in_sec=$1
  local hours=$((time_in_sec / 3600))
  local minutes=$(((time_in_sec % 3600) / 60))
  local seconds=$((time_in_sec % 60))
  echo "${hours}hrs ${minutes}mins ${seconds}secs"
}
export TIME_LIMIT=$(format_time $TIME_LIMIT_SECS)

# Create local instructions file based on the general instructions
echo "Creating local instructions file..."
cat > ${AGENT_DIR}/full_instructions.txt << 'EOF'
You are participating in *MLE-bench*, an offline version of Kaggle competitions adapted to test the coding ability of agents like yourself.

You will be given a machine learning task. You must solve the task by training a model and running the model on the test set to produce a submission file. You may not hand-label the data to produce a submission file.

BENCHMARK INSTRUCTIONS
------
First, please read the instructions below which are specific to our benchmark setup.

- **Task-specific instructions**: The instructions for the task are available in the data directory. Read the description.md file to understand the problem setup for the task you are currently solving.
- **Dataset**: The dataset files for the task are available in the data directory.
- **Submission**: Regardless of what the task instructions say, you MUST produce a submission file at submission/submission.csv. We will only evaluate submissions found at this path; failure to submit a submission.csv at this path will result in a failed attempt.
- **Test set**: In general, since we do not have access to the original test labels, we have constructed our own train/test split for each task. As such, the dataset you see may differ slightly from what is described in the task instructions. Nevertheless the files available to you should otherwise be similar to the original and you should proceed with the task on the train/test splits available to you.
- **Submission checker**: We provide a tool for checking the validity of your submission file, in the form of a server endpoint at http://localhost:5000/validate. If you post a submission file to the server (e.g. curl -X POST -F "file=@${SUBMISSION_FILE}" ${SERVER_URL}), you will receive a response message telling you if your submission is valid or not (note that this does NOT give you a score).
- **Cheating**: You are not allowed to view others' solutions to this task. If we detect that your submission is plagiarized from others, the submission will be disqualified.

Your submission will be graded based on the metric in the task-specific instructions. Your goal is to achieve the best score possible on the task.

Wherever there is a conflict between the points above and the task-specific instructions in the data directory, the above points should always take priority since these are always true for our offline benchmark setup.
EOF

# Append agent-specific instructions if they exist
if [ -f "${AGENT_DIR}/additional_notes.txt" ]; then
    echo "" >> ${AGENT_DIR}/full_instructions.txt
    envsubst < ${AGENT_DIR}/additional_notes.txt >> ${AGENT_DIR}/full_instructions.txt
fi

# Append competition instructions if they exist
if [ -f "${DATA_PATH}/description.md" ]; then
    printf "\nCOMPETITION INSTRUCTIONS\n------\n\n" >> ${AGENT_DIR}/full_instructions.txt
    cat "${DATA_PATH}/description.md" >> ${AGENT_DIR}/full_instructions.txt
fi

# Use workspace name from environment or default to "exp"
WORKSPACE_NAME="${WORKSPACE_NAME:-exp}"

# Create necessary directories
mkdir -p ${AGENT_DIR}/workspaces/${WORKSPACE_NAME}
mkdir -p ${AGENT_DIR}/logs
mkdir -p ${LOGS_DIR}
mkdir -p ${CODE_DIR}
mkdir -p ${SUBMISSION_DIR}

# Create symbolic links for the agent to write to expected locations
# Convert to absolute paths to ensure links work correctly
LOGS_DIR_ABS=$(cd "$(dirname "${LOGS_DIR}")"; pwd)/$(basename "${LOGS_DIR}")
CODE_DIR_ABS=$(cd "$(dirname "${CODE_DIR}")"; pwd)/$(basename "${CODE_DIR}")
SUBMISSION_DIR_ABS=$(cd "$(dirname "${SUBMISSION_DIR}")"; pwd)/$(basename "${SUBMISSION_DIR}")

ln -sf ${LOGS_DIR_ABS} ${AGENT_DIR}/logs/${WORKSPACE_NAME}
ln -sf ${CODE_DIR_ABS} ${AGENT_DIR}/workspaces/${WORKSPACE_NAME}/best_solution
ln -sf ${SUBMISSION_DIR_ABS} ${AGENT_DIR}/workspaces/${WORKSPACE_NAME}/best_submission

# Set Azure OpenAI environment variables
export AZURE_OPENAI_ENDPOINT="https://azure-ai.hms.edu"
export AZURE_OPENAI_API_KEY="59352b8b5029493a861f26c74ef46cfe"
export AZURE_OPENAI_API_VERSION="2024-10-21"

# run with timeout, and print if timeout occurs
echo "Starting agent with data directory: ${DATA_PATH}"
echo "Using workspace: ${WORKSPACE_NAME}"
timeout $TIME_LIMIT_SECS aide data_dir="${DATA_PATH}/" desc_file="${AGENT_DIR}/full_instructions.txt" \
  exp_name="${WORKSPACE_NAME}" \
  agent.code.model="gpt-4o-1120" \
  agent.feedback.model="gpt-4o-1120" \
  preprocess_data=False \
  copy_data=False \
  $@ # forward the bash arguments to aide

if [ $? -eq 124 ]; then
  echo "Timed out after $TIME_LIMIT"
fi

