# Local MLE-Bench Setup Guide

## Azure OpenAI Integration

The system is now configured to use Azure OpenAI via HMS's Azure AI L4 Platform.

### Configuration Details

- **Endpoint**: https://azure-ai.hms.edu
- **API Key**: 59352b8b5029493a861f26c74ef46cfe (rotates every 90 days)
- **Deployment**: gpt-4o-1120 (GPT-4o 2024-11-20)
- **API Version**: 2024-12-01-preview

### Files Modified

1. `/home/rok687/.conda/envs/mle/lib/python3.11/site-packages/aide/backend/backend_openai.py` - Added Azure OpenAI support
2. `agents/aide/config.yaml` - Set deployment name and credentials
3. `agents/aide/start_local.sh` - Export Azure environment variables
4. Fixed `httpx` compatibility: downgraded to 0.27.2

## Running the Agent

### Basic Usage

```bash
# Run for a specific competition
./run_agent_local.sh aerial-cactus-identification
```

### Speed Up Reruns

To reuse an existing workspace (avoids re-copying/linking data):

```bash
# Set environment variable before running
export REUSE_RUN_DIR=1
./run_agent_local.sh aerial-cactus-identification
```

Or for SLURM:

```bash
REUSE_RUN_DIR=1 sbatch run_agent_slurm.sh aerial-cactus-identification
```

This will find and reuse the most recent run directory for the competition, significantly speeding up setup.

### SLURM Submission

```bash
# Submit job to SLURM
sbatch run_agent_slurm.sh aerial-cactus-identification

# Check job status
squeue -u $USER

# View logs
tail -f logs/aide_agent.*.out
tail -f logs/aide_agent.*.err
```

## Troubleshooting

### API Key Rotation

The API key rotates every 90 days. When this happens, update:
1. `agents/aide/config.yaml` - AZURE_OPENAI_API_KEY
2. `agents/aide/start_local.sh` - AZURE_OPENAI_API_KEY

### Check Available Models

```python
from openai import AzureOpenAI

client = AzureOpenAI(
    api_key='59352b8b5029493a861f26c74ef46cfe',
    api_version='2024-12-01-preview',
    azure_endpoint='https://azure-ai.hms.edu'
)

models = client.models.list()
for model in models:
    print(model.id)
```

## Environment Setup

The setup requires these modules (already in scripts):
```bash
module load gcc/14.2.0
module load cuda/12.8
module load conda/miniforge3
conda activate mle
```

## Package Versions

- `openai==1.48.0`
- `httpx==0.27.2` (downgraded from 0.28.1 for compatibility)

