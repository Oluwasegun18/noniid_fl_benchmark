#!/bin/bash -l
#SBATCH --job-name=shakespeare_optuna
#SBATCH --output=logs/shakespeare_optuna_%A_%a.out
#SBATCH --error=logs/shakespeare_optuna_%A_%a.err
#SBATCH --array=6-7%2
#SBATCH --time=168:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --partition=ps
#SBATCH --exclude=antenna[1-3],xailab,cowansville,speed-19
#SBATCH --gres=gpu:1

set -euo pipefail

module purge
module load python/3.12.0/default
module load cuda/12.8/default

# Avoid cluster cuDNN 9.8 overriding PyTorch's bundled cuDNN 9.20
unset CUDNN_PATH
unset CUDNN_ROOT
unset LD_LIBRARY_PATH

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR}}"
cd "$PROJECT_DIR"

mkdir -p logs

echo "========================================"
echo "SHAKESPEARE controlled search"
echo "========================================"

echo "Node: $(hostname)"
echo "Job ID: ${SLURM_JOB_ID}"
echo "Array task: ${SLURM_ARRAY_TASK_ID}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-unset}"

echo "========================================"
echo "Python environment"
echo "========================================"

which python
python -V
python -m pip --version

echo "========================================"
echo "NVIDIA"
echo "========================================"

nvidia-smi || true

echo "========================================"
echo "Python dependencies / CUDA / cuDNN test"
echo "========================================"

python - <<'PY'
import sys
import optuna
import torch
import torchvision
import psutil
import yaml
import numpy
import pandas
import sklearn
import scipy

print("Python executable:", sys.executable)
print("Optuna:", optuna.__version__)
print("Torch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("psutil:", psutil.__version__)
print("NumPy:", numpy.__version__)
print("Pandas:", pandas.__version__)
print("scikit-learn:", sklearn.__version__)
print("SciPy:", scipy.__version__)

print("Torch CUDA build:", torch.version.cuda)
print("cuDNN version:", torch.backends.cudnn.version())
print("CUDA available:", torch.cuda.is_available())

if not torch.cuda.is_available():
    raise RuntimeError(
        "CUDA GPU is not available in this SLURM job."
    )

print("GPU count:", torch.cuda.device_count())
print("GPU:", torch.cuda.get_device_name(0))
print("Capability:", torch.cuda.get_device_capability(0))

# Basic CUDA test
x = torch.tensor([1.0], device="cuda")
y = x * 2
torch.cuda.synchronize()
print("Basic CUDA execution test:", y.item())

# cuDNN / LSTM test -- important for Shakespeare
x_seq = torch.randn(2, 10, 32, device="cuda")

lstm = torch.nn.LSTM(
    input_size=32,
    hidden_size=64,
    batch_first=True,
).cuda()

y_seq, _ = lstm(x_seq)
torch.cuda.synchronize()

print("LSTM/cuDNN execution test PASSED")
print("LSTM output shape:", y_seq.shape)
print("Environment check PASSED")
PY

echo "========================================"
echo "Resolving experiment case"
echo "========================================"

read -r DATASET CASE ALGORITHM < <(
    python run_case_index.py \
        --dataset shakespeare \
        --index "${SLURM_ARRAY_TASK_ID}"
)

echo "Dataset   : ${DATASET}"
echo "Case      : ${CASE}"
echo "Algorithm : ${ALGORITHM}"
echo "Partition : Natural Shakespeare client partition"

echo "========================================"
echo "Starting Optuna search"
echo "========================================"

python run_optuna_dirichlet_search.py \
    --dataset "$DATASET" \
    --case "$CASE" \
    --algorithm "$ALGORITHM" \
    --search-config configs/controlled_search_grid.yaml