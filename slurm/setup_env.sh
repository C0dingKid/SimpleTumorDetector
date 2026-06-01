#!/usr/bin/env bash
# One-time HPC3 environment setup. Run from a login node.
#   bash slurm/setup_env.sh
#
# After this, every Slurm job activates the conda env via slurm/train.sbatch.

set -euo pipefail

ENV_NAME="${ENV_NAME:-tumor-yolo}"
PY_VERSION="${PY_VERSION:-3.11}"

module purge
module load anaconda/2024.06
module load cuda/12.2.0

if conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
    echo "Conda env '${ENV_NAME}' already exists; updating instead."
    conda activate "${ENV_NAME}"
else
    echo "Creating conda env '${ENV_NAME}' (python ${PY_VERSION})"
    conda create -y -n "${ENV_NAME}" "python=${PY_VERSION}"
    # shellcheck disable=SC1091
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "${ENV_NAME}"
fi

pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt

python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
python -c "from ultralytics import YOLO; print('ultralytics OK')"

echo
echo "Done. Activate later with:"
echo "  module load anaconda/2024.06 cuda/12.2.0 && conda activate ${ENV_NAME}"
