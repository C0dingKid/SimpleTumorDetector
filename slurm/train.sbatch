#!/usr/bin/env bash
#SBATCH --job-name=tumor-yolo
#SBATCH --partition=free-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --signal=B:USR1@60
#SBATCH --requeue

# Lung tumor YOLO training on HPC3.
#
# Submit:    sbatch slurm/train.sbatch
# Resume:    sbatch slurm/train.sbatch resume
#
# free-gpu is preemptible: --signal + --requeue let Slurm re-queue this job
# if it gets killed, and Ultralytics resumes from runs/.../weights/last.pt.

set -euo pipefail
mkdir -p logs

ENV_NAME="${ENV_NAME:-tumor-yolo}"
RUN_NAME="${RUN_NAME:-lung-tumor}"
DATA_YAML="${DATA_YAML:-data/Lung-Cancer-1/data.yaml}"
MODEL="${MODEL:-yolo11n.pt}"
EPOCHS="${EPOCHS:-100}"
BATCH="${BATCH:-16}"
IMGSZ="${IMGSZ:-640}"

module purge
module load anaconda/2024.06
module load cuda/12.2.0

CR="conda run -n ${ENV_NAME} --no-capture-output"

nvidia-smi || true

echo "--- env check ---"
${CR} python -c "import sys, torch, ultralytics; print('py', sys.version.split()[0], '| torch', torch.__version__, '| cuda', torch.cuda.is_available(), '| ultralytics', ultralytics.__version__)"
echo "-----------------"

LAST_CKPT="runs/detect/${RUN_NAME}/weights/last.pt"
if [[ "${1:-}" == "resume" || -f "${LAST_CKPT}" ]]; then
    echo "Resuming from ${LAST_CKPT}"
    ${CR} python train.py --resume "${LAST_CKPT}"
else
    ${CR} python train.py \
        --data "${DATA_YAML}" \
        --model "${MODEL}" \
        --epochs "${EPOCHS}" \
        --batch "${BATCH}" \
        --imgsz "${IMGSZ}" \
        --name "${RUN_NAME}"
fi
