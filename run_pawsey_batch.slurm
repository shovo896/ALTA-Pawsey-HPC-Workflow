#!/bin/bash --login

# Non-interactive Pawsey training job.
# Submit with:
#   sbatch --export=NOTEBOOK=alta_final1.ipynb run_pawsey_batch.slurm

#SBATCH --job-name=alta-batch
#SBATCH --account=pawsey1001-gpu
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --time=24:00:00
#SBATCH --output=/scratch/pawsey1001/ashovo/nas-empathy/logs/%x-%j.out
#SBATCH --error=/scratch/pawsey1001/ashovo/nas-empathy/logs/%x-%j.err
#SBATCH --export=NONE

set -euo pipefail

module load pytorch/2.7.1-rocm6.3.3

CONTAINER="${SINGULARITY_CONTAINER:?SINGULARITY_CONTAINER is not set}"
VENV=/software/projects/pawsey1001/ashovo/venvs/nas-empathy
PROJECT=/scratch/pawsey1001/ashovo/nas-empathy/code/ALTA
RESULTS=/software/projects/pawsey1001/ashovo/results/${SLURM_JOB_ID}
HF_HOME=/software/projects/pawsey1001/ashovo/.cache/huggingface
NOTEBOOK="${NOTEBOOK:-alta_final1.ipynb}"

if [[ "${NOTEBOOK}" != *.ipynb ]]; then
    echo "NOTEBOOK must be an .ipynb file: ${NOTEBOOK}" >&2
    exit 2
fi

NOTEBOOK_NAME="${NOTEBOOK##*/}"
NOTEBOOK_STEM="${NOTEBOOK_NAME%.ipynb}"

mkdir -p "${RESULTS}" "${HF_HOME}"
cd "${PROJECT}"

if [[ ! -f "${NOTEBOOK}" ]]; then
    echo "Notebook not found in ${PROJECT}: ${NOTEBOOK}" >&2
    exit 2
fi

echo "Job: ${SLURM_JOB_ID}"
echo "Node: ${SLURM_JOB_NODELIST}"
echo "Notebook: ${PROJECT}/${NOTEBOOK}"
echo "Results: ${RESULTS}"
date

# The Pawsey PyTorch module supplies a container-aware Python environment.
# The notebook runs entirely on the compute node; no browser or SSH tunnel is
# needed after sbatch accepts the job.
srun -N 1 -n 1 -c 8 \
    --gres=gpu:1 \
    --gpus-per-task=1 \
    --gpu-bind=closest \
    singularity exec -e \
        --env "ALTA_OUTPUT_DIR=${RESULTS}" \
        --env "HF_HOME=${HF_HOME}" \
        --env "TRANSFORMERS_CACHE=${HF_HOME}" \
        --env "TOKENIZERS_PARALLELISM=false" \
        --env "PYTHONUNBUFFERED=1" \
        --env "MPLBACKEND=Agg" \
        "${CONTAINER}" \
        "${VENV}/bin/python" -m jupyter nbconvert \
        --to notebook \
        --execute "${NOTEBOOK}" \
        --output "${NOTEBOOK_STEM}_executed.ipynb" \
        --output-dir "${RESULTS}" \
        --ExecutePreprocessor.timeout=-1

echo "Batch notebook completed successfully."
echo "Saved results: ${RESULTS}"
date
