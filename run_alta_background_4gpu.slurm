#!/bin/bash --login

# ALTA background/batch job for Pawsey Setonix.
# This is the Kaggle "Save Version" equivalent: no Jupyter browser or SSH
# tunnel is needed after submission. The notebook/script runs on a compute node
# and writes its output and logs to the paths below.
#
# Submit a notebook:
#   sbatch --export=ENTRYPOINT=alta_v25_bigjump_sourceaware_qwenteacher.ipynb \
#       run_alta_background_4gpu.slurm
#
# Submit a Python script:
#   sbatch --export=ENTRYPOINT=train.py run_alta_background_4gpu.slurm

#SBATCH --job-name=alta-bg-4gpu
#SBATCH --account=pawsey1001-gpu
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --ntasks=4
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

# Change ENTRYPOINT at submission time. It must be one notebook or Python
# script inside PROJECT; a whole directory cannot be executed by itself.
ENTRYPOINT="${ENTRYPOINT:-alta_v25_bigjump_sourceaware_qwenteacher.ipynb}"

mkdir -p "${RESULTS}" "${HF_HOME}"
cd "${PROJECT}"

if [[ ! -f "${ENTRYPOINT}" ]]; then
    echo "Entry point not found: ${PROJECT}/${ENTRYPOINT}" >&2
    exit 2
fi

echo "Job: ${SLURM_JOB_ID}"
echo "Node: ${SLURM_JOB_NODELIST}"
echo "GPUs requested: 4"
echo "Entry point: ${PROJECT}/${ENTRYPOINT}"
echo "Results: ${RESULTS}"
date

if [[ "${ENTRYPOINT}" == *.ipynb ]]; then
    ENTRYPOINT_NAME="$(basename "${ENTRYPOINT}")"
    ENTRYPOINT_STEM="${ENTRYPOINT_NAME%.ipynb}"

    srun -N 1 -n 1 -c 32 \
        --gres=gpu:4 \
        --gpus-per-task=4 \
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
            --execute "${ENTRYPOINT}" \
            --output "${ENTRYPOINT_STEM}_executed.ipynb" \
            --output-dir "${RESULTS}" \
            --ExecutePreprocessor.timeout=-1
else
    srun -N 1 -n 1 -c 32 \
        --gres=gpu:4 \
        --gpus-per-task=4 \
        --gpu-bind=closest \
        singularity exec -e \
            --env "ALTA_OUTPUT_DIR=${RESULTS}" \
            --env "HF_HOME=${HF_HOME}" \
            --env "TRANSFORMERS_CACHE=${HF_HOME}" \
            --env "TOKENIZERS_PARALLELISM=false" \
            --env "PYTHONUNBUFFERED=1" \
            --env "MPLBACKEND=Agg" \
            "${CONTAINER}" \
            "${VENV}/bin/python" "${ENTRYPOINT}"
fi

echo "Background job completed successfully."
echo "Results saved in: ${RESULTS}"
date
