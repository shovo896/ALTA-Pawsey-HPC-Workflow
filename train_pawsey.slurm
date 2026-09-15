#!/bin/bash --login
#SBATCH --job-name=alta-roberta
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

CONTAINER="$SINGULARITY_CONTAINER"
VENV=/software/projects/pawsey1001/ashovo/venvs/nas-empathy
PROJECT=/scratch/pawsey1001/ashovo/nas-empathy/code/ALTA
RESULTS=/software/projects/pawsey1001/ashovo/results/${SLURM_JOB_ID}
HF_HOME=/software/projects/pawsey1001/ashovo/.cache/huggingface

mkdir -p "$RESULTS" "$HF_HOME"
cd "$PROJECT"

srun -N 1 -n 1 -c 8 \
  --gres=gpu:1 \
  --gpus-per-task=1 \
  --gpu-bind=closest \
  singularity exec -e \
    --env "ALTA_OUTPUT_DIR=$RESULTS" \
    --env "HF_HOME=$HF_HOME" \
    --env "TRANSFORMERS_CACHE=$HF_HOME" \
    --env "TOKENIZERS_PARALLELISM=false" \
    "$CONTAINER" "$VENV/bin/python" -m jupyter nbconvert \
    --to notebook \
    --execute alta_v8_3fold.ipynb \
    --output alta_v8_3fold_executed.ipynb \
    --output-dir "$RESULTS" \
    --ExecutePreprocessor.timeout=-1