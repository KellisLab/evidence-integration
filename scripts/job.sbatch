#!/bin/bash
# One job, one model. Give the partition, account, GPUs, memory and time of your site on the command line:
#   sbatch --partition=<gpu partition> --gres=gpu:1 --cpus-per-task=32 --mem=64G --time=12:00:00 \
#          --export=ALL,EI_MODEL=Qwen/Qwen3-8B scripts/job.sbatch scripts/constraints_run.py campaign
# Every runner checkpoints by chunk, so a requeued or resubmitted job continues where it stopped.
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=%x-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
export EI_RUNS="${EI_RUNS:-$HOME/evidence-integration-runs}"
export VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_CACHE_ROOT="${EI_RUNS}/vllm-cache-${SLURM_JOB_ID:-solo}"
export PYTHONUNBUFFERED=1
mkdir -p "$EI_RUNS"
uv run python "$@"
