#!/usr/bin/env bash
export PATH="/root/wildfires-h200-env/bin:$PATH" PYTHONPATH="$PWD"
export WANDB_MODE=disabled WANDB_DISABLED=true OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export FIBWM_MIXED=0 FIBWM_CUDA_GRAPHS=on
