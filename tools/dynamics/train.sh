#!/bin/bash
set -euo pipefail
export WANDB_MODE=disabled WANDB_DISABLED=true FIBWM_CUDA_GRAPHS=on PYTHONPATH=$PWD
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for tag in base both memory clock hard_both hard_memory; do
  for seed in 42 137 777; do
    case "$seed" in
      42) idx=0 ;;
      137) idx=1 ;;
      777) idx=2 ;;
    esac
    if (( idx % $2 == $1 ));then
      log=dynamics/logs/fit-$tag-$seed.log
      echo START "$tag" "$seed" "$(date)"
      python -u tools/dynamics/fit.py "$tag" "$seed" > "$log" 2>&1 || { tail -18 "$log";exit 1; }
      echo DONE "$tag" "$seed" "$(date)"
    fi
  done
done
echo END
