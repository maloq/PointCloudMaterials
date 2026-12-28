#!/usr/bin/env bash
#SBATCH --job-name=v42_vel
#SBATCH --partition=A40
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:2
#SBATCH --mem=100G
#SBATCH --time=2-00:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/velocity-%A_%a.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source tools/liquid/v42_env.sh
IFS=',' read -r -a cards <<< "$CUDA_VISIBLE_DEVICES"
[[ "${#cards[@]}" -eq 2 ]]
seed=777
case "$SLURM_ARRAY_TASK_ID" in
  0) arms=(v4_full96 v42_full);;
  1) arms=(v42_vector v42_variance);;
  2) arms=(v42_tensor v42_shift);;
  3) arms=(v4_full96 v42_full); seed=137;;
esac
run_arm() (
    local arm="$1" slot="$2" dataset="$3" ramp="$4"
    export CUDA_VISIBLE_DEVICES="${cards[$slot]}"
    local out="$PWD/results/r${ramp}/${arm}-$seed"
    mkdir -p "$out"
    exec 9>"$out/lock"
    flock -n 9 || exit 1
    if [[ -f "$out/manifest.json" ]]; then
        cmp "$dataset/manifest.json" "$out/manifest.json"
    else
        cp "$dataset/manifest.json" "$out/manifest.json"
    fi
    # The per-job node cache disappears when Slurm releases the allocation.
    drop_links() {
        for sub in fields labels labels_ptm; do
            if [[ -L "$out/$sub" && "$(readlink "$out/$sub")" == "$dataset/$sub" ]]; then
                unlink "$out/$sub"
            fi
        done
    }
    trap drop_links EXIT
    for sub in fields labels labels_ptm; do
        ln -sfnT "$dataset/$sub" "$out/$sub"
    done
    if [[ ! -s "$out/done.json" ]]; then
        echo "[$(date -Is)] TRAIN $out"
        python -u -m tools.liquid.local_70_30 train --out "$out" --arm "$arm" \
            --curriculum --seed "$seed" --batch 8 --updates 2600 --reader-updates 300 \
            --operator-beta 0.008 --device cuda
    fi
    if [[ ! -s "$out/ptm/eval/audit_summary.json" || ! -s "$out/eval/audit_summary.json" ]]; then
        echo "[$(date -Is)] EVAL $out"
        python -u -m tools.liquid.local_70_30 eval --out "$out" --arm "$arm" \
            --draws 16 --labels both --device cuda
    fi
    echo "[$(date -Is)] DONE $out"
)
echo "[$(date -Is)] READY ${arms[*]} seed=$seed"
for ramp in 20 2; do
    dest=$(mktemp -d "${TMPDIR:-/tmp}/v42-$SLURM_JOB_ID-r$ramp.XXXXXXXX")
    echo "[$(date -Is)] PREPARE r$ramp on $HOSTNAME in $dest"
    for i in 0 1; do
        CUDA_VISIBLE_DEVICES="${cards[$i]}" python -u -m tools.liquid.velocity_pack \
            ../liquid_v3_md "$dest" "$ramp" --shard "$i" --count 2 &
        pids[$i]=$!
    done
    status=0
    for pid in "${pids[@]}"; do wait "$pid" || status=1; done
    if (( status )); then exit 1; fi
    python -u -m tools.liquid.velocity_pack ../liquid_v3_md "$dest" "$ramp" --count 2
    for i in 0 1; do
        run_arm "${arms[$i]}" "$i" "$dest" "$ramp" &
        pids[$i]=$!
    done
    for pid in "${pids[@]}"; do wait "$pid" || status=1; done
    if (( status )); then exit 1; fi
done
