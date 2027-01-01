#!/usr/bin/env bash
# Autonomous HMZ-PhaseWM v9.0 experiment series on 3x H200.
# Resume safely by passing the same OUT_ROOT; completed sentinels are skipped.
set -uo pipefail

PY=${PY:-/root/wildfires-h200-env/bin/python}
REPO=${REPO:-/data/materials_rev_20261209/runs/liquid_v4}
OUT_ROOT=${1:-/data/liquid_v4_al_v2/v90_hmz}
E0_CKPT=${E0_CKPT:-/data/liquid_v4_al_v2/v83_hypotheses/stage3_best_otp/s3_otp_ultra_h256_c248_k10/checkpoint.pt}
CLEAN476_BANK=${CLEAN476_BANK:-/data/liquid_v4_al_v2/v82_clean_study/banks/clean476_n2048.pt}
AL_TEST24_BANK=${AL_TEST24_BANK:-/data/liquid_v4_al_v2/v83_hypotheses/banks/al_test24_n2048.pt}
export OMP_NUM_THREADS=8 TORCHINDUCTOR_COMPILE_THREADS=8 PYTHONUNBUFFERED=1

cd "$REPO" || exit 1
mkdir -p "$OUT_ROOT/logs" "$OUT_ROOT/banks" || exit 1
failed=0
ddp=("$PY" -m torch.distributed.run --standalone --nproc_per_node=3 -m tools.liquid.v90_hmz)

run_step() {
    local name=$1 sentinel=$2 start=$SECONDS status
    shift 2
    local log=$OUT_ROOT/logs/$name.log
    if [[ -s "$sentinel" ]]; then
        status=skipped
    elif "$@" >>"$log" 2>&1 && [[ -s "$sentinel" ]]; then
        status=ok
    else
        status=failed
        failed=1
        printf 'Check %s and %s\n' "$log" "$sentinel" >&2
    fi
    printf '{"step":"%s","status":"%s","elapsed_s":%d,"timestamp":"%s"}\n' \
        "$name" "$status" "$((SECONDS-start))" "$(date -u +%FT%TZ)" >>"$OUT_ROOT/overnight_status.jsonl"
    printf '%s %s\n' "$name" "$status"
    [[ $status != failed ]]
}

fit() {
    local name=$1 bank=$2
    shift 2
    run_step "${name}_train" "$OUT_ROOT/$name/train_summary.json" "${ddp[@]}" train \
        --bank "$bank" --out "$OUT_ROOT/$name" --seed 42 \
        --updates "${UPDATES:-180}" --proj-updates "${PROJ_UPDATES:-120}" \
        --batch "${BATCH:-48}" --micro-batch "${MICRO_BATCH:-8}" \
        --batch-long "${BATCH_LONG:-24}" --micro-batch-long "${MICRO_BATCH_LONG:-4}" "$@"
}

evaluate() {
    local name=$1 bank=$2 split=${3:-test}
    local out=$OUT_ROOT/$name/eval_$split
    run_step "${name}_eval_$split" "$out/summary.json" "${ddp[@]}" eval \
        --bank "$bank" --split "$split" --out "$out" --ckpt "$OUT_ROOT/$name/checkpoint.pt" \
        --modes micro meso macro coupled --eval-batch 4 --draws "${DRAWS:-4}" --seed 42
}

discovery() {
    local name=$1 train=$2 test=$3 split=${4:-test}
    local out=$OUT_ROOT/$name/hypotheses_$split
    fit "$name" "$train" --stages ABCDE --multi-law --rank 8 --mod-gain 4 --substeps 10 \
        --hidden 256 --cutoff 2.48 --max-neighbors 128 || return
    evaluate "$name" "$test" "$split"
    run_step "${name}_hypotheses_$split" "$out/hypotheses_pareto.json" "${ddp[@]}" optimize-hypotheses \
        --bank "$train" --eval-bank "$test" --split "$split" --ckpt "$OUT_ROOT/$name/checkpoint.pt" \
        --out "$out" --modes micro macro --opt-steps "${OPT_STEPS:-35}" --seed 42
}

# 1A: Fast controlled hierarchy test on CLEAN-476 (frozen #1 Ultra Monolithic E0 -> Pi1 -> E1 -> Pi2 -> E2 -> B1,B0)
fit exp1a_clean476 "$CLEAN476_BANK" --stages BCDE --e0-ckpt "$E0_CKPT" && evaluate exp1a_clean476 "$CLEAN476_BANK"

# 1B: Recalibrate E0 itself under the new strictly proper multiscale kernel score, then fit BCDE
run_step exp1b_stageA "$OUT_ROOT/exp1b_proper_e0_stageA/model_A.pt" "${ddp[@]}" train \
    --bank "$CLEAN476_BANK" --out "$OUT_ROOT/exp1b_proper_e0_stageA" --seed 42 \
    --stages A --e0-ckpt "$E0_CKPT" --lr 0.0002 --updates 100 --batch 48 --micro-batch 8
if [[ -s "$OUT_ROOT/exp1b_proper_e0_stageA/model_A.pt" ]]; then
    fit exp1b_clean476_proper "$CLEAN476_BANK" --stages BCDE --ckpt "$OUT_ROOT/exp1b_proper_e0_stageA/model_A.pt" \
        && evaluate exp1b_clean476_proper "$CLEAN476_BANK"
fi

# Build full 96.0 ps (977-frame = 15 macro-step) banks in parallel across GPUs 0, 1, 2
ENRICHED48_BANK=$OUT_ROOT/banks/clean476_enriched48_n2048.pt
MULTITEMP_AL_H960=$OUT_ROOT/banks/multitemp_al_h960_n2048.pt
DISCOVERY_H960=$OUT_ROOT/banks/discovery_alnife_h960_n1024.pt
LEAVE_OUT_FE_H960=$OUT_ROOT/banks/alnife_leave_out_fe_h960_n1024.pt

run_step exp1c_bank "$ENRICHED48_BANK" "$PY" -m tools.liquid.v90_hmz build-enriched-clean476 \
    --bank "$CLEAN476_BANK" --out "$ENRICHED48_BANK" --train-parents 48 --seed 8700042 --gpu 0 &
p0=$!
run_step exp2_bank "$MULTITEMP_AL_H960" "$PY" -m tools.liquid.v83_experiment build-multitemp \
    --material Al --atoms 2048 --parents-per-temp 2 --horizon 960 --seed 900101 --gpu 1 --out "$MULTITEMP_AL_H960" &
p1=$!
run_step exp3_bank "$DISCOVERY_H960" "$PY" -m tools.liquid.v83_experiment build-discovery \
    --materials Al,Ni,Fe --atoms 1024 --parents-per-temp 2 --horizon 960 --seed 900202 --gpu 2 --out "$DISCOVERY_H960" &
p2=$!
wait "$p0" "$p1" "$p2"

if [[ -s "$DISCOVERY_H960" ]]; then
    run_step exp3_fe_split "$LEAVE_OUT_FE_H960" "$PY" -m tools.liquid.v83_hypotheses prepare-novel-fe-bank \
        --discovery-bank "$DISCOVERY_H960" --out "$LEAVE_OUT_FE_H960"
fi

# 1C: Enriched 48-parent 96 ps macro training, evaluated on the exact same sealed 16-parent CLEAN-476 test split
E0_FOR_1C=$E0_CKPT
if [[ -s "$OUT_ROOT/exp1b_proper_e0_stageA/model_A.pt" ]]; then
    fit exp1c_enriched48 "$ENRICHED48_BANK" --stages BCDE --ckpt "$OUT_ROOT/exp1b_proper_e0_stageA/model_A.pt" \
        && evaluate exp1c_enriched48 "$CLEAN476_BANK"
else
    fit exp1c_enriched48 "$ENRICHED48_BANK" --stages BCDE --e0-ckpt "$E0_FOR_1C" \
        && evaluate exp1c_enriched48 "$CLEAN476_BANK"
fi

# 2: Multi-temperature Al (40-1100 K) full 96 ps HMZ + 24-temp TTT curve (micro, meso, standalone macro E2, coupled) + hypothesis compression
[[ -s "$MULTITEMP_AL_H960" ]] && discovery exp2_al_ttt24 "$MULTITEMP_AL_H960" "$AL_TEST24_BANK"

# 3: Multi-material Al+Ni+Fe full 96 ps HMZ + Pareto sweep + unseen BCC Fe holdout
[[ -s "$DISCOVERY_H960" ]] && discovery exp3_alnife "$DISCOVERY_H960" "$DISCOVERY_H960"
[[ -s "$LEAVE_OUT_FE_H960" ]] && discovery exp3_leave_out_fe "$LEAVE_OUT_FE_H960" "$LEAVE_OUT_FE_H960" fe_test

exit "$failed"
