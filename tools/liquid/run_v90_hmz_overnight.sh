#!/usr/bin/env bash
# HMZ-PhaseWM v10.0 field hierarchy and law discovery on three H200s.
# Resume safely by passing the same OUT_ROOT; completed sentinels are skipped.
set -uo pipefail

PY=${PY:-/root/wildfires-h200-env/bin/python}
REPO=${REPO:-/data/materials_rev_20261209/runs/liquid_v4}
OUT_ROOT=${1:-/data/liquid_v4_al_v2/v91_hmz_field}
RUN_ROOT=$OUT_ROOT/v100
BASE_BANKS=${BASE_BANKS:-/data/liquid_v4_al_v2/v90_hmz/banks}
ENRICHED48_BANK=${ENRICHED48_BANK:-$BASE_BANKS/clean476_enriched48_n2048.pt}
MULTITEMP_AL_H960=${MULTITEMP_AL_H960:-$BASE_BANKS/multitemp_al_h960_n2048.pt}
DISCOVERY_H960=${DISCOVERY_H960:-$BASE_BANKS/discovery_alnife_h960_n1024.pt}
LEAVE_OUT_FE_H960=${LEAVE_OUT_FE_H960:-$BASE_BANKS/alnife_leave_out_fe_h960_n1024.pt}
E0_CKPT=${E0_CKPT:-/data/liquid_v4_al_v2/v83_hypotheses/stage3_best_otp/s3_otp_ultra_h256_c248_k10/checkpoint.pt}
CLEAN476_BANK=${CLEAN476_BANK:-/data/liquid_v4_al_v2/v82_clean_study/banks/clean476_n2048.pt}
AL_TEST24_BANK=${AL_TEST24_BANK:-/data/liquid_v4_al_v2/v83_hypotheses/banks/al_test24_n2048.pt}
export OMP_NUM_THREADS=8 TORCHINDUCTOR_COMPILE_THREADS=8 PYTHONUNBUFFERED=1

cd "$REPO" || exit 1
mkdir -p "$RUN_ROOT/logs" || exit 1
failed=0
ddp=("$PY" -m torch.distributed.run --standalone --nproc_per_node=3 -m tools.liquid.v90_hmz)

run_step() {
    local name=$1 sentinel=$2 start=$SECONDS status
    shift 2
    local log=$RUN_ROOT/logs/$name.log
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
        "$name" "$status" "$((SECONDS-start))" "$(date -u +%FT%TZ)" >>"$RUN_ROOT/overnight_status.jsonl"
    printf '%s %s\n' "$name" "$status"
    [[ $status != failed ]]
}

fit() {
    local name=$1 bank=$2
    shift 2
    run_step "${name}_train" "$RUN_ROOT/$name/train_summary.json" "${ddp[@]}" train \
        --bank "$bank" --out "$RUN_ROOT/$name" --seed 42 \
        --proj-updates "${PROJ_UPDATES:-120}" \
        --field-updates "${FIELD_UPDATES:-300}" --bridge-updates "${BRIDGE_UPDATES:-120}" \
        --bridge-steps "${BRIDGE_STEPS:-2}" --batch "${BATCH:-144}" --micro-batch "${MICRO_BATCH:-24}" \
        --batch-long "${BATCH_LONG:-96}" --micro-batch-long "${MICRO_BATCH_LONG:-16}" "$@"
}

evaluate() {
    local name=$1 bank=$2 split=$3 tag=$4
    shift 4
    local out=$RUN_ROOT/$name/eval_$tag
    run_step "${name}_eval_$tag" "$out/summary.json" "${ddp[@]}" eval \
        --bank "$bank" --split "$split" --out "$out" --ckpt "$RUN_ROOT/$name/checkpoint.pt" \
        --modes micro meso macro coupled --eval-batch 16 --draws "${DRAWS:-4}" --seed 42 "$@"
}

discovery() {
    local name=$1 train=$2 test=$3 split=$4
    shift 4
    local out=$RUN_ROOT/$name/hypotheses_$split
    fit "$name" "$train" --stages ABCDE --multi-law --multi-fidelity --strain-probe 0.015 "$@" \
        --rank 8 --mod-gain 4 --substeps 10 \
        --hidden 256 --cutoff 2.48 --max-neighbors 128 --max-h 6 \
        --fork-every 2 --fork-batch 18 --probe-substeps 2 || return
    if [[ $split == fe_test ]]; then
        evaluate "$name" "$test" "$split" "${split}_encoder"
    fi
    run_step "${name}_hypotheses_$split" "$out/hypotheses_pareto.json" "${ddp[@]}" optimize-hypotheses \
        --bank "$train" --eval-bank "$test" --split "$split" --ckpt "$RUN_ROOT/$name/checkpoint.pt" \
        --out "$out" --modes micro macro --opt-steps "${OPT_STEPS:-35}" --seed 42 || return
    evaluate "$name" "$test" "$split" "${split}_discovered" --codes "$out/hypotheses_opt.pt"
}

fit exp1_clean476 "$ENRICHED48_BANK" --stages BCDE --e0-ckpt "$E0_CKPT" && \
    evaluate exp1_clean476 "$CLEAN476_BANK" test test

discovery exp2_al_ttt24 "$MULTITEMP_AL_H960" "$AL_TEST24_BANK" test --updates 360
discovery exp3_alnife "$DISCOVERY_H960" "$DISCOVERY_H960" test --updates 400
discovery exp3_leave_out_fe "$LEAVE_OUT_FE_H960" "$LEAVE_OUT_FE_H960" fe_test --updates 360
exit "$failed"
