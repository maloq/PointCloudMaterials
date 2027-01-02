#!/usr/bin/env bash
# EmergentWM v1.0 focused ~1.5-2h 3x H200 Stage-1 study. Reuse an output root to resume.
set -uo pipefail

PY=${PY:-/root/wildfires-h200-env/bin/python}
REPO=${REPO:-/data/materials_rev_20261209/runs/liquid_v4}
OUT_ROOT=${1:-${OUT_ROOT:-/data/liquid_v4_al_v2/emergent_v1_stage1}}
BASE_BANKS=${BASE_BANKS:-/data/liquid_v4_al_v2/v90_hmz/banks}
ENRICHED48_BANK=${ENRICHED48_BANK:-$BASE_BANKS/clean476_enriched48_n2048.pt}
MULTITEMP_AL_H960=${MULTITEMP_AL_H960:-$BASE_BANKS/multitemp_al_h960_n2048.pt}
DISCOVERY_H960=${DISCOVERY_H960:-$BASE_BANKS/discovery_alnife_h960_n1024.pt}
LEAVE_OUT_FE_H960=${LEAVE_OUT_FE_H960:-$BASE_BANKS/alnife_leave_out_fe_h960_n1024.pt}
CLEAN476_BANK=${CLEAN476_BANK:-/data/liquid_v4_al_v2/v82_clean_study/banks/clean476_n2048.pt}
AL_TEST24_BANK=${AL_TEST24_BANK:-/data/liquid_v4_al_v2/v83_hypotheses/banks/al_test24_n2048.pt}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} OVITO_THREAD_COUNT=${OVITO_THREAD_COUNT:-2} PYTHONUNBUFFERED=1

IFS=, read -ra devices <<< "${CUDA_VISIBLE_DEVICES:-0,1,2}"
if (( ${#devices[@]} < 3 )); then
    echo 'Expected three visible GPUs' >&2
    exit 2
fi
cd "$REPO" || exit 1
mkdir -p "$OUT_ROOT/logs" || exit 1

run_step() {
    local gpu=$1 name=$2 cmd=$3 train=$4 test=$5 split=$6 control=$7 seed=$8 replicas=$9 atomic_flag=${10} out_dir=${11}
    local log=$OUT_ROOT/logs/$name.log start=$SECONDS status
    local summary_file=$out_dir/summary.json
    if [[ "$name" != *"_eval_"* && -s "$summary_file" ]]; then
        status=skipped
    else
        local extra=()
        [[ "$atomic_flag" == "1" ]] && extra+=(--atomic --replicas "$replicas")
        if CUDA_VISIBLE_DEVICES="$gpu" "$PY" -m tools.liquid.emergent_experiment "$cmd" \
                --bank "$train" --eval-bank "$test" --split "$split" --out "$out_dir" \
                --device cuda --control "$control" --updates "${UPDATES:-300}" \
                --draws "${DRAWS:-16}" --seed "$seed" "${extra[@]}" >>"$log" 2>&1 \
                && [[ -s "$summary_file" ]]; then
            status=ok
        else
            status=failed
            printf 'Check %s for %s\n' "$log" "$name" >&2
        fi
    fi
    if [[ "$name" == *"_eval_"* && "$status" == "ok" ]]; then
        cp "$summary_file" "$out_dir/summary_${name}.json"
    fi
    printf '{"step":"%s","gpu":"%s","status":"%s","elapsed_s":%d,"timestamp":"%s"}\n' \
        "$name" "$gpu" "$status" "$((SECONDS-start))" "$(date -u +%FT%TZ)" \
        >>"$OUT_ROOT/overnight_status.jsonl" || return 1
    printf '%s %s (%ds)\n' "$name" "$status" "$((SECONDS-start))"
    [[ $status != failed ]]
}

lane0() {
    local g=${devices[0]} rc=0
    run_step "$g" exp1_clean476_s42 run "$ENRICHED48_BANK" "$CLEAN476_BANK" test probe 42 4 1 "$OUT_ROOT/exp1_clean476_s42" || rc=1
    run_step "$g" exp1_clean476_s43 run "$ENRICHED48_BANK" "$CLEAN476_BANK" test probe 43 4 1 "$OUT_ROOT/exp1_clean476_s43" || rc=1
    run_step "$g" exp1_clean476_s44 run "$ENRICHED48_BANK" "$CLEAN476_BANK" test probe 44 4 1 "$OUT_ROOT/exp1_clean476_s44" || rc=1
    return $rc
}

lane1() {
    local g=${devices[1]} rc=0
    run_step "$g" exp2_al_ttt24_probe run "$MULTITEMP_AL_H960" "$AL_TEST24_BANK" test probe 42 2 1 "$OUT_ROOT/exp2_al_ttt24" || rc=1
    mv "$OUT_ROOT/exp2_al_ttt24/summary.json" "$OUT_ROOT/exp2_al_ttt24/summary_probe.json" 2>/dev/null || true
    run_step "$g" exp2_al_ttt24_eval_prefix eval "$MULTITEMP_AL_H960" "$AL_TEST24_BANK" test prefix 42 2 0 "$OUT_ROOT/exp2_al_ttt24" || rc=1
    cp "$OUT_ROOT/exp2_al_ttt24/summary_probe.json" "$OUT_ROOT/exp2_al_ttt24/summary.json" 2>/dev/null || true
    return $rc
}

lane2() {
    local g=${devices[2]} rc=0
    run_step "$g" exp3_alnife_probe run "$DISCOVERY_H960" "$DISCOVERY_H960" test probe 42 4 1 "$OUT_ROOT/exp3_alnife" || rc=1
    run_step "$g" exp4_leave_out_fe_test run "$LEAVE_OUT_FE_H960" "$LEAVE_OUT_FE_H960" fe_test prefix 42 4 1 "$OUT_ROOT/exp4_leave_out_fe" || rc=1
    mv "$OUT_ROOT/exp4_leave_out_fe/summary.json" "$OUT_ROOT/exp4_leave_out_fe/summary_fe_test.json" 2>/dev/null || true
    run_step "$g" exp4_leave_out_fe_eval_all16 eval "$LEAVE_OUT_FE_H960" "$LEAVE_OUT_FE_H960" fe_train prefix 42 2 1 "$OUT_ROOT/exp4_leave_out_fe" || rc=1
    cp "$OUT_ROOT/exp4_leave_out_fe/summary_fe_test.json" "$OUT_ROOT/exp4_leave_out_fe/summary.json" 2>/dev/null || true
    return $rc
}

failed=0
lane0 & p0=$!
lane1 & p1=$!
lane2 & p2=$!
wait "$p0" || failed=1
wait "$p1" || failed=1
wait "$p2" || failed=1
exit "$failed"
