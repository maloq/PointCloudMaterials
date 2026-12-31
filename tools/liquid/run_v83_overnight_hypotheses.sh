#!/usr/bin/env bash
# Run with bash. Each command owns its outputs and can be resumed from its final file.
set -uo pipefail

PY=${PY:-/root/wildfires-h200-env/bin/python}
REPO=${REPO:-/data/materials_rev_20261209/runs/liquid_v4}
OUT_ROOT=${1:-/data/liquid_v4_al_v2/v83_hypotheses}
PUREK10_CKPT=${2:-/data/liquid_v4_al_v2/v83_k10_b192/clean476_raw_s42/checkpoint.pt}
CLEAN476_BANK=${CLEAN476_BANK:-/data/liquid_v4_al_v2/v82_clean_study/banks/clean476_n2048.pt}
MULTITEMP_AL_BANK=${MULTITEMP_AL_BANK:-/data/liquid_v4_al_v2/v821_overnight/banks/multitemp_al_n2048.pt}
DISCOVERY_BANK=${DISCOVERY_BANK:-/data/liquid_v4_al_v2/v821_overnight/banks/discovery_alnife_n1024.pt}
TTT88_ROOT=${TTT88_ROOT:-/data/liquid_v4_al_v2/ttt88_bench}
export OMP_NUM_THREADS=8 TORCHINDUCTOR_COMPILE_THREADS=8 PYTHONUNBUFFERED=1

cd "$REPO" || exit 1
banks=$OUT_ROOT/banks
mkdir -p "$OUT_ROOT/logs" "$banks" || exit 1
status_file=$OUT_ROOT/overnight_status.jsonl
failed=0
ddp=("$PY" -m torch.distributed.run --standalone --nproc_per_node=3)
hyp=("$PY" -m tools.liquid.v83_hypotheses)
parallel_hyp=("${ddp[@]}" -m tools.liquid.v83_hypotheses)
train_opts=(--seed 42 --arm raw --no-multi-fidelity --max-h 6 --batch 192 --micro-batch 64 --fork-batch 12
            --probe-substeps 2 --strain-probe 0.0)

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
        printf 'Step failed or missing output %s\n' "$sentinel" >>"$log"
    fi
    printf '{"step":"%s","status":"%s","elapsed_s":%d,"timestamp":"%s"}\n' \
        "$name" "$status" "$((SECONDS-start))" "$(date -u +%FT%TZ)" >>"$status_file"
    printf '%s %s\n' "$name" "$status"
    [[ $status != failed ]]
}

wait_jobs() {
    local pid
    for pid in "$@"; do
        wait "$pid" || failed=1
    done
}

train() {
    local name=$1 task=$2 bank=$3 summary=$4
    shift 4
    run_step "$name" "$OUT_ROOT/$name/$summary.json" "${ddp[@]}" -m tools.liquid.v83_experiment \
        "run-$task" --bank "$bank" --out "$OUT_ROOT/$name" "${train_opts[@]}" "$@"
}

optimize() {
    local name=$1 source=$2 bank=$3
    shift 3
    run_step "$name" "$OUT_ROOT/$name/hypotheses_pareto.json" "${parallel_hyp[@]}" optimize-hypotheses \
        --ckpt "$OUT_ROOT/$source/checkpoint.pt" --train-bank "$bank" --out "$OUT_ROOT/$name" "$@"
}

scale8192() {
    local name=$1 source=$2 material=$3 gpu=$4
    local base=$OUT_ROOT/$name/$material
    run_step "${name}_$material" "$base.json" "${hyp[@]}" eval-ttt88 \
        --ckpt "$OUT_ROOT/$source/checkpoint.pt" --bench-root "$TTT88_ROOT" --material "$material" \
        --gpu "$gpu" --stride 2 --reps 4 --out-csv "$base.csv" --out-json "$base.json"
}

if [[ -n ${WAIT_PID:-} ]]; then
    [[ $WAIT_PID =~ ^[1-9][0-9]*$ ]] || exit 2
    while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 15; done
fi

# Stage 0. The merged bank supersedes its disposable shards on a restart.
prep=("${hyp[@]}" prepare-stage1-banks --out-dir "$banks")
sparse=$banks/al_sparse8t_n2048.pt
otp220=$banks/al_otp_220K_n2048.pt
otp933=$banks/al_otp_933K_n2048.pt
test24=$banks/al_test24_n2048.pt
novel=$banks/alnife_leave_out_fe_n1024.pt
run_step s0_sparse "$sparse" "${prep[@]}" --mode slices --multitemp-bank "$MULTITEMP_AL_BANK"
run_step s0_leave_out_fe "$novel" "${hyp[@]}" prepare-novel-fe-bank --discovery-bank "$DISCOVERY_BANK" --out "$novel"
run_step s0_otp220 "$otp220" "${prep[@]}" --mode otp220 --parents 8 --horizon 240 --gpu 0 &
a=$!
run_step s0_otp933 "$otp933" "${prep[@]}" --mode otp933 --parents 8 --horizon 240 --gpu 1 &
wait_jobs "$a" "$!"
if [[ ! -s "$test24" ]]; then
    jobs=()
    for gpu in 0 1 2; do
        run_step "s0_test24_$gpu" "$banks/shard_$gpu.pt" "${prep[@]}" --mode test24-shard \
            --num-shards 3 --shard-id "$gpu" --gpu "$gpu" --parents-per-temp 4 --horizon 960 &
        jobs+=("$!")
    done
    wait_jobs "${jobs[@]}"
fi
run_step s0_test24_merge "$test24" "${prep[@]}" --mode test24-merge --num-shards 3

# Stage 1. Full H=6, K=10 and cutoff=2.05 throughout.
train s1_otp_220k multitemp "$otp220" train_summary --no-multi-law --updates 150
train s1_otp_476k_tangents clean476 "$CLEAN476_BANK" summary --no-multi-law --proto-tangents --updates 150
train s1_otp_933k multitemp "$otp933" train_summary --no-multi-law --updates 150
train s1_sparse8t_single multitemp "$sparse" train_summary --no-multi-law --updates 180
train s1_all16t_multilaw multitemp "$MULTITEMP_AL_BANK" train_summary --multi-law --mdl-beta 0.001 --proto-tangents --updates 180
optimize s1_opt_hypotheses s1_all16t_multilaw "$MULTITEMP_AL_BANK" --eval-bank "$test24"

multi=$OUT_ROOT/s1_all16t_multilaw/checkpoint.pt
table=$OUT_ROOT/s1_opt_hypotheses/hypotheses_opt.pt
arms=("otp220=$OUT_ROOT/s1_otp_220k/checkpoint.pt:otp" "otp476=$PUREK10_CKPT:otp"
      "otp476_tangents=$OUT_ROOT/s1_otp_476k_tangents/checkpoint.pt:otp"
      "otp933=$OUT_ROOT/s1_otp_933k/checkpoint.pt:otp"
      "sparse8t=$OUT_ROOT/s1_sparse8t_single/checkpoint.pt:otp" "all16t=$multi:encoder")
for mode in k1 k3 kmax probe; do arms+=("$mode=$multi:$table:$mode"); done
run_step s1_eval_all24 "$OUT_ROOT/s1_eval_all24/stage1_al_summary.json" "${parallel_hyp[@]}" eval-stage1-al \
    --test-bank "$test24" --out "$OUT_ROOT/s1_eval_all24" --draws 2 --arms "${arms[@]}"

# Stage 2. Compare code penalties and measure transfer to an unseen element and system size.
train s2_singlelaw_forced discovery "$DISCOVERY_BANK" train_summary --no-multi-law --updates 180
train s2_multilaw_beta0 discovery "$DISCOVERY_BANK" discovery_summary --multi-law --mdl-beta 0 --updates 200
train s2_multilaw_balanced discovery "$DISCOVERY_BANK" discovery_summary --multi-law --mdl-beta 0.002 --proto-tangents --updates 200
train s2_multilaw_strongmdl discovery "$DISCOVERY_BANK" discovery_summary --multi-law --mdl-beta 0.015 --proto-tangents --updates 200
optimize s2_opt_pareto_beta0 s2_multilaw_beta0 "$DISCOVERY_BANK" --eval-batch 32
optimize s2_opt_pareto_balanced s2_multilaw_balanced "$DISCOVERY_BANK" --eval-batch 32
train s2_novel_leave_out_fe discovery "$novel" discovery_summary --multi-law --mdl-beta 0.002 --updates 180
run_step s2_eval_novel_fe "$OUT_ROOT/s2_eval_novel_fe/novel_fe_discovery.json" "${hyp[@]}" eval-novel-fe \
    --bank "$novel" --ckpt "$OUT_ROOT/s2_novel_leave_out_fe/checkpoint.pt" --out "$OUT_ROOT/s2_eval_novel_fe" --eval-batch 32 --gpu 0

scale8192 s2_ttt88_scale8192 s2_multilaw_balanced Al 0 &
a=$!
scale8192 s2_ttt88_scale8192 s2_multilaw_balanced Ni 1 &
b=$!
scale8192 s2_ttt88_scale8192 s2_multilaw_balanced Fe 2 &
wait_jobs "$a" "$b" "$!"
scale8192 s1_ttt88_scale8192 s1_sparse8t_single Al 0
exit "$failed"
