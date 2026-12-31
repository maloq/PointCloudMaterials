#!/usr/bin/env bash
# Stage 3 Morning Best-OTP Search on CLEAN-476 (3x H200 DDP).
# Automatically waits for WAIT_PID (Stages 1 & 2) to finish, then runs 5 targeted OTP arms
# and refreshes leaderboard.json after every completed run.
set -uo pipefail

PY=${PY:-/root/wildfires-h200-env/bin/python}
REPO=${REPO:-/data/materials_rev_20261209/runs/liquid_v4}
OUT_ROOT=${1:-/data/liquid_v4_al_v2/v83_hypotheses/stage3_best_otp}
CLEAN476_BANK=${CLEAN476_BANK:-/data/liquid_v4_al_v2/v82_clean_study/banks/clean476_n2048.pt}
REF_RUNA_SUMMARY=${REF_RUNA_SUMMARY:-/data/liquid_v4_al_v2/v83_k10_b192/clean476_raw_s42/summary.json}
export OMP_NUM_THREADS=8 TORCHINDUCTOR_COMPILE_THREADS=8 PYTHONUNBUFFERED=1

cd "$REPO" || exit 1
mkdir -p "$OUT_ROOT/logs" || exit 1
status_file=$OUT_ROOT/stage3_status.jsonl
failed=0
ddp=("$PY" -m torch.distributed.run --standalone --nproc_per_node=3)

if [[ -n ${WAIT_PID:-} ]]; then
    printf '{"event":"waiting_for_pid","wait_pid":%s,"timestamp":"%s"}\n' \
        "$WAIT_PID" "$(date -u +%FT%TZ)" >>"$status_file"
    while kill -0 "$WAIT_PID" 2>/dev/null; do
        sleep 30
    done
    printf '{"event":"wait_finished","wait_pid":%s,"timestamp":"%s"}\n' \
        "$WAIT_PID" "$(date -u +%FT%TZ)" >>"$status_file"
fi

refresh_leaderboard() {
    "$PY" - "$OUT_ROOT" "$REF_RUNA_SUMMARY" <<'PYEOF'
import json, os, sys
from pathlib import Path

root = Path(sys.argv[1])
ref = Path(sys.argv[2])
entries = []

def extract(name, path):
    s = json.loads(path.read_text())
    wm = s["physical_audit"]["wm"]
    md = s["physical_audit"]["md"]
    wm_vacf = wm["vacf"]["correlation"][0]
    md_vacf = md["vacf"]["correlation"][0]
    cfg = s.get("config", {})
    return dict(
        name=name,
        arm=s.get("arm"),
        updates=s.get("updates"),
        hidden=cfg.get("hidden"),
        cutoff=cfg.get("cutoff"),
        substeps=cfg.get("substeps"),
        max_h=cfg.get("max_h"),
        fork_every=s.get("fork_every"),
        fork_batch=s.get("fork_batch"),
        probe_substeps=s.get("probe_substeps"),
        proto_tangents=s.get("proto_tangents"),
        disp_mean_rmse_pct=round(s["disp_mean_rmse_pct"], 3),
        vel_mean_rmse_pct=round(s["vel_mean_rmse_pct"], 3),
        wm_disp_spread_pct=round(s["wm_disp_spread_pct"], 4),
        md_disp_spread_pct=round(s["md_disp_spread_pct"], 4),
        wm_vel_spread_pct=round(s["wm_vel_spread_pct"], 4),
        md_vel_spread_pct=round(s["md_vel_spread_pct"], 4),
        vacf_01ps_rel_err_pct=round(100.0 * abs(wm_vacf - md_vacf) / abs(md_vacf), 2),
        D_future_heldout=s.get("D_future_heldout"),
        D_future_null=s.get("D_future_null"),
        p10_96ps=round(s["p10_96ps"], 4),
        t10_med_ps=s.get("t10_med_ps"),
        md_t10_med_ps=s["md"].get("t10_med_ps"),
        atom_mae_pct=round(s["atom_mae_pct"], 3),
        box_ratio_96ps=round(s["box_ratio_96ps"], 5),
        md_box_ratio_96ps=round(md["box_A"]["ratio_96ps"], 5),
        rmsd_96ps_A=round(s["rmsd_96ps_A"], 3),
        md_rmsd_96ps_A=round(md["transport"]["msd_A2"][-1] ** 0.5, 3),
        T_drift_pct=round(s["T_drift_pct"], 4),
        u065=s.get("u065"),
        total_mdl_bits=round(s.get("mdl", {}).get("total_bits", 0.0), 1),
        summary_path=str(path),
    )

if ref.is_file():
    entries.append(extract("ref_runA_h6_k10_nocage", ref))
for sub in sorted(root.glob("s3_*/summary.json")):
    entries.append(extract(sub.parent.name, sub))

# Composite OTP quality score (lower error = higher rank; pure trajectory arms ranked first, greybox marked ceiling)
for e in entries:
    spread_err = abs(e["wm_disp_spread_pct"] - e["md_disp_spread_pct"]) / max(1e-6, e["md_disp_spread_pct"]) * 100.0
    box_err = abs(e["box_ratio_96ps"] - e["md_box_ratio_96ps"]) * 1000.0
    e["composite_otp_error"] = round(
        0.30 * e["disp_mean_rmse_pct"]
        + 0.20 * e["vel_mean_rmse_pct"]
        + 0.15 * e["atom_mae_pct"]
        + 0.15 * (1.0 - e["p10_96ps"]) * 100.0
        + 0.10 * spread_err
        + 0.10 * box_err,
        3,
    )

traj_best = sorted([e for e in entries if e["arm"] != "greybox"], key=lambda x: x["composite_otp_error"])
payload = dict(
    best_trajectory_otp=traj_best[0]["name"] if traj_best else None,
    completed_runs=len(entries),
    ranked_trajectory_otps=traj_best,
    all_entries=entries,
)
(root / "stage3_best_otp_leaderboard.json").write_text(json.dumps(payload, indent=2) + "\n")
PYEOF
}

run_otp() {
    local name=$1 start=$SECONDS status
    shift
    local sentinel=$OUT_ROOT/$name/summary.json
    local log=$OUT_ROOT/logs/$name.log
    if [[ -s "$sentinel" ]]; then
        status=skipped
    elif "${ddp[@]}" -m tools.liquid.v83_experiment run-clean476 \
        --bank "$CLEAN476_BANK" --out "$OUT_ROOT/$name" \
        --seed 42 --no-multi-fidelity --strain-probe 0.0 "$@" >>"$log" 2>&1 && [[ -s "$sentinel" ]]; then
        status=ok
    else
        status=failed
        failed=1
        printf 'Step failed or missing output %s\n' "$sentinel" >>"$log"
    fi
    printf '{"step":"%s","status":"%s","elapsed_s":%d,"timestamp":"%s"}\n' \
        "$name" "$status" "$((SECONDS-start))" "$(date -u +%FT%TZ)" >>"$status_file"
    refresh_leaderboard || true
}

# 1. Clean baseline isolating _cage_ratio spread fix on exact Run A (H=6, K=10, hidden=96, cutoff=2.05)
run_otp s3_otp1_cageratio_h6_k10 \
    --arm raw --hidden 96 --cutoff 2.05 --max-neighbors 80 \
    --substeps 10 --skin-rebuild 3 --probe-substeps 2 --max-h 6 \
    --fork-every 2 --fork-batch 12 --batch 192 --micro-batch 64 --updates 200

# 2. Fast high-capacity + Full EAM 3rd-shell cutoff (2.28) at K=10 (~70 min, direct test of capacity + full cutoff vs Run A)
run_otp s3_otp2_wide_c228_k10 \
    --arm raw --hidden 160 --cutoff 2.28 --max-neighbors 104 \
    --substeps 10 --skin-rebuild 3 --probe-substeps 2 --max-h 6 \
    --fork-every 2 --fork-batch 18 --batch 192 --micro-batch 32 --updates 220

# 3. High-capacity + Full EAM cutoff (2.28) + K=20 (5 fs Verlet) + 20fs/100fs live MD forks
run_otp s3_otp3_wide_c228_k20 \
    --arm raw --hidden 160 --cutoff 2.28 --max-neighbors 104 \
    --substeps 20 --skin-rebuild 4 --probe-substeps 4 --max-h 6 \
    --fork-every 2 --fork-batch 18 --batch 192 --micro-batch 32 --updates 200

# 4. Long 1.0 ps (H=10) multi-step rollout horizon on wide full-cutoff operator (box_ratio, MSD & nucleation growth)
run_otp s3_otp4_wide_c228_horizon10 \
    --arm raw --hidden 160 --cutoff 2.28 --max-neighbors 104 \
    --substeps 10 --skin-rebuild 3 --probe-substeps 2 --max-h 10 \
    --fork-every 2 --fork-batch 18 --batch 192 --micro-batch 32 --updates 200

# 5. Wide full-cutoff operator + 6.4 ps WM->MD Continuation Value guidance
run_otp s3_otp5_wide_c228_cont \
    --arm cont --cont-every 8 --hidden 160 --cutoff 2.28 --max-neighbors 104 \
    --substeps 10 --skin-rebuild 3 --probe-substeps 2 --max-h 6 \
    --fork-every 2 --fork-batch 18 --batch 192 --micro-batch 32 --updates 200

# 6. Architectural Upper-Bound Ceiling: Greybox (Forces + PE + Virial) on identical wide K=20 cutoff=2.28 operator
run_otp s3_otp6_wide_c228_k20_greybox_ceiling \
    --arm greybox --cont-every 8 --hidden 160 --cutoff 2.28 --max-neighbors 104 \
    --substeps 20 --skin-rebuild 4 --probe-substeps 4 --max-h 6 \
    --fork-every 2 --fork-batch 18 --batch 192 --micro-batch 32 --updates 200

exit "$failed"
