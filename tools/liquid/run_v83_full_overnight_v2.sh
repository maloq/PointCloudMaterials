#!/usr/bin/env bash
# Master Autonomous Overnight Pipeline v2 (3x H200 DDP):
# Block 1: Push OTP scaling & piecewise specialization even further (MoE-4, Piecewise-3 Viterbi,
#          Ultra-Wide hidden=256 cutoff=2.48, Ultra-Wide 6-Expert MoE, Wide Continuation).
# Block 2: Automatically select the best scaled architecture and run Multi-Temperature Al (40-1100 K)
#          (Sparse-8T, All-16T Continuation, MultiLaw rank=8 mod_gain=4.0, Hypothesis Pareto & TTT24).
# Block 3: Run Multi-Material (Al + Ni + Fe, 40-2100 K) with the winning scaled architecture + rank=8 mod_gain=4.0
#          (SingleLaw, MultiLaw w/ Memory, MultiLaw No-Memory disentangled z_law, Pareto sweeps,
#          Unseen BCC Fe discovery, and N=8192 TTT88 zero-shot scale transfer across Al, Ni, Fe).
# Block 4: Morning bonus architectural ceilings (Ultra-Wide Greybox ceiling & K=20 5fs Verlet).
set -uo pipefail

PY=${PY:-/root/wildfires-h200-env/bin/python}
REPO=${REPO:-/data/materials_rev_20261209/runs/liquid_v4}
HYP_ROOT=${1:-/data/liquid_v4_al_v2/v83_hypotheses}
S3_ROOT=$HYP_ROOT/stage3_best_otp
P2_ROOT=$HYP_ROOT/scaled_v2_overnight
BANKS=$HYP_ROOT/banks

CLEAN476_BANK=${CLEAN476_BANK:-/data/liquid_v4_al_v2/v82_clean_study/banks/clean476_n2048.pt}
MULTITEMP_AL_BANK=${MULTITEMP_AL_BANK:-/data/liquid_v4_al_v2/v821_overnight/banks/multitemp_al_n2048.pt}
DISCOVERY_BANK=${DISCOVERY_BANK:-/data/liquid_v4_al_v2/v821_overnight/banks/discovery_alnife_n1024.pt}
TTT88_ROOT=${TTT88_ROOT:-/data/liquid_v4_al_v2/ttt88_bench}
REF_RUNA_SUMMARY=${REF_RUNA_SUMMARY:-/data/liquid_v4_al_v2/v83_k10_b192/clean476_raw_s42/summary.json}

export OMP_NUM_THREADS=8 TORCHINDUCTOR_COMPILE_THREADS=8 PYTHONUNBUFFERED=1

cd "$REPO" || exit 1
mkdir -p "$S3_ROOT/logs" "$P2_ROOT/logs" || exit 1
status_file=$P2_ROOT/overnight_v2_status.jsonl
failed=0
ddp=("$PY" -m torch.distributed.run --standalone --nproc_per_node=3)
hyp=("$PY" -m tools.liquid.v83_hypotheses)
parallel_hyp=("${ddp[@]}" -m tools.liquid.v83_hypotheses)

refresh_leaderboard() {
    "$PY" - "$S3_ROOT" "$REF_RUNA_SUMMARY" <<'PYEOF'
import json, sys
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
    pw = s.get("piecewise_meta", {})
    return dict(
        name=name,
        version=s.get("version"),
        arm=s.get("arm"),
        updates=s.get("updates"),
        hidden=cfg.get("hidden"),
        cutoff=cfg.get("cutoff"),
        max_neighbors=cfg.get("max_neighbors", 80),
        substeps=cfg.get("substeps"),
        max_h=cfg.get("max_h"),
        experts=cfg.get("experts", 1),
        num_specialists=pw.get("num_specialists", 1),
        mean_switches_per_96ps=pw.get("mean_switches_per_96ps"),
        router_accuracy=pw.get("router_accuracy"),
        fork_every=s.get("fork_every"),
        fork_batch=s.get("fork_batch"),
        probe_substeps=s.get("probe_substeps"),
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
        ckpt_path=str(path.parent / "checkpoint.pt"),
    )

if ref.is_file():
    entries.append(extract("ref_runA_h6_k10_nocage", ref))
for sub in sorted(root.glob("s3_*/summary.json")):
    entries.append(extract(sub.parent.name, sub))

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

refresh_master_report() {
    "$PY" - "$S3_ROOT" "$P2_ROOT" <<'PYEOF'
import json, sys
from pathlib import Path

s3 = Path(sys.argv[1])
p2 = Path(sys.argv[2])
report = {"timestamp_note": "Auto-updated after every completed stage"}
lb = s3 / "stage3_best_otp_leaderboard.json"
if lb.is_file():
    report["block1_otp_leaderboard"] = json.loads(lb.read_text())
choice = p2 / "selected_best_arch.json"
if choice.is_file():
    report["selected_architecture"] = json.loads(choice.read_text())
al24 = p2 / "p2_al_eval_all24" / "stage1_al_summary.json"
if al24.is_file():
    d = json.loads(al24.read_text())
    report["block2_al_24temp_summary"] = {
        k: {
            "total_mdl_bits": v.get("total_mdl_bits"),
            "overall": v.get("overall"),
            "unseen": v.get("unseen"),
            "nose": v.get("nose"),
        }
        for k, v in d.get("arms", {}).items() if "overall" in v
    }
al_par = p2 / "p2_al_opt_hypotheses" / "hypotheses_pareto.json"
if al_par.is_file():
    s = json.loads(al_par.read_text())
    report["block2_al_pareto"] = {"tables": s.get("tables"), "pareto_count": len(s.get("pareto", []))}
disc = {}
for name in ("p2_disc_best_singlelaw", "p2_disc_best_multilaw_mem", "p2_disc_best_multilaw_nomem"):
    for fn in ("discovery_summary.json", "train_summary.json"):
        fp = p2 / name / fn
        if fp.is_file():
            s = json.loads(fp.read_text())
            disc[name] = {k: s.get(k) for k in ("mdl", "centroid_purity", "centroid_accuracy", "variance_ratio", "G_causal", "err_true", "err_shuffled")}
for name in ("p2_disc_opt_pareto_mem", "p2_disc_opt_pareto_nomem"):
    fp = p2 / name / "hypotheses_pareto.json"
    if fp.is_file():
        s = json.loads(fp.read_text())
        disc[name] = {"tables": s.get("tables"), "pareto_count": len(s.get("pareto", [])),
                      "max_G_causal": max((r.get("G_causal_raw") or 0.0) for r in s.get("rows", [{}]))}
fe_p = p2 / "p2_eval_novel_fe" / "novel_fe_discovery.json"
if fe_p.is_file():
    disc["novel_fe_discovery"] = json.loads(fe_p.read_text())
ttt88 = {}
for fp in sorted((p2 / "p2_ttt88_scale8192").glob("*.json")) if (p2 / "p2_ttt88_scale8192").is_dir() else []:
    ttt88[fp.stem] = json.loads(fp.read_text())
report["block3_multimaterial_discovery"] = disc
report["block3_ttt88_scale8192"] = ttt88
(p2 / "morning_v2_master_summary.json").write_text(json.dumps(report, indent=2) + "\n")
PYEOF
}

run_step() {
    local log_dir=$1 name=$2 sentinel=$3 start=$SECONDS status
    shift 3
    local log=$log_dir/$name.log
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
    refresh_leaderboard || true
    refresh_master_report || true
    [[ $status != failed ]]
}

run_otp() {
    local module=$1 name=$2
    shift 2
    run_step "$S3_ROOT/logs" "$name" "$S3_ROOT/$name/summary.json" \
        "${ddp[@]}" -m "$module" run-clean476 \
        --bank "$CLEAN476_BANK" --out "$S3_ROOT/$name" \
        --seed 42 --no-multi-fidelity --strain-probe 0.0 "$@"
}

wait_jobs() {
    local pid
    for pid in "$@"; do
        wait "$pid" || failed=1
    done
}

# ==============================================================================
# BLOCK 1: CLEAN-476 Ultra-Scaled & Piecewise-Specialized Best-OTP Search
# ==============================================================================
run_otp tools.liquid.v83_experiment s3_otp1_cageratio_h6_k10 \
    --arm raw --hidden 96 --cutoff 2.05 --max-neighbors 80 \
    --substeps 10 --skin-rebuild 3 --probe-substeps 2 --max-h 6 \
    --fork-every 2 --fork-batch 12 --batch 192 --micro-batch 64 --updates 200

run_otp tools.liquid.v83_experiment s3_otp2_wide_c228_k10 \
    --arm raw --hidden 160 --cutoff 2.28 --max-neighbors 104 \
    --substeps 10 --skin-rebuild 3 --probe-substeps 2 --max-h 6 \
    --fork-every 2 --fork-batch 18 --batch 192 --micro-batch 32 --updates 220

run_otp tools.liquid.v83_experiment s3_otp_moe4_wide_c228_k10 \
    --arm raw --experts 4 --hidden 160 --cutoff 2.28 --max-neighbors 104 \
    --substeps 10 --skin-rebuild 3 --probe-substeps 2 --max-h 6 \
    --fork-every 2 --fork-batch 18 --batch 192 --micro-batch 32 --updates 220

run_otp tools.liquid.v83_piecewise_otp s3_otp_piecewise3_viterbi_c228_k10 \
    --arm raw --num-specialists 3 --hidden 144 --cutoff 2.28 --max-neighbors 104 \
    --substeps 10 --skin-rebuild 3 --probe-substeps 2 --max-h 6 \
    --fork-every 2 --fork-batch 18 --batch 192 --micro-batch 32 --updates 200

# Ultra-Wide Monolithic: hidden=256 (~1M params) + Full 4th-shell EAM cutoff=2.48 (max_neighbors=128)
run_otp tools.liquid.v83_experiment s3_otp_ultra_h256_c248_k10 \
    --arm raw --hidden 256 --cutoff 2.48 --max-neighbors 128 \
    --substeps 10 --skin-rebuild 3 --probe-substeps 2 --max-h 6 \
    --fork-every 2 --fork-batch 18 --batch 192 --micro-batch 16 --updates 220

# Ultra-Wide + 6-Expert Symmetric MoE: hidden=256, cutoff=2.48, experts=6
run_otp tools.liquid.v83_experiment s3_otp_ultra_moe6_h256_c248_k10 \
    --arm raw --experts 6 --hidden 256 --cutoff 2.48 --max-neighbors 128 \
    --substeps 10 --skin-rebuild 3 --probe-substeps 2 --max-h 6 \
    --fork-every 2 --fork-batch 18 --batch 192 --micro-batch 16 --updates 200

# Wide Full-Cutoff + 6.4 ps WM->MD Continuation Value Guidance
run_otp tools.liquid.v83_experiment s3_otp_wide_c228_cont \
    --arm cont --cont-every 8 --hidden 160 --cutoff 2.28 --max-neighbors 104 \
    --substeps 10 --skin-rebuild 3 --probe-substeps 2 --max-h 6 \
    --fork-every 2 --fork-batch 18 --batch 192 --micro-batch 32 --updates 200

# ==============================================================================
# AUTOMATIC WINNER SELECTION FOR BLOCKS 2 & 3 (Multi-Temp & Multi-Material)
# ==============================================================================
"$PY" - "$S3_ROOT/stage3_best_otp_leaderboard.json" "$P2_ROOT/selected_best_arch.json" <<'PYEOF'
import json, sys
from pathlib import Path

lb = json.loads(Path(sys.argv[1]).read_text())
ranked = lb["ranked_trajectory_otps"]
overall_best = ranked[0]
# For ModulatedLinear multi-temp / multi-material operators, pick the #1 single/MoE PhaseOperator
single_op_candidates = [e for e in ranked if e.get("num_specialists", 1) == 1 and e.get("hidden", 96) >= 160]
best_op = single_op_candidates[0] if single_op_candidates else overall_best

hid = int(best_op["hidden"])
cut = float(best_op["cutoff"])
nbrs = int(best_op.get("max_neighbors") or (128 if cut >= 2.4 else 104))
exp = int(best_op.get("experts", 1))
micro_2048 = 16 if (hid >= 224 or exp >= 5) else 24 if (hid >= 160 and exp > 1) else 32
micro_1024 = min(64, 2 * micro_2048)

choice = dict(
    overall_best_otp_name=overall_best["name"],
    overall_best_otp_ckpt=overall_best["ckpt_path"],
    overall_best_otp_disp_rmse=overall_best["disp_mean_rmse_pct"],
    selected_backbone_from=best_op["name"],
    hidden=hid,
    cutoff=cut,
    max_neighbors=nbrs,
    experts=exp,
    micro_2048=micro_2048,
    micro_1024=micro_1024,
)
Path(sys.argv[2]).write_text(json.dumps(choice, indent=2) + "\n")
print("SELECTED ARCHITECTURE:", json.dumps(choice))
PYEOF

read -r BEST_OTP_CKPT BEST_HID BEST_CUT BEST_NBRS BEST_EXP MICRO_2048 MICRO_1024 < <(
    "$PY" -c '
import json, sys
c = json.load(open(sys.argv[1]))
print(c["overall_best_otp_ckpt"], c["hidden"], c["cutoff"], c["max_neighbors"], c["experts"], c["micro_2048"], c["micro_1024"])
' "$P2_ROOT/selected_best_arch.json"
)

common_best=(--seed 42 --no-multi-fidelity --strain-probe 0.0 --max-h 6 --substeps 10 --skin-rebuild 3
             --probe-substeps 2 --hidden "$BEST_HID" --cutoff "$BEST_CUT" --max-neighbors "$BEST_NBRS"
             --experts "$BEST_EXP" --batch 192 --fork-every 2 --fork-batch 18)

# ==============================================================================
# BLOCK 2: Scaled Multi-Temperature Al (40-1100 K) & 24-Temp 96ps TTT
# ==============================================================================
sparse=$BANKS/al_sparse8t_n2048.pt
test24=$BANKS/al_test24_n2048.pt

run_step "$P2_ROOT/logs" p2_al_sparse8t_best "$P2_ROOT/p2_al_sparse8t_best/train_summary.json" \
    "${ddp[@]}" -m tools.liquid.v83_experiment run-multitemp \
    --bank "$sparse" --out "$P2_ROOT/p2_al_sparse8t_best" \
    "${common_best[@]}" --arm raw --no-multi-law --micro-batch "$MICRO_2048" --updates 200

run_step "$P2_ROOT/logs" p2_al_all16t_best_cont "$P2_ROOT/p2_al_all16t_best_cont/train_summary.json" \
    "${ddp[@]}" -m tools.liquid.v83_experiment run-multitemp \
    --bank "$MULTITEMP_AL_BANK" --out "$P2_ROOT/p2_al_all16t_best_cont" \
    "${common_best[@]}" --arm cont --cont-every 8 --no-multi-law --micro-batch "$MICRO_2048" --updates 200

run_step "$P2_ROOT/logs" p2_al_multilaw_best "$P2_ROOT/p2_al_multilaw_best/train_summary.json" \
    "${ddp[@]}" -m tools.liquid.v83_experiment run-multitemp \
    --bank "$MULTITEMP_AL_BANK" --out "$P2_ROOT/p2_al_multilaw_best" \
    "${common_best[@]}" --arm raw --multi-law --rank 8 --mod-gain 4.0 --mdl-beta 0.001 \
    --micro-batch "$MICRO_2048" --updates 180

run_step "$P2_ROOT/logs" p2_al_opt_hypotheses "$P2_ROOT/p2_al_opt_hypotheses/hypotheses_pareto.json" \
    "${parallel_hyp[@]}" optimize-hypotheses \
    --ckpt "$P2_ROOT/p2_al_multilaw_best/checkpoint.pt" \
    --train-bank "$MULTITEMP_AL_BANK" --eval-bank "$test24" \
    --out "$P2_ROOT/p2_al_opt_hypotheses" --opt-steps 30 --probe-steps 20 --eval-batch 32

al_multi=$P2_ROOT/p2_al_multilaw_best/checkpoint.pt
al_table=$P2_ROOT/p2_al_opt_hypotheses/hypotheses_opt.pt
al_arms=(
    "best_otp476=$BEST_OTP_CKPT:otp"
    "sparse8t_best=$P2_ROOT/p2_al_sparse8t_best/checkpoint.pt:otp"
    "all16t_best_cont=$P2_ROOT/p2_al_all16t_best_cont/checkpoint.pt:otp"
    "all16t_multilaw_enc=$al_multi:encoder"
    "all16t_multilaw_k1=$al_multi:$al_table:k1"
    "all16t_multilaw_kmax=$al_multi:$al_table:kmax"
)
run_step "$P2_ROOT/logs" p2_al_eval_all24 "$P2_ROOT/p2_al_eval_all24/stage1_al_summary.json" \
    "${parallel_hyp[@]}" eval-stage1-al \
    --test-bank "$test24" --out "$P2_ROOT/p2_al_eval_all24" --draws 2 --arms "${al_arms[@]}"

# ==============================================================================
# BLOCK 3: Scaled Multi-Material (Al + Ni + Fe, 40-2100 K) & Unseen BCC Fe Discovery
# ==============================================================================
novel=$BANKS/alnife_leave_out_fe_n1024.pt

run_step "$P2_ROOT/logs" p2_disc_best_singlelaw "$P2_ROOT/p2_disc_best_singlelaw/train_summary.json" \
    "${ddp[@]}" -m tools.liquid.v83_experiment run-discovery \
    --bank "$DISCOVERY_BANK" --out "$P2_ROOT/p2_disc_best_singlelaw" \
    "${common_best[@]}" --arm raw --no-multi-law --micro-batch "$MICRO_1024" --updates 200

run_step "$P2_ROOT/logs" p2_disc_best_multilaw_mem "$P2_ROOT/p2_disc_best_multilaw_mem/discovery_summary.json" \
    "${ddp[@]}" -m tools.liquid.v83_experiment run-discovery \
    --bank "$DISCOVERY_BANK" --out "$P2_ROOT/p2_disc_best_multilaw_mem" \
    "${common_best[@]}" --arm raw --multi-law --rank 8 --mod-gain 4.0 --mdl-beta 0.002 \
    --micro-batch "$MICRO_1024" --updates 220

# No-memory variant removes the 17-frame s.m shortcut so material identity flows 100% through z_law!
run_step "$P2_ROOT/logs" p2_disc_best_multilaw_nomem "$P2_ROOT/p2_disc_best_multilaw_nomem/discovery_summary.json" \
    "${ddp[@]}" -m tools.liquid.v83_experiment run-discovery \
    --bank "$DISCOVERY_BANK" --out "$P2_ROOT/p2_disc_best_multilaw_nomem" \
    "${common_best[@]}" --arm raw --no-memory --multi-law --rank 8 --mod-gain 4.0 --mdl-beta 0.002 \
    --micro-batch "$MICRO_1024" --updates 220

run_step "$P2_ROOT/logs" p2_disc_opt_pareto_mem "$P2_ROOT/p2_disc_opt_pareto_mem/hypotheses_pareto.json" \
    "${parallel_hyp[@]}" optimize-hypotheses \
    --ckpt "$P2_ROOT/p2_disc_best_multilaw_mem/checkpoint.pt" \
    --train-bank "$DISCOVERY_BANK" --out "$P2_ROOT/p2_disc_opt_pareto_mem" \
    --opt-steps 30 --probe-steps 20 --eval-batch 32

run_step "$P2_ROOT/logs" p2_disc_opt_pareto_nomem "$P2_ROOT/p2_disc_opt_pareto_nomem/hypotheses_pareto.json" \
    "${parallel_hyp[@]}" optimize-hypotheses \
    --ckpt "$P2_ROOT/p2_disc_best_multilaw_nomem/checkpoint.pt" \
    --train-bank "$DISCOVERY_BANK" --out "$P2_ROOT/p2_disc_opt_pareto_nomem" \
    --opt-steps 30 --probe-steps 20 --eval-batch 32

run_step "$P2_ROOT/logs" p2_novel_leave_out_fe_best "$P2_ROOT/p2_novel_leave_out_fe_best/discovery_summary.json" \
    "${ddp[@]}" -m tools.liquid.v83_experiment run-discovery \
    --bank "$novel" --out "$P2_ROOT/p2_novel_leave_out_fe_best" \
    "${common_best[@]}" --arm raw --multi-law --rank 8 --mod-gain 4.0 --mdl-beta 0.002 \
    --micro-batch "$MICRO_1024" --updates 180

run_step "$P2_ROOT/logs" p2_eval_novel_fe "$P2_ROOT/p2_eval_novel_fe/novel_fe_discovery.json" \
    "${hyp[@]}" eval-novel-fe \
    --bank "$novel" --ckpt "$P2_ROOT/p2_novel_leave_out_fe_best/checkpoint.pt" \
    --out "$P2_ROOT/p2_eval_novel_fe" --eval-batch 32 --gpu 0

# Parallel 3-GPU Zero-Shot N=8192 Scale Transfer (TTT88)
mkdir -p "$P2_ROOT/p2_ttt88_scale8192"
ttt_dir=$P2_ROOT/p2_ttt88_scale8192
run_step "$P2_ROOT/logs" p2_ttt88_disc_Al "$ttt_dir/disc_mem_Al.json" "${hyp[@]}" eval-ttt88 \
    --ckpt "$P2_ROOT/p2_disc_best_multilaw_mem/checkpoint.pt" --bench-root "$TTT88_ROOT" --material Al \
    --gpu 0 --stride 2 --reps 4 --out-csv "$ttt_dir/disc_mem_Al.csv" --out-json "$ttt_dir/disc_mem_Al.json" &
j1=$!
run_step "$P2_ROOT/logs" p2_ttt88_disc_Ni "$ttt_dir/disc_mem_Ni.json" "${hyp[@]}" eval-ttt88 \
    --ckpt "$P2_ROOT/p2_disc_best_multilaw_mem/checkpoint.pt" --bench-root "$TTT88_ROOT" --material Ni \
    --gpu 1 --stride 2 --reps 4 --out-csv "$ttt_dir/disc_mem_Ni.csv" --out-json "$ttt_dir/disc_mem_Ni.json" &
j2=$!
run_step "$P2_ROOT/logs" p2_ttt88_disc_Fe "$ttt_dir/disc_mem_Fe.json" "${hyp[@]}" eval-ttt88 \
    --ckpt "$P2_ROOT/p2_disc_best_multilaw_mem/checkpoint.pt" --bench-root "$TTT88_ROOT" --material Fe \
    --gpu 2 --stride 2 --reps 4 --out-csv "$ttt_dir/disc_mem_Fe.csv" --out-json "$ttt_dir/disc_mem_Fe.json" &
wait_jobs "$j1" "$j2" "$!"

run_step "$P2_ROOT/logs" p2_ttt88_al16_cont "$ttt_dir/al16_cont_Al.json" "${hyp[@]}" eval-ttt88 \
    --ckpt "$P2_ROOT/p2_al_all16t_best_cont/checkpoint.pt" --bench-root "$TTT88_ROOT" --material Al \
    --gpu 0 --stride 2 --reps 4 --out-csv "$ttt_dir/al16_cont_Al.csv" --out-json "$ttt_dir/al16_cont_Al.json" &
j3=$!
run_step "$P2_ROOT/logs" p2_ttt88_best_otp "$ttt_dir/best_otp_Al.json" "${hyp[@]}" eval-ttt88 \
    --ckpt "$BEST_OTP_CKPT" --bench-root "$TTT88_ROOT" --material Al \
    --gpu 1 --stride 2 --reps 4 --out-csv "$ttt_dir/best_otp_Al.csv" --out-json "$ttt_dir/best_otp_Al.json" &
wait_jobs "$j3" "$!"

# ==============================================================================
# BLOCK 4: Bonus Morning Architectural Ceilings (Ultra-Wide Greybox & K=20 5fs Verlet)
# ==============================================================================
run_otp tools.liquid.v83_experiment s3_otp_ultra_h256_c248_greybox_ceiling \
    --arm greybox --cont-every 8 --hidden 256 --cutoff 2.48 --max-neighbors 128 \
    --substeps 10 --skin-rebuild 3 --probe-substeps 2 --max-h 6 \
    --fork-every 2 --fork-batch 18 --batch 192 --micro-batch 16 --updates 180

run_otp tools.liquid.v83_experiment s3_otp3_wide_c228_k20 \
    --arm raw --hidden 160 --cutoff 2.28 --max-neighbors 104 \
    --substeps 20 --skin-rebuild 4 --probe-substeps 4 --max-h 6 \
    --fork-every 2 --fork-batch 18 --batch 192 --micro-batch 32 --updates 200

refresh_master_report || true
exit "$failed"
