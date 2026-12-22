#!/usr/bin/env bash
# G25 (LOG.md), issue #6 step 2: a per-user quality-knob allocator. Each user declares a quality floor (the authors'
# psnr_novel, dB); the server picks a depth model and a keyframe rate per user from the cost table (G23) and the
# quality table (G24), admitting users in arrival order while the load fits 0.89 GPU s per s (G16's boundary).
# How many users does it serve against one configuration for everyone, and do the admitted users meet the 1 s SLO
# on the real server? Exploratory lane.
#
# Setup (this branch): bench/allocator.py (stdlib, no GPU) builds the profile {(model, gap): cost, quality} from
# G23's metrics (median back-to-back service per model) and G24's (psnr_novel per model and gap on the 24 val
# sequences every gap covers), and allocates with one of five policies:
#   fixed          the report's configuration for all, ViT-L at one keyframe per second, floors ignored;
#   single         one configuration for all, the cheapest meeting the highest offered floor (issue #6's baseline);
#   per-user       each user's cheapest configuration meeting its own floor;
#   per-user-rate, per-user-model   per-user with one knob only (depth model fixed at ViT-L, or rate at 1 per s).
# bench/capacity.py --plan runs each admitted user with its own depth model and keyframe period (batch 1; one depth
# graph per model). The quality a user gets is the table's (offline DAVIS val means), not measured per run.
# Floors: three classes in arrival order high, mid, low, repeated: 20.7, 18.1 and 16.7 dB, which ViT-L meets at 2,
# 1 and 0.5 keyframes per second (20.76, 18.14, 16.75 on the 24 sequences).
# Offered N in 12, 24, 36. Every (policy, N) plan is run on the server at G16's protocol (60 s, phases staggered,
# 3 warm-ups, compile off, OptD with pinned frames as G23), 2 repeats; a run passes when every admitted user meets
# p95 <= 1 s with every keyframe served and no OOM.
# Bug checks (exit 3): probes/plan_check.py (no GPU: per-user periods, counts and ready lines); a GPU dry run with a
# 2-user plan mixing ViT-L and ViT-S (both models' depth graphs replay); every timed run's ready lines carry its plan.
# Known when this header was written: G16-G24 and the allocator's decisions below, which are deterministic given the
# two metrics files (computed before the registration, the plans' admissions are not results of the server):
#   offered 12: fixed 12 admitted (8 meet their floor), single 11, per-user 12, per-user-rate 12, per-user-model 8;
#   offered 24: fixed 14 (9), single 11, per-user 19, per-user-rate 13, per-user-model 16;
#   offered 36: fixed 14 (9), single 11, per-user 19, per-user-rate 13, per-user-model 22 (no high-floor user).
# Frozen while this runs: bench/capacity.py, bench/allocator.py, bench/sweep_lib.sh, probes/plan_check.py, this file.
#
# Registered in plan mode (approved 2026-11-30) (estimates):
#   P1 the allocator's admissions are those listed above (a check of the code, not of the server).
#   P2 every admitted user meets the SLO in every run (all policies, all N, both repeats). Refuted if any per-user
#      or single run fails: the cost table and the 0.89 margin would not hold for mixed rates.
#   P3 worst p95 in the per-user runs at offered 24 and 36 (load 0.885): 0.04-0.30 s.
#   P4 each run's measured updates per second equals its plan's keyframe rate (sum of 1 / period) within 1%.
#   P5 per-user serves 19 users meeting their floors at offered 24 and 36, against 11 for single and 9 for fixed,
#      with all three classes admitted (6-7 each). Refuted if a per-user run fails the SLO (then its users do not count).
#
# Usage: bash experiments/capacity/run_G25_per-user-knobs.sh           (resumable)
#        bash experiments/capacity/run_G25_per-user-knobs.sh metrics   (re-derive outputs/capacity/G25/metrics.json)
set -u
cd "$(dirname "$0")/../.."
PY=python3
OUT=${G25_OUT:-outputs/capacity/G25}
G23_METRICS=$(realpath "${G23_METRICS:-outputs/capacity/G23/metrics.json}")
G24_METRICS=$(realpath "${G24_METRICS:-outputs/capacity/G24/metrics.json}")
. bench/sweep_lib.sh
OPTD="--batch 1 --cache --bf16 --nosync --no-checkpointing --graphs --depth-bf16 --pinned-inputs"
COMMON=(--model streamsplat --no-compile)
POLICIES="fixed single per-user per-user-rate per-user-model"
OFFERED="12 24 36"
STREAMSPLAT=$(realpath third_party/StreamSplat)
mkdir -p "$OUT/checks" "$OUT/plans"

plans() {  # the floors and each policy's plan per offered N, and the allocator's summary
  for n in $OFFERED; do
    "$PY" -c 'import json, sys; n = int(sys.argv[1]); json.dump([(20.7, 18.1, 16.7)[i % 3] for i in range(n)], open(sys.argv[2], "w"))' \
      "$n" "$OUT/plans/floors_$n.json"
    for policy in $POLICIES; do
      "$PY" bench/allocator.py plan "$G23_METRICS" "$G24_METRICS" "$policy" "$OUT/plans/floors_$n.json" \
        "$OUT/plans/${policy}_$n.json" > "$OUT/plans/${policy}_$n.summary.json" || exit 1
    done
  done
}

check_runs() {  # check_runs <plan.json> <run-dir>: the ready lines carry the plan's depth model and period per user
  "$PY" - "$@" <<'EOF' || exit 3
import json, sys
from pathlib import Path
plan, run = json.load(open(sys.argv[1])), Path(sys.argv[2])
for rank, entry in enumerate(plan):
    ready = next(json.loads(line) for line in (run / f"user{rank}.jsonl").read_text().splitlines() if '"ready"' in line)
    if (ready["depth_model"], ready["period"]) != (entry["depth_model"], entry["period"]):
        sys.exit(f"{run}: user {rank} ran {ready['depth_model']} every {ready['period']} s, the plan says {entry}: a bug")
EOF
}

report() {
  "$PY" - "$OUT" "$OFFERED" "$POLICIES" <<'EOF'
import json, sys
from pathlib import Path
out, offered, policies = Path(sys.argv[1]), sys.argv[2].split(), sys.argv[3].split()
mean = lambda values: sum(values) / len(values) if values else None
classes = {20.7: "high", 18.1: "mid", 16.7: "low"}

def updates_per_s(run):
    rows = [json.loads(line) for log in sorted(run.glob("user*.jsonl")) for line in log.read_text().splitlines()]
    rows = [row for row in rows if row["event"] == "update"]
    return len(rows) / (max(row["end"] for row in rows) - min(row["start"] for row in rows)) if rows else None

metrics = {"points": {}}
for policy in policies:
    metrics["points"][policy] = {}
    for n in offered:
        plan = json.load(open(out / "plans" / f"{policy}_{n}.json"))
        allocation = json.load(open(out / "plans" / f"{policy}_{n}.summary.json"))
        planned_rate = sum(1 / entry["period"] for entry in plan)
        by_class = {name: sum(classes[entry["floor"]] == name for entry in plan) for name in ("high", "mid", "low")}
        entry = {"allocation": allocation, "admitted_by_class": by_class, "planned_updates_per_s": planned_rate, "runs": {}}
        for run in sorted((out / policy / f"n{n}").glob("r*")):
            if not (run / "summary.json").exists():
                continue
            summary = json.loads((run / "summary.json").read_text())
            users = summary["users"]
            rate = updates_per_s(run)
            entry["runs"][run.name] = {"pass": summary["all_meet_slo"] and not summary["foreign_procs"],
                                       "contaminated": bool(summary["foreign_procs"]),
                                       "lat_p95_worst": max(u["lat_p95"] or 99 for u in users),
                                       "short_users": sum(u["updates"] < u["expected"] for u in users),
                                       "svc_p50_mean": mean([u["svc_p50"] for u in users]), "updates_per_s": rate,
                                       "rate_over_plan": rate / planned_rate if rate else None,
                                       "gpu_util_mean": summary["gpu_util_mean"], "gpu_mem_mib_max": summary["gpu_mem_mib_max"]}
        metrics["points"][policy][n] = entry
(out / "metrics.json").write_text(json.dumps(metrics, indent=1))
print("policy N | admitted (meeting floor) | by class h/m/l | configs | load | pass | worst p95 (s) | updates/s over plan | util")
for policy in policies:
    for n, entry in metrics["points"][policy].items():
        a, runs = entry["allocation"], entry["runs"].values()
        print(f"{policy} {n} | {a['admitted']} ({a['admitted_meeting_floor']}) | {entry['admitted_by_class']['high']}/"
              f"{entry['admitted_by_class']['mid']}/{entry['admitted_by_class']['low']} | {','.join(a['configs'])} | {a['load']:.3f} | "
              f"{sum(r['pass'] for r in runs)}/{len(entry['runs'])} | {', '.join('%.3f' % r['lat_p95_worst'] for r in runs)} | "
              f"{', '.join('%.4f' % r['rate_over_plan'] for r in runs)} | {', '.join('%.0f' % r['gpu_util_mean'] for r in runs)}")
EOF
}

if [ "${1:-}" = metrics ]; then
  report
  exit
fi
check_no_mps
wait_free
idle=$(for i in 1 2 3 4 5 6 7 8 9 10; do nvidia-smi --query-gpu=clocks.sm --format=csv,noheader,nounits | head -1; sleep 1; done | sort -n | head -1)
if [ "$idle" -gt 1000 ]; then  # the lowest of 10 idle samples (G19); G16 ran at default clocks
  echo "the idle SM clock is $idle MHz: the clocks look locked (sudo nvidia-smi -rgc resets them)"; exit 1
fi
plans

# bug checks
if [ ! -f "$OUT/checks/checks.ok" ]; then
  docker run --rm --network none --user "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONPATH="$STREAMSPLAT" -w "$PWD" \
    -v "$PWD:$PWD:ro" -v "$STREAMSPLAT:$STREAMSPLAT:ro" streamsplat:5d686e9 python probes/plan_check.py > "$OUT/checks/plan.log" 2>&1
  grep -q PLAN_OK "$OUT/checks/plan.log" || { echo "the plan check failed: a bug; read $OUT/checks/plan.log"; exit 3; }
  echo '[{"depth_model": "vitl", "period": 1.0}, {"depth_model": "vits", "period": 1.0}]' > "$OUT/checks/mixed_plan.json"
  rm -rf "$OUT/checks/mixed-dry"
  "$PY" -B bench/capacity.py sweep "${COMMON[@]}" $OPTD --plan "$OUT/checks/mixed_plan.json" --dry-run \
    --run-dir "$OUT/checks/mixed-dry" > "$OUT/checks/mixed-dry.out" 2>&1
  grep -q "dry run OK" "$OUT/checks/mixed-dry.out" || { echo "the mixed-model dry run failed: a bug; read $OUT/checks/mixed-dry.out"; exit 3; }
  check_runs "$OUT/checks/mixed_plan.json" "$OUT/checks/mixed-dry"
  touch "$OUT/checks/checks.ok"
fi

for n in $OFFERED; do
  for rep in 1 2; do
    for policy in $POLICIES; do
      plan=$OUT/plans/${policy}_$n.json
      users=$("$PY" -c 'import json, sys; print(len(json.load(open(sys.argv[1]))))' "$plan")
      run=$OUT/$policy/n$n/r$rep
      measure "$run" contaminated "${COMMON[@]}" --n "$users" --plan "$plan" --period 1 --slo 1 --duration 60 \
        --warmup 3 $OPTD || exit 1
      check_runs "$plan" "$run"
      echo "$policy offered=$n users=$users r$rep $(verdict "$run")"
    done
  done
done
report
echo "G25 done"
