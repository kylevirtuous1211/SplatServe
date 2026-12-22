#!/usr/bin/env bash
# G32 (LOG.md), issue #5's weighted allocation. G21 and G31 isolated normal users from one heavy user, giving every
# user an equal share. Issue #5 also asks for weights, like cgroup's cpu.weight: does a scheduler that serves
# backlogged users in proportion to their weights give each user its weighted share of the GPU, and can weights keep
# a premium class within the SLO when the server is overloaded? Exploratory lane.
#
# Setup (this branch): bench/capacity.py --policy wfq --weights: stride scheduling (bench/capacity.py Stride: the
# released user with the lowest pass goes next, its pass advances by 1 / weight; a user returning from idle starts
# at the pass of the last update served). G22's server (OptD with pinned frames, ViT-L depth, batch 1, 3 warm-ups,
# compile off), 60 s, SLO p95 <= 1 s with every expected update, phases evenly staggered.
#   shares: 12 users at 4 keyframes per second (demand 48 updates/s, about 3x the server's 15.7), weights 1, 2, 4
#           (4 users each). Arms rr (G21: equal turns, the matched control) and wfq.
#   tiers : 18 users at 1 Hz (demand 18): 6 premium at weight 4, 12 best-effort at weight 1. Arms fifo (the server
#           as it was), rr and wfq.
# Arms interleaved per scenario and repeat, 2 repeats.
# Bug checks (exit 3): probes/stride_check.py simulated cases (STRIDE_OK) and probes/scheduler_check.py; every run's
# ready lines carry its arm's policy, period and weight; no crash or OOM; rr runs keep the round-robin invariant.
# A share is a user's weighted max-min fair share of the run's own total served (probes/stride_check.py check_run:
# users asking less than their weighted part get what they ask, the rest split by weight).
#
# Known when this header was written: G21 and G31 (rr gives a heavy user exactly its max-min fair share; G22's server
# runs about 15.7 updates/s back to back). Dry runs, 20 s each: shares rr every user 0.97-1.01 of its share; shares
# wfq 0.98-1.01 at period 0.5 s; tiers wfq: the 6 premium users met the SLO at 0.15-0.19 s p95, every best-effort
# user missed it; tiers rr: all 18 missed it (p95 2.3 s).
# Frozen while this runs: bench/capacity.py, bench/sweep_lib.sh, probes/stride_check.py, probes/scheduler_check.py
# and this file.
#
# Registered in plan mode (approved 2026-12-05; estimates):
#   P1 shares, wfq: every user served within 5% of its weighted share, and the weight classes' served rates in
#      the ratio 1 : 2 : 4 within 5%. Refuted if any user is more than 10% off its share.
#   P2 shares, rr: every user within 5% of an equal share (the control is what G21 says it is).
#   P3 shares: total updates served per second under wfq within 3% of rr's (the order changes, not the work).
#   P4 tiers, wfq: all 6 premium users meet the SLO, worst p95 <= 0.3 s; every best-effort user misses it.
#      Refuted if any premium user misses it.
#   P5 tiers, rr and fifo: all 18 users miss the SLO. Refuted if any user meets it under rr.
#   Reported, not predicted: served rate per class, Jain's index over served / share, power and J per update.
#
# Usage: bash experiments/isolation/run_G32_weights.sh           (resumable)
#        bash experiments/isolation/run_G32_weights.sh metrics   (re-derive outputs/isolation/G32/metrics.json)
set -u
cd "$(dirname "$0")/../.."
PY=python3
OUT=${G32_OUT:-outputs/isolation/G32}
. bench/sweep_lib.sh
SERVER=(--model streamsplat --no-compile --batch 1 --cache --bf16 --nosync --no-checkpointing --graphs --depth-bf16
        --pinned-inputs --warmup 3 --duration 60 --slo 1)
STREAMSPLAT=$(readlink -f third_party/StreamSplat)
WEIGHTS_SHARES=$("$PY" -c "print(','.join(['1'] * 4 + ['2'] * 4 + ['4'] * 4))")
WEIGHTS_TIERS=$("$PY" -c "print(','.join(['4'] * 6 + ['1'] * 12))")

in_image() {  # in_image <python args...>: run python in the StreamSplat image (the probes import torch via capacity)
  docker run --rm --network none --user "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONPATH="$STREAMSPLAT" -w "$PWD" \
    -v "$PWD:$PWD:ro" -v "$STREAMSPLAT:$STREAMSPLAT:ro" streamsplat:5d686e9 python "$@"
}

scenario_flags() {  # scenario_flags <scenario> <arm>
  case $1 in
    shares) echo "--n 12 --period 0.25 --policy $2 $([ "$2" = wfq ] && echo "--weights $WEIGHTS_SHARES")" ;;
    tiers) echo "--n 18 --period 1 --policy $2 $([ "$2" = wfq ] && echo "--weights $WEIGHTS_TIERS")" ;;
  esac
}

check_run() {  # check_run <scenario> <arm> <run>
  "$PY" - "$@" "$WEIGHTS_SHARES" "$WEIGHTS_TIERS" <<'EOF' || exit 3
import json, subprocess, sys
from pathlib import Path
scenario, arm, run = sys.argv[1], sys.argv[2], Path(sys.argv[3])
weights = sys.argv[4 if scenario == "shares" else 5].split(",")
period = 0.25 if scenario == "shares" else 1.0
summary = json.loads((run / "summary.json").read_text())
for user in summary["users"]:
    ready = json.loads(next(line for line in (run / f"user{user['rank']}.jsonl").read_text().splitlines() if '"ready"' in line))
    want = {"policy": arm, "period": period, "weight": float(weights[user["rank"]]) if arm == "wfq" else 1.0}
    got = {key: ready.get(key) for key in want}
    if got != want:
        sys.exit(f"{run}: user {user['rank']} ran {got}, not {want}: a bug")
    if user["rc"] != 0 or user["oom"]:
        sys.exit(f"{run}: user {user['rank']} exited {user['rc']} (oom {user['oom']}): a bug")
count = int(subprocess.run([sys.executable, "probes/scheduler_check.py", str(run)], capture_output=True, text=True,
                           check=True).stdout.split()[-1])
(run / "violations").write_text(f"{count}\n")
if arm == "rr" and count:
    sys.exit(f"{run}: rr broke the round-robin invariant {count} times: a bug")
EOF
}

report() {  # writes $OUT/metrics.json and prints every number the entry quotes
  "$PY" - "$OUT" <<'EOF'
import json, sys
from pathlib import Path
sys.path.insert(0, "probes")
out = Path(sys.argv[1])
mean = lambda values: sum(values) / len(values) if values else None

def shares_of(run, users):
    weights = {}
    for user in users:
        ready = json.loads(next(line for line in (run / f"user{user['rank']}.jsonl").read_text().splitlines() if '"ready"' in line))
        weights[user["rank"]] = ready["weight"]
    demand = {user["rank"]: user["expected"] for user in users}
    served = {user["rank"]: user["updates"] for user in users}
    shares, left, open_ = {}, sum(served.values()), set(served)
    while open_:
        per_weight = left / sum(weights[rank] for rank in open_)
        capped = {rank for rank in open_ if demand[rank] <= per_weight * weights[rank]}
        if not capped:
            shares.update({rank: per_weight * weights[rank] for rank in open_})
            break
        for rank in capped:
            shares[rank] = demand[rank]
            left -= demand[rank]
        open_ -= capped
    return weights, served, shares

def run_numbers(run, scenario, arm):
    summary = json.loads((run / "summary.json").read_text())
    users, duration = summary["users"], 60.0
    weights, served, shares = shares_of(run, users)
    ratios = {rank: served[rank] / shares[rank] for rank in served}
    classes = {}
    for user in users:  # the class is the scenario's weight, whatever the arm ran with
        if scenario == "shares":
            name = f"w{(1, 2, 4)[user['rank'] // 4]}"
        else:
            name = "premium" if user["rank"] < 6 else "best-effort"
        entry = classes.setdefault(name, {"served_per_s": [], "meet_slo": 0, "users": 0, "p95": []})
        entry["served_per_s"].append(user["updates"] / duration)
        entry["meet_slo"] += bool(user["meets_slo"])
        entry["users"] += 1
        entry["p95"].append(user["lat_p95"])
    for entry in classes.values():
        entry["served_per_s_user_mean"] = mean(entry.pop("served_per_s"))
        entry["p95_worst"], entry["p95_best"] = max(entry["p95"]), min(entry.pop("p95"))
    total = sum(served.values()) / duration
    return {"share_ratio_min": min(ratios.values()), "share_ratio_max": max(ratios.values()),
            "jain": sum(ratios.values()) ** 2 / (len(ratios) * sum(r * r for r in ratios.values())),
            "classes": classes, "served_per_s": total, "meet_slo": sum(bool(user["meets_slo"]) for user in users),
            "violations": int((run / "violations").read_text()) if (run / "violations").exists() else None,
            "contaminated": bool(summary["foreign_procs"]), "power_w": summary.get("power_w_mean"),
            "joules_per_update": summary["power_w_mean"] / total if summary.get("power_w_mean") else None,
            "gpu_util_mean": summary["gpu_util_mean"]}

metrics = {}
for path in sorted(out.glob("*/*/summary.json")):
    scenario, (arm, repeat) = path.parent.parent.name, path.parent.name.rsplit("_", 1)
    metrics.setdefault(scenario, {}).setdefault(arm, {})[repeat] = run_numbers(path.parent, scenario, arm)
for scenario in ("shares", "tiers"):
    for arm in ("fifo", "rr", "wfq"):
        for repeat, run in sorted(metrics.get(scenario, {}).get(arm, {}).items()):
            classes = "; ".join(f"{name} {entry['served_per_s_user_mean']:.2f}/s per user, {entry['meet_slo']}/{entry['users']} in SLO, "
                                f"p95 {entry['p95_best']:.2f}-{entry['p95_worst']:.2f} s" for name, entry in sorted(run["classes"].items()))
            print(f"{scenario} {arm:4} {repeat}: served/share {run['share_ratio_min']:.3f}-{run['share_ratio_max']:.3f}, "
                  f"jain {run['jain']:.4f}, served {run['served_per_s']:.2f}/s, {run['power_w'] or 0:.0f} W, "
                  f"{run['joules_per_update'] or 0:.2f} J/update, violations {run['violations']} | {classes}")
(out / "metrics.json").write_text(json.dumps(metrics, indent=1))
EOF
}

if [ "${1:-}" = metrics ]; then
  report
  exit
fi
check_no_mps
mkdir -p "$OUT/checks"
in_image probes/stride_check.py > "$OUT/checks/stride.log" 2>&1
grep -q STRIDE_OK "$OUT/checks/stride.log" || { echo "the stride check failed: a bug; read $OUT/checks/stride.log"; exit 3; }
"$PY" -I probes/scheduler_check.py > /dev/null || { echo "the scheduler check failed: a bug"; exit 3; }
for rep in 1 2; do
  for spec in "shares:rr wfq" "tiers:fifo rr wfq"; do
    scenario=${spec%%:*}
    for arm in ${spec#*:}; do
      run=$OUT/$scenario/${arm}_r$rep
      measure "$run" contaminated "${SERVER[@]}" $(scenario_flags "$scenario" "$arm") || exit 1
      check_run "$scenario" "$arm" "$run"
    done
  done
done
report
echo "G32 done"
