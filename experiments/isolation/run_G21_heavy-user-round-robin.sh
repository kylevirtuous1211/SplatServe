#!/usr/bin/env bash
# G21 (LOG.md), issue #5's first step. Does one user who sends keyframes faster than the others delay them on
# G16's one-process server, and does serving the users round-robin keep the others within the SLO? Exploratory lane.
#
# Setup. G16's depthbf16 server (batch 1, --cache --bf16 --nosync --no-checkpointing --graphs --depth-bf16, compile
# off), 10 normal users at 1 Hz with evenly staggered phases, 60 s, 3 warm-ups, SLO p95 <= 1.0 s with every
# expected update. A heavy user (rank 0, --heavy-period 1/r) sends r = 0 (absent), 2, 5 or 10 keyframes per second.
# Two arms on the same server code, differing only in --policy: fifo (oldest release first, the server as it was,
# the matched control) and rr (users with a released update take turns). Every update costs about the same, so
# deficit round-robin is round-robin here; EDF is not an arm, since with one SLO for all it orders like fifo.
# Arms interleaved at every point, 2 repeats (n = 2).
# Bug checks (exit 3): probes/scheduler_check.py on the CPU; every run's ready lines carry its policy and periods;
# every rr run keeps the round-robin invariant (0 violations); the fifo run at r = 10 must break it once fifo fails
# its SLO there (positive control: else the check is blind).
# Step 0: r = 10 only, one run per arm. Gate: if fifo's normal users meet the SLO, or rr's do not, stop and write a
# negative result (the latter after the checks rule out a bug).
# Step 1: r in 0 2 5 10, both arms, 2 repeats; step 0's runs are repeat 1 at r = 10.
#
# Registered before any run (normal = the 10 users at 1 Hz):
#   P1 at r = 0 and r = 2 both arms meet the SLO for every user, and the normal users' worst p95 differs between
#      the arms by at most 30%. Refuted if either arm misses the SLO at r <= 2.
#   P2 at r = 10, under fifo all 10 normal users miss the SLO. Refuted if they all meet it (the heavy user would
#      not delay anyone, and this question would have nothing to solve); partial if only some miss it.
#   P3 at r = 10, under rr all 10 normal users meet the SLO; only the heavy user falls behind. Refuted if any
#      normal user misses it.
#   P4 total updates served per second differ between the arms by less than 5% at every r: the policy changes the
#      order, not the work. Refuted if rr serves 5% fewer.
#   Reported, not predicted: r = 5; the heavy user's served rate; Jain's index over each user's served rate divided
#   by its max-min fair share (insensitive with one heavy user).
#
# Usage: bash experiments/isolation/run_G21_heavy-user-round-robin.sh           (resumable)
#        bash experiments/isolation/run_G21_heavy-user-round-robin.sh metrics   (re-derive the metrics file)
set -u
cd "$(dirname "$0")/../.."
PY=python3
OUT=${G21_OUT:-outputs/isolation/G21}
. bench/sweep_lib.sh
FLAGS=(--model streamsplat --no-compile --batch 1 --cache --bf16 --nosync --no-checkpointing --graphs --depth-bf16
       --period 1 --duration 60 --warmup 3)
RATES="0 2 5 10"

run_point() {  # run_point <policy> <rate> <repeat>
  local policy=$1 rate=$2 run=$OUT/r$2/$1_r$3 users=(--n 10)
  [ "$rate" = 0 ] || users=(--n 11 --heavy-period "$("$PY" -c "print(1 / $rate)")")
  measure "$run" contaminated "${FLAGS[@]}" --policy "$policy" "${users[@]}" || exit 1
  check_run "$policy" "$rate" "$run"
}

check_run() {  # the run's server got the arm's policy and periods, nothing crashed, and rr kept its invariant
  "$PY" - "$@" <<'EOF' || exit 3
import json, subprocess, sys
from pathlib import Path
policy, rate, run = sys.argv[1], float(sys.argv[2]), Path(sys.argv[3])
summary = json.loads((run / "summary.json").read_text())
heavy = 1 / rate if rate else 1.0
for user in summary["users"]:
    ready = json.loads(next(line for line in (run / f"user{user['rank']}.jsonl").read_text().splitlines() if '"ready"' in line))
    want = heavy if user["rank"] == 0 else 1.0
    if ready["policy"] != policy or abs(ready["period"] - want) > 1e-9:
        sys.exit(f"{run}: user {user['rank']} ran {ready['policy']} at period {ready['period']}, not {policy} at {want}: a bug")
    if user["rc"] != 0 or user["oom"]:
        sys.exit(f"{run}: user {user['rank']} exited {user['rc']} (oom {user['oom']}): a bug")
count = int(subprocess.run([sys.executable, "probes/scheduler_check.py", str(run)], capture_output=True, text=True,
                           check=True).stdout.split()[-1])
(run / "violations").write_text(f"{count}\n")
if policy == "rr" and count:
    sys.exit(f"{run}: rr broke the round-robin invariant {count} times: a bug")
EOF
}

report() {  # writes $OUT/metrics.json and prints every number the entry quotes
  "$PY" - "$OUT" <<'EOF'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])

def fair_shares(demands, capacity):
    shares, left, open_ = {}, capacity, sorted(demands, key=demands.get)
    while open_:
        even = left / len(open_)
        rank = open_[0]
        if demands[rank] > even:
            shares.update({rank: even for rank in open_})
            break
        shares[rank] = demands[rank]
        left -= demands[rank]
        open_.pop(0)
    return shares

def run_numbers(run):
    summary = json.loads((run / "summary.json").read_text())
    users, duration = summary["users"], 60.0
    heavy = [user for user in users if user["period"] != 1.0]
    normal = [user for user in users if user["period"] == 1.0]
    served = {user["rank"]: user["updates"] / duration for user in users}
    shares = fair_shares({user["rank"]: 1 / user["period"] for user in users}, sum(served.values()))
    ratios = [served[rank] / shares[rank] for rank in served]
    return {"normal_meet_slo": all(user["meets_slo"] for user in normal),
            "normal_missing_slo": sum(not user["meets_slo"] for user in normal),
            "normal_p95_worst": max(user["lat_p95"] for user in normal),
            "heavy_served_per_s": served[heavy[0]["rank"]] if heavy else None,
            "heavy_fair_share_per_s": shares[heavy[0]["rank"]] if heavy else None,
            "heavy_p95": heavy[0]["lat_p95"] if heavy else None,
            "served_per_s": sum(served.values()),
            "jain": sum(ratios) ** 2 / (len(ratios) * sum(ratio * ratio for ratio in ratios)),
            "svc_p50_mean": sum(user["svc_p50"] for user in users) / len(users),
            "violations": int((run / "violations").read_text()) if (run / "violations").exists() else None,
            "contaminated": bool(summary["foreign_procs"]), "gpu_util_mean": summary["gpu_util_mean"]}

points = {}
for path in sorted(out.glob("r*/*/summary.json")):
    rate, (policy, repeat) = path.parent.parent.name[1:], path.parent.name.split("_")
    points.setdefault(rate, {}).setdefault(policy, {})[repeat] = run_numbers(path.parent)
mean = lambda values: sum(values) / len(values)
derived = {}
for rate in sorted(points, key=float):
    for policy, runs in sorted(points[rate].items()):
        p95 = mean([run["normal_p95_worst"] for run in runs.values()])
        base = points.get("0", {}).get(policy)
        entry = {"repeats": len(runs), "normal_p95_worst_mean": p95,
                 "isolation_ratio": p95 / mean([run["normal_p95_worst"] for run in base.values()]) if base else None,
                 "served_per_s_mean": mean([run["served_per_s"] for run in runs.values()])}
        derived.setdefault(rate, {})[policy] = entry
        print(f"r={rate:>2} {policy:4}", " | ".join(
            f"{name} normal pass {run['normal_meet_slo']} ({run['normal_missing_slo']} miss) worst p95 {run['normal_p95_worst']:.3f} s, "
            f"heavy {run['heavy_served_per_s'] or 0:.2f}/s of fair {run['heavy_fair_share_per_s'] or 0:.2f}, "
            f"served {run['served_per_s']:.2f}/s, jain {run['jain']:.3f}, violations {run['violations']}"
            for name, run in sorted(runs.items())))
    if {"fifo", "rr"} <= derived[rate].keys():
        fifo, rr = derived[rate]["fifo"], derived[rate]["rr"]
        derived[rate]["rr_over_fifo"] = {"normal_p95_worst": rr["normal_p95_worst_mean"] / fifo["normal_p95_worst_mean"],
                                         "served_per_s": rr["served_per_s_mean"] / fifo["served_per_s_mean"]}
        print(f"r={rate:>2} rr/fifo: normal worst p95 x{derived[rate]['rr_over_fifo']['normal_p95_worst']:.2f}, "
              f"served x{derived[rate]['rr_over_fifo']['served_per_s']:.3f}")
(out / "metrics.json").write_text(json.dumps({"points": points, "derived": derived}, indent=1))
EOF
}

if [ "${1:-}" = metrics ]; then
  report
  exit
fi
check_no_mps
"$PY" -I probes/scheduler_check.py || { echo "the scheduler check failed: a bug"; exit 3; }
# step 0
for policy in fifo rr; do run_point "$policy" 10 1; done
report
gate=$("$PY" - "$OUT/metrics.json" <<'EOF'
import json, sys
runs = json.load(open(sys.argv[1]))["points"]["10"]
fifo, rr = runs["fifo"]["r1"], runs["rr"]["r1"]
if not fifo["normal_meet_slo"] and fifo["violations"] == 0:
    sys.exit("fifo missed its SLO at r = 10 with no round-robin violation: the check is blind, a bug")
print("fifo-passes" if fifo["normal_meet_slo"] else "rr-fails" if not rr["normal_meet_slo"] else "go")
EOF
) || exit 3
case $gate in
  fifo-passes) echo "gate: fifo's normal users meet the SLO at r = 10; P2 refuted, no step 1, as registered"; exit 0 ;;
  rr-fails) echo "gate: rr's normal users miss the SLO at r = 10; P3 refuted, no step 1, as registered"; exit 0 ;;
esac
# step 1
for repeat in 1 2; do
  for rate in $RATES; do
    for policy in fifo rr; do run_point "$policy" "$rate" "$repeat"; done
  done
done
report
