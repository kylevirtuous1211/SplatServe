#!/usr/bin/env bash
# G31 (LOG.md), issue #5's hardware-layer control. G21 kept 10 normal users within the SLO next to one user sending
# 10 keyframes per second by serving the users round-robin in one process (software isolation). Issue #5 also
# asks for the hardware-layer control: the heavy user in its own process, limited by MPS to a share of the SMs
# (CUDA_MPS_ACTIVE_THREAD_PERCENTAGE). Does that isolate the normal users as well, and at what cost in work done?
# Exploratory lane.
#
# Setup (this branch): G21's scenario on G22's server (OptD with pinned frames, ViT-L depth, batch 1, 3 warm-ups,
# compile off), 10 normal users at 1 Hz with evenly staggered phases, 60 s, SLO p95 <= 1 s with every expected
# update; the heavy user (rank 0, --heavy-period 1/r) sends r = 5 or 10 keyframes per second. Five arms:
#   fifo   one process, oldest release first (G21's control: the server as it was);
#   rr     one process, round-robin (G21's software isolation);
#   ts2    two processes under time-slicing, the heavy user alone in one (--servers 2 --split heavy), no MPS;
#   mps2   the same two processes under MPS, no share set;
#   cap    mps2 with the heavy user's process at 35% of the SMs and the normal users' at 100% (--sm-share 100,35);
#          35% is about the heavy user's max-min fair share of the GPU (15.5 - 10 = 5.5 of about 15.5 updates/s).
# Inside each process of ts2, mps2 and cap the order is fifo; with one user in the heavy process it does not matter.
# Step 0 (positive control for the share): one user back to back (--n 1 --period 0 --max-updates 60) under MPS
# with --sm-share 100 and 35, 2 repeats each. Gate: if 35% runs at >= 0.90x of 100%, the share is not applied (or
# does not bind), so stop and write that up instead of step 1.
# Step 1: r in 10 5, the five arms interleaved per r and repeat, 2 repeats.
# Bug checks (exit 3): probes/scheduler_check.py on the CPU; every run's ready lines carry its arm's policy,
# periods, server split and SM share; rr runs keep the round-robin invariant; no server crashes or OOMs.
#
# Known when this header was written: G21 on G16's server (without pinned frames): at r = 10 fifo's normal users all
# miss the SLO (worst p95 about 14 s), rr's all meet it (0.14 s), served 15.1-15.6 updates/s; at r = 5 both pass.
# G22 (this server): 15 users at 1 Hz, about 62 ms per update, 15.7 updates/s back to back. G26: a second process
# costs 4.5-4.6 GiB and runs 0.92 (time-slicing) or 0.97x (MPS) of one process back to back; past capacity its
# updates take 2-3x as long.
# Dry runs (one user back to back, 40 updates, under MPS): median service 60.2 ms at a 100% share, 84.6 ms at 35%
# (0.71x the rate); every arm's 2-user dry run passed, and its ready lines carried the arm's split and share.
# Frozen while this runs: bench/capacity.py, bench/sweep_lib.sh, probes/scheduler_check.py and this file.
#
# Registered in plan mode (approved 2026-12-03; estimates):
#   P1 r = 10: fifo's 10 normal users all miss the SLO and rr's all meet it (G21 on this server). Refuted if any
#      rr normal user misses it.
#   P2 r = 10: ts2 and mps2 do not isolate: at least half of the normal users miss the SLO in each. Refuted if all
#      normal users meet it in either arm.
#   P3 r = 10: cap isolates: all normal users meet the SLO, worst p95 0.1-0.6 s. Refuted if any normal user misses it.
#   P4 r = 10: cap serves fewer updates in total than rr (the second process and the fixed share cost work), by
#      5-25%; the heavy user gets 2-5 updates/s under cap against 4.5-5.5 under rr.
#   Reported, not predicted: r = 5; Jain's index over served rate / max-min fair share; GPU memory per arm; board
#   power (nvidia-smi power.draw, sampled every 0.5 s, new in this branch) and joules per served update.
#
# Usage: bash experiments/isolation/run_G31_sm-share.sh           (resumable)
#        bash experiments/isolation/run_G31_sm-share.sh metrics   (re-derive outputs/isolation/G31/metrics.json)
set -u
cd "$(dirname "$0")/../.."
PY=python3
OUT=${G31_OUT:-outputs/isolation/G31}
. bench/sweep_lib.sh
SERVER=(--model streamsplat --no-compile --batch 1 --cache --bf16 --nosync --no-checkpointing --graphs --depth-bf16
        --pinned-inputs --warmup 3)
ARMS="fifo rr ts2 mps2 cap"
RATES="10 5"
SHARE=35

arm_flags() {
  case $1 in
    fifo) echo "--policy fifo" ;;
    rr) echo "--policy rr" ;;
    ts2) echo "--policy fifo --servers 2 --split heavy" ;;
    mps2) echo "--policy fifo --servers 2 --split heavy --mps" ;;
    cap) echo "--policy fifo --servers 2 --split heavy --mps --sm-share 100,$SHARE" ;;
  esac
}

check_run() {  # check_run <arm> <rate> <run>: ready lines carry the arm's settings, nothing crashed, rr kept its invariant
  "$PY" - "$@" "$SHARE" <<'EOF' || exit 3
import json, subprocess, sys
from pathlib import Path
arm, rate, run, share = sys.argv[1], float(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
summary = json.loads((run / "summary.json").read_text())
policy = "rr" if arm == "rr" else "fifo"
for user in summary["users"]:
    ready = json.loads(next(line for line in (run / f"user{user['rank']}.jsonl").read_text().splitlines() if '"ready"' in line))
    heavy = user["rank"] == 0
    want = {"policy": policy, "period": 1 / rate if heavy else 1.0,
            "servers": 2 if arm in ("ts2", "mps2", "cap") else 1,
            "server_index": 1 if heavy and arm in ("ts2", "mps2", "cap") else 0,
            "sm_share": (share if heavy else "100") if arm == "cap" else None}
    got = {key: ready.get(key) for key in want}
    if abs(got["period"] - want["period"]) < 1e-9:
        got["period"] = want["period"]
    if got != want:
        sys.exit(f"{run}: user {user['rank']} ran {got}, not {want}: a bug")
    if user["rc"] != 0 or user["oom"]:
        sys.exit(f"{run}: user {user['rank']} exited {user['rc']} (oom {user['oom']}): a bug")
if summary["mps"] != (arm in ("mps2", "cap")):
    sys.exit(f"{run}: mps {summary['mps']} in arm {arm}: a bug")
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
out = Path(sys.argv[1])
mean = lambda values: sum(values) / len(values) if values else None

def updates_per_s(run):
    rows = [json.loads(line) for log in sorted(run.glob("user*.jsonl")) for line in log.read_text().splitlines()]
    ends = sorted(row["end"] for row in rows if row["event"] == "update")
    return (len(ends) - 1) / (ends[-1] - ends[0]) if len(ends) > 1 else None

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
    heavy = [user for user in users if user["rank"] == 0][0]
    normal = [user for user in users if user["rank"] != 0]
    served = {user["rank"]: user["updates"] / duration for user in users}
    shares = fair_shares({user["rank"]: 1 / user["period"] for user in users}, sum(served.values()))
    ratios = [served[rank] / shares[rank] for rank in served]
    return {"normal_meet_slo": all(user["meets_slo"] for user in normal),
            "normal_missing_slo": sum(not user["meets_slo"] for user in normal),
            "normal_p95_worst": max(user["lat_p95"] for user in normal),
            "normal_svc_p50": mean([user["svc_p50"] for user in normal]),
            "heavy_served_per_s": served[0], "heavy_fair_share_per_s": shares[0], "heavy_svc_p50": heavy["svc_p50"],
            "served_per_s": sum(served.values()),
            "jain": sum(ratios) ** 2 / (len(ratios) * sum(ratio * ratio for ratio in ratios)),
            "violations": int((run / "violations").read_text()) if (run / "violations").exists() else None,
            "contaminated": bool(summary["foreign_procs"]), "gpu_util_mean": summary["gpu_util_mean"],
            "gpu_mem_mib_max": summary["gpu_mem_mib_max"], "power_w": summary.get("power_w_mean"),
            "joules_per_update": summary["power_w_mean"] / sum(served.values()) if summary.get("power_w_mean") else None}

metrics = {"step0": {}, "points": {}}
for share in ("100", "35"):
    runs = sorted((out / "step0").glob(f"share{share}_r*/summary.json"))
    metrics["step0"][share] = {"updates_per_s": [updates_per_s(path.parent) for path in runs],
                               "svc_p50_ms": [json.loads(path.read_text())["users"][0]["svc_p50"] * 1000 for path in runs]}
if metrics["step0"]["100"]["updates_per_s"] and metrics["step0"]["35"]["updates_per_s"]:
    metrics["step0"]["ratio"] = mean(metrics["step0"]["35"]["updates_per_s"]) / mean(metrics["step0"]["100"]["updates_per_s"])
print("step 0:", json.dumps(metrics["step0"]))
for path in sorted(out.glob("r*/*/summary.json")):
    rate, (arm, repeat) = path.parent.parent.name[1:], path.parent.name.rsplit("_", 1)
    metrics["points"].setdefault(rate, {}).setdefault(arm, {})[repeat] = run_numbers(path.parent)
for rate in sorted(metrics["points"], key=float, reverse=True):
    for arm in ("fifo", "rr", "ts2", "mps2", "cap"):
        for repeat, run in sorted(metrics["points"][rate].get(arm, {}).items()):
            print(f"r={rate:>2} {arm:4} {repeat}: normal pass {run['normal_meet_slo']} ({run['normal_missing_slo']} miss), "
                  f"worst p95 {run['normal_p95_worst']:.3f} s, normal svc {run['normal_svc_p50'] * 1000:.1f} ms, "
                  f"heavy {run['heavy_served_per_s']:.2f}/s (fair {run['heavy_fair_share_per_s']:.2f}, svc "
                  f"{run['heavy_svc_p50'] * 1000:.1f} ms), served {run['served_per_s']:.2f}/s, jain {run['jain']:.3f}, "
                  f"util {run['gpu_util_mean']:.0f}, MiB {run['gpu_mem_mib_max']}, {run['power_w'] or 0:.0f} W, "
                  f"{run['joules_per_update'] or 0:.2f} J/update, violations {run['violations']}")
(out / "metrics.json").write_text(json.dumps(metrics, indent=1))
EOF
}

if [ "${1:-}" = metrics ]; then
  report
  exit
fi
check_no_mps
"$PY" -I probes/scheduler_check.py > /dev/null || { echo "the scheduler check failed: a bug"; exit 3; }
# step 0: does the share bind?
for rep in 1 2; do
  for share in 100 $SHARE; do
    measure "$OUT/step0/share${share}_r$rep" contaminated "${SERVER[@]}" --n 1 --period 0 --max-updates 60 \
      --mps --sm-share "$share" || exit 1
  done
done
report
gate=$("$PY" -c 'import json, sys; r = json.load(open(sys.argv[1]))["step0"]["ratio"]; print("stop" if r >= 0.90 else "go")' "$OUT/metrics.json")
if [ "$gate" = stop ]; then
  echo "gate: the $SHARE% share runs at >= 0.90x of 100%, so it does not bind; no step 1, as registered"
  exit 0
fi
# step 1
for rep in 1 2; do
  for rate in $RATES; do
    heavy=$("$PY" -c "print(1 / $rate)")
    for arm in $ARMS; do
      run=$OUT/r$rate/${arm}_r$rep
      measure "$run" contaminated "${SERVER[@]}" --n 11 --period 1 --slo 1 --duration 60 --heavy-period "$heavy" \
        $(arm_flags "$arm") || exit 1
      check_run "$arm" "$rate" "$run"
    done
  done
done
report
echo "G31 done"
