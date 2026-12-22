#!/usr/bin/env bash
# G26 (LOG.md), issue #7. With OptD a forward keeps the GPU busy only part of the time (G10: 78%), so GPU sharing
# between server processes might now add users where it added none to the released code (G5, G6). Does splitting
# the server into 2 or 3 processes, under time-slicing or under MPS, serve more users at 1 Hz than one process?
# Exploratory lane.
#
# Setup (this branch): bench/capacity.py sweep --servers k starts k server processes (each its own container, as
# G6's users were); server i serves the users with rank % k == i, each user keeps the phase of its global rank (as
# with one server), and each server writes its own users' logs. --mps starts the user-level MPS daemon (G6) with no
# limits. Every server is G22's configuration: OptD with pinned frames, ViT-L depth (--batch 1 --cache --bf16
# --nosync --no-checkpointing --graphs --depth-bf16 --pinned-inputs), compile off.
# Arms: p1 (one server, the matched control), ts2 and ts3 (2 and 3 servers, the driver's time-slicing), mps2 and
# mps3 (2 and 3 servers under MPS).
# Bug checks (exit 3): every timed run's ready lines carry its arm's server count and each user's server index
# (rank % k), and a run with k servers shows k distinct server PIDs.
# Step 0: back to back, one user per server (--n k --period 0 --max-updates 20 --warmup 3), arms interleaved,
# 2 repeats; the aggregate rate is all updates over the span from the first start to the last end.
# Step 1: G16's 1 Hz protocol (period 1 s, phases evenly staggered, 60 s, 3 warm-ups; SLO p95 <= 1 s, 60/60, no OOM),
# N in 13..18, arms interleaved per N and repeat, 2 repeats, G2's stopping rule per arm; capacity = the largest N
# where both repeats pass.
# Known when this header was written: G5, G6 (time-slicing and MPS served no more users than one process on the
# released code), G10 (78% of a forward busy), G14 (a second CUDA stream added no throughput on this GPU), G22-G23
# (this configuration: 16.6 updates/s back to back, capacity 15, 4.85-4.97 GB). Dry runs with --servers 2 (one user
# per server, 3 updates each) under time-slicing and MPS: both passed, two server PIDs, p95 0.058 s, about 4.5 GB
# per server process.
# Frozen while this runs: bench/capacity.py, bench/sweep_lib.sh and this file.
#
# Registered in plan mode (approved 2026-12-01; P3 set from the dry runs' 4.5 GB per process):
#   P1 step 0 aggregate rate against p1: ts2 and ts3 0.85-1.00x; mps2 and mps3 0.95-1.10x. Refuted (in the sense
#      "sharing now helps") if any arm reaches >= 1.15x.
#   P2 capacity: p1 15 (14-15); ts2 and ts3 13-15; mps2 and mps3 14-16. Refuted if any multi-process arm serves more
#      than p1 + 1.
#   P3 whole-GPU memory at equal N: each extra server adds 3.5-5.0 GB.
#   P4 worst p95 at N = 13 (all arms expected to pass): p1 <= 0.08 s; ts2, ts3, mps2, mps3 <= 0.30 s (reported).
#
# Usage: bash experiments/capacity/run_G26_multi-server.sh           (resumable)
#        bash experiments/capacity/run_G26_multi-server.sh metrics   (re-derive outputs/capacity/G26/metrics.json)
set -u
cd "$(dirname "$0")/../.."
PY=python3
OUT=${G26_OUT:-outputs/capacity/G26}
. bench/sweep_lib.sh
OPTD="--batch 1 --cache --bf16 --nosync --no-checkpointing --graphs --depth-bf16 --pinned-inputs"
COMMON=(--model streamsplat --no-compile)
GRID="13 14 15 16 17 18"
ARMS="p1 ts2 ts3 mps2 mps3"
mkdir -p "$OUT/checks"

arm_flags() {
  case $1 in p1) echo "--servers 1" ;; ts2) echo "--servers 2" ;; ts3) echo "--servers 3" ;;
    mps2) echo "--servers 2 --mps" ;; mps3) echo "--servers 3 --mps" ;; *) echo "unknown arm $1" >&2; exit 1 ;; esac
}

check_runs() {  # check_runs <arm> <run-dir>: ready lines carry the server count and rank % k; k distinct server PIDs
  "$PY" - "$@" <<'EOF' || exit 3
import json, sys
from pathlib import Path
arm, run = sys.argv[1], Path(sys.argv[2])
k = int(arm[-1])
ready = [next(json.loads(line) for line in log.read_text().splitlines() if '"ready"' in line) for log in sorted(run.glob("user*.jsonl"))]
for row in ready:
    if row["servers"] != k or row["server_index"] != row["rank"] % k:
        sys.exit(f"{run}: user {row['rank']} ran on server {row['server_index']} of {row['servers']} in arm {arm}: a bug")
if len({row["pid"] for row in ready}) != min(k, len(ready)):
    sys.exit(f"{run}: {len({row['pid'] for row in ready})} server PIDs in arm {arm}: a bug")
EOF
}

report() {
  "$PY" - "$OUT" "$GRID" "$ARMS" <<'EOF'
import json, sys
from pathlib import Path
out, grid, arms = Path(sys.argv[1]), [int(n) for n in sys.argv[2].split()], sys.argv[3].split()
mean = lambda values: sum(values) / len(values) if values else None

def updates_per_s(run):
    rows = [json.loads(line) for log in sorted(run.glob("user*.jsonl")) for line in log.read_text().splitlines()]
    rows = [row for row in rows if row["event"] == "update"]
    return len(rows) / (max(row["end"] for row in rows) - min(row["start"] for row in rows)) if rows else None

metrics = {"step0": {}}
for arm in arms:
    runs = [out / "step0" / f"{arm}_r{rep}" for rep in (1, 2) if (out / "step0" / f"{arm}_r{rep}" / "summary.json").exists()]
    metrics["step0"][arm] = {"updates_per_s": [updates_per_s(run) for run in runs],
                             "svc_p50_ms": [mean([u["svc_p50"] for u in json.loads((run / "summary.json").read_text())["users"]]) * 1000 for run in runs]}
base = mean(metrics["step0"]["p1"]["updates_per_s"])
for arm in arms:
    if metrics["step0"][arm]["updates_per_s"] and base:
        metrics["step0"][arm]["ratio"] = mean(metrics["step0"][arm]["updates_per_s"]) / base
print("step 0:", json.dumps(metrics["step0"], indent=1))

def point(run):
    summary = json.loads((run / "summary.json").read_text())
    users = summary["users"]
    return {"pass": summary["all_meet_slo"] and not summary["foreign_procs"], "contaminated": bool(summary["foreign_procs"]),
            "lat_p95_worst": max(u["lat_p95"] or 99 for u in users), "updates_min": min(u["updates"] for u in users),
            "svc_p50_mean": mean([u["svc_p50"] for u in users if u["svc_p50"]]), "updates_per_s": updates_per_s(run),
            "gpu_util_mean": summary["gpu_util_mean"], "gpu_mem_mib_max": summary["gpu_mem_mib_max"],
            "proc_vram_mib": sorted(summary["proc_vram_mib_max"].values())}

metrics["points"], metrics["capacity"] = {}, {}
for arm in arms:
    metrics["points"][arm] = {}
    for n in grid:
        reps = {run.name: point(run) for run in sorted((out / arm / f"n{n}").glob("r*")) if (run / "summary.json").exists()}
        if reps:
            metrics["points"][arm][str(n)] = reps
    both = [int(n) for n, reps in metrics["points"][arm].items() if len(reps) == 2 and all(rep["pass"] for rep in reps.values())]
    metrics["capacity"][arm] = max(both, default=0)
print("capacity (both repeats):", metrics["capacity"])
print("arm N | pass | worst p95 | updates min | service p50 ms | updates/s | util | GPU MiB | per-process MiB")
for arm in arms:
    for n, reps in metrics["points"][arm].items():
        cell = lambda key, fmt, scale=1: ", ".join(fmt % (rep[key] * scale) for rep in reps.values())
        print(f"{arm} {n} | {sum(rep['pass'] for rep in reps.values())}/{len(reps)} | {cell('lat_p95_worst', '%.3f')} | "
              f"{cell('updates_min', '%d')} | {cell('svc_p50_mean', '%.1f', 1000)} | {cell('updates_per_s', '%.2f')} | "
              f"{cell('gpu_util_mean', '%.0f')} | {cell('gpu_mem_mib_max', '%d')} | {[rep['proc_vram_mib'] for rep in reps.values()][0]}")
(out / "metrics.json").write_text(json.dumps(metrics, indent=1))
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

# step 0
for rep in 1 2; do
  for arm in $ARMS; do
    k=${arm: -1}
    measure "$OUT/step0/${arm}_r$rep" contaminated "${COMMON[@]}" --n "$k" --period 0 --max-updates 20 --warmup 3 \
      $OPTD $(arm_flags "$arm") || exit 1
    check_runs "$arm" "$OUT/step0/${arm}_r$rep"
  done
done

# step 1, the 1 Hz sweep (G2's stopping rule per arm)
declare -A fails
for arm in $ARMS; do fails[$arm]=0; done
for users in $GRID; do
  declare -A passed=()
  for rep in 1 2; do
    for arm in $ARMS; do
      [ "${fails[$arm]}" -ge 2 ] && continue
      run=$OUT/$arm/n$users/r$rep
      measure "$run" contaminated "${COMMON[@]}" --n "$users" --period 1 --slo 1 --duration 60 --warmup 3 $OPTD \
        $(arm_flags "$arm") || exit 1
      check_runs "$arm" "$run"
      result=$(verdict "$run")
      echo "$arm n=$users r$rep $result"
      [ "${result%% *}" = pass ] && passed[$arm]=1
    done
  done
  for arm in $ARMS; do
    [ "${fails[$arm]}" -ge 2 ] && continue
    if [ "${passed[$arm]:-0}" = 1 ]; then fails[$arm]=0; else fails[$arm]=$((fails[$arm] + 1)); fi
  done
done
report
echo "G26 done"
