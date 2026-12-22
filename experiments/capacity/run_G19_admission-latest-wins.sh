#!/usr/bin/env bash
# G19 (LOG.md), issue #4. Past capacity, G16's server (FIFO, OptD) queues without bound: p95 3.6-8.5 s at N = 16
# and 17. Do admission control and latest-wins keep the users the server serves within the SLO, and what do they cost
# (rejected users, dropped keyframes, freshness)? Exploratory lane.
#
# Setup. bench/capacity.py serve() gains two switches (this branch); with neither it is G16's loop:
#   --admission  : a user joins at its first release; admitted only if (admitted + 1) / period <= 0.89 x the
#                  throughput the server measures (the median warm-up update, then an EWMA of each update's service);
#                  0.89 is G16's capacity boundary (Discussion of the report). A rejected user stays out.
#   --latest-wins: a served user gets its newest released keyframe; older unserved ones are dropped, and the update
#                  pairs the newest with the last served keyframe. Keyframes still waiting when the schedule ends are
#                  dropped too, so every keyframe is served or dropped exactly once.
# summarise: a dropped keyframe counts as handled (served + dropped >= expected), a rejected user has no SLO; new
# per-user fields rejected, dropped, age_mean and age_p95 (freshness: the age of the newest keyframe whose update has
# finished, every 0.05 s from 5 s after the user's first release to the end of its schedule).
# Arms, all G16's OptD server (--batch 1 --cache --bf16 --nosync --no-checkpointing --graphs --depth-bf16):
#   fifo = no switch (the matched control), admission, latest = --latest-wins, both.
# Bug checks (exit 3): probes/serve_policy_check.py (no GPU: serve() with a fake 1/15.7 s update, 20 users, every
# arm: each keyframe served or dropped once, latest-wins serves the newest, the clip advances per keyframe, the
# admitted users are the first k ranks with k the rule's); every timed run's ready lines carry its arm's switches.
# Step 0: N = batch = 1 back to back (--period 0 --max-updates 20 --warmup 3), 2 repeats, to compare with G16's 15.71.
# Step 1: G16's 1 Hz protocol (period 1 s, phases evenly staggered, 60 s, 3 warm-ups, compile off, SLO p95 <= 1.0 s),
# N in 14 16 18 20 22 24, the four arms interleaved per N, 2 repeats, every point run (no stopping rule: the
# question is the overloaded regime). The unit is the run (n = 2 per point); the numbers are reported per repeat.
# Known when this header was written: G16 (15.71 updates/s back to back, capacity 14, p95 3.6-8.5 s at N = 16-17,
# service 64.5-72 ms under load); a queueing simulation of the four arms with 63.7-69 ms per update (not a result).
# Before the plan's approval: the policy check passed (fifo 189/240 keyframes handled at 20 users, admission 13/20
# admitted, latest 60/240 dropped), and a dry run (outputs/scratch/g19-dry: --n 2, OptD with both switches) ran
# clean, its warm-up rate 13.3 updates/s with the SM clock locked at 1800 MHz; their numbers are not results.
# The runner refuses to start with locked clocks: G16 ran at the card's default clocks.
# Frozen while this runs: bench/capacity.py, bench/sweep_lib.sh, probes/serve_policy_check.py and this file.
#
# Registered in plan mode (approved 2026-11-29) (estimates):
#   P1 step 0: 15.0-16.5 updates/s (G16 15.71). If not, said so; the interleaved arms still compare.
#   P2 fifo passes N = 14 in both repeats and fails every N >= 16; worst user's p95 at N = 16 2-7 s, at N = 24 18-26 s.
#      Refuted if fifo passes any N >= 16.
#   P3 admission admits 12-14 users at every N (rejected = N - admitted); every admitted user meets the SLO at every N;
#      the worst admitted p95 rises with N (0.06-0.2 s at N = 14-16, 0.25-0.5 s at N = 24), because the admitted
#      users' phases crowd into the first admitted/N of each second. Refuted if an admitted user misses the SLO at
#      any N, or admitted is outside 11-15.
#   P4 latest admits all N; dropped share at N = 16 2-12%, at N = 24 30-42%; worst user's p95 over served keyframes
#      0.95-1.15 s at every N >= 16 (about one period plus one update: bounded, but at the SLO, so it misses it);
#      at N = 14 as fifo. Refuted if p95 > 2 s at any N, or rises by more than 0.3 s from N = 16 to 24.
#   P5 both behaves as admission: dropped share <= 1%, worst p95 within 0.1 s of admission's at equal N.
#      Refuted if dropped share > 5% at any N.
#   P6 freshness, mean age over served users at N = 24: fifo 9-15 s, latest 1.0-1.6 s, admission and both
#      0.55-0.85 s. Refuted if latest's > 2 s.
#   P7 whole-GPU memory at equal N within 0.3 GB across arms (reported).
#
# Usage: bash experiments/capacity/run_G19_admission-latest-wins.sh           (resumable)
#        bash experiments/capacity/run_G19_admission-latest-wins.sh metrics   (re-derive outputs/capacity/G19/metrics.json)
set -u
cd "$(dirname "$0")/../.."
PY=python3
OUT=${G19_OUT:-outputs/capacity/G19}
. bench/sweep_lib.sh
OPTD="--batch 1 --cache --bf16 --nosync --no-checkpointing --graphs --depth-bf16"
COMMON=(--model streamsplat --no-compile)
GRID="14 16 18 20 22 24"
ARMS="fifo admission latest both"
STREAMSPLAT=$(realpath third_party/StreamSplat)
mkdir -p "$OUT/checks"

arm_flags() {
  case $1 in fifo) echo "" ;; admission) echo "--admission" ;; latest) echo "--latest-wins" ;;
    both) echo "--admission --latest-wins" ;; *) echo "unknown arm $1" >&2; exit 1 ;; esac
}

check_runs() {  # check_runs <arm> <run-dir>...: each server's ready lines record the arm's switches
  "$PY" - "$@" <<'EOF' || exit 3
import json, sys
from pathlib import Path
arm, runs = sys.argv[1], sys.argv[2:]
want = {"fifo": (False, False), "admission": (True, False), "latest": (False, True), "both": (True, True)}[arm]
for run in map(Path, runs):
    seen = {(row["admission"], row["latest_wins"]) for log in run.glob("user*.jsonl")
            for row in map(json.loads, log.read_text().splitlines()) if row["event"] == "ready"}
    if seen != {want}:
        sys.exit(f"{run}: the server recorded {seen} in arm {arm}: a bug")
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

def point(run):
    summary = json.loads((run / "summary.json").read_text())
    served = [user for user in summary["users"] if not user["rejected"]]
    handled = sum(user["updates"] + user["dropped"] for user in served)
    return {"pass": summary["all_meet_slo"] and not summary["foreign_procs"], "contaminated": bool(summary["foreign_procs"]),
            "admitted": len(served), "rejected": summary["rejected"],
            "lat_p95_worst": max(user["lat_p95"] for user in served), "lat_p95_mean": mean([user["lat_p95"] for user in served]),
            "updates_min": min(user["updates"] for user in served), "dropped_share": sum(user["dropped"] for user in served) / handled,
            "age_mean": mean([user["age_mean"] for user in served if user["age_mean"] is not None]),
            "age_p95_worst": max(user["age_p95"] for user in served if user["age_p95"] is not None),
            "svc_p50_mean": mean([user["svc_p50"] for user in served]), "updates_per_s": updates_per_s(run),
            "gpu_mem_mib_max": summary["gpu_mem_mib_max"], "gpu_util_mean": summary["gpu_util_mean"], "oom_users": sum(u["oom"] for u in served)}

metrics = {"step0_updates_per_s": {run.name: updates_per_s(run) for run in sorted((out / "step0").glob("r*"))
                                   if (run / "summary.json").exists()}, "points": {}}
for arm in arms:
    metrics["points"][arm] = {}
    for n in grid:
        reps = {run.name: point(run) for run in sorted((out / arm / f"n{n}").glob("r*")) if (run / "summary.json").exists()}
        if reps:
            metrics["points"][arm][str(n)] = reps
(out / "metrics.json").write_text(json.dumps(metrics, indent=1))
print("step 0 updates/s:", {k: round(v, 2) for k, v in metrics["step0_updates_per_s"].items()})
print("arm N | pass | admitted/rejected | worst p95 (s) | dropped share | mean age (s) | worst age p95 (s) | updates/s | GPU MiB")
for arm in arms:
    for n, reps in metrics["points"][arm].items():
        cell = lambda key, fmt: ", ".join(fmt % rep[key] for rep in reps.values())
        print(f"{arm} {n} | {sum(rep['pass'] for rep in reps.values())}/{len(reps)} | {cell('admitted', '%d')}/{cell('rejected', '%d')} | "
              f"{cell('lat_p95_worst', '%.3f')} | {cell('dropped_share', '%.3f')} | {cell('age_mean', '%.2f')} | "
              f"{cell('age_p95_worst', '%.2f')} | {cell('updates_per_s', '%.2f')} | {cell('gpu_mem_mib_max', '%d')}")
EOF
}

if [ "${1:-}" = metrics ]; then
  report
  exit
fi
check_no_mps
wait_free
nvidia-smi --query-gpu=name,driver_version,clocks.sm,clocks.max.sm,clocks.applications.graphics --format=csv \
  > "$OUT/checks/clocks.txt"
idle=$(for i in 1 2 3 4 5 6 7 8 9 10; do nvidia-smi --query-gpu=clocks.sm --format=csv,noheader,nounits | head -1; sleep 1; done | sort -n | head -1)
if [ "$idle" -gt 1000 ]; then  # the lowest of 10 idle samples: at default clocks it drops far below this, locked it stays; G16 ran at default clocks
  echo "the idle SM clock is $idle MHz: the clocks look locked (sudo nvidia-smi -rgc resets them)"; exit 1
fi

# bug check, no GPU
if [ ! -f "$OUT/checks/policy.ok" ]; then
  docker run --rm --network none --user "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONPATH="$STREAMSPLAT" -w "$PWD" \
    -v "$PWD:$PWD:ro" -v "$STREAMSPLAT:$STREAMSPLAT:ro" streamsplat:5d686e9 python probes/serve_policy_check.py \
    > "$OUT/checks/policy.log" 2>&1
  grep -q SERVE_POLICY_OK "$OUT/checks/policy.log" || { echo "the policy check failed: a bug; read $OUT/checks/policy.log"; exit 3; }
  touch "$OUT/checks/policy.ok"
fi
cat "$OUT/checks/policy.log"

# step 0
for rep in 1 2; do
  measure "$OUT/step0/r$rep" contaminated "${COMMON[@]}" --n 1 --period 0 --max-updates 20 --warmup 3 $OPTD || exit 1
  check_runs fifo "$OUT/step0/r$rep"
done

# step 1, the 1 Hz sweep
for users in $GRID; do
  for rep in 1 2; do
    for arm in $ARMS; do
      run=$OUT/$arm/n$users/r$rep
      measure "$run" contaminated "${COMMON[@]}" --n "$users" --period 1 --slo 1 --duration 60 --warmup 3 \
        $OPTD $(arm_flags "$arm") || exit 1
      check_runs "$arm" "$run"
      echo "$arm n=$users r$rep $(verdict "$run")"
    done
  done
done
report
echo "G19 done"
