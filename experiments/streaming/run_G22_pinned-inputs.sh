#!/usr/bin/env bash
# G22 (LOG.md), follow-up of G20 (issue #2). Streaming every update cost 2 users of capacity (15 to 13) in every
# format; the median service rose from 64-65 to 71 ms while serialization took 1.5-2.2 ms. Where do the other ms go,
# and does keeping the input frames in page-locked memory give the capacity back? Exploratory lane.
#
# Before this header (diagnostics in outputs/scratch, back to back at N = 1; not results):
#   - a sender process (shared-memory ring) and a 0.5 ms GIL switch interval (both at d4ce84f, removed since) did not
#     help: 13.88 and 14.03 updates/s against 13.95 for G20's sender thread and 15.99 without streaming;
#   - encoding without sending does not slow the next update (62-64 ms either way); sending does, from a thread or
#     from another process alike (62.5-63.5 to 69.1-69.4 ms);
#   - the whole loss is in the depth stage, and within it in upload_keyframes: the pageable host-to-device copy of
#     the keyframe's pixels (about 1.5 MB) takes 0.95-1.3 ms without sending and 9.6-9.9 ms while sending; the depth
#     graph itself stays at 26.3-26.4 ms; with the frames pinned the copy takes 0.20 ms, 0.53-0.55 ms while sending,
#     and the step 62-63 ms. Why a pageable copy slows down while the process sends over loopback was not found.
# Setup (this branch): bench/capacity.py --pinned-inputs pins the clip's frames once (as a server would receive frames
# into pinned buffers) and upload_keyframes copies each by DMA (non_blocking), then stacks them on the GPU; the
# values are the same (probes/pinned_upload_check.py).
# Arms, all G16's OptD server (--batch 1 --cache --bf16 --nosync --no-checkpointing --graphs --depth-bf16):
#   off (G16's, the matched control), pinned (+ --pinned-inputs), q8 (+ --stream q8, G20's), q8pinned (both).
# Bug checks (exit 3): probes/pinned_upload_check.py (GPU, no model: pinned and pageable uploads bitwise equal);
# probes/update_format_check.py (G20's, no GPU); every timed run's ready lines carry its arm's switches.
# Step 0: N = batch = 1 back to back (--period 0 --max-updates 20 --warmup 3), arms interleaved, 2 repeats.
# Step 1: G16's 1 Hz protocol (period 1 s, phases evenly staggered, 60 s, 3 warm-ups, compile off; SLO p95 <= 1 s, on
# delivery for the streaming arms as in G20), N in 13 14 15 16 17, arms interleaved per N and repeat, 2 repeats,
# G2's stopping rule per arm; capacity = the largest N where both repeats pass.
# Known when this header was written: G16, G19, G20 (off 15.57 updates/s and capacity 15; q8 0.896x and 13; service
# 71 against 64-65 ms from N = 14) and the diagnostics above.
# Frozen while this runs: bench/capacity.py, bench/update_format.py, bench/stream_client.py, bench/sweep_lib.sh, the
# two probes and this file.
#
# Registered in plan mode (approved 2026-11-29) (estimates):
#   P1 step 0: off 15.0-16.5 updates/s; pinned 1.00-1.04x off; q8 0.86-0.93x off (G20); q8pinned 0.95-1.00x pinned.
#      Refuted if q8pinned < 0.93x pinned.
#   P2 depth stage p50 (svc_depth_p50, upload included) at step 0: q8 5-12 ms above off; q8pinned within 1.5 ms of
#      pinned. Refuted if q8pinned is more than 3 ms above pinned.
#   P3 capacity: off 14-15; pinned 14-16, not below off's; q8 13 (12-14); q8pinned equal to pinned's or one less.
#      Refuted if q8pinned's is below pinned's minus 1, or not above q8's.
#   P4 service p50 at N = 14: q8pinned within 2 ms of pinned (q8 about 6 ms above off, as G20). Refuted if more than 4 ms.
#   P5 delivery p95 minus server p95 at N = 13, worst user, q8pinned: <= 50 ms (reported).
#
# Usage: bash experiments/streaming/run_G22_pinned-inputs.sh           (resumable)
#        bash experiments/streaming/run_G22_pinned-inputs.sh metrics   (re-derive outputs/streaming/G22/metrics.json)
set -u
cd "$(dirname "$0")/../.."
PY=python3
OUT=${G22_OUT:-outputs/streaming/G22}
. bench/sweep_lib.sh
OPTD="--batch 1 --cache --bf16 --nosync --no-checkpointing --graphs --depth-bf16"
COMMON=(--model streamsplat --no-compile)
GRID="13 14 15 16 17"
ARMS="off pinned q8 q8pinned"
STREAMSPLAT=$(realpath third_party/StreamSplat)
mkdir -p "$OUT/checks"

arm_flags() {
  case $1 in off) echo "" ;; pinned) echo "--pinned-inputs" ;; q8) echo "--stream q8" ;;
    q8pinned) echo "--stream q8 --pinned-inputs" ;; *) echo "unknown arm $1" >&2; exit 1 ;; esac
}

check_runs() {  # check_runs <arm> <run-dir>...: each server's ready lines record the arm's --stream and --pinned-inputs
  "$PY" - "$@" <<'EOF' || exit 3
import json, sys
from pathlib import Path
arm, runs = sys.argv[1], sys.argv[2:]
want = {"off": ("off", False), "pinned": ("off", True), "q8": ("q8", False), "q8pinned": ("q8", True)}[arm]
for run in map(Path, runs):
    seen = {(row["stream"], row["pinned_inputs"]) for log in run.glob("user*.jsonl")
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

metrics = {"step0": {}}
for arm in arms:
    runs = [out / "step0" / f"{arm}_r{rep}" for rep in (1, 2) if (out / "step0" / f"{arm}_r{rep}" / "summary.json").exists()]
    users = [json.loads((run / "summary.json").read_text())["users"][0] for run in runs]
    metrics["step0"][arm] = {"updates_per_s": [updates_per_s(run) for run in runs],
                             "svc_p50_ms": [u["svc_p50"] * 1000 for u in users],
                             "svc_depth_p50_ms": [u["svc_depth_p50"] * 1000 for u in users]}
for arm in arms:
    for base in ("off", "pinned"):
        if metrics["step0"][arm]["updates_per_s"] and metrics["step0"][base]["updates_per_s"]:
            metrics["step0"][arm][f"ratio_to_{base}"] = mean(metrics["step0"][arm]["updates_per_s"]) / mean(metrics["step0"][base]["updates_per_s"])
print("step 0:", json.dumps(metrics["step0"], indent=1))

def point(run):
    summary = json.loads((run / "summary.json").read_text())
    users = summary["users"]
    streamed = "dlv_p95" in users[0]
    return {"pass": summary["all_meet_slo"] and not summary["foreign_procs"], "contaminated": bool(summary["foreign_procs"]),
            "lat_p95_worst": max(u["lat_p95"] or 99 for u in users),
            "dlv_p95_worst": max(u["dlv_p95"] or 99 for u in users) if streamed else None,
            "updates_min": min(u["updates"] for u in users),
            "svc_p50_mean": mean([u["svc_p50"] for u in users]), "svc_depth_p50_mean": mean([u["svc_depth_p50"] for u in users]),
            "updates_per_s": updates_per_s(run), "gpu_util_mean": summary["gpu_util_mean"], "gpu_mem_mib_max": summary["gpu_mem_mib_max"]}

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
print("arm N | pass | worst server p95 | worst delivery p95 | updates min | service p50 ms | depth stage p50 ms | updates/s | util | GPU MiB")
for arm in arms:
    for n, reps in metrics["points"][arm].items():
        cell = lambda key, fmt, scale=1: ", ".join("-" if rep[key] is None else fmt % (rep[key] * scale) for rep in reps.values())
        print(f"{arm} {n} | {sum(rep['pass'] for rep in reps.values())}/{len(reps)} | {cell('lat_p95_worst', '%.3f')} | "
              f"{cell('dlv_p95_worst', '%.3f')} | {cell('updates_min', '%d')} | {cell('svc_p50_mean', '%.1f', 1000)} | "
              f"{cell('svc_depth_p50_mean', '%.1f', 1000)} | {cell('updates_per_s', '%.2f')} | {cell('gpu_util_mean', '%.0f')} | "
              f"{cell('gpu_mem_mib_max', '%d')}")
(out / "metrics.json").write_text(json.dumps(metrics, indent=1))
EOF
}

if [ "${1:-}" = metrics ]; then
  report
  exit
fi
check_no_mps
wait_free
nvidia-smi --query-gpu=name,driver_version,clocks.sm,clocks.max.sm --format=csv > "$OUT/checks/clocks.txt"
idle=$(for i in 1 2 3 4 5 6 7 8 9 10; do nvidia-smi --query-gpu=clocks.sm --format=csv,noheader,nounits | head -1; sleep 1; done | sort -n | head -1)
if [ "$idle" -gt 1000 ]; then  # the lowest of 10 idle samples (G19); G16 ran at default clocks
  echo "the idle SM clock is $idle MHz: the clocks look locked (sudo nvidia-smi -rgc resets them)"; exit 1
fi

# bug checks
if [ ! -f "$OUT/checks/checks.ok" ]; then
  image=(docker run --rm --network none --user "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONPATH="$STREAMSPLAT" -w "$PWD"
         -v "$PWD:$PWD:ro" -v "$STREAMSPLAT:$STREAMSPLAT:ro")
  "${image[@]}" --gpus all streamsplat:5d686e9 python probes/pinned_upload_check.py > "$OUT/checks/pinned.log" 2>&1
  grep -q PINNED_UPLOAD_OK "$OUT/checks/pinned.log" || { echo "the pinned upload check failed: a bug; read $OUT/checks/pinned.log"; exit 3; }
  "${image[@]}" streamsplat:5d686e9 python probes/update_format_check.py > "$OUT/checks/format.log" 2>&1
  grep -q UPDATE_FORMAT_OK "$OUT/checks/format.log" || { echo "the format check failed: a bug; read $OUT/checks/format.log"; exit 3; }
  touch "$OUT/checks/checks.ok"
fi
grep -h -E "equal|transport" "$OUT/checks/pinned.log" "$OUT/checks/format.log"

# step 0
for rep in 1 2; do
  for arm in $ARMS; do
    measure "$OUT/step0/${arm}_r$rep" contaminated "${COMMON[@]}" --n 1 --period 0 --max-updates 20 --warmup 3 $OPTD \
      $(arm_flags "$arm") || exit 1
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
echo "G22 done"
