#!/usr/bin/env bash
# G30 (LOG.md), issue #22. Every capacity so far (G16-G29) decoded and resized the clip before the run, so a timed
# update paid only the GPU work. With real uploads (issue #20) each keyframe arrives as a 512x288 JPEG that the server
# must decode and resize for the depth model. What does that cost per update, and what is the 1 Hz capacity when the
# decode runs in the GPU loop, on its own thread from the keyframe's release, or on the GPU? Exploratory lane.
#
# Setup (this branch): bench/capacity.py --upload. orig: G22's server unchanged (the KITTI-360 clip is 448x336, 4:3;
# frames pre-resized to 512x288 for the model and to about 692x518 for the depth model). The other arms take each
# keyframe as a JPEG (torchvision encode_jpeg, quality 90) of the model's 512x288 frame, as issue #20's browser sends
# it, so the depth model's input becomes 924x518 (shorter side 518, multiples of 14), bilinear from the decoded frame:
#   pre    decoded and resized at load, in page-locked memory (the matched control for decode cost);
#   cpu    decoded and resized in the GPU loop on the CPU, copied to page-locked staging, then uploaded;
#   thread decoded and resized on a thread that starts at the keyframe's release; the loop waits if it is unfinished;
#   gpu    torchvision decode_jpeg(device="cuda") and the resize on the GPU.
# Every arm is G22's configuration otherwise: OptD with pinned frames, ViT-L depth, batch 1, compile off.
# Step 0: one user back to back (--n 1 --period 0 --max-updates 60 --warmup 3), arms interleaved, 2 repeats. With
# --period 0 every release is at go, so thread decodes ahead of the loop and reads as an upper bound there.
# Step 1: G16's 1 Hz protocol (period 1 s, phases evenly staggered, 60 s, 3 warm-ups; SLO p95 <= 1 s, 60/60, no
# OOM), each arm over its own N grid, arms interleaved per N and repeat, 2 repeats, G2's stopping rule per arm;
# capacity = the largest N where both repeats pass.
# Bug checks (exit 3): every timed run's ready lines carry its arm's --upload; the thread arm raises (the run
# crashes) if a decoded frame is not the clip frame its update takes.
# Known when this header was written: G22 (this configuration: capacity 15, about 60 ms per update), G20 (5 ms more
# per update cost 2 users). Microbenchmark in the image, one 512x288 frame: CPU decode+resize 1.3 ms, GPU decode
# 41 ms (decode_jpeg on cuda alone 40.8 ms). Dry runs, 2 users at 1 Hz, median service: orig 56.4 ms, pre 63.8, cpu
# 67.1 (decode 5.4 ms in the loop), thread 69.5, gpu 104.7.
# Frozen while this runs: bench/capacity.py, bench/sweep_lib.sh and this file.
#
# Registered in plan mode (approved 2026-12-02):
#   P1 step 0 rate against pre: orig 1.08-1.20x (the 4:3 clip's smaller depth input); cpu 0.90-0.98x; thread
#      0.97-1.02x; gpu 0.50-0.70x.
#   P2 capacity: orig 15 (14-15); pre 13-14; cpu 12-14 and not above pre; thread 13-14, equal to pre or one less;
#      gpu 7-9. Refuted if cpu serves more than pre, or if thread serves less than cpu.
#   P3 median decode time in the cpu arm's loop 1-8 ms.
#   P4 worst p95 at the largest N every arm passes: within 0.05 s of pre (reported).
#
# Usage: bash experiments/capacity/run_G30_jpeg-upload.sh           (resumable)
#        bash experiments/capacity/run_G30_jpeg-upload.sh metrics   (re-derive outputs/capacity/G30/metrics.json)
set -u
cd "$(dirname "$0")/../.."
PY=python3
OUT=${G30_OUT:-outputs/capacity/G30}
. bench/sweep_lib.sh
OPTD="--batch 1 --cache --bf16 --nosync --no-checkpointing --graphs --depth-bf16 --pinned-inputs"
COMMON=(--model streamsplat --no-compile)
GRID="6 7 8 9 10 11 12 13 14 15 16 17"
ARMS="orig pre cpu thread gpu"
mkdir -p "$OUT/checks"

arm_grid() {  # each arm's own N range, around its expected capacity
  case $1 in orig) echo "14 15 16 17" ;; pre|cpu|thread) echo "11 12 13 14 15 16" ;; gpu) echo "6 7 8 9 10 11" ;; esac
}

check_runs() {  # check_runs <arm> <run-dir>: every ready line carries the arm's --upload
  "$PY" - "$@" <<'EOF' || exit 3
import json, sys
from pathlib import Path
arm, run = sys.argv[1], Path(sys.argv[2])
for log in sorted(run.glob("user*.jsonl")):
    ready = next(json.loads(line) for line in log.read_text().splitlines() if '"ready"' in line)
    if ready.get("upload") != arm:
        sys.exit(f"{run}: user {ready['rank']} ran with upload {ready.get('upload')} in arm {arm}: a bug")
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

def decode_p50(run):
    rows = [json.loads(line) for log in sorted(run.glob("user*.jsonl")) for line in log.read_text().splitlines()]
    values = sorted(row["service_decode"] for row in rows if row["event"] == "update" and row.get("service_decode") is not None)
    return values[len(values) // 2] * 1000 if values else None

metrics = {"step0": {}}
for arm in arms:
    runs = [out / "step0" / f"{arm}_r{rep}" for rep in (1, 2) if (out / "step0" / f"{arm}_r{rep}" / "summary.json").exists()]
    metrics["step0"][arm] = {"updates_per_s": [updates_per_s(run) for run in runs], "decode_p50_ms": [decode_p50(run) for run in runs],
                             "svc_p50_ms": [mean([u["svc_p50"] for u in json.loads((run / "summary.json").read_text())["users"]]) * 1000 for run in runs]}
base = mean(metrics["step0"]["pre"]["updates_per_s"])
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
            "decode_p50_ms": decode_p50(run),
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
print("arm N | pass | worst p95 | updates min | service p50 ms | decode p50 ms | updates/s | util | GPU MiB")
for arm in arms:
    for n, reps in metrics["points"][arm].items():
        cell = lambda key, fmt, scale=1: ", ".join(fmt % (rep[key] * scale) for rep in reps.values())
        print(f"{arm} {n} | {sum(rep['pass'] for rep in reps.values())}/{len(reps)} | {cell('lat_p95_worst', '%.3f')} | "
              f"{cell('updates_min', '%d')} | {cell('svc_p50_mean', '%.1f', 1000)} | "
              f"{', '.join('%.2f' % rep['decode_p50_ms'] if rep['decode_p50_ms'] is not None else '-' for rep in reps.values())} | "
              f"{cell('updates_per_s', '%.2f')} | {cell('gpu_util_mean', '%.0f')} | {cell('gpu_mem_mib_max', '%d')}")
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
    measure "$OUT/step0/${arm}_r$rep" contaminated "${COMMON[@]}" --n 1 --period 0 --max-updates 60 --warmup 3 \
      $OPTD --upload "$arm" || exit 1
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
      case " $(arm_grid "$arm") " in *" $users "*) ;; *) continue ;; esac
      run=$OUT/$arm/n$users/r$rep
      measure "$run" contaminated "${COMMON[@]}" --n "$users" --period 1 --slo 1 --duration 60 --warmup 3 $OPTD \
        --upload "$arm" || exit 1
      check_runs "$arm" "$run"
      result=$(verdict "$run")
      echo "$arm n=$users r$rep $result"
      [ "${result%% *}" = pass ] && passed[$arm]=1
    done
  done
  for arm in $ARMS; do
    [ "${fails[$arm]}" -ge 2 ] && continue
    case " $(arm_grid "$arm") " in *" $users "*) ;; *) continue ;; esac
    if [ "${passed[$arm]:-0}" = 1 ]; then fails[$arm]=0; else fails[$arm]=$((fails[$arm] + 1)); fi
  done
done
report
echo "G30 done"
