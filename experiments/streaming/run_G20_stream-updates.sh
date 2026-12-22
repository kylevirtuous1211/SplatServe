#!/usr/bin/env bash
# G20 (LOG.md), issue #2. Every update's Gaussians stay on the GPU; the server only records times. How large is an
# update on the wire in each format, what does each format cost in image quality, and how much capacity does
# serializing and sending every update cost at G16's 1 Hz protocol? Exploratory lane.
#
# Setup (this branch, on top of G19's): bench/update_format.py defines one update as a message (SSU1: magic, JSON
# header, the five pred_gs fields; docs/update-format.md): fp32, fp16, or q8 (per-channel min/step, xyz uint16,
# the rest uint8), encoded on the GPU with one host copy. bench/capacity.py --stream <fmt>: after each update the
# server thread encodes it (its time counts against capacity: the next update waits) and hands it to a WebSocket
# server thread (websockets 12.0, already in the image), one connection per user on 127.0.0.1; the viewers,
# bench/stream_client.py, run in the server's container and log each receive time. With --stream the SLO holds on
# delivery (receive time minus release, p95 <= 1 s, every update delivered); --stream off is G16's server.
# Arms, all G16's OptD server (--batch 1 --cache --bf16 --nosync --no-checkpointing --graphs --depth-bf16):
#   off (the matched control), fp32, fp16, q8.
# Bug checks (exit 3): probes/update_format_check.py (no GPU: round trips within each format's precision,
# alignment, the transport with 2 users and the recorded files); every timed run's ready lines carry its arm.
# Step A, formats (experiments/streaming/format_quality.py, GPU, one process): the clip's 63 updates, each encoded,
# decoded and rendered with StreamSplat's renderer at t = 0, 0.5, 1; bytes, encode and decode ms, PSNR against the
# fp32 render, keyframe PSNR (t = 0 and 1 against the input frames). The unit is the update (n = 63, one clip).
# Step 0: N = batch = 1 back to back (--period 0 --max-updates 20 --warmup 3), the four arms interleaved, 2 repeats.
# Step 1: G16's 1 Hz protocol (period 1 s, phases evenly staggered, 60 s, 3 warm-ups, compile off, SLO p95 <= 1 s),
# N in 12 13 14 15 16, the four arms interleaved per N and repeat, 2 repeats; an arm stops after two consecutive N
# where neither repeat passes (G2's rule); capacity = the largest N where both repeats pass.
# Step 2, recordings for the viewer (#3, #8), not measurements: N = 4, 60 s, q8 with all 4 users recorded, and fp16
# with user 0 recorded; every file must decode (else exit 1).
# Known when this header was written: G16 and G19 (OptD 15.6-15.7 updates/s, capacity 14, service 62-65 ms under
# load); the update's fields (73,728 Gaussians; xyz [N,2,3], rot [N,2,4], scale [N,2], opacity [N,3], rgb [N,3], fp32).
# Before the plan's approval: the format check passed (fp32 6,488,592 bytes, fp16 3,244,560, q8 2,065,904 on synthetic
# data); a smoke run of step A on the first 2 updates (outputs/scratch/g20-smoke: encode 1.3-5.1 ms, decode 1.7-5.4 ms,
# fp16 53-58 dB and q8 62-63 dB against fp32, keyframe PSNR within 0.02 dB); a dry run (outputs/scratch/g20-dry: --n 2,
# q8, user 0 recorded: delivery 14 ms after the server's end, serialization 2-3 ms). Their numbers are not results.
# Frozen while this runs: bench/capacity.py, bench/update_format.py, bench/stream_client.py, bench/sweep_lib.sh,
# probes/update_format_check.py, experiments/streaming/format_quality.py and this file.
#
# Registered in plan mode (approved 2026-11-29) (estimates):
#   P1 bytes per update (step A): fp32 6.49 MB, fp16 3.24 MB, q8 2.07 MB, each +- 0.1%.
#   P2 encode ms (step A, idle GPU), mean: fp32 2-8, fp16 1-5, q8 1-5; decode (numpy) 1-10 ms. Reported.
#   P3 quality (step A, mean over the 63 updates): fp16 and q8 renders >= 45 dB against fp32 at every t; keyframe
#      PSNR within 0.05 dB of fp32's. Refuted if either format's keyframe PSNR drops > 0.2 dB.
#   P4 step 0: off 15.0-16.5 updates/s; fp16 and q8 0.90-0.98x off, fp32 0.85-0.96x. Refuted if q8 < 0.85x.
#   P5 capacity: off 14 (13-14); q8 14 (13-14); fp16 13-14; fp32 13 (12-14). Refuted if q8's is below off's minus 1.
#   P6 at N = 12, worst user's delivery p95 minus server p95: q8 and fp16 <= 50 ms, fp32 <= 80 ms.
#      Refuted if q8's > 150 ms.
#   P7 recordings: 240 q8 files of about 2.07 MB and 60 fp16 files of about 3.24 MB, every one decodes.
#
# Usage: bash experiments/streaming/run_G20_stream-updates.sh           (resumable)
#        bash experiments/streaming/run_G20_stream-updates.sh metrics   (re-derive outputs/streaming/G20/metrics.json)
set -u
cd "$(dirname "$0")/../.."
PY=python3
OUT=${G20_OUT:-outputs/streaming/G20}
. bench/sweep_lib.sh
OPTD="--batch 1 --cache --bf16 --nosync --no-checkpointing --graphs --depth-bf16"
COMMON=(--model streamsplat --no-compile)
GRID="12 13 14 15 16"
ARMS="off fp32 fp16 q8"
VIDEO=$("$PY" -c 'import sys; sys.path.insert(0, "bench"); import capacity; print(capacity.VIDEO)')
STREAMSPLAT=$(realpath third_party/StreamSplat)
mkdir -p "$OUT/checks" "$OUT/formats"
FORMATS_DIR=$(realpath "$OUT/formats")

in_image() {  # gpu flag first ("--gpus all" or ""), then the command
  local gpus=$1; shift
  docker run --rm $gpus --network none --user "$(id -u):$(id -g)" -e HOME=/tmp -e TORCH_HOME=/torch_home \
    -e PYTHONPATH="$STREAMSPLAT" -w "$STREAMSPLAT" -v "$PWD:$PWD:ro" -v "$STREAMSPLAT:$STREAMSPLAT:ro" \
    -v "$HOME/.cache/torch:/torch_home:ro" -v "$(dirname "$VIDEO"):$(dirname "$VIDEO"):ro" -v "$FORMATS_DIR:$FORMATS_DIR" \
    streamsplat:5d686e9 "$@"
}

check_runs() {  # check_runs <arm> <run-dir>...: each server's ready lines record the arm's --stream
  "$PY" - "$@" <<'EOF' || exit 3
import json, sys
from pathlib import Path
arm, runs = sys.argv[1], sys.argv[2:]
for run in map(Path, runs):
    seen = {row["stream"] for log in run.glob("user*.jsonl") for row in map(json.loads, log.read_text().splitlines())
            if row["event"] == "ready"}
    if seen != {arm}:
        sys.exit(f"{run}: the server recorded stream {seen} in arm {arm}: a bug")
EOF
}

report() {
  "$PY" - "$OUT" "$GRID" "$ARMS" <<'EOF'
import json, statistics, sys
from pathlib import Path
out, grid, arms = Path(sys.argv[1]), [int(n) for n in sys.argv[2].split()], sys.argv[3].split()
mean = lambda values: sum(values) / len(values) if values else None
metrics = {}
rows = [json.loads(line) for line in (out / "formats/formats.jsonl").read_text().splitlines()] if (out / "formats/formats.jsonl").exists() else []
if rows:
    metrics["formats"] = {"updates": len(rows), "fp32_keyframe_psnr": mean([mean(row["fp32_keyframe_psnr"]) for row in rows])}
    for fmt in ("fp32", "fp16", "q8"):
        entry = {key: mean([row[fmt][key] for row in rows]) for key in ("bytes", "encode_ms", "decode_ms")}
        entry["keyframe_psnr_change"] = mean([mean(row[fmt]["keyframe_psnr"]) - mean(row["fp32_keyframe_psnr"]) for row in rows])
        entry["keyframe_psnr_change_min"] = min(mean(row[fmt]["keyframe_psnr"]) - mean(row["fp32_keyframe_psnr"]) for row in rows)
        if fmt != "fp32":
            finite = lambda values: [value for value in values if value is not None]  # None: the render was identical
            entry["psnr_vs_fp32_by_t"] = [mean(finite([row[fmt]["psnr_vs_fp32"][t] for row in rows])) for t in range(3)]
            entry["psnr_vs_fp32_min"] = min(finite([value for row in rows for value in row[fmt]["psnr_vs_fp32"]]), default=None)
            entry["identical_renders"] = sum(value is None for row in rows for value in row[fmt]["psnr_vs_fp32"])
        metrics["formats"][fmt] = entry
    print("formats:", json.dumps(metrics["formats"], indent=1))

def updates_per_s(run):
    rows = [json.loads(line) for log in sorted(run.glob("user*.jsonl")) for line in log.read_text().splitlines()]
    rows = [row for row in rows if row["event"] == "update"]
    return len(rows) / (max(row["end"] for row in rows) - min(row["start"] for row in rows)) if rows else None

metrics["step0"] = {}
for arm in arms:
    runs = [out / "step0" / f"{arm}_r{rep}" for rep in (1, 2) if (out / "step0" / f"{arm}_r{rep}" / "summary.json").exists()]
    metrics["step0"][arm] = {"updates_per_s": [updates_per_s(run) for run in runs],
                             "ser_p50_ms": [json.loads((run / "summary.json").read_text())["users"][0].get("ser_p50", 0) * 1000 for run in runs]}
off = mean(metrics["step0"]["off"]["updates_per_s"]) if metrics["step0"]["off"]["updates_per_s"] else None
for arm in arms:
    if off and metrics["step0"][arm]["updates_per_s"]:
        metrics["step0"][arm]["ratio_to_off"] = mean(metrics["step0"][arm]["updates_per_s"]) / off
print("step 0:", json.dumps(metrics["step0"]))

def point(run):
    summary = json.loads((run / "summary.json").read_text())
    users = summary["users"]
    streamed = "dlv_p95" in users[0]
    return {"pass": summary["all_meet_slo"] and not summary["foreign_procs"], "contaminated": bool(summary["foreign_procs"]),
            "lat_p95_worst": max(u["lat_p95"] or 99 for u in users),
            "dlv_p95_worst": max(u["dlv_p95"] or 99 for u in users) if streamed else None,
            "delivered_min": min(u["delivered"] for u in users) if streamed else None,
            "updates_min": min(u["updates"] for u in users), "ser_p50_mean": mean([u["ser_p50"] for u in users]) if streamed else None,
            "bytes_p50": mean([u["bytes_p50"] for u in users]) if streamed else None,
            "svc_p50_mean": mean([u["svc_p50"] for u in users]), "updates_per_s": updates_per_s(run),
            "gpu_util_mean": summary["gpu_util_mean"], "gpu_mem_mib_max": summary["gpu_mem_mib_max"]}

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
print("arm N | pass | worst server p95 | worst delivery p95 | delivered min | serialize p50 ms | service p50 ms | updates/s | util")
for arm in arms:
    for n, reps in metrics["points"][arm].items():
        cell = lambda key, fmt: ", ".join("-" if rep[key] is None else fmt % rep[key] for rep in reps.values())
        print(f"{arm} {n} | {sum(rep['pass'] for rep in reps.values())}/{len(reps)} | {cell('lat_p95_worst', '%.3f')} | "
              f"{cell('dlv_p95_worst', '%.3f')} | {cell('delivered_min', '%d')} | "
              f"{', '.join('-' if rep['ser_p50_mean'] is None else '%.1f' % (rep['ser_p50_mean'] * 1000) for rep in reps.values())} | "
              f"{', '.join('%.1f' % (rep['svc_p50_mean'] * 1000) for rep in reps.values())} | {cell('updates_per_s', '%.2f')} | {cell('gpu_util_mean', '%.0f')}")
if (out / "record.json").exists():
    metrics["recordings"] = json.loads((out / "record.json").read_text())
    print("recordings:", metrics["recordings"])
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

# bug check, no GPU
if [ ! -f "$OUT/checks/format.ok" ]; then
  in_image "" python "$PWD/probes/update_format_check.py" > "$OUT/checks/format.log" 2>&1
  grep -q UPDATE_FORMAT_OK "$OUT/checks/format.log" || { echo "the format check failed: a bug; read $OUT/checks/format.log"; exit 3; }
  touch "$OUT/checks/format.ok"
fi
grep -E "bytes|transport" "$OUT/checks/format.log"

# step A, formats
if [ ! -f "$OUT/formats/done" ]; then
  wait_free
  rm -f "$OUT/formats/formats.jsonl"
  in_image "--gpus all" python -O "$PWD/experiments/streaming/format_quality.py" "$VIDEO" "$FORMATS_DIR/formats.jsonl" \
    > "$OUT/formats/run.log" 2>&1
  grep -q "FORMAT_QUALITY_DONE 63" "$OUT/formats/run.log" || { echo "step A failed; read $OUT/formats/run.log"; exit 1; }
  touch "$OUT/formats/done"
fi

# step 0
for rep in 1 2; do
  for arm in $ARMS; do
    measure "$OUT/step0/${arm}_r$rep" contaminated "${COMMON[@]}" --n 1 --period 0 --max-updates 20 --warmup 3 $OPTD \
      --stream "$arm" || exit 1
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
        --stream "$arm" || exit 1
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

# step 2, recordings for the viewer
for spec in "q8 4" "fp16 1"; do
  set -- $spec
  measure "$OUT/record/$1" contaminated "${COMMON[@]}" --n 4 --period 1 --slo 1 --duration 60 --warmup 3 $OPTD \
    --stream "$1" --record-users "$2" || exit 1
done
"$PY" - "$OUT/record" <<'EOF' > "$OUT/record.json" || { echo "a recording does not decode"; exit 1; }
import json, sys
from pathlib import Path
sys.path.insert(0, "bench")
import update_format  # numpy only on the decode path
root = Path(sys.argv[1])
summary = {}
for fmt in ("q8", "fp16"):
    files = sorted((root / fmt / "record").glob("user*/*.ssu"))
    sizes = []
    for path in files:
        header, fields = update_format.decode(path.read_bytes())
        assert header["format"] == fmt and fields["xyz"].shape == (header["count"], 2, 3), path
        sizes.append(path.stat().st_size)
    summary[fmt] = {"files": len(files), "users": len({path.parent.name for path in files}),
                    "mean_bytes": sum(sizes) / len(sizes), "total_bytes": sum(sizes)}
print(json.dumps(summary))
EOF
report
echo "G20 done"
