#!/usr/bin/env bash
# G23 (LOG.md), issue #6 step 1: a new knob for the per-user quality table, the Depth Anything V2 size. OptD spends
# 25.6 ms of a 60 ms update in the depth model with pinned frames (ViT-L, bf16; G22). How much faster is an update with ViT-B or
# ViT-S, what does it cost in the authors' DAVIS 2017 val PSNR, and how many users does each serve at 1 Hz?
# Exploratory lane.
#
# Setup (this branch): bench/capacity.py --depth-model vitl|vitb|vits (default vitl, the released config) builds
# StreamSplat's DepthAnythingWrapper with that size; davis_eval.py depth --model and davis_bear.depth make the DAVIS
# depth maps with it. Weights: the official Hugging Face files (reproduce.sh, sha256 checked). Nothing else changes:
# StreamSplat was trained with ViT-L depth, so ViT-B and ViT-S are inference-time swaps the model never saw.
# Arms, all G22's configuration carried forward, OptD with pinned frames (--batch 1 --cache --bf16 --nosync
# --no-checkpointing --graphs --depth-bf16 --pinned-inputs, compile off): vitl (the matched control), vitb, vits.
# Bug checks (exit 3): ViT-L bf16 depth maps of the shortest val sequence made twice are byte-equal (else run-to-run
# noise would blur the comparison); every timed run's ready lines carry its arm's depth model; the ViT-B and ViT-S
# maps differ from ViT-L's (a positive control: 100% equal means the flag did nothing).
# Step 0: N = batch = 1 back to back (--period 0 --max-updates 20 --warmup 3), arms interleaved, 2 repeats.
# Step 1, quality (G8's and G16's protocol): bf16 depth maps of the 30 val sequences (1,999 frames) with each model;
# davis_eval.py eval --bf16 on all 1,849 val windows with each model's maps; the authors' psnr_given (the two
# keyframes) and psnr_novel (the 4 middle frames), paired per window against vitl. compare-depth of each model's maps
# against vitl's (levels of 0..255): a proxy for how far the geometry prior moves, which same-view PSNR cannot see.
# Step 2: G16's 1 Hz protocol (period 1 s, phases evenly staggered, 60 s, 3 warm-ups; SLO p95 <= 1 s, 60/60, no OOM),
# N in 14..24 and 26, arms interleaved per N and repeat, 2 repeats, G2's stopping rule per arm; capacity = the
# largest N where both repeats pass.
# Known when this header was written: G16 (OptD 15.71 updates/s, capacity 14), G19-G21 (OptD 15.5-16.0, capacity
# 14-15), G22 (OptD with pinned frames 16.64 updates/s, depth stage 25.6 ms, capacity 15; 16 missed at 59/60). Before G19, outside this repository (the user's own harness at a locked
# 1800 MHz clock, the user's own PSNR at 288x512 on DAVIS val keyframes 24 frames apart, not the authors' metric):
# ViT-S -0.004 dB against ViT-L and a 4.2x faster depth stage; ViT-B 1.40x and ViT-S 1.63x ViT-L's throughput;
# rendered-depth agreement with ViT-L's, Pearson 0.992 (ViT-B) and 0.974 (ViT-S). Not results of this entry.
# Before the plan's approval: a dry run (outputs/scratch/g23-dry: --n 2, vits, service p50 38 ms over 3 updates,
# 2,938 MiB for the process) and ViT-S bf16 depth maps of judo (outputs/scratch/g23-smoke, 34 maps); not results.
# Frozen while this runs: bench/capacity.py, bench/sweep_lib.sh, experiments/streamsplat-repro/davis_eval.py and
# davis_bear.py, and this file.
#
# Registered in plan mode (approved 2026-11-30) (estimates):
#   P1 step 0: vitl 15.8-17.2 updates/s; vitb 1.20-1.45x vitl; vits 1.35-1.75x vitl. Refuted if vits <= vitb or
#      vitb < 1.10x vitl.
#   P2 depth stage p50 (svc_depth_p50, upload included) at step 0: vitb 0.40-0.65x vitl, vits 0.15-0.40x.
#   P3 quality against vitl, paired per window: vitb and vits change psnr_given and psnr_novel by -0.15 to +0.10 dB
#      in the mean, <= 3% of windows dropping > 0.5 dB. Refuted if either model's mean drops > 0.3 dB in either
#      metric, or > 5% of windows drop > 0.5 dB.
#   P4 depth maps against vitl's (reported): vitb mean <= 8 levels, vits <= 12.
#   P5 capacity: vitl 15-16; vitb 17-20; vits 20-24. Refuted if vitb's <= vitl's or vits's <= vitb's.
#   P6 each arm's capacity is 0.86-0.96x its step-0 throughput (G16's boundary 0.89).
#
# Usage: bash experiments/capacity/run_G23_depth-model-size.sh           (resumable)
#        bash experiments/capacity/run_G23_depth-model-size.sh metrics   (re-derive the metrics files)
set -u
cd "$(dirname "$0")/../.."
PY=python3
OUT=${G23_OUT:-outputs/capacity/G23}
. bench/sweep_lib.sh
OPTD="--batch 1 --cache --bf16 --nosync --no-checkpointing --graphs --depth-bf16 --pinned-inputs"
COMMON=(--model streamsplat --no-compile)
GRID="14 15 16 17 18 19 20 21 22 23 24 26"
ARMS="vitl vitb vits"
STREAMSPLAT=$(realpath third_party/StreamSplat)
DAVIS=$(realpath third_party/data/davis/DAVIS)
FRAMES=$DAVIS/JPEGImages/480p
VAL=$(cat "$DAVIS/ImageSets/2017/val.txt")
SHORTEST=$(for sequence in $VAL; do echo "$(ls "$FRAMES/$sequence" | wc -l) $sequence"; done | sort -n | head -1 | cut -d' ' -f2)
mkdir -p "$OUT/checks" "$OUT/davis"
QUALITY=$(realpath "$OUT/davis")
HELPERS=$PWD/experiments/streamsplat-repro

in_image() {  # gpu flag first ("--gpus all" or ""), then the command; G16's mounts, G23's quality dir writable
  local gpus=$1; shift
  docker run --rm $gpus --network none --user "$(id -u):$(id -g)" -e HOME=/tmp -e TORCH_HOME=/torch_home \
    -e USER="$USER" -e PYTHONPATH="$STREAMSPLAT" -w "$STREAMSPLAT" -v "$PWD:$PWD:ro" \
    -v "$STREAMSPLAT:$STREAMSPLAT:ro" -v "$HOME/.cache/torch:/torch_home:ro" -v "$DAVIS:$DAVIS:ro" \
    -v "$QUALITY:$QUALITY" streamsplat:5d686e9 "$@"
}

check_runs() {  # check_runs <arm> <run-dir>...: each server's ready lines record the arm's depth model
  "$PY" - "$@" <<'EOF' || exit 3
import json, sys
from pathlib import Path
arm, runs = sys.argv[1], sys.argv[2:]
for run in map(Path, runs):
    seen = {row["depth_model"] for log in run.glob("user*.jsonl") for row in map(json.loads, log.read_text().splitlines())
            if row["event"] == "ready"}
    if seen != {arm}:
        sys.exit(f"{run}: the server recorded depth model {seen} in arm {arm}: a bug")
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
    metrics["step0"][arm] = {"updates_per_s": [updates_per_s(run) for run in runs], "svc_p50_ms": [u["svc_p50"] * 1000 for u in users],
                             "svc_depth_p50_ms": [u["svc_depth_p50"] * 1000 for u in users]}
base = metrics["step0"]["vitl"]
for arm in arms:
    if metrics["step0"][arm]["updates_per_s"] and base["updates_per_s"]:
        metrics["step0"][arm]["ratio"] = mean(metrics["step0"][arm]["updates_per_s"]) / mean(base["updates_per_s"])
        metrics["step0"][arm]["depth_ratio"] = mean(metrics["step0"][arm]["svc_depth_p50_ms"]) / mean(base["svc_depth_p50_ms"])
print("step 0:", json.dumps(metrics["step0"], indent=1))

quality = out / "davis"
rows = {arm: {(row["seq"], row["start"]): row for row in map(json.loads, open(quality / f"{arm}_windows.jsonl"))}
        for arm in arms if (quality / f"{arm}.eval.done").exists()}
if "vitl" in rows:
    metrics["quality"] = {}
    for arm in rows:
        entry = {"windows": len(rows[arm])}
        if arm != "vitl":
            assert rows[arm].keys() == rows["vitl"].keys(), f"{arm}'s windows differ from vitl's: a bug"
        for key in ("psnr_given", "psnr_novel"):
            entry[f"{key}_mean"] = mean([row[key] for row in rows[arm].values()])
            if arm != "vitl":
                change = sorted(rows[arm][w][key] - rows["vitl"][w][key] for w in rows[arm])
                entry[f"{key}_change"] = {"mean": mean(change), "min": change[0], "max": change[-1],
                                          "share_dropping_over_0.5_dB": sum(c < -0.5 for c in change) / len(change)}
        compared = quality / f"{arm}_against_vitl.json"
        if compared.exists():
            entry["depth_maps_against_vitl"] = {k: v for k, v in json.loads(compared.read_text()).items() if k != "per_map"}
        metrics["quality"][arm] = entry
    print("quality:", json.dumps(metrics["quality"], indent=1))

def point(run):
    summary = json.loads((run / "summary.json").read_text())
    users = summary["users"]
    return {"pass": summary["all_meet_slo"] and not summary["foreign_procs"], "contaminated": bool(summary["foreign_procs"]),
            "lat_p95_worst": max(u["lat_p95"] or 99 for u in users), "updates_min": min(u["updates"] for u in users),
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
    if metrics["step0"][arm]["updates_per_s"]:
        metrics.setdefault("capacity_over_step0", {})[arm] = metrics["capacity"][arm] / mean(metrics["step0"][arm]["updates_per_s"])
print("capacity (both repeats):", metrics["capacity"], "| over step 0:", metrics.get("capacity_over_step0"))
print("arm N | pass | worst p95 | updates min | service p50 ms | depth stage p50 ms | updates/s | util | GPU MiB")
for arm in arms:
    for n, reps in metrics["points"][arm].items():
        cell = lambda key, fmt, scale=1: ", ".join(fmt % (rep[key] * scale) for rep in reps.values())
        print(f"{arm} {n} | {sum(rep['pass'] for rep in reps.values())}/{len(reps)} | {cell('lat_p95_worst', '%.3f')} | "
              f"{cell('updates_min', '%d')} | {cell('svc_p50_mean', '%.1f', 1000)} | {cell('svc_depth_p50_mean', '%.1f', 1000)} | "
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
nvidia-smi --query-gpu=name,driver_version,clocks.sm,clocks.max.sm --format=csv > "$OUT/checks/clocks.txt"
idle=$(for i in 1 2 3 4 5 6 7 8 9 10; do nvidia-smi --query-gpu=clocks.sm --format=csv,noheader,nounits | head -1; sleep 1; done | sort -n | head -1)
if [ "$idle" -gt 1000 ]; then  # the lowest of 10 idle samples (G19); G16 ran at default clocks
  echo "the idle SM clock is $idle MHz: the clocks look locked (sudo nvidia-smi -rgc resets them)"; exit 1
fi

# bug check: the depth maps are deterministic
if [ ! -f "$OUT/checks/determinism.ok" ]; then
  rm -rf "$QUALITY/determinism"
  for copy in a b; do
    in_image "--gpus all" python "$HELPERS/davis_eval.py" depth --bf16 --model vitl "$FRAMES" "$QUALITY/determinism/$copy" \
      "$SHORTEST" > "$OUT/checks/determinism_$copy.log" 2>&1 || { echo "the determinism depth run failed"; exit 1; }
  done
  diff -rq "$QUALITY/determinism/a/$SHORTEST" "$QUALITY/determinism/b/$SHORTEST" > /dev/null \
    || { echo "ViT-L bf16 depth maps differ between two runs of $SHORTEST: nondeterministic, a bug for this design"; exit 3; }
  touch "$OUT/checks/determinism.ok"
fi
echo "depth maps of $SHORTEST are byte-equal across two runs"

# step 0
for rep in 1 2; do
  for arm in $ARMS; do
    measure "$OUT/step0/${arm}_r$rep" contaminated "${COMMON[@]}" --n 1 --period 0 --max-updates 20 --warmup 3 $OPTD \
      --depth-model "$arm" || exit 1
    check_runs "$arm" "$OUT/step0/${arm}_r$rep"
  done
done
report > /dev/null

# step 1, quality
for arm in $ARMS; do
  if [ ! -f "$QUALITY/$arm.depth.done" ]; then
    wait_free
    in_image "--gpus all" python "$HELPERS/davis_eval.py" depth --bf16 --model "$arm" "$FRAMES" "$QUALITY/${arm}_depth" $VAL \
      > "$QUALITY/${arm}_depth.log" 2>&1 || { echo "the $arm depth maps failed; read $QUALITY/${arm}_depth.log"; exit 1; }
    for sequence in $VAL; do
      [ "$(ls "$FRAMES/$sequence" | wc -l)" = "$(ls "$QUALITY/${arm}_depth/$sequence"/*_pred.png | wc -l)" ] \
        || { echo "$arm depth maps missing for $sequence"; exit 1; }
    done
    touch "$QUALITY/$arm.depth.done"
  fi
done
for arm in vitb vits; do
  if [ ! -f "$QUALITY/${arm}_against_vitl.json" ]; then
    in_image "" python "$HELPERS/davis_eval.py" compare-depth "$QUALITY/${arm}_depth" "$QUALITY/vitl_depth" \
      "$QUALITY/${arm}_against_vitl.json" $VAL > /dev/null || { echo "the $arm depth comparison failed"; exit 1; }
  fi
  "$PY" -c 'import json, sys; sys.exit(json.load(open(sys.argv[1]))["equal_share_mean"] == 1)' "$QUALITY/${arm}_against_vitl.json" \
    || { echo "$arm depth maps equal vitl's: the flag did nothing, a bug"; exit 3; }
done
for arm in $ARMS; do
  if [ ! -f "$QUALITY/$arm.eval.done" ]; then
    wait_free
    rm -f "$QUALITY/${arm}_windows.jsonl"  # a partial evaluation is redone whole
    in_image "--gpus all" python "$HELPERS/davis_eval.py" eval --bf16 "$FRAMES" "$QUALITY/${arm}_depth" "$QUALITY/${arm}_windows.jsonl" \
      val $VAL > "$QUALITY/${arm}_eval.log" 2>&1 || { echo "the $arm evaluation failed; read $QUALITY/${arm}_eval.log"; exit 1; }
    touch "$QUALITY/$arm.eval.done"
  fi
done

# step 2, the 1 Hz sweep (G2's stopping rule per arm)
declare -A fails
for arm in $ARMS; do fails[$arm]=0; done
for users in $GRID; do
  declare -A passed=()
  for rep in 1 2; do
    for arm in $ARMS; do
      [ "${fails[$arm]}" -ge 2 ] && continue
      run=$OUT/$arm/n$users/r$rep
      measure "$run" contaminated "${COMMON[@]}" --n "$users" --period 1 --slo 1 --duration 60 --warmup 3 $OPTD \
        --depth-model "$arm" || exit 1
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
  stopped=1
  for arm in $ARMS; do [ "${fails[$arm]}" -ge 2 ] || stopped=0; done
  [ "$stopped" = 1 ] && break
done
report
echo "G23 done"
