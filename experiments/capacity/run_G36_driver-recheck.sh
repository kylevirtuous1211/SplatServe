#!/usr/bin/env bash
# G36 (LOG.md): plan `misty-painting-summit`, Plan B step 0, registered as G34 and approved in plan mode on
# 2026-12-09. G34 and G35 belong to open PRs #32 (live server capacity) and #31 (review findings), so this entry
# takes the next free number; the registration is otherwise as approved.
#
# Question. G16 and G18 ran under NVIDIA driver 595.91.07; this machine's driver is 595.112.07 since an automatic
# update. Does G16's baseline still hold? Quotable verification lane, like G18.
#
# Registration (verbatim intent):
# - Method: on develop, the equivalent of `./reproduce.sh smoke` (G16's two arms, fast and depthbf16, back to back,
#   2 repeats each, plus G8's quality on the 2 shortest DAVIS val sequences); on the top branch (the same commit:
#   develop 5adf04e has every PR merged) at its default settings, the same back-to-back throughput, plus a small
#   1 Hz capacity grid; probes/pinned_upload_check.py (needs the GPU; never run on the top branch before); G31's MPS
#   step 0, 35% against 100% SM share (the driver may have changed MPS behaviour).
# - Success criterion (G18's standard): each arm's back-to-back rate within +-5% of G16, the depthbf16/fast ratio
#   within +-5% of 1.350, capacity still 10 (fast) and 14 (depthbf16).
# - Null: G16's raw numbers (tag full-2026-11-25, results/capacity/G16/metrics.json; G8's windows in
#   results/streamsplat-repro/G8/windows.jsonl).
# - Before starting: CPU quiet, 1-minute load average below 8 for 10 minutes (G21's practice).
# - If it holds: old numbers stand, only re-run the fixed experiments. If not: every main result must be re-run
#   under the new driver.
#
# Operational reading, fixed before any number (a reading, not a change):
# - The smoke is reproduce.sh's own smoke(), taken from that file unchanged except its output directory
#   ($G/smoke instead of outputs/reproduce/smoke, which holds older runs that measure would reuse), with its own
#   comparison against the tag: step 0 fast r1, depthbf16 r1, fast r2, depthbf16 r2 (N = batch = 1, --period 0
#   --max-updates 20 --warmup 3, compile off), then G8's fp32 depth maps and evaluation on car-shadow and judo.
# - "Default settings" = the configuration the top branch's server runs (README, Live server: OptD with ViT-S depth,
#   G16, G22, G23) as capacity.py flags: --batch 1 --cache --bf16 --nosync --no-checkpointing --graphs --depth-bf16
#   --pinned-inputs --depth-model vits, i.e. G23's vits arm; the live server's JPEG thread and q8 updates are left
#   out because G22's and G23's numbers had neither. Step 0 as above, 2 repeats.
# - "Small 1 Hz capacity grid" = G16's step-2 protocol (period 1 s, phases evenly staggered, 60 s, 3 warm-ups,
#   compile off; pass = p95 <= 1.0 s, 60/60 updates, no OOM) for fast at N = 10 and 11 and depthbf16 at N = 14 and
#   15, arms interleaved per N (fast 10, depthbf16 14, fast 11, depthbf16 15), 2 repeats. "Capacity still 10 and
#   14" = both repeats pass at 10 / 14 and at least one repeat fails at 11 / 15.
# - Report-only, no registered threshold: the default-settings rate (next to G23's vits 24.52, 24.67 and G22's,
#   G23's and G30's ViT-L OptD with pinned frames) and G31's 35%/100% ratio (next to G31's 0.72x; its header's dry
#   run gave 0.71x). pinned_upload_check passes or fails by its own assertions (PINNED_UPLOAD_OK).
# - The quiet-CPU wait runs before the first step, and again before any later step that starts at a 1-minute load
#   average of 8 or more. Every step stamps the driver, the image id, git HEAD and /proc/loadavg at its start and
#   end into $G/stamps/.
# - Order: quiet wait, pinned check, smoke, default step 0, grid, MPS step 0 (G31's server and flags: OptD with
#   pinned frames, ViT-L, --n 1 --period 0 --max-updates 60 --mps --sm-share 100 then 35, 2 repeats), then
#   check_no_mps. Every timed run's server ready lines must carry its arm's depth_bf16, pinned_inputs, depth_model
#   (and sm_share under MPS), else a bug (exit 3).
# - Added after the runner's review, before any timed run: a grid run that measure gives up on leaves the grid
#   incomplete, which is a bug (exit 1, as for a missing smoke, default or MPS run), never a capacity change; and
#   while each step runs, /proc/loadavg is sampled every 5 s into the step's loadavg.txt, with each step's maximum
#   in metrics.json, a record and not a pass rule (the registration has none for mid-run load; G21 reported it).
#
# Known when this header was written: G16 (fast 11.62, 11.66; depthbf16 15.84, 15.59 updates/s; ratio 1.350;
# capacity 10 and 14; depthbf16 at 15 passed r1 and failed r2), G18 (595.91.07: -3.0% and -2.9%, ratio +0.1%), G21
# (a CPU-only sweep at load 30 slowed one user by about 25%), G22/G23/G30 (ViT-L OptD with pinned frames 16.63-16.73
# updates/s), G23 (vits 24.52, 24.67), G31 (16.32 and 11.73 updates/s, 0.72x). Before this runner was committed:
# capacity.py's --dry-run with the default-settings flags through this worktree's symlinked outputs/ and
# third_party/ on the GPU (2026-12-11 09:15Z, outputs/scratch/g36-dry: 2 users, 3 updates each, ready lines with
# depth_bf16, pinned_inputs and vits; "dry run OK"); not a result.
# Frozen while this runs: bench/, probes/, reproduce.sh, experiments/streamsplat-repro/davis_eval.py, third_party/
# and this file.
#
# Usage: bash experiments/capacity/run_G36_driver-recheck.sh           (resumable)
#        bash experiments/capacity/run_G36_driver-recheck.sh metrics   (re-derive outputs/capacity/G36/metrics.json)
#        bash experiments/capacity/run_G36_driver-recheck.sh control   (post-hoc, after the registered run failed, not
#        registered and no pass rule: step 0 at the tag's code against this commit's, interleaved, to tell a code
#        change from the driver or the machine)
set -u
cd "$(dirname "$0")/../.."
ROOT=$PWD
PY=python3
G=$(realpath -m "${G36_OUT:-outputs/capacity/G36}")
OUT=$G
. bench/sweep_lib.sh
export STREAMSPLAT_IMAGE=streamsplat:5d686e9
STREAMSPLAT=$(realpath third_party/StreamSplat)
DATA=$ROOT/third_party/data
REFERENCE=full-2026-11-25
FAST_FLAGS="--cache --bf16 --nosync --no-checkpointing --graphs"
OPTD_PINNED=(--model streamsplat --no-compile --batch 1 $FAST_FLAGS --depth-bf16 --pinned-inputs)
SMOKE_COMPARE=$(sed -n '/^smoke() {/,/^}/p' reproduce.sh | sed -n "/<<'EOF'\$/,/^EOF\$/p" | sed '1d;$d')
SMOKE=$(sed -n '/^in_image() {/,/^}/p; /^smoke() {/,/^}/p' reproduce.sh |
        sed 's|local OUT=\$ROOT/outputs/reproduce/smoke |local OUT=$G/smoke |')
[[ $SMOKE == *'local OUT=$G/smoke '* && $SMOKE_COMPARE == *published* ]] || { echo "reproduce.sh's smoke changed: a bug"; exit 1; }
eval "$SMOKE"
mkdir -p "$G/stamps" "$G/checks"

stamp() {  # stamp <step> <start|end>
  { echo "== $2 $(date -u +%FT%TZ)"
    nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
    docker image inspect --format '{{.Id}}' "$STREAMSPLAT_IMAGE"
    echo "HEAD $(git rev-parse HEAD) dirty=$(git status --porcelain | wc -l)"
    echo "loadavg $(cat /proc/loadavg)"; } >> "$G/stamps/$1.txt"
}

quiet_cpu() {  # 60 samples 10 s apart (10 minutes) in a row with the 1-minute load average below 8
  local quiet=0 load
  echo "waiting for 10 quiet minutes (1-minute load average < 8)"
  until [ "$quiet" -ge 60 ]; do
    load=$(cut -d' ' -f1 /proc/loadavg)
    echo "$(date -u +%FT%TZ) $load" >> "$G/stamps/quiet_cpu.txt"
    if awk -v x="$load" 'BEGIN { exit !(x < 8) }'; then quiet=$((quiet + 1)); else quiet=0; fi
    sleep 10
  done
}

SAMPLER=
trap '[ -n "$SAMPLER" ] && kill "$SAMPLER" 2>/dev/null' EXIT
begin() {  # begin <step> <dir>: quiet wait if loaded, stamp, then /proc/loadavg every 5 s into <dir>/loadavg.txt
  awk '{ exit !($1 >= 8) }' /proc/loadavg && quiet_cpu
  stamp "$1" start
  mkdir -p "$2"
  while :; do echo "$(date -u +%FT%TZ) $(cat /proc/loadavg)"; sleep 5; done >> "$2/loadavg.txt" &
  SAMPLER=$!
}

finish() {  # finish <step>
  kill "$SAMPLER"
  wait "$SAMPLER" 2>/dev/null
  SAMPLER=
  stamp "$1" end
}

check_runs() {  # check_runs '<ready fields as JSON>' <run>...: every server ready line carries the arm's switches
  "$PY" - "$@" <<'EOF' || exit 3
import json, sys
from pathlib import Path
want, runs = json.loads(sys.argv[1]), sys.argv[2:]
for run in map(Path, runs):
    ready = [row for log in run.glob("user*.jsonl") for row in map(json.loads, log.read_text().splitlines())
             if row["event"] == "ready"]
    got = [{key: row.get(key) for key in want} for row in ready]
    if not ready or any(fields != want for fields in got):
        sys.exit(f"{run}: ready lines {got}, not {want}: a bug")
EOF
}

report() {
  "$PY" - "$G/smoke" "$G/smoke/reference" <<< "$SMOKE_COMPARE"
  OUT=$G/grid metrics fast depthbf16 > /dev/null
  "$PY" - "$G" <<'EOF'
import json, re, sys
from pathlib import Path
g = Path(sys.argv[1])
mean = lambda values: sum(values) / len(values) if values else None

def updates_per_s(run):  # bench/sweep_lib.sh's definition (G16, G22, G23)
    rows = [json.loads(line) for log in sorted(run.glob("user*.jsonl")) for line in log.read_text().splitlines()]
    rows = [row for row in rows if row["event"] == "update"]
    return len(rows) / (max(row["end"] for row in rows) - min(row["start"] for row in rows))

def updates_per_s_g31(run):  # G31's definition, for its step 0
    rows = [json.loads(line) for log in sorted(run.glob("user*.jsonl")) for line in log.read_text().splitlines()]
    ends = sorted(row["end"] for row in rows if row["event"] == "update")
    return (len(ends) - 1) / (ends[-1] - ends[0])

def step0(runs, rate):
    found = [run for run in runs if (run / "summary.json").exists()]
    users = [json.loads((run / "summary.json").read_text())["users"][0] for run in found]
    return {"runs": [run.name for run in found], "updates_per_s": [rate(run) for run in found],
            "svc_p50_ms": [user["svc_p50"] * 1000 for user in users],
            "svc_depth_p50_ms": [user["svc_depth_p50"] * 1000 for user in users],
            "contaminated": [bool(json.loads((run / "summary.json").read_text())["foreign_procs"]) for run in found]}

metrics = {"smoke": json.loads((g / "smoke/metrics.json").read_text())}
smoke = metrics["smoke"]
smoke["step0"] = {arm: step0([g / f"smoke/step0/{arm}_r{rep}" for rep in (1, 2)], updates_per_s) for arm in ("fast", "depthbf16")}
smoke["step0"]["ratio_per_repeat"] = [d / f for f, d in zip(smoke["step0"]["fast"]["updates_per_s"], smoke["step0"]["depthbf16"]["updates_per_s"])]

def per_update(run):  # each update's service and depth stage, and nvidia-smi's GPU utilization (s after the first start, %)
    rows = [row for row in map(json.loads, (run / "user0.jsonl").read_text().splitlines()) if row["event"] == "update"]
    start, end = rows[0]["start"], rows[-1]["end"]
    return {"service_ms": [round(row["service"] * 1000, 1) for row in rows],
            "depth_ms": [round(row["service_depth"] * 1000, 1) for row in rows],
            "gpu_util": [[round(s["t"] - start, 2), int(s["gpu"].split(",")[0])]
                         for s in map(json.loads, (run / "smi.jsonl").read_text().splitlines()) if start <= s["t"] <= end]}
smoke["step0"]["per_update"] = {run.name: per_update(run) for run in sorted((g / "smoke/step0").glob("*_r?"))}

grid = json.loads((g / "grid/metrics.json").read_text())
g16 = json.loads((g / "smoke/reference/capacity/G16/metrics.json").read_text())
metrics["grid"] = {"points": grid["points"], "G16_points": {}}
capacity_holds = {}
for arm, (low, high) in {"fast": (10, 11), "depthbf16": (14, 15)}.items():
    points = grid["points"].get(arm, {})
    at = lambda n: [rep["pass"] for rep in points.get(str(n), {}).values()]
    assert len(at(low)) == 2 and len(at(high)) == 2, f"{arm}: grid incomplete, a bug and not a capacity change"
    capacity_holds[arm] = len(at(low)) == 2 and all(at(low)) and len(at(high)) == 2 and not all(at(high))
    metrics["grid"]["G16_points"][arm] = {str(n): {rep: {key: point[key] for key in ("pass", "lat_p95_max", "updates_min")}
                                                   for rep, point in sorted(g16["points"][arm][str(n)].items())}
                                          for n in (low, high)}
served = lambda points, arm, n: mean([rep["updates_per_s"] for rep in points[arm][str(n)].values()])
metrics["grid"]["ratio_depthbf16_15_over_fast_11"] = {"G36": served(grid["points"], "depthbf16", 15) / served(grid["points"], "fast", 11),
                                                      "G16": served(g16["points"], "depthbf16", 15) / served(g16["points"], "fast", 11)}

default = step0([g / f"default/step0/vits_r{rep}" for rep in (1, 2)], updates_per_s)
default["report_only_against"] = {"G23_vits": [24.52, 24.67], "G23_vitl_pinned": [16.73, 16.58],
                                  "G22_pinned": [16.63, 16.65], "G30_orig": [16.69, 16.41]}
default["ratio_to_G23_vits"] = mean(default["updates_per_s"]) / mean([24.52, 24.67]) if default["updates_per_s"] else None
metrics["default_settings"] = default

mps = {share: step0([g / f"mps/step0/share{share}_r{rep}" for rep in (1, 2)], updates_per_s_g31) for share in ("100", "35")}
if mps["100"]["updates_per_s"] and mps["35"]["updates_per_s"]:
    mps["ratio"] = mean(mps["35"]["updates_per_s"]) / mean(mps["100"]["updates_per_s"])
mps["report_only_against"] = {"G31_100": 16.32, "G31_35": 11.73, "G31_ratio": 0.72, "G31_header_dry_run_ratio": 0.71}
metrics["mps_step0"] = mps

log = g / "checks/pinned.log"
metrics["pinned_upload_check"] = {"ran": log.exists(), "passed": log.exists() and "PINNED_UPLOAD_OK" in log.read_text(),
                                  "lines": log.read_text().splitlines()[-4:] if log.exists() else []}

stamps = {}
for path in sorted((g / "stamps").glob("*.txt")):
    text = path.read_text()
    if path.name != "quiet_cpu.txt":
        stamps[path.stem] = {"drivers": sorted(set(re.findall(r", (\d+\.\d+\.\d+)\n", text))),
                             "images": sorted(set(re.findall(r"^(sha256:\w+)$", text, re.M))),
                             "heads": sorted(set(re.findall(r"^HEAD (\w+) dirty=(\d+)$", text, re.M))),
                             "times": re.findall(r"^== (\w+) (\S+)$", text, re.M),
                             "loadavg_1min": [float(value) for value in re.findall(r"^loadavg (\S+)", text, re.M)]}
metrics["stamps"] = stamps
control = g / "control"
if control.is_dir():
    post = {code: {arm: step0([control / code / f"{arm}_r{rep}" for rep in (1, 2)], updates_per_s) for arm in ("fast", "depthbf16")}
            for code in ("tag", "develop")}
    post["develop_over_tag"] = {arm: mean(post["develop"][arm]["updates_per_s"]) / mean(post["tag"][arm]["updates_per_s"])
                                for arm in ("fast", "depthbf16")}
    post["ratio"] = {code: mean(post[code]["depthbf16"]["updates_per_s"]) / mean(post[code]["fast"]["updates_per_s"])
                     for code in ("tag", "develop")}
    post["tag_change_against_G16"] = {arm: mean(post["tag"][arm]["updates_per_s"]) / smoke["throughput"][arm]["published"] - 1
                                      for arm in ("fast", "depthbf16")}
    metrics["post_hoc_control"] = post
metrics["loadavg_during_steps"] = {}  # 5 s samples while each step ran; a record, no pass rule
for step, folder in {"pinned": "checks", "smoke": "smoke", "default": "default", "grid": "grid", "mps": "mps", "control": "control"}.items():
    path = g / folder / "loadavg.txt"
    rows = [line.split() for line in path.read_text().splitlines()] if path.exists() else []
    metrics["loadavg_during_steps"][step] = {"samples": len(rows),
                                             "max_1min": max((float(row[1]) for row in rows), default=None),
                                             "max_5min": max((float(row[2]) for row in rows), default=None)}
quiet = (g / "stamps/quiet_cpu.txt").read_text().split() if (g / "stamps/quiet_cpu.txt").exists() else []
metrics["quiet_cpu_samples"] = {"count": len(quiet) // 2, "last": quiet[-2:]}

checks = smoke["checks"]
metrics["criterion"] = {"rates within 5% of G16": checks["throughput within 5% of G16"],
                        "ratio within 5% of G16": checks["ratio within 5% of G16"],
                        "capacity fast still 10": capacity_holds["fast"],
                        "capacity depthbf16 still 14": capacity_holds["depthbf16"]}
metrics["criterion"]["holds"] = all(metrics["criterion"].values())
(g / "metrics.json").write_text(json.dumps(metrics, indent=1))

for arm in ("fast", "depthbf16"):
    print(f"{arm}: step 0 {smoke['step0'][arm]['updates_per_s']} updates/s, service p50 {smoke['step0'][arm]['svc_p50_ms']} ms")
print("depthbf16/fast per repeat:", smoke["step0"]["ratio_per_repeat"], "grid N=15/N=11:", metrics["grid"]["ratio_depthbf16_15_over_fast_11"],
      "post-hoc control:", metrics.get("post_hoc_control", {}).get("ratio"))
print("grid (pass, worst p95 s, updates min):")
for arm, points in grid["points"].items():
    for n, reps in points.items():
        print(f"  {arm} N={n}: " + "; ".join(f"{rep} {p['pass']} {p['lat_p95_max']:.3f} {p['updates_min']}/{p['expected']}"
                                             for rep, p in sorted(reps.items())))
print("default settings (vits):", default["updates_per_s"], "ratio to G23 vits", default["ratio_to_G23_vits"], "(report only)")
print("MPS step 0:", {share: mps[share]["updates_per_s"] for share in ("100", "35")}, "ratio", mps.get("ratio"), "(report only)")
print("pinned_upload_check passed:", metrics["pinned_upload_check"]["passed"])
if "post_hoc_control" in metrics:
    post = metrics["post_hoc_control"]
    for arm in ("fast", "depthbf16"):
        print(f"post-hoc control {arm}: tag {post['tag'][arm]['updates_per_s']}, develop {post['develop'][arm]['updates_per_s']} "
              f"updates/s, develop/tag {post['develop_over_tag'][arm]:.3f}, tag against G16 {post['tag_change_against_G16'][arm]:+.1%} (not registered)")
print("max 1-minute load during each step:", {step: entry["max_1min"] for step, entry in metrics["loadavg_during_steps"].items()})
print("drivers seen:", sorted({driver for stamp in stamps.values() for driver in stamp["drivers"]}))
for name, value in metrics["criterion"].items():
    print("PASS" if value else "FAIL", name)
EOF
}

if [ "${1:-}" = metrics ]; then
  report
  exit
fi
if [ "${1:-}" = control ]; then
  TREE=$G/control/tree
  if [ ! -d "$TREE" ]; then
    git worktree add -q --detach "$TREE" "$REFERENCE" || exit 1
    ln -s "$(realpath --relative-to="$TREE" "$ROOT/third_party")" "$TREE/third_party"
  fi
  OUT=$G/control
  check_no_mps
  begin control "$G/control"
  for rep in 1 2; do
    for arm in fast depthbf16; do
      flags=(--batch 1 $FAST_FLAGS)
      [ "$arm" = depthbf16 ] && flags+=(--depth-bf16)
      for code in tag develop; do
        dir=$ROOT
        [ "$code" = tag ] && dir=$TREE
        (cd "$dir" && measure "$OUT/$code/${arm}_r$rep" contaminated --model streamsplat --no-compile --n 1 --period 0 \
          --max-updates 20 --warmup 3 "${flags[@]}") || exit 1
      done
    done
  done
  check_runs '{"depth_bf16": false}' "$OUT"/{tag,develop}/fast_r?
  check_runs '{"depth_bf16": true}' "$OUT"/{tag,develop}/depthbf16_r?
  finish control
  OUT=$G
  report
  exit
fi
check_no_mps
quiet_cpu

# pinned upload check (G22's bug check, reported here by its own assertions)
begin pinned "$G/checks"
if [ ! -f "$G/checks/pinned.done" ]; then
  wait_free
  in_image "--gpus all" "$G/checks" python "$ROOT/probes/pinned_upload_check.py" > "$G/checks/pinned.log" 2>&1
  touch "$G/checks/pinned.done"
fi
grep -q PINNED_UPLOAD_OK "$G/checks/pinned.log" && echo "pinned_upload_check: PINNED_UPLOAD_OK" || echo "pinned_upload_check: FAILED, read $G/checks/pinned.log"
finish pinned

# reproduce.sh's smoke
begin smoke "$G/smoke"
smoke || echo "smoke: FAIL (the lines above)"
check_runs '{"depth_bf16": false, "pinned_inputs": false, "depth_model": "vitl"}' "$G"/smoke/step0/fast_r?
check_runs '{"depth_bf16": true, "pinned_inputs": false, "depth_model": "vitl"}' "$G"/smoke/step0/depthbf16_r?
finish smoke

# the top branch's default settings, back to back
begin default "$G/default"
OUT=$G/default
check_no_mps
for rep in 1 2; do
  measure "$OUT/step0/vits_r$rep" contaminated "${OPTD_PINNED[@]}" --depth-model vits --n 1 --period 0 \
    --max-updates 20 --warmup 3 || exit 1
done
check_runs '{"depth_bf16": true, "pinned_inputs": true, "depth_model": "vits"}' "$OUT"/step0/vits_r?
finish default

# the small 1 Hz grid, G16's step 2
begin grid "$G/grid"
OUT=$G/grid
check_no_mps
FAST_N=(10 11)
DEPTHBF16_N=(14 15)
for i in 0 1; do
  ARMS=fast sweep_arms "${FAST_N[$i]}" --model streamsplat --no-compile --period 1 --slo 1 --duration 60 --warmup 3
  ARMS=depthbf16 sweep_arms "${DEPTHBF16_N[$i]}" --model streamsplat --no-compile --period 1 --slo 1 --duration 60 --warmup 3
done
for run in "$OUT"/{fast/n10,fast/n11,depthbf16/n14,depthbf16/n15}/r{1,2}; do
  [ -f "$run/summary.json" ] || { echo "grid run $run missing: a bug, not a capacity change"; exit 1; }
done
check_runs '{"depth_bf16": false, "pinned_inputs": false, "depth_model": "vitl"}' "$OUT"/fast/n*/r?
check_runs '{"depth_bf16": true, "pinned_inputs": false, "depth_model": "vitl"}' "$OUT"/depthbf16/n*/r?
finish grid

# G31's MPS step 0
begin mps "$G/mps"
OUT=$G/mps
check_no_mps
for rep in 1 2; do
  for share in 100 35; do
    measure "$OUT/step0/share${share}_r$rep" contaminated "${OPTD_PINNED[@]}" --warmup 3 --n 1 --period 0 \
      --max-updates 60 --mps --sm-share "$share" || exit 1
    check_runs "{\"depth_bf16\": true, \"pinned_inputs\": true, \"depth_model\": \"vitl\", \"sm_share\": \"$share\"}" \
      "$OUT/step0/share${share}_r$rep"
  done
done
finish mps
OUT=$G
check_no_mps
echo "no MPS daemon of ours is left"

report
echo "G36 done"
