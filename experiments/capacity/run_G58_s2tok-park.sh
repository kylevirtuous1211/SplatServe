#!/usr/bin/env bash
# G58 (LOG.md). Park: once a user's S2Tok memory is full no patch can enter it, so the server can send that user its
# last scene again instead of running the model (--park). When a crowd scans at once, does the GPU go idle once they
# have all filled their memories, like idle VMs handing their CPU back? Exploratory lane.
#
# Setup: G48's protocol (bench/live_lib.sh: a fresh server per run, N users 0.25 s apart walking stump's photos to the
# end and back, 180 s), admission off with margin 100 (an overcommit on purpose), N = 10 and 20, 2 repeats, the arms
# interleaved (repeat 1 control then park, repeat 2 park then control):
#   the control arm is today's server;
#   the park arm runs --park: a parked update rewrites the last result's header (user, keyframe, release, end) and
#   runs no model step; its update event says parked.
# Pre-registered hypothesis, fixed before any run:
#   H1 park: every user's memory is full within 120 s of its first update, and in the last 60 s the model's busy share
#      (the service time of the updates that ran the model, over 60 s) is below 0.05.
#      Refuted if, in any park run, a user is not full by the end of the run, or the last 60 s busy share is 0.2 or more.
# Reported, not criteria: how many seconds each run spends overloaded (10 s windows whose service time sums to 9.5 s or
#   more) and its drops; the parked users' p95 in the last 60 s (the latency of sending a stored scene, not of
#   reconstruction); the control's busy share and SLO; the parked updates' busy share apart from the model's.
# Bug checks: probes/park_check.py on the CPU first (exit 3); no parked update in the control arm.
# Its quality cost is G55's S-bf16-freeze arm.
# Revised in plan mode on 2026-12-20: runs only after G59's one-update-per-second calibration and G56's live
# calibration passed.
#
# Usage: bash experiments/capacity/run_G58_s2tok-park.sh            (the GPU must be free; resumable)
#        bash experiments/capacity/run_G58_s2tok-park.sh metrics    (re-derive outputs/capacity/G58/metrics.json)
set -u
cd "$(dirname "$0")/../.."
PY=python3
OUT=${G58_OUT:-outputs/capacity/G58}
PORT=${G58_PORT:-8790}
DURATION=${G58_DURATION:-180}
SCENE=stump
DATA=$(realpath -m "${MIPNERF360:-$HOME/datasets/mipnerf360/360_v2}")
IMAGE=${S2TOK_LIVE_IMAGE:-s2tok-live:96e8f58}
source bench/live_lib.sh

report() {
  "$PY" - "$OUT" <<'EOF'
import json, statistics, sys
from pathlib import Path
sys.path.insert(0, "bench")
from live_metrics import numbers, pct
out = Path(sys.argv[1])
metrics = {"runs": {}}
for path in sorted(out.glob("*/n*/r*/contamination.txt")):
    run = path.parent
    arm, n = run.parent.parent.name, int(run.parent.name[1:])
    events = [json.loads(line) for line in (run / "control.jsonl").read_text().splitlines()]
    updates = [e for e in events if e["event"] == "update"]
    if arm == "control" and any(e.get("parked") for e in updates):
        sys.exit(f"{run}: a parked update in the control arm: a bug")
    t0, t1 = min(e["t"] for e in updates), max(e["t"] for e in updates)
    first, full = {}, {}
    for e in updates:
        first.setdefault(e["rank"], e["t"])
        if e.get("tokens", 0) >= 4000:
            full.setdefault(e["rank"], e["t"])
    fill = {rank: full[rank] - first[rank] if rank in full else None for rank in first}
    last = [e for e in updates if e["t"] >= t1 - 60]
    model_busy = sum(e["service"] for e in last if not e.get("parked")) / 60
    parked_busy = sum(e["service"] for e in last if e.get("parked")) / 60
    windows = {}
    for e in updates:
        windows[int((e["t"] - t0) // 10)] = windows.get(int((e["t"] - t0) // 10), 0) + e["service"]
    shown = [e["e2e"] for e in events if e["event"] == "shown" and e["t"] >= t1 - 60]
    r = numbers(run)
    r.update(fill_s=fill, all_full=all(v is not None for v in fill.values()), fill_s_max=max((v for v in fill.values() if v is not None), default=None),
             model_busy_last60=model_busy, parked_busy_last60=parked_busy,
             overloaded_s=10 * sum(v >= 9.5 for v in windows.values()), e2e_p95_last60=pct(shown, .95))
    metrics["runs"].setdefault(arm, {}).setdefault(n, {})[run.name] = r
park = [r for reps in metrics["runs"].get("park", {}).values() for r in reps.values()]
if park:
    metrics["H1_holds"] = all(r["all_full"] and r["fill_s_max"] <= 120 and r["model_busy_last60"] < 0.05 for r in park)
    metrics["H1_refuted"] = any(not r["all_full"] or r["model_busy_last60"] >= 0.2 for r in park)
for arm, by_n in sorted(metrics["runs"].items()):
    for n, reps in sorted(by_n.items()):
        for name, r in sorted(reps.items()):
            print(f"{arm} N={n} {name}: all full {r['all_full']} (max {r['fill_s_max']} s), model busy last 60 s "
                  f"{r['model_busy_last60']:.2f}, parked {r['parked_busy_last60']:.3f}, overloaded {r['overloaded_s']} s, "
                  f"drops {r['drops']}, p95 last 60 s {r['e2e_p95_last60']}, SLO pass {r['pass']}")
print("H1 holds:", metrics.get("H1_holds"), "| refuted:", metrics.get("H1_refuted"))
(out / "metrics.json").write_text(json.dumps(metrics, indent=1))
EOF
}

if [ "${1:-}" = metrics ]; then report; exit; fi
for gate in "${G59_OUT:-outputs/partial-update/G59}/metrics.json" "${G56_OUT:-outputs/partial-update/G56}/metrics.json"; do
  "$PY" -c 'import json, sys; sys.exit(0 if json.load(open(sys.argv[1])).get("calibration_ok") else 1)' "$gate" 2> /dev/null ||
    { echo "$gate: no passed calibration: G58 waits"; exit 3; }
done
docker run --rm --network none --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:$PWD:ro" -w "$PWD" "$IMAGE" \
  python -B probes/park_check.py 2>&1 | grep -q PARK_OK || { echo "probes/park_check.py failed: a bug"; exit 3; }
for n in 10 20; do
  for rep in 1 2; do
    order="control park"; [ "$rep" = 2 ] && order="park control"
    for arm in $order; do
      export SERVER_ARGS; SERVER_ARGS=$([ "$arm" = park ] && echo "--park" || echo "")
      measure "$OUT/$arm/n$n/r$rep" "$n" 100 --video "$DATA/$SCENE/images_4" --frames 0 --bounce --offset 7 || exit 1
    done
  done
done
report
echo "G58 done"
