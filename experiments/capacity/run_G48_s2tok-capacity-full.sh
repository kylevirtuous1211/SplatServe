#!/usr/bin/env bash
# G48 (LOG.md). How many S2Tok users does the live server keep within the SLO when every user's scene memory is full?
# G45b's step 2 ran on bonsai, the scene its rule picked, which fills only at update 165 of 179, so 8-22% of its
# updates ran with a full memory and its capacity of 5 is not the full-memory capacity. Stump fills at update 21 and
# then costs the same 157 ms per update (G45b step 1), so most of a 180 s stump session runs at the full cost.
#
# Setup: G45b's step 2 (bench/live_lib.sh: a fresh server per run, admission off with margin 100, N simulated users
# 0.25 s apart, 180 s, the same SLO and contamination and bug checks), with the scene fixed to stump: each user walks
# stump's images_4 photos to the end and back (--bounce), starting 7 photos after the previous user. N = 1, 2, 3, ...
# with 2 repeats, stopping after two consecutive N where neither repeat passes; capacity = the largest N where both
# repeats pass. Prediction = G45b's step 1 prediction for stump, floor(0.89 s / 157 ms) = 5.
# Recorded per run beside G45b's numbers (from the server's update events): the share of updates made with a full memory (state_bytes at
# 4000 tokens of 6,668 B), and the loop's busy share while every user's memory is full (the sum of update times from
# the last user's first full update to the run's last update, over that span).
#
# Pre-registered hypotheses, fixed before any run:
#   Scope: at least 80% of each run's updates are made with a full memory; otherwise G48 too is "mostly not full".
#   H1 capacity >= 3 users. Refuted below 3.
#   H2 capacity is within 1 user of the prediction (5). Refuted at 3 or fewer.
#   MPS: if the busy share while every memory is full is under 0.8 at capacity, a separate plan for MPS or several
#   processes is written; at 0.8 or more, none is.
#
# Usage: bash experiments/capacity/run_G48_s2tok-capacity-full.sh            (after G45b; resumable)
#        bash experiments/capacity/run_G48_s2tok-capacity-full.sh metrics    (re-derive outputs/capacity/G48/metrics.json)
set -u
cd "$(dirname "$0")/../.."
PY=python3
OUT=${G48_OUT:-outputs/capacity/G48}
G45b=${G45b_OUT:-outputs/capacity/G45b}
PORT=${G48_PORT:-8790}
DURATION=${G48_DURATION:-180}
SCENE=stump
MAX_N=${G48_MAX_N:-16}
DATA=$(realpath -m "${MIPNERF360:-$HOME/datasets/mipnerf360/360_v2}")
IMAGE=${S2TOK_LIVE_IMAGE:-s2tok-live:96e8f58}
source bench/live_lib.sh

report() {
  "$PY" - "$OUT" "$G45b/metrics.json" "$SCENE" <<'EOF'
import json, sys
from pathlib import Path
sys.path.insert(0, "bench")
from live_metrics import numbers

out, g45b, scene = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text()), sys.argv[3]
FULL, SCOPE, MPS = 4000 * 6668, 0.80, 0.80


def full_memory(run):
    updates = [e for e in map(json.loads, (run / "control.jsonl").read_text().splitlines()) if e["event"] == "update"]
    full = [e for e in updates if e["state_bytes"] >= FULL]
    first_full = {}
    for e in full:
        first_full.setdefault(e["rank"], e["t"])
    ranks = {e["rank"] for e in updates}
    start = max(first_full.values()) if first_full and set(first_full) == ranks else None
    window = [e for e in updates if start is not None and e["t"] >= start]
    span = window[-1]["t"] - start if len(window) > 1 else 0
    return {"share_at_full": len(full) / len(updates),
            "all_full_from_s": None if start is None else start - updates[0]["t"],
            "busy_all_full": sum(e["service"] for e in window[1:]) / span if span else None}


metrics = {"scene": scene, "prediction": g45b["step1"][scene]["prediction"], "t_G45b": g45b["step1"][scene]["t"],
           "step2": {}}
for path in sorted(out.glob("step2/n*/r*/contamination.txt")):
    run = path.parent
    metrics["step2"].setdefault(int(run.parent.name[1:]), {})[run.name] = numbers(run) | full_memory(run)
both = [n for n, reps in metrics["step2"].items() if len(reps) == 2 and all(r["pass"] for r in reps.values())]
c = metrics["capacity"] = max(both) if both else None
runs = [r for reps in metrics["step2"].values() for r in reps.values()]
metrics["scope_holds"] = bool(runs) and all(r["share_at_full"] >= SCOPE for r in runs)
metrics["H1_holds"] = c is not None and c >= 3
metrics["H2_holds"] = c is not None and c >= metrics["prediction"] - 1
busy = [r["busy_all_full"] for r in metrics["step2"].get(c, {}).values()]
metrics["busy_all_full_at_capacity"] = busy
metrics["mps_plan"] = bool(busy) and None not in busy and min(busy) < MPS
metrics["gpu"] = sorted({r["gpu"] for r in runs})
ms = lambda x: f"{x * 1000:.0f}" if x is not None else "-"
for n, reps in sorted(metrics["step2"].items()):
    for name, r in sorted(reps.items()):
        print(f"N={n} {name}: pass {r['pass']} ({r['missing_slo']} miss, {r['short']} short), worst e2e p95 {ms(r['e2e_p95_worst'])} ms, "
              f"service p50 {ms(r['service_p50'])} ms, at full {r['share_at_full']:.0%}, all full from "
              f"{r['all_full_from_s'] if r['all_full_from_s'] is None else round(r['all_full_from_s'])} s, busy all full "
              f"{r['busy_all_full'] if r['busy_all_full'] is None else round(r['busy_all_full'], 2)}, whole run {r['loop_busy']:.2f}, "
              f"{r['egress_mbit_s']:.1f} Mbit/s, GPU {r['gpu_mem_mib_max']:.0f} MiB, drops {r['drops']}")
print(f"capacity (both repeats): {c}, prediction {metrics['prediction']} | scope {metrics['scope_holds']}, "
      f"H1 {metrics['H1_holds']}, H2 {metrics['H2_holds']}, MPS plan {metrics['mps_plan']} | GPU {metrics['gpu']}")
(out / "metrics.json").write_text(json.dumps(metrics, indent=1))
EOF
}

if [ "${1:-}" = metrics ]; then report; exit; fi
[ -f "$G45b/metrics.json" ] || { echo "G45b's metrics.json is missing"; exit 1; }
fails=0
for users in $(seq 1 "$MAX_N"); do
  passed_any=0
  for rep in 1 2; do
    run=$OUT/step2/n$users/r$rep
    measure "$run" "$users" 100 --video "$DATA/$SCENE/images_4" --frames 0 --bounce --offset 7 || exit 1
    report > /dev/null || exit 1
    if "$PY" -c 'import json, sys; m = json.load(open(sys.argv[1])); sys.exit(0 if m["step2"][sys.argv[2]][sys.argv[3]]["pass"] else 1)' \
         "$OUT/metrics.json" "$users" "r$rep"; then passed_any=1; fi
  done
  if [ "$passed_any" = 1 ]; then fails=0; else fails=$((fails + 1)); fi
  [ "$fails" -ge 2 ] && break
done
report
echo "G48 done"
