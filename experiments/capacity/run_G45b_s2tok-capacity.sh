#!/usr/bin/env bash
# G45b (LOG.md). How many S2Tok users does the live server keep within the SLO on this RTX 6000 Ada at one keyframe
# per user per second, when every user's scene memory is full? S2Tok has served one user at a time so far; G43's
# "11 users" was floor(0.9 s / median step) offline, on 252x252 squares and mid-size scenes. Each S2Tok update gets
# slower as the user's scene grows, until its 4000 scene tokens are full (nothing more is admitted), so a capacity
# taken from the first updates would be too high.
#
# Setup: bench/live_lib.sh, after G34: a fresh server for every run (bench/live.sh --model s2tok: 448x252 input,
# 4000 scene tokens, round-robin, latest-wins, q8 whole-scene updates, period 1 s, admission off with margin 100),
# N simulated users (probes/live_client.py) over loopback 0.25 s apart, each walking a Mip-NeRF 360 scene's photos
# (images_4, name order, centre-cropped to 16:9, 512x288 JPEG quality 90) and back again (--bounce), 180 s each.
# SLO (G34, bench/live_metrics.py): a result for every uploaded keyframe but the first and the last, and the p95 of
# JPEG arrival to `shown` at most 1 s; a run passes when every user meets it.
#   Step 1: one user per scene, each of the 7 scenes once. From its updates: when the memory fills (state_bytes /
#           6,668 B per token, G43, reaches 4000), the service time at the cap (t_cap, the median from the first
#           full update on), and whether it stays flat (no 50-update block's median more than 10% above the previous
#           block's). The cost t used for the prediction is t_cap when the cap fills and stays flat, otherwise the
#           median of the last 30 updates. Step 2's scene is the most expensive of those that fill the cap (of all
#           seven if none does, and the claim's scope becomes "a 3-minute scene"). Prediction = floor(0.89 s / t),
#           the server's own admission formula.
#   Step 2: N users on that scene, each starting 7 frames after the previous one; N = 1, 2, 3, ... with 2 repeats,
#           stopping after two consecutive N where neither repeat passes (G2's rule); capacity = the largest N where
#           both repeats pass.
# Recorded per run: service p50/p95, bytes per update, outgoing Mbit/s, the GPU loop's busy share, GPU memory,
# power, drops.
# Contamination (redo, up to 5 attempts): another GPU process, or the CPUs more than 25% busy over the run (G34).
# Bug checks (exit 3): the users' protocol checks pass and the server log has no traceback, in every run.
#
# Pre-registered hypotheses, fixed before any run:
#   H1 capacity >= 3 users. Refuted below 3.
#   H2 capacity is within 1 user of step 1's prediction. Refuted if 2 or more below it.
#   Step 1 "flat at the cap" is refuted for a scene when a 50-update block's median rises more than 10% after the cap.
#   Scope: every user's scene memory full; typical scenes are cheaper and not claimed.
#
# Usage: bash experiments/capacity/run_G45b_s2tok-capacity.sh            (resumable)
#        bash experiments/capacity/run_G45b_s2tok-capacity.sh metrics    (re-derive outputs/capacity/G45b/metrics.json)
set -u
cd "$(dirname "$0")/../.."
PY=python3
OUT=${G45b_OUT:-outputs/capacity/G45b}
PORT=${G45b_PORT:-8790}
DURATION=${G45b_DURATION:-180}
SCENES=${G45b_SCENES:-"bicycle bonsai counter garden kitchen room stump"}
MAX_N=${G45b_MAX_N:-16}
DATA=$(realpath -m "${MIPNERF360:-$HOME/datasets/mipnerf360/360_v2}")
IMAGE=${S2TOK_LIVE_IMAGE:-s2tok-live:96e8f58}
source bench/live_lib.sh

report() {
  "$PY" - "$OUT" <<'EOF'
import json, math, sys
from pathlib import Path
sys.path.insert(0, "bench")
from live_metrics import numbers, pct

out = Path(sys.argv[1])
TOKEN_BYTES, CAP, MARGIN = 6668, 4000, 0.89


def scene_cost(run):
    r = numbers(run, series=True)
    (rows,) = r.pop("series").values()
    service = [row[1] for row in rows]
    tokens = [round(row[2] / TOKEN_BYTES) for row in rows]
    full = next((i for i, n in enumerate(tokens) if n >= CAP), None)
    blocks = [pct(service[i:i + 50], .5) for i in range(full, len(service) - 49, 50)] if full is not None else []
    flat = all(b <= 1.10 * a for a, b in zip(blocks, blocks[1:]))
    t_cap = pct(service[full:], .5) if full is not None else None
    t = t_cap if full is not None and flat else pct(service[-30:], .5)
    r.update({"updates": len(rows), "tokens_end": tokens[-1], "full_at_update": None if full is None else full + 1,
              "t_cap": t_cap, "flat_at_cap": flat if full is not None else None, "blocks_after_cap": blocks,
              "t": t, "prediction": math.floor(MARGIN / t),
              "service_by_10": [pct(service[i:i + 10], .5) for i in range(0, len(service), 10)],
              "bytes_by_10": [pct([row[3] for row in rows[i:i + 10]], .5) for i in range(0, len(rows), 10)],
              "tokens_by_10": tokens[::10]})
    return r


metrics = {"step1": {}, "step2": {}}
for path in sorted(out.glob("step1/*/contamination.txt")):
    metrics["step1"][path.parent.name] = scene_cost(path.parent)
filled = {s: r for s, r in metrics["step1"].items() if r["full_at_update"] is not None}
pool = filled or metrics["step1"]
if pool:
    scene = max(pool, key=lambda s: pool[s]["t"])
    metrics["scene"], metrics["scene_fills_cap"] = scene, bool(filled)
    metrics["prediction"] = metrics["step1"][scene]["prediction"]
for path in sorted(out.glob("step2/n*/r*/contamination.txt")):
    metrics["step2"].setdefault(int(path.parent.parent.name[1:]), {})[path.parent.name] = numbers(path.parent)
both = [n for n, reps in metrics["step2"].items() if len(reps) == 2 and all(r["pass"] for r in reps.values())]
metrics["capacity"] = max(both) if both else None
metrics["gpu"] = sorted({r["gpu"] for r in metrics["step1"].values()}
                        | {r["gpu"] for reps in metrics["step2"].values() for r in reps.values()})
ms = lambda x: f"{x * 1000:.0f}" if x is not None else "-"
for s, r in metrics["step1"].items():
    print(f"step 1 {s}: {r['updates']} updates, tokens at end {r['tokens_end']}, full at update {r['full_at_update']}, "
          f"t_cap {ms(r['t_cap'])} ms, flat {r['flat_at_cap']}, t {ms(r['t'])} ms -> prediction {r['prediction']}, "
          f"bytes max {r['bytes_max']}, e2e p95 {ms(r['e2e_p95_worst'])} ms, {r['users'][0]['got']}/{r['users'][0]['expected']} results")
print("step 2 scene:", metrics.get("scene"), "fills the cap:", metrics.get("scene_fills_cap"), "prediction:", metrics.get("prediction"))
for n, reps in sorted(metrics["step2"].items()):
    for name, r in sorted(reps.items()):
        print(f"N={n} {name}: pass {r['pass']} ({r['missing_slo']} miss, {r['short']} short), worst e2e p95 {ms(r['e2e_p95_worst'])} ms, "
              f"service p50 {ms(r['service_p50'])} ms, {r['updates_per_s']:.2f} upd/s, {r['egress_mbit_s']:.1f} Mbit/s, "
              f"loop busy {r['loop_busy']:.2f}, GPU {r['gpu_mem_mib_max']:.0f} MiB, drops {r['drops']}, admitted {r['admitted']}/{n}")
print("capacity (both repeats):", metrics["capacity"], "| GPU:", metrics["gpu"])
(out / "metrics.json").write_text(json.dumps(metrics, indent=1))
EOF
}

if [ "${1:-}" = metrics ]; then report; exit; fi
for scene in $SCENES; do
  [ -d "$DATA/$scene/images_4" ] || { echo "$DATA/$scene/images_4 is missing"; exit 1; }
  measure "$OUT/step1/$scene" 1 100 --video "$DATA/$scene/images_4" --frames 0 --bounce || exit 1
done
report || exit 1
SCENE=$("$PY" -c 'import json, sys; print(json.load(open(sys.argv[1]))["scene"])' "$OUT/metrics.json")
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
echo "G45b done"
