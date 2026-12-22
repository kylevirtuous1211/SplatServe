#!/usr/bin/env bash
# G46 (LOG.md). When many S2Tok users join at once, does the live server's admission control admit more users than it
# can serve once their scenes fill? The server admits a user while (admitted + 1) / period <= 0.89 x its estimated
# update rate, the estimate starting from its warm-up and then following the measured update times, one value charged
# to every user. S2Tok's updates are cheap while a user's scene is small and about twice as slow once it is full, so
# users who join together are admitted on the cheap estimate.
#
# Setup: G45b's (bench/live_lib.sh), with the server's own admission (--admission-margin 0.89, its default since G19):
# 2C users offered, C being G45b's capacity, joining 0.25 s apart, all on G45b's step 2 scene, 180 s each, 2 repeats.
# Measured per run (bench/live_metrics.py): users admitted against C, admitted users missing the SLO, users short of
# a result for some keyframe, and keyframes dropped (for S2Tok a dropped keyframe is a view that never enters the scene).
# Contamination and bug checks: G45b's.
#
# Pre-registered hypothesis, fixed before any run:
#   The server admits more than C users, and some admitted users miss the SLO or lose keyframes.
#   Refuted if, in both repeats, at most C users are admitted, every admitted user meets the SLO and no keyframe is
#   dropped. No admission change is part of G46.
#
# Usage: bash experiments/capacity/run_G46_s2tok-admission.sh            (after G45b; resumable)
#        bash experiments/capacity/run_G46_s2tok-admission.sh metrics    (re-derive outputs/capacity/G46/metrics.json)
set -u
cd "$(dirname "$0")/../.."
PY=python3
OUT=${G46_OUT:-outputs/capacity/G46}
G45b=${G45b_OUT:-outputs/capacity/G45b}
PORT=${G46_PORT:-8790}
DURATION=${G46_DURATION:-180}
DATA=$(realpath -m "${MIPNERF360:-$HOME/datasets/mipnerf360/360_v2}")
IMAGE=${S2TOK_LIVE_IMAGE:-s2tok-live:96e8f58}
source bench/live_lib.sh
read -r C SCENE < <("$PY" -c 'import json, sys; m = json.load(open(sys.argv[1])); print(m["capacity"], m["scene"])' "$G45b/metrics.json") \
  || { echo "G45b's metrics.json is missing"; exit 1; }
[ "$C" != None ] || { echo "G45b found no capacity"; exit 1; }

report() {
  "$PY" - "$OUT" "$C" <<'EOF'
import json, sys
from pathlib import Path
sys.path.insert(0, "bench")
from live_metrics import numbers

out, capacity = Path(sys.argv[1]), int(sys.argv[2])
runs = {p.parent.name: numbers(p.parent) for p in sorted(out.glob("r*/contamination.txt"))}
for name, r in runs.items():
    r["over_admitted"] = r["admitted"] - capacity
    r["dropped"] = sum(r["drops"].values())
    print(f"{name}: offered {r['users_offered']}, admitted {r['admitted']} (capacity {capacity}), {r['missing_slo']} admitted "
          f"users miss the SLO, {r['short']} short, drops {r['drops']}, worst e2e p95 {r['e2e_p95_worst']:.3f} s, "
          f"loop busy {r['loop_busy']:.2f}")
refuted = len(runs) == 2 and all(r["admitted"] <= capacity and r["missing_slo"] == 0 and r["dropped"] == 0 for r in runs.values())
(out / "metrics.json").write_text(json.dumps({"capacity_G45b": capacity, "runs": runs, "hypothesis_refuted": refuted}, indent=1))
print("hypothesis refuted:", refuted)
EOF
}

if [ "${1:-}" = metrics ]; then report; exit; fi
for rep in 1 2; do
  measure "$OUT/r$rep" $((2 * C)) 0.89 --video "$DATA/$SCENE/images_4" --frames 0 --bounce --offset 7 || exit 1
done
report
echo "G46 done"
