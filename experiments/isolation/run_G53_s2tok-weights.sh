#!/usr/bin/env bash
# G53 (LOG.md). When one S2Tok user too many is served anyway, can weighted sharing of the GPU (stride scheduling,
# G32's --policy wfq, the idea of cgroup's cpu.weight and a hypervisor's CPU shares) put the whole shortfall on that
# one user and keep the other five within the SLO? G48: at 6 users on stump the loop is saturated and, served in
# turn, all 6 miss the SLO (p95 1.13 s).
#
# Step 0, no GPU (probes/overload_weights_sim.py, the server's loop with capacity.Stride and a fixed 176 ms update):
#   rr reproduces G48's 6 users (p95 1.125 s, 5% dropped each); with the sixth user at weight 0.5 or 0.25 the first
#   five drop nothing at p95 0.381 s and the sixth drops 31.1%. The gate (some weight arm keeps the five with no
#   drop and p95 under 0.5 s) passes; the runner re-runs it and stops if it does not.
# Setup: G48's at N = 6 (bench/live_lib.sh: a fresh server per run, admission off with margin 100, 6 users 0.25 s
# apart on stump, 180 s each, the same SLO, contamination and bug checks).
# Arms, interleaved (repeat 1 rr then wfq, repeat 2 wfq then rr), 2 repeats:
#   - the rr arm is the server's default round-robin, G48's setting;
#   - the wfq arm runs --policy wfq --allow-weight, the sixth user joining with /user?weight=0.25 (live_client.py --last-weight).
# The users get --last-weight 0.25 in both arms; under rr the server ignores it (weights count only with --allow-weight).
# Bug checks: the wfq arm's server log says policy wfq and its events give the sixth user weight 0.25 and the others 1;
# the rr arm's server log says policy rr.
#
# Pre-registered hypothesis, fixed before any run:
#   H1 wfq: in both repeats the five users at weight 1 each have e2e p95 <= 1 s and no keyframe dropped.
#      Refuted if, in either repeat, one of them has p95 > 1 s or a dropped keyframe.
#   Prediction, reported: the sixth user drops at least 30% of its keyframes (step 0: 31.1%); rr: all 6 miss the SLO.
#   Each keyframe the sixth user drops is a view that never enters its scene: reported with its p95.
#
# Usage: bash experiments/isolation/run_G53_s2tok-weights.sh            (resumable; the GPU must be free)
#        bash experiments/isolation/run_G53_s2tok-weights.sh metrics    (re-derive outputs/isolation/G53/metrics.json)
set -u
cd "$(dirname "$0")/../.."
PY=python3
OUT=${G53_OUT:-outputs/isolation/G53}
PORT=${G53_PORT:-8790}
DURATION=${G53_DURATION:-180}
SCENE=stump
USERS=6
WEIGHT=0.25
DATA=$(realpath -m "${MIPNERF360:-$HOME/datasets/mipnerf360/360_v2}")
IMAGE=${S2TOK_LIVE_IMAGE:-s2tok-live:96e8f58}
source bench/live_lib.sh

report() {
  "$PY" - "$OUT" "$WEIGHT" <<'EOF'
import json, sys
from pathlib import Path
sys.path.insert(0, "bench")
from live_metrics import numbers

out, weight = Path(sys.argv[1]), float(sys.argv[2])
metrics = {"step0": json.loads((out / "step0.json").read_text())["summary"], "runs": {}}
for path in sorted(out.glob("*/r*/contamination.txt")):
    run, arm = path.parent, path.parent.parent.name
    events = [json.loads(line) for line in (run / "control.jsonl").read_text().splitlines()]
    weights = {e["rank"]: e["weight"] for e in events if e["event"] == "admitted"}
    log = (run / "server.log").read_text()
    assert f"policy {arm}" in log, f"{run}: the server log does not say policy {arm}"
    if arm == "wfq":
        assert sorted(weights.values()) == [weight] + [1.0] * 5, f"{run}: weights {weights}"
    light = [rank for rank, w in weights.items() if w == weight]
    r = numbers(run)
    drops = {}
    for e in events:
        if e["event"] == "drop":
            drops[e["rank"]] = drops.get(e["rank"], 0) + 1
    for u in r["users"]:
        u["dropped"] = drops.get(u["rank"], 0)
        u["dropped_share"] = u["dropped"] / max(1, u["captures"])
    heavy = [u for u in r["users"] if u["rank"] not in light] if arm == "wfq" else r["users"][:5]
    r["five"] = {"worst_p95": max(u["e2e_p95"] for u in heavy), "dropped": sum(u["dropped"] for u in heavy),
                 "meet": sum(u["meets"] for u in heavy)}
    r["sixth"] = [{"rank": u["rank"], "p95": u["e2e_p95"], "dropped_share": u["dropped_share"]}
                  for u in r["users"] if u["rank"] in light] if arm == "wfq" else None
    metrics["runs"].setdefault(arm, {})[run.name] = r
wfq = metrics["runs"].get("wfq", {})
metrics["H1_holds"] = len(wfq) == 2 and all(r["five"]["worst_p95"] <= 1.0 and r["five"]["dropped"] == 0
                                            for r in wfq.values())
metrics["gpu"] = sorted({r["gpu"] for runs in metrics["runs"].values() for r in runs.values()})
for arm, runs in sorted(metrics["runs"].items()):
    for name, r in sorted(runs.items()):
        print(f"{arm} {name}: {r['missing_slo']} of {r['admitted']} miss the SLO; weight-1 users (first five under rr): "
              f"worst p95 {r['five']['worst_p95']:.3f} s, dropped {r['five']['dropped']}, meeting {r['five']['meet']}; "
              f"light user {r['sixth']}; service p50 {r['service_p50'] * 1000:.0f} ms, loop busy {r['loop_busy']:.2f}")
print(f"H1 {metrics['H1_holds']} | GPU {metrics['gpu']}")
(out / "metrics.json").write_text(json.dumps(metrics, indent=1))
EOF
}

if [ "${1:-}" = metrics ]; then report; exit; fi
mkdir -p "$OUT"
"$PY" -B probes/overload_weights_sim.py "$OUT/step0.json" || { echo "step 0 failed: a bug"; exit 3; }
"$PY" -c 'import json, sys; sys.exit(0 if json.load(open(sys.argv[1]))["gate_passes"] else 1)' "$OUT/step0.json" \
  || { echo "step 0's gate does not pass: G53 stops here"; exit 0; }
arm_args() { [ "$1" = wfq ] && echo "--policy wfq --allow-weight" || echo "--policy rr"; }
for rep in 1 2; do
  order="rr wfq"; [ "$rep" = 2 ] && order="wfq rr"
  for arm in $order; do
    export SERVER_ARGS; SERVER_ARGS=$(arm_args "$arm")
    measure "$OUT/$arm/r$rep" "$USERS" 100 --video "$DATA/$SCENE/images_4" --frames 0 --bounce --offset 7 \
      --last-weight "$WEIGHT" || exit 1
  done
done
report
echo "G53 done"
