#!/usr/bin/env bash
# G51 (LOG.md). Does charging every S2Tok user a full scene's update at admission keep a crowd that joins together
# within the SLO? G46: the server charged each joining user its measured estimate, taken while the scenes were empty
# (about 60 ms), admitted 10 users who would cost about 157 ms each once their scenes filled, and all 10 missed the SLO.
#
# Step 0, no GPU, before any run:
#   - probes/admission_floor_check.py (Server.fits as a join calls it): floor 0 admits 10, floor 0.157 s admits 5.
#   - G46's timeline from its event logs, reported: the loop's busy share per 10 s, the first dropped keyframe and
#     when each user's memory filled, from the first admission; it shows whether re-pricing once the scenes are full
#     would come in time.
# Setup: G46's (bench/live_lib.sh, the server's own admission at margin 0.89, 10 users joining 0.25 s apart, 180 s
# each), on stump as G48 (it fills at about update 20, so the admitted users run at the full cost, G48's capacity
# measure; each user walks stump's images_4 photos and back, starting 7 photos after the previous user).
# Arms, one factor apart, interleaved: ewma (no floor: the server as G46 ran it) and floor (--service-floor 0.157,
# G45b step 1's full-scene update alone on bicycle, bonsai and stump). Repeat 1 runs ewma then floor, repeat 2 floor
# then ewma. Measured per run (bench/live_metrics.py): users admitted, admitted users missing the SLO (every keyframe
# answered and e2e p95 <= 1 s), worst e2e p95, keyframes dropped, loop busy.
# Bug and contamination checks: G45b's, plus each run's meta.json carries its arm's server arguments and the floor
# arm's server log charges 157.0 ms.
#
# Pre-registered hypothesis, fixed before any run:
#   H1 floor: in both repeats exactly 5 users are admitted, every admitted user's e2e p95 is at most 1 s and no
#      keyframe is dropped. Refuted if, in either repeat, the floor arm admits other than 5, an admitted user's p95
#      exceeds 1 s, or a keyframe is dropped.
#   H2 ewma (the control reproduces G46 on stump): in both repeats all 10 are admitted and every one misses the SLO.
#      Refuted if either repeat admits fewer than 10 or has an admitted user meeting the SLO.
#   Reported, not a criterion: the floor's cost on scenes that never fill, by arithmetic (counter: 144 ms alone,
#   capacity 6 in G45b step 1, admitted 5 under the floor).
#
# Usage: bash experiments/capacity/run_G51_s2tok-reserve.sh            (resumable; the GPU must be free)
#        bash experiments/capacity/run_G51_s2tok-reserve.sh metrics    (re-derive outputs/capacity/G51/metrics.json)
set -u
cd "$(dirname "$0")/../.."
PY=python3
OUT=${G51_OUT:-outputs/capacity/G51}
G46=${G46_OUT:-outputs/capacity/G46}
PORT=${G51_PORT:-8790}
DURATION=${G51_DURATION:-180}
SCENE=stump
USERS=10
FLOOR=0.157
DATA=$(realpath -m "${MIPNERF360:-$HOME/datasets/mipnerf360/360_v2}")
IMAGE=${S2TOK_LIVE_IMAGE:-s2tok-live:96e8f58}
source bench/live_lib.sh

report() {
  "$PY" - "$OUT" "$G46" "$USERS" "$FLOOR" <<'EOF'
import json, sys
from pathlib import Path
sys.path.insert(0, "bench")
from live_metrics import numbers

out, g46, users, floor = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
FULL, CAPACITY = 4000 * 6668, 5


def timeline(run):
    events = [json.loads(line) for line in (run / "events.jsonl").read_text().splitlines()]
    t0 = min(e["t"] for e in events if e["event"] == "admitted")
    updates = [e for e in events if e["event"] == "update"]
    busy = {}
    for e in updates:
        busy[int((e["t"] - t0) // 10) * 10] = busy.get(int((e["t"] - t0) // 10) * 10, 0) + e["service"] / 10
    drops = [e["t"] - t0 for e in events if e["event"] == "drop"]
    full = {}
    for e in updates:
        if e["state_bytes"] >= FULL:
            full.setdefault(e["rank"], round(e["t"] - t0, 1))
    return {"busy_per_10s": {k: round(v, 2) for k, v in sorted(busy.items())},
            "first_drop_s": round(min(drops), 1) if drops else None, "memory_full_s": dict(sorted(full.items()))}


metrics = {"G46_timeline": {r.name: timeline(r) for r in sorted(g46.glob("r*")) if (r / "events.jsonl").exists()},
           "runs": {}}
for path in sorted(out.glob("*/r*/contamination.txt")):
    run = path.parent
    r = numbers(run)
    r["dropped"] = sum(r["drops"].values())
    r["server_args"] = json.loads((run / "meta.json").read_text()).get("server_args", "")
    metrics["runs"].setdefault(run.parent.name, {})[run.name] = r
for arm, want in (("ewma", ""), ("floor", f"--service-floor {floor}")):
    for name, r in metrics["runs"].get(arm, {}).items():
        assert r["server_args"] == want, f"{arm}/{name}: server arguments {r['server_args']!r}, expected {want!r}"
floor_runs, ewma_runs = metrics["runs"].get("floor", {}), metrics["runs"].get("ewma", {})
metrics["H1_holds"] = len(floor_runs) == 2 and all(
    r["admitted"] == CAPACITY and all(u["e2e_p95"] is not None and u["e2e_p95"] <= 1.0 for u in r["users"])
    and r["dropped"] == 0 for r in floor_runs.values())
metrics["H2_holds"] = len(ewma_runs) == 2 and all(r["admitted"] == users and r["missing_slo"] == users
                                                  for r in ewma_runs.values())
metrics["gpu"] = sorted({r["gpu"] for runs in metrics["runs"].values() for r in runs.values()})
for name, t in metrics["G46_timeline"].items():
    print(f"G46 {name}: busy per 10 s {list(t['busy_per_10s'].values())}, first drop {t['first_drop_s']} s, "
          f"memories full at {sorted(t['memory_full_s'].values())} s")
for arm, runs in sorted(metrics["runs"].items()):
    for name, r in sorted(runs.items()):
        print(f"{arm} {name}: admitted {r['admitted']} of {r['users_offered']}, {r['missing_slo']} miss the SLO, worst e2e p95 "
              f"{r['e2e_p95_worst'] and round(r['e2e_p95_worst'], 3)} s, dropped {r['dropped']}, service p50 "
              f"{r['service_p50'] * 1000:.0f} ms, loop busy {r['loop_busy']:.2f}, {r['updates_per_s']:.2f} updates/s")
print(f"H1 (floor) {metrics['H1_holds']}, H2 (ewma) {metrics['H2_holds']} | GPU {metrics['gpu']}")
(out / "metrics.json").write_text(json.dumps(metrics, indent=1))
EOF
}

if [ "${1:-}" = metrics ]; then report; exit; fi
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:$PWD:ro" -w "$PWD" "$IMAGE" \
  python -B probes/admission_floor_check.py | grep -q ADMISSION_FLOOR_OK || { echo "admission floor check failed: a bug"; exit 3; }
arm_args() { [ "$1" = floor ] && echo "--service-floor $FLOOR" || echo ""; }
for rep in 1 2; do
  order="ewma floor"; [ "$rep" = 2 ] && order="floor ewma"
  for arm in $order; do
    export SERVER_ARGS; SERVER_ARGS=$(arm_args "$arm")
    run=$OUT/$arm/r$rep
    measure "$run" "$USERS" 0.89 --video "$DATA/$SCENE/images_4" --frames 0 --bounce --offset 7 || exit 1
    if [ "$arm" = floor ] && ! grep -q "charged 157.0 ms" "$run/server.log"; then
      echo "$run: the server does not charge the floor: a bug"; exit 3
    fi
  done
done
report
echo "G51 done"
