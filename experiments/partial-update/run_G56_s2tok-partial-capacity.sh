#!/usr/bin/env bash
# G56 (LOG.md). How many S2Tok users does one RTX 6000 Ada serve at one keyframe per second when each update runs only
# k = 1000 of the 4000 scene tokens through the network (the partial update, bench/s2tok_partial.py, with the selector
# G55 chose)? Main-table lane. Runs only if G55's gate passed.
#
# Setup: G48's protocol unchanged (bench/live_lib.sh: a fresh server per run, admission off with margin 100, N users
# 0.25 s apart walking stump's photos to the end and back, 180 s, G34's SLO and contamination rule), the server with
# --active-tokens 1000 --select <G55's selector>.
# Step 0:
#   calibration, one user, the partial update off: the median update once the memory is full must be 155-159 ms
#   (G48), or the runner stops (exit 3);
#   one user with the partial update: t = the median of the last 30 updates at the cap, P = floor(0.89 / (1.12 t));
#   the second half of the walk (the users come back over photos they have seen) is reported apart.
#   P < 7: no capacity grid (fewer than 2 users gained). 7 <= P < 9: the grid runs and H1 is expected to fail.
# Grid: N = P-2 .. P+2, 2 repeats each, upwards, stopping after two N in a row where neither repeat passes; if both
# repeats fail at P-2, downwards until an N passes both. Capacity = the largest N where both repeats pass.
# Pre-registered hypotheses, fixed before any run (G54's step 0 predicted t = 69.8 ms, P = 11):
#   H1 capacity >= 9; refuted below 9.
#   H2 the capacity is within 1 of P (step 0's); refuted otherwise.
#   The null is G48's capacity of 5 with every token updated (same scene, protocol, card) and the same-day calibration.
# Revised in plan mode on 2026-12-20: G55 chose random, so the server runs --select random (each scene's own seed,
# --seed 0 plus the order the server starts scenes in; the generator's state travels in the user's state); G56 runs
# only after G59's one-update-per-second calibration passed.
# Bug checks (exit 3): check-partial on stump first (bench/wholescene_step0.py in the s2tok image: a PartialStep
# rebuilt every update from the last one's dump() picks the same rows as one kept, for every selector); no update has
# more than 1000 active tokens or more than 4000 tokens; no traceback.
# Reported, not criteria: the share of updates with a full memory (under 80% scopes the capacity to "not all full"),
# egress, GPU memory per user, loop busy; two runs of G51's admission check with --service-floor t, 10 users offered
# (admitted against floor(0.89 / t)), for the demo's settings.
#
# Usage: bash experiments/partial-update/run_G56_s2tok-partial-capacity.sh step0     (after G55; the GPU must be free)
#        bash experiments/partial-update/run_G56_s2tok-partial-capacity.sh capacity  (after step 0)
#        bash experiments/partial-update/run_G56_s2tok-partial-capacity.sh metrics   (re-derive outputs/partial-update/G56/metrics.json)
set -u
cd "$(dirname "$0")/../.."
PY=python3
OUT=${G56_OUT:-outputs/partial-update/G56}
G55=${G55_OUT:-outputs/partial-update/G55}
PORT=${G56_PORT:-8790}
DURATION=${G56_DURATION:-180}
SCENE=stump
K=1000
DATA=$(realpath -m "${MIPNERF360:-$HOME/datasets/mipnerf360/360_v2}")
IMAGE=${S2TOK_LIVE_IMAGE:-s2tok-live:96e8f58}
CLIENT=(--video "$DATA/$SCENE/images_4" --frames 0 --bounce --offset 7)
G59=${G59_OUT:-outputs/partial-update/G59}
WEIGHTS_DIR=$(realpath third_party/weights)
S2TOK=$(realpath -m third_party/S2Tok)
source bench/live_lib.sh

report() {
  "$PY" - "$OUT" "$K" <<'EOF'
import json, math, statistics, sys
from pathlib import Path
sys.path.insert(0, "bench")
from live_metrics import numbers
out, k = Path(sys.argv[1]), int(sys.argv[2])


def updates(run):
    return [e for e in map(json.loads, (run / "control.jsonl").read_text().splitlines()) if e["event"] == "update"]


def checked(run):
    every = updates(run)
    if any(e.get("active", 0) > k or e.get("tokens", 0) > 4000 for e in every):
        sys.exit(f"{run}: an update with more than {k} active or 4000 tokens: a bug")
    full = [e for e in every if e.get("tokens", 0) >= 4000]
    return every, full


metrics = {"k": k}
calib = out / "step0/calibration"
if (calib / "contamination.txt").exists():
    _, full = checked(calib)
    metrics["calibration_ms"] = 1000 * statistics.median(e["service"] for e in full)
    metrics["calibration_ok"] = 155 <= metrics["calibration_ms"] <= 159
one = out / "step0/partial"
if (one / "contamination.txt").exists():
    every, full = checked(one)
    t = statistics.median(e["service"] for e in full[-30:])
    half = every[len(every) // 2:]
    metrics.update(t_ms=1000 * t, P=math.floor(0.89 / (1.12 * t)),
                   t_second_half_ms=1000 * statistics.median(e["service"] for e in half),
                   active_second_half=statistics.median(e.get("active", 0) for e in half))
metrics["grid"] = {}
for path in sorted(out.glob("grid/n*/r*/contamination.txt")):
    run = path.parent
    every, full = checked(run)
    r = numbers(run)
    r["share_at_full"] = len(full) / len(every)
    metrics["grid"].setdefault(int(run.parent.name[1:]), {})[run.name] = r
both = [n for n, reps in metrics["grid"].items() if len(reps) == 2 and all(r["pass"] for r in reps.values())]
metrics["capacity"] = max(both) if both else None
if metrics["capacity"] is not None and "P" in metrics:
    metrics["H1_holds"] = metrics["capacity"] >= 9
    metrics["H2_holds"] = abs(metrics["capacity"] - metrics["P"]) <= 1
runs = [r for reps in metrics["grid"].values() for r in reps.values()]
metrics["scope_all_full"] = bool(runs) and all(r["share_at_full"] >= 0.8 for r in runs)
metrics["admission_check"] = {}
for path in sorted(out.glob("admission/r*/contamination.txt")):
    r = numbers(path.parent)
    metrics["admission_check"][path.parent.name] = {"admitted": r["admitted"], "pass": r["pass"],
                                                    "e2e_p95_worst": r["e2e_p95_worst"]}
for key in ("calibration_ms", "t_ms", "P", "t_second_half_ms", "capacity", "H1_holds", "H2_holds", "scope_all_full"):
    if key in metrics:
        print(f"{key}: {metrics[key]}")
for n, reps in sorted(metrics["grid"].items()):
    for name, r in sorted(reps.items()):
        print(f"N={n} {name}: pass {r['pass']} ({r['missing_slo']} miss), worst p95 {r['e2e_p95_worst']}, "
              f"service p50 {r['service_p50']}, at full {r['share_at_full']:.0%}, busy {r['loop_busy']:.2f}, "
              f"{r['egress_mbit_s']:.1f} Mbit/s, GPU {r['gpu_mem_mib_max']:.0f} MiB, drops {r['drops']}")
(out / "metrics.json").write_text(json.dumps(metrics, indent=1))
EOF
}

value() { "$PY" -c 'import json, sys; print(json.load(open(sys.argv[1])).get(sys.argv[2], ""))' "$OUT/metrics.json" "$1"; }
passes() { "$PY" -c 'import json, sys; m = json.load(open(sys.argv[1]))["grid"][sys.argv[2]][sys.argv[3]]; sys.exit(0 if m["pass"] else 1)' "$OUT/metrics.json" "$1" "$2"; }
grid_point() {  # grid_point <N>: both repeats; prints how many passed
  local n=$1 passed=0 rep
  for rep in 1 2; do
    measure "$OUT/grid/n$n/r$rep" "$n" 100 "${CLIENT[@]}" >&2 || exit 1
    report > /dev/null || exit 3
    passes "$n" "r$rep" && passed=$((passed + 1))
  done
  echo "$passed"
}

SELECT=$("$PY" -c 'import json, sys; print(json.load(open(sys.argv[1])).get("G56_selector") or "")' "$G55/summary.json" 2>/dev/null)
case ${1:-} in
  metrics) report; exit ;;
  step0)
    [ -n "$SELECT" ] || { echo "G55 chose no selector (its gate did not pass, or it has not run): G56 does not run"; exit 0; }
    "$PY" -c 'import json, sys; sys.exit(0 if json.load(open(sys.argv[1]))["calibration_ok"] else 1)' "$G59/metrics.json" 2> /dev/null ||
      { echo "G59's calibration has not passed: G56 waits"; exit 3; }
    checks=$(realpath -m "$OUT/checks")
    mkdir -p "$checks"
    docker run --rm --gpus all --network none --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD/bench:$PWD/bench:ro" \
      -v "$DATA:$DATA:ro" -v "$S2TOK:$S2TOK:ro" -e PYTHONPATH="$S2TOK" -v "$WEIGHTS_DIR/s2tok:$WEIGHTS_DIR/s2tok:ro" \
      -v "$checks:$checks" s2tok:96e8f58 python -B "$PWD/bench/wholescene_step0.py" check-partial "$DATA/stump" "$checks" \
      "$WEIGHTS_DIR" > "$checks/check_partial.log" 2>&1
    grep -q CHECKS_OK "$checks/check_partial.log" || { echo "check-partial failed: read $checks/check_partial.log"; exit 3; }
    SERVER_ARGS="" measure "$OUT/step0/calibration" 1 100 "${CLIENT[@]}" || exit 1
    report > /dev/null || exit 3
    [ "$(value calibration_ok)" = True ] || { echo "calibration outside 155-159 ms: $(value calibration_ms)"; exit 3; }
    export SERVER_ARGS="--active-tokens $K --select $SELECT"
    measure "$OUT/step0/partial" 1 100 "${CLIENT[@]}" || exit 1
    report
    echo "G56 step 0 done: P = $(value P)" ;;
  capacity)
    P=$(value P)
    [ -n "$P" ] || { echo "run step0 first"; exit 1; }
    [ "$P" -ge 7 ] || { echo "P = $P < 7: no capacity grid, as registered"; exit 0; }
    export SERVER_ARGS="--active-tokens $K --select $SELECT"
    low=$((P - 2)) fails=0 n=$low
    while [ "$n" -le $((P + 2)) ]; do
      passed=$(grid_point "$n") || exit $?
      if [ "$passed" = 0 ]; then fails=$((fails + 1)); else fails=0; fi
      [ "$n" = "$low" ] && first=$passed
      [ "$fails" -ge 2 ] && break
      n=$((n + 1))
    done
    if [ "${first:-2}" != 2 ]; then
      n=$((low - 1))
      while [ "$n" -ge 1 ]; do
        passed=$(grid_point "$n") || exit $?
        [ "$passed" = 2 ] && break
        n=$((n - 1))
      done
    fi
    t=$("$PY" -c 'import json, sys; print(json.load(open(sys.argv[1]))["t_ms"] / 1000)' "$OUT/metrics.json")
    export SERVER_ARGS="--active-tokens $K --select $SELECT --service-floor $t"
    for rep in 1 2; do measure "$OUT/admission/r$rep" 10 0.89 "${CLIENT[@]}" || exit 1; done
    report
    echo "G56 done" ;;
  *) echo "usage: $0 step0 | capacity | metrics"; exit 1 ;;
esac
