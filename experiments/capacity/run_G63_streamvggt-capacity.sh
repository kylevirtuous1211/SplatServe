#!/usr/bin/env bash
# G63 (LOG.md). How many StreamVGGT users does one RTX 6000 Ada serve at one keyframe per second, and does the novelty
# gate (G61) turn pauses into users for it as it did for S2Tok and StreamSplat? StreamVGGT's state is an append-only KV
# cache (76.9 MB per cached frame at 518x294, G37), trimmed to frame 0 plus the latest W = 9 frames, so it stops
# growing after the tenth keyframe: the "append-only cache" row of the state-type table.
#
# Protocol: G48/G56/G61's, unchanged (bench/live_lib.sh: a fresh server per run, admission off with margin 100, N users
# 0.25 s apart walking stump's photos to the end and back, 180 s, G34's SLO: every keyframe but the first and last got
# a result and every user's e2e p95 <= 1 s; contamination: one process on the GPU, CPUs under 25% busy). The server
# runs StreamVGGT's defaults (bench/recon_engines.py: 518x294, bf16 autocast, flash SDPA in the aggregator, the
# authors' three heads, --window 9); the users run in the s2tok-live image as in G61.
# Step 0 (1 user, 180 s): t = the median service time of the updates from keyframe 10 on (the cache full);
#   P = floor(0.89 / (1.12 t)), the rule of G54 and G56, so every model of the table uses the same formula.
#   t must lie in 71-120 ms (G37's model time at W = 9 with two heads is the floor; the live path adds the depth head,
#   the trim and the conversion), or the runner stops (exit 3) and runs no capacity.
# Grid: N from P-2 upwards, two repeats each, stopping after two N in a row where neither repeat passes; no top edge,
#   but no further N once a run's GPU memory peaks above 44,000 MiB ("memory first"); if both repeats fail at P-2,
#   downwards until an N passes both. Capacity C = the largest N where both repeats pass. G63_MAX_N, if set, is the
#   plan's time cut (the capacity is then reported as a lower bound).
# Hypotheses:
#   H1 (the cost model): C is within P +- 1; refuted otherwise (the service time under load against t is reported).
#   H2 (the gate transfers): at N = 2C with --hold 0.5 (each photo then one jittered repeat, seed 2, as G61), the
#      control fails both repeats and the gate (--novelty 39.58, G61's live tau) passes both; refuted otherwise.
#   Reported, not criteria: state bytes per user, GPU memory against N, loop busy, egress, the gated share (about 0.5).
# Windows (optional, cut first): one user each at --window 4 and 16; t(W) against G37's t = a + b (W + 2) with the
#   quiet repeat's a = 46.9 ms, b = 2.47 ms. Reported, not judged.
# Bug checks (exit 3, before any timed run): probes/recon_gaussians_check.py and probes/live_client_check.py on the CPU;
#   third_party/StreamVGGT a clean checkout of 05682bc; the weights' sha256; a 30 s one-user smoke whose state from
#   keyframe 10 on is (1 + 9)(76,873,728 + 262,144) = 771,358,720 B, as G37's cache measured, and stays there; every
#   run: no "error" event (an OOM included), no traceback, no gated update in a control run.
# Scope: stump's still photos, not a video; the authors' default path (W = 9 changes the point map, G37), not quality.
#
# Usage: bash experiments/capacity/run_G63_streamvggt-capacity.sh checks | step0 | capacity | gate | windows | metrics
set -u
cd "$(dirname "$0")/../.."
PY=python3
OUT=${G63_OUT:-outputs/capacity/G63}
PORT=${G63_PORT:-8790}
DURATION=180
SCENE=stump
DATA=$(realpath -m "${MIPNERF360:-$HOME/datasets/mipnerf360/360_v2}")
IMAGE=${S2TOK_LIVE_IMAGE:-s2tok-live:96e8f58}
RECON=recon:05682bc-edd6d8c
CLIENT=(--video "$DATA/$SCENE/images_4" --frames 0 --bounce --offset 7)
TAU_LIVE=39.58
WINDOW=9
FULL_FROM=10
STATE_BYTES=771358720
T_LOW=71 T_HIGH=120
MEM_STOP=44000
WEIGHTS_DIR=$(realpath third_party/weights)
STREAMVGGT_COMMIT=05682bcb05683c4c71522e9cb618fc8ca349063c
export LIVE_MODEL=streamvggt
source bench/live_lib.sh
source bench/recon_lib.sh

report() {
  "$PY" - "$OUT" "$FULL_FROM" "$STATE_BYTES" "$T_LOW" "$T_HIGH" <<'EOF'
import json, math, statistics, sys
from pathlib import Path
sys.path.insert(0, "bench")
from live_metrics import numbers
out, full_from, state_bytes, t_low, t_high = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), *map(float, sys.argv[4:6])


def events(run):
    return [json.loads(line) for line in (run / "control.jsonl").read_text().splitlines()]


def checked(run, control=True):
    every = events(run)
    errors = [e["msg"] for e in every if e["event"] == "error"]
    if errors:
        sys.exit(f"{run}: error events, a bug: {errors[:3]}")
    updates = [e for e in every if e["event"] == "update"]
    if control and any(e.get("gated") for e in updates):
        sys.exit(f"{run}: a gated update in a control run: a bug")
    return updates


def one_user(run):
    updates = [e for e in checked(run) if e["keyframe"] >= full_from]
    return 1000 * statistics.median(e["service"] for e in updates), sorted({e["state_bytes"] for e in updates})


m = {}
smoke = out / "smoke"
if (smoke / "contamination.txt").exists():
    _, sizes = one_user(smoke)
    m["smoke_state_bytes"] = sizes
    m["smoke_ok"] = sizes == [state_bytes]
step0 = out / "step0"
if (step0 / "contamination.txt").exists():
    t, sizes = one_user(step0)
    m.update(t_ms=t, P=math.floor(0.89 / (1.12 * t / 1000)), t_in_window=t_low <= t <= t_high, step0_state_bytes=sizes)
    (step0 / "metrics.json").write_text(json.dumps({"t_ms": t, "P": m["P"]}, indent=1))
m["grid"] = {}
for path in sorted(out.glob("grid/n*/r*/contamination.txt")):
    run = path.parent
    updates = checked(run)
    r = numbers(run)
    r["state_bytes_max"] = max((e["state_bytes"] for e in updates), default=None)
    r["service_ms_full"] = 1000 * statistics.median(e["service"] for e in updates if e["keyframe"] >= full_from)
    m["grid"].setdefault(int(run.parent.name[1:]), {})[run.name] = r
both = [n for n, reps in m["grid"].items() if len(reps) == 2 and all(r["pass"] for r in reps.values())]
m["capacity"] = max(both) if both else None
m["memory_first"] = any(r["gpu_mem_mib_max"] and r["gpu_mem_mib_max"] > 44000 for reps in m["grid"].values() for r in reps.values())
if m["capacity"] is not None and "P" in m:
    m["H1"] = abs(m["capacity"] - m["P"]) <= 1
    at_c = m["grid"][m["capacity"]].values()
    m["service_at_capacity_over_t"] = statistics.mean(r["service_ms_full"] for r in at_c) / m["t_ms"]
m["gate"] = {}
for path in sorted(out.glob("gate/*/n*/r*/contamination.txt")):
    run = path.parent
    arm = run.parents[1].name
    updates = checked(run, control=arm == "control")
    r = numbers(run)
    r["gated_share"] = sum(bool(e.get("gated")) for e in updates) / max(1, len(updates))
    m["gate"].setdefault(arm, {}).setdefault(int(run.parent.name[1:]), {})[run.name] = r
control, gate = m["gate"].get("control", {}), m["gate"].get("gate", {})
for n in sorted(set(control) & set(gate)):
    if len(control[n]) == 2 and len(gate[n]) == 2:
        m["H2"] = all(not r["pass"] for r in control[n].values()) and all(r["pass"] for r in gate[n].values())
        m["H2_N"] = n
m["windows"] = {}
for path in sorted(out.glob("windows/w*/contamination.txt")):
    w = int(path.parent.name[1:])
    updates = [e for e in checked(path.parent) if e["keyframe"] >= w + 1]
    t = 1000 * statistics.median(e["service"] for e in updates)
    m["windows"][w] = {"t_ms": t, "g37_fit_ms": 46.9 + 2.47 * (w + 2)}
for key in ("smoke_state_bytes", "smoke_ok", "t_ms", "P", "t_in_window", "capacity", "memory_first", "H1",
            "service_at_capacity_over_t", "H2", "H2_N", "windows"):
    if key in m:
        print(f"{key}: {m[key]}")
for n, reps in sorted(m["grid"].items()):
    for name, r in sorted(reps.items()):
        print(f"N={n} {name}: pass {r['pass']} ({r['missing_slo']} miss), worst p95 {r['e2e_p95_worst']}, service p50 "
              f"{r['service_p50']}, busy {r['loop_busy']:.2f}, {r['egress_mbit_s']:.1f} Mbit/s, GPU {r['gpu_mem_mib_max']:.0f} MiB, "
              f"state {r['state_bytes_max']} B, drops {r['drops']}")
for arm, by_n in sorted(m["gate"].items()):
    for n, reps in sorted(by_n.items()):
        for name, r in sorted(reps.items()):
            print(f"gate {arm} N={n} {name}: pass {r['pass']} ({r['missing_slo']} miss), worst p95 {r['e2e_p95_worst']}, "
                  f"gated {r['gated_share']:.2f}, busy {r['loop_busy']:.2f}")
(out / "metrics.json").write_text(json.dumps(m, indent=1))
EOF
}

value() { "$PY" -c 'import json, sys; print(json.load(open(sys.argv[1])).get(sys.argv[2], ""))' "$OUT/metrics.json" "$1"; }
passes() { "$PY" -c 'import json, sys; m = json.load(open(sys.argv[1]))["grid"][sys.argv[2]][sys.argv[3]]; sys.exit(0 if m["pass"] else 1)' "$OUT/metrics.json" "$1" "$2"; }
over_memory() { "$PY" -c 'import json, sys; m = json.load(open(sys.argv[1]))["grid"][sys.argv[2]]; sys.exit(0 if any((r["gpu_mem_mib_max"] or 0) > float(sys.argv[3]) for r in m.values()) else 1)' "$OUT/metrics.json" "$1" "$MEM_STOP"; }
grid_point() {  # grid_point <N>: both repeats; prints how many passed
  local n=$1 passed=0 rep
  for rep in 1 2; do
    measure "$OUT/grid/n$n/r$rep" "$n" 100 "${CLIENT[@]}" >&2 || exit 1
    report > /dev/null || exit 3
    passes "$n" "r$rep" && passed=$((passed + 1))
  done
  echo "$passed"
}
need_step0() {
  [ "$(value t_in_window)" = True ] || { echo "step 0 has not run, or t = $(value t_ms) ms is outside $T_LOW-$T_HIGH ms: no capacity"; exit 3; }
}

checks() {
  recon_pinned third_party/StreamVGGT "$STREAMVGGT_COMMIT"
  sums_ok streamvggt/model.safetensors || { echo "streamvggt/model.safetensors does not match SHA256SUMS"; exit 3; }
  docker run --rm --network none --user "$(id -u):$(id -g)" -v "$PWD:$PWD:ro" -w "$PWD" "$RECON" \
    python -B probes/recon_gaussians_check.py > "$OUT/recon_gaussians_check.log" 2>&1
  grep -q RECON_GAUSSIANS_OK "$OUT/recon_gaussians_check.log" || { echo "recon_gaussians_check failed: read $OUT/recon_gaussians_check.log"; exit 3; }
  docker run --rm --network none --user "$(id -u):$(id -g)" -v "$PWD:$PWD:ro" -v "$DATA:$DATA:ro" -w "$PWD" "$IMAGE" \
    python -B probes/live_client_check.py > "$OUT/live_client_check.log" 2>&1
  grep -q LIVE_CLIENT_CHECK_OK "$OUT/live_client_check.log" || { echo "live_client_check failed: read $OUT/live_client_check.log"; exit 3; }
  echo "G63 checks passed"
}

mkdir -p "$OUT"
export SERVER_ARGS="--window $WINDOW"
case ${1:-} in
  metrics) report ;;
  checks) checks ;;
  step0)
    checks
    DURATION=30 measure "$OUT/smoke" 1 100 "${CLIENT[@]}" || exit 1
    report > /dev/null || exit 3
    [ "$(value smoke_ok)" = True ] || { echo "smoke: state bytes from keyframe $FULL_FROM are $(value smoke_state_bytes), not [$STATE_BYTES]: a bug"; exit 3; }
    measure "$OUT/step0" 1 100 "${CLIENT[@]}" || exit 1
    report || exit 3
    need_step0
    echo "G63 step 0 done: t = $(value t_ms) ms, P = $(value P)" ;;
  capacity)
    need_step0
    P=$(value P) MAX=${G63_MAX_N:-1000}
    low=$((P > 2 ? P - 2 : 1)) fails=0 n=$low
    while [ "$n" -le "$MAX" ]; do
      passed=$(grid_point "$n") || exit $?
      if [ "$passed" = 0 ]; then fails=$((fails + 1)); else fails=0; fi
      [ "$n" = "$low" ] && first=$passed
      [ "$fails" -ge 2 ] && break
      over_memory "$n" && { echo "GPU memory above $MEM_STOP MiB at N = $n: memory first, the grid stops"; break; }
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
    report
    echo "G63 capacity done: C = $(value capacity)" ;;
  gate)
    C=$(value capacity)
    [ -n "$C" ] && [ "$C" != None ] || { echo "run capacity first"; exit 1; }
    n=$((2 * C))
    for rep in 1 2; do
      order="control gate"; [ "$rep" = 2 ] && order="gate control"
      for arm in $order; do
        SERVER_ARGS="--window $WINDOW"; [ "$arm" = gate ] && SERVER_ARGS="--window $WINDOW --novelty $TAU_LIVE"
        measure "$OUT/gate/$arm/n$n/r$rep" "$n" 100 "${CLIENT[@]}" --hold 0.5 --hold-seed 2 || exit 1
        report > /dev/null || exit 3
      done
    done
    report
    echo "G63 gate done: H2 = $(value H2)" ;;
  windows)
    need_step0
    for w in 4 16; do
      SERVER_ARGS="--window $w" measure "$OUT/windows/w$w" 1 100 "${CLIENT[@]}" || exit 1
    done
    report
    echo "G63 windows done" ;;
  *) echo "usage: $0 checks | step0 | capacity | gate | windows | metrics"; exit 1 ;;
esac
