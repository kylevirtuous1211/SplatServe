#!/usr/bin/env bash
# G61 (LOG.md). The novelty gate: when a user's phone is held still, the next keyframe shows nothing new, so the server
# skips the model and sends the last result again (bench/novelty.py, live_server.py --novelty). It reads only the
# uploaded JPEG, never the model, so it is meant for any feed-forward model; park (G58) is its S2Tok-only special case.
# Exploratory lane; registered in plan mode on 2026-12-20 (Taipei).
#
# Novelty: the largest cell difference between 32x18 grey thumbnails of the upload and of the user's last frame that
# ran the model (grey levels). Repeats: a held phone's copy of the same view (bench/novelty.jitter_jpeg: up to 1 px
# shift, noise of 2 grey levels, a JPEG re-encode), seeded.
# Step 0 (CPU, `step0`): the novelty of adjacent fed photos (a new view) and of jittered repeats, in the offline
#   pipeline (S2Tok's 252x252 square) and the live one (the client's 512x288 JPEG). The threshold tau of each pipeline is
#   set on the calibration scenes bicycle, garden, room (jitter seed 1): if the 99th percentile of the repeats is below
#   the 1st percentile of the new views, tau is their geometric mean; if they overlap, G61 stops here. tau is then
#   written into this runner (TAU_LIVE) and bench/wholescene_step0.py (TAU_OFFLINE) and committed, and never changed.
#   H1 (no false skips): on the held-out scenes bonsai, counter, kitchen, stump (seed 2), at most 1% of the new views
#      fall below tau, in each pipeline; refuted above 1%. Also reported against 1%: DAVIS 2017 val at 1 Hz and
#      KITTI-360's adjacent frames (live pipeline); teleego's egocentric frames: the share below tau, reported.
#   H1b (repeats are skipped): on the held-out scenes at least 90% of the jittered repeats fall below tau; refuted below.
# Live (Ada, `live`): G48/G56's protocol and server (bench/live_lib.sh: a fresh server per run, N users 0.25 s apart
#   walking stump's photos to the end and back, 180 s, admission off with margin 100, the partial update with random
#   selection), the users holding still for half their uploads (live_client --hold 0.5: each photo then one jittered
#   repeat, seed 2) or never (--hold 0). Arms, two repeats each, interleaved: control and gate (--novelty TAU_LIVE)
#   at N = 20 with --hold 0.5, and at N = 13 with --hold 0.
#   H3: at N = 20 with --hold 0.5 the gate passes G34's SLO in both repeats and the control fails both; refuted otherwise.
#   H4 (no cost without pauses): at N = 13 with --hold 0 the gate marks under 1% of updates gated and passes both
#      repeats; refuted otherwise, unless the control at N = 13 fails too (then undecided, reported).
# StreamSplat (Ada, `streamsplat`): the same gate and workload on the StreamSplat live server (G34: 20 users pass,
#   23 and 24 fail): control and gate at N = 30 with --hold 0.5, two repeats each.
#   H5: the gate passes both repeats and the control fails both; refuted otherwise. Quality not re-measured (G24).
# Reported, not criteria: the gated share, egress (the gate resends the whole scene without G62's deltas), loop busy.
# Scope: the pause share is injected, not measured on real users.
# Bug checks (exit 3): probes/gate_check.py before the live runs (the gate's rule, and stump's repeats below TAU_LIVE,
#   its adjacent photos above); no gated update in a control run; no traceback.
# The offline quality arms on nano4 are experiments/capacity/g61_nano4.sh, sourced below.
#
# Usage: bash experiments/capacity/run_G61_novelty-gate.sh step0 | live | streamsplat | metrics
set -u
cd "$(dirname "$0")/../.."
ROOT=$PWD
PY=python3
OUT=${G61_OUT:-outputs/capacity/G61}
PORT=${G61_PORT:-8790}
DURATION=${G61_DURATION:-180}
SCENE=stump
DATA=$(realpath -m "${MIPNERF360:-$HOME/datasets/mipnerf360/360_v2}")
IMAGE=${S2TOK_LIVE_IMAGE:-s2tok-live:96e8f58}
TAU_LIVE=39.58  # step 0 (outputs/capacity/G61/step0/step0.json, live tau 39.58; offline 54.44), fixed 2026-12-20
CLIENT=(--video "$DATA/$SCENE/images_4" --frames 0 --bounce --offset 7)
S2TOK_ARGS="--active-tokens 1000 --select random"
source bench/live_lib.sh
[ -f experiments/capacity/g61_nano4.sh ] && source experiments/capacity/g61_nano4.sh

report() {
  "$PY" - "$OUT" <<'PYEOF'
import json, sys
from pathlib import Path
sys.path.insert(0, "bench")
from live_metrics import numbers
out = Path(sys.argv[1])
m = {"runs": {}}
for path in sorted(out.glob("live/*/*/n*/r*/contamination.txt")):
    run = path.parent
    model, arm, n = run.parents[2].name, run.parents[1].name, int(run.parent.name[1:])
    updates = [e for e in map(json.loads, (run / "control.jsonl").read_text().splitlines()) if e["event"] == "update"]
    gated = sum(bool(e.get("gated")) for e in updates)
    if arm.startswith("control") and gated:
        sys.exit(f"{run}: a gated update in a control run: a bug")
    r = numbers(run)
    r["gated_share"] = gated / max(1, len(updates))
    m["runs"].setdefault(model, {}).setdefault(arm, {}).setdefault(n, {})[run.name] = r
both = lambda model, arm, n, ok: (lambda reps: len(reps) == 2 and all(ok(r) for r in reps.values()))(
    m["runs"].get(model, {}).get(arm, {}).get(n, {}))
passes, fails = (lambda r: r["pass"]), (lambda r: not r["pass"])
runs = m["runs"]
if runs.get("s2tok", {}).get("gate-hold", {}).get(20) and runs["s2tok"].get("control-hold", {}).get(20):
    m["H3"] = both("s2tok", "gate-hold", 20, passes) and both("s2tok", "control-hold", 20, fails)
if runs.get("s2tok", {}).get("gate-still", {}).get(13):
    control_ok = both("s2tok", "control-still", 13, passes)
    m["H4"] = (both("s2tok", "gate-still", 13, lambda r: r["pass"] and r["gated_share"] < 0.01) if control_ok
               else "undecided: the control failed")
if runs.get("streamsplat", {}).get("gate-hold", {}).get(30):
    m["H5"] = both("streamsplat", "gate-hold", 30, passes) and both("streamsplat", "control-hold", 30, fails)
for model, arms in sorted(runs.items()):
    for arm, by_n in sorted(arms.items()):
        for n, reps in sorted(by_n.items()):
            for name, r in sorted(reps.items()):
                print(f"{model} {arm} N={n} {name}: pass {r['pass']} ({r['missing_slo']} miss), worst p95 "
                      f"{r['e2e_p95_worst']:.2f}, gated {r['gated_share']:.2f}, busy {r['loop_busy']:.2f}, "
                      f"{r['egress_mbit_s']:.0f} Mbit/s, drops {r['drops']}")
print({k: v for k, v in m.items() if k != "runs"})
(out / "metrics.json").write_text(json.dumps(m, indent=1))
PYEOF
}

need_tau() { [ -n "$TAU_LIVE" ] || { echo "TAU_LIVE is not set: run step0, write its live tau here and commit"; exit 1; }; }
gate_check() {
  docker run --rm --network none --cpus 2 --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$ROOT:$ROOT:ro" \
    -v "$DATA:$DATA:ro" -w "$ROOT" "$IMAGE" python -B probes/gate_check.py "$TAU_LIVE" "$DATA/$SCENE/images_4" \
    > "$OUT/gate_check.log" 2>&1
  grep -q GATE_OK "$OUT/gate_check.log" || { echo "gate_check failed: read $OUT/gate_check.log"; exit 3; }
}
arm_pair() {  # arm_pair <model> <N> <hold> <suffix>: control and gate, two repeats, interleaved
  local model=$1 n=$2 hold=$3 suffix=$4 base rep order arm
  base=$([ "$model" = s2tok ] && echo "$S2TOK_ARGS" || echo "")
  for rep in 1 2; do
    order="control gate"; [ "$rep" = 2 ] && order="gate control"
    for arm in $order; do
      export SERVER_ARGS="$base"; [ "$arm" = gate ] && SERVER_ARGS="$base --novelty $TAU_LIVE"
      LIVE_MODEL=$model measure "$OUT/live/$model/$arm-$suffix/n$n/r$rep" "$n" 100 "${CLIENT[@]}" --hold "$hold" || exit 1
    done
  done
}

mkdir -p "$OUT"
case ${1:-} in
  metrics) report ;;
  step0)
    docker run --rm --network none --cpus 2 --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$ROOT:$ROOT:ro" \
      -v "$(realpath outputs):$(realpath outputs)" -v "$DATA:$DATA:ro" -v "$(realpath third_party/data):$(realpath third_party/data):ro" \
      -v "$HOME/datasets/teleego/frames:$HOME/datasets/teleego/frames:ro" -w "$ROOT" "$IMAGE" \
      python -B bench/novelty.py step0 "$OUT/step0" --data "$DATA" --davis "$(realpath third_party/data/davis/DAVIS)" \
      --kitti "$(realpath third_party/data/kitti360/kitti360.mp4)" --teleego "$HOME/datasets/teleego/frames" || exit 1
    "$PY" -c 'import json, sys; p = json.load(open(sys.argv[1]))["pipelines"]; sys.exit(0 if all(r["separable"] for r in p.values()) else 3)' \
      "$OUT/step0/step0.json" || { echo "G61 step 0: new views and repeats overlap: the gate stops here, as registered"; exit 3; }
    echo "G61 step 0 done: write the live tau into TAU_LIVE and the offline tau into bench/wholescene_step0.py, then commit" ;;
  live)
    need_tau; gate_check
    arm_pair s2tok 20 0.5 hold
    arm_pair s2tok 13 0 still
    report; echo "G61 live done" ;;
  streamsplat)
    need_tau; gate_check
    arm_pair streamsplat 30 0.5 hold
    report; echo "G61 streamsplat done" ;;
  stage)  # the offline half's CPU checks first: the hold plan, the jitter seeds, GateStep's rule, the nano4 guards
    docker run --rm --network none --cpus 2 -e OMP_NUM_THREADS=2 --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$ROOT:$ROOT:ro" \
      -v "$DATA:$DATA:ro" -w "$ROOT" s2tok:96e8f58 python -B probes/gate_offline_check.py 2>&1 | grep -q GATE_OFFLINE_OK ||
      { echo "probes/gate_offline_check.py failed"; exit 3; }
    bash probes/g61_nano4_check.sh 2>&1 | grep -q G61_NANO4_OK || { echo "probes/g61_nano4_check.sh failed"; exit 3; }
    stage ;;
  submit|fetch|score|clean|report_offline) "$@" ;;
  node) node "${2:?smoke or main}" ;;
  *) echo "usage: $0 step0 | live | streamsplat | metrics | stage | submit smoke|main | fetch | score | clean | report_offline"; exit 1 ;;
esac
