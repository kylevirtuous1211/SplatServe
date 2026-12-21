#!/usr/bin/env bash
# G52 (LOG.md). Is the cap on each S2Tok user's scene memory a capacity knob worth turning? A smaller cap makes every
# update cheaper once a scene fills (G45b step 1: 96 ms at 2209 tokens against 155-157 ms at 4000), so more users fit
# in a second, at some cost in the scene's quality. The server already takes the cap (--scene-tokens, one value for
# every user); no per-user cap and no allocator (G25: with equal quality floors they serve as many as one setting).
#
# Step 0, quality (before any capacity run). G43's harness and protocol (bench/wholescene_step0.py: the 7 Mip-NeRF
# 360 scenes, every 8th photo held out and the rest fed in order, Final PSNR at the held-out cameras with one fitted
# scale, scored with gsplat in the ReCoSplat image), S2Tok in bf16 with the cap at 2000 (S-bf16-2k) and 1000
# (S-bf16-1k), one run per scene and cap (the outputs are deterministic). The control is G43's S-bf16 per scene (cap
# 4000), not rerun; S-bf16 on stump is rerun once first and must score within 0.01 dB of G43's (a bug check: the
# harness moved branches). Gate: if the cap 2000 loses more than 1 dB of Final PSNR on any scene against G43's S-bf16,
# G52 stops after step 0 and reports the quality cost only.
#
# Step 2, capacity (only if the gate passes). G48's protocol (bench/live_lib.sh: a fresh server per run, admission off
# with margin 100, N users 0.25 s apart on stump, 180 s, the same SLO, contamination and bug checks) with the server at
# --scene-tokens 2000. N = 6, 7, 8, 9, 10, 2 repeats each, stopping after two consecutive N where neither repeat passes;
# capacity = the largest N where both repeats pass. Bug check: no update's state exceeds 2000 tokens (6,668 B each).
#
# Pre-registered hypothesis, fixed before any run:
#   H1 with the cap at 2000 the server keeps at least 7 users within the SLO (prediction 8 +- 1: about 90 ms per
#      update at 2000 tokens, inflated 12% under load as in G48, against 0.89 s). Refuted if the capacity is below 7.
#   The null is G48's capacity at the cap 4000: 5 users, same scene, protocol and card.
#   Reported, not criteria: each scene's Final PSNR at 2000 and 1000 against 4000; the update time at the cap against
#   the 90 ms prediction (+-10%); bytes per update and egress.
#
# Usage: bash experiments/capacity/run_G52_s2tok-token-cap.sh step0      (quality; resumable; the GPU must be free)
#        bash experiments/capacity/run_G52_s2tok-token-cap.sh capacity   (step 2, after step 0 passes its gate)
#        bash experiments/capacity/run_G52_s2tok-token-cap.sh metrics    (re-derive outputs/capacity/G52/metrics.json)
set -u
cd "$(dirname "$0")/../.."
ROOT=$PWD
PY=python3
OUT=$(realpath -m "${G52_OUT:-outputs/capacity/G52}")
G43=$(realpath -m "${G43_OUT:-outputs/stateful-recon/G43}")
DATA=$(realpath -m "${MIPNERF360:-$HOME/datasets/mipnerf360/360_v2}")
SCENES=(bicycle bonsai counter garden kitchen room stump)
CAP=2000
WEIGHTS_DIR=$(realpath third_party/weights)
S2TOK=$(realpath -m third_party/S2Tok)
RECO=$(realpath -m third_party/ReCoSplat)
S2TOK_COMMIT=96e8f5885bc3ed9e4f5c5ffb2c66523d92447132
S2TOK_IMAGE=s2tok:96e8f58
RECO_IMAGE=recosplat:2aed81e
S2TOK_WEIGHTS=s2tok/s2tok_252.pt
STEP=$ROOT/bench/wholescene_step0.py
OFFLINE=(--network none --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$ROOT/bench:$ROOT/bench:ro" -v "$DATA:$DATA:ro")
S2TOK_RUN=(--gpus all "${OFFLINE[@]}" -v "$S2TOK:$S2TOK:ro" -e PYTHONPATH="$S2TOK"
           -v "$WEIGHTS_DIR/$S2TOK_WEIGHTS:$WEIGHTS_DIR/$S2TOK_WEIGHTS:ro")
PORT=${G52_PORT:-8790}
DURATION=${G52_DURATION:-180}
IMAGE=${S2TOK_LIVE_IMAGE:-s2tok-live:96e8f58}

quality_run() {  # quality_run <arm> <scene>: one harness run under recon_measure, with step 0's own _redo and _aborted
  local run=$OUT/step0/$1/$2_r1
  OUT=$OUT/step0 RECON_IMAGE=$S2TOK_IMAGE recon_measure "$run" "${S2TOK_RUN[@]}" -v "$run:$run" "$S2TOK_IMAGE" \
    python -B "$STEP" run "$1" "$DATA/$2" "$run" "$WEIGHTS_DIR"
}

score() {  # the harness's scoring of every step-0 run, in the ReCoSplat image (G43's rasterizer)
  docker run --rm --gpus all "${OFFLINE[@]}" -v "$OUT/step0:$OUT/step0" -e PYTHONPATH="$RECO" -v "$RECO:$RECO:ro" \
    -w "$RECO" "$RECO_IMAGE" python -B "$STEP" metrics "$OUT/step0" "$DATA" > "$OUT/step0/score.log" 2>&1 \
    || { echo "scoring failed: read $OUT/step0/score.log"; exit 1; }
}

report() {
  "$PY" - "$OUT" "$G43/metrics.json" "$CAP" <<'EOF'
import json, sys
from pathlib import Path
sys.path.insert(0, "bench")
from live_metrics import numbers

out, g43, cap = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text()), int(sys.argv[3])
TOKEN, GATE_DB, REPRO_DB, PREDICTION = 6668, 1.0, 0.01, 7
control = g43["arms"]["S-bf16"]["Q_by_scene"]
metrics = {"control_G43_S-bf16": control}
scored = out / "step0" / "metrics.json"
if scored.exists():
    runs = json.loads(scored.read_text())["runs"]
    repro = runs.get("S-bf16/stump", {}).get("final")
    metrics["repro_stump"] = {"G52": repro, "G43": g43["runs"]["S-bf16/stump"]["final"]}
    metrics["repro_ok"] = repro is not None and abs(repro - g43["runs"]["S-bf16/stump"]["final"]) <= REPRO_DB
    for arm in ("S-bf16-2k", "S-bf16-1k"):
        by_scene = {s: runs[f"{arm}/{s}"]["final"] for s in control if f"{arm}/{s}" in runs}
        metrics[arm] = {"Q_by_scene": by_scene, "delta_by_scene": {s: by_scene[s] - control[s] for s in by_scene},
                        "complete": len(by_scene) == len(control)}
    two = metrics["S-bf16-2k"]
    metrics["gate_passes"] = metrics["repro_ok"] and two["complete"] and min(two["delta_by_scene"].values()) >= -GATE_DB
    print(f"repro stump: {metrics['repro_stump']} ok {metrics['repro_ok']}")
    for arm in ("S-bf16-2k", "S-bf16-1k"):
        print(arm, {s: f"{v:+.2f}" for s, v in metrics[arm]["delta_by_scene"].items()})
    print("gate passes:", metrics["gate_passes"])
metrics["step2"] = {}
for path in sorted(out.glob("step2/n*/r*/contamination.txt")):
    run = path.parent
    updates = [e for e in map(json.loads, (run / "control.jsonl").read_text().splitlines()) if e["event"] == "update"]
    assert max(e["state_bytes"] for e in updates) <= cap * TOKEN, f"{run}: a scene above {cap} tokens: a bug"
    r = numbers(run)
    at_cap = [e["service"] for e in updates if e["state_bytes"] >= cap * TOKEN]
    r["service_at_cap_p50"] = sorted(at_cap)[len(at_cap) // 2] if at_cap else None
    r["share_at_cap"] = len(at_cap) / len(updates)
    metrics["step2"].setdefault(int(run.parent.name[1:]), {})[run.name] = r
both = [n for n, reps in metrics["step2"].items() if len(reps) == 2 and all(r["pass"] for r in reps.values())]
metrics["capacity"] = max(both) if both else None
metrics["H1_holds"] = metrics["capacity"] is not None and metrics["capacity"] >= PREDICTION
for n, reps in sorted(metrics["step2"].items()):
    for name, r in sorted(reps.items()):
        print(f"N={n} {name}: pass {r['pass']} ({r['missing_slo']} miss), worst p95 {r['e2e_p95_worst']:.3f} s, update at the "
              f"cap {r['service_at_cap_p50'] and round(r['service_at_cap_p50'] * 1000)} ms ({r['share_at_cap']:.0%} of updates), "
              f"loop busy {r['loop_busy']:.2f}, {r['egress_mbit_s']:.1f} Mbit/s, bytes p50 {r['bytes_p50']}, drops {r['drops']}")
if metrics["step2"]:
    print(f"capacity at {cap} tokens: {metrics['capacity']} (H1 >= {PREDICTION}: {metrics['H1_holds']})")
(out / "metrics.json").write_text(json.dumps(metrics, indent=1))
EOF
}

case ${1:-} in
  metrics) report; exit ;;
  step0)
    . bench/sweep_lib.sh
    . bench/recon_lib.sh
    recon_pinned "$S2TOK" "$S2TOK_COMMIT"
    sums_ok "$S2TOK_WEIGHTS" || { echo "S2Tok's weights fail their sha256"; exit 3; }
    mkdir -p "$OUT/step0/_redo" "$OUT/step0/_aborted"
    quality_run S-bf16 stump
    for scene in "${SCENES[@]}"; do
      for arm in S-bf16-2k S-bf16-1k; do quality_run "$arm" "$scene"; done
    done
    wait_free
    score
    report
    echo "G52 step 0 done" ;;
  capacity)
    source bench/live_lib.sh
    report > /dev/null
    "$PY" -c 'import json, sys; sys.exit(0 if json.load(open(sys.argv[1])).get("gate_passes") else 1)' "$OUT/metrics.json" \
      || { echo "step 0's gate does not pass (or step 0 has not run): no capacity runs"; exit 0; }
    export SERVER_ARGS="--scene-tokens $CAP"
    OUT=$OUT/step2
    fails=0
    for users in 6 7 8 9 10; do
      passed_any=0
      for rep in 1 2; do
        run=$OUT/n$users/r$rep
        measure "$run" "$users" 100 --video "$DATA/stump/images_4" --frames 0 --bounce --offset 7 || exit 1
        "$PY" -c 'import sys; sys.path.insert(0, "bench"); from live_metrics import numbers; sys.exit(0 if numbers(sys.argv[1])["pass"] else 1)' \
          "$run" && passed_any=1
      done
      if [ "$passed_any" = 1 ]; then fails=0; else fails=$((fails + 1)); fi
      [ "$fails" -ge 2 ] && break
    done
    OUT=${OUT%/step2}
    report
    echo "G52 capacity done" ;;
  *) echo "usage: $0 step0 | capacity | metrics"; exit 1 ;;
esac
