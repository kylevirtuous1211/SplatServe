#!/usr/bin/env bash
# G54 (LOG.md). Where does one S2Tok update's time go on the live server's path, and what would an update cost if only
# k = 1000 of the 4000 scene tokens went through the network (the partial update of G55/G56)? Exploratory lane.
#
# Step 0 (this runner's `step0`, before any partial-update code exists): bench/s2tok_time_split.py in the s2tok-live
# image (S2TokEngine as the server builds it: 448x252, tf32 matmuls, bf16 model, then the q8 encode), stump's photos
# through the client's 512x288 JPEG and the server's decode. The memory cap is set to 576, 1000, 2000 and 4000 tokens in
# turn; at each cap the memory is filled, then 20 updates are timed as gpu_loop times them (service = engine.update plus
# encode), 20 with the parts split (frame upload, model.step, static_scene, encode) and 20 with the model's admission
# and token-position steps timed alone.
#   Registered derivation (fixed before the run):
#     t = service(cap 1000) + [static + encode + admission + positions](cap 4000) - [the same](cap 1000), because a
#     partial update at k = 1000 runs the network on 1000 tokens but still post-processes, encodes, admits against and
#     re-centres the whole 4000-token scene;
#     P = floor(0.89 / (1.12 t)), the server's admission budget over G48's 12% slowdown under load: G56's prediction.
#   The fixed cost is the intercept of a least-squares line of service against the cap over the four caps.
#   Calibration (bug check, exit 3): service at cap 4000 between 150 and 165 ms (G48 measured 155-159 ms at the cap).
#   Prediction, reported: t 70-85 ms, P 9-11; the intercept 51-62 ms (Fable's estimate from G45b's fit).
#   If P < 7, G56 does not run its capacity grid; if 7 <= P < 9, G56 runs and its H1 (capacity >= 9) is expected to fail.
#
# The profile the plan put here runs as G59 (experiments/partial-update/run_G59_s2tok-time-profile.sh), after the
# calibration was revised in plan mode on 2026-12-20.
#
# Usage: bash experiments/partial-update/run_G54_s2tok-time-split.sh step0     (the GPU must be free; resumable)
#        bash experiments/partial-update/run_G54_s2tok-time-split.sh metrics   (re-derive outputs/partial-update/G54/metrics.json)
set -u
cd "$(dirname "$0")/../.."
ROOT=$PWD
PY=python3
OUT=$(realpath -m "${G54_OUT:-outputs/partial-update/G54}")
DATA=$(realpath -m "${MIPNERF360:-$HOME/datasets/mipnerf360/360_v2}")
WEIGHTS_DIR=$(realpath third_party/weights)
S2TOK=$(realpath -m third_party/S2Tok)
S2TOK_COMMIT=96e8f5885bc3ed9e4f5c5ffb2c66523d92447132
S2TOK_WEIGHTS=s2tok/s2tok_252.pt
export RECON_IMAGE=${S2TOK_LIVE_IMAGE:-s2tok-live:96e8f58}
REAL_OUTPUTS=$(realpath outputs)
RUN_ARGS=(--gpus all --network none --user "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONPATH="$S2TOK"
          -v "$ROOT:$ROOT:ro" -v "$REAL_OUTPUTS:$REAL_OUTPUTS" -v "$S2TOK:$S2TOK:ro" -v "$DATA:$DATA:ro"
          -v "$WEIGHTS_DIR/$S2TOK_WEIGHTS:$WEIGHTS_DIR/$S2TOK_WEIGHTS:ro" -w "$ROOT")

report() {
  "$PY" - "$OUT" <<'EOF'
import json, math, sys
from pathlib import Path
out = Path(sys.argv[1])
step0 = json.loads((out / "step0/r1/step0.json").read_text())
med = {int(cap): row["median_ms"] for cap, row in step0["caps"].items()}
whole = lambda m: m["static"] + m["encode"] + m["admit"] + m["positions"]
t = med[1000]["service"] + whole(med[4000]) - whole(med[1000])
caps = sorted(med)
xs, ys = caps, [med[c]["service"] for c in caps]
mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
metrics = {"median_ms_by_cap": med, "t_k1000_ms": t, "P": math.floor(0.89 / (1.12 * t / 1000)),
           "intercept_ms": my - slope * mx, "slope_us_per_token": 1000 * slope,
           "calibration_ok": 150 <= med[4000]["service"] <= 165, "gpu": step0["gpu"]}
metrics["G56_capacity_runs"] = metrics["P"] >= 7
for cap in caps:
    print(f"cap {cap}: " + ", ".join(f"{k} {v:.1f}" for k, v in med[cap].items()) + " ms")
print(f"t(k=1000) {t:.1f} ms -> P {metrics['P']}; intercept {metrics['intercept_ms']:.1f} ms, "
      f"{metrics['slope_us_per_token']:.1f} us/token; calibration ok {metrics['calibration_ok']}")
(out / "metrics.json").write_text(json.dumps(metrics, indent=1))
sys.exit(0 if metrics["calibration_ok"] else 3)
EOF
}

case ${1:-} in
  metrics) report; exit ;;
  step0)
    . bench/sweep_lib.sh
    . bench/recon_lib.sh
    recon_pinned "$S2TOK" "$S2TOK_COMMIT"
    sums_ok "$S2TOK_WEIGHTS" || { echo "S2Tok's weights fail their sha256"; exit 3; }
    mkdir -p "$OUT/_redo" "$OUT/_aborted"
    run=$OUT/step0/r1
    recon_measure "$run" "${RUN_ARGS[@]}" "$RECON_IMAGE" python -B bench/s2tok_time_split.py step0 \
      "$DATA/stump/images_4" "$run" --weights "$WEIGHTS_DIR/$S2TOK_WEIGHTS"
    report || { echo "G54 step 0: calibration failed (service at cap 4000 outside 150-165 ms)"; exit 3; }
    echo "G54 step 0 done" ;;
  *) echo "usage: $0 step0 | metrics"; exit 1 ;;
esac
