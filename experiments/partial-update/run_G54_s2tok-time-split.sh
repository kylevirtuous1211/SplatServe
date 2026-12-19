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
# Profile (`profile`, after G55; runs only once the revised calibration is approved in plan mode): the same script's
# `profile` at the caps 576 and 4000, updates one second apart as G48's users send them; at each cap the memory is
# filled, 20 updates are timed without the profiler and 20 under torch.profiler, every GPU kernel and copy attributed to
# the innermost part that launched it (frame blocks 0-12, global blocks, frame-local blocks, scene-local blocks,
# decoder, Gaussian head, admission, positions, colour, model.step rest, static_scene, encode, engine.update rest).
#   "Attention" (fixed before the run): kernels whose names hold flash, fmha, sdpa or softmax, plus everything the
#   admission head's two MultiheadAttention modules launch. Idle: an update's wall time less the union of its GPU
#   intervals. Copies: host-to-device and device-to-host memcpy time.
#   Calibration (bug check, exit 3): the unprofiled update at cap 4000 between 150 and 165 ms.
#   Null: the FLOP split counted from the code at 4000 tokens (fixed 11%, linear in the tokens 62%, attention 27%).
#   Predictions, reported: at cap 4000 attention 30-64 ms; copies and idle together 5-15 ms; the frame upload <= 3 ms.
#   Decisions: attention >= 60 ms at cap 4000 sends an attention arm to plan mode; copies and idle >= 15 ms send a
#   pinned-memory and overlap experiment to plan mode; neither is run here.
#
# Usage: bash experiments/partial-update/run_G54_s2tok-time-split.sh step0     (the GPU must be free; resumable)
#        bash experiments/partial-update/run_G54_s2tok-time-split.sh profile   (after G55; the GPU must be free)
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
prof = out / "profile/r1/profile.json"
if prof.exists():
    caps = json.loads(prof.read_text())["caps"]
    p = {int(cap): row["median_ms"] for cap, row in caps.items()}
    top = p[4000]
    metrics["profile"] = {"median_ms_by_cap": p, "calibration_ok": 150 <= top["service_plain"] <= 165,
                          "attention_ms": top["attention"], "copies_idle_ms": top["HtoD"] + top["DtoH"] + top["idle"],
                          "attention_arm_to_plan": top["attention"] >= 60,
                          "pinned_to_plan": top["HtoD"] + top["DtoH"] + top["idle"] >= 15}
    for cap in sorted(p):
        print(f"profile cap {cap}: " + ", ".join(f"{k} {v:.1f}" for k, v in sorted(p[cap].items())) + " ms")
    print("profile:", {k: v for k, v in metrics["profile"].items() if k != "median_ms_by_cap"})
(out / "metrics.json").write_text(json.dumps(metrics, indent=1))
if prof.exists() and not metrics["profile"]["calibration_ok"]:
    sys.exit(4)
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
  profile)
    . bench/sweep_lib.sh
    . bench/recon_lib.sh
    recon_pinned "$S2TOK" "$S2TOK_COMMIT"
    sums_ok "$S2TOK_WEIGHTS" || { echo "S2Tok's weights fail their sha256"; exit 3; }
    mkdir -p "$OUT/_redo" "$OUT/_aborted"
    run=$OUT/profile/r1
    recon_measure "$run" "${RUN_ARGS[@]}" "$RECON_IMAGE" python -B bench/s2tok_time_split.py profile \
      "$DATA/stump/images_4" "$run" --weights "$WEIGHTS_DIR/$S2TOK_WEIGHTS" --period 1
    report
    [ $? = 4 ] && { echo "G54 profile: calibration failed (unprofiled update at cap 4000 outside 150-165 ms)"; exit 3; }
    echo "G54 profile done" ;;
  *) echo "usage: $0 step0 | profile | metrics"; exit 1 ;;
esac
