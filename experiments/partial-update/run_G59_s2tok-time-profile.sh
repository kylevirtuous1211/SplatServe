#!/usr/bin/env bash
# G59 (LOG.md). Where does one S2Tok update's GPU time go, part by part, on the live server's path, and how much of it
# is attention, copies between the CPU and the GPU, and the GPU waiting? Exploratory lane. Registered in plan mode on
# 2026-12-20 (G54's profile, moved here because G54's entry is written; the calibration revised after G54's failed).
#
# Setup: bench/s2tok_time_split.py `profile` in the s2tok-live image (S2TokEngine as the server builds it: 448x252,
# tf32 matmuls, bf16 model, then the q8 encode), stump's photos through the client's 512x288 JPEG and the server's
# decode, at the memory caps 576 and 4000, updates one second apart as G48's users send them. At each cap the memory is
# filled, 20 updates are timed without the profiler and 20 under torch.profiler; every GPU kernel and copy is
# attributed to the innermost part that launched it (frame blocks 0-12, global blocks, frame-local blocks, scene-local
# blocks, decoder, Gaussian head, admission, positions, colour, model.step rest, static_scene, encode, engine.update
# rest).
#   "Attention", fixed before the run: kernels whose names hold flash, fmha, sdpa or softmax, plus everything the
#   admission head's two MultiheadAttention modules launch. Idle: the unprofiled update's median time less the
#   profiled updates' median GPU busy time (the union of their GPU intervals); fixed after a 3-update smoke of the
#   instrument at cap 576 showed the profiler adding about 40 ms of CPU time per update, so the profiled wall time
#   less GPU busy measures the profiler (it is reported, not used). Copies: host-to-device and device-to-host memcpy time.
#   Calibration (bug check, exit 3), the revised one: the unprofiled update at cap 4000, one second apart, between 150
#   and 165 ms. It passing releases G56 and G58 on the Ada; it failing stops them until plan mode.
#   Null: the FLOP split counted from the code at 4000 tokens (fixed 11%, linear in the tokens 62%, attention 27%).
#   Predictions, reported: at cap 4000 attention 30-64 ms; copies and idle together 5-15 ms; the frame upload <= 3 ms.
#   Decisions: attention >= 60 ms at cap 4000 sends an attention arm to plan mode; copies and idle >= 15 ms send a
#   pinned-memory and overlap experiment to plan mode; neither is run here.
#
# Usage: bash experiments/partial-update/run_G59_s2tok-time-profile.sh            (the GPU must be free; resumable)
#        bash experiments/partial-update/run_G59_s2tok-time-profile.sh metrics    (re-derive outputs/partial-update/G59/metrics.json)
set -u
cd "$(dirname "$0")/../.."
ROOT=$PWD
PY=python3
OUT=$(realpath -m "${G59_OUT:-outputs/partial-update/G59}")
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
  "$PY" - "$OUT" <<'PYEOF'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
caps = json.loads((out / "r1/profile.json").read_text())["caps"]
p = {int(cap): row["median_ms"] for cap, row in caps.items()}
top = p[4000]
copies_idle = top["HtoD"] + top["DtoH"] + top["idle_unprofiled"]
metrics = {"median_ms_by_cap": p, "calibration_ms": top["service_plain"],
           "calibration_ok": 150 <= top["service_plain"] <= 165, "attention_ms": top["attention"],
           "copies_idle_ms": copies_idle, "attention_arm_to_plan": top["attention"] >= 60,
           "pinned_to_plan": copies_idle >= 15, "updates_per_cap": {c: len(r["updates"]) for c, r in caps.items()}}
for cap in sorted(p):
    print(f"cap {cap}: " + ", ".join(f"{k} {v:.1f}" for k, v in sorted(p[cap].items(), key=lambda kv: -kv[1])) + " ms")
print({k: v for k, v in metrics.items() if k != "median_ms_by_cap"})
(out / "metrics.json").write_text(json.dumps(metrics, indent=1))
sys.exit(0 if metrics["calibration_ok"] else 3)
PYEOF
}

case ${1:-} in
  metrics) report; exit ;;
  "")
    . bench/sweep_lib.sh
    . bench/recon_lib.sh
    recon_pinned "$S2TOK" "$S2TOK_COMMIT"
    sums_ok "$S2TOK_WEIGHTS" || { echo "S2Tok's weights fail their sha256"; exit 3; }
    mkdir -p "$OUT/_redo" "$OUT/_aborted"
    recon_measure "$OUT/r1" "${RUN_ARGS[@]}" "$RECON_IMAGE" python -B bench/s2tok_time_split.py profile \
      "$DATA/stump/images_4" "$OUT/r1" --weights "$WEIGHTS_DIR/$S2TOK_WEIGHTS" --period 1
    report || { echo "G59: calibration failed (the unprofiled update at cap 4000 outside 150-165 ms): G56 and G58 wait"; exit 3; }
    echo "G59 done" ;;
  *) echo "usage: $0 [metrics]"; exit 1 ;;
esac
