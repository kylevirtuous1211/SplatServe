#!/usr/bin/env bash
# G66 (LOG.md). Random selection of S2Tok's 1000 active tokens beat the admission head's attention (G55, G57) and beat
# round robin by 2.12 dB (G60), and G60 ruled out even refreshing and admitting more tokens as the reason. The one
# explanation left is that random's active set is spread over the whole memory, where rr's is one contiguous run of
# tokens from a few photos and attention's is what the current photo sees. The stride selector (bench/s2tok_partial.py)
# refreshes every token every M / k steps as rr does and is as deterministic, but takes every (n // r)-th of the n
# choosable tokens (r the slots left beside the just-admitted ones) from a phase that advances one a step: the same
# schedule, spread. Exploratory lane; registered in plan mode on 2026-12-20.
#
# Protocol: G55's and G60's unchanged (bench/wholescene_step0.py: the 7 Mip-NeRF 360 scenes at 252x252, every 8th
# photo held out and the rest fed in order, Final PSNR at the held-out cameras with one fitted scale, scored with
# gsplat in the ReCoSplat image; S2Tok in bf16, memory cap 4000, one run per scene, deterministic on this card). One
# arm, P-1000-stride: k = 1000, the tokens admitted at a step active at the next, the rest by stride. Not rerun, as
# comparisons: G43's S-bf16, G55's P-1000-random (the mean of its two seeds) and P-1000-attn, G60's P-1000-rr.
# Pre-registered, fixed before any run:
#   H1: stride's paired median difference against random lies within +-0.10 dB, and stride passes G55's gate
#      thresholds against S-bf16 (median delta >= -0.3 dB, worst >= -1.0 dB). Prediction: holds, and stride leads rr by
#      about 2 dB; then the spread of the active set, not randomness, is what keeps the quality.
#      Refuted if stride trails random by more than 0.10 dB (paired median) with random ahead in at least 5 of 7 scenes;
#      then spread alone is not enough and the selector stays random.
#   Reported, not criteria: stride against rr and against attn (paired); the tokens each scene's memory reached under
#   stride, rr, random and S-bf16; time per step.
#   Changes neither G56's selector nor the live server's default.
# Bug checks (exit 3) before the runs: check-partial on stump (bench/wholescene_step0.py, every selector stride included:
# frozen rows unchanged, at most k active, the score covering every token, a PartialStep rebuilt from dump() equal to
# one kept).
#
# Usage: bash experiments/partial-update/run_G66_s2tok-partial-stride.sh            (resumable; the GPU must be free)
#        bash experiments/partial-update/run_G66_s2tok-partial-stride.sh metrics    (re-derive outputs/partial-update/G66/summary.json)
set -u
cd "$(dirname "$0")/../.."
ROOT=$PWD
PY=python3
OUT=$(realpath -m "${G66_OUT:-outputs/partial-update/G66}")
G43=$(realpath -m "${G43_OUT:-outputs/stateful-recon/G43}")
G55=$(realpath -m "${G55_OUT:-outputs/partial-update/G55}")
G60=$(realpath -m "${G60_OUT:-outputs/partial-update/G60}")
DATA=$(realpath -m "${MIPNERF360:-$HOME/datasets/mipnerf360/360_v2}")
SCENES=(bicycle bonsai counter garden kitchen room stump)
ARM=P-1000-stride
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

report() {
  "$PY" - "$OUT" "$G43" "$G55" "$G60" <<'PYEOF'
import json, statistics, sys
from pathlib import Path
out, g43, g55, g60 = (Path(p) for p in sys.argv[1:5])
control = json.loads((g43 / "metrics.json").read_text())["arms"]["S-bf16"]["Q_by_scene"]
arms = json.loads((g55 / "summary.json").read_text())["arms"]
rr_summary = json.loads((g60 / "summary.json").read_text())
runs = json.loads((out / "metrics.json").read_text())["runs"]
scenes = sorted(control)
stride = {s: runs[f"P-1000-stride/{s}"]["final"] for s in scenes if f"P-1000-stride/{s}" in runs}
random = {s: (arms["P-1000-random-s0"]["Q_by_scene"][s] + arms["P-1000-random-s1"]["Q_by_scene"][s]) / 2 for s in scenes}
attn = arms["P-1000-attn"]["Q_by_scene"]
rr = {s: control[s] + rr_summary["delta_by_scene"][s] for s in scenes}
steps = {s: [json.loads(l) for l in (out / f"P-1000-stride/{s}_r1/steps.jsonl").read_text().splitlines()] for s in stride}
delta = {s: stride[s] - control[s] for s in stride}
r = {"delta_by_scene": delta, "complete": len(stride) == len(scenes),
     "median_delta": statistics.median(delta.values()) if delta else None, "worst_delta": min(delta.values()) if delta else None,
     "tokens_by_scene": {s: {"stride": steps[s][-1]["tokens"], "rr": rr_summary["tokens_by_scene"][s]["rr"],
                             "random_s0": arms["P-1000-random-s0"]["tokens_by_scene"][s],
                             "random_s1": arms["P-1000-random-s1"]["tokens_by_scene"][s],
                             "S-bf16": arms["S-bf16-freeze"]["tokens_by_scene"][s]} for s in stride},
     "t_ms_median": statistics.median(x["t_ms"] for s in stride for x in steps[s]) if stride else None}
if r["complete"]:
    for name, other in (("random", random), ("rr", rr), ("attn", attn)):
        d = {s: stride[s] - other[s] for s in scenes}
        r[f"stride_minus_{name}"] = {"by_scene": d, "median": statistics.median(d.values()),
                                     "stride_ahead": sum(v > 0 for v in d.values())}
    p = r["stride_minus_random"]
    r["gate_ok"] = r["median_delta"] >= -0.3 and r["worst_delta"] >= -1.0
    r["H1"] = abs(p["median"]) <= 0.10 and r["gate_ok"]
    r["H1_refuted"] = p["median"] < -0.10 and len(scenes) - p["stride_ahead"] >= 5
    print(f"H1 {r['H1']} | refuted {r['H1_refuted']} | stride - random median {p['median']:+.2f} dB "
          f"(stride ahead {p['stride_ahead']}/7) | stride - rr {r['stride_minus_rr']['median']:+.2f} dB "
          f"| stride - attn {r['stride_minus_attn']['median']:+.2f} dB | gate {r['gate_ok']}")
print(f"stride: median {r['median_delta']}, worst {r['worst_delta']};", {s: f"{v:+.2f}" for s, v in delta.items()})
print("tokens:", r["tokens_by_scene"])
(out / "summary.json").write_text(json.dumps(r, indent=1))
PYEOF
}

case ${1:-} in
  metrics) report; exit ;;
  "")
    . bench/sweep_lib.sh
    . bench/recon_lib.sh
    recon_pinned "$S2TOK" "$S2TOK_COMMIT"
    sums_ok "$S2TOK_WEIGHTS" || { echo "S2Tok's weights fail their sha256"; exit 3; }
    for needed in "$G43/metrics.json" "$G55/summary.json" "$G60/summary.json"; do
      [ -f "$needed" ] || { echo "$needed is missing: the comparison arms are not on this machine"; exit 1; }
    done
    mkdir -p "$OUT/_redo" "$OUT/_aborted" "$OUT/checks"
    RECON_IMAGE=$S2TOK_IMAGE recon_measure "$OUT/checks/partial" "${S2TOK_RUN[@]}" -v "$OUT/checks:$OUT/checks" \
      "$S2TOK_IMAGE" python -B "$STEP" check-partial "$DATA/stump" "$OUT/checks" "$WEIGHTS_DIR"
    grep -q CHECKS_OK "$OUT/checks/partial/container.log" || { echo "check-partial did not pass"; exit 3; }
    for scene in "${SCENES[@]}"; do
      run=$OUT/$ARM/${scene}_r1
      RECON_IMAGE=$S2TOK_IMAGE recon_measure "$run" "${S2TOK_RUN[@]}" -v "$run:$run" "$S2TOK_IMAGE" \
        python -B "$STEP" run "$ARM" "$DATA/$scene" "$run" "$WEIGHTS_DIR"
    done
    wait_free
    docker run --rm --gpus all "${OFFLINE[@]}" -v "$OUT:$OUT" -e PYTHONPATH="$RECO" -v "$RECO:$RECO:ro" \
      -w "$RECO" "$RECO_IMAGE" python -B "$STEP" metrics "$OUT" "$DATA" > "$OUT/score.log" 2>&1 \
      || { echo "scoring failed: read $OUT/score.log"; exit 1; }
    report
    echo "G66 done" ;;
  *) echo "usage: $0 [metrics]"; exit 1 ;;
esac
