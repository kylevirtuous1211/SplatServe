#!/usr/bin/env bash
# G60 (LOG.md). In G55, 1000 scene tokens chosen at random per step beat the admission head's attention by 0.38 dB.
# Is it because random spreads the refreshes over the whole memory? A round-robin selector spreads them evenly and
# deterministically (a cursor walks the memory, so at a full memory every token is refreshed every 4 steps): a
# scheduling policy, fair share against attention's priority. Exploratory lane; registered in plan mode on 2026-12-20.
#
# Protocol: G55's unchanged (bench/wholescene_step0.py: the 7 Mip-NeRF 360 scenes at 252x252, every 8th photo held out
# and the rest fed in order, Final PSNR at the held-out cameras with one fitted scale, scored with gsplat in the
# ReCoSplat image; S2Tok in bf16, memory cap 4000, one run per scene). One arm, P-1000-rr: k = 1000, the tokens admitted
# at a step active at the next, the rest from the cursor on. Not rerun, as comparisons: G43's S-bf16 and G55's
# P-1000-random (the mean of its two seeds) and P-1000-attn.
# Pre-registered, fixed before any run:
#   H1: rr's paired median difference against random lies within +-0.10 dB, and rr passes G55's gate thresholds against
#      S-bf16 (median delta >= -0.3 dB, worst >= -1.0 dB). Prediction: holds.
#      Refuted if rr trails random by more than 0.10 dB (paired median) with random ahead in at least 5 of 7 scenes;
#      then even refreshing is not why random won.
#   Reported, not criteria: rr against attn (paired); the tokens each scene's memory reached under rr, random and S-bf16
#      (G55 saw random admit 16-52% more); time per step.
#   Changes neither G56's selector nor G57's arms.
# Bug checks (exit 3) before the runs: check-partial on stump (bench/wholescene_step0.py, every selector rr included:
# frozen rows unchanged, at most k active, the score covering every token, a PartialStep rebuilt from dump() equal to
# one kept).
#
# Usage: bash experiments/partial-update/run_G60_s2tok-partial-rr.sh            (resumable; the GPU must be free)
#        bash experiments/partial-update/run_G60_s2tok-partial-rr.sh metrics    (re-derive outputs/partial-update/G60/summary.json)
set -u
cd "$(dirname "$0")/../.."
ROOT=$PWD
PY=python3
OUT=$(realpath -m "${G60_OUT:-outputs/partial-update/G60}")
G43=$(realpath -m "${G43_OUT:-outputs/stateful-recon/G43}")
G55=$(realpath -m "${G55_OUT:-outputs/partial-update/G55}")
DATA=$(realpath -m "${MIPNERF360:-$HOME/datasets/mipnerf360/360_v2}")
SCENES=(bicycle bonsai counter garden kitchen room stump)
ARM=P-1000-rr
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
  "$PY" - "$OUT" "$G43" "$G55" <<'PYEOF'
import json, statistics, sys
from pathlib import Path
out, g43, g55 = (Path(p) for p in sys.argv[1:4])
control = json.loads((g43 / "metrics.json").read_text())["arms"]["S-bf16"]["Q_by_scene"]
arms = json.loads((g55 / "summary.json").read_text())["arms"]
runs = json.loads((out / "metrics.json").read_text())["runs"]
scenes = sorted(control)
rr = {s: runs[f"P-1000-rr/{s}"]["final"] for s in scenes if f"P-1000-rr/{s}" in runs}
random = {s: (arms["P-1000-random-s0"]["Q_by_scene"][s] + arms["P-1000-random-s1"]["Q_by_scene"][s]) / 2 for s in scenes}
attn = arms["P-1000-attn"]["Q_by_scene"]
steps = {s: [json.loads(l) for l in (out / f"P-1000-rr/{s}_r1/steps.jsonl").read_text().splitlines()] for s in rr}
delta = {s: rr[s] - control[s] for s in rr}
r = {"delta_by_scene": delta, "complete": len(rr) == len(scenes),
     "median_delta": statistics.median(delta.values()) if delta else None, "worst_delta": min(delta.values()) if delta else None,
     "tokens_by_scene": {s: {"rr": steps[s][-1]["tokens"], "random_s0": arms["P-1000-random-s0"]["tokens_by_scene"][s],
                             "random_s1": arms["P-1000-random-s1"]["tokens_by_scene"][s],
                             "S-bf16": arms["S-bf16-freeze"]["tokens_by_scene"][s]} for s in rr},
     "t_ms_median": statistics.median(x["t_ms"] for s in rr for x in steps[s]) if rr else None}
if r["complete"]:
    for name, other in (("random", random), ("attn", attn)):
        d = {s: rr[s] - other[s] for s in scenes}
        r[f"rr_minus_{name}"] = {"by_scene": d, "median": statistics.median(d.values()), "rr_ahead": sum(v > 0 for v in d.values())}
    p = r["rr_minus_random"]
    r["gate_ok"] = r["median_delta"] >= -0.3 and r["worst_delta"] >= -1.0
    r["H1"] = abs(p["median"]) <= 0.10 and r["gate_ok"]
    r["H1_refuted"] = p["median"] < -0.10 and len(scenes) - p["rr_ahead"] >= 5
    print(f"H1 {r['H1']} | refuted {r['H1_refuted']} | rr - random median {p['median']:+.2f} dB (rr ahead {p['rr_ahead']}/7) "
          f"| rr - attn {r['rr_minus_attn']['median']:+.2f} dB | gate {r['gate_ok']}")
print(f"rr: median {r['median_delta']}, worst {r['worst_delta']};", {s: f"{v:+.2f}" for s, v in delta.items()})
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
    echo "G60 done" ;;
  *) echo "usage: $0 [metrics]"; exit 1 ;;
esac
