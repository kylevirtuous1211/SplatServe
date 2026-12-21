#!/usr/bin/env bash
# G55 (LOG.md). The quality gate of S2Tok's partial update: when only k of the scene tokens go through the network each
# step and the rest keep their tokens and Gaussians (bench/s2tok_partial.py), how much held-out quality is lost, and
# does choosing the k by the admission head's attention beat choosing the newest k or k at random? Exploratory lane.
#
# Protocol: G43's and G52's harness unchanged (bench/wholescene_step0.py: the 7 Mip-NeRF 360 scenes at 252x252, every
# 8th photo held out and the rest fed in order, Final PSNR at the held-out cameras with one fitted scale, scored with
# gsplat in the ReCoSplat image); S2Tok in bf16, memory cap 4000, one run per scene and arm (the outputs are
# deterministic on this card: G52's stump rerun wrote G43's scene.ply byte for byte).
# Arms, 7 scenes each:
#   P-1000-attn       k = 1000, the previous step's admission attention summed over the frame's patches, top k;
#   P-1000-recent     k = 1000, the newest k tokens (the paired zero-cost control);
#   two arms with k = 1000 chosen at random, seeds 0 and 1 (the chance control);
#   two arms with k = 500, attention and newest, reported only;
#   S-bf16-freeze     once the memory is full the frame is not run (the server's --park, G58).
# The tokens admitted at a step are always active at the next. Control: G43's S-bf16 per scene, not rerun; S-bf16 on
# stump is rerun first and must score within 0.01 dB of G43's (a harness bug check).
# Bug checks (exit 3) before any run, in one process (check-partial): with k >= M the partial update equals model.step
# bit for bit at every step; with k < M and each selector the frozen rows keep their tokens, colours and Gaussians,
# the active rows change, at most k rows are active, the score covers every token, the memory stays within its cap.
# After the runs: S-bf16-freeze writes G43's S-bf16 scene.ply byte for byte on the 5 scenes that never fill the memory.
#
# Statistic: each scene's difference against G43's S-bf16 (delta), its median and its worst over the 7 scenes;
# selectors are compared by the per-scene paired difference (random as the mean of its two seeds).
# Pre-registered hypotheses, fixed before any run:
#   H1 (the gate): P-1000-attn's median delta >= -0.3 dB and its worst >= -1.0 dB. Prediction: median in [-0.3, +0.3].
#   H2 (the selection matters): P-1000-attn beats P-1000-recent and beats random, each by a paired median of at least
#      +0.1 dB with attn ahead in at least 5 of the 7 scenes. Without H2 the slides do not say the attention selection
#      helps.
#   G56's selector: of the k = 1000 selectors that pass H1's two thresholds, the one with the highest median delta; attn
#      if it is within 0.05 dB of the best (the live users walk back, where the newest k are the wrong ones, and this
#      offline protocol never walks back); none passes: G56 does not run.
#   Not used to choose: A, forgetting, time per step (reported; time against tonight's S-bf16 stump rerun).
#   Reported: k = 500's deltas, the freeze arm's deltas on bicycle and stump, how many tokens were ever active.
#
# Usage: bash experiments/partial-update/run_G55_s2tok-partial-quality.sh            (resumable; the GPU must be free)
#        bash experiments/partial-update/run_G55_s2tok-partial-quality.sh metrics    (re-derive outputs/partial-update/G55/metrics.json)
set -u
cd "$(dirname "$0")/../.."
ROOT=$PWD
PY=python3
OUT=$(realpath -m "${G55_OUT:-outputs/partial-update/G55}")
G43=$(realpath -m "${G43_OUT:-outputs/stateful-recon/G43}")
DATA=$(realpath -m "${MIPNERF360:-$HOME/datasets/mipnerf360/360_v2}")
SCENES=(bicycle bonsai counter garden kitchen room stump)
ARMS=(P-1000-attn P-1000-recent P-1000-random-s0 P-1000-random-s1 P-500-attn P-500-recent S-bf16-freeze)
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

quality_run() {  # quality_run <arm> <scene>
  local run=$OUT/$1/$2_r1
  RECON_IMAGE=$S2TOK_IMAGE recon_measure "$run" "${S2TOK_RUN[@]}" -v "$run:$run" "$S2TOK_IMAGE" \
    python -B "$STEP" run "$1" "$DATA/$2" "$run" "$WEIGHTS_DIR"
}

score() {
  docker run --rm --gpus all "${OFFLINE[@]}" -v "$OUT:$OUT" -e PYTHONPATH="$RECO" -v "$RECO:$RECO:ro" \
    -w "$RECO" "$RECO_IMAGE" python -B "$STEP" metrics "$OUT" "$DATA" > "$OUT/score.log" 2>&1 \
    || { echo "scoring failed: read $OUT/score.log"; exit 1; }
}

report() {
  "$PY" - "$OUT" "$G43" <<'EOF'
import hashlib, json, statistics, sys
from pathlib import Path
out, g43 = Path(sys.argv[1]), Path(sys.argv[2])
G43 = json.loads((g43 / "metrics.json").read_text())
control = G43["arms"]["S-bf16"]["Q_by_scene"]
runs = json.loads((out / "metrics.json").read_text())["runs"] if (out / "metrics.json").exists() else {}
scenes = sorted(control)
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
result = {"control_G43_S-bf16": control, "arms": {}}
repro = runs.get("S-bf16/stump", {}).get("final")
result["repro_stump"] = {"G55": repro, "G43": G43["runs"]["S-bf16/stump"]["final"]}
result["repro_ok"] = repro is not None and abs(repro - G43["runs"]["S-bf16/stump"]["final"]) <= 0.01
finals = lambda arm: {s: runs[f"{arm}/{s}"]["final"] for s in scenes if f"{arm}/{s}" in runs}
for arm in ("P-1000-attn", "P-1000-recent", "P-1000-random-s0", "P-1000-random-s1", "P-500-attn", "P-500-recent",
            "S-bf16-freeze"):
    q = finals(arm)
    delta = {s: q[s] - control[s] for s in q}
    meta = {s: json.loads((out / arm / f"{s}_r1/meta.json").read_text()) for s in q}
    steps = {s: [json.loads(l) for l in (out / arm / f"{s}_r1/steps.jsonl").read_text().splitlines()] for s in q}
    result["arms"][arm] = {"Q_by_scene": q, "delta_by_scene": delta, "complete": len(q) == len(scenes),
                           "median_delta": statistics.median(delta.values()) if delta else None,
                           "worst_delta": min(delta.values()) if delta else None,
                           "ever_active_by_scene": {s: meta[s].get("ever_active") for s in q},
                           "tokens_by_scene": {s: steps[s][-1]["tokens"] for s in q},
                           "t_ms_median": statistics.median(r["t_ms"] for s in q for r in steps[s]) if q else None}
random = {s: (result["arms"]["P-1000-random-s0"]["Q_by_scene"][s] + result["arms"]["P-1000-random-s1"]["Q_by_scene"][s]) / 2
          for s in scenes if s in result["arms"]["P-1000-random-s0"]["Q_by_scene"]
          and s in result["arms"]["P-1000-random-s1"]["Q_by_scene"]}
attn = result["arms"]["P-1000-attn"]
done = attn["complete"] and result["arms"]["P-1000-recent"]["complete"] and len(random) == len(scenes)
if done:
    result["H1"] = attn["median_delta"] >= -0.3 and attn["worst_delta"] >= -1.0
    paired = {}
    for name, other in (("recent", result["arms"]["P-1000-recent"]["Q_by_scene"]), ("random", random)):
        d = {s: attn["Q_by_scene"][s] - other[s] for s in scenes}
        paired[name] = {"by_scene": d, "median": statistics.median(d.values()), "attn_ahead": sum(v > 0 for v in d.values())}
    result["paired_attn_minus"] = paired
    result["H2"] = all(p["median"] >= 0.1 and p["attn_ahead"] >= 5 for p in paired.values())
    medians = {"attn": attn["median_delta"], "recent": result["arms"]["P-1000-recent"]["median_delta"],
               "random": statistics.median(random[s] - control[s] for s in scenes)}
    worsts = {"attn": attn["worst_delta"], "recent": result["arms"]["P-1000-recent"]["worst_delta"],
              "random": min(random[s] - control[s] for s in scenes)}
    passing = {k: v for k, v in medians.items() if v >= -0.3 and worsts[k] >= -1.0}
    best = max(passing, key=passing.get) if passing else None
    if best and "attn" in passing and passing[best] - passing["attn"] < 0.05:
        best = "attn"
    result["G56_selector"] = best
    print(f"H1 {result['H1']} | H2 {result['H2']} | G56 selector {best}")
    for name, p in paired.items():
        print(f"attn - {name}: median {p['median']:+.2f} dB, attn ahead in {p['attn_ahead']}/7")
freeze = result["arms"]["S-bf16-freeze"]
same = {}
for s in freeze["Q_by_scene"]:
    if freeze["tokens_by_scene"][s] < 4000:
        same[s] = sha(out / "S-bf16-freeze" / f"{s}_r1/scene.ply") == sha(g43 / "S-bf16" / f"{s}_r1/scene.ply")
result["freeze_unfilled_bitwise"] = same
print("repro stump:", result["repro_stump"], "ok", result["repro_ok"])
for arm, r in result["arms"].items():
    if r["delta_by_scene"]:
        print(f"{arm}: median {r['median_delta']:+.2f}, worst {r['worst_delta']:+.2f} dB;",
              {s: f"{v:+.2f}" for s, v in r["delta_by_scene"].items()}, f"t {r['t_ms_median']:.0f} ms")
print("freeze on the unfilled scenes, byte for byte:", same)
(out / "summary.json").write_text(json.dumps(result, indent=1))
if not result["repro_ok"] and repro is not None or not all(same.values()):
    sys.exit(3)
EOF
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
    quality_run S-bf16 stump
    for scene in "${SCENES[@]}"; do
      for arm in "${ARMS[@]}"; do quality_run "$arm" "$scene"; done
    done
    wait_free
    score
    report || { echo "G55: a bug check failed after the runs (repro or freeze): read $OUT/summary.json"; exit 3; }
    echo "G55 done" ;;
  *) echo "usage: $0 [metrics]"; exit 1 ;;
esac
