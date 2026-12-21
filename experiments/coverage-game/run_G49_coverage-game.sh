#!/usr/bin/env bash
# G49 (LOG.md). Can S2Tok's own Gaussians give each keyframe's camera centre, well enough for a coverage game, and
# what does the game cost the live server?
# S2Tok outputs no pose and the phone sends none. bench/coverage.py decodes all 576 patches of a keyframe once more
# from the encoding step() already computed (the scene step() returns is untouched), takes each patch's 3D point (the
# opacity-weighted geometric median of its Gaussians) and solves the camera centre by a DLT. The game's settings:
# cells of 1/10 of the first photo's median depth; observed = cells holding a drawn Gaussian of opacity
# >= 0.3; a cell seen by the keyframe's patch points is covered once its direction to the camera differs by >= 30
# degrees from its first; a new viewpoint once the camera moved >= 2 cells from the last one; it fires when covered /
# observed >= 0.8 and each of the last 3 viewpoints added < 2% of the observed cells. Only users who opt in at join
# (game=1) pay for it.
#
# pose (step 0, before any server or page code): Mip-NeRF 360 stump (125 photos) and bonsai (292), every photo in
#   name order through S2Tok as the live server sends it (probes/live_client.py's 16:9 crop, the engine's 448x252,
#   bf16), offline in the s2tok-live image on this machine's RTX 6000 Ada with nothing else on the GPU.
#   Metric: the camera centres, aligned to COLMAP's (poses_bounds.npy) by one similarity per scene, and the angle
#   between the direction from the scene's centre (the last update's median Gaussian, mapped the same way) to the
#   camera and COLMAP's; median and 90th percentile per scene.
#   Null: every camera at the first photo's (COLMAP's first centre), the same angle.
#   Bug check: the first photo's centre lies within 10% of its median depth of the origin (S2Tok's world frame is the
#   first camera's); otherwise the code is wrong and no number is read.
#   Cost: the extra decode and the DLT per keyframe, p50 over stump's keyframes at a full memory (4000 tokens).
# replay and capacity (after the server and page code; added to this runner then, with these hypotheses unchanged):
#   replay: stump through the real user page in a headless Chromium (game=1), the meter at every shown update and
#   the update at which the wave is shown, with a screenshot. capacity: G48's protocol (stump, 180 s, admission off)
#   with every user playing, N = 5 and 6, 2 repeats each.
#
# Pre-registered hypotheses, fixed before any run:
#   H1 the camera direction error is at most 10 degrees at the median and 20 at the 90th percentile, on both scenes.
#      Refuted otherwise: the game is not built, and the numbers go to the user, who chooses a pose-free variant or
#      none.
#   H2 the extra decode and the DLT cost at most 30 ms per update at a full memory (stump). (At 5 users the loop is
#      84% busy (G48): about 160 ms a second left, 32 ms per user.)
#   H3 with all 5 users playing, both repeats meet G34's SLO; refuted: with the game the demo's limit is 4 phones.
#   H4 the stump replay fires the wave before its photos run out (settings above; settings changed after seeing the
#      replay are reported as such).
#
# Usage: bash experiments/coverage-game/run_G49_coverage-game.sh pose      (resumable per scene)
#        bash experiments/coverage-game/run_G49_coverage-game.sh metrics   (re-derive outputs/coverage-game/G49/metrics.json)
set -u
cd "$(dirname "$0")/../.."
PY=python3
OUT=${G49_OUT:-outputs/coverage-game/G49}
DATA=$(realpath -m "${MIPNERF360:-$HOME/datasets/mipnerf360/360_v2}")
IMAGE=${S2TOK_LIVE_IMAGE:-s2tok-live:96e8f58}
SRC=$(readlink -m third_party/S2Tok)
WEIGHTS=$(readlink -m third_party/weights/s2tok/s2tok_252.pt)
source bench/live_lib.sh
in_image() {  # in_image [docker args] <image> <command...>: the repository, outputs, S2Tok and the data mounted
  docker run --rm --network none --user "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONPATH="$SRC" -v "$PWD:$PWD:ro" \
    -v "$PWD/outputs:$PWD/outputs" -v "$SRC:$SRC:ro" -v "$WEIGHTS:$WEIGHTS:ro" -v "$DATA:$DATA:ro" -w "$PWD" "$@"
}
metrics() { in_image "$IMAGE" python -B experiments/coverage-game/g49.py metrics "$OUT"; }

case "${1:-}" in
  pose)
    mkdir -p "$OUT/pose"
    wait_free
    "$PY" - "$OUT/pose" <<'EOF'
import json, socket, subprocess, sys, time
git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True).stdout.strip()
json.dump({"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
           "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "host": socket.gethostname(),
           "gpu": subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,clocks.max.sm", "--format=csv,noheader"],
                                 capture_output=True, text=True).stdout.strip()}, open(f"{sys.argv[1]}/meta.json", "w"), indent=1)
EOF
    sampler "$OUT/pose" & SPID=$!
    trap 'kill $SPID 2>/dev/null' EXIT
    for scene in stump bonsai; do
      [ -f "$OUT/pose/$scene/pose.json" ] && continue
      in_image --gpus all "$IMAGE" python -B experiments/coverage-game/g49.py pose "$DATA/$scene/images_4" \
        "$OUT/pose/$scene" "$WEIGHTS" || exit 1
    done
    kill "$SPID"
    metrics ;;
  metrics) metrics ;;
  *) echo "usage: $0 pose|metrics"; exit 2 ;;
esac
