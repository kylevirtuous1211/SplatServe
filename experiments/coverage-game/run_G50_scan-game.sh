#!/usr/bin/env bash
# G50 (LOG.md). Does S2Tok's own memory fill work as a pose-free scan meter: does it rise with what the player shows
# and stay still when the player does, and when does the game fire?
# G49 refuted the camera-based game. The scan game's meter is the scene memory's fill, tokens / max_tokens, which
# every update's header carries: S2Tok's admission head appends only the patches its memory does not represent yet,
# and the memory never shrinks until Clear. The page (opt-in at join) fires the wave, once until Clear, at the first
# displayed update where the memory is full, or at least half full with the last 10 displayed updates adding under 2%
# of its tokens (g50.py fires, the page's scan-game.ts).
#
# replay: the rule on the seven single-user walks G45b recorded (Mip-NeRF 360 photos, one a second, 180 s), from the
#   tokens in their update events. The rule was chosen after seeing those walks' tokens at every 10th update, so this
#   is a consistency check, not a test.
# still: the first photo of stump and of bonsai sent 60 times through S2Tok offline, as the live server receives it
#   (the client's 16:9 crop, 448x252, bf16): a player standing still.
# unseen: the KITTI-360 clip the server ships for its warm-up (64 frames, driving forward), the same way; reported
#   with no hypothesis.
# browser (after the page code): a photo walk through the real user page in a headless Chromium with game=1; the
#   meter at each shown update, the update at which the wave is shown, the wave event in the server's log, and a
#   screenshot.
#
# Pre-registered hypotheses, fixed before any run:
#   H1 the rule fires within 180 s in all seven recorded walks.
#   H2 standing still, the memory grows by under 2% of the first photo's tokens over 60 photos, and the rule does not
#      fire. Refuted: the meter does not follow the player's movement, and the game stops for the user's decision.
#
# Usage: bash experiments/coverage-game/run_G50_scan-game.sh replay|still|unseen|metrics
set -u
cd "$(dirname "$0")/../.."
PY=python3
OUT=${G50_OUT:-outputs/coverage-game/G50}
DATA=$(realpath -m "${MIPNERF360:-$HOME/datasets/mipnerf360/360_v2}")
CLIP=$(readlink -f third_party/data/kitti360/kitti360.mp4)
IMAGE=${S2TOK_LIVE_IMAGE:-s2tok-live:96e8f58}
SRC=$(readlink -m third_party/S2Tok)
WEIGHTS=$(readlink -m third_party/weights/s2tok/s2tok_252.pt)
source bench/live_lib.sh
in_image() {  # in_image [docker args] <image> <command...>: the repository, outputs, S2Tok, the data and the clip mounted
  docker run --rm --network none --user "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONPATH="$SRC" -v "$PWD:$PWD:ro" \
    -v "$PWD/outputs:$PWD/outputs" -v "$SRC:$SRC:ro" -v "$WEIGHTS:$WEIGHTS:ro" -v "$DATA:$DATA:ro" \
    -v "$CLIP:$CLIP:ro" -w "$PWD" "$@"
}
gpu_walk() {  # gpu_walk <source> <out> [--repeat N]
  [ -f "$2/tokens.json" ] && return
  in_image --gpus all "$IMAGE" python -B experiments/coverage-game/g50.py walk "$1" "$2" "$WEIGHTS" "${@:3}"
}

mkdir -p "$OUT"
case "${1:-}" in
  replay) "$PY" -B experiments/coverage-game/g50.py replay outputs/capacity/G45b/step1 "$OUT" ;;
  still)
    wait_free
    for scene in stump bonsai; do gpu_walk "$DATA/$scene/images_4" "$OUT/still/$scene" --repeat 60 || exit 1; done ;;
  unseen)
    wait_free
    gpu_walk "$CLIP" "$OUT/unseen/kitti360" || exit 1 ;;
  metrics) "$PY" -B experiments/coverage-game/g50.py metrics "$OUT" ;;
  *) echo "usage: $0 replay|still|unseen|metrics"; exit 2 ;;
esac
