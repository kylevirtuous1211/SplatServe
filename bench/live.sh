#!/usr/bin/env bash
# Starts the live SplatServe server (bench/live_server.py, issue #20) on this machine's GPU, listening on
# 127.0.0.1:${PORT} (host network, loopback only). Extra arguments go to live_server.py, e.g.
#   bash bench/live.sh --static viewer/dist --log outputs/live/events.jsonl
# --model (or MODEL=) picks the model, its image and its default port and container name:
#   streamsplat  StreamSplat image, port 8765, splatserve-live (the default)
#   streamvggt   recon image, port 8766, splatserve-live-streamvggt
#   cut3r        recon image, port 8767, splatserve-live-cut3r
#   s2tok        s2tok-live image (docker/s2tok-live), port 8768, splatserve-live-s2tok: the whole scene (G43)
# Demo: each laptop runs `ssh -N -L 8765:127.0.0.1:8765 <this machine>` (and 8766, 8767) and opens
# http://localhost:8765/ in Chrome (browsers allow the camera only on localhost or https). Stop with Ctrl-C (or
# `docker stop <name>`).
set -eu
cd "$(dirname "$0")/.."
REPO=$PWD
MODEL=${MODEL:-streamsplat}
ARGS=()
while [ $# -gt 0 ]; do
  case $1 in
    --model) MODEL=$2; shift 2 ;;
    --model=*) MODEL=${1#--model=}; shift ;;
    *) ARGS+=("$1"); shift ;;
  esac
done
STREAMSPLAT=$(readlink -f third_party/StreamSplat)
VIDEO=$(readlink -f third_party/data/kitti360/kitti360.mp4)
mkdir -p outputs/live
# SplatVisor's hibernation needs NVIDIA's cuda-checkpoint (github.com/NVIDIA/cuda-checkpoint, bin/x86_64_Linux):
# CUDA_CHECKPOINT=/path/to/cuda-checkpoint bash bench/live.sh --hibernate-after 20
EXTRA=()
if [ -n "${CUDA_CHECKPOINT:-}" ]; then EXTRA=(-v "$(readlink -f "$CUDA_CHECKPOINT"):/usr/local/bin/cuda-checkpoint:ro"); fi
case $MODEL in
  streamsplat)
    exec docker run --rm --init --name "${NAME:-splatserve-live}" --gpus all --network host --ipc=host \
      --user "$(id -u):$(id -g)" -e HOME=/tmp -e TORCH_HOME=/torch_home -e HF_HUB_OFFLINE=1 -e PYTHONUNBUFFERED=1 \
      -v "$REPO:$REPO:ro" -v "$REPO/outputs:$REPO/outputs" -v "$STREAMSPLAT:$STREAMSPLAT:ro" \
      -v "$HOME/.cache/torch:/torch_home:ro" -v "$VIDEO:$VIDEO:ro" "${EXTRA[@]}" -w "$REPO" \
      "${STREAMSPLAT_IMAGE:-streamsplat:5d686e9}" python -O bench/live_server.py --port "${PORT:-8765}" --video "$VIDEO" \
      "${ARGS[@]}" ;;
  streamvggt) SRC=$(readlink -m third_party/StreamVGGT/src) WEIGHTS=streamvggt/model.safetensors PORT=${PORT:-8766}
    IMAGE=${RECON_IMAGE:-recon:05682bc-edd6d8c} ;;
  cut3r) SRC=$(readlink -m third_party/TTT3R/src) WEIGHTS=cut3r/cut3r_512_dpt_4_64.state_dict.pt PORT=${PORT:-8767}
    IMAGE=${RECON_IMAGE:-recon:05682bc-edd6d8c} ;;
  s2tok) SRC=$(readlink -m third_party/S2Tok) WEIGHTS=s2tok/s2tok_252.pt PORT=${PORT:-8768}
    IMAGE=${S2TOK_LIVE_IMAGE:-s2tok-live:96e8f58} ;;
  *) echo "--model must be streamsplat, streamvggt, cut3r or s2tok, not $MODEL"; exit 2 ;;
esac
# One repository's src/ per container: StreamVGGT and TTT3R both ship top-level dust3r and croco packages.
# The monitor page comes from the StreamSplat server's port (monitor.html?server=ws://localhost:8766), so /control
# here admits that origin too.
WEIGHTS=$(readlink -m "third_party/weights/$WEIGHTS")
[ -d "$SRC" ] && [ -f "$WEIGHTS" ] || { echo "$SRC or $WEIGHTS is missing (./reproduce.sh setup, then build)"; exit 1; }
exec docker run --rm --init --name "${NAME:-splatserve-live-$MODEL}" --gpus all --network host --ipc=host \
  --user "$(id -u):$(id -g)" -e HOME=/tmp -e HF_HUB_OFFLINE=1 -e PYTHONUNBUFFERED=1 -e PYTHONPATH="$SRC" \
  -v "$REPO:$REPO:ro" -v "$REPO/outputs:$REPO/outputs" -v "$SRC:$SRC:ro" -v "$WEIGHTS:$WEIGHTS:ro" \
  -v "$VIDEO:$VIDEO:ro" "${EXTRA[@]}" -w "$REPO" "$IMAGE" \
  python -O bench/live_server.py --model "$MODEL" --weights "$WEIGHTS" --port "$PORT" --video "$VIDEO" \
  --snapshots "outputs/live/snapshots/$MODEL" --allow-origin http://localhost:8765 --allow-origin http://127.0.0.1:8765 \
  "${ARGS[@]}"
