#!/usr/bin/env bash
# Starts the live SplatServe server (bench/live_server.py, issue #20) in the StreamSplat image on this machine's GPU,
# listening on 127.0.0.1:${PORT:-8765} (host network, loopback only). Extra arguments go to live_server.py, e.g.
#   bash bench/live.sh --static viewer/dist --log outputs/live/events.jsonl
# Demo: each laptop runs `ssh -N -L 8765:127.0.0.1:8765 <this machine>` and opens http://localhost:8765/ in Chrome
# (browsers allow the camera only on localhost or https). Stop with Ctrl-C (or `docker stop splatserve-live`).
set -eu
cd "$(dirname "$0")/.."
REPO=$PWD
STREAMSPLAT=$(readlink -f third_party/StreamSplat)
VIDEO=$(readlink -f third_party/data/kitti360/kitti360.mp4)
mkdir -p outputs/live
# SplatVisor's hibernation needs NVIDIA's cuda-checkpoint (github.com/NVIDIA/cuda-checkpoint, bin/x86_64_Linux):
# CUDA_CHECKPOINT=/path/to/cuda-checkpoint bash bench/live.sh --hibernate-after 20
EXTRA=()
if [ -n "${CUDA_CHECKPOINT:-}" ]; then EXTRA=(-v "$(readlink -f "$CUDA_CHECKPOINT"):/usr/local/bin/cuda-checkpoint:ro"); fi
exec docker run --rm --init --name "${NAME:-splatserve-live}" --gpus all --network host --ipc=host \
  --user "$(id -u):$(id -g)" -e HOME=/tmp -e TORCH_HOME=/torch_home -e HF_HUB_OFFLINE=1 -e PYTHONUNBUFFERED=1 \
  -v "$REPO:$REPO:ro" -v "$REPO/outputs:$REPO/outputs" -v "$STREAMSPLAT:$STREAMSPLAT:ro" \
  -v "$HOME/.cache/torch:/torch_home:ro" -v "$VIDEO:$VIDEO:ro" "${EXTRA[@]}" -w "$REPO" \
  "${STREAMSPLAT_IMAGE:-streamsplat:5d686e9}" python -O bench/live_server.py --port "${PORT:-8765}" --video "$VIDEO" "$@"
