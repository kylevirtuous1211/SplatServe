#!/usr/bin/env bash
# Starts bench/batch_job.py, a best-effort GPU tenant, in the PID namespace of the live server's container (NAME,
# default splatserve-live), so that the server started with --preempt outputs/live/batch.pid can checkpoint it off the
# GPU while it has users and restore it when it hibernates. Stop with `docker stop splatserve-batch`.
set -eu
cd "$(dirname "$0")/.."
REPO=$PWD
STREAMSPLAT=$(readlink -f third_party/StreamSplat)
VIDEO=$(readlink -f third_party/data/kitti360/kitti360.mp4)
exec docker run --rm --init --name "${BATCH_NAME:-splatserve-batch}" --gpus all --pid "container:${NAME:-splatserve-live}" \
  --user "$(id -u):$(id -g)" -e HOME=/tmp -e TORCH_HOME=/torch_home -e HF_HUB_OFFLINE=1 -e PYTHONUNBUFFERED=1 -e OMP_NUM_THREADS=2 \
  -v "$REPO:$REPO:ro" -v "$REPO/outputs:$REPO/outputs" -v "$STREAMSPLAT:$STREAMSPLAT:ro" \
  -v "$HOME/.cache/torch:/torch_home:ro" -v "$VIDEO:$VIDEO:ro" -w "$REPO" \
  "${STREAMSPLAT_IMAGE:-streamsplat:5d686e9}" python -O bench/batch_job.py --video "$VIDEO" "$@"
