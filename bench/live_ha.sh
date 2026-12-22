#!/usr/bin/env bash
# SplatServe with failover (G45, issue #42): bench/live_ha.py holds the public port and runs the live server behind
# it, with a warm standby by default. Same URLs as bench/live.sh; only the start command changes.
#   bash bench/live_ha.sh [--mode standby|cold] [--port 8765] [--fault-at S] [--log events.jsonl] -- <live_server args>
# Environment as live.sh: STREAMSPLAT_IMAGE; DOCKER_GPUS ("--gpus all", or "--device nvidia.com/gpu=all" on meow4).
set -eu
cd "$(dirname "$0")/.."
mkdir -p outputs/live
exec python3 bench/live_ha.py "$@"
