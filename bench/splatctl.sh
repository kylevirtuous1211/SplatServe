#!/usr/bin/env bash
# bench/splatctl.py in the StreamSplat image (it has the websockets package), on the host network.
#   bash bench/splatctl.sh list        bash bench/splatctl.sh pause 3        bash bench/splatctl.sh profile 3 L
set -eu
cd "$(dirname "$0")/.."
exec docker run --rm --network host --user "$(id -u):$(id -g)" -e SPLATCTL_TOKEN --entrypoint python -v "$PWD/bench:/bench:ro" \
  "${STREAMSPLAT_IMAGE:-streamsplat:5d686e9}" /bench/splatctl.py "$@"
