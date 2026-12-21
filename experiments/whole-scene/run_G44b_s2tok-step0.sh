#!/usr/bin/env bash
# G44b (LOG.md), step 0 of the whole-scene integration: does one S2Tok user's whole scene reach a browser at one update
# per second, and does the browser draw it as an offline renderer does? Exploratory lane: its numbers are not the
# report's main table.
#
# Setup: the viewer built for this run into <out>/viewer (the installed vite, as viewer/dist is built), a fresh S2Tok
# live server (bench/live.sh --model s2tok --static <out>/viewer, 127.0.0.1:8791) and a headless
# Chromium on this machine's GPU (WebGPU over Vulkan) opening user.html, its camera a fake one playing the Mip-NeRF 360
# garden photos at one frame per second (g44b.py clip, as probes/live_client.py crops them), for 120 s. Then the
# viewer's eval mode draws the last update the page received at 7 cameras about the scene's centre (g44b.py cameras),
# gsplat draws the same update at the same cameras (g44b.py render, the recosplat image), and the two are compared.
# Metrics (g44b.py metrics): the server's update time (model and encoding) p50 and p95 and bytes per update, from its
# event log; the browser's apply time (parsing and GPU upload of an update, the viewer's applyMs) p50 and p95; and the
# PSNR of each eval view against gsplat's.
# Control: StreamSplat's q8 updates of 2.07 MB (G20) and about 50 ms of browser time (G28), quoted from those entries
# because StreamSplat is out of the demo.
#
# Pass criteria, fixed before any run (a failure is fixed before the multi-user steps are quoted):
#   server update p95 <= 300 ms; every update <= 4 MB; browser apply p95 <= 300 ms; PSNR >= 30 dB at every view.
#
# Usage: bash experiments/whole-scene/run_G44b_s2tok-step0.sh            (one session)
#        bash experiments/whole-scene/run_G44b_s2tok-step0.sh metrics    (re-derive outputs/whole-scene/G44b/metrics.json)
set -u
cd "$(dirname "$0")/../.."
PY=python3
OUT=${G44b_OUT:-outputs/whole-scene/G44b}
PORT=${G44b_PORT:-8791}
CDP=${G44b_CDP:-9341}
WEB=${G44b_WEB:-8792}
DURATION=${G44b_DURATION:-120}
DATA=$(realpath -m "${MIPNERF360:-$HOME/datasets/mipnerf360/360_v2}")
LIVE_IMAGE=${S2TOK_LIVE_IMAGE:-s2tok-live:96e8f58}
RENDER_IMAGE=${RECOSPLAT_IMAGE:-recosplat:2aed81e}
CHROME=${CHROME:-$(ls -d "$HOME"/.cache/ms-playwright/chromium-*/chrome-linux64/chrome 2>/dev/null | tail -1)}
source bench/live_lib.sh
in_image() {  # in_image <image> [docker args] -- <command...>: the repository and outputs mounted, the data read-only
  local image=$1; shift
  local extra=()
  while [ "$1" != -- ]; do extra+=("$1"); shift; done; shift
  docker run --rm --network none --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:$PWD:ro" -v "$PWD/outputs:$PWD/outputs" \
    -v "$DATA:$DATA:ro" -w "$PWD" "${extra[@]}" "$image" "$@"
}
metrics() { in_image "$RENDER_IMAGE" -- python -B experiments/whole-scene/g44b.py metrics "$OUT"; }
if [ "${1:-}" = metrics ]; then metrics; exit; fi

[ -x "$CHROME" ] || { echo "no Chromium at $CHROME"; exit 1; }
[ -e "$OUT" ] && { echo "$OUT exists; move it away to run again"; exit 1; }
mkdir -p "$OUT"
CLIP=$OUT/garden-512x288-1fps.y4m
in_image "$LIVE_IMAGE" -- python -B experiments/whole-scene/g44b.py clip "$DATA/garden/images_4" "$CLIP" || exit 1
(cd viewer && ./node_modules/.bin/vite build --outDir "$PWD/../$OUT/viewer" --emptyOutDir) > "$OUT/viewer-build.log" 2>&1 \
  || { echo "the viewer did not build: $OUT/viewer-build.log"; exit 1; }
"$PY" - "$OUT" <<'EOF'
import json, socket, subprocess, sys, time
git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True).stdout.strip()
json.dump({"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
           "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "host": socket.gethostname(),
           "users": 1, "margin": 0.89,
           "gpu": subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,clocks.max.sm", "--format=csv,noheader"],
                                 capture_output=True, text=True).stdout.strip()}, open(f"{sys.argv[1]}/meta.json", "w"), indent=1)
EOF

wait_free
NAME=g44b-$$
MODEL=s2tok PORT=$PORT NAME=$NAME bash bench/live.sh --static "$OUT/viewer" --log "$PWD/$OUT/events.jsonl" > "$OUT/server.log" 2>&1 &
for _ in $(seq 1 150); do grep -q "SplatServe on" "$OUT/server.log" && break; sleep 2; done
grep -q "SplatServe on" "$OUT/server.log" || { docker stop "$NAME" > /dev/null 2>&1; echo "the server did not start"; exit 1; }
PROFILE=$(mktemp -d)
env -u DISPLAY "$CHROME" --headless=new --no-sandbox --remote-debugging-port="$CDP" --user-data-dir="$PROFILE" \
  --enable-unsafe-webgpu --enable-features=Vulkan --use-angle=vulkan --disable-vulkan-surface --ignore-gpu-blocklist \
  --use-fake-device-for-media-stream --use-fake-ui-for-media-stream --use-file-for-fake-video-capture="$PWD/$CLIP" \
  --no-first-run --window-size=1440,900 about:blank > "$OUT/chrome.log" 2>&1 &
CHROME_PID=$!
WEB_PID=
cleanup() { kill "$CHROME_PID" ${WEB_PID:+"$WEB_PID"} ${SPID:+"$SPID"} 2>/dev/null; docker stop "$NAME" > /dev/null 2>&1; rm -rf "$PROFILE"; }
trap cleanup EXIT
for _ in $(seq 1 30); do curl -s "http://127.0.0.1:$CDP/json/version" > /dev/null && break; sleep 1; done
sampler "$OUT" & SPID=$!
node experiments/whole-scene/g44b_browser.mjs live "$CDP" "http://127.0.0.1:$PORT/user.html?server=ws://127.0.0.1:$PORT&connect=1" \
  "$DURATION" "$OUT" || { echo "the live session failed"; exit 1; }
kill "$SPID"; SPID=
{ docker top "$NAME" -eo pid | tail -n +2; pgrep -f -- "$PROFILE"; } > "$OUT/pids.txt"
docker stop "$NAME" > /dev/null 2>&1
grep -q Traceback "$OUT/server.log" && { echo "traceback in the server log: a bug"; exit 3; }
"$PY" bench/live_metrics.py contamination "$OUT" "$OUT/pids.txt"; echo "contamination: $(cat "$OUT/contamination.txt")"

in_image "$RENDER_IMAGE" -- python -B experiments/whole-scene/g44b.py cameras "$OUT/last.ssu" "$OUT/cameras.json" || exit 1
"$PY" -m http.server "$WEB" --bind 127.0.0.1 > "$OUT/web.log" 2>&1 & WEB_PID=$!
sleep 1
node experiments/whole-scene/g44b_browser.mjs eval "$CDP" \
  "http://127.0.0.1:$WEB/$OUT/viewer/index.html?model_url=/$OUT/last.ssu&camera_url=/$OUT/cameras.json&eval=1" "$OUT/browser" \
  || { echo "the eval views failed"; exit 1; }
in_image "$RENDER_IMAGE" --gpus all -- python -B experiments/whole-scene/g44b.py render "$OUT/last.ssu" "$OUT/cameras.json" "$OUT/offline" || exit 1
metrics
echo "G44b done"
