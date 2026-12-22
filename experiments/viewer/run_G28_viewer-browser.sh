#!/usr/bin/env bash
# G28 (LOG.md), issue #3. On one desktop (RTX 3060, Chrome on Windows 11), how long does the browser viewer take to
# apply one StreamSplat update, how smooth are its frames, and how long from a keyframe's release to the user seeing
# its result? And what changes when one page draws four users instead of one? Exploratory lane.
#
# Setup: viewer/ (WebSplatter @ 16bb06e plus src/ssu/) against viewer/ssu/fake-server.mjs, which speaks #20's
# protocol and answers each keyframe with one of G20's q8 recordings after a made-up service time (65 ms +- 10%).
# No GPU server is involved: the GPU here is the desktop's, used by Chrome's WebGPU only.
# Arms, each 2 runs of 60 s after a 5 s warm-up, run one after another (one page open at a time, in front):
#   A  one user:   user.html with the test pattern (no camera on this machine) against --capacity 1
#   B  four views: monitor.html drawing four users' forwarded results against --sim-users 4 (the server simulates the
#                  users; the page draws all four in one browser, one iframe and one GPUDevice each)
# Measured in the page (viewer/src/ssu/ssu-apply.ts, measure.ts): apply time per update (parse + evaluate + writeBuffer
# until onSubmittedWorkDone), the interval between animation frames, and for arm A the time from the capture request
# to the result's first drawn frame. From the server's log (--log): update.latency (release -> server end) and
# shown.e2e (release -> the browser's shown); browser part = e2e - latency for the same keyframe.
# The browser only reaches "the GPU finished a frame drawn with it" through requestAnimationFrame twice and
# onSubmittedWorkDone (ssu-apply.ts afterNextDrawnFrame), so shown is late by up to about two frames.
#
# Bug checks (exit 3): tsc; viewer/ssu/check-fake-server.mjs (13 protocol checks, incl. --log and POST /metrics);
# viewer/ssu/check-ssu.ts on fake fp32 and q8 updates (10 conversion checks).
#
# Known when this header was written (none are results): in Chrome on this machine, replaying recordings applied an
# update in 8-17 ms (gpu done, single view) and 10-39 ms p50 with four iframes while they were still loading; the
# protocol check's scripted Node users (no drawing) saw e2e 74-123 ms with the fake service time. Frame times have
# not been measured. Approved in plan mode on 2026-12-08 (plan moonlit-foraging-glacier).
#
# Amendment, approved in the conversation on 2026-12-08 (the plan-approval dialog failed; same plan file): the first
# attempt (outputs/viewer/G28-attempt1-occluded) measured Chrome's power saving, not the viewer: the window was covered
# by another one, Chrome on Windows stops drawing such a window, and the views applied 0-25 updates and drew 1-1,402
# frames in 60 s. Now a page that turns hidden (tab switched, minimised, covered) during warm-up or measurement throws
# that window away and warms up again when visible (measure.ts guardVisibility); and a view counts only with >= 90% of
# the frames the slowest display shows and >= 90% of the updates sent (g28-metrics.mjs), else the run is invalid,
# left out of the predictions, and `metrics` exits 4. The predictions are unchanged.
#
# Predictions (each must hold in every valid run):
#   P1 apply time (to GPU done) p50 <= 20 ms in every view of both arms.
#   P2 arm A frame interval p50 within +-10% of a display's refresh interval, and p99 <= 2x that interval.
#   P3 arm B frame interval p99 <= 2x the refresh interval in every view.
#   P4 arm A end-to-end (shown.e2e) p95 <= 250 ms.
#   P5 arm A browser part (e2e - server latency, same keyframe) p50 <= 80 ms.
#
# Usage: bash experiments/viewer/run_G28_viewer-browser.sh           (checks, then the four runs; prints the URLs to open)
#        bash experiments/viewer/run_G28_viewer-browser.sh metrics   (re-derive outputs/viewer/G28/metrics.json)
# Needs Node.js 18+ in WSL or Linux, Chrome with WebGPU on the same machine, and G20's q8 recordings in
# outputs/streaming/G20/record/q8. Remove outputs/viewer/G28 to measure again.
set -u
cd "$(dirname "$0")/../.."
OUT=${G28_OUT:-outputs/viewer/G28}
DEV_PORT=${G28_DEV_PORT:-5180}
WS_PORT=${G28_WS_PORT:-8780}
SECONDS_PER_RUN=60
REPEATS=2
WAIT=${G28_WAIT:-7200}   # s to wait for each run's report: a person opens the pages

metrics() { node viewer/ssu/g28-metrics.mjs "$OUT"; }
if [ "${1:-}" = metrics ]; then metrics; exit $?; fi

if [ -e "$OUT/metrics" ]; then echo "$OUT already holds runs; remove it to measure again, or run: $0 metrics"; exit 1; fi
mkdir -p "$OUT/check" "$OUT/A" "$OUT/B"
OUT=$(realpath "$OUT")   # absolute: the checks and servers run from viewer/

# ---- bug checks ----
(
  cd viewer || exit 1
  [ -d node_modules ] || npm ci --silent || exit 1
  npx tsc --noEmit -p . || exit 1
  node ssu/check-fake-server.mjs > "$OUT/check/fake-server.txt" || exit 1
  node ssu/fake-ssu.mjs --out "$OUT/check/fp32" --updates 3 > /dev/null || exit 1
  node ssu/fake-ssu.mjs --out "$OUT/check/q8" --updates 3 --format q8 > /dev/null || exit 1
  npx esbuild ssu/check-ssu.ts --bundle --platform=node --format=esm --outfile="$OUT/check/check-ssu.mjs" --log-level=warning || exit 1
  node "$OUT/check/check-ssu.mjs" "$OUT/check/fp32" "$OUT/check/q8" > "$OUT/check/check-ssu.txt" || exit 1
) || { echo "bug check failed: see $OUT/check"; exit 3; }
echo "bug checks passed ($(grep -c '^ok' "$OUT/check/fake-server.txt") protocol, $(grep -c '^ok' "$OUT/check/check-ssu.txt") conversion)"

# ---- provenance ----
refresh=$(powershell.exe -NoProfile -Command \
  "Get-CimInstance Win32_VideoController | Where-Object { \$_.CurrentRefreshRate -gt 0 } | ForEach-Object { \$_.CurrentRefreshRate }" 2>/dev/null | tr -d '\r' | sort -un | paste -sd, -)
node -e '
const [date, commit, dirty, gpu, refresh, node] = process.argv.slice(1);
console.log(JSON.stringify({ date, commit, dirty: dirty !== "", gpu, refreshHz: refresh ? refresh.split(",").map(Number) : [], node,
  arms: { A: "user.html, test pattern, --capacity 1", B: "monitor.html, four previews, --sim-users 4" },
  secondsPerRun: '"$SECONDS_PER_RUN"', warmup: 5, repeats: '"$REPEATS"' }, null, 2));' \
  "$(date -Is)" "$(git rev-parse --short HEAD)" "$(git status --porcelain -- viewer experiments/viewer)" \
  "$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null | head -1)" "$refresh" "$(node --version)" > "$OUT/meta.json"

# ---- servers ----
(cd viewer && exec node node_modules/vite/bin/vite.js --port "$DEV_PORT" --strictPort --logLevel warn) > "$OUT/vite.log" 2>&1 &
VITE=$!
FAKE=
trap 'kill $VITE $FAKE 2>/dev/null' EXIT
URL="http://localhost:$DEV_PORT"
WS="ws://localhost:$WS_PORT"

run_arm() {  # run_arm <arm> <page query> <fake-server args...>: start the arm's server, wait for its runs' reports
  local arm=$1 query=$2; shift 2
  (cd viewer && exec node ssu/fake-server.mjs --port "$WS_PORT" --log "$OUT/$arm/events.jsonl" --metrics-dir "$OUT/metrics" "$@") \
    > "$OUT/$arm/server.log" 2>&1 &
  FAKE=$!
  echo
  echo "arm $arm: open each URL in Chrome, one at a time, in front; open the next when the page says 完成:"
  for run in $(seq 1 $REPEATS); do echo "  $URL/$query&arm=$arm&run=$run"; done
  for run in $(seq 1 $REPEATS); do
    local waited=0
    until [ -s "$OUT/metrics/$arm-run$run.json" ]; do
      sleep 2; waited=$((waited + 2))
      [ $waited -ge "$WAIT" ] && { echo "arm $arm run $run: no report after $WAIT s"; exit 1; }
    done
    echo "  arm $arm run $run: received"
  done
  kill $FAKE; wait $FAKE 2>/dev/null; FAKE=
}

run_arm A "user.html?server=$WS&source=pattern&measure=$SECONDS_PER_RUN" --capacity 1
run_arm B "monitor.html?server=$WS&measure=$SECONDS_PER_RUN&expect=4" --capacity 4 --sim-users 4
echo
metrics
