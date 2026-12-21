#!/usr/bin/env bash
# G33 (LOG.md), issue #8 items 1 and 3. G28 found that applying one update in the browser takes 9-10 ms, 8-9 of it
# JavaScript evaluating 73,728 Gaussians on the CPU, and the picture changes once per update. Does evaluating on the
# GPU (the raw SSU1 payload copied as is, a compute pass writes the renderer's buffers) remove that CPU time, and can
# the GPU afford evaluating every frame, so the motion between two keyframes plays out (replay)? Exploratory lane.
#
# Setup: viewer/ against viewer/ssu/fake-server.mjs as in G28 (G20's q8 recordings, fake 65 ms service), one desktop
# (RTX 3060, Chrome on Windows 11). Every arm runs with gpu_timing=1 (timestamp-query: per-frame GPU time of the
# renderer's cull, preprocess, sort and render passes, plus the evaluation pass when it runs in the frame).
# Arms, in this order, then all again (2 runs each, 60 s after a 5 s warm-up, one page at a time, in front):
#   A-cpu     user.html, test pattern, CPU evaluation (G28's path)                   --capacity 1
#   A-gpu     user.html, GPU evaluation once per update (ssu_gpu=1)                    --capacity 1
#   A-replay  user.html, GPU evaluation every frame at t = (now - arrival) / 1 s, clamped to 1 (ssu_interp=replay)
#   B-cpu     monitor.html, four views, CPU evaluation                                 --sim-users 4
#   B-gpu     monitor.html, four views, GPU evaluation                                 --sim-users 4
# "CPU time of an update": CPU path, parse + evaluate + queue the copy; GPU path, read the header + queue the payload
# copy and the evaluation. Replay shows the newer keyframe one period later by design: its end to end is reported,
# not judged. Validity as amended in G28: a hidden page throws its window away; a view needs >= 90% of the display's
# frames and of the updates; and an arm A run needs >= 90% of its results shown in its server's log (its end to end).
#
# Bug checks (exit 3): tsc; viewer/ssu/check-fake-server.mjs; viewer/ssu/check-ssu.ts; viewer/ssu/check-bench.ts (the
# run list of bench.html); and in every GPU view the first
# update evaluated on the GPU against evaluateAt on the CPU, error normalised by each output component's largest
# magnitude, must be <= 1e-5 (g33-metrics.mjs).
#
# Known when this header was written (none are results): G28 (CPU path: apply 9.1-10.3 ms p50, 8-9 ms of it CPU;
# 60 fps with 1 or 4 views; browser part 47-53 ms p50). On this machine during development the GPU evaluation of one
# G20 update agreed with the CPU one to 2.5e-7, and the two paths drew the same picture (0.9% of channels differ, by at
# most 14 of 255, from rounding). No GPU timing has been measured. Approved in plan mode on 2026-12-08 (plan
# moonlit-foraging-glacier, G33 section).
#
# Amendment, approved in plan mode on 2026-12-09 (predictions, arms, order and validity unchanged): nobody has to open
# the pages. The first attempt waited 2 h for a person and measured nothing (removed). The runner now starts a new
# Chrome window (its own temporary profile, maximised, no remote debugging) on viewer/bench.html, which loads the ten
# pages one after another and moves on when each page's report is saved; the runner closes that window at the end.
# That Chrome runs with --disable-backgrounding-occluded-windows --disable-renderer-backgrounding
# --disable-background-timer-throttling, so a covered window keeps drawing; this changes only whether Chrome pauses a
# window nobody sees, and all ten runs share it. G28 ran with default flags and a person opening the pages. A minimised
# window or a locked screen still hides the page, which throws the window away. --manual prints the URLs instead.
#
# Before the registered runs, the automatic path was smoke-tested on 2026-12-09 with 5 s windows (G33_SECONDS=5,
# outputs in a scratch folder): Chrome started, bench.html ran all ten pages, every report arrived, Chrome closed.
# Its numbers were seen but are not results, and the predictions below were not changed after seeing them.
#
# Predictions (each must hold in every valid run):
#   P1 A-gpu and B-gpu: CPU time of an update p50 <= 1 ms in every view.
#   P2 A-replay: the evaluation pass's GPU time p50 <= 0.3 ms.
#   P3 the browser part of end to end (e2e - server latency) p50, both runs pooled: A-cpu's minus A-gpu's is 3-10 ms.
#   P4 every arm: frame interval p99 <= 2x the display's refresh interval in every view.
#   P5 A-replay: GPU time per frame (evaluation + cull + preprocess + sort + render) p99 <= 8 ms.
#
# Usage: bash experiments/viewer/run_G33_gpu-eval.sh           (checks, then the ten runs in a Chrome window it opens; ~15 min,
#                                                              keep the machine awake and the screen unlocked)
#        bash experiments/viewer/run_G33_gpu-eval.sh --manual  (same, but prints the URLs for a person to open)
#        bash experiments/viewer/run_G33_gpu-eval.sh metrics   (re-derive outputs/viewer/G33/metrics.json)
# Needs what G28 needs. Remove outputs/viewer/G33 to measure again.
set -u
cd "$(dirname "$0")/../.."
OUT=${G33_OUT:-outputs/viewer/G33}
DEV_PORT=${G33_DEV_PORT:-5180}
WS_PORT=${G33_WS_PORT:-8780}
SECONDS_PER_RUN=${G33_SECONDS:-60}   # 60 for the registered runs; shorter only for smoke tests
MODE=auto; [ "${1:-}" = --manual ] && MODE=manual
CHROME_FLAGS=(--disable-backgrounding-occluded-windows --disable-renderer-backgrounding --disable-background-timer-throttling)
REPEATS=2
WAIT=${G33_WAIT:-7200}   # s to wait for each run's report: a person opens the pages

metrics() { node viewer/ssu/g33-metrics.mjs "$OUT"; }
if [ "${1:-}" = metrics ]; then metrics; exit $?; fi

if [ -e "$OUT/metrics" ]; then echo "$OUT already holds runs; remove it to measure again, or run: $0 metrics"; exit 1; fi
mkdir -p "$OUT/check"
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
  npx esbuild ssu/check-bench.ts --bundle --platform=node --format=esm --outfile="$OUT/check/check-bench.mjs" --log-level=warning || exit 1
  node "$OUT/check/check-bench.mjs" > "$OUT/check/check-bench.txt" || exit 1
) || { echo "bug check failed: see $OUT/check"; exit 3; }
echo "bug checks passed ($(grep -c '^ok' "$OUT/check/fake-server.txt") protocol, $(grep -c '^ok' "$OUT/check/check-ssu.txt") conversion, $(grep -c '^ok' "$OUT/check/check-bench.txt") bench list)"

# ---- provenance ----
refresh=$(powershell.exe -NoProfile -Command \
  "Get-CimInstance Win32_VideoController | Where-Object { \$_.CurrentRefreshRate -gt 0 } | ForEach-Object { \$_.CurrentRefreshRate }" 2>/dev/null | tr -d '\r' | sort -un | paste -sd, -)
node -e '
const [date, commit, dirty, gpu, refresh, node] = process.argv.slice(1);
console.log(JSON.stringify({ date, commit, dirty: dirty !== "", gpu, refreshHz: refresh ? refresh.split(",").map(Number) : [], node,
  arms: ["A-cpu", "A-gpu", "A-replay", "B-cpu", "B-gpu"], secondsPerRun: '"$SECONDS_PER_RUN"', warmup: 5, repeats: '"$REPEATS"',
  launch: "'"$MODE"'", chromeFlags: "'"${CHROME_FLAGS[*]}"'".split(" ") }, null, 2));' \
  "$(date -Is)" "$(git rev-parse --short HEAD)" "$(git status --porcelain -- viewer experiments/viewer)" \
  "$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null | head -1)" "$refresh" "$(node --version)" > "$OUT/meta.json"

# ---- servers ----
(cd viewer && exec node node_modules/vite/bin/vite.js --port "$DEV_PORT" --strictPort --logLevel warn) > "$OUT/vite.log" 2>&1 &
VITE=$!
FAKE=
close_chrome() {  # the Chrome this runner started (its profile name), nothing else
  [ "$MODE" = auto ] && powershell.exe -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='chrome.exe'\" | Where-Object { \$_.CommandLine -like '*g33-bench-profile*' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force -ErrorAction SilentlyContinue }" > /dev/null 2>&1
}
trap 'kill $VITE $FAKE 2>/dev/null; close_chrome' EXIT
URL="http://localhost:$DEV_PORT"
WS="ws://localhost:$WS_PORT"
USER_PAGE="user.html?server=$WS&source=pattern&measure=$SECONDS_PER_RUN&gpu_timing=1"
MONITOR_PAGE="monitor.html?server=$WS&measure=$SECONDS_PER_RUN&expect=4&gpu_timing=1"
declare -A QUERY=(
  [A-cpu]="$USER_PAGE"
  [A-gpu]="$USER_PAGE&ssu_gpu=1"
  [A-replay]="$USER_PAGE&ssu_gpu=1&ssu_interp=replay"
  [B-cpu]="$MONITOR_PAGE"
  [B-gpu]="$MONITOR_PAGE&ssu_gpu=1"
)

PAGES=()
for run in $(seq 1 $REPEATS); do
  for arm in A-cpu A-gpu A-replay B-cpu B-gpu; do PAGES+=("${QUERY[$arm]}&arm=$arm&run=$run"); done
done
echo
if [ "$MODE" = manual ]; then
  echo "open each URL in Chrome, one at a time, in front, in this order; open the next when the page says 完成:"
  for p in "${PAGES[@]}"; do echo "  $URL/$p"; done
else
  LIST=$(node -e 'console.log(Buffer.from(JSON.stringify(process.argv.slice(1)), "utf8").toString("base64url"))' "${PAGES[@]}")
  BENCH="$URL/bench.html?list=$LIST"
  until curl -s -o /dev/null "$URL/bench.html"; do sleep 1; done
  powershell.exe -NoProfile -Command "Start-Process -FilePath 'C:\Program Files\Google\Chrome\Application\chrome.exe' -ArgumentList @('--user-data-dir=' + \$env:TEMP + '\g33-bench-profile', '--new-window', '--start-maximized', '--no-first-run', '--no-default-browser-check', $(printf "'%s', " "${CHROME_FLAGS[@]}")'$BENCH')" \
    || { echo "could not start Chrome; run again with --manual"; exit 1; }
  echo "started Chrome on bench.html: ${#PAGES[@]} runs of $SECONDS_PER_RUN s, about $(( ${#PAGES[@]} * (SECONDS_PER_RUN + 15) / 60 )) min; keep the machine awake and the screen unlocked"
fi

group() {  # group <name> <run> <fake-server args> -- <arms...>: one server for these arms' runs
  local name=$1 run=$2; shift 2
  local args=() arms=()
  while [ "$1" != -- ]; do args+=("$1"); shift; done; shift; arms=("$@")
  (cd viewer && exec node ssu/fake-server.mjs --port "$WS_PORT" --log "$OUT/events-$name$run.jsonl" --metrics-dir "$OUT/metrics" "${args[@]}") \
    > "$OUT/server-$name$run.log" 2>&1 &
  FAKE=$!
  for arm in "${arms[@]}"; do
    local waited=0
    until [ -s "$OUT/metrics/$arm-run$run.json" ]; do
      sleep 2; waited=$((waited + 2))
      [ $waited -ge "$WAIT" ] && { echo "$arm run $run: no report after $WAIT s"; exit 1; }
    done
    echo "  $arm run $run: received"
  done
  kill $FAKE; wait $FAKE 2>/dev/null; FAKE=
}

for run in $(seq 1 $REPEATS); do
  group A "$run" --capacity 1 -- A-cpu A-gpu A-replay
  group B "$run" --capacity 4 --sim-users 4 -- B-cpu B-gpu
done
close_chrome
echo
metrics
