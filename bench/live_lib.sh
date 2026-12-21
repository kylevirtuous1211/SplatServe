# Sourced by the S2Tok live-capacity runners (G45b, G46), after G34's runner: a fresh S2Tok server for every run
# (bench/live.sh --model s2tok, loopback, its defaults: round-robin, latest-wins, q8, 4000 scene tokens, period 1 s),
# N simulated users (probes/live_client.py) in the same image, and G34's contamination rule.
# The runner sets PY, OUT, PORT, DURATION, DATA (mounted read-only for the users) and IMAGE first; LIVE_MODEL picks
# the server's model (s2tok unless set; G61 runs streamsplat too); SERVER_ARGS, if
# set, goes to the server's command line (G51-G53) and into each run's meta.json.
#   measure <run> <users> <margin> [live_client arguments...]

cpu_busy() {  # cpu_busy <seconds>: percent of all CPUs busy over that many seconds
  local a b
  a=$(head -1 /proc/stat); sleep "$1"; b=$(head -1 /proc/stat)
  "$PY" -c 'import sys; a, b = ([int(x) for x in s.split()[1:]] for s in sys.argv[1:3]); d = [y - x for x, y in zip(a, b)]; print(round(100 * (1 - (d[3] + d[4]) / max(1, sum(d)))))' "$a" "$b"
}

wait_free() {  # 30 s with no compute process on the GPU and the CPUs under 25% busy
  local idle=0
  until [ "$idle" -ge 6 ]; do
    if [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && [ "$(cpu_busy 5)" -lt 25 ]; then
      idle=$((idle + 1)); else idle=0; sleep 5; fi
  done
}

sampler() {  # sampler <run>: every second, the GPU's compute PIDs, power, utilisation and memory, and /proc/stat
  while :; do
    echo "$(date +%s.%N) | $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr '\n' ' ') | $(nvidia-smi --query-gpu=power.draw,utilization.gpu,memory.used --format=csv,noheader,nounits | sed 's/, / | /g') | $(head -1 /proc/stat)" >> "$1/samples.txt"
    sleep 1
  done
}

one_run() {  # one_run <run> <users> <margin> [client args]: 0 clean, 2 contaminated, 1 failed
  local run=$1 users=$2 margin=$3 name="live-run-$$" spid ready=0 client
  shift 3
  mkdir -p "$run"
  "$PY" - "$run" "$users" "$margin" "$*" <<'EOF'
import json, os, socket, subprocess, sys, time
run, users, margin, client = sys.argv[1:5]
git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True).stdout.strip()
json.dump({"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
           "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "users": int(users),
           "margin": float(margin), "client_args": client, "server_args": os.environ.get("SERVER_ARGS", ""),
           "host": socket.gethostname(),
           "gpu": subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,clocks.max.sm", "--format=csv,noheader"],
                                 capture_output=True, text=True).stdout.strip()}, open(f"{run}/meta.json", "w"), indent=1)
EOF
  MODEL=${LIVE_MODEL:-s2tok} PORT=$PORT NAME=$name bash bench/live.sh --log "$PWD/$run/events.jsonl" --admission-margin "$margin" \
    ${SERVER_ARGS:-} > "$run/server.log" 2>&1 &
  for _ in $(seq 1 150); do
    grep -q "SplatServe on" "$run/server.log" && { ready=1; break; }
    grep -q Traceback "$run/server.log" && break
    sleep 2
  done
  if [ "$ready" != 1 ]; then docker stop "$name" >/dev/null 2>&1; echo "$run: the server did not start"; return 1; fi
  sampler "$run" & spid=$!
  docker run --rm --network host --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:$PWD:ro" -v "$PWD/outputs:$PWD/outputs" \
    -v "$DATA:$DATA:ro" -w "$PWD" "$IMAGE" python -B probes/live_client.py --url "ws://127.0.0.1:$PORT" \
    --users "$users" --duration "$DURATION" --stagger 0.25 --out "$run" "$@" > "$run/client.out" 2>&1
  client=$?
  kill "$spid" 2>/dev/null; wait "$spid" 2>/dev/null
  docker stop "$name" >/dev/null 2>&1
  sleep 3
  if grep -q Traceback "$run/server.log"; then echo "$run: traceback in the server log: a bug"; exit 3; fi
  if [ "$client" != 0 ]; then echo "$run: the users' protocol checks failed: a bug; read $run/client.out"; exit 3; fi
  "$PY" bench/live_metrics.py contamination "$run"
}

measure() {  # measure <run> <users> <margin> [client args]: up to 5 attempts until a clean run
  local run=$1 attempt rc
  [ -f "$run/contamination.txt" ] && return 0
  mkdir -p "$OUT/_redo" "$OUT/_aborted"
  for attempt in 1 2 3 4 5; do
    [ -d "$run" ] && mv "$run" "$OUT/_aborted/${run//\//_}_$(date +%s)"
    wait_free
    one_run "$@"; rc=$?
    [ "$rc" = 0 ] && return 0
    [ "$rc" = 2 ] && { echo "$run contaminated ($(cat "$run/contamination.txt")), redo"; mv "$run" "$OUT/_redo/${run//\//_}_$(date +%s)"; continue; }
    return 1
  done
  echo "gave up on $run"; return 1
}
