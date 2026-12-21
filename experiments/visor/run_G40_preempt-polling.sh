#!/usr/bin/env bash
# G40: is the tail of G39's C2 (users' p95 109 ms, 60 ms without a batch job) the awake server asking cuda-checkpoint
# for the batch job's state every 0.5 s? (LOG.md G40). Approved 2026-12-12 (plan: exploratory lane).
#   As G39's part C, 3 arms interleaved over 3 reps: C0 no batch job; C2P preempted, --batch-poll 0.5 (G39's C2);
#   C2E preempted, --batch-poll 0 (cuda-checkpoint only when the batch job's PID changes, at hibernate and at wake).
# Each run starts a fresh server; a run with a foreign GPU process or CPU busy > 25 % is rerun (at most 5 times).
# Raw outputs and metrics.json: outputs/visor/G40/. `bash run_G40_preempt-polling.sh metrics` recomputes the numbers.
# Needs NVIDIA's cuda-checkpoint (github.com/NVIDIA/cuda-checkpoint, bin/x86_64_Linux) at $CUDA_CHECKPOINT.
set -euo pipefail
cd "$(dirname "$0")/../.."
REPO=$PWD
OUT=outputs/visor/G40
export CUDA_CHECKPOINT=${CUDA_CHECKPOINT:-$HOME/tools/cuda-checkpoint/cuda-checkpoint}
VIDEO=$(readlink -f third_party/data/kitti360/kitti360.mp4)
IMAGE=${STREAMSPLAT_IMAGE:-streamsplat:5d686e9}
A=ws://127.0.0.1:8780
mkdir -p "$OUT"

if [ "${1:-}" = metrics ]; then exec python3 experiments/visor/g40.py metrics --out "$OUT"; fi
[ -x "$CUDA_CHECKPOINT" ] || { echo "no cuda-checkpoint at $CUDA_CHECKPOINT"; exit 1; }

cpu_busy() {  # fraction of CPU time busy over 1 s
  local a b; read -r _ a1 a2 a3 a4 a5 a6 a7 _ < /proc/stat; sleep 1; read -r _ b1 b2 b3 b4 b5 b6 b7 _ < /proc/stat
  python3 -c "t=($b1+$b2+$b3+$b4+$b5+$b6+$b7)-($a1+$a2+$a3+$a4+$a5+$a6+$a7); i=($b4+$b5)-($a4+$a5); print(round((t-i)/t,3))"
}
wait_free() {  # no GPU process and CPU busy < 25 % for 3 checks in a row
  local ok=0
  while [ $ok -lt 3 ]; do
    if [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && \
       python3 -c "import sys; sys.exit(0 if $(cpu_busy) < 0.25 else 1)"; then ok=$((ok+1)); else ok=0; sleep 20; fi
  done
}
start_logs() {  # $1 dir: nvidia-smi every 0.2 s, CPU busy every s
  ( while true; do echo "$(date +%s.%N) $(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | tr '\n' ';')"; sleep 0.2; done ) > "$1/smi.txt" &
  SMI=$!
  ( while true; do cpu_busy; done ) > "$1/cpu.txt" &
  CPU=$!
}
SMI=; CPU=
stop_logs() { [ -n "$SMI" ] && kill "$SMI" "$CPU" 2>/dev/null; wait $SMI $CPU 2>/dev/null || true; SMI=; CPU=; return 0; }
host_pid() {  # the python process inside container $1, as the host sees it
  docker top "$1" -eo pid,args | awk '/python/ && !/docker-init/ {print $1; exit}'
}
start_server() {  # $1 dir, $2 name, $3 port, rest: live_server.py arguments
  local dir=$1 name=$2 port=$3; shift 3
  NAME=$name PORT=$port bash bench/live.sh --log "$dir/events_$name.jsonl" "$@" > "$dir/server_$name.log" 2>&1 &
  for _ in $(seq 300); do
    grep -q "SplatServe on" "$dir/server_$name.log" && { host_pid "$name" >> "$dir/pids.txt"; return 0; }
    grep -q Traceback "$dir/server_$name.log" && break
    sleep 1
  done
  echo "server $name did not start"; cat "$dir/server_$name.log"; exit 3
}
start_batch() {  # $1 dir, $2 server container (its PID namespace)
  rm -f "$1/batch.pid"
  NAME=$2 BATCH_NAME=g40-batch bash bench/batch.sh --pidfile "$1/batch.pid" --progress "$1/batch_progress.jsonl" > "$1/batch.log" 2>&1 &
  for _ in $(seq 300); do [ -s "$1/batch.pid" ] && break; sleep 1; done
  [ -s "$1/batch.pid" ] || { echo "batch job did not start"; cat "$1/batch.log"; exit 3; }
  host_pid g40-batch >> "$1/pids.txt"
}
stop_all() { docker stop g40-a g40-batch > /dev/null 2>&1 || true; sleep 3; }
driver() {  # $1 part, $2 dir, rest: g39.py arguments
  local part=$1 dir=$2; shift 2
  docker run --rm --network host --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$REPO:$REPO:ro" -v "$REPO/outputs:$REPO/outputs" \
    -v "$VIDEO:$VIDEO:ro" -w "$REPO" --entrypoint python "$IMAGE" experiments/visor/g39.py "$part" --out "$dir" \
    --video "$VIDEO" "$@" 2>&1 | grep -v -i warn | tee "$dir/driver.log"
  return "${PIPESTATUS[0]}"
}
stamp() {  # $1 dir, $2 start|end: the run's host, driver, commit and UTC times in $1/meta.json
  python3 - "$1" "$2" <<'PY'
import json, pathlib, socket, subprocess, sys, time
out, when = pathlib.Path(sys.argv[1]) / "meta.json", sys.argv[2]
meta = json.loads(out.read_text()) if out.exists() else {}
cmd = lambda *a: subprocess.run(a, capture_output=True, text=True).stdout.strip()
if when == "start":
    meta.update(host=socket.gethostname(), gpu=cmd("nvidia-smi", "--query-gpu=name", "--format=csv,noheader"),
                driver=cmd("nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"),
                commit=cmd("git", "rev-parse", "HEAD"), dirty=bool(cmd("git", "status", "--porcelain", "--untracked-files=no")))
meta[f"{when}_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
out.write_text(json.dumps(meta, indent=1))
PY
}
run() {  # $1 run name, $2 function that starts servers and runs the driver
  local name=$1 body=$2 attempt
  for attempt in 1 2 3 4 5; do
    local dir=$OUT/$name
    [ -f "$dir/contamination.txt" ] && grep -q clean "$dir/contamination.txt" && { echo "$name: done before"; return 0; }
    [ -d "$dir" ] && mv "$dir" "$OUT/${name}_contaminated_$attempt"
    mkdir -p "$dir"; : > "$dir/pids.txt"
    echo "=== $name, attempt $attempt ($(date +%H:%M:%S))"
    wait_free
    stamp "$dir" start
    start_logs "$dir"
    "$body" "$dir" || { stop_logs; stop_all; echo "$name: FAILED"; exit 3; }
    stop_logs; stop_all; stamp "$dir" end
    if grep -l Traceback "$dir"/server_*.log; then echo "$name: traceback in a server log"; exit 3; fi
    if python3 experiments/visor/g39.py check --out "$dir"; then return 0; fi
  done
  echo "$name: contaminated 5 times"; exit 4
}

body_c0() { start_server "$1" g40-a 8780; driver c "$1" --url $A --arm C0; }
body_c2() {  # $1 dir, $2 arm, $3 --batch-poll
  start_server "$1" g40-a 8780 --hibernate-after 10 --preempt "$1/batch.pid" --batch-poll "$3"; start_batch "$1" g40-a
  driver c "$1" --url $A --arm "$2" --progress "$1/batch_progress.jsonl"
}
body_c2p() { body_c2 "$1" C2P 0.5; }
body_c2e() { body_c2 "$1" C2E 0; }

trap 'stop_logs; stop_all' EXIT
stop_all
for rep in 1 2 3; do  # arms interleaved, so a slow drift of the machine hits each arm alike
  run "c_C0_$rep" body_c0
  run "c_C2P_$rep" body_c2p
  run "c_C2E_$rep" body_c2e
done
python3 experiments/visor/g40.py metrics --out "$OUT"
