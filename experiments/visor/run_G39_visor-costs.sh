#!/usr/bin/env bash
# G39: what SplatVisor's mechanisms cost (LOG.md G39). Approved 2026-12-11 (plan: exploratory lane).
#   A1 session suspend / resume under 8 users;  A2 whole-process hibernate / wake (cuda-checkpoint) and joins to a
#   hibernated server;  B live migration between two servers with 8 users each;  C a best-effort batch job:
#   C0 none, C1 sharing the GPU, C2 preempted while users are served (--hibernate-after 10 --preempt).
# Each run starts fresh servers; a run with a foreign GPU process or CPU busy > 25 % is rerun (at most 5 times).
# Raw outputs and metrics.json: outputs/visor/G39/. `bash run_G39_visor-costs.sh metrics` recomputes the numbers.
# Needs NVIDIA's cuda-checkpoint (github.com/NVIDIA/cuda-checkpoint, bin/x86_64_Linux) at $CUDA_CHECKPOINT.
set -euo pipefail
cd "$(dirname "$0")/../.."
REPO=$PWD
OUT=outputs/visor/G39
export CUDA_CHECKPOINT=${CUDA_CHECKPOINT:-$HOME/tools/cuda-checkpoint/cuda-checkpoint}
VIDEO=$(readlink -f third_party/data/kitti360/kitti360.mp4)
IMAGE=${STREAMSPLAT_IMAGE:-streamsplat:5d686e9}
A=ws://127.0.0.1:8780; B=ws://127.0.0.1:8781
mkdir -p "$OUT"

if [ "${1:-}" = metrics ]; then exec python3 experiments/visor/g39.py metrics --out "$OUT"; fi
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
  NAME=$2 BATCH_NAME=g39-batch bash bench/batch.sh --pidfile "$1/batch.pid" --progress "$1/batch_progress.jsonl" > "$1/batch.log" 2>&1 &
  for _ in $(seq 300); do [ -s "$1/batch.pid" ] && break; sleep 1; done
  [ -s "$1/batch.pid" ] || { echo "batch job did not start"; cat "$1/batch.log"; exit 3; }
  host_pid g39-batch >> "$1/pids.txt"
}
stop_all() { docker stop g39-a g39-b g39-batch > /dev/null 2>&1 || true; sleep 3; }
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

body_a1() { start_server "$1" g39-a 8780; driver a1 "$1" --url $A; }
body_a2() { start_server "$1" g39-a 8780; driver a2 "$1" --url $A; }
body_b() { start_server "$1" g39-a 8780; start_server "$1" g39-b 8781; driver b "$1" --url $A --peer $B; }
body_c0() { start_server "$1" g39-a 8780; driver c "$1" --url $A --arm C0; }
body_c1() { start_server "$1" g39-a 8780; start_batch "$1" g39-a; driver c "$1" --url $A --arm C1 --progress "$1/batch_progress.jsonl"; }
body_c2() {
  # --batch-poll 0.5: C2 as it ran; the default became 0 after G40
  start_server "$1" g39-a 8780 --hibernate-after 10 --preempt "$1/batch.pid" --batch-poll 0.5; start_batch "$1" g39-a
  driver c "$1" --url $A --arm C2 --progress "$1/batch_progress.jsonl"
}

trap 'stop_logs; stop_all' EXIT
stop_all
run a1 body_a1
run a2 body_a2
run b body_b
for rep in 1 2 3; do  # arms interleaved, so a slow drift of the machine hits each arm alike
  run "c_C0_$rep" body_c0
  run "c_C1_$rep" body_c1
  run "c_C2_$rep" body_c2
done
python3 experiments/visor/g39.py metrics --out "$OUT"
