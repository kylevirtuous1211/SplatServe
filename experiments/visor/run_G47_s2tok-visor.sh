#!/usr/bin/env bash
# G47 (LOG.md). What do SplatVisor's suspend / resume, hibernate / wake and live migration cost with S2Tok, and does a
# user's scene survive them? G39 measured them on StreamSplat; none has run with S2Tok. S2Tok's per-user state is the
# whole scene memory (26.7 MB when full, about StreamSplat's 24.3 MiB), and its server process holds about 11 GiB
# (StreamSplat's 2.3 GiB), which is what hibernation copies to host memory.
#
# Setup: G39's parts a1, a2 and b (experiments/visor/g39.py) in the s2tok-live image, fresh S2Tok servers
# (bench/live.sh --model s2tok) on 8780 and 8781, users walking G45b's step 2 scene to its end and back. G39's user
# counts are scaled to G45b's capacity C so the GPU is not overloaded: part a1 min(8, C - 1) users, part b one user on
# each server plus the one that moves. Part b first ran (C - 1) / 2 = 2 users on each server: the two servers slow
# each other's updates at a full scene to 311-327 ms, so the destination's admission refused all 20 moves ("the GPU is
# full"); that attempt is kept in <out>/refused_b_2_per_server. Each part waits until the users' scene memories are
# full (G45b's step 1 fill time for the scene, plus 15 s) before its first action.
#   a1  one user suspended, resumed 5 s later, 10 times: reply time, GPU memory released, first result after resume
#   a2  an idle server hibernated and woken 10 times, then 20 single-user joins alternately to an awake and a
#       hibernated server: times, GPU memory while hibernated, the joining user's first result
#   b   one user moved between the two servers 20 times: time, keyframes lost, gap between results, other users' p95
# Scene check (g47.py): the user's state before a suspend equals its state at its first update after the resume, and
# a migrated user's state on arrival equals its state at its last update on the source; both full (4000 tokens).
# Contamination (rerun, at most 5 times) and bug checks: G39's.
#
# Pass criteria, fixed before any run: no migration loses a keyframe, every scene is full and kept through every
# suspend and migration, and hibernation leaves no GPU memory in use. Times are reported beside G39's, no threshold.
# Preemption of a batch job (G39 part C, G40) is not rerun: its tenant is a StreamSplat batch job.
#
# Usage: bash experiments/visor/run_G47_s2tok-visor.sh           (after G45b; resumable)
#        bash experiments/visor/run_G47_s2tok-visor.sh metrics   (re-derive outputs/visor/G47/metrics.json)
set -euo pipefail
cd "$(dirname "$0")/../.."
REPO=$PWD
OUT=${G47_OUT:-outputs/visor/G47}
G45b=${G45b_OUT:-outputs/capacity/G45b}
export CUDA_CHECKPOINT=${CUDA_CHECKPOINT:-$HOME/tools/cuda-checkpoint/cuda-checkpoint}
export MODEL=s2tok
DATA=$(realpath -m "${MIPNERF360:-$HOME/datasets/mipnerf360/360_v2}")
IMAGE=${S2TOK_LIVE_IMAGE:-s2tok-live:96e8f58}
A=ws://127.0.0.1:8780; B=ws://127.0.0.1:8781
mkdir -p "$OUT"

if [ "${1:-}" = metrics ]; then exec python3 experiments/visor/g47.py metrics --out "$OUT"; fi
[ -x "$CUDA_CHECKPOINT" ] || { echo "no cuda-checkpoint at $CUDA_CHECKPOINT"; exit 1; }
read -r C SCENE FULL_AT < <(python3 -c 'import json, sys; m = json.load(open(sys.argv[1])); print(m["capacity"], m["scene"], m["step1"][m["scene"]]["full_at_update"])' "$G45b/metrics.json")
[ "$C" != None ] && [ "$FULL_AT" != None ] || { echo "G45b has no capacity or its scene never fills"; exit 1; }
USERS_A1=$(( C - 1 < 8 ? C - 1 : 8 )); USERS_A1=$(( USERS_A1 < 1 ? 1 : USERS_A1 ))
USERS_B=1
SETTLE=$(( FULL_AT + 15 ))
echo "G47: scene $SCENE, capacity $C, a1 $USERS_A1 users, b $USERS_B per server + 1, settle $SETTLE s"

cpu_busy() {  # fraction of CPU time busy over 1 s
  local a1 a2 a3 a4 a5 a6 a7 b1 b2 b3 b4 b5 b6 b7
  read -r _ a1 a2 a3 a4 a5 a6 a7 _ < /proc/stat; sleep 1; read -r _ b1 b2 b3 b4 b5 b6 b7 _ < /proc/stat
  python3 -c "t=($b1+$b2+$b3+$b4+$b5+$b6+$b7)-($a1+$a2+$a3+$a4+$a5+$a6+$a7); i=($b4+$b5)-($a4+$a5); print(round((t-i)/t,3))"
}
wait_free() {  # no GPU process and CPU busy < 25 % for 3 checks in a row
  local ok=0
  while [ $ok -lt 3 ]; do
    if [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && \
       python3 -c "import sys; sys.exit(0 if $(cpu_busy) < 0.25 else 1)"; then ok=$((ok+1)); else ok=0; sleep 20; fi
  done
}
SMI=; CPU=
start_logs() {  # $1 dir: nvidia-smi every 0.2 s, CPU busy every s
  ( while true; do echo "$(date +%s.%N) $(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | tr '\n' ';')"; sleep 0.2; done ) > "$1/smi.txt" &
  SMI=$!
  ( while true; do cpu_busy; done ) > "$1/cpu.txt" &
  CPU=$!
}
stop_logs() { [ -n "$SMI" ] && kill "$SMI" "$CPU" 2>/dev/null; wait $SMI $CPU 2>/dev/null || true; SMI=; CPU=; return 0; }
host_pid() { docker top "$1" -eo pid,args | awk '/python/ && !/docker-init/ {print $1; exit}'; }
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
stop_all() { docker stop g47-a g47-b > /dev/null 2>&1 || true; sleep 3; }
driver() {  # $1 part, $2 dir, rest: g39.py arguments
  local part=$1 dir=$2; shift 2
  docker run --rm --network host --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$REPO:$REPO:ro" -v "$REPO/outputs:$REPO/outputs" \
    -v "$DATA:$DATA:ro" -w "$REPO" --entrypoint python "$IMAGE" experiments/visor/g39.py "$part" --out "$dir" \
    --video "$DATA/$SCENE/images_4" --frames 0 --bounce --users-a1 "$USERS_A1" --users-b "$USERS_B" \
    --settle-a1 "$SETTLE" --settle-b "$SETTLE" "$@" 2>&1 | grep -v -i warn | tee "$dir/driver.log"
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

body_a1() { start_server "$1" g47-a 8780; driver a1 "$1" --url $A; }
body_a2() { start_server "$1" g47-a 8780; driver a2 "$1" --url $A; }
body_b() { start_server "$1" g47-a 8780; start_server "$1" g47-b 8781; driver b "$1" --url $A --peer $B; }

trap 'stop_logs; stop_all' EXIT
stop_all
run a1 body_a1
run a2 body_a2
run b body_b
python3 experiments/visor/g47.py metrics --out "$OUT"
