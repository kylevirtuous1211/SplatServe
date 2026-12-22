#!/usr/bin/env bash
# G45 (LOG.md), issue #42. G44 measured, on bench/capacity.py's simulated users, what a warm standby buys when the one
# server process dies: 1.3 s and no keyframe lost against a 13 s cold restart and 11-12 lost (meow4). This runs the
# same two recoveries on the real live server (bench/live_server.py, SplatVisor branch) with real WebSocket users:
# bench/live_ha.py holds the public port as a TCP proxy, runs the server in a container behind it (and, in standby
# mode, a second one set up and warmed up beside it), kills the active server at --fault-at as the fault, switches,
# closes every client connection, and the users reconnect as the browser page does (0.5 s, doubling to 2 s). The
# server is not changed: a reconnecting user joins anew (admission, prime, keyframes from 0); the snapshot-based
# resume (the server's hooks, Kyle) is a later arm. Exploratory lane.
#
# Setup (this branch): bench/live_ha.py (proxy + supervisor + fault), probes/live_failover_client.py (N headless users
# that reconnect and record client-side times), viewer/src/ssu/user-client.ts (the page reconnects the same way).
# Server: live_server.py's defaults (ViT-S depth, round-robin, admission, q8, period 1 s), as the live capacity test.
# Users: N = 5 at 1 Hz (G44's N on meow4), joining 0.5 s apart, 60 s; the fault 20 s after the first user connects
# (docker kill --signal=KILL of the active server's container: a process dying as the OS sees it).
# Arms: cold (a new server started after the fault) and standby (a second server ready beside the first), interleaved,
# 3 repeats each. ARMS="cold standby resume" adds the snapshot resume arm once the server has the hooks (not registered
# here: its predictions are registered when it is added).
# Step 0: each arm once with 2 users, 30 s, fault at 5 s, through the bug checks; and two 2-user 30 s runs without a
# fault for P4: `proxied` (through the proxy) and `direct` (the users connect to the server's own port).
# Bug checks (exit 3): LIVE_HA_OK (probes/live_ha_check.py, no GPU: fake backends); per run exactly one fault_injected,
# one active backend_died and one switched, the fault 20-22 s after the first user; every user admitted at least once,
# reconnected after the fault and got a result after it; no user got a result between the death and the switch; in
# the standby arm the switch came from the standby; the client's protocol checks (LIVE_FAILOVER_CLIENT_OK).
# Known when this header was written: G44 (cold 12.6-13.4 s of which 9.2 s is setup, standby 0.9-1.7 s, +4.34 GiB,
# on meow4 with ViT-L depth); the live server's warm-up on meow4 has not been timed; G34 (live server capacity on the
# Ada: 20 users at 1 Hz, 7 ms outside the GPU loop).
# Frozen while this runs: bench/live_ha.py, probes/live_failover_client.py, probes/live_ha_check.py and this file;
# bench/live_server.py and bench/live.sh are Kyle's and Doreen's and are not touched by this branch.
#
# Registered in plan mode (approved 2026-12-16, before any run):
#   P1 cold: every user's recovery (from the fault to its first result after it) is 10-60 s. Refuted if any user's is
#      under 5 s.
#   P2 standby: every user's recovery <= 3 s, and every user loses <= 3 captures to the outage.
#   P3 the standby arm's median recovery <= 1/5 of the cold arm's.
#   P4 the proxy's cost: step 0's proxied against direct, capture-to-result e2e p50 within 5 ms.
#   P5 the standby adds 2.0-5.0 GiB of GPU memory before the fault; before the fault the two arms' worst e2e p95 are
#      within 10 ms of each other. The standby costs memory, not latency.
#   Reported, not predicted: time back to redundancy (standby_ready after the switch), connections closed at the
#      switch, the server's own setup time (backend_ready), e2e after the takeover.
# Environment: first meow4 (RTX 5080, STREAMSPLAT_IMAGE=streamsplat:5d686e9-cu128 DOCKER_GPUS="--device
# nvidia.com/gpu=all"), then the RTX 6000 Ada with the pinned image (no variables). Absolute numbers are not compared
# across the two.
#
# Usage: bash experiments/isolation/run_G45_live-failover.sh           (resumable)
#        bash experiments/isolation/run_G45_live-failover.sh metrics   (re-derive outputs/isolation/G45/metrics.json)
set -u
cd "$(dirname "$0")/../.."
PY=python3
OUT=${G45_OUT:-outputs/isolation/G45}
. bench/sweep_lib.sh
IMAGE=${STREAMSPLAT_IMAGE:-streamsplat:5d686e9}
ARMS=${ARMS:-"cold standby"}
N=5
DURATION=60
FAULT_AT=20
STAGGER=0.5
PUBLIC=8765
BACKENDS="8771,8772"
VIDEO=$(readlink -f third_party/data/kitti360/kitti360.mp4)
mkdir -p "$OUT/checks"

sampler() {  # sampler <file>: GPU memory and compute processes every 0.5 s, until killed
  while true; do
    echo "{\"t\": $(date +%s.%N), \"gpu\": \"$(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | head -1)\", \"apps\": $(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | "$PY" -c 'import json,sys; print(json.dumps([l.strip() for l in sys.stdin if l.strip()]))')}"
    sleep 0.5
  done >> "$1"
}

wait_event() {  # wait_event <events.jsonl> <event> <timeout s> [port]: until the event is logged
  local file=$1 name=$2 timeout=$3 port=${4:-} waited=0
  while [ "$waited" -lt "$timeout" ]; do
    if [ -f "$file" ] && grep -q "\"event\": \"$name\"${port:+.*\"port\": $port}" "$file"; then return 0; fi
    sleep 1; waited=$((waited + 1))
  done
  echo "no $name event within $timeout s ($file)"; return 1
}

client() {  # client <out-dir> <url> <users> <duration> [extra args]: the headless users, in the StreamSplat image
  local out=$1 url=$2 users=$3 duration=$4
  shift 4
  docker run --rm --network host --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:$PWD" -v "$VIDEO:$VIDEO:ro" -w "$PWD" \
    "$IMAGE" python probes/live_failover_client.py run --url "$url" --users "$users" --duration "$duration" \
    --stagger "$STAGGER" --video "$VIDEO" --out "$out" "$@"
}

run_once() {  # run_once <run-dir> <mode> <users> <duration> <fault-at> <target: proxy|direct> [client args]
  local run=$1 mode=$2 users=$3 duration=$4 fault=$5 target=$6
  shift 6
  [ -f "$run/client/summary.json" ] && return 0
  rm -rf "$run"; mkdir -p "$run/client"
  wait_free
  sampler "$run/smi.jsonl" & local sampler_pid=$!
  "$PY" bench/live_ha.py --port "$PUBLIC" --backends "$BACKENDS" --mode "$mode" --fault-at "$fault" --log "$run/events.jsonl" \
    --out "$run/backends" -- --log "$run/server_events.jsonl" > "$run/supervisor.log" 2>&1 & local sup_pid=$!
  if ! wait_event "$run/events.jsonl" serving 300; then kill "$sup_pid" "$sampler_pid" 2>/dev/null; wait "$sup_pid" 2>/dev/null; return 1; fi
  if [ "$mode" = standby ]; then
    wait_event "$run/events.jsonl" backend_ready 300 "${BACKENDS#*,}" || { kill "$sup_pid" "$sampler_pid" 2>/dev/null; wait "$sup_pid" 2>/dev/null; return 1; }
  fi
  sleep 2
  local url="ws://127.0.0.1:$PUBLIC"
  [ "$target" = direct ] && url="ws://127.0.0.1:${BACKENDS%%,*}"
  client "$run/client" "$url" "$users" "$duration" "$@" > "$run/client.log" 2>&1; local rc=$?
  kill -TERM "$sup_pid" 2>/dev/null; wait "$sup_pid" 2>/dev/null
  kill "$sampler_pid" 2>/dev/null
  "$PY" - "$run" "$VIDEO" "$IMAGE" "$mode" "$users" "$duration" "$fault" "$target" <<'EOF'
import json, subprocess, sys, time
run, video, image, mode, users, duration, fault, target = sys.argv[1:]
git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True).stdout.strip()
smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
image_id = subprocess.run(["docker", "image", "inspect", "--format", "{{.Id}}", image], capture_output=True, text=True).stdout.strip()
json.dump({"t": time.time(), "commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain")), "gpu": smi,
           "image": f"{image} {image_id}", "mode": mode, "users": int(users), "duration": float(duration), "fault_at": float(fault),
           "target": target, "host": subprocess.run(["hostname"], capture_output=True, text=True).stdout.strip()},
          open(f"{run}/meta.json", "w"), indent=1)
EOF
  grep -q LIVE_FAILOVER_CLIENT_OK "$run/client.log" || { echo "$run: the client's checks failed (rc $rc); read $run/client.log"; return 1; }
  "$PY" probes/live_failover_client.py summarize "$run/client" "$run/events.jsonl" > "$run/summary.line" || return 1
  return 0
}

check_run() {  # check_run <run-dir> <mode> <fault-at>: the bug checks of the header
  "$PY" - "$@" <<'EOF' || exit 3
import json, sys
from pathlib import Path
run, mode, fault_at = Path(sys.argv[1]), sys.argv[2], float(sys.argv[3])

def bug(message):
    sys.exit(f"{run}: {message}: a bug")

events = [json.loads(line) for line in (run / "events.jsonl").read_text().splitlines()]
events = events[:next((i for i, e in enumerate(events) if e["event"] == "stopping"), len(events))]  # the run, not the shutdown
kinds = [e["event"] for e in events]
if kinds.count("fault_injected") != 1 or sum(1 for e in events if e["event"] == "backend_died" and e["role"] == "active") != 1 \
        or kinds.count("switched") != 1:
    bug(f"events: {kinds}")
fault = next(e for e in events if e["event"] == "fault_injected")
died = next(e for e in events if e["event"] == "backend_died" and e["role"] == "active")
switched = next(e for e in events if e["event"] == "switched")
if not fault_at <= fault["after_first_user_s"] <= fault_at + 2:
    bug(f"the fault came {fault['after_first_user_s']:.2f} s after the first user")
if mode == "standby" and not switched.get("from_standby"):
    bug("the switch did not come from the standby")
if mode == "cold" and switched.get("from_standby"):
    bug("a cold run switched to a standby")
users = json.loads((run / "client/users.json").read_text())
for index, record in users.items():
    if not record["connects"]:
        bug(f"user {index} was never admitted")
    if not any(c["t"] > died["t"] for c in record["connects"]):
        bug(f"user {index} did not reconnect after the fault")
    if not any(r["recv"] > died["t"] for r in record["results"]):
        bug(f"user {index} got no result after the fault")
    if any(died["t"] < r["recv"] < switched["t"] for r in record["results"]):
        bug(f"user {index} got a result between the death and the switch")
EOF
}

line() {  # line <run-dir>: the run's summary line
  cat "$1/summary.line"
}

report() {
  "$PY" - "$OUT" "$ARMS" <<'EOF'
import json, statistics, sys
from pathlib import Path
out, arms = Path(sys.argv[1]), sys.argv[2].split()
mean = lambda values: statistics.mean(values) if values else None
percentile = lambda values, q: sorted(values)[min(len(values) - 1, int(round(q * (len(values) - 1))))] if values else None

def mem_before(run, t_fault, window=5.0):  # GPU MiB used in the 5 s before the fault, max
    rows = [json.loads(line) for line in (run / "smi.jsonl").read_text().splitlines() if line.strip()]
    values = [int(r["gpu"].split(",")[0]) for r in rows if t_fault is None or t_fault - window <= r["t"] <= t_fault]
    return max(values, default=None)

def run_numbers(run):
    summary = json.loads((run / "client/summary.json").read_text())
    users = summary["users"]
    return {"recovery": [u.get("recovery") for u in users.values()], "lost": [u.get("lost") for u in users.values()],
            "gap": [u.get("gap") for u in users.values()],
            "e2e_before_p95_worst": max((u["e2e_before_p95"] for u in users.values() if u.get("e2e_before_p95") is not None), default=None),
            "e2e_before_p50": [u.get("e2e_before_p50") for u in users.values()],
            "e2e_after_p95_worst": max((u["e2e_after_p95"] for u in users.values() if u.get("e2e_after_p95") is not None), default=None),
            "switched_after_s": summary["switched_after_s"], "from_standby": summary["from_standby"],
            "connections_closed": summary["connections_closed"], "standby_ready_after_s": summary["standby_ready_after_s"],
            "gpu_mib_before_fault": mem_before(run, summary["fault_at"]),
            "backend_setup_s": [e["setup_s"] for e in map(json.loads, (run / "events.jsonl").read_text().splitlines()) if e["event"] == "backend_ready"]}

metrics = {"runs": {}, "arms": {}, "step0": {}}
for arm in arms:
    runs = {run.name: run_numbers(run) for run in sorted((out / arm).glob("r*")) if (run / "client/summary.json").exists()}
    metrics["runs"][arm] = runs
    recovery = [v for n in runs.values() for v in n["recovery"]]
    known = [v for v in recovery if v is not None]
    metrics["arms"][arm] = {
        "runs": len(runs), "users_recovered": f"{len(known)}/{len(recovery)}",
        "recovery_median": statistics.median(known) if known else None, "recovery_min": min(known, default=None),
        "recovery_max": max(known, default=None),
        "lost_max": max((v for n in runs.values() for v in n["lost"] if v is not None), default=None),
        "e2e_before_p95_worst_mean": mean([n["e2e_before_p95_worst"] for n in runs.values() if n["e2e_before_p95_worst"] is not None]),
        "e2e_after_p95_worst_max": max((n["e2e_after_p95_worst"] for n in runs.values() if n["e2e_after_p95_worst"] is not None), default=None),
        "switched_after_s_mean": mean([n["switched_after_s"] for n in runs.values() if n["switched_after_s"] is not None]),
        "standby_ready_after_s_mean": mean([n["standby_ready_after_s"] for n in runs.values() if n["standby_ready_after_s"] is not None]),
        "gpu_mib_before_fault_mean": mean([n["gpu_mib_before_fault"] for n in runs.values() if n["gpu_mib_before_fault"] is not None]),
        "backend_setup_s_mean": mean([v for n in runs.values() for v in n["backend_setup_s"]])}
# step 0's proxy cost: proxied against direct, e2e p50 over the users
for name in ("proxied", "direct"):
    path = out / "step0" / name / "client/summary.json"
    if path.exists():
        users = json.loads(path.read_text())["users"]
        metrics["step0"][name] = {"e2e_p50": mean([u["e2e_p50"] for u in users.values() if u.get("e2e_p50") is not None]),
                                  "e2e_p95_worst": max((u["e2e_p95"] for u in users.values() if u.get("e2e_p95") is not None), default=None)}
cold, standby = metrics["arms"].get("cold", {}), metrics["arms"].get("standby", {})

def verdict(holds):
    return "not measured" if holds is None else "holds" if holds else "refuted"

def every(arm, key, test):
    values = [v for n in metrics["runs"].get(arm, {}).values() for v in n[key]]
    return all(v is not None and test(v) for v in values) if values else None

checks = {"P1": verdict(every("cold", "recovery", lambda v: 10 <= v <= 60))}
cold_known = [v for n in metrics["runs"].get("cold", {}).values() for v in n["recovery"] if v is not None]
checks["P1_any_user_under_5s"] = any(v < 5 for v in cold_known) if cold_known else None
p2 = [every("standby", "recovery", lambda v: v <= 3), every("standby", "lost", lambda v: v <= 3)]
checks["P2"] = verdict(None if None in p2 else all(p2))
if cold.get("recovery_median") and standby.get("recovery_median") is not None:
    checks["P3"] = verdict(standby["recovery_median"] <= cold["recovery_median"] / 5)
s0 = metrics["step0"]
if s0.get("proxied", {}).get("e2e_p50") is not None and s0.get("direct", {}).get("e2e_p50") is not None:
    metrics["proxy_cost_p50_ms"] = (s0["proxied"]["e2e_p50"] - s0["direct"]["e2e_p50"]) * 1000
    checks["P4"] = verdict(abs(metrics["proxy_cost_p50_ms"]) <= 5)
if cold.get("gpu_mib_before_fault_mean") and standby.get("gpu_mib_before_fault_mean") \
        and cold.get("e2e_before_p95_worst_mean") is not None and standby.get("e2e_before_p95_worst_mean") is not None:
    metrics["standby_added_gib"] = (standby["gpu_mib_before_fault_mean"] - cold["gpu_mib_before_fault_mean"]) / 1024
    checks["P5"] = verdict(2.0 <= metrics["standby_added_gib"] <= 5.0
                           and abs(standby["e2e_before_p95_worst_mean"] - cold["e2e_before_p95_worst_mean"]) <= 0.010)
metrics["predictions"] = checks
(out / "metrics.json").write_text(json.dumps(metrics, indent=1))
fmt = lambda v, spec="%.3f": "-" if v is None else spec % v
if s0:
    print("step 0 | e2e p50 (s) | worst e2e p95 (s)")
    for name, n in s0.items():
        print(f"  {name} | {fmt(n['e2e_p50'])} | {fmt(n['e2e_p95_worst'])}")
    if "proxy_cost_p50_ms" in metrics:
        print(f"  the proxy adds {metrics['proxy_cost_p50_ms']:.2f} ms to e2e p50")
print("arm | runs | users recovered | recovery median, min, max (s) | lost max | switch after death (s) | back to redundancy (s) | "
      "worst e2e p95 before (s) | worst e2e p95 after (s) | GPU MiB before the fault | server setup (s)")
for arm, n in metrics["arms"].items():
    print(f"{arm} | {n['runs']} | {n['users_recovered']} | {fmt(n['recovery_median'])}, {fmt(n['recovery_min'])}, {fmt(n['recovery_max'])} | "
          f"{n['lost_max']} | {fmt(n['switched_after_s_mean'])} | {fmt(n['standby_ready_after_s_mean'])} | {fmt(n['e2e_before_p95_worst_mean'])} | "
          f"{fmt(n['e2e_after_p95_worst_max'])} | {fmt(n['gpu_mib_before_fault_mean'], '%.0f')} | {fmt(n['backend_setup_s_mean'], '%.1f')}")
if "standby_added_gib" in metrics:
    print(f"the standby adds {metrics['standby_added_gib']:.2f} GiB before the fault")
print("predictions:", json.dumps(checks))
EOF
}

if [ "${1:-}" = metrics ]; then
  report
  exit
fi
check_no_mps
"$PY" probes/live_ha_check.py > "$OUT/checks/live_ha.log" 2>&1
grep -q LIVE_HA_OK "$OUT/checks/live_ha.log" || { echo "the live_ha check failed: a bug; read $OUT/checks/live_ha.log"; exit 3; }
docker ps --format '{{.Names}}' | grep -q '^splatserve' && { echo "a splatserve container is running; stop it first"; exit 1; }

# step 0: the mechanics, then the proxy's cost
for arm in $ARMS; do
  run=$OUT/step0/$arm
  run_once "$run" "$arm" 2 30 5 proxy || exit 1
  check_run "$run" "$arm" 5
  echo "step 0 $arm: bug checks passed; $(line "$run")"
done
run_once "$OUT/step0/proxied" cold 2 30 0 proxy || exit 1
echo "step 0 proxied: $(line "$OUT/step0/proxied")"
run_once "$OUT/step0/direct" cold 2 30 0 direct || exit 1
echo "step 0 direct: $(line "$OUT/step0/direct")"

# step 1: the timed runs, arms interleaved
for rep in 1 2 3; do
  for arm in $ARMS; do
    run=$OUT/$arm/r$rep
    extra=()
    [ "$arm" = resume ] && extra=(--resume)
    mode=$arm; [ "$arm" = resume ] && mode=standby
    run_once "$run" "$mode" "$N" "$DURATION" "$FAULT_AT" proxy "${extra[@]}" || exit 1
    check_run "$run" "$mode" "$FAULT_AT"
    echo "$arm r$rep: $(line "$run")"
  done
done
report
echo "G45 done"
