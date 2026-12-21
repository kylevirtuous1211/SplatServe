#!/usr/bin/env bash
# G34 (LOG.md), issues #20 and #3. Every capacity so far (G16-G32) simulated its users inside the server process:
# frames decoded before the run, releases on the server's own clock, nothing sent over a network. The live server
# (bench/live_server.py, #28) takes real WebSocket connections: it asks each user for a keyframe, receives a JPEG,
# decodes it on a CPU thread, runs StreamSplat, encodes q8 and sends it, and gets `shown` back. How many users does
# it keep within the SLO, how much of the end-to-end time is the GPU's, and does its admission control admit only
# users it can serve? Exploratory lane.
#
# Setup (this branch): bench/live.sh (127.0.0.1:8765, host network, the StreamSplat image) with its defaults: OptD,
# ViT-S depth, round-robin, capture phases spread over the period, JPEG decode on 2 CPU threads, q8, period 1 s.
# Users: probes/live_client.py, one process in the same image, N headless users over loopback, each connecting
# 0.25 s after the previous one, uploading a 512x288 JPEG (quality 90) of the KITTI-360 clip at every capture and
# answering `shown` as soon as a result's header is read; 60 s per user; one dashboard on /control?preview=1.
# A fresh server for every run (its warm-up records the CUDA graphs and measures the update time).
# A user meets the SLO when it got a result for every keyframe it uploaded except keyframe 0 (which only starts the
# pair) and the last one (in flight when the user leaves), and the p95 of its e2e (the server's `shown` event:
# from the JPEG's arrival to `shown`) is <= 1 s. A run passes when every admitted user meets it.
#   Step 1, capacity: admission off (--admission-margin 100), N on a grid, 2 repeats, G2's stopping rule (stop
#           after two consecutive N where neither repeat passes); capacity = the largest N where both repeats pass.
#   Step 2, admission: the server's own admission (--admission-margin 0.89, G19), 30 users offered, 2 repeats.
# Contamination (the run is redone, up to 5 attempts): another process on the GPU during the run (more than one
# PID in nvidia-smi's compute apps, sampled every second), or the machine's CPUs busier than 25% on average over
# the run (/proc/stat, every second): G34's first try at the live server ran at half speed beside another job's CPU
# work while the GPU looked free.
# Bug checks (exit 3): probes/live_client.py's protocol checks (first dashboard event is snapshot, each user's
# results in order and its own, no unexpected close) pass in every run; the server log has no traceback.
#
# Known when this header was written: G23 (simulated users, ViT-S, depth input 692x518): capacity 23. G30 (ViT-L,
# 16:9 JPEG uploads): the larger depth input (924x518) and the decode cost one user each. #28's checks
# (2026-12-09, one run each, not registered): the warm-up measured 44.9 ms per update; 4 users: e2e p50 about
# 53 ms; 30 users offered under admission: 22 admitted, worst p95 0.48 s, 8 refused. Engine alone (GPU idle):
# 44.4 ms per update plus 2.2 ms q8 encoding; G23's harness on the same day 42.1 ms.
# Dry run of this runner (2026-12-09, 15 s per user, scratch output, not registered): N = 4 passed both repeats,
# e2e p50 52-54 ms, outside the GPU loop p50 8 ms, service p50 41 ms, CPUs 2% busy; step 2 admitted 22 of 30 in
# both repeats, every admitted user met the SLO, worst p95 0.45 s, median e2e p50 115 ms.
# Frozen while this runs: bench/live_server.py, bench/live.sh, probes/live_client.py and this file.
#
# Registered in plan mode, approved 2026-12-09 (estimates):
#   P1 step 1 capacity 21-24. Refuted below 19 or above 25.
#   P2 step 1, at the largest N both repeats pass: worst e2e p95 0.2-1.0 s; at N = 18 median e2e 50-200 ms.
#   P3 step 2: 19-24 of the 30 users admitted, and every admitted user meets the SLO. Refuted if any admitted user
#      misses it in either repeat.
#   P4 the time outside the GPU loop (e2e minus the server's latency from arrival to the result's encoding) is
#      under 20 ms at the median at N = 18 (loopback; reported).
#   Reported, not predicted: client-side capture-to-result time, drops by stage, GPU power and J per update.
#
# Usage: bash experiments/live/run_G34_live-capacity.sh           (resumable)
#        bash experiments/live/run_G34_live-capacity.sh metrics   (re-derive outputs/live/G34/metrics.json)
set -u
cd "$(dirname "$0")/../.."
PY=python3
OUT=${G34_OUT:-outputs/live/G34}
GRID=${G34_GRID:-"18 19 20 21 22 23 24 25 26"}
DURATION=${G34_DURATION:-60}
STREAMSPLAT=$(readlink -f third_party/StreamSplat)
VIDEO=$(readlink -f third_party/data/kitti360/kitti360.mp4)
mkdir -p "$OUT/_redo" "$OUT/_aborted"

wait_free() {  # 30 s with no compute process on the GPU and the CPUs under 25% busy
  local idle=0
  until [ "$idle" -ge 6 ]; do
    if [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && [ "$(cpu_busy 5)" -lt 25 ]; then
      idle=$((idle + 1)); else idle=0; sleep 5; fi
  done
}

cpu_busy() {  # cpu_busy <seconds>: percent of all CPUs busy over that many seconds
  local a b
  a=$(head -1 /proc/stat); sleep "$1"; b=$(head -1 /proc/stat)
  "$PY" -c 'import sys; a, b = ([int(x) for x in s.split()[1:]] for s in sys.argv[1:3]); d = [y - x for x, y in zip(a, b)]; print(round(100 * (1 - (d[3] + d[4]) / max(1, sum(d)))))' "$a" "$b"
}

sampler() {  # sampler <run>: every second, the GPU's compute apps, its power, and /proc/stat
  while :; do
    echo "$(date +%s.%N) | $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr '\n' ' ') | $(nvidia-smi --query-gpu=power.draw --format=csv,noheader,nounits) | $(head -1 /proc/stat)" >> "$1/samples.txt"
    sleep 1
  done
}

one_run() {  # one_run <run> <users> <margin>: 0 clean, 2 contaminated, 1 failed
  local run=$1 users=$2 margin=$3 name="g34-$$" spid ready=0
  mkdir -p "$run"
  "$PY" - "$run" "$users" "$margin" <<'EOF'
import json, socket, subprocess, sys, time
run, users, margin = sys.argv[1:4]
git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True).stdout.strip()
json.dump({"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
           "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "users": int(users), "margin": float(margin), "host": socket.gethostname(),
           "gpu": subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,clocks.max.sm", "--format=csv,noheader"],
                                 capture_output=True, text=True).stdout.strip()}, open(f"{run}/meta.json", "w"), indent=1)
EOF
  NAME=$name bash bench/live.sh --log "$PWD/$run/events.jsonl" --admission-margin "$margin" > "$run/server.log" 2>&1 &
  for _ in $(seq 1 120); do
    grep -q "SplatServe on" "$run/server.log" && { ready=1; break; }
    grep -q Traceback "$run/server.log" && break
    sleep 2
  done
  if [ "$ready" != 1 ]; then docker stop "$name" >/dev/null 2>&1; echo "$run: the server did not start"; return 1; fi
  sampler "$run" & spid=$!
  docker run --rm --network host --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:$PWD" -v "$VIDEO:$VIDEO:ro" -w "$PWD" \
    streamsplat:5d686e9 python probes/live_client.py --video "$VIDEO" --users "$users" --duration "$DURATION" \
    --stagger 0.25 --out "$run" > "$run/client.out" 2>&1
  local client=$?
  kill "$spid" 2>/dev/null; wait "$spid" 2>/dev/null
  docker stop "$name" >/dev/null 2>&1
  sleep 3
  if grep -q Traceback "$run/server.log"; then echo "$run: traceback in the server log: a bug"; exit 3; fi
  if [ "$client" != 0 ]; then echo "$run: the client's protocol checks failed: a bug; read $run/client.out"; exit 3; fi
  "$PY" - "$run" <<'EOF'
import sys
from pathlib import Path
rows = [line.split(" | ") for line in Path(sys.argv[1], "samples.txt").read_text().splitlines() if line.count(" | ") == 3]
pids = {pid for row in rows for pid in row[1].split()}
stats = [[int(x) for x in row[3].split()[1:]] for row in rows]
busy = 0.0
if len(stats) > 1:
    d = [b - a for a, b in zip(stats[0], stats[-1])]
    busy = 100 * (1 - (d[3] + d[4]) / max(1, sum(d)))
Path(sys.argv[1], "contamination.txt").write_text(f"gpu_pids {len(pids)} cpu_busy {busy:.1f}\n")
sys.exit(2 if len(pids) > 1 or busy > 25 else 0)
EOF
}

measure() {  # measure <run> <users> <margin>: up to 5 attempts until a clean run
  local run=$1 attempt rc
  [ -f "$run/contamination.txt" ] && return 0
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

report() {
  "$PY" - "$OUT" <<'EOF'
import json, math, sys
from pathlib import Path
out = Path(sys.argv[1])

def pct(values, q):  # nearest rank, as bench/capacity.py percentile
    values = sorted(values)
    return values[max(0, math.ceil(q * len(values)) - 1)] if values else None

def run_numbers(run):
    users = json.loads((run / "users.json").read_text())
    events = [json.loads(line) for line in (run / "control.jsonl").read_text().splitlines()]
    shown = {}
    for event in events:
        if event["event"] == "shown":
            shown.setdefault(event["rank"], []).append(event["e2e"])
    updates = [event for event in events if event["event"] == "update"]
    latency = {(event["rank"], event["keyframe"]): event["latency"] for event in updates}
    drops = {}
    for event in events:
        if event["event"] == "drop":
            drops[event["stage"]] = drops.get(event["stage"], 0) + 1
    admitted, per_user = [], []
    for record in users.values():
        if record["rejected"] or not record["admitted"]:
            continue
        rank = record["admitted"]["rank"]
        expected = max(0, record["captures"] - 2)
        got = len(record["results"])
        e2e = shown.get(rank, [])
        c2r = [r["recv"] - r["capture"] for r in record["results"] if r.get("capture")]
        per_user.append({"rank": rank, "expected": expected, "got": got, "e2e_p50": pct(e2e, .5), "e2e_p95": pct(e2e, .95),
                         "c2r_p50": pct(c2r, .5), "c2r_p95": pct(c2r, .95),
                         "meets": got >= expected and bool(e2e) and pct(e2e, .95) <= 1.0})
    shown_pairs = [(event["rank"], event["keyframe"], event["e2e"]) for event in events if event["event"] == "shown"]
    outside = [e2e - latency[(rank, k)] for rank, k, e2e in shown_pairs if (rank, k) in latency]
    service = [event["service"] for event in updates]
    rows = [line.split(" | ") for line in (run / "samples.txt").read_text().splitlines() if line.count(" | ") == 3]
    power = [float(row[2]) for row in rows if row[2].strip().replace(".", "", 1).isdigit()]
    t = [float(row[0]) for row in rows]
    rate = len(updates) / (max(event["t"] for event in updates) - min(event["t"] for event in updates)) if len(updates) > 1 else None
    return {"admitted": len(per_user), "rejected": sum(1 for r in users.values() if r["rejected"]),
            "pass": all(user["meets"] for user in per_user) and bool(per_user),
            "missing_slo": sum(not user["meets"] for user in per_user),
            "short": sum(user["got"] < user["expected"] for user in per_user),
            "e2e_p95_worst": max((user["e2e_p95"] or 99) for user in per_user) if per_user else None,
            "e2e_p50_median": pct([user["e2e_p50"] for user in per_user if user["e2e_p50"] is not None], .5),
            "c2r_p50_median": pct([user["c2r_p50"] for user in per_user if user["c2r_p50"] is not None], .5),
            "outside_p50": pct(outside, .5), "outside_p95": pct(outside, .95),
            "service_p50": pct(service, .5), "updates_per_s": rate, "drops": drops,
            "power_w": sum(power) / len(power) if power else None,
            "joules_per_update": (sum(power) / len(power)) / rate if power and rate else None,
            "contamination": (run / "contamination.txt").read_text().strip(),
            "gpu": json.loads((run / "meta.json").read_text()).get("gpu"),
            "host": json.loads((run / "meta.json").read_text()).get("host"),
            "users_offered": json.loads((run / "meta.json").read_text()).get("users")}

metrics = {"step1": {}, "step2": {}}
for path in sorted(out.glob("step1/n*/r*/contamination.txt")):
    metrics["step1"].setdefault(int(path.parent.parent.name[1:]), {})[path.parent.name] = run_numbers(path.parent)
for path in sorted(out.glob("step2/r*/contamination.txt")):
    metrics["step2"][path.parent.name] = run_numbers(path.parent)
metrics["gpu"] = sorted({r["gpu"] for reps in metrics["step1"].values() for r in reps.values()}
                        | {r["gpu"] for r in metrics["step2"].values()})
metrics["step1_not_all_admitted"] = [f"N={n} {name}: {r['admitted']}" for n, reps in metrics["step1"].items()
                                     for name, r in reps.items() if r["admitted"] != n]
both = [n for n, reps in metrics["step1"].items() if len(reps) == 2 and all(r["pass"] for r in reps.values())]
metrics["capacity"] = max(both) if both else None
for n, reps in sorted(metrics["step1"].items()):
    for name, r in sorted(reps.items()):
        print(f"N={n} {name}: pass {r['pass']} ({r['missing_slo']} miss, {r['short']} short), worst e2e p95 {r['e2e_p95_worst']:.3f} s, "
              f"median e2e p50 {r['e2e_p50_median'] * 1000:.0f} ms, c2r p50 {r['c2r_p50_median'] * 1000:.0f} ms, outside GPU loop "
              f"p50 {r['outside_p50'] * 1000:.1f} ms, service p50 {r['service_p50'] * 1000:.1f} ms, {r['updates_per_s']:.2f} upd/s, "
              f"drops {r['drops']}, {r['power_w'] or 0:.0f} W, {r['joules_per_update'] or 0:.2f} J/upd, {r['contamination']}")
print("capacity (both repeats):", metrics["capacity"])
print("GPU, driver, max SM clock in every run:", metrics["gpu"])
print("step 1 runs where not every offered user was admitted:", metrics["step1_not_all_admitted"] or "none")
for name, r in sorted(metrics["step2"].items()):
    print(f"step 2 {name}: admitted {r['admitted']}, rejected {r['rejected']}, pass {r['pass']} ({r['missing_slo']} miss), "
          f"worst e2e p95 {r['e2e_p95_worst']:.3f} s, median e2e p50 {r['e2e_p50_median'] * 1000:.0f} ms, drops {r['drops']}, "
          f"{r['contamination']}")
(out / "metrics.json").write_text(json.dumps(metrics, indent=1))
EOF
}

if [ "${1:-}" = metrics ]; then report; exit; fi
declare -A fails
fails=()
stop=0
for users in $GRID; do
  [ "$stop" = 1 ] && break
  passed_any=0
  for rep in 1 2; do
    run=$OUT/step1/n$users/r$rep
    measure "$run" "$users" 100 || exit 1
    report > /dev/null
    if "$PY" -c 'import json, sys; m = json.load(open(sys.argv[1])); sys.exit(0 if m["step1"][sys.argv[2]][sys.argv[3]]["pass"] else 1)' \
         "$OUT/metrics.json" "$users" "r$rep"; then passed_any=1; fi
  done
  if [ "$passed_any" = 1 ]; then fails=(); else fails[n]=$(( ${fails[n]:-0} + 1 )); fi
  [ "${fails[n]:-0}" -ge 2 ] && stop=1
done
for rep in 1 2; do measure "$OUT/step2/r$rep" 30 0.89 || exit 1; done
report
echo "G34 done"
