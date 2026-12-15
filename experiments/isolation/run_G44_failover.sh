#!/usr/bin/env bash
# G44 (LOG.md), issue #42. A server process dies with every user it serves: an update that meets a bug or an undecodable keyframe
# raises, or the process runs out of memory (bench/capacity.py serve() exits on both), and G26 showed that a second
# process adds no users, only memory. When the one server dies, how long does each user wait for its next update, how
# much of that wait does a warm standby remove, and what does the standby cost? Exploratory lane.
#
# Setup (this branch): bench/capacity.py sweep --fault-at 20 --fault-rank 0 --recovery {cold,standby}. The primary
# raises at user 0's first update released 20 s or more after go, after a fault line in every user's log, and exits 1.
# cold: once the primary's docker client exits, sweep starts a new server container, which sets up (torch, the models
# to the GPU), primes and warms up, then takes over. standby: a second server container, set up and warmed up beside
# the primary from the start, waits for a takeover file that sweep writes once the primary has exited. A process that
# takes over resumes from the users' logs: a user's next keyframe follows the last one handled, the keyframes released
# in between except the newest are dropped as outage, and its cached features are gone, so its first update primes
# again, as a joining user's does. Detection is the docker client's exit, not a heartbeat timeout: a deployment adds
# its timeout to every recovery measured here.
# Every server is G22's configuration: OptD with pinned frames, ViT-L depth (--batch 1 --cache --bf16 --nosync
# --no-checkpointing --graphs --depth-bf16 --pinned-inputs), compile off, time-slicing, one server.
# Load: 10 users at 1 Hz, phases evenly staggered, 3 warm-ups, 90 s (G16's protocol, below G22's capacity of 15).
# Arms: cold and standby, interleaved, 3 repeats each.
# Step 0: one short run per arm (2 users, 40 s, fault at 3 s, 1 warm-up) through the bug checks before any timed run;
# it checks the mechanics only and sets no prediction.
# Bug checks (exit 3): fault.json shows that the primary exited non-zero; every user has exactly one fault line, all at
# the same time, 20-21.5 s after go (user 0's first update released at or after go + 20 s); every keyframe of every
# user is handled exactly once across the processes; every drop is an outage drop released before the takeover; no
# update starts between the fault and the takeover; the primary serves nothing after its fault and the replacement
# nothing before its takeover; the replacement's resume line has the arm's role. Before step 0, probes/failover_check.py
# (FAILOVER_OK) checks the same logic without a GPU, in the StreamSplat image.
# Known when this header was written: G22 (this configuration: capacity 15, p95 about 0.066 s at N = 13-15), G26 (each
# server process adds about 4.5 GB; a second process adds no users), G11 (the cache holds about 37 MiB per user; a
# primed update encodes one more frame). No GPU run of this branch before registration; its logic passed
# probes/failover_check.py.
# Frozen while this runs: bench/capacity.py, bench/sweep_lib.sh, probes/failover_check.py and this file.
#
# Registered in plan mode (approved 2026-12-09; the run length was raised from the plan's 60 s to 90 s before any run,
# so that a cold recovery as long as P1's 60 s still leaves time for P5):
#   P1 cold: every user's recovery (from the fault to its first update after it) is 10-60 s. Refuted (in the sense "a
#      standby is not needed") if any user's is under 5 s.
#   P2 standby: every user's recovery <= 2 s, and every user loses <= 2 keyframes to the outage.
#   P3 the standby's median recovery <= 1/10 of cold's.
#   P4 cost: before the fault, the standby arm's worst p95 is within 10 ms of cold's, both <= 0.08 s; the standby adds
#      3.5-5.0 GiB of whole-GPU memory (G26's P3 range). The standby costs memory, not latency.
#   P5 from 3 s after the takeover, every user's p95 <= 0.10 s in both arms (back at G22's level).
#
# Usage: bash experiments/isolation/run_G44_failover.sh           (resumable)
#        bash experiments/isolation/run_G44_failover.sh metrics   (re-derive outputs/isolation/G44/metrics.json)
set -u
cd "$(dirname "$0")/../.."
PY=python3
OUT=${G44_OUT:-outputs/isolation/G44}
. bench/sweep_lib.sh
OPTD="--batch 1 --cache --bf16 --nosync --no-checkpointing --graphs --depth-bf16 --pinned-inputs"
COMMON=(--model streamsplat --no-compile)
ARMS="cold standby"
N=10
DURATION=90
FAULT_AT=20
STREAMSPLAT=$(readlink -f third_party/StreamSplat)
mkdir -p "$OUT/checks"

in_image() {  # in_image <python args...>: run python in the StreamSplat image (the probe imports torch via capacity)
  docker run --rm --network none --user "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONPATH="$STREAMSPLAT" -w "$PWD" \
    -v "$PWD:$PWD:ro" -v "$STREAMSPLAT:$STREAMSPLAT:ro" streamsplat:5d686e9 python "$@"
}

check_run() {  # check_run <arm> <run-dir> <fault-at>: the bug checks of the header
  "$PY" - "$@" <<'EOF' || exit 3
import json, sys
from pathlib import Path
arm, run, fault_at = sys.argv[1], Path(sys.argv[2]), float(sys.argv[3])

def bug(message):
    sys.exit(f"{run}: {message}: a bug")

summary = json.loads((run / "summary.json").read_text())
record = json.loads((run / "fault.json").read_text())
t_go = float((run / "go").read_text())
if record.get("primary_rc", 0) == 0:
    bug("the primary exited 0")
logs = {path.name: [json.loads(line) for line in path.read_text().splitlines()] for path in sorted(run.glob("user*.jsonl"))}
faults = [[row for row in rows if row["event"] == "fault"] for rows in logs.values()]
if any(len(lines) != 1 for lines in faults):
    bug("not exactly one fault line per user")
at = faults[0][0]["at"]
if any(lines[0]["at"] != at for lines in faults):
    bug("the fault lines disagree on its time")
if not fault_at <= at - t_go <= fault_at + 1.5:
    bug(f"the fault came {at - t_go:.2f} s after go")
primary = next(row["pid"] for row in next(iter(logs.values())) if row["event"] == "ready")
role = {"cold": "restart", "standby": "standby"}[arm]
for name, rows in logs.items():
    resumes = [row for row in rows if row["event"] == "resume"]
    if len(resumes) != 1 or resumes[0]["role"] != role:
        bug(f"{name}: resume lines {resumes}")
    resume_at = resumes[0]["resume_at"]
    updates = [row for row in rows if row["event"] == "update"]
    drops = [row for row in rows if row["event"] == "drop"]
    if sorted([row["j"] for row in updates] + [row["j"] for row in drops]) != list(range(summary["expected"])):
        bug(f"{name}: a keyframe not handled exactly once")
    if not all(row.get("outage") and row["release"] < resume_at for row in drops):
        bug(f"{name}: a drop that is not an outage drop")
    if any(at < row["start"] < resume_at for row in updates):
        bug(f"{name}: an update started between the fault and the takeover")
    if any(row["pid"] == primary and row["end"] > at for row in updates):
        bug(f"{name}: the primary served after its fault")
    if any(row["pid"] != primary and row["start"] < resume_at for row in updates):
        bug(f"{name}: the replacement served before its takeover")
EOF
}

line() {  # line <run-dir>: one run's recovery in a line
  "$PY" - "$1" <<'EOF'
import json, statistics, sys
from pathlib import Path
summary = json.loads((Path(sys.argv[1]) / "summary.json").read_text())
users = summary["users"]
recovery = [user["recovery"] for user in users if user["recovery"] is not None]
fmt = lambda value: "-" if value is None else "%.3f" % value
print(f"recovery median {fmt(statistics.median(recovery) if recovery else None)} max {fmt(max(recovery, default=None))} s"
      f" ({len(recovery)}/{len(users)} users recovered), outage drops max {max(user['outage_drops'] for user in users)},"
      f" worst p95 before {fmt(max((u['pre_p95'] for u in users if u['pre_p95'] is not None), default=None))}"
      f" after {fmt(max((u['post_p95'] for u in users if u['post_p95'] is not None), default=None))},"
      f" GPU MiB before the fault {summary['fault']['gpu_mem_mib_pre_fault']}")
EOF
}

report() {
  "$PY" - "$OUT" "$ARMS" <<'EOF'
import json, statistics, sys
from pathlib import Path
out, arms = Path(sys.argv[1]), sys.argv[2].split()
mean = lambda values: statistics.mean(values) if values else None

def run_numbers(run):
    summary = json.loads((run / "summary.json").read_text())
    users = summary["users"]
    pre = [user["pre_p95"] for user in users if user["pre_p95"] is not None]
    return {"contaminated": bool(summary["foreign_procs"]),
            "recovery": [user["recovery"] for user in users],  # None: no update after the fault before the run ended
            "gap": [user["gap"] for user in users], "outage_drops": [user["outage_drops"] for user in users],
            "post_p95": [user["post_p95"] for user in users], "pre_p95_worst": max(pre) if pre else None,
            "gpu_mem_mib_pre_fault": summary["fault"]["gpu_mem_mib_pre_fault"],
            "gpu_mem_mib_max": summary["fault"]["gpu_mem_mib_max"], "phases": summary["fault"]["phases"]}

metrics = {"runs": {}, "arms": {}}
for arm in arms:
    runs = {run.name: run_numbers(run) for run in sorted((out / arm).glob("r*")) if (run / "summary.json").exists()}
    metrics["runs"][arm] = runs
    recovery = [value for numbers in runs.values() for value in numbers["recovery"]]
    known = [value for value in recovery if value is not None]
    phase_names = sorted({name for numbers in runs.values() for name in numbers["phases"]})
    metrics["arms"][arm] = {
        "runs": len(runs), "users_recovered": f"{len(known)}/{len(recovery)}",
        "recovery_median": statistics.median(known) if known else None,
        "recovery_min": min(known, default=None), "recovery_max": max(known, default=None),
        "gap_max": max((value for numbers in runs.values() for value in numbers["gap"] if value is not None), default=None),
        "outage_drops_max": max((value for numbers in runs.values() for value in numbers["outage_drops"]), default=None),
        "pre_p95_worst_mean": mean([numbers["pre_p95_worst"] for numbers in runs.values() if numbers["pre_p95_worst"] is not None]),
        "post_p95_max": max((value for numbers in runs.values() for value in numbers["post_p95"] if value is not None), default=None),
        "post_p95_missing": sum(value is None for numbers in runs.values() for value in numbers["post_p95"]),
        "gpu_mem_mib_pre_fault_mean": mean([numbers["gpu_mem_mib_pre_fault"] for numbers in runs.values()
                                            if numbers["gpu_mem_mib_pre_fault"] is not None]),
        "phases_mean_s": {name: mean([numbers["phases"][name] for numbers in runs.values() if name in numbers["phases"]])
                          for name in phase_names}}
cold, standby = metrics["arms"].get("cold", {}), metrics["arms"].get("standby", {})

def verdict(holds):
    return "not measured" if holds is None else "holds" if holds else "refuted"

def every(arm, key, test):  # None when an arm has no runs
    runs = metrics["runs"].get(arm, {})
    values = [value for numbers in runs.values() for value in numbers[key]]
    return all(value is not None and test(value) for value in values) if values else None

checks = {}
checks["P1"] = verdict(every("cold", "recovery", lambda value: 10 <= value <= 60))
cold_known = [value for numbers in metrics["runs"].get("cold", {}).values() for value in numbers["recovery"] if value is not None]
checks["P1_any_user_under_5s"] = any(value < 5 for value in cold_known) if cold_known else None  # P1's refutation
p2 = [every("standby", "recovery", lambda value: value <= 2), every("standby", "outage_drops", lambda value: value <= 2)]
checks["P2"] = verdict(None if None in p2 else all(p2))
if cold.get("recovery_median") and standby.get("recovery_median") is not None:
    checks["P3"] = verdict(standby["recovery_median"] <= cold["recovery_median"] / 10)
if cold.get("pre_p95_worst_mean") and standby.get("pre_p95_worst_mean") and cold.get("gpu_mem_mib_pre_fault_mean") \
        and standby.get("gpu_mem_mib_pre_fault_mean"):
    added_gib = (standby["gpu_mem_mib_pre_fault_mean"] - cold["gpu_mem_mib_pre_fault_mean"]) / 1024
    metrics["standby_added_gib"] = added_gib
    checks["P4"] = verdict(abs(standby["pre_p95_worst_mean"] - cold["pre_p95_worst_mean"]) <= 0.010
                           and max(standby["pre_p95_worst_mean"], cold["pre_p95_worst_mean"]) <= 0.08
                           and 3.5 <= added_gib <= 5.0)
p5 = [every(arm, "post_p95", lambda value: value <= 0.10) for arm in ("cold", "standby")]
checks["P5"] = verdict(None if None in p5 else all(p5))
metrics["predictions"] = checks
(out / "metrics.json").write_text(json.dumps(metrics, indent=1))

fmt = lambda value, spec="%.3f": "-" if value is None else spec % value
print("arm | runs | users recovered | recovery median, min, max (s) | gap max (s) | outage drops max | "
      "worst p95 before (s) | p95 after, max (s) | GPU MiB before the fault")
for arm, numbers in metrics["arms"].items():
    print(f"{arm} | {numbers['runs']} | {numbers['users_recovered']} | {fmt(numbers['recovery_median'])}, "
          f"{fmt(numbers['recovery_min'])}, {fmt(numbers['recovery_max'])} | {fmt(numbers['gap_max'])} | "
          f"{numbers['outage_drops_max']} | {fmt(numbers['pre_p95_worst_mean'])} | {fmt(numbers['post_p95_max'])} | "
          f"{fmt(numbers['gpu_mem_mib_pre_fault_mean'], '%.0f')}")
    print(f"  phases (mean s): {json.dumps({name: round(value, 3) for name, value in numbers['phases_mean_s'].items()})}")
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
in_image probes/failover_check.py > "$OUT/checks/failover.log" 2>&1
grep -q FAILOVER_OK "$OUT/checks/failover.log" || { echo "the failover check failed: a bug; read $OUT/checks/failover.log"; exit 3; }
wait_free
idle=$(for i in 1 2 3 4 5 6 7 8 9 10; do nvidia-smi --query-gpu=clocks.sm --format=csv,noheader,nounits | head -1; sleep 1; done | sort -n | head -1)
if [ "$idle" -gt 1000 ]; then  # the lowest of 10 idle samples (G19); G16 ran at default clocks
  echo "the idle SM clock is $idle MHz: the clocks look locked (sudo nvidia-smi -rgc resets them)"; exit 1
fi

# step 0: the mechanics, before any timed run
for arm in $ARMS; do
  run=$OUT/step0/$arm
  measure "$run" contaminated "${COMMON[@]}" --n 2 --period 1 --duration 40 --warmup 1 --fault-at 3 --fault-rank 0 \
    --recovery "$arm" $OPTD || exit 1
  check_run "$arm" "$run" 3
  echo "step 0 $arm: bug checks passed; $(line "$run")"
done

# step 1: the timed runs, arms interleaved
for rep in 1 2 3; do
  for arm in $ARMS; do
    run=$OUT/$arm/r$rep
    measure "$run" contaminated "${COMMON[@]}" --n "$N" --period 1 --slo 1 --duration "$DURATION" --warmup 3 \
      --fault-at "$FAULT_AT" --fault-rank 0 --recovery "$arm" $OPTD || exit 1
    check_run "$arm" "$run" "$FAULT_AT"
    echo "$arm r$rep: $(line "$run")"
  done
done
report
echo "G44 done"
