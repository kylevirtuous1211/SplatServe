#!/usr/bin/env bash
# G27 (LOG.md), issue #6, step 3. G25's allocator holds every user at its floor; below capacity the rest of the GPU
# is idle (load 0.56 at 12 users). Re-planning at every join and leave and spending the leftover budget on higher
# keyframe rates should raise every user above its floor while admitting exactly as many users (admission still
# looks only at the floors). Does it, and does every admitted user still meet the 1 s SLO while configurations change
# under it? Exploratory lane.
#
# Setup (this branch): bench/allocator.py elastic() admits a newcomer if every admitted user at its floor
# configuration plus the newcomer fits 0.89 GPU s per s, then (with upgrades) repeatedly raises the configuration
# with the most dB per GPU second that still fits; profile cells: ViT-S at gaps 5, 8, 12, 24, 48 (G23's service,
# G24's psnr_novel on 24 sequences; ViT-S is the cheapest at every quality, and the depth model is not switched
# mid-stream). bench/capacity.py --elastic (serve_elastic): user r joins at go + r * --join-every, leaves
# --lifetime s later; at each join and leave the server calls elastic() and applies its plan, a changed user taking
# its new period from its last release. The quality a user gets is the table's for its configuration, weighted by
# the time each configuration held (summarise), not measured per run.
# Arms: floor (--no-upgrade: every user at its floor configuration, G25's per-user online), elastic (--upgrade).
# Scenarios, 48 users offered, floors 20.7 / 18.1 / 16.7 dB in turn: light (a join every 3 s, 30 s stays, about 10
# users at a time; 171 s) and saturated (every 2 s, 50 s stays, about 25 offered at a time; 144 s).
# Server: G23's ViT-S configuration (OptD with pinned frames, --depth-model vits), batch 1, 3 warm-ups, compile off,
# arms interleaved per scenario and repeat, 2 repeats. A run passes when every admitted user meets p95 <= 1 s
# (every release before its leave served) and nothing ran out of memory.
# Bug checks (exit 3): probes/elastic_check.py (no GPU: admissions and every configuration change equal the allocator
# replayed over the same joins and leaves; floors always met; load <= 0.89; no release after a leave); every timed
# run's ready lines carry its arm's upgrade flag and each user's floor.
# Known when this header was written: G23-G25, and the allocator replayed offline on these two scenarios (it is
# deterministic given the cells and the event order; the server's own timing can shift events by milliseconds):
#   light: 48 admitted, 0 rejected in both arms; mean time-weighted quality above the floor 0.06 dB (floor) and
#          2.79 dB (elastic);
#   saturated: 39 admitted, 9 rejected in both arms; 0.06 dB (floor) and 0.81 dB (elastic).
# A GPU dry run (8 users joining every 1 s, 6 s stays, 14 s, --upgrade): all admitted and met the SLO, worst p95
# 0.17 s, up to 3 reconfigurations per user, 2.9 GB.
# Frozen while this runs: bench/capacity.py, bench/allocator.py, bench/sweep_lib.sh, probes/elastic_check.py, this file.
#
# Registered in plan mode (approved 2026-12-01):
#   P1 admissions as replayed offline (light 48 / 0, saturated 39 / 9) in every run of both arms.
#   P2 every admitted user meets the SLO in every run. Refuted if any elastic run fails.
#   P3 mean time-weighted quality above the floor: floor arm 0.04-0.10 dB; elastic light 2.5-3.0 dB, saturated
#      0.6-1.0 dB. Refuted if elastic is less than 0.5 dB above floor in the light scenario.
#   P4 worst p95 over admitted users: floor 0.04-0.20 s; elastic 0.04-0.40 s (reported).
#   P5 mean GPU utilisation in the light scenario: elastic at least 15 points above floor (reported).
#
# Usage: bash experiments/capacity/run_G27_elastic-quality.sh           (resumable)
#        bash experiments/capacity/run_G27_elastic-quality.sh metrics   (re-derive outputs/capacity/G27/metrics.json)
set -u
cd "$(dirname "$0")/../.."
PY=python3
OUT=${G27_OUT:-outputs/capacity/G27}
G23_METRICS=$(realpath "${G23_METRICS:-outputs/capacity/G23/metrics.json}")
G24_METRICS=$(realpath "${G24_METRICS:-outputs/capacity/G24/metrics.json}")
. bench/sweep_lib.sh
OPTD="--batch 1 --cache --bf16 --nosync --no-checkpointing --graphs --depth-bf16 --pinned-inputs --depth-model vits"
COMMON=(--model streamsplat --no-compile)
SCENARIOS="light:3:30:171 saturated:2:50:144"
ARMS="floor elastic"
N=48
STREAMSPLAT=$(realpath third_party/StreamSplat)
mkdir -p "$OUT/checks"

check_runs() {  # check_runs <arm> <run-dir>: ready lines carry the arm's upgrade flag and each user's floor
  "$PY" - "$@" "$OUT/floors.json" <<'EOF' || exit 3
import json, sys
from pathlib import Path
arm, run, floors = sys.argv[1], Path(sys.argv[2]), json.load(open(sys.argv[3]))
for rank, floor in enumerate(floors):
    ready = next(json.loads(line) for line in (run / f"user{rank}.jsonl").read_text().splitlines() if '"ready"' in line)
    if ready["upgrade"] != (arm == "elastic") or ready["floor"] != floor or ready["depth_model"] != "vits":
        sys.exit(f"{run}: user {rank} recorded {ready} in arm {arm}: a bug")
EOF
}

report() {
  "$PY" - "$OUT" "$SCENARIOS" "$ARMS" <<'EOF'
import json, sys
from pathlib import Path
out, scenarios, arms = Path(sys.argv[1]), [s.split(":")[0] for s in sys.argv[2].split()], sys.argv[3].split()
floors = json.load(open(out / "floors.json"))
mean = lambda values: sum(values) / len(values) if values else None
metrics = {}
for scenario in scenarios:
    for arm in arms:
        runs = {}
        for run in sorted((out / scenario / arm).glob("r*")):
            if not (run / "summary.json").exists():
                continue
            summary = json.loads((run / "summary.json").read_text())
            served = [u for u in summary["users"] if not u["rejected"]]
            rows = [json.loads(line) for log in run.glob("user*.jsonl") for line in log.read_text().splitlines()]
            updates = [row for row in rows if row["event"] == "update"]
            runs[run.name] = {"pass": summary["all_meet_slo"] and not summary["foreign_procs"], "contaminated": bool(summary["foreign_procs"]),
                              "admitted": len(served), "rejected": summary["rejected"],
                              "lat_p95_worst": max(u["lat_p95"] or 99 for u in served),
                              "quality_mean": mean([u["quality_time_mean"] for u in served if u["quality_time_mean"] is not None]),
                              "above_floor_mean": mean([u["quality_time_mean"] - floors[u["rank"]] for u in served if u["quality_time_mean"] is not None]),
                              "above_floor_min": min(u["quality_time_mean"] - floors[u["rank"]] for u in served if u["quality_time_mean"] is not None),
                              "reconfigurations": sum(u["reconfigurations"] for u in served), "updates": len(updates),
                              "svc_p50_mean": mean([u["svc_p50"] for u in served if u["svc_p50"]]),
                              "gpu_util_mean": summary["gpu_util_mean"], "gpu_mem_mib_max": summary["gpu_mem_mib_max"]}
        metrics.setdefault(scenario, {})[arm] = runs
(out / "metrics.json").write_text(json.dumps(metrics, indent=1))
print("scenario arm | pass | admitted/rejected | mean quality (dB) | above floor mean, min (dB) | worst p95 (s) | reconfigs | updates | util")
for scenario, by_arm in metrics.items():
    for arm, runs in by_arm.items():
        cell = lambda key, fmt: ", ".join(fmt % r[key] for r in runs.values())
        print(f"{scenario} {arm} | {sum(r['pass'] for r in runs.values())}/{len(runs)} | {cell('admitted', '%d')}/{cell('rejected', '%d')} | "
              f"{cell('quality_mean', '%.2f')} | {cell('above_floor_mean', '%.2f')}; {cell('above_floor_min', '%.2f')} | "
              f"{cell('lat_p95_worst', '%.3f')} | {cell('reconfigurations', '%d')} | {cell('updates', '%d')} | {cell('gpu_util_mean', '%.0f')}")
EOF
}

if [ "${1:-}" = metrics ]; then
  report
  exit
fi
check_no_mps
wait_free
idle=$(for i in 1 2 3 4 5 6 7 8 9 10; do nvidia-smi --query-gpu=clocks.sm --format=csv,noheader,nounits | head -1; sleep 1; done | sort -n | head -1)
if [ "$idle" -gt 1000 ]; then  # the lowest of 10 idle samples (G19); G16 ran at default clocks
  echo "the idle SM clock is $idle MHz: the clocks look locked (sudo nvidia-smi -rgc resets them)"; exit 1
fi
"$PY" bench/allocator.py profile "$G23_METRICS" "$G24_METRICS" vits "$OUT/cells.json" || exit 1
"$PY" -c 'import json, sys; json.dump([(20.7, 18.1, 16.7)[r % 3] for r in range(int(sys.argv[1]))], open(sys.argv[2], "w"))' "$N" "$OUT/floors.json"

# bug check, no GPU
if [ ! -f "$OUT/checks/elastic.ok" ]; then
  docker run --rm --network none --user "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONPATH="$STREAMSPLAT" -w "$PWD" \
    -v "$PWD:$PWD:ro" -v "$STREAMSPLAT:$STREAMSPLAT:ro" streamsplat:5d686e9 python probes/elastic_check.py > "$OUT/checks/elastic.log" 2>&1
  grep -q ELASTIC_OK "$OUT/checks/elastic.log" || { echo "the elastic check failed: a bug; read $OUT/checks/elastic.log"; exit 3; }
  touch "$OUT/checks/elastic.ok"
fi

for spec in $SCENARIOS; do
  IFS=: read -r scenario join life duration <<< "$spec"
  for rep in 1 2; do
    for arm in $ARMS; do
      flag=--no-upgrade; [ "$arm" = elastic ] && flag=--upgrade
      run=$OUT/$scenario/$arm/r$rep
      measure "$run" contaminated "${COMMON[@]}" --n "$N" --elastic "$OUT/cells.json" --floors "$OUT/floors.json" \
        --join-every "$join" --lifetime "$life" --duration "$duration" --slo 1 --warmup 3 $OPTD $flag || exit 1
      check_runs "$arm" "$run"
      echo "$scenario $arm r$rep $(verdict "$run")"
    done
  done
done
report
echo "G27 done"
