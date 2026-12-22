#!/usr/bin/env bash
# G29 (LOG.md), issue #6. In G27 every release fell on one of two instants per second (joins at whole seconds,
# periods that divide whole seconds), so up to 20 updates queued at once: worst p95 0.88 s at the floors and 1.00 s
# with upgrades, one saturated run failing, at a planned load <= 0.885 that G25 held at 0.10 s with staggered phases.
# Does choosing each user's phase (the frame of its first release) where the others' releases are fewest bring the
# worst p95 back under 0.25 s, with the same admissions and configurations, whether users join at whole seconds or
# at random times? Exploratory lane.
#
# Setup (this branch): bench/allocator.py place(): for a newcomer, or a user whose configuration changes, the first
# release frame in its coming period whose frames (every gap-th over the 240-frame hyperperiod) hold the fewest other
# releases, then the fewest on those frames and their neighbours, then the earliest. bench/capacity.py --phase: every
# release on the frame grid (go + m / 24 s), each user's phase chosen by place() at admission and at every
# configuration change, kept otherwise. --join-jitter J --join-seed s: user r joins at go + r * 2 + U(0, J).
# Arms: floor and elastic (G27's, upgrades off and on) x phase off and on: floor, floor-phase, elastic, elastic-phase.
# Scenarios, G27's saturated one (48 offered, a join every 2 s, 50 s stays, 144 s, floors 20.7 / 18.1 / 16.7 dB):
# aligned (joins at whole seconds, as G27) and jitter (U(0, 2 s) added to each join, seed 0, the same in both repeats).
# Server: G27's (OptD with pinned frames, ViT-S, batch 1, 3 warm-ups, compile off); arms interleaved per scenario and
# repeat, 2 repeats. A run passes when every admitted user meets p95 <= 1 s with every release before its leave
# served and no OOM.
# Bug checks (exit 3): probes/phase_check.py (no GPU: --phase changes no admission or configuration; releases on
# the grid, a newcomer's first within one period of its join, spacing equal to the period between changes; fewer
# releases on the busiest frame than without --phase; joins equal the seeded draw) and probes/elastic_check.py;
# every timed run's ready lines carry its arm's upgrade and phase flags, the scenario's jitter and each user's floor.
# Known when this header was written: G27; serve_elastic replayed on a virtual clock with a fixed 44 ms update
# (G27's median service under load), which gives G27's worst p95 at 0.396 / 0.424 s (light; measured 0.385 / 0.48)
# and 0.880 / 0.864 s (saturated; measured 0.88 / 1.00). Its predictions for this design, worst p95: aligned
# floor 0.880, floor-phase 0.162, elastic 0.864, elastic-phase 0.146; jitter (seed 0, 38 admitted) floor 0.357,
# floor-phase 0.121, elastic 0.985, elastic-phase 0.160. A GPU dry run (10 users joining every 1 s plus U(0, 1 s),
# 8 s stays, 16 s, --phase --upgrade): every release on the grid, at most 2 on one frame, all met the SLO, worst
# p95 0.118 s.
# Frozen while this runs: bench/capacity.py, bench/allocator.py, bench/sweep_lib.sh, probes/phase_check.py,
# probes/elastic_check.py, this file.
#
# Registered in plan mode (approved 2026-12-02):
#   P1 --phase changes no decision: in each scenario every run of every arm admits the same users (aligned 39 / 9;
#      jitter as the replay, 38 / 10), and phase and no-phase arms log the same configurations.
#   P2 every admitted user meets the SLO in every phase run. Refuted if any floor-phase or elastic-phase run fails.
#   P3 worst p95 in every phase run 0.05-0.25 s. Refuted if any phase run exceeds 0.40 s.
#   P4 without phase (reported): aligned floor 0.85-0.92 s and elastic 0.90-1.05 s (G27); jitter floor 0.25-0.45 s,
#      elastic 0.70-1.05 s.
#   P5 time-weighted quality above the floor equal between phase and no-phase arms within 0.02 dB (reported);
#      a newcomer's first keyframe waits 0-2 s (one period at most) with phase, mean reported.
#
# Usage: bash experiments/capacity/run_G29_phase.sh           (resumable)
#        bash experiments/capacity/run_G29_phase.sh metrics   (re-derive outputs/capacity/G29/metrics.json)
set -u
cd "$(dirname "$0")/../.."
PY=python3
OUT=${G29_OUT:-outputs/capacity/G29}
G23_METRICS=$(realpath "${G23_METRICS:-outputs/capacity/G23/metrics.json}")
G24_METRICS=$(realpath "${G24_METRICS:-outputs/capacity/G24/metrics.json}")
. bench/sweep_lib.sh
OPTD="--batch 1 --cache --bf16 --nosync --no-checkpointing --graphs --depth-bf16 --pinned-inputs --depth-model vits"
COMMON=(--model streamsplat --no-compile)
SCENARIOS="aligned:0 jitter:2"
ARMS="floor floor-phase elastic elastic-phase"
N=48
STREAMSPLAT=$(realpath third_party/StreamSplat)
mkdir -p "$OUT/checks"

check_runs() {  # check_runs <arm> <jitter> <run-dir>: ready lines carry the arm's flags, the jitter and each floor
  "$PY" - "$@" "$OUT/floors.json" <<'EOF' || exit 3
import json, sys
from pathlib import Path
arm, jitter, run, floors = sys.argv[1], float(sys.argv[2]), Path(sys.argv[3]), json.load(open(sys.argv[4]))
for rank, floor in enumerate(floors):
    ready = next(json.loads(line) for line in (run / f"user{rank}.jsonl").read_text().splitlines() if '"ready"' in line)
    if (ready["upgrade"] != arm.startswith("elastic") or ready["phase"] != arm.endswith("phase") or ready["floor"] != floor
            or ready["join_jitter"] != jitter or ready["depth_model"] != "vits"):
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
            admitted = {row["rank"]: row["join"] for row in rows if row["event"] == "admitted"}
            first = {}
            for row in sorted(updates, key=lambda row: row["release"]):
                first.setdefault(row["rank"], row["release"])
            instants = {}
            for row in updates:
                key = round(row["release"] * 24)
                instants[key] = instants.get(key, 0) + 1
            configs = sorted((row["rank"], row["at"], row["gap"]) for row in rows if row["event"] == "config")
            runs[run.name] = {"admitted_ranks": sorted(admitted), "configs": [(rank, gap) for rank, _, gap in configs],
                              "start_delay_mean": mean([first[rank] - join for rank, join in admitted.items() if rank in first]),
                              "start_delay_max": max(first[rank] - join for rank, join in admitted.items() if rank in first),
                              "busiest_frame": max(instants.values()),
                              "pass": summary["all_meet_slo"] and not summary["foreign_procs"], "contaminated": bool(summary["foreign_procs"]),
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
print("scenario arm | pass | admitted/rejected | mean quality (dB) | above floor mean, min (dB) | worst p95 (s) | reconfigs | updates | util | busiest frame | start delay (s)")
for scenario, by_arm in metrics.items():
    for arm, runs in by_arm.items():
        cell = lambda key, fmt: ", ".join(fmt % r[key] for r in runs.values())
        print(f"{scenario} {arm} | {sum(r['pass'] for r in runs.values())}/{len(runs)} | {cell('admitted', '%d')}/{cell('rejected', '%d')} | "
              f"{cell('quality_mean', '%.2f')} | {cell('above_floor_mean', '%.2f')}; {cell('above_floor_min', '%.2f')} | "
              f"{cell('lat_p95_worst', '%.3f')} | {cell('reconfigurations', '%d')} | {cell('updates', '%d')} | {cell('gpu_util_mean', '%.0f')} | "
              f"{cell('busiest_frame', '%d')} | {cell('start_delay_mean', '%.2f')}")
for scenario, by_arm in metrics.items():  # P1: phase changes no decision
    decided = {(r["admitted_ranks"] and tuple(r["admitted_ranks"]), arm.split("-")[0], tuple(map(tuple, r["configs"])))
               for arm, runs in by_arm.items() for r in runs.values()}
    print(scenario, "decisions per upgrade setting:", len({(a, u) for a, u, _ in decided}), "admissions,",
          len({(u, c) for _, u, c in decided}), "configuration sequences (2 = one each for floor and elastic)")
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

# bug checks, no GPU
for probe in phase:PHASE_OK elastic:ELASTIC_OK; do
  IFS=: read -r name mark <<< "$probe"
  if [ ! -f "$OUT/checks/$name.ok" ]; then
    docker run --rm --network none --user "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONPATH="$STREAMSPLAT" -w "$PWD" \
      -v "$PWD:$PWD:ro" -v "$STREAMSPLAT:$STREAMSPLAT:ro" streamsplat:5d686e9 python "probes/${name}_check.py" > "$OUT/checks/$name.log" 2>&1
    grep -q "$mark" "$OUT/checks/$name.log" || { echo "the $name check failed: a bug; read $OUT/checks/$name.log"; exit 3; }
    touch "$OUT/checks/$name.ok"
  fi
done

for spec in $SCENARIOS; do
  IFS=: read -r scenario jitter <<< "$spec"
  for rep in 1 2; do
    for arm in $ARMS; do
      flags="--no-upgrade --no-phase"
      case $arm in floor-phase) flags="--no-upgrade --phase" ;; elastic) flags="--upgrade --no-phase" ;;
        elastic-phase) flags="--upgrade --phase" ;; esac
      run=$OUT/$scenario/$arm/r$rep
      measure "$run" contaminated "${COMMON[@]}" --n "$N" --elastic "$OUT/cells.json" --floors "$OUT/floors.json" \
        --join-every 2 --lifetime 50 --duration 144 --join-jitter "$jitter" --join-seed 0 --slo 1 --warmup 3 $OPTD $flags || exit 1
      check_runs "$arm" "$jitter" "$run"
      echo "$scenario $arm r$rep $(verdict "$run")"
    done
  done
done
report
echo "G29 done"
