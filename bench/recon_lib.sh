# Measurement hygiene shared by the stateful-recon runners (G37, G38; plan `misty-painting-summit`, S5), after G19,
# G21 and G36. A runner sets PY, OUT (an absolute path) and WEIGHTS_DIR, cds to the repository root, sources
# bench/sweep_lib.sh, then this file. It calls recon_ready once before its first GPU run and recon_measure for every
# timed run.
#   recon_pinned <clone> <commit>      stop unless the upstream clone is a clean checkout of the audited commit
#   recon_ready                        G36 finished and not running, the GPU lock G37 and G38 share, quiet CPU, no
#                                      MPS daemon, default clocks, then G16's step 0 against G36's
#   recon_measure <run> <docker args>  one fresh container per run; a contaminated run is rerun once
# RECON_PROVENANCE (a JSON object, e.g. the weights' sha256) is merged into every run's meta.json.
# G36_STEP0 is the calibration reference, G36_DONE the file whose presence says G36 has finished (README.md, Reproduce).

RECON_IMAGE=${RECON_IMAGE:-recon:05682bc-edd6d8c}
G36_STEP0=${G36_STEP0:-outputs/capacity/G36/smoke/step0}
G36_DONE=${G36_DONE:-outputs/capacity/G36/metrics.json}

recon_pinned() {
  [ "$(git -C "$1" rev-parse HEAD)" = "$2" ] && [ -z "$(git -C "$1" status --porcelain)" ] && return
  echo "$1 is not a clean checkout of $2"
  exit 1
}

sums_ok() {  # sums_ok <path under $WEIGHTS_DIR>: it matches its line in SHA256SUMS
  (cd "$WEIGHTS_DIR" && grep "  $1\$" SHA256SUMS | sha256sum -c --status 2> /dev/null)
}

recon_verdict() {  # recon_verdict <exit code> <what> <log>: 3 is a failed bug check, any other failure a crash
  [ "$1" = 0 ] && return
  echo "$2 failed (exit $1); read $3"
  [ "$1" = 3 ] && exit 3
  exit 1
}

recon_quiet_cpu() {  # 60 samples 10 s apart (10 minutes) in a row with the 1-minute load average below 8, within 1 h
  local quiet=0 samples=0 load
  mkdir -p "$OUT/checks"
  until [ "$quiet" -ge 60 ]; do
    if [ "$samples" -ge 360 ]; then
      echo "no 10 quiet minutes (1-minute load average < 8) within an hour: not starting"
      exit 1
    fi
    load=$(cut -d' ' -f1 /proc/loadavg)
    echo "$(date -u +%FT%TZ) $load" >> "$OUT/checks/quiet_cpu.txt"
    if awk -v x="$load" 'BEGIN { exit !(x < 8) }'; then quiet=$((quiet + 1)); else quiet=0; fi
    samples=$((samples + 1))
    sleep 10
  done
}

recon_ready() {
  local reference idle run
  for reference in "$G36_DONE" "$G36_STEP0"/depthbf16_r{1,2}/summary.json; do
    [ -f "$reference" ] || { echo "$reference is missing: G36 runs first"; exit 1; }
  done
  if pgrep -f run_G36_driver-recheck > /dev/null; then
    echo "G36's runner is running: G36 runs first"
    exit 1
  fi
  mkdir -p outputs/stateful-recon
  exec 9> outputs/stateful-recon/.gpu.lock  # held until the runner exits
  flock -n 9 || { echo "the other stateful-recon runner holds outputs/stateful-recon/.gpu.lock: not starting"; exit 1; }
  mkdir -p "$OUT/checks"
  check_no_mps
  if pgrep -f 'nvidia-cuda-mps-(control|server)' > /dev/null; then
    echo "an MPS daemon is running: not starting"
    exit 1
  fi
  recon_quiet_cpu
  wait_free
  idle=$(for _ in 1 2 3 4 5 6 7 8 9 10; do
           nvidia-smi --query-gpu=clocks.sm --format=csv,noheader,nounits | head -1; sleep 1
         done | sort -n | head -1)
  echo "$(date -u +%FT%TZ) $idle" >> "$OUT/checks/idle_sm_clock_mhz.txt"
  if [ "$idle" -gt 1000 ]; then  # G19's rule: at default clocks the lowest of 10 idle samples drops far below this
    echo "the idle SM clock is $idle MHz: the clocks look locked (sudo nvidia-smi -rgc resets them)"
    exit 1
  fi
  run=$OUT/calibration/$(date -u +%Y%m%dT%H%M%SZ)
  measure "$run" contaminated --model streamsplat --no-compile --n 1 --period 0 --max-updates 20 --warmup 3 \
    --batch 1 --cache --bf16 --nosync --no-checkpointing --graphs --depth-bf16 || exit 1
  "$PY" - "$run" "$G36_STEP0" "$OUT/checks/calibration.json" <<'EOF' || exit 1
import json, sys
from pathlib import Path
run, g36, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])

def updates_per_s(run):  # bench/sweep_lib.sh's definition
    rows = [json.loads(line) for log in sorted(run.glob("user*.jsonl")) for line in log.read_text().splitlines()]
    rows = [row for row in rows if row["event"] == "update"]
    return len(rows) / (max(row["end"] for row in rows) - min(row["start"] for row in rows))

references = [g36 / f"depthbf16_r{rep}" for rep in (1, 2)]
result = {"run": str(run), "updates_per_s": updates_per_s(run),
          "G36_depthbf16_mean": sum(map(updates_per_s, references)) / 2,
          "contaminated": bool(json.loads((run / "summary.json").read_text())["foreign_procs"])}
result["change"] = result["updates_per_s"] / result["G36_depthbf16_mean"] - 1
history = json.loads(out.read_text()) if out.exists() else []
out.write_text(json.dumps(history + [result], indent=1))
print("calibration:", json.dumps(result))
if abs(result["change"]) > 0.05:
    sys.exit("G16's step 0 runs more than 5% away from G36's under this driver: not starting")
EOF
}

recon_run() {  # recon_run <run> <docker run args...>: nvidia-smi every second into <run>/smi.jsonl while it runs
  local run=$1 name client sampler load rc pid=0 provenance=${RECON_PROVENANCE:-'{}'}
  shift
  name=recon-$(basename "$run")-$$
  mkdir -p "$run"
  touch "$run/.sampling"
  "$PY" - "$run/smi.jsonl" "$run/.sampling" <<'EOF' &
import json, os, subprocess, sys, time
path, flag = sys.argv[1], sys.argv[2]

def smi(*query):
    return subprocess.run(["nvidia-smi", *query, "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()

with open(path, "w") as out:
    while os.path.exists(flag):
        began = time.time()
        out.write(json.dumps({"t": began, "apps": smi("--query-compute-apps=pid,process_name,used_memory").splitlines(),
                              "gpu": smi("--query-gpu=utilization.gpu,memory.used,clocks.sm,power.draw")}) + "\n")
        out.flush()
        time.sleep(max(0.0, 1.0 - (time.time() - began)))
EOF
  sampler=$!
  load=$(cat /proc/loadavg)
  docker run --rm --name "$name" "$@" > "$run/container.log" 2>&1 &
  client=$!
  while kill -0 "$client" 2> /dev/null; do  # without --pid=host the container's PID 1 is its process on the host
    pid=$(docker inspect -f '{{.State.Pid}}' "$name" 2> /dev/null)
    [[ $pid =~ ^[1-9][0-9]*$ ]] && break
    pid=0
    sleep 0.2
  done
  wait "$client"
  rc=$?
  rm -f "$run/.sampling"
  wait "$sampler"
  "$PY" - "$run" "$rc" "${pid:-0}" "$load" "$RECON_IMAGE" "$provenance" <<'EOF'
import json, subprocess, sys, time
from pathlib import Path
run, rc, pid, load, image, provenance = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), *sys.argv[4:]

def output(*command):
    return subprocess.run(command, capture_output=True, text=True).stdout.strip()

foreign = {line for row in map(json.loads, (run / "smi.jsonl").read_text().splitlines()) for line in row["apps"]
           if line.split(",")[0].strip().isdigit() and int(line.split(",")[0]) != pid}
path = run / "meta.json"
meta = json.loads(path.read_text()) if path.exists() else {}
meta["host"] = {"exit_code": rc, "container_pid": pid, "foreign_procs": sorted(foreign), "contaminated": bool(foreign),
                "commit": output("git", "rev-parse", "HEAD"), "dirty": bool(output("git", "status", "--porcelain")),
                "image": output("docker", "image", "inspect", "--format", "{{.Id}}", image),
                "gpu": output("nvidia-smi", "--query-gpu=name,driver_version,clocks.sm,clocks.max.sm,"
                              "clocks.applications.graphics", "--format=csv,noheader"),
                "loadavg_start": load, "loadavg_end": Path("/proc/loadavg").read_text().strip(),
                "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **json.loads(provenance)}
path.write_text(json.dumps(meta, indent=1))
EOF
  return "$rc"
}

recon_measure() {  # recon_measure <run> <docker run args...>: resumable; exit 3 from the container stops the runner
  local run=$1 key=${1//\//_} state rc
  while :; do
    state=$("$PY" -c 'import json, sys; host = json.load(open(sys.argv[1])).get("host", {})
print("failed" if host.get("exit_code") != 0 else "contaminated" if host["contaminated"] else "clean")' \
            "$run/meta.json" 2> /dev/null || echo absent)
    case $state in
      clean) return 0 ;;
      contaminated)
        if ls "$OUT/_redo" | grep -q "^${key}_contaminated_"; then
          echo "$run: contaminated twice; kept and marked, not rerun"
          return 0
        fi
        mv "$run" "$OUT/_redo/${key}_contaminated_$(date +%s)" ;;
      *) [ -e "$run" ] && mv "$run" "$OUT/_aborted/${key}_$(date +%s)" ;;
    esac
    awk '{ exit !($1 >= 8) }' /proc/loadavg && recon_quiet_cpu
    wait_free
    recon_run "$@"
    rc=$?
    [ "$rc" = 3 ] && { echo "$run: a bug check failed (exit 3); read $run/container.log"; exit 3; }
    [ "$rc" = 0 ] || { echo "$run: the container exited $rc; read $run/container.log"; exit 1; }
  done
}
