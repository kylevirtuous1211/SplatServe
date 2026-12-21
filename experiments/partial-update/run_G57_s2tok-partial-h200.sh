#!/usr/bin/env bash
# G57 (LOG.md). Does G55's result hold on another card, and what are k = 2000 and a 16000-token memory worth? G55's
# harness and arms on one nano4 H200 per job. Exploratory lane.
#
# Arms (bench/wholescene_step0.py, 252x252, every 8th photo held out, Final PSNR at the held-out cameras):
#   S-bf16 on the 7 scenes, the H200's own control (its bf16 kernels differ from the Ada's, so G43's numbers are not
#   this card's control); P-1000-<selector> and P-1000-recent on the 7 scenes (G55's replication; <selector> is G55's
#   choice for G56); P-2000-<selector> on the 7 scenes; S-bf16-16k and P-1000-<selector>-16k on bicycle and stump only
#   (the two scenes that pass 4000 tokens at 252x252, G43).
# Bug checks (exit 3): the smoke job runs check-partial on stump (k >= M equals model.step bit for bit on the H200; the
# frozen path) and S-bf16 on stump; the H200's S-bf16 must score within 0.5 dB of G43's (the Ada's) on every scene, or
# the line stops as a bug; every shared asset passes its sha256 on the compute node before the first run.
# Pre-registered reading, fixed before any run: each arm's per-scene delta against the H200's S-bf16; G55 is
# "replicated" when P-1000-<selector>'s median delta has the Ada's sign and lies within 0.1 dB of the Ada's median,
# else "not replicated". Reported: k = 2000's deltas; on bicycle and stump the 16k arm against P-1000-<selector> and the
# ratio of their median time per step on the H200 (prediction <= 1.15); H200 times are not compared with the Ada's and
# are not a capacity.
# Revised in plan mode on 2026-12-20, after G55 chose random (the arms above were written for attn or recent):
#   arms, 7 scenes: S-bf16, P-1000-random-s0, P-1000-random-s1, P-1000-attn, P-1000-recent, P-2000-random-s0,
#   P-2000-random-s1; bicycle and stump: S-bf16-16k, P-1000-random-16k-s0, P-1000-random-16k-s1 (55 runs). Random is
#   always the mean of its two seeds, as in G55.
#   "Replicated" as registered, against Ada's +0.081 dB: the same sign and within 0.1 dB, each condition reported.
#   Secondary, added: on the H200 attn minus random has a paired median < 0 with random ahead in at least 4 of 7 scenes
#   (G55's refutation of H2 replicated). Prediction: both hold.
# nano4 (skill nano4): built here from the docker image (sif), staged to /work/<user>/splatserve/_shared (SIF, S2Tok
# source, weights, the 7 scenes' images_4), the job tree under /home|/work/<user>/splatserve/g57-partial-quality;
# partition 8gpus, 1 GPU, 12 CPUs; smoke 30 min, main 2 array tasks of 1 h; account $G57_ACCOUNT; at most 2 GPUs at a
# time and 8 GPU hours in all. The outputs come back here, sha256-checked, and are scored here with G43's scorer
# (recosplat image) outside the Ada's timing blocks. delete_after_utc: the job tree 2026-12-21T12:00:00Z (deleted once
# fetched and checked), _shared 2026-12-27T12:00:00Z.
#
# Usage (G57_NANO_USER and G57_ACCOUNT set; the nano4 socket open):
#   sif | stage | submit smoke | fetch | score | submit main | fetch | score | metrics | clean
set -u
cd "$(dirname "$0")/../.."
ROOT=$PWD
PY=python3
OUT=$(realpath -m "${G57_OUT:-outputs/partial-update/G57}")
G43=$(realpath -m "${G43_OUT:-outputs/stateful-recon/G43}")
G55=$(realpath -m "${G55_OUT:-outputs/partial-update/G55}")
DATA=$(realpath -m "${MIPNERF360:-$HOME/datasets/mipnerf360/360_v2}")
SCENES="bicycle bonsai counter garden kitchen room stump"
MANIFEST=$OUT/nano4/job.yaml
JOB=g57-partial-quality
U=${G57_NANO_USER:-}
NANO_HOME=/home/$U/splatserve/$JOB
NANO_WORK=/work/$U/splatserve/$JOB
NANO_SHARED=/work/$U/splatserve/_shared
DELETE_JOB=2026-12-21T12:00:00Z
DELETE_SHARED=2026-12-27T12:00:00Z
S2TOK_COMMIT=96e8f5885bc3ed9e4f5c5ffb2c66523d92447132
IMAGE=s2tok:96e8f58
SIF=s2tok-96e8f58.sif
R_S2TOK=$NANO_SHARED/s2tok-96e8f58
R_WEIGHTS=$NANO_SHARED/weights
R_DATA=$NANO_SHARED/data/mipnerf360
R_SUMS=manifests/$JOB.sha256
RSYNC=(rsync -a --partial-dir=.rsync-partial -e "ssh -o BatchMode=yes")
APPTAINER_IMAGE=ghcr.io/apptainer/apptainer@sha256:9b1a5f6ec94c898708982d0b353b0ffe3c12c8667654b7731ec3ac80814d74f6

die() { echo "$*"; exit 1; }
now() { date -u +%FT%TZ; }
nano() { ssh -o BatchMode=yes nano4 "$@"; }
need_socket() { ssh -O check nano4 2> /dev/null || die "the nano4 socket is not connected (OTP needed): the G57 line waits"; }
sif_sha() { cut -d' ' -f1 "$OUT/sif/$SIF.sha256"; }
r_sif() { echo "$NANO_SHARED/containers/s2tok-96e8f58-$(sif_sha | cut -c1-12).sif"; }
selector() {
  local s
  s=$("$PY" -c 'import json, sys; print(json.load(open(sys.argv[1])).get("G56_selector") or "")' "$G55/summary.json" 2> /dev/null)
  [ "$s" = random ] || die "G55's selector is \"$s\": the revised G57 is registered for random only"
  echo "$s"
}
pairs() {  # the (arm, scene) list, one per line
  local scene arm
  selector > /dev/null || exit 1
  for scene in $SCENES; do
    for arm in S-bf16 P-1000-random-s0 P-1000-random-s1 P-1000-attn P-1000-recent P-2000-random-s0 P-2000-random-s1; do
      echo "$arm $scene"
    done
  done
  for scene in bicycle stump; do
    for arm in S-bf16-16k P-1000-random-16k-s0 P-1000-random-16k-s1; do echo "$arm $scene"; done
  done
}
manifest() {  # manifest <python statements on data>
  mkdir -p "$OUT/nano4"
  "$PY" - "$MANIFEST" "$1" <<'EOF'
import json, sys
from pathlib import Path
path = Path(sys.argv[1])
data = json.loads(path.read_text()) if path.exists() else {"slurm_jobs": [], "cost": []}
exec(sys.argv[2])
path.write_text(json.dumps(data, indent=1) + "\n")
EOF
  nano "mkdir -p $NANO_HOME/manifests && cat > $NANO_HOME/manifests/job.yaml" < "$MANIFEST" || die "could not write job.yaml on nano4"
}

build_sif() {
  mkdir -p "$OUT/sif"
  [ -f "$OUT/sif/$SIF.sha256" ] && { echo "built: $(cat "$OUT/sif/$SIF.sha256")"; return; }
  [ -f "$OUT/sif/s2tok.tar" ] || nice -n 19 docker save "$IMAGE" -o "$OUT/sif/s2tok.tar" || die "docker save failed"
  docker image inspect "$IMAGE" --format '{{.Id}}' > "$OUT/sif/image-id"
  docker run --rm --cpus 8 --user "$(id -u):$(id -g)" -e HOME=/w/tmp -e APPTAINER_TMPDIR=/w/tmp \
    -e APPTAINER_CACHEDIR=/w/tmp/cache -v /etc/passwd:/etc/passwd:ro -v /etc/group:/etc/group:ro -v "$OUT/sif":/w \
    "$APPTAINER_IMAGE" nice -n 19 apptainer build /w/"$SIF" docker-archive:///w/s2tok.tar || die "apptainer build failed"
  rm -rf "$OUT/sif/s2tok.tar" "$OUT/sif/tmp"
  (cd "$OUT/sif" && sha256sum "$SIF" > "$SIF.sha256")
  echo "built $(du -h "$OUT/sif/$SIF" | cut -f1): $(cat "$OUT/sif/$SIF.sha256")"
}

stage() {
  local staging quota scene
  need_socket
  [[ ${G57_ACCOUNT:-} =~ ^[A-Za-z0-9]+$ ]] || die "set G57_ACCOUNT to the approved NCHC project"
  git diff --quiet HEAD -- || die "the working tree has tracked changes: commit them first"
  [ "$(git -C third_party/S2Tok rev-parse HEAD)" = "$S2TOK_COMMIT" ] || die "third_party/S2Tok is not at $S2TOK_COMMIT"
  (cd third_party/weights && grep '  s2tok/s2tok_252.pt$' SHA256SUMS | sha256sum -c --quiet) || die "the weights fail their sha256"
  (cd "$OUT/sif" && sha256sum -c --quiet "$SIF.sha256") || die "the SIF fails its sha256: run sif"
  quota=$(nano "df -BG --output=used,avail /home/$U /work/$U") || die "df on nano4 failed"
  echo "nano4 /home then /work:" $quota
  awk 'NR == 3 { gsub("G", ""); exit !($2 + 0 >= 230) }' <<< "$quota" || die "/work has less than 230 GB free: not staging"
  staging=$(mktemp -d)
  trap "rm -rf '$staging'" EXIT
  mkdir -p "$staging/code"
  git archive HEAD | tar -x -C "$staging/code"
  printf '{"commit": "%s", "dirty": false, "s2tok_commit": "%s", "sif_sha256": "%s"}\n' "$(git rev-parse HEAD)" \
    "$S2TOK_COMMIT" "$(sif_sha)" > "$staging/code/G57_PROVENANCE.json"
  (cd "$staging/code" && find . -type f -print0 | sort -z | xargs -0 sha256sum) > "$staging/code.sha256"
  {
    echo "$(sif_sha)  containers/$(basename "$(r_sif)")"
    (cd third_party/S2Tok && find . -path ./.git -prune -o -type f -print0 | sort -z | xargs -0 sha256sum) | sed "s|  \./|  s2tok-96e8f58/|"
    (cd third_party/weights && sha256sum s2tok/s2tok_252.pt) | sed 's|  |  weights/|'
    for scene in $SCENES; do (cd "$DATA" && sha256sum "$scene"/images_4/*) | sed 's|  |  data/mipnerf360/|'; done
  } > "$staging/shared.sha256"
  nano "mkdir -p $NANO_HOME/sbatch $NANO_WORK/outputs $NANO_WORK/logs $NANO_WORK/tmp $NANO_SHARED/containers \
    $R_WEIGHTS/s2tok $R_DATA $NANO_SHARED/manifests" || die "mkdir on nano4 failed"
  manifest "data.update(owner='$U', project='splatserve', job='$JOB', created_at_utc=data.get('created_at_utc', '$(now)'),
source_commit='$(git rev-parse HEAD)', delete_after_utc='$DELETE_JOB',
paths={'home': '$NANO_HOME', 'work': '$NANO_WORK', 'shared': '$NANO_SHARED'},
config={'runner': 'experiments/partial-update/run_G57_s2tok-partial-h200.sh', 'account': '$G57_ACCOUNT', 'partition': '8gpus',
 'gpus': 1, 'cpus': 12, 'mem': '100G', 'time_limit': {'smoke': '00:30:00', 'main': '01:00:00 x 2 array tasks'},
 'caps': {'gpus_at_a_time': 2, 'gpu_hours_total': 8}},
containers={'s2tok': {'sif': '$(r_sif)', 'sha256': '$(sif_sha)', 'docker_image_id': '$(cat "$OUT/sif/image-id")'}},
inputs={'s2tok_commit': '$S2TOK_COMMIT', 'weights': 's2tok/s2tok_252.pt', 'scenes': '$SCENES'.split(),
 'sha256_manifest': '$NANO_SHARED/$R_SUMS'},
shared_assets={'root': '$NANO_SHARED', 'delete_after_utc': '$DELETE_SHARED', 'referenced_by': ['$JOB']},
archive_status=data.get('archive_status', 'not started'))"
  "${RSYNC[@]}" "$staging/code/" "nano4:$NANO_HOME/code/" &&
  "${RSYNC[@]}" "$staging/code.sha256" "nano4:$NANO_HOME/manifests/code.sha256" &&
  "${RSYNC[@]}" --ignore-existing "$OUT/sif/$SIF" "nano4:$(r_sif)" &&
  "${RSYNC[@]}" --ignore-existing --exclude /.git third_party/S2Tok/ "nano4:$R_S2TOK/" &&
  "${RSYNC[@]}" --ignore-existing "$(realpath third_party/weights/s2tok/s2tok_252.pt)" "nano4:$R_WEIGHTS/s2tok/s2tok_252.pt" &&
  (cd "$DATA" && "${RSYNC[@]}" --ignore-existing --relative $(for s in $SCENES; do echo "$s/images_4"; done) "nano4:$R_DATA/") &&
  "${RSYNC[@]}" "$staging/shared.sha256" "nano4:$NANO_SHARED/$R_SUMS" || die "rsync to nano4 failed"
  nano "cd $NANO_HOME/code && sha256sum -c --quiet ../manifests/code.sha256" || die "a staged code file fails its sha256 on nano4"
  manifest "data.update(staged_utc='$(now)', staged_code_verified=True)"
  echo "staged $(git rev-parse --short HEAD); $(wc -l < "$staging/shared.sha256") shared files, checked by each job on its node"
}

submit() {  # submit smoke|main
  local phase=$1 limit=00:30:00 array="" script id test
  need_socket
  [ "$phase" = main ] && { limit=01:00:00 array="#SBATCH --array=0-1%2"; }
  if [ "$phase" = main ]; then
    "$PY" -c 'import json, sys; sys.exit(0 if json.load(open(sys.argv[1])).get("smoke_ok") else 1)' "$OUT/metrics.json" 2> /dev/null ||
      die "the smoke job has not passed here (fetch, score, metrics)"
  fi
  nano "squeue -u $U -h -o '%j'" | grep -q '^g57-' && die "a G57 job is already queued or running"
  if [ "$phase" = main ]; then
    pairs > "$OUT/pairs.txt" || exit 1
    "${RSYNC[@]}" "$OUT/pairs.txt" "nano4:$NANO_WORK/outputs/pairs.txt" || die "could not upload the arm list"
  fi
  script=$OUT/nano4/g57-$phase.sbatch
  cat > "$script" <<EOF
#!/bin/bash
#SBATCH -J g57-$phase
#SBATCH -A ${G57_ACCOUNT:?}
#SBATCH -p 8gpus
#SBATCH --gpus-per-node=1
#SBATCH -c 12
#SBATCH --mem=100G
#SBATCH -t $limit
#SBATCH -o $NANO_WORK/logs/%x-%A_%a.out
$array
export TMPDIR=$NANO_WORK/tmp APPTAINER_CACHEDIR=$NANO_WORK/tmp/apptainer APPTAINER_TMPDIR=$NANO_WORK/tmp G57_NANO_USER=$U
export G57_OUT=$NANO_WORK/outputs
cd $NANO_HOME/code || exit 1
exec bash experiments/partial-update/run_G57_s2tok-partial-h200.sh node $phase
EOF
  nano "cat > $NANO_HOME/sbatch/g57-$phase.sbatch" < "$script" || die "could not write the sbatch script"
  test=$(nano "sbatch --test-only $NANO_HOME/sbatch/g57-$phase.sbatch" 2>&1)
  echo "test-only: $test"
  grep -qi "error" <<< "$test" && die "sbatch --test-only refused the job"
  echo "balance before: $(nano "wallet $G57_ACCOUNT" | grep -o 'SU_BALANCE: [0-9.]*')"
  id=$(nano "sbatch --parsable $NANO_HOME/sbatch/g57-$phase.sbatch") || die "sbatch failed"
  [[ $id =~ ^[0-9]+ ]] || die "sbatch returned no job ID: $id"
  manifest "data['slurm_jobs'].append({'id': '${id%%;*}', 'phase': '$phase', 'submitted_utc': '$(now)'})"
  echo "submitted $phase as job ${id%%;*}"
}

node() {  # node smoke|main: inside the Slurm job
  local phase=$1 gpu apptainer prov list i=0 arm scene run rc
  [ -n "${SLURM_JOB_ID:-}" ] || die "node runs inside the G57 Slurm job"
  apptainer=$(command -v apptainer || command -v singularity) || die "$(hostname) has no apptainer"
  gpu=$(nvidia-smi --query-gpu=uuid --format=csv,noheader | head -1)
  [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || die "the job's GPU is busy"
  (cd "$NANO_SHARED" && sha256sum -c --quiet "$R_SUMS") || { echo "a shared asset fails its sha256"; exit 3; }
  prov=$(cat G57_PROVENANCE.json)
  run_one() {  # run_one <out dir> <wholescene_step0.py arguments...>
    local dir=$1 began
    shift
    mkdir -p "$dir"
    began=$(now)
    "$apptainer" exec --nv -c --cleanenv --env "HOME=/tmp,PYTHONPATH=$R_S2TOK,CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}" \
      -B "$NANO_HOME/code:$NANO_HOME/code:ro" -B "$R_S2TOK:$R_S2TOK:ro" -B "$R_WEIGHTS:$R_WEIGHTS:ro" -B "$R_DATA:$R_DATA:ro" \
      -B "$NANO_WORK/outputs:$NANO_WORK/outputs" --pwd "$NANO_HOME/code" "$(r_sif_node)" \
      python -B bench/wholescene_step0.py "$@" > "$dir/container.log" 2>&1
    rc=$?
    python3 - "$dir/meta.json" "$rc" "$gpu" "$began" "$prov" <<'PYEOF'
import json, os, subprocess, sys, time
from pathlib import Path
path, rc, gpu, began, prov = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4], json.loads(sys.argv[5])
meta = json.loads(path.read_text()) if path.exists() else {}
smi = lambda q: subprocess.run(["nvidia-smi", "-i", gpu, f"--query-{q}", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
meta["host"] = {"exit_code": rc, "where": "nano4", "node": os.uname().nodename, "slurm_job": os.environ.get("SLURM_JOB_ID"),
                "array_task": os.environ.get("SLURM_ARRAY_TASK_ID"), "gpu_uuid": gpu,
                "gpu": smi("gpu=name,driver_version,clocks.max.sm"), "other_procs": smi("compute-apps=pid"),
                "contaminated": False, "started_utc": began, "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **prov}
path.write_text(json.dumps(meta, indent=1))
PYEOF
    [ "$rc" = 3 ] && { echo "$dir: a bug check failed (exit 3)"; exit 3; }
    [ "$rc" = 0 ] || die "$dir: exit $rc"
  }
  r_sif_node() { ls "$NANO_SHARED"/containers/s2tok-96e8f58-*.sif | head -1; }
  if [ "$phase" = smoke ]; then
    run_one "$G57_OUT/checks/partial" check-partial "$R_DATA/stump" "$G57_OUT/checks/partial" "$R_WEIGHTS"
    grep -q CHECKS_OK "$G57_OUT/checks/partial/container.log" || { echo "check-partial did not pass on the H200"; exit 3; }
    run_one "$G57_OUT/runs/S-bf16/stump_r1" run S-bf16 "$R_DATA/stump" "$G57_OUT/runs/S-bf16/stump_r1" "$R_WEIGHTS"
    return
  fi
  [ -s "$G57_OUT/pairs.txt" ] || die "no arm list (submit main uploads it)"
  while read -r arm scene; do
    i=$((i + 1))
    [ $(( i % 2 )) = "${SLURM_ARRAY_TASK_ID:-0}" ] || continue
    run=$G57_OUT/runs/$arm/${scene}_r1
    python3 -c 'import json, sys; sys.exit(0 if json.load(open(sys.argv[1]))["host"]["exit_code"] == 0 else 1)' "$run/meta.json" 2> /dev/null && continue
    [ -e "$run" ] && mv "$run" "$G57_OUT/_aborted_${arm}_${scene}_$(date +%s)"
    echo "$(now) $arm $scene"
    run_one "$run" run "$arm" "$R_DATA/$scene" "$run" "$R_WEIGHTS"
  done < "$G57_OUT/pairs.txt"
}

fetch() {
  local ids acct
  need_socket
  ids=$("$PY" -c 'import json, sys; print(",".join(j["id"] for j in json.load(open(sys.argv[1]))["slurm_jobs"]))' "$MANIFEST")
  acct=$(nano "sacct -X -n -P -j $ids --format=JobID,JobName,Partition,State,ExitCode,Elapsed,ElapsedRaw,Timelimit,Submit,Start,NodeList,AllocTRES") || die "sacct failed"
  echo "$acct"
  grep -qE '\|(PENDING|RUNNING|REQUEUED|SUSPENDED|CONFIGURING|COMPLETING)\|' <<< "$acct" && die "a G57 job has not ended: fetch later"
  nano "cd $NANO_WORK && find outputs logs -type f -print0 | sort -z | xargs -0 -r sha256sum > fetch.sha256" || die "listing on nano4 failed"
  mkdir -p "$OUT/nano4/logs"
  "${RSYNC[@]}" "nano4:$NANO_WORK/outputs/" "$OUT/" && "${RSYNC[@]}" "nano4:$NANO_WORK/logs/" "$OUT/nano4/logs/" &&
  "${RSYNC[@]}" "nano4:$NANO_WORK/fetch.sha256" "$OUT/nano4/fetch.sha256" || die "rsync from nano4 failed"
  sed -e 's|  outputs/|  |' -e 's|  logs/|  nano4/logs/|' "$OUT/nano4/fetch.sha256" | (cd "$OUT" && sha256sum -c --quiet) ||
    die "a fetched file fails its sha256"
  manifest "
import re
cost = []
for line in '''$acct'''.splitlines():
    job, name, part, state, code, elapsed, raw, limit, submit, start, node, tres = line.split('|')
    gpus = int((re.search(r'gres/gpu(?::[^=,]*)?=(\d+)', tres) or [0, 1])[1])
    cost.append({'account': '${G57_ACCOUNT:-}', 'job_id': job, 'name': name, 'partition': part, 'state': state,
                 'elapsed': elapsed, 'node': node, 'gpu_hours': round(gpus * int(raw) / 3600, 4),
                 'su': round(60 * gpus * int(raw) / 3600, 2), 'alloc_tres': tres})
data['cost'] = cost
data['cost_total'] = {'gpu_hours': round(sum(c['gpu_hours'] for c in cost), 4), 'su': round(sum(c['su'] for c in cost), 2)}
data['archive_status'] = 'fetched and sha256-checked at $(now); nano4 job tree not yet deleted'
print(json.dumps(data['cost_total']))"
  echo "fetched into $OUT"
}

score() {
  . bench/sweep_lib.sh
  wait_free
  docker run --rm --gpus all --network none --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$ROOT/bench:$ROOT/bench:ro" \
    -v "$DATA:$DATA:ro" -v "$OUT/runs:$OUT/runs" -e PYTHONPATH="$(realpath -m third_party/ReCoSplat)" \
    -v "$(realpath -m third_party/ReCoSplat):$(realpath -m third_party/ReCoSplat):ro" -w "$(realpath -m third_party/ReCoSplat)" \
    recosplat:2aed81e python -B "$ROOT/bench/wholescene_step0.py" metrics "$OUT/runs" "$DATA" > "$OUT/score.log" 2>&1 ||
    die "scoring failed: read $OUT/score.log"
}

report() {
  "$PY" - "$OUT" "$G43" "$G55" <<'EOF'
import json, statistics, sys
from pathlib import Path
out, g43, g55 = (Path(p) for p in sys.argv[1:4])
runs = json.loads((out / "runs/metrics.json").read_text())["runs"] if (out / "runs/metrics.json").exists() else {}
ada = json.loads((g43 / "metrics.json").read_text())["arms"]["S-bf16"]["Q_by_scene"]
summary = json.loads((g55 / "summary.json").read_text())
sel = summary["G56_selector"]
control = {s: runs[f"S-bf16/{s}"]["final"] for s in ada if f"S-bf16/{s}" in runs}
m = {"selector": sel, "h200_S-bf16": control, "h200_minus_ada": {s: control[s] - ada[s] for s in control}}
m["smoke_ok"] = "stump" in control and abs(m["h200_minus_ada"]["stump"]) <= 0.5 and \
    "CHECKS_OK" in (out / "checks/partial/container.log").read_text()
m["cross_card_ok"] = all(abs(v) <= 0.5 for v in m["h200_minus_ada"].values())
steps = lambda arm, s: [json.loads(l)["t_ms"] for l in (out / f"runs/{arm}/{s}_r1/steps.jsonl").read_text().splitlines()]
final = lambda arm, s: runs[f"{arm}/{s}"]["final"] if f"{arm}/{s}" in runs else None


def q(arm, s):  # random arms are the mean of their two seeds
    if "random" not in arm:
        return final(arm, s)
    pair = [final(f"{arm}-s{i}", s) for i in (0, 1)]
    return None if None in pair else sum(pair) / 2


for arm in ("P-1000-random", "P-1000-attn", "P-1000-recent", "P-2000-random", "S-bf16-16k", "P-1000-random-16k"):
    d = {s: q(arm, s) - control[s] for s in control if q(arm, s) is not None}
    m[arm] = {"delta_by_scene": d, "median": statistics.median(d.values()) if d else None}
g55_arms = summary["arms"]
ada_random = {s: (g55_arms["P-1000-random-s0"]["delta_by_scene"][s] + g55_arms["P-1000-random-s1"]["delta_by_scene"][s]) / 2
              for s in g55_arms["P-1000-attn"]["delta_by_scene"]}
ada_median = statistics.median(ada_random.values())
h = m["P-1000-random"]["median"]
if h is not None and len(m["P-1000-random"]["delta_by_scene"]) == 7:
    m["ada_random_median"] = ada_median
    m["same_sign"] = (h >= 0) == (ada_median >= 0)
    m["within_0.1"] = abs(h - ada_median) <= 0.1
    m["replicated"] = m["same_sign"] and m["within_0.1"]
    if len(m["P-1000-attn"]["delta_by_scene"]) == 7:
        d = {s: q("P-1000-attn", s) - q("P-1000-random", s) for s in control}
        m["attn_minus_random"] = {"by_scene": d, "median": statistics.median(d.values()),
                                  "random_ahead": sum(v < 0 for v in d.values())}
        m["H2_refutation_replicated"] = m["attn_minus_random"]["median"] < 0 and m["attn_minus_random"]["random_ahead"] >= 4
if all(q(a, s) is not None for a in ("P-1000-random-16k", "P-1000-random") for s in ("bicycle", "stump")):
    m["16k_vs_4k"] = {s: q("P-1000-random-16k", s) - q("P-1000-random", s) for s in ("bicycle", "stump")}
    m["16k_time_ratio"] = {s: statistics.median(steps("P-1000-random-16k-s0", s) + steps("P-1000-random-16k-s1", s))
                           / statistics.median(steps("P-1000-random-s0", s) + steps("P-1000-random-s1", s))
                           for s in ("bicycle", "stump")}
print(json.dumps({k: v for k, v in m.items()}, indent=1))
(out / "metrics.json").write_text(json.dumps(m, indent=1))
sys.exit(3 if control and not m["cross_card_ok"] else 0)
EOF
}

clean() {
  need_socket
  nano "squeue -u $U -h -o '%j'" | grep -q '^g57-' && die "a G57 job is still queued or running"
  nano "for d in $NANO_HOME $NANO_WORK; do [ \"\$(realpath -m \$d)\" = \"\$d\" ] && case \$d in */splatserve/$JOB) rm -rf -- \"\$d\" ;; *) exit 1 ;; esac; done" ||
    die "refused to delete: a path did not match"
  "$PY" - "$MANIFEST" "$(now)" <<'EOF'
import json, sys
from pathlib import Path
path = Path(sys.argv[1]); data = json.loads(path.read_text())
data["archive_status"] = f"outputs fetched and checked; nano4 job tree deleted {sys.argv[2]}; _shared kept until {data['shared_assets']['delete_after_utc']}"
path.write_text(json.dumps(data, indent=1) + "\n")
EOF
  echo "deleted $NANO_HOME and $NANO_WORK"
}

case ${1:-} in
  stage|submit|fetch|node|clean) [[ $U =~ ^[a-z_][a-z0-9_-]*$ ]] || die "set G57_NANO_USER" ;;
esac
case ${1:-} in
  sif) build_sif ;;
  stage) stage ;;
  submit) submit "${2:?smoke or main}" ;;
  node) node "${2:?smoke or main}" ;;
  fetch) fetch ;;
  score) score ;;
  metrics) report ;;
  clean) clean ;;
  *) echo "usage: $0 sif|stage|submit smoke|submit main|node|fetch|score|metrics|clean"; exit 2 ;;
esac
