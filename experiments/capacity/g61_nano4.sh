# Sourced by experiments/capacity/run_G61_novelty-gate.sh, from the repository root: G61's offline quality arms on
# nano4 (bench/wholescene_step0.py, S-bf16 against S-bf16-h3, S-bf16-h3-gate and S-bf16-gate4 on the 7 scenes), after
# G57's runner (experiments/partial-update/run_G57_s2tok-partial-h200.sh). It defines
#   stage | submit smoke|main | node smoke|main | fetch | score | clean | report_offline
# G61_NANO_USER and G61_ACCOUNT name the nano4 user and the NCHC project; stage, submit, fetch and clean need the nano4
# socket. The SIF is G57's, already in nano4's _shared (its sha256 read from G57's outputs); S2Tok's source, the weights
# and the scenes are G57's copies there too. The job tree is g61-novelty-gate. Every job counts against 60 SU for G61 at
# its time limit, and all running and pending jobs of the user against 2 GPUs. Outputs come back to
# outputs/capacity/G61/offline (G61_OFFLINE_OUT overrides it; the jobs set it to their tree).

N4_OUT=${G61_OFFLINE_OUT:-$(realpath -m outputs/capacity/G61/offline)}
N4_DATA=$(realpath -m "${MIPNERF360:-$HOME/datasets/mipnerf360/360_v2}")
N4_G57_SIF=outputs/partial-update/G57/sif
N4_G57_RUNS=outputs/partial-update/G57/runs
N4_SCENES="bicycle bonsai counter garden kitchen room stump"
N4_ARMS="S-bf16 S-bf16-h3 S-bf16-h3-gate S-bf16-gate4"
N4_MANIFEST=$N4_OUT/nano4/job.yaml
N4_JOB=g61-novelty-gate
N4_U=${G61_NANO_USER:-}
N4_HOME=/home/$N4_U/splatserve/$N4_JOB
N4_WORK=/work/$N4_U/splatserve/$N4_JOB
N4_SHARED=/work/$N4_U/splatserve/_shared
N4_DELETE_JOB=2026-12-21T12:00:00Z
N4_DELETE_SHARED=2026-12-27T12:00:00Z
N4_S2TOK_COMMIT=96e8f5885bc3ed9e4f5c5ffb2c66523d92447132
N4_R_S2TOK=$N4_SHARED/s2tok-96e8f58
N4_R_WEIGHTS=$N4_SHARED/weights
N4_R_DATA=$N4_SHARED/data/mipnerf360
N4_R_SUMS=manifests/$N4_JOB.sha256
N4_SU_CAP=60
N4_GPU_CAP=2
N4_MINUTES_SMOKE=30
N4_MINUTES_MAIN=25  # 2 tasks at 25 min is 50 SU: with the smoke's cost it stays under the 60 SU cap
N4_RSYNC=(rsync -a --partial-dir=.rsync-partial -e "ssh -o BatchMode=yes")

declare -F die > /dev/null || die() { echo "$*"; exit 1; }
declare -F now > /dev/null || now() { date -u +%FT%TZ; }
n4_ssh() { ssh -o BatchMode=yes nano4 "$@"; }
n4_socket() { ssh -O check nano4 2> /dev/null || die "the nano4 socket is not connected (OTP needed): G61's offline line waits"; }
n4_user() { [[ $N4_U =~ ^[a-z_][a-z0-9_-]*$ ]] || die "set G61_NANO_USER"; }
n4_account() { [[ ${G61_ACCOUNT:-} =~ ^[A-Za-z0-9]+$ ]] || die "set G61_ACCOUNT to the approved NCHC project"; }
n4_sif_sha() { cut -d' ' -f1 "$N4_G57_SIF/s2tok-96e8f58.sif.sha256"; }
n4_sif() { echo "$N4_SHARED/containers/s2tok-96e8f58-$(n4_sif_sha | cut -c1-12).sif"; }

n4_pairs() {  # arm, scene, array task: a scene's S-bf16 and S-bf16-h3-gate share a task, so a GPU, for the bitwise check
  local scene arm
  for scene in $N4_SCENES; do
    for arm in $N4_ARMS; do echo "$arm $scene $([ "$arm" = S-bf16-h3 ] && echo 1 || echo 0)"; done
  done
}

n4_gpus() {  # squeue lines "name|nodes|tres per job|tres per node" on stdin: their GPUs, per job, else per node, else 1 a node
  awk -F'|' 'function gpus(s) { if (!match(s, /gpu(:[A-Za-z0-9_.-]+)?[:=][0-9]+/)) return -1
                                s = substr(s, RSTART, RLENGTH); sub(/.*[:=]/, "", s); return s + 0 }
             { job = gpus($3); node = gpus($4); total += job >= 0 ? job : (node >= 0 ? node : 1) * $2 } END { print total + 0 }'
}

n4_budget() {  # n4_budget <GPU hours asked>: G61's SU spent, plus jobs submitted and not yet fetched, plus this, within the cap
  python3 - "$N4_MANIFEST" "$1" "$N4_SU_CAP" <<'EOF'
import json, sys
from pathlib import Path
path, asked, cap = Path(sys.argv[1]), 60 * float(sys.argv[2]), float(sys.argv[3])
data = json.loads(path.read_text()) if path.exists() else {}
costed = {c["job_id"].split("_")[0] for c in data.get("cost", [])}
spent = data.get("cost_total", {}).get("su", 0)
waiting = sum(j.get("su_requested", 0) for j in data.get("slurm_jobs", []) if j["id"] not in costed)
total = round(spent + waiting + asked, 2)
print(f"G61 nano4: {spent:g} SU spent + {waiting:g} SU submitted, not yet fetched + {asked:g} SU asked = {total:g} of {cap:g}")
sys.exit(0 if total <= cap else 1)
EOF
}

n4_manifest() {  # n4_manifest <python statements on data>
  mkdir -p "$N4_OUT/nano4"
  python3 - "$N4_MANIFEST" "$1" <<'EOF' || die "could not update $N4_MANIFEST"
import json, sys
from pathlib import Path
path = Path(sys.argv[1])
data = json.loads(path.read_text()) if path.exists() else {"slurm_jobs": [], "cost": []}
exec(sys.argv[2])
path.write_text(json.dumps(data, indent=1) + "\n")
EOF
  n4_ssh "mkdir -p $N4_HOME/manifests && cat > $N4_HOME/manifests/job.yaml" < "$N4_MANIFEST" || die "could not write job.yaml on nano4"
}

n4_idle() {  # n4_idle <what waits>: dies while a job of the user named g61-* is queued or running
  local queue
  queue=$(n4_ssh "squeue -u $N4_U -h -o '%j'") || die "squeue on nano4 failed"
  ! grep -q '^g61-' <<< "$queue" || die "a G61 job is queued or running: $1 waits until it ends"
}

n4_smoke_ok() {  # the smoke passed here, on the staged commit or on one whose G61 code is the same
  local smoke staged
  grep -q GATE_CHECKS_OK "$N4_OUT/checks/gate/container.log" 2> /dev/null &&
    smoke=$(python3 -c 'import json, sys
hosts = [json.load(open(p))["host"] for p in sys.argv[1:]]
if any(h["exit_code"] != 0 for h in hosts) or len({h["commit"] for h in hosts}) != 1:
    sys.exit(1)
print(hosts[0]["commit"])' \
      "$N4_OUT/checks/S-bf16/stump_r1/meta.json" "$N4_OUT/checks/gate/meta.json" 2> /dev/null) ||
    { echo "the smoke has not passed here: fetch it first"; return 1; }
  staged=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["staged_commit"])' "$N4_MANIFEST")
  [ "$smoke" = "$staged" ] ||
    git diff --quiet "$smoke" "$staged" -- bench/wholescene_step0.py bench/novelty.py experiments/capacity/g61_nano4.sh 2> /dev/null ||
    { echo "the smoke ran on ${smoke:0:7}, and its G61 code differs from the staged ${staged:0:7}: submit a new smoke"; return 1; }
}

stage() {
  local quota scene weights staging=$N4_OUT/nano4/staging
  n4_user; n4_account; n4_socket
  n4_idle "staging"
  git diff --quiet HEAD -- || die "the working tree has tracked changes: commit them first"
  git show HEAD:bench/wholescene_step0.py | grep -qE '^TAU_OFFLINE = [0-9.]+' || die "TAU_OFFLINE is unset in HEAD: G61's step 0 sets it first"
  [ "$(git -C third_party/S2Tok rev-parse HEAD)" = "$N4_S2TOK_COMMIT" ] || die "third_party/S2Tok is not at $N4_S2TOK_COMMIT"
  weights=$(grep '  s2tok/s2tok_252.pt$' third_party/weights/SHA256SUMS) &&
    (cd third_party/weights && nice -n 19 sha256sum -c --quiet <<< "$weights") || die "the weights fail their sha256"
  [ -s "$N4_G57_SIF/s2tok-96e8f58.sif.sha256" ] || die "no $N4_G57_SIF/s2tok-96e8f58.sif.sha256: G61 uses G57's SIF"
  n4_ssh "test -s $(n4_sif)" || die "$(n4_sif) is not on nano4"
  quota=$(n4_ssh "df -BG --output=used,avail /home/$N4_U /work/$N4_U") || die "df on nano4 failed"
  echo "nano4 /home then /work:" $quota
  awk '{ gsub("G", "") } NR == 2 { home = $1 } NR == 3 { work = $2 } END { exit !(NR == 3 && home < 450 && work >= 210) }' <<< "$quota" ||
    die "nano4: /home has 450 GB or more used, or /work less than 210 GB free: not staging"
  rm -rf "$staging"
  mkdir -p "$staging/code"
  git archive HEAD | tar -x -C "$staging/code"
  printf '{"commit": "%s", "dirty": false, "s2tok_commit": "%s", "sif": "%s", "sif_sha256": "%s"}\n' "$(git rev-parse HEAD)" \
    "$N4_S2TOK_COMMIT" "$(n4_sif)" "$(n4_sif_sha)" > "$staging/code/G61_PROVENANCE.json"
  (cd "$staging/code" && find . -type f -print0 | sort -z | xargs -0 sha256sum) > "$staging/code.sha256"
  {
    echo "$(n4_sif_sha)  containers/$(basename "$(n4_sif)")"
    (cd third_party/S2Tok && find . -path ./.git -prune -o -type f -print0 | sort -z | xargs -0 nice -n 19 sha256sum) | sed "s|  \./|  s2tok-96e8f58/|"
    sed 's|  |  weights/|' <<< "$weights"
    for scene in $N4_SCENES; do (cd "$N4_DATA" && nice -n 19 sha256sum "$scene"/images_4/*) | sed 's|  |  data/mipnerf360/|'; done
  } > "$staging/shared.sha256"
  n4_ssh "mkdir -p $N4_HOME/sbatch $N4_WORK/outputs $N4_WORK/logs $N4_WORK/tmp $N4_R_WEIGHTS/s2tok $N4_R_DATA $N4_SHARED/manifests" ||
    die "mkdir on nano4 failed"
  n4_manifest "data.update(owner='$N4_U', project='splatserve', job='$N4_JOB', created_at_utc=data.get('created_at_utc', '$(now)'),
source_commit='$(git rev-parse HEAD)', delete_after_utc='$N4_DELETE_JOB',
paths={'home': '$N4_HOME', 'work': '$N4_WORK', 'shared': '$N4_SHARED'},
config={'runner': 'experiments/capacity/run_G61_novelty-gate.sh, its nano4 half experiments/capacity/g61_nano4.sh',
 'account': '$G61_ACCOUNT', 'partition': '8gpus', 'gpus': 1, 'cpus': 12, 'mem': '100G',
 'time_limit_min': {'smoke': $N4_MINUTES_SMOKE, 'main': '$N4_MINUTES_MAIN x 2 array tasks'},
 'caps': {'gpus_at_a_time': $N4_GPU_CAP, 'gpus_counted': 'all running and pending jobs of the user', 'su_total': $N4_SU_CAP}},
containers={'s2tok': {'sif': '$(n4_sif)', 'sha256': '$(n4_sif_sha)', 'docker_image_id': '$(cat "$N4_G57_SIF/image-id")',
 'staged_by': 'g57-partial-quality'}},
inputs={'s2tok_commit': '$N4_S2TOK_COMMIT', 'weights': 's2tok/s2tok_252.pt', 'scenes': '$N4_SCENES'.split(),
 'arms': '$N4_ARMS'.split(), 'sha256_manifest': '$N4_SHARED/$N4_R_SUMS'},
shared_assets={'root': '$N4_SHARED', 'delete_after_utc': '$N4_DELETE_SHARED', 'referenced_by': ['g57-partial-quality', '$N4_JOB']},
estimated_bytes={'outputs': 30 * 205 * 10**6, 'logs': 10**6, 'code': $(du -sb "$staging/code" | cut -f1),
 'basis': 'outputs: the 28 main runs and the 2 of the smoke at 0.2 GB a run, the mean of G57 S-bf16 over the 7 scenes'},
archive_status=data.get('archive_status', 'not started'))"
  "${N4_RSYNC[@]}" "$staging/code/" "nano4:$N4_HOME/code/" &&
  "${N4_RSYNC[@]}" "$staging/code.sha256" "nano4:$N4_HOME/manifests/code.sha256" &&
  "${N4_RSYNC[@]}" --ignore-existing --exclude /.git third_party/S2Tok/ "nano4:$N4_R_S2TOK/" &&
  "${N4_RSYNC[@]}" --ignore-existing "$(realpath third_party/weights/s2tok/s2tok_252.pt)" "nano4:$N4_R_WEIGHTS/s2tok/s2tok_252.pt" &&
  (cd "$N4_DATA" && "${N4_RSYNC[@]}" --ignore-existing --relative $(for s in $N4_SCENES; do echo "$s/images_4"; done) "nano4:$N4_R_DATA/") &&
  "${N4_RSYNC[@]}" "$staging/shared.sha256" "nano4:$N4_SHARED/$N4_R_SUMS" || die "rsync to nano4 failed"
  n4_ssh "cd $N4_HOME/code && sha256sum -c --quiet ../manifests/code.sha256" || die "a staged code file fails its sha256 on nano4"
  n4_manifest "data.update(staged_utc='$(now)', staged_code_verified=True, staged_commit='$(git rev-parse HEAD)')"
  echo "staged $(git rev-parse --short HEAD); $(wc -l < "$staging/shared.sha256") shared files, checked by each job on its node"
  rm -rf "$staging"
}

submit() {  # submit smoke|main
  local phase=${1:-} minutes gpus array="" queue in_use script test balance id
  case $phase in
    smoke) minutes=$N4_MINUTES_SMOKE gpus=1 ;;
    main) minutes=$N4_MINUTES_MAIN gpus=2 array="#SBATCH --array=0-1%2" ;;
    *) die "submit smoke|main" ;;
  esac
  n4_user; n4_account; n4_socket
  python3 -c 'import json, sys; sys.exit(0 if json.load(open(sys.argv[1])).get("staged_commit") == sys.argv[2] else 1)' \
    "$N4_MANIFEST" "$(git rev-parse HEAD)" 2> /dev/null || die "the code staged and checked on nano4 is not HEAD: stage first"
  [ "$phase" = smoke ] || n4_smoke_ok || die "refused main: no passed smoke on the staged code"
  queue=$(n4_ssh "squeue -u $N4_U -h -r -t PD,R,CF -O 'Name:64|,NumNodes:8|,tres-per-job:256|,tres-per-node:256'") || die "squeue on nano4 failed"
  grep -q '^g61-' <<< "$queue" && die "a G61 job is already queued or running"
  in_use=$(n4_gpus <<< "$queue")
  [ $((in_use + gpus)) -le $N4_GPU_CAP ] || die "$N4_U's running and pending jobs hold $in_use GPUs: $gpus more passes $N4_GPU_CAP"
  n4_budget "$(awk -v g="$gpus" -v m="$minutes" 'BEGIN { print g * m / 60 }')" || die "refused: G61 could pass $N4_SU_CAP SU"
  if [ "$phase" = main ]; then
    n4_pairs > "$N4_OUT/pairs.txt"
    "${N4_RSYNC[@]}" "$N4_OUT/pairs.txt" "nano4:$N4_WORK/outputs/pairs.txt" || die "could not upload the arm list"
  fi
  script=$N4_OUT/nano4/g61-$phase.sbatch
  cat > "$script" <<EOF
#!/bin/bash
#SBATCH -J g61-$phase
#SBATCH -A $G61_ACCOUNT
#SBATCH -p 8gpus
#SBATCH --gpus-per-node=1
#SBATCH -c 12
#SBATCH --mem=100G
#SBATCH -t $minutes
#SBATCH -o $N4_WORK/logs/%x-%A_%a.out
$array
export TMPDIR=$N4_WORK/tmp APPTAINER_CACHEDIR=$N4_WORK/tmp/apptainer APPTAINER_TMPDIR=$N4_WORK/tmp
export G61_NANO_USER=$N4_U G61_OFFLINE_OUT=$N4_WORK/outputs
cd $N4_HOME/code || exit 1
exec bash -c '. experiments/capacity/g61_nano4.sh && node $phase'
EOF
  n4_ssh "cat > $N4_HOME/sbatch/g61-$phase.sbatch" < "$script" || die "could not write the sbatch script"
  test=$(n4_ssh "sbatch --test-only $N4_HOME/sbatch/g61-$phase.sbatch" 2>&1)
  echo "test-only: $test"
  grep -qi error <<< "$test" && die "sbatch --test-only refused the job"
  balance=$(n4_ssh "wallet $G61_ACCOUNT" | grep -o 'SU_BALANCE: [0-9.]*')
  echo "balance before: $balance"
  id=$(n4_ssh "sbatch --parsable $N4_HOME/sbatch/g61-$phase.sbatch") || die "sbatch failed"
  [[ $id =~ ^[0-9]+ ]] || die "sbatch returned no job ID: $id"
  n4_manifest "data['slurm_jobs'].append({'id': '${id%%;*}', 'phase': '$phase', 'submitted_utc': '$(now)', 'gpus': $gpus,
 'time_limit_min': $minutes, 'gpu_hours_requested': round($gpus * $minutes / 60, 4), 'su_requested': round($gpus * $minutes, 2),
 'balance_before': '$balance', 'gpus_in_use_before': $in_use})"
  echo "submitted $phase as job ${id%%;*}"
}

n4_run() {  # n4_run <out dir> <wholescene_step0.py arguments...>: inside node, with its apptainer, sif, gpu and prov
  local dir=$1 began rc
  shift
  mkdir -p "$dir"
  began=$(now)
  "$apptainer" exec --nv -c --cleanenv --env "HOME=/tmp,PYTHONPATH=$N4_R_S2TOK,CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}" \
    -B "$N4_HOME/code:$N4_HOME/code:ro" -B "$N4_R_S2TOK:$N4_R_S2TOK:ro" -B "$N4_R_WEIGHTS:$N4_R_WEIGHTS:ro" \
    -B "$N4_R_DATA:$N4_R_DATA:ro" -B "$N4_WORK/outputs:$N4_WORK/outputs" --pwd "$N4_HOME/code" "$sif" \
    python -B bench/wholescene_step0.py "$@" > "$dir/container.log" 2>&1
  rc=$?
  python3 - "$dir/meta.json" "$rc" "$gpu" "$began" "$prov" <<'EOF'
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
EOF
  [ "$rc" = 3 ] && { echo "$dir: a bug check failed (exit 3)"; exit 3; }
  [ "$rc" = 0 ] || die "$dir: exit $rc"
}

node() {  # node smoke|main: inside the Slurm job
  local phase=${1:-} gpu apptainer prov sif arm scene task run
  [ -n "${SLURM_JOB_ID:-}" ] || die "node runs inside the G61 Slurm job"
  n4_user
  apptainer=$(command -v apptainer || command -v singularity) || die "$(hostname) has no apptainer"
  gpu=$(nvidia-smi --query-gpu=uuid --format=csv,noheader | head -1)
  [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || die "the job's GPU is busy"
  (cd "$N4_SHARED" && sha256sum -c --quiet "$N4_R_SUMS") || { echo "a shared asset fails its sha256"; exit 3; }
  prov=$(cat G61_PROVENANCE.json)
  sif=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["sif"])' G61_PROVENANCE.json)
  if [ "$phase" = smoke ]; then
    n4_run "$N4_OUT/checks/S-bf16/stump_r1" run S-bf16 "$N4_R_DATA/stump" "$N4_OUT/checks/S-bf16/stump_r1" "$N4_R_WEIGHTS"
    n4_run "$N4_OUT/checks/gate" check-gate "$N4_R_DATA/stump" "$N4_OUT/checks/gate" "$N4_R_WEIGHTS" "$N4_OUT/checks/S-bf16/stump_r1"
    grep -q GATE_CHECKS_OK "$N4_OUT/checks/gate/container.log" || { echo "check-gate did not pass"; exit 3; }
    return
  fi
  [ "$phase" = main ] || die "node smoke|main"
  [ -s "$N4_OUT/pairs.txt" ] || die "no arm list (submit main uploads it)"
  while read -r arm scene task; do
    [ "$task" = "${SLURM_ARRAY_TASK_ID:-0}" ] || continue
    run=$N4_OUT/runs/$arm/${scene}_r1
    python3 -c 'import json, sys; sys.exit(0 if json.load(open(sys.argv[1]))["host"]["exit_code"] == 0 else 1)' "$run/meta.json" 2> /dev/null && continue
    [ -e "$run" ] && mv "$run" "$N4_OUT/_aborted_${arm}_${scene}_$(date +%s)"
    echo "$(now) $arm $scene"
    n4_run "$run" run "$arm" "$N4_R_DATA/$scene" "$run" "$N4_R_WEIGHTS"
  done < "$N4_OUT/pairs.txt"
}

fetch() {
  local ids acct
  n4_user; n4_socket
  ids=$(python3 -c 'import json, sys; print(",".join(j["id"] for j in json.load(open(sys.argv[1]))["slurm_jobs"]))' "$N4_MANIFEST") &&
    [ -n "$ids" ] || die "no G61 job in $N4_MANIFEST"
  acct=$(n4_ssh "sacct -X -n -P -j $ids --format=JobID,JobName,Partition,State,ExitCode,Elapsed,ElapsedRaw,Timelimit,Submit,Start,NodeList,AllocTRES") ||
    die "sacct failed"
  echo "$acct"
  grep -qE '\|(PENDING|RUNNING|REQUEUED|SUSPENDED|CONFIGURING|COMPLETING)\|' <<< "$acct" && die "a G61 job has not ended: fetch later"
  n4_ssh "cd $N4_WORK && find outputs logs -type f -print0 | sort -z | xargs -0 -r sha256sum > fetch.sha256" || die "listing on nano4 failed"
  mkdir -p "$N4_OUT/nano4/logs"
  "${N4_RSYNC[@]}" "nano4:$N4_WORK/outputs/" "$N4_OUT/" && "${N4_RSYNC[@]}" "nano4:$N4_WORK/logs/" "$N4_OUT/nano4/logs/" &&
    "${N4_RSYNC[@]}" -I "nano4:$N4_WORK/fetch.sha256" "$N4_OUT/nano4/fetch.sha256" || die "rsync from nano4 failed"
  sed -e 's|  outputs/|  |' -e 's|  logs/|  nano4/logs/|' "$N4_OUT/nano4/fetch.sha256" | (cd "$N4_OUT" && sha256sum -c --quiet) ||
    die "a fetched file fails its sha256"
  n4_manifest "
import re
cost = []
for line in '''$acct'''.splitlines():
    job, name, part, state, code, elapsed, raw, limit, submit, start, node, tres = line.split('|')
    gpus = int((re.search(r'gres/gpu(?::[^=,]*)?=(\d+)', tres) or [0, 1])[1])
    cost.append({'account': '${G61_ACCOUNT:-}', 'job_id': job, 'name': name, 'partition': part, 'state': state,
                 'elapsed': elapsed, 'time_limit': limit, 'node': node, 'gpu_hours': round(gpus * int(raw) / 3600, 4),
                 'su': round(60 * gpus * int(raw) / 3600, 2), 'alloc_tres': tres})
data['cost'] = cost
data['cost_total'] = {'gpu_hours': round(sum(c['gpu_hours'] for c in cost), 4), 'su': round(sum(c['su'] for c in cost), 2)}
data['archive_status'] = 'fetched and sha256-checked at $(now); nano4 job tree not yet deleted'
print(json.dumps(data['cost_total']))"
  echo "fetched into $N4_OUT"
}

score() {
  [ -d "$N4_OUT/runs" ] || die "nothing fetched into $N4_OUT/runs"
  (. bench/sweep_lib.sh && wait_free)
  docker run --rm --gpus all --network none --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD/bench:$PWD/bench:ro" \
    -v "$N4_DATA:$N4_DATA:ro" -v "$N4_OUT/runs:$N4_OUT/runs" -e PYTHONPATH="$(realpath -m third_party/ReCoSplat)" \
    -v "$(realpath -m third_party/ReCoSplat):$(realpath -m third_party/ReCoSplat):ro" -w "$(realpath -m third_party/ReCoSplat)" \
    recosplat:2aed81e python -B "$PWD/bench/wholescene_step0.py" metrics "$N4_OUT/runs" "$N4_DATA" > "$N4_OUT/score.log" 2>&1 ||
    die "scoring failed: read $N4_OUT/score.log"
}

clean() {
  n4_user; n4_socket
  n4_idle "deleting the job tree"
  python3 -c 'import json, sys; d = json.load(open(sys.argv[1])); done = {c["job_id"].split("_")[0] for c in d.get("cost", [])}
sys.exit(0 if d.get("archive_status", "").startswith("fetched and sha256-checked") and all(j["id"] in done for j in d["slurm_jobs"]) else 1)' \
    "$N4_MANIFEST" || die "fetch every G61 job before deleting its tree"
  n4_ssh "for d in $N4_HOME $N4_WORK; do [ \"\$(realpath -m \$d)\" = \"\$d\" ] || exit 1; case \$d in */splatserve/$N4_JOB) rm -rf -- \"\$d\" ;; *) exit 1 ;; esac; done" ||
    die "refused to delete: a path did not match"
  python3 - "$N4_MANIFEST" "$(now)" <<'EOF'
import json, sys
from pathlib import Path
path = Path(sys.argv[1]); data = json.loads(path.read_text())
data["archive_status"] = f"outputs fetched and checked; nano4 job tree deleted {sys.argv[2]}; _shared kept until {data['shared_assets']['delete_after_utc']}"
path.write_text(json.dumps(data, indent=1) + "\n")
EOF
  [ $? = 0 ] || die "deleted $N4_HOME and $N4_WORK, but $N4_MANIFEST does not record it"
  echo "deleted $N4_HOME and $N4_WORK"
}

report_offline() {  # H2, deltas, skipped shares, t_ms, bug checks, the smoke against G57: $N4_OUT/metrics.json; exit 3 on a bug
  python3 - "$N4_OUT" "$N4_SCENES" "$(realpath -m "$N4_G57_RUNS/S-bf16/stump_r1")" <<'EOF'
import json, statistics, sys, zipfile
from pathlib import Path
out, scenes, g57 = Path(sys.argv[1]), sys.argv[2].split(), Path(sys.argv[3])
arms = ("S-bf16", "S-bf16-h3", "S-bf16-h3-gate", "S-bf16-gate4")
gate_arms = ("S-bf16-h3-gate", "S-bf16-gate4")
scored = json.loads((out / "runs/metrics.json").read_text())["runs"] if (out / "runs/metrics.json").exists() else {}
final = lambda arm, scene: scored.get(f"{arm}/{scene}", {}).get("final")


def load(arm, scene, name):
    path = out / f"runs/{arm}/{scene}_r1/{name}"
    if not path.exists():
        return None
    return json.loads(path.read_text()) if name.endswith(".json") else [json.loads(line) for line in path.read_text().splitlines()]


def delta(arm, base):
    d = {s: final(arm, s) - final(base, s) for s in scenes if final(arm, s) is not None and final(base, s) is not None}
    return {"by_scene": d, "median": statistics.median(d.values()) if d else None, "worst": min(d.values()) if d else None,
            "scenes": len(d)}


def share(rows):
    return sum(row["active"] == 0 for row in rows) / len(rows) if rows else None


def members(path):
    if not path.exists():
        return None
    with zipfile.ZipFile(path) as z:
        return {name: z.read(name) for name in z.namelist()}


def snapshots_differ(a, b):
    names = sorted({p.name for run in (a, b) for p in (run / "snapshots").glob("n*.npz")})
    return names, [n for n in names if members(a / "snapshots" / n) != members(b / "snapshots" / n)]


def compare(a, b):
    names, differ = snapshots_differ(a, b)
    return f"identical, {len(names)} snapshots" if names and not differ else f"differs at {differ or 'no snapshot'}"


m = {"H2_rule": "S-bf16-h3-gate minus S-bf16-h3, Final PSNR: median >= -0.3 dB and worst >= -1.0 dB over the 7 scenes",
     "h3_gate_vs_h3": delta("S-bf16-h3-gate", "S-bf16-h3"), "h3_vs_bf16": delta("S-bf16-h3", "S-bf16"),
     "gate4_vs_bf16": delta("S-bf16-gate4", "S-bf16")}
h2 = m["h3_gate_vs_h3"]
m["H2"] = "incomplete" if h2["scenes"] < len(scenes) else (
    "holds" if h2["median"] >= -0.3 and h2["worst"] >= -1.0 else "refuted")
m["skipped"], m["novelty_tau"], m["t_ms_median_model_ran"], m["gate_rows_vs_tau"], bugs = {}, {}, {}, {}, []
for arm in arms:
    for scene in scenes:
        rows = load(arm, scene, "steps.jsonl")
        if rows is None:
            continue
        m["skipped"].setdefault(arm, {})[scene] = {
            "steps": len(rows), "all": share(rows), "originals": share([r for r in rows if r.get("copy", 0) == 0]),
            "repeats": share([r for r in rows if r.get("copy", 0) > 0])}
        ran = [r["t_ms"] for r in rows if r["active"] != 0]
        m["t_ms_median_model_ran"].setdefault(arm, {})[scene] = statistics.median(ran) if ran else None
        if arm in gate_arms:
            tau = (load(arm, scene, "meta.json") or {}).get("novelty_tau")
            wrong = [r["n"] for r in rows
                     if tau is None or (r["active"] == 0) != (r.get("novelty") is not None and r["novelty"] < tau)]
            verdict = f"{len(wrong)} of {len(rows)} rows skip other than at novelty < tau {tau}" + (f", n {wrong[0]}" if wrong else "")
            m["gate_rows_vs_tau"].setdefault(arm, {})[scene] = verdict
            if wrong:
                bugs.append(f"{arm}/{scene}: {verdict}")
    m["novelty_tau"][arm] = list(dict.fromkeys(meta.get("novelty_tau") for meta in (load(arm, s, "meta.json") for s in scenes) if meta))
check = {}
for scene in scenes:
    k = m["skipped"].get("S-bf16-h3-gate", {}).get(scene)
    if not k or k["repeats"] != 1 or k["originals"] != 0 or load("S-bf16", scene, "steps.jsonl") is None:
        check[scene] = "not applicable"
        continue
    check[scene] = compare(out / f"runs/S-bf16-h3-gate/{scene}_r1", out / f"runs/S-bf16/{scene}_r1")
m["bug_check_all_repeats_skipped"] = check
bugs += [f"S-bf16-h3-gate/{scene} against S-bf16: {v}" for scene, v in check.items() if v.startswith("differs")]
if len(m["skipped"].get("S-bf16-h3-gate", {})) == len(scenes) and not any(v.startswith("identical") for v in check.values()):
    bugs.append(f"S-bf16-h3-gate ran all {len(scenes)} scenes and none is identical to S-bf16: the bitwise check never applied")
m["bug_checks_failed"] = bugs
gate, smoke = out / "checks/gate/check_gate.json", out / "checks/S-bf16/stump_r1"
m["smoke"] = json.loads(gate.read_text()) if gate.exists() else None
m["smoke_S-bf16_stump_vs_G57"] = compare(smoke, g57) if all((run / "snapshots").is_dir() for run in (smoke, g57)) else "not available"
(out / "metrics.json").write_text(json.dumps(m, indent=1))
print(json.dumps(m, indent=1))
sys.exit(3 if bugs else 0)
EOF
}
