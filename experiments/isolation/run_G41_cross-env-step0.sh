#!/usr/bin/env bash
# G41 (LOG.md): plan `misty-painting-summit`, the G41 registration, approved in plan mode on 12 December 2026. Step 0 of
# the cross-environment co-location line, on one nano4 H200.
#
# Question. StreamSplat (the light tenant; its image runs Python 3.9 and CUDA 12.4) and StreamVGGT (the heavy tenant; the
# recon image, Python 3.11 and torch 2.3.1) cannot share a process, so each runs in its own Apptainer container at full
# speed. Under time-slicing, MPS, and MPS with an SM cap on the heavy tenant, how much slower is the light tenant's
# update than alone, and what does the heavy tenant pay? G21 protected normal users by round-robin inside one process;
# across processes only MPS with an SM cap did the same (G31), but with two StreamSplat processes in one software
# environment. Across containers the in-process scheduler cannot help, and only the GPU layer's three modes are left.
# This step asks, as cheaply as possible, whether the three modes differ for the light tenant on the H200. If they do,
# the capacity run (about 3 GPU hours) is worth registering; if not, a negative result. Exploratory lane.
#
# Setup. Each tenant is bench/tenant_loop.py: the live server's engine (StreamSplat: ViT-S depth, OptD, CUDA graphs;
# StreamVGGT: W = 9, three heads, 518x294), no server, on the KITTI-360 clip played back and forth, one JSON line per
# update (start, end; update() synchronises). It loads, warms up with 10 updates and writes ready; the runner writes go
# once every tenant is ready; each tenant updates back to back for 180 s from go. The window is 5-175 s after go, and
# only updates that end in it count. One job on one H200 runs both repeats, every arm on the same card, interleaved;
# repeat 2 runs the arms in reverse order. Containers: apptainer exec --nv -c, binding only the repository (read only),
# the weights, the clip, the output directory and the MPS pipe directory; the PID and IPC namespaces are the host's, so
# the PID a tenant writes is the client PID in the MPS log. MPS: nvidia-cuda-mps-control -d in the job, outside the
# containers, pipe directory /tmp/mps-<jobid> (shorter than 88 characters), log in the run directory; the cap is the
# container's CUDA_MPS_ACTIVE_THREAD_PERCENTAGE, G31's mechanism. nvidia-smi every second: compute apps (PID, name,
# memory), GPU utilisation, memory, SM clock and power, into smi.jsonl. The account is the NCHC project the plan approved
# (stage takes it as G41_ACCOUNT, job.yaml records it); --gpus-per-node=1, 12 CPUs, 100 GB, -t 01:45:00 (smoke
# 00:30:00); the partition is the one sbatch --test-only reports.
#
# Arms (each repeat nine runs of 180 s):
#   solo-ss          StreamSplat alone, no MPS                   the light tenant's baseline, every ratio's denominator
#   solo-ss-mps      StreamSplat alone, MPS at 100%              reported: the MPS daemon's own cost
#   solo-vggt        StreamVGGT alone, no MPS                    the heavy tenant's baseline
#   solo-vggt-cap25  StreamVGGT alone, MPS at 25%                bug check: the cap binds
#   solo-vggt-cap50  StreamVGGT alone, MPS at 50%                bug check: the cap binds
#   ts               both containers, no MPS                     co-location mode 1
#   mps              both containers, MPS, no cap                co-location mode 2; differs from ts only in MPS
#   cap25            mps with the heavy tenant at 25%, the light at 100%   mode 3; differs from mps only in the cap
#   cap50            the same with the heavy tenant at 50%      reported: to pick the capacity run's cap
# Controls: solo-ss is every co-location arm's matched control for "is there another tenant" (one factor); mps is
# cap25's matched control for "is there a cap"; ts against mps differs in MPS itself, and solo-ss-mps shows the daemon's
# cost. There is no matched control for the software environment here: that is G31's two StreamSplat processes, rerun
# on the same H200 in the capacity run. So step 0 speaks only to whether the three modes differ from each other, not to
# whether different environments change anything.
#
# Metrics, null, decision. Per tenant: rate r = updates ending in the window / 170 s; service time = end - start, its
# median and p95 (nearest rank). Decision: the light tenant's slowdown F_X = its median service time under X / its
# median in solo-ss, X in ts, mps, cap25; closer to 1 is better. Null: F = 1 (co-location does not affect the light
# tenant); among the modes, equal F. Reported only: S_X = r_X(light) / r_solo(light) + r_X(heavy) / r_solo(heavy); the
# light tenant's p95; the heavy tenant's r and its ratio to alone; F_cap50; solo-ss-mps against solo-ss; GPU memory and
# power. Whether |S_mps - S_ts| < 0.05 enters the entry as the roadmap asks, and decides only the report's sentence on
# whether MPS adds capacity over time-slicing on the H200, beside G26's Ada result that MPS admitted no more users.
# This differs from the approved roadmap, which judged step 0 by the two co-locations' S within 5%: the headline metric
# is latency, and the cap arm's S is lower by design (the cap doing its work), which a criterion on S would call failure.
#
# Thresholds, fixed before any number; each must hold in both repeats (a violation in either fails it), and the range
# over the repeats is reported:
#   D1 the problem exists: min(F_ts, F_mps) >= 1.15. Otherwise the heavy tenant slows the light one by less than 15%
#      without a cap, and on the H200 this pair has no isolation problem to solve.
#   D2 the cap helps: F_cap25 <= 0.85 x min(F_ts, F_mps). Otherwise the cap does not shorten the light tenant's update
#      by at least 15%, and the GPU layer cannot protect it.
#   D1 and D2 both hold: register the capacity run (plan mode, Monday 17:00). D1 fails: a negative entry, no isolation
#   problem for this pair on the H200. D1 holds and D2 fails: a negative entry, none of the GPU layer's modes protects
#   the light tenant (only in-process scheduling did). |S_mps - S_ts| < 0.05 changes neither.
#
# Predictions (estimates, H200):
#   P1 alone: StreamSplat 25-45 ms per update; StreamVGGT 40-70 ms.
#   P2 F_ts and F_mps both 1.7-2.3 (G31 on the RTX 6000 Ada: 2.06-2.13), less than 0.15 apart.
#   P3 F_cap25 1.15-1.5, F_cap50 1.3-1.8; under cap25 the heavy tenant's r is 0.3-0.6 of alone.
#   P4 S_ts 0.90-1.02, S_mps 0.95-1.10, S_mps - S_ts 0.00-0.08.
#   P5 solo-ss-mps's r is 0.97-1.00 of solo-ss's.
#
# Bug checks (any failure: exit 3, no numbers; the entry records the failure itself, and a fix reruns as G42 with the
# same thresholds):
#   MPS attached: under mps, cap25 and cap50 the MPS control log lists both tenants' PIDs as clients and nvidia-smi
#     types both M+C; under ts and the solo arms without MPS there is no MPS daemon and nvidia-smi types each tenant C.
#   The cap binds: r(solo-vggt-cap25) and r(solo-vggt-cap50) both < 0.90 x r(solo-vggt) (G31's gate; 0.72 there).
#   The GPU is ours: each run's smi.jsonl lists only our tenants' and our MPS server's PIDs.
#   One driver, one card: each run's meta.json records the GPU name, driver version, node and SM clock; all arms agree.
#   Healthy tenants: both exit 0, no OOM, finite outputs (StreamVGGT also conf >= 1); ready, go and stop in order; the
#     two tenants overlap for at least 170 s.
#   Provenance: both SIFs' sha256 equal the local ones; the repository is a clean commit; StreamSplat @ 5d686e9,
#     StreamVGGT @ 05682bc; the weights pass SHA256SUMS.
#
# Smoke job (30 minutes, first; the main job only after it passes): the nine arms for 30 s each, the same code and
# paths, numbers not entered in the log. It checks what the main job must not meet for the first time: the images'
# extensions were built for the RTX 6000 Ada (sm_89), which the serving path does not use by the code while torch itself
# supports the H200 (sm_90), but only a run on the H200 shows it; two Apptainer containers on one MPS daemon (not yet
# verified on nano4); the cap binding on the H200. Any failure: the fallback, the registration unchanged.
#
# Fallback (this machine's RTX 6000 Ada, Docker, 01:00-06:00): when the smoke job fails on cross-container MPS or a
# kernel, or the nano4 socket is still not connected on Sunday evening, the same registration runs here: the same
# tenant_loop.py, docker run --gpus all --ipc=host --pid=host --user uid:gid, the MPS pipe under /tmp/mps-*, as
# bench/capacity.py does. Thresholds unchanged: D1, D2 and the bug checks are ratios on one card. Local hygiene on top:
# no MPS before starting, the GPU free, the CPU quiet; a run contaminated by another process is rerun once, and a second
# contaminated run is kept as it is and marked. Its numbers are labelled RTX 6000 Ada with driver 595.112.07 (about 14%
# slower since 9 December) and compared only with arms on the same card, never with the H200. If MPS does not attach
# under local Docker either, that is a bug: exit 3.
#
# Cost: smoke <= 0.5 GPU hours, main <= 1.75, together <= 2.25 GPU hours (135 SU), a fifth of this week's 12 hours.
# Every job's cost is reported as the nano4 rules ask. Outputs: outputs/isolation/G41/{smoke,r1,r2}/<arm>/ and
# outputs/isolation/G41/metrics.json (the fallback: outputs/isolation/G41/local/), untracked. nano4:
# /home/<user>/splatserve/g41-cross-env-step0/ (the clean checkout, sbatch scripts, manifests/job.yaml) and
# /work/<user>/splatserve/g41-cross-env-step0/ (outputs, logs, tmp), delete_after_utc 2026-12-15T12:00:00Z (deleted
# once the results are back here and checked); shared assets in /work/<user>/splatserve/_shared/ (the two SIFs,
# the StreamSplat clone and weights, the StreamVGGT clone and weights, the DINOv2 and VGG caches, the clip; about 22 GB),
# delete_after_utc 2026-12-26T12:00:00Z.
# Frozen: this runner, experiments/isolation/g41.py, bench/tenant_loop.py, bench/live_server.py,
# bench/recon_engines.py, bench/streamvggt_step.py, bench/capacity.py, bench/streamsplat_stages.py,
# bench/update_format.py (each tenant's encode after every update), the two SIFs, the two upstream commits, the
# weights' SHA256SUMS, kitti360.mp4. Any change after the numbers is a new entry (G42 on).
#
# Operational reading, fixed before any number (readings, not changes):
# - An update is in the window when its end is; r divides by the window's length (170 s; the smoke job's 30 s runs use
#   5-25 s). The median is the nearest-rank 50th percentile, as bench/capacity.py's.
# - After each update's end the tenant encodes the result as SSU1 q8, as the server's GPU thread does, and checks it
#   (one host wait); neither is inside start-end. Each clip frame is a 512x288 JPEG at the browser's quality 0.85,
#   decoded once by the engine before the loop.
# - The solo MPS arms and mps set CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=100 on every tenant, the daemon's default, so mps
#   differs from cap25 only in the heavy tenant's value; the MPS check covers the solo MPS arms too.
# - Apptainer also gets --cleanenv: a tenant sees only the variables it needs, plus the job's CUDA_VISIBLE_DEVICES
#   without MPS (under MPS the daemon holds the job's device and its clients see it as device 0, as NVIDIA's MPS guide
#   says). -c gives each container its own /tmp, so no tenant reaches an MPS daemon through the default pipe directory.
#   -c also gives each container its own /dev/shm, where an MPS client and its server share pinned host memory, so
#   every arm binds the host's /dev/shm back in, as Docker's --ipc=host shares it; ts and mps still differ only in MPS.
#   The StreamSplat clone is bound at <repo>/third_party/StreamSplat and the run directory also at <repo>/outputs/live
#   (StreamVGGT's strict-load report), on mount points the staged checkout carries.
# - nvidia-smi's process table, which shows the M+C and C types, is sampled every 5 s into smi_table.jsonl; the check
#   reads the samples after go. The GPU is the job's (by UUID), and our MPS server is the one our control log started.
# - A solo arm's overlap check is its tenant's own span (first start to last end) >= 170 s.
# - One card: the GPU UUID, name, driver, node, maximum and application SM clocks (the clock setting) and Slurm job ID
#   are equal over the runs of one set (the local fallback has no job ID); each run's median SM clock in the window,
#   which load moves, is reported. A job keeps a clean run only from its own requeue; a run another job left moves to
#   _aborted and runs again, so one job holds both repeats.
# - No MPS daemon of ours runs before a run (our user's nvidia-cuda-mps processes, in meta.json); in the arms without
#   MPS, nvidia-smi typing each tenant C and the GPU holding no process but ours cover a daemon of anyone else.
# - Provenance on nano4: stage refuses a working tree with tracked changes, checks the clones and weights here, writes
#   the commits into the staged tree, and checks the staged code's sha256 on nano4's login node; each job checks the
#   shared assets (SIFs and weights included, about 22 GB, too much hashing for a login node) on its compute node
#   before its first run. stage reads the nano4 quota first and stops when the rules' headroom would not remain. The
#   fallback checks the same here, with the Docker image IDs the SIFs were built from (streamsplat:5d686e9
#   1d92e87c0ede, recon:05682bc-edd6d8c adddf97cd384).
# - The fallback starts a run only when, after its waits for a quiet CPU and a free GPU, both now and 6 minutes later
#   (a run takes about 4) are between 01:00 and 06:00 Asia/Taipei; otherwise it stops and resumes the next night. A
#   run with another process on the GPU moves to _redo and runs once more; a second such run is kept and marked
#   (contaminated_twice). On nano4 another process on the GPU is a failed bug check.
# - A tenant gets 900 s to be ready and is killed 120 s after its stop time (a failed check). A missing run is a hole,
#   not a bug: metrics names it and exits 1.
# - submit refuses until the smoke job's checks have passed here (outputs/isolation/G41/smoke/metrics.json).
#
# Known when this header was written, before any G41 run: the SIFs are streamsplat-5d686e9.sif (sha256 f1a8e99d...) and
# recon-05682bc-edd6d8c.sif (ec25ca4c...), built from the local images; G31's dry run found the cap binding at 35% (0.71x
# the rate) with StreamSplat; G37 ran StreamVGGT here. Functional checks of bench/tenant_loop.py on this machine's RTX
# 6000 Ada, not G41 runs: each tenant alone for 20 s without MPS, in its Docker image with g41.py's mounts. StreamSplat
# was ready 15 s after start, median update 44.9 ms (45.3 ms again with a torch home holding only the three hub files
# staged to nano4); StreamVGGT ready after 16 s, 79.0 ms; both exited 0 and nvidia-smi typed each C. The metrics and
# checks pass probes/g41_metrics_check.py on synthetic runs.
#
# Usage: G41_SIF_DIR=<dir> G41_ACCOUNT=<project> G41_NANO_USER=<user> bash experiments/isolation/run_G41_cross-env-step0.sh stage
#                                                                               (copy to nano4, job.yaml)
#        bash experiments/isolation/run_G41_cross-env-step0.sh smoke | submit   (the 30-minute job | the main job)
#        bash experiments/isolation/run_G41_cross-env-step0.sh fetch            (results back, sha256 checked, cost)
#        bash experiments/isolation/run_G41_cross-env-step0.sh local            (the fallback here; resumable)
#        bash experiments/isolation/run_G41_cross-env-step0.sh metrics [main|smoke|local]   (re-derive metrics.json)
#        (node smoke|main is what the generated sbatch script runs on the compute node)
set -u
[ -n "${G41_SIF_DIR:-}" ] && G41_SIF_DIR=$(realpath -m "$G41_SIF_DIR")
cd "$(dirname "$0")/../.."
ROOT=$PWD
PY=python3
G41=experiments/isolation/g41.py
OUT=$(realpath -m "${G41_OUT:-outputs/isolation/G41}")
MANIFEST=$OUT/nano4/job.yaml
JOB=g41-cross-env-step0
export G41_NANO_USER=${G41_NANO_USER:-}  # the nano4 user, kept out of the tracked runner; every nano4 subcommand needs it
NANO_HOME=/home/$G41_NANO_USER/splatserve/$JOB
NANO_WORK=/work/$G41_NANO_USER/splatserve/$JOB
NANO_SHARED=/work/$G41_NANO_USER/splatserve/_shared
DELETE_JOB=2026-12-15T12:00:00Z
DELETE_SHARED=2026-12-26T12:00:00Z
SS_COMMIT=5d686e9f5869207055802721eb736f977d1539ef
VGGT_COMMIT=05682bcb05683c4c71522e9cb618fc8ca349063c
SS_SIF=streamsplat-5d686e9.sif
RECON_SIF=recon-05682bc-edd6d8c.sif
SS_SIF_SHA=f1a8e99dd40c1e7f4b97a23de621365080af062551ad57076451001bb836ba28
RECON_SIF_SHA=ec25ca4c7943d3d9f45d09b9b26fa509c804a02ea856de0db458716a13a0b43d
SS_IMAGE=${STREAMSPLAT_IMAGE:-streamsplat:5d686e9}
RECON_IMAGE=${RECON_IMAGE:-recon:05682bc-edd6d8c}
SS_IMAGE_ID=sha256:1d92e87c0edeea360cedc2a0458bcea7c2be02fc3a8f351c1dcfa90954d26e96
RECON_IMAGE_ID=sha256:adddf97cd3846a58faa07b8d520daa8e956b3568235d8d6973d13af2f7df01b8
R_SS_SIF=$NANO_SHARED/containers/streamsplat-5d686e9-${SS_SIF_SHA:0:12}.sif
R_RECON_SIF=$NANO_SHARED/containers/recon-05682bc-edd6d8c-${RECON_SIF_SHA:0:12}.sif
R_SS=$NANO_SHARED/streamsplat-5d686e9
R_VGGT=$NANO_SHARED/streamvggt-05682bc
R_WEIGHT=$NANO_SHARED/weights/streamvggt/model.safetensors
R_TORCH=$NANO_SHARED/torch_home
R_VIDEO=$NANO_SHARED/data/kitti360/kitti360.mp4
R_SUMS=manifests/$JOB.sha256
TORCH_HUB=$HOME/.cache/torch
HUB_FILES="dinov2_vitb14_reg4_pretrain.pth vgg.pth vgg16-397923af.pth"
ARMS="solo-ss solo-ss-mps solo-vggt solo-vggt-cap25 solo-vggt-cap50 ts mps cap25 cap50"
REVERSED="cap50 cap25 mps ts solo-vggt-cap50 solo-vggt-cap25 solo-vggt solo-ss-mps solo-ss"
RUN_MINUTES=6
RSYNC=(rsync -a --partial-dir=.rsync-partial -e "ssh -o BatchMode=yes -o ControlMaster=no")

die() { echo "$*"; exit 1; }
nano() { ssh -o BatchMode=yes -o ControlMaster=no nano4 "$@"; }
need_socket() {
  ssh -O check nano4 2> /dev/null && return
  die "the nano4 control socket (~/.ssh/nano4.sock) is not connected: ask the operator to open it with the OTP, then rerun"
}
push_manifest() { nano "cat > $NANO_HOME/manifests/job.yaml" < "$MANIFEST" || die "could not write job.yaml on nano4"; }
edit_manifest() { "$PY" "$G41" manifest --file "$MANIFEST" "$@"; }
staged_account() {
  ACCOUNT=$("$PY" -c 'import json, sys; print(json.load(open(sys.argv[1]))["config"]["account"])' "$MANIFEST" 2> /dev/null) ||
    die "no account in $MANIFEST: stage first"
}
now() { date -u +%FT%TZ; }

pins() {
  printf '{"streamsplat_commit": "%s", "streamvggt_commit": "%s", "sif_sha256": {"ss": "%s", "vggt": "%s"}, "image_id": {"ss": "%s", "vggt": "%s"}}' \
    "$SS_COMMIT" "$VGGT_COMMIT" "$SS_SIF_SHA" "$RECON_SIF_SHA" "$SS_IMAGE_ID" "$RECON_IMAGE_ID"
}

clean_tree() { git diff --quiet HEAD -- || die "the working tree has tracked changes: commit them first"; }

pinned() {  # pinned <clone> <commit>: a checkout of the commit with no tracked change (StreamSplat's checkpoints are untracked)
  [ "$(git -C "$1" rev-parse HEAD)" = "$2" ] && [ -z "$(git -C "$1" status --porcelain --untracked-files=no)" ] && return
  die "$1 is not a checkout of $2 without tracked changes"
}

assets_ok() {  # the weights against their SHA256SUMS, here
  (cd third_party/weights && grep '  streamvggt/model.safetensors$' SHA256SUMS | sha256sum -c --quiet) &&
  (cd third_party/StreamSplat/checkpoints && grep -E '  (streamsplat.safetensors|depth_anything_v2_vits.pth)$' SHA256SUMS |
     sha256sum -c --quiet) &&
  (cd "$TORCH_HUB/hub/checkpoints" && grep -E "  (${HUB_FILES// /|})\$" "$ROOT/third_party/StreamSplat/checkpoints/SHA256SUMS" |
     sha256sum -c --quiet) || die "a weight file fails its sha256 (./reproduce.sh setup)"
}

gpu_uuid() {  # the GPU this job or machine measures
  local all
  all=$(nvidia-smi --query-gpu=uuid --format=csv,noheader)
  if [ "$(grep -c . <<< "$all")" = 1 ]; then
    echo "$all"
  elif [[ ${CUDA_VISIBLE_DEVICES:-} =~ ^([0-9]+|GPU-[0-9a-f-]+)$ ]]; then
    nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=uuid --format=csv,noheader
  else
    echo "cannot tell which GPU is ours (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset})" >&2
    return 1
  fi
}

tree_sums() {  # tree_sums <dir> <name>: sha256 lines of every file but .git, as <name>/<path>
  (cd "$1" && find . -path ./.git -prune -o -type f -print0 | sort -z | xargs -0 sha256sum) | sed "s|  \./|  $2/|"
}

stage() {
  local sif staged bytes quota
  need_socket
  [ -n "${G41_SIF_DIR:-}" ] || die "set G41_SIF_DIR to the directory holding $SS_SIF and $RECON_SIF"
  ACCOUNT=${G41_ACCOUNT:-}
  [[ $ACCOUNT =~ ^[A-Za-z0-9]+$ ]] || die "set G41_ACCOUNT to the NCHC project the plan approved; job.yaml records it for smoke, submit and fetch"
  clean_tree
  pinned third_party/StreamSplat "$SS_COMMIT"
  pinned third_party/StreamVGGT "$VGGT_COMMIT"
  assets_ok
  for sif in "$SS_SIF $SS_SIF_SHA" "$RECON_SIF $RECON_SIF_SHA"; do
    set -- $sif
    [ "$(sha256sum "$G41_SIF_DIR/$1" | cut -d' ' -f1)" = "$2" ] || die "$G41_SIF_DIR/$1 is not the registered SIF ($2)"
  done
  STAGING=$(mktemp -d)
  trap 'rm -rf "$STAGING"' EXIT
  mkdir -p "$STAGING/code" "$OUT/nano4"
  git archive HEAD | tar -x -C "$STAGING/code"
  mkdir -p "$STAGING/code/third_party/StreamSplat" "$STAGING/code/outputs/live"
  printf '{"commit": "%s", "dirty": false, "streamsplat_commit": "%s", "streamvggt_commit": "%s"}\n' \
    "$(git rev-parse HEAD)" "$SS_COMMIT" "$VGGT_COMMIT" > "$STAGING/code/G41_PROVENANCE.json"
  (cd "$STAGING/code" && find . -type f -print0 | sort -z | xargs -0 sha256sum) > "$STAGING/code.sha256"
  grep '  streamvggt/model.safetensors$' third_party/weights/SHA256SUMS > "$STAGING/SHA256SUMS"
  {
    echo "$SS_SIF_SHA  containers/${R_SS_SIF##*/}"
    echo "$RECON_SIF_SHA  containers/${R_RECON_SIF##*/}"
    tree_sums third_party/StreamSplat "${R_SS##*/}"
    tree_sums third_party/StreamVGGT "${R_VGGT##*/}"
    (cd third_party/weights && sha256sum streamvggt/model.safetensors) | sed 's|  |  weights/|'
    (cd "$STAGING" && sha256sum SHA256SUMS) | sed 's|  |  weights/|'
    (cd "$TORCH_HUB/hub/checkpoints" && sha256sum $HUB_FILES) | sed 's|  |  torch_home/hub/checkpoints/|'
    (cd third_party/data/kitti360 && sha256sum kitti360.mp4) | sed 's|  |  data/kitti360/|'
  } > "$STAGING/shared.sha256"
  "$PY" - "$MANIFEST" "$STAGING" "$(git rev-parse HEAD)" "$(pins)" "$JOB" "$NANO_HOME" "$NANO_WORK" "$NANO_SHARED" \
    "$DELETE_JOB" "$DELETE_SHARED" "$ACCOUNT" "$ARMS" "$R_SUMS" "$(now)" <<'EOF'
import hashlib, json, os, sys
from pathlib import Path
digest = lambda name: hashlib.sha256(Path(name).read_bytes()).hexdigest()
manifest, stage, commit, pins, job, home, work, shared, delete_job, delete_shared, account, arms, sums, now = sys.argv[1:]
pins, path = json.loads(pins), Path(manifest)
data = json.loads(path.read_text()) if path.exists() else {"created_at_utc": now, "slurm_jobs": [], "cost": []}
files = len(Path(stage, "shared.sha256").read_text().splitlines())
data.update({
    "owner": os.environ["G41_NANO_USER"], "project": "splatserve", "job": job, "source_commit": commit,
    "delete_after_utc": delete_job, "paths": {"home": home, "work": work, "shared": shared},
    "config": {"runner": "experiments/isolation/run_G41_cross-env-step0.sh", "arms": arms.split(), "repeats": 2,
               "seconds": 180, "smoke_seconds": 30, "account": account, "gpus_per_node": 1, "cpus": 12, "mem": "100G",
               "time_limit": {"smoke": "00:30:00", "main": "01:45:00"}},
    "inputs": {"streamsplat_commit": pins["streamsplat_commit"], "streamvggt_commit": pins["streamvggt_commit"],
               "sha256_manifest": f"{shared}/{sums}", "files": files},
    "containers": {"streamsplat": {"sha256": pins["sif_sha256"]["ss"], "docker_image_id": pins["image_id"]["ss"],
                                   "recipe": "docker/streamsplat/Dockerfile", "recipe_sha256": digest("docker/streamsplat/Dockerfile"),
                                   "lock": "third_party/StreamSplat/environment.yml",
                                   "lock_sha256": digest("third_party/StreamSplat/environment.yml")},
                   "recon": {"sha256": pins["sif_sha256"]["vggt"], "docker_image_id": pins["image_id"]["vggt"],
                             "recipe": "docker/recon/Dockerfile", "recipe_sha256": digest("docker/recon/Dockerfile"),
                             "lock": "docker/recon/requirements.recon.txt",
                             "lock_sha256": digest("docker/recon/requirements.recon.txt")}},
    "shared_assets": {"root": shared, "manifest": f"{shared}/{sums}", "owner": os.environ["G41_NANO_USER"],
                      "delete_after_utc": delete_shared, "referenced_by": [job]},
    "archive_status": data.get("archive_status", "not started")})
data.setdefault("slurm_jobs", [])
data.setdefault("cost", [])
path.write_text(json.dumps(data, indent=1) + "\n")
EOF
  bytes=$(cd "$TORCH_HUB/hub/checkpoints" && du -scbL $HUB_FILES "$G41_SIF_DIR/$SS_SIF" "$G41_SIF_DIR/$RECON_SIF" \
    "$ROOT/third_party/StreamSplat" "$ROOT/third_party/StreamVGGT" "$ROOT/third_party/weights/streamvggt" "$STAGING") ||
    die "du could not size every file to stage"
  bytes=$(tail -1 <<< "$bytes" | cut -f1)
  quota=$(nano "df -BG --output=used,avail /home/$G41_NANO_USER /work/$G41_NANO_USER") || die "df on nano4 failed"
  echo "nano4 quota, /home then /work:" $quota "(staging $(( bytes / 2 ** 30 + 1 )) GiB at most)"
  awk -v need=$(( bytes / 2 ** 30 + 1 )) 'NR == 2 { cap = 450; keep = 50 } NR == 3 { cap = 1800; keep = 200 }
    NR > 1 { gsub("G", ""); if ($1 + 0 > cap || $2 + 0 < need + keep) bad = 1 } END { exit bad || NR != 3 }' <<< "$quota" ||
    die "nano4 quota too tight: /home at most 450 GiB used with the staged size + 50 GiB free, /work 1800 and + 200 (nano4 rules)"
  edit_manifest --set estimated_bytes "$bytes" --set quota "$("$PY" -c 'import json, sys; print(json.dumps({"read_utc": sys.argv[1], "df": sys.argv[2]}))' "$(now)" "$quota")"
  nano "mkdir -p $NANO_HOME/manifests $NANO_HOME/sbatch $NANO_WORK/outputs $NANO_WORK/tmp $NANO_WORK/logs \
    $NANO_SHARED/containers $NANO_SHARED/weights/streamvggt $R_TORCH/hub/checkpoints $NANO_SHARED/data/kitti360 \
    $NANO_SHARED/manifests" || die "could not create the nano4 directories"
  push_manifest
  printf '{"owner": "%s", "referenced_by": ["%s"], "delete_after_utc": "%s", "sha256_manifest": "%s", "written_utc": "%s",\n "assets": ["%s", "%s", "%s", "%s", "%s", "%s", "%s"]}\n' \
    "$G41_NANO_USER" "$JOB" "$DELETE_SHARED" "$NANO_SHARED/$R_SUMS" "$(now)" "$R_SS_SIF" "$R_RECON_SIF" "$R_SS" "$R_VGGT" "$NANO_SHARED/weights" \
    "$R_TORCH" "$R_VIDEO" | nano "cat > $NANO_SHARED/manifests/$JOB.yaml" || die "could not write the shared assets' manifest"
  staged=$(nano "cat $NANO_HOME/code/G41_PROVENANCE.json 2> /dev/null")
  if [ -z "$staged" ]; then
    "${RSYNC[@]}" "$STAGING/code/" "nano4:$NANO_HOME/code/" || die "rsync of the code failed"
  elif [ "$staged" != "$(cat "$STAGING/code/G41_PROVENANCE.json")" ]; then
    die "nano4 already holds another commit in $NANO_HOME/code ($staged); remove that directory first"
  fi
  "${RSYNC[@]}" "$STAGING/code.sha256" "nano4:$NANO_HOME/manifests/code.sha256" &&
  "${RSYNC[@]}" --ignore-existing "$G41_SIF_DIR/$SS_SIF" "nano4:$R_SS_SIF" &&
  "${RSYNC[@]}" --ignore-existing "$G41_SIF_DIR/$RECON_SIF" "nano4:$R_RECON_SIF" &&
  "${RSYNC[@]}" --ignore-existing --exclude /.git third_party/StreamSplat/ "nano4:$R_SS/" &&
  "${RSYNC[@]}" --ignore-existing --exclude /.git third_party/StreamVGGT/ "nano4:$R_VGGT/" &&
  "${RSYNC[@]}" --ignore-existing third_party/weights/streamvggt/model.safetensors "nano4:$R_WEIGHT" &&
  "${RSYNC[@]}" --ignore-existing "$STAGING/SHA256SUMS" "nano4:$NANO_SHARED/weights/SHA256SUMS" &&
  (cd "$TORCH_HUB/hub/checkpoints" && "${RSYNC[@]}" --ignore-existing $HUB_FILES "nano4:$R_TORCH/hub/checkpoints/") &&
  "${RSYNC[@]}" --ignore-existing third_party/data/kitti360/kitti360.mp4 "nano4:$R_VIDEO" &&
  "${RSYNC[@]}" "$STAGING/shared.sha256" "nano4:$NANO_SHARED/$R_SUMS" || die "rsync to nano4 failed"
  nano "cd $NANO_HOME/code && sha256sum -c --quiet ../manifests/code.sha256" || die "a staged code file fails its sha256 on nano4"
  edit_manifest --set staged_utc "\"$(now)\"" --set staged_code_verified true \
    --set shared_assets_verified_by '"each job on its compute node, before its first run (not on the login node)"'
  push_manifest
  echo "staged on nano4, code verified: $(git rev-parse --short HEAD), $(wc -l < "$STAGING/shared.sha256") shared files, checked by each job; job.yaml at $NANO_HOME/manifests/job.yaml"
}

write_sbatch() {  # write_sbatch <smoke|main> <partition or ""> <file>
  local limit=01:45:00
  [ "$1" = smoke ] && limit=00:30:00
  cat > "$3" <<EOF
#!/bin/bash -l
#SBATCH -J g41-$1
#SBATCH -A $ACCOUNT
${2:+#SBATCH -p $2}
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 12
#SBATCH --gpus-per-node=1
#SBATCH --mem=100G
#SBATCH -t $limit
#SBATCH -o $NANO_WORK/logs/g41-$1-%j.out
export TMPDIR=$NANO_WORK/tmp APPTAINER_CACHEDIR=$NANO_WORK/tmp/apptainer APPTAINER_TMPDIR=$NANO_WORK/tmp
export G41_OUT=$NANO_WORK/outputs/isolation/G41 G41_NANO_USER=$G41_NANO_USER
python3 -c 'import sys; sys.exit(sys.version_info < (3, 7))' 2> /dev/null || module load miniconda3/26.1.1
command -v apptainer > /dev/null || command -v singularity > /dev/null || module load singularity/4.3.7
cd $NANO_HOME/code || exit 1
exec bash experiments/isolation/run_G41_cross-env-step0.sh node $1
EOF
}

submit_phase() {  # submit_phase smoke|main
  local phase=$1 hours=1.75 script test partition=${G41_PARTITION:-} balance id staged queue
  [ "$phase" = smoke ] && hours=0.5
  need_socket
  staged_account
  if [ "$phase" = main ]; then
    "$PY" -c 'import json, sys; sys.exit(0 if json.load(open(sys.argv[1])).get("bug_checks_pass") else 1)' "$OUT/smoke/metrics.json" \
      2> /dev/null || die "the smoke job's checks have not passed here (fetch it, then metrics smoke)"
  fi
  staged=$(nano "cat $NANO_HOME/code/G41_PROVENANCE.json") || die "nothing staged on nano4"
  echo "staged on nano4: $staged (HEAD here: $(git rev-parse HEAD))"
  queue=$(nano "squeue -u $G41_NANO_USER -h -o '%i %j %T %b'") || die "squeue failed"
  echo "squeue: ${queue:-empty}"
  grep -q ' g41-' <<< "$queue" && die "a G41 job is already queued or running"
  balance=$(nano "wallet $ACCOUNT" | grep -o 'SU_BALANCE: [0-9.]*')
  script=$OUT/nano4/g41-$phase.sbatch
  for _ in 1 2; do
    write_sbatch "$phase" "$partition" "$script"
    nano "cat > $NANO_HOME/sbatch/g41-$phase.sbatch" < "$script" || die "could not write the sbatch script"
    test=$(nano "sbatch --test-only $NANO_HOME/sbatch/g41-$phase.sbatch" 2>&1)
    echo "$test"
    [ -n "$partition" ] && break
    partition=$(grep -o 'in partition [^ ]*' <<< "$test" | cut -d' ' -f3)
    [ -n "$partition" ] || die "sbatch --test-only names no partition; set G41_PARTITION"
  done
  grep -q 'to start at' <<< "$test" || die "sbatch --test-only rejected the job"
  id=$(nano "sbatch --parsable $NANO_HOME/sbatch/g41-$phase.sbatch") || die "sbatch failed"
  id=${id%%;*}
  [[ $id =~ ^[0-9]+$ ]] || die "sbatch returned no job ID ($id): treat the job as not started"
  edit_manifest --append slurm_jobs "{\"phase\": \"$phase\", \"id\": $id, \"partition\": \"$partition\", \"submitted_utc\": \"$(now)\",
    \"planned_gpu_hours\": $hours, \"planned_su\": $("$PY" -c "print(60 * $hours)"), \"balance_before\": \"$balance\"}"
  push_manifest
  echo "submitted $phase as job $id on $partition ($hours GPU hours planned, $balance before)"
  echo "watch: ssh nano4 'squeue -j $id; sacct -X -j $id --format=JobID,JobName,State,ExitCode,Elapsed,NodeList'"
}

fetch() {
  local ids acct
  need_socket
  staged_account
  ids=$("$PY" -c 'import json, sys; print(",".join(str(job["id"]) for job in json.load(open(sys.argv[1]))["slurm_jobs"]))' "$MANIFEST" 2> /dev/null)
  [ -n "$ids" ] || die "no Slurm job in $MANIFEST"
  acct=$(nano "sacct -X -n -P -j $ids --format=JobID,JobName,Partition,State,ExitCode,Elapsed,ElapsedRaw,Timelimit,Submit,Start,End,NodeList,AllocTRES") ||
    die "sacct failed"
  echo "$acct"
  grep -qE '\|(PENDING|RUNNING|REQUEUED|SUSPENDED|CONFIGURING|COMPLETING)\|' <<< "$acct" && die "a G41 job has not ended yet: fetch after it ends"
  nano "cd $NANO_WORK && find outputs logs -type f -print0 | sort -z | xargs -0 -r sha256sum > fetch.sha256" || die "could not list the outputs on nano4"
  mkdir -p "$OUT/nano4/logs"
  "${RSYNC[@]}" "nano4:$NANO_WORK/outputs/isolation/G41/" "$OUT/" &&
  "${RSYNC[@]}" "nano4:$NANO_WORK/logs/" "$OUT/nano4/logs/" &&
  "${RSYNC[@]}" "nano4:$NANO_WORK/fetch.sha256" "$OUT/nano4/fetch.sha256" || die "rsync from nano4 failed"
  sed -e 's|  outputs/isolation/G41/|  |' -e 's|  logs/|  nano4/logs/|' "$OUT/nano4/fetch.sha256" | (cd "$OUT" && sha256sum -c --quiet) ||
    die "a fetched file fails its sha256"
  "$PY" - "$MANIFEST" "$acct" "$ACCOUNT" "$(now)" <<'EOF'
import json, re, sys
from datetime import datetime
from pathlib import Path
path, acct, account, now = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
data = json.loads(path.read_text())
hours = lambda limit: sum(int(part) * 60 ** (2 - i) for i, part in enumerate(limit.split("-")[-1].split(":"))) / 3600 + (
    int(limit.split("-")[0]) * 24 if "-" in limit else 0)
cost = []
for line in acct.splitlines():
    job, name, partition, state, code, elapsed, raw, limit, submit, start, end, node, tres = line.split("|")
    gpus = int((re.search(r"gres/gpu(?::[^=,]*)?=(\d+)", tres) or [0, 1])[1])
    gpu_hours = gpus * int(raw) / 3600
    wait = (datetime.fromisoformat(start) - datetime.fromisoformat(submit)).total_seconds() if start[:1].isdigit() else None
    cost.append({"account": account, "job_id": int(job), "name": name, "partition": partition, "state": state,
                 "exit_code": code, "elapsed": elapsed, "node": node, "gpus": gpus, "gpu_hours": round(gpu_hours, 4),
                 "requested_gpu_hours": round(gpus * hours(limit), 4), "su": round(60 * gpu_hours, 2),
                 "queue_wait_s": wait, "alloc_tres": tres})
data["cost"] = cost
data["cost_total"] = {"gpu_hours": round(sum(c["gpu_hours"] for c in cost), 4), "su": round(sum(c["su"] for c in cost), 2),
                      "note": "60 SU per GPU hour (nano4 rule); quote the iService charge once it posts"}
data["archive_status"] = f"fetched to outputs/isolation/G41 and sha256-checked at {now}; nano4 job paths not yet deleted"
path.write_text(json.dumps(data, indent=1) + "\n")
for c in cost:
    print(f"job {c['job_id']} {c['name']} {c['state']} on {c['partition']}/{c['node']}: {c['elapsed']} elapsed, "
          f"{c['gpu_hours']:.3f} of {c['requested_gpu_hours']:.2f} requested GPU hours, {c['su']:.1f} SU, "
          f"queue wait {c['queue_wait_s']} s")
print(f"running total for this job directory: {data['cost_total']['gpu_hours']:.3f} GPU hours, {data['cost_total']['su']:.1f} SU")
print("reflection (1-3 lines into job.yaml cost_reflection): idle GPU time (model loads per run), queue wait, "
      "requested beyond used, and one change for the next job")
EOF
  push_manifest
  echo "fetched and checked into $OUT. Next safe action, after the results are reviewed and before $DELETE_JOB:"
  echo "  delete exactly $NANO_HOME and $NANO_WORK (realpath-checked, no job running); _shared stays until $DELETE_SHARED"
}

node() {  # node smoke|main: inside the Slurm job, from the staged checkout
  local phase=$1 seconds=180 repeats="r1 r2" set=main GPU APPTAINER provenance repeat arm run
  [ "$phase" = smoke ] && seconds=30 repeats=smoke set=smoke
  [ -n "${SLURM_JOB_ID:-}" ] || die "node runs inside the G41 Slurm job"
  python3 -c 'import sys; sys.exit(sys.version_info < (3, 7))' || die "$(hostname) has no python3 3.7 or later"
  APPTAINER=$(command -v apptainer || command -v singularity) && command -v nvidia-cuda-mps-control > /dev/null ||
    die "$(hostname) has no apptainer, singularity or nvidia-cuda-mps-control"
  GPU=$(gpu_uuid) || exit 1
  echo "$(now) node $(hostname), GPU $GPU, CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}, $APPTAINER, $(python3 --version)"
  [ -z "$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader)" ] || die "the job's GPU is busy"
  (cd "$NANO_SHARED" && sha256sum -c --quiet "$R_SUMS") || { echo "a shared asset fails its sha256: a provenance bug"; exit 3; }
  provenance=$(python3 -c 'import json, sys; p = json.load(open(sys.argv[1])); p.update(assets_verified=True, sif_sha256_ss=sys.argv[2], sif_sha256_vggt=sys.argv[3]); print(json.dumps(p))' \
    G41_PROVENANCE.json "$SS_SIF_SHA" "$RECON_SIF_SHA")
  for repeat in $repeats; do
    for arm in $([ "$repeat" = r2 ] && echo "$REVERSED" || echo "$ARMS"); do
      run=$OUT/$repeat/$arm
      if [ -f "$run/check.json" ]; then
        python3 -c 'import json, sys; c = json.load(open(sys.argv[1])); sys.exit(1 if c["bugs"] or c["foreign"] else 0)' "$run/check.json" ||
          { echo "$run failed its checks in an earlier attempt"; exit 3; }
        python3 -c 'import json, sys; sys.exit(json.load(open(sys.argv[1]))["slurm_job"] != sys.argv[2])' "$run/meta.json" "$SLURM_JOB_ID" &&
          continue
      fi
      [ -e "$run" ] && mkdir -p "$OUT/_aborted" && mv "$run" "$OUT/_aborted/${repeat}_${arm}_$(date +%s)"
      for _ in $(seq 60); do
        [ -z "$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader)" ] && break
        sleep 1
      done
      echo "$(now) $repeat $arm"
      python3 "$G41" arm --arm "$arm" --run "$run" --seconds "$seconds" --launcher apptainer --apptainer "$APPTAINER" \
        --where nano4 --gpu "$GPU" --pipe "/tmp/mps-$SLURM_JOB_ID" --repo "$ROOT" --streamsplat "$R_SS" \
        --vggt-src "$R_VGGT/src" --weights "$R_WEIGHT" --video "$R_VIDEO" --torch-home "$R_TORCH" \
        --ss-image "$R_SS_SIF" --recon-image "$R_RECON_SIF" --provenance "$provenance" || exit 1
      python3 "$G41" check --run "$run"
      case $? in
        0) ;;
        3|4) echo "$run: a bug check failed (another process on the GPU counts here)"; exit 3 ;;
        *) die "the check of $run crashed" ;;
      esac
    done
  done
  python3 "$G41" metrics --out "$OUT" --set "$set" --pins "$(pins)"
}

in_window() {  # in_window [minutes]: now and that many minutes later are between 01:00 and 06:00 Asia/Taipei
  local hour later
  hour=$(TZ=Asia/Taipei date +%-H)
  later=$(TZ=Asia/Taipei date -d "+${1:-0} minutes" +%-H)
  [ "$hour" -ge 1 ] && [ "$hour" -lt 6 ] && [ "$later" -ge 1 ] && [ "$later" -lt 6 ] && return
  die "the fallback runs between 01:00 and 06:00 Asia/Taipei only, ${1:-0} minutes ahead; it is $(TZ=Asia/Taipei date +%H:%M) there: rerun local next night to resume"
}

mps_free() {  # the kernel keeps 15 characters of a process name: nvidia-cuda-mps for the control daemon and the server
  pgrep -x nvidia-cuda-mps > /dev/null && die "an MPS daemon is running on this machine (any user): not starting"
  nvidia-smi -q | grep -q nvidia-cuda-mps-server && die "nvidia-smi lists an MPS server: not starting"
  return 0
}

local_run() {  # local_run <repeat> <arm>: resumable; a run with another process on the GPU runs once more
  local run=$OUT/r$1/$2 key=r$1_$2 state
  while :; do
    if [ -f "$run/check.json" ]; then
      state=$("$PY" -c 'import json, sys; c = json.load(open(sys.argv[1])); print("bug" if c["bugs"] else "foreign" if c["foreign"] else "clean")' "$run/check.json")
      case $state in
        clean) return ;;
        bug) echo "$run: a bug check failed; read $run/check.json"; exit 3 ;;
      esac
      [ -f "$run/contaminated_twice" ] && return
      if ls "$OUT/_redo" | grep -q "^${key}_contaminated_"; then
        touch "$run/contaminated_twice"
        echo "$run: another process on the GPU twice; kept and marked"
        return
      fi
      mv "$run" "$OUT/_redo/${key}_contaminated_$(date +%s)"
    elif [ -e "$run" ]; then
      mv "$run" "$OUT/_aborted/${key}_$(date +%s)"
    fi
    in_window
    mps_free
    awk '{ exit !($1 >= 8) }' /proc/loadavg && recon_quiet_cpu
    wait_free
    in_window "$RUN_MINUTES"
    mps_free
    echo "$(now) r$1 $2"
    "$PY" "$G41" arm --arm "$2" --run "$run" --seconds 180 --launcher docker --where local --gpu "$GPU" \
      --pipe "/tmp/mps-g41-$$" --repo "$ROOT" --streamsplat "$(readlink -f third_party/StreamSplat)" \
      --vggt-src "$(readlink -f third_party/StreamVGGT/src)" --weights "$(readlink -f third_party/weights/streamvggt/model.safetensors)" \
      --video "$(readlink -f third_party/data/kitti360/kitti360.mp4)" --torch-home "$TORCH_HUB" --ss-image "$SS_IMAGE" \
      --recon-image "$RECON_IMAGE" --provenance "$PROVENANCE" || exit 1
    "$PY" "$G41" check --run "$run"
    case $? in 0|3|4) ;; *) die "the check of $run crashed" ;; esac
  done
}

local_fallback() {
  local repeat arm
  in_window
  OUT=$OUT/local
  . bench/sweep_lib.sh
  . bench/recon_lib.sh
  check_no_mps
  mps_free
  [ -z "$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader)" ] || die "the GPU is busy: not starting"
  clean_tree
  pinned third_party/StreamSplat "$SS_COMMIT"
  pinned third_party/StreamVGGT "$VGGT_COMMIT"
  assets_ok
  [ "$(docker image inspect --format '{{.Id}}' "$SS_IMAGE")" = "$SS_IMAGE_ID" ] || die "$SS_IMAGE is not image $SS_IMAGE_ID"
  [ "$(docker image inspect --format '{{.Id}}' "$RECON_IMAGE")" = "$RECON_IMAGE_ID" ] || die "$RECON_IMAGE is not image $RECON_IMAGE_ID"
  mkdir -p outputs/live
  GPU=$(gpu_uuid) || exit 1
  PROVENANCE=$(printf '{"commit": "%s", "dirty": false, "streamsplat_commit": "%s", "streamvggt_commit": "%s", "assets_verified": true, "image_id_ss": "%s", "image_id_vggt": "%s"}' \
    "$(git rev-parse HEAD)" "$SS_COMMIT" "$VGGT_COMMIT" "$SS_IMAGE_ID" "$RECON_IMAGE_ID")
  recon_quiet_cpu
  for repeat in 1 2; do
    for arm in $([ "$repeat" = 2 ] && echo "$REVERSED" || echo "$ARMS"); do
      local_run "$repeat" "$arm"
    done
  done
  "$PY" "$G41" metrics --out "${OUT%/local}" --set local --pins "$(pins)"
}

case ${1:-} in
  stage|smoke|submit|fetch|node) [[ $G41_NANO_USER =~ ^[a-z_][a-z0-9_-]*$ ]] || die "set G41_NANO_USER to the nano4 user" ;;
esac
case ${1:-} in
  stage) stage ;;
  smoke) submit_phase smoke ;;
  submit) submit_phase main ;;
  fetch) fetch ;;
  local) local_fallback ;;
  metrics) exec "$PY" "$G41" metrics --out "$OUT" --set "${2:-main}" --pins "$(pins)" ;;
  node) node "${2:?smoke or main}" ;;
  *) echo "usage: $0 stage|smoke|submit|fetch|local|metrics [main|smoke|local]"; exit 2 ;;
esac
