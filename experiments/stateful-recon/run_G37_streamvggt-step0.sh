#!/usr/bin/env bash
# G37 (LOG.md): plan `misty-painting-summit`, registration one, approved in plan mode on 11 December 2026.
#
# Question. How do the per-frame time and memory of the released StreamVGGT grow with the number of frames in its KV
# cache on the RTX 6000 Ada? In the authors' setting (518x392, one bf16 autocast over the sequence, three heads,
# outputs kept on the GPU, no trimming), does it reproduce v2's table 7? With the cache trimmed to frame 0 plus the
# latest W frames, what does one user's frame cost, and how much memory does each user hold? Exploratory lane.
#
# Borrowed. StreamVGGT, arXiv 2507.11539v2, section 4.6 with table 7 (the primary reference), table 8
# (a weaker one) and table 10 (the FlashAttention ablation); code wzzheng/StreamVGGT @ 05682bc, weights
# streamvggt/model.safetensors (sha256 in third_party/weights/SHA256SUMS). The claim: on an A800 at 518x392 with FA2
# the last frame's time grows linearly from 63 ms at 1 frame to 216 ms at 40 (3.9 ms per frame), and memory by 0.115
# GB per frame. Not a target: v1's figure 2 and v2's table 14 (near-constant time), withdrawn by the authors in issue #21.
#
# Data. The 64-frame KITTI-360 clip (third_party/data/kitti360/kitti360.mp4, 448x336) played back and forth, 0..63,
# 62..1, 2..63, ..., to 200 frames (time and memory depend on the shape, not the content; 200 frames evict W = 64 more
# than 130 times). 518x392 is the authors' (the clip resized); 518x294 is ours (the phone's 512x288 frame, bicubic to
# 518x294, as the server will). No DAVIS: at one keyframe per second its val sequences give 2-5 frames. No held-out
# set: the same frames enter every point of a cost measurement.
#
# Arms. All B = 1, bf16 autocast, torch.inference_mode, one autocast context over the whole sequence (the authors'
# way), bench/streamvggt_step.py's step() after the equivalence check. SDPA is forced onto the flash kernel,
# sdp_kernel(enable_flash=True, enable_math=False, enable_mem_efficient=False), the authors' FA2; if it cannot be
# selected the runner exits 3, a protocol difference to re-register, not a failed reproduction.
#   step 0  full-392   518x392  camera, depth, point; outputs kept on the GPU (as inference())  no trimming
#                      40 frames x 5 repeats (R1, R2; named full-392-40) and 200 frames x 2 repeats (R3)
#           w50-392    518x392  the same                           frame 0 + the latest 50  200 frames x 2 (table 8)
#   step 1  full-294   518x294  camera, point (the server needs the point map and the pose)  no trimming
#           w4-294 w9-294 w16-294 w32-294 w64-294  518x294  the same  frame 0 + the latest W
#           the six arms interleaved, 2 repeats of 200 frames; only if R1-R3 all hold.
# W = 9 is the training context, 4 lies below it, 16-64 double up to about 4.7 GiB of cache per user. The matched
# control is full-294: it differs from each w arm only in trimming (same frames, same step()). Frames 1 to W + 1 have
# identical caches in both, an A/A noise floor; the trimming itself is timed with CUDA events. Skipping the depth head
# is the serving setting, not the authors'.
#
# Metrics. Per frame: model time (CUDA events around the whole step, aggregator plus every head that ran, without
# upload and download), the aggregator alone (VGGT's convention; the paper does not say which, both are reported),
# wall time with upload and download, and in the w arms the trimming time. Memory: peak allocated (reset before every
# frame), reserved, the bytes of both caches (the sum of the k and v nbytes), and the resident set after loading
# (weights plus the bf16 copies, once, after the warm-up). Per user resident = cache bytes; per step transient = peak
# minus the allocation before the step. Serving numbers from the curves: t(W) = median model time of frames 100-200;
# c(W) = cache bytes once the window is full; wall(W) the same as t(W) with wall time. Reported without a threshold:
# each w arm's outputs on frames 41-200 against full-294's (median relative point map error, pose translation gap),
# how much the window changes the output, which is not quality.
#
# Null. Reproduction: v2's table 7 (the same protocol on another GPU); table 8 is reported only. The authors' numbers
# are not a null for our serving numbers. The windows: full-294.
#
# Thresholds, fixed before any number, on full-392; each must hold in every repeat, the range over repeats is reported,
# and all three together are "reproduced":
#   R1 memory slope: the 40-frame runs' per-frame peak against the frame number, a linear fit over frames 1-40, has a
#      slope of 0.09-0.14 GB per frame (table 7: 0.115; the cache alone: 0.1026). Absolute peak, peak minus the
#      resident set and cache bytes are reported without a threshold (the paper does not define its number).
#   R2 time level (one-sided): the 40-frame runs' model time, a linear fit over frames 5-40, predicts at frames 1, 10
#      and 40 no more than 2.5x table 7 (157.5, 300, 540 ms; the plan rounds the first to 158). Below 0.8x is not a
#      failure but is flagged "protocol may differ" and the entry must explain it.
#   R3 time shape: the 200-frame runs' model time, a linear fit over frames 5 to the last completed frame, R^2 >= 0.95,
#      slope <= 9.8 ms per frame (2.5x 3.9), fitted t(40)/t(1) in 2.3-5.1 (0.67-1.5x table 7's 3.43). Frame 200
#      against table 8's 733 ms is reported only.
#   OOM: the frame is recorded; R3 uses the last completed frame; an OOM before frame 40 fails R1-R3; an OOM is not a
#   bug.
# Gate: unless R1-R3 all hold, exit 2 with no step 1: the released code does not reproduce the paper, StreamVGGT stays
# out of the server (no registration of the plan's step 6) and the user decides in plan mode. A bug found after the
# numbers leaves this run as G37's result; the fix is committed and rerun under a new number with the same thresholds.
#
# Registered predictions (estimates):
#   P1 R1 holds; per frame the cache grows by exactly 102.3 MB + 0.26 MB (392) and 76.9 MB + 0.26 MB (294);
#      full-392's peak at frame 40 is the resident set (about 6.8 GB) plus 4.5-5.5 GB.
#   P2 R2 and R3 hold, at 0.85-2.1x table 7.
#   P3 w50-392 at frame 200 takes 0.85-2.1x 220 ms; its peak is the resident set plus 5.5-6.5 GB.
#   P4 the w arms are flat once the window is full: t(W) is within 10% of full-294's linear fit at frame W + 2; beyond
#      25% the copy in trimming is not negligible, and the audit's approach B (a ring buffer) gets its own entry.
#   P5 at 518x294 t(W) is about a + b (W + 2), a 50-130 ms, b 2-6 ms per frame; c(W) = (1 + W)(73.3 MiB + 256 KiB).
#   P6 ranking only, not a decision: N_c(W) = floor(0.89 s / wall(W)) bounds the users compute allows (G16's 0.89 is
#      calibrated on the server's back-to-back rate with upload; no point-cloud conversion or streaming here);
#      N_m(W) = floor((49,140 MiB - resident - transient peak - 2,048 MiB) / c(W)). No W in the grid has N_m < N_c.
#
# Bug checks (exit 3, no numbers):
#   Equivalence: on the same 12 frames, step() in the authors' mode against model.inference(), pts3d, conf, depth and
#   camera_pose, max relative difference <= 1e-4 (expected bitwise equal). Positive control: a one-frame shift >= 1e-2.
#   Window: W = 4 over 12 frames (7 trims). After every trim, slot 0 of each layer's k and v is bitwise frame 0's from
#   step 1; exactly 1 + W slots; layer 0 (whose k and v do not depend on the cache) has in its last W slots the latest
#   W frames' own layer-0 k and v, computed alone; the camera cache starts with frame 0's 4 entries, 4 (1 + W) in all.
#   Positive control: dropping slot 0 on purpose must fail.
#   Resolution: 518x294 and 518x392 pass the multiple-of-14 check; no NaN; conf >= 1.
#   SDPA: one profiled step, global attention's kernel name contains flash.
#   S5's hygiene (bench/recon_lib.sh).
#
# Operational reading, fixed before any number (readings, not changes):
# - The flash-only setting wraps the aggregator alone (flash_aggregator). Around the whole step it would stop every
#   run in the camera head, which runs in fp32 with autocast off (streamvggt.py:126) while the flash kernel takes only
#   fp16 and bf16; the DPT heads have no attention. The authors' FA2 is the aggregator's attention, the one the SDPA
#   check names. The equivalence check runs inference() under the same flash-only aggregator.
# - Frames: 518x392 is the clip resized bicubically, as the authors' load_fn crop mode does (this clip needs no crop);
#   518x294 is the clip resized to 512x288 with PIL bilinear (G38's server frame), then bicubically. The warm-up is the
#   sequence's first 5 frames inside the same autocast context (the bf16 weight copies persist), after which the state
#   is cleared and the resident set read. Frame numbers are 1-based, windows inclusive; the 40-frame runs are the first
#   40 frames of the same sequence, named full-392-40_r<k>.
# - trim() runs after every step, so a frame attends to at most 1 + W cached frames plus itself, which is full-294's
#   frame W + 2 (P4).
# - Model time excludes the trimming. Wall time covers the upload of the uint8 frame, normalisation, step(), the
#   trimming and the download of pts3d_in_other_view, conf and camera_pose (what a server streams). The 392 arms also
#   keep every frame's full outputs on the GPU, as inference() does; the 294 arms keep none.
# - Bounds stated as multiples are applied exactly (R2: 157.5, 300, 540 ms); R3's slope bound is the plan's 9.8 ms. A
#   GB is 1e9 bytes. R3's t(40)/t(1) uses the fitted line.
# - P4 uses the same repeat's full-294 fit over frames 5-200; N_m uses the run's resident set and its largest
#   transient; c(W) includes the camera cache. For step 7: the largest cache length c with full-294's fit <= 900 ms,
#   reported as ">= 200 (bound)" when the fit stays below 900 ms at frame 200.
# - The output differences use every 8th pixel in each axis (outputs.npz), |a - b| / |b| per pixel; the translation
#   is the pose encoding's first three values.
# - A contaminated run (another process on the GPU in its smi.jsonl) is rerun once; a second contaminated run is kept,
#   marked, and enters the metrics as it is.
#
# Known when this header was written, before any GPU run: S1, image recon:05682bc-edd6d8c (id adddf97cd384) imports
# streamvggt.models.streamvggt offline with only StreamVGGT's src/ mounted, torch 2.3.1+cu121. S3 (`load-check`):
# 1,797 tensors, 1,256,537,516 fp32 values, no missing and no unexpected keys (checks/load_cpu.json). A CPU run of
# check() on the first 8 of the 12 frames, in outputs/stateful-recon/scratch/g37-cpu-check: step() bitwise equal to
# inference() at both resolutions, the one-frame shift 0.63 or more, all 3 trims of W = 4 correct and the dropped-slot
# control failing each, global attention on the CPU's flash kernel. run() with CUDA's timers and memory calls stubbed
# (scratch/g37-cpu-run) completed w4-294 and full-392-40 on a few frames. On the CPU autocast is off, so all of this
# ran in fp32: not a result, and it does not cover bf16, the CUDA kernels, the timing or the GPU hygiene.
#
# Frozen while this runs: this file, bench/streamvggt_step.py, bench/cut3r_step.py (the clip and sequence helpers),
# bench/recon_lib.sh, bench/sweep_lib.sh, docker/recon/*, third_party/StreamVGGT @ 05682bc (the runner stops unless the
# clone is a clean checkout of it, and stamps the commit into every meta.json), third_party/weights/SHA256SUMS.
#
# Usage: bash experiments/stateful-recon/run_G37_streamvggt-step0.sh load-check   (S3 on the CPU)
#        bash experiments/stateful-recon/run_G37_streamvggt-step0.sh              (resumable; exit 2 at the gate)
#        bash experiments/stateful-recon/run_G37_streamvggt-step0.sh metrics      (re-derive outputs/stateful-recon/G37/metrics.json)
set -u
cd "$(dirname "$0")/../.."
ROOT=$PWD
PY=python3
OUT=$(realpath -m "${G37_OUT:-outputs/stateful-recon/G37}")
. bench/sweep_lib.sh
. bench/recon_lib.sh
CHECKS=$OUT/checks
SRC=$(realpath third_party/StreamVGGT/src)
WEIGHTS_DIR=$(realpath third_party/weights)
MODEL=streamvggt/model.safetensors
WEIGHTS=$WEIGHTS_DIR/$MODEL
VIDEO=$(realpath third_party/data/kitti360/kitti360.mp4)
STEP=$ROOT/bench/streamvggt_step.py
STREAMVGGT_COMMIT=05682bcb05683c4c71522e9cb618fc8ca349063c
OFFLINE=(--network none --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$ROOT/bench:$ROOT/bench:ro")
CODE=(-e PYTHONPATH="$SRC" -v "$SRC:$SRC:ro" -v "$WEIGHTS:$WEIGHTS:ro")
GPU=(--gpus all "${CODE[@]}" -v "$VIDEO:$VIDEO:ro")
mkdir -p "$CHECKS"

load_check() {  # S3
  docker run --rm "${OFFLINE[@]}" --cpus 8 -e OMP_NUM_THREADS=8 "${CODE[@]}" -v "$CHECKS:$CHECKS" "$RECON_IMAGE" \
    python -B "$STEP" load-check "$WEIGHTS" "$CHECKS" > "$CHECKS/load_cpu.log" 2>&1
  recon_verdict $? "the strict load on the CPU" "$CHECKS/load_cpu.log"
  touch "$CHECKS/load.ok"
}

report() {  # writes $OUT/metrics.json and prints every number the entry quotes
  docker run --rm "${OFFLINE[@]}" -v "$OUT:$OUT" "$RECON_IMAGE" python -B "$STEP" metrics "$OUT" \
    || { echo "the metrics failed"; exit 1; }
}

arm_run() {  # arm_run <arm> <repeat>
  local run=$OUT/$1_r$2
  recon_measure "$run" "${OFFLINE[@]}" "${GPU[@]}" -v "$run:$run" "$RECON_IMAGE" \
    python -B "$STEP" run "$WEIGHTS" "$VIDEO" "$1" "$run"
}

[ "${1:-}" = metrics ] && { report; exit; }
recon_pinned third_party/StreamVGGT "$STREAMVGGT_COMMIT"
sums_ok "$MODEL" || { echo "$WEIGHTS is missing or fails its sha256 (./reproduce.sh setup)"; exit 1; }
[ "${1:-}" = load-check ] && { load_check; echo "ok       S3, $CHECKS/load_cpu.json"; exit; }
[ -f "$CHECKS/load.ok" ] || load_check
RECON_PROVENANCE=$("$PY" -c 'import json, sys; print(json.dumps(dict(zip(("weights", "weights_sha256", "streamvggt_commit"), sys.argv[1:]))))' \
  "$MODEL" "$(grep "  $MODEL\$" "$WEIGHTS_DIR/SHA256SUMS" | cut -d' ' -f1)" "$STREAMVGGT_COMMIT")
recon_ready

# bug checks
if [ ! -f "$CHECKS/checks.ok" ]; then
  wait_free
  docker run --rm "${OFFLINE[@]}" "${GPU[@]}" -v "$CHECKS:$CHECKS" "$RECON_IMAGE" \
    python -B "$STEP" check "$WEIGHTS" "$VIDEO" "$CHECKS" > "$CHECKS/check.log" 2>&1
  recon_verdict $? "the bug checks" "$CHECKS/check.log"
  grep -q CHECKS_OK "$CHECKS/check.log" || { echo "the bug checks did not finish; read $CHECKS/check.log"; exit 3; }
  touch "$CHECKS/checks.ok"
fi

# step 0
for rep in 1 2 3 4 5; do
  arm_run full-392-40 "$rep"
  if [ "$rep" -le 2 ]; then
    arm_run full-392 "$rep"
    arm_run w50-392 "$rep"
  fi
done
report
gate=$("$PY" -c 'import json, sys; m = json.load(open(sys.argv[1])); print("missing" if not m["step0_complete"] else m["step0_reproduced"])' \
  "$OUT/metrics.json")
[ "$gate" = missing ] && { echo "a step-0 run is missing: a bug"; exit 1; }
if [ "$gate" != True ]; then
  echo "gate: R1-R3 do not all hold; no step 1, as registered (StreamVGGT stays out of the server, the user decides)"
  exit 2
fi

# step 1
for rep in 1 2; do
  for arm in full-294 w4-294 w9-294 w16-294 w32-294 w64-294; do
    arm_run "$arm" "$rep"
  done
done
report
echo "G37 done"
