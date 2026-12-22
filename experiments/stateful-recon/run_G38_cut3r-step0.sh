#!/usr/bin/env bash
# G38 (LOG.md): plan `misty-painting-summit`, registration two, approved in plan mode on 11 December 2026.
#
# Question. The authors' CUT3R weights under TTT3R's code, with both state update rules (cut3r, ttt3r): how long does
# one frame take on the RTX 6000 Ada and how much memory does it hold; does the time stay flat as the sequence grows;
# does CUT3R's own attention path (SDPA, return_attn=False) at 512x384 reproduce the three published speeds; what
# does TTT3R's path (return_attn=True) add, and do the two rules run equally fast? Exploratory lane.
#
# Borrowed. CUT3R (CVPR 2025, arXiv 2501.12387, CUT3R/CUT3R @ 8bc15dc): table 4, 512x384, 17.00 FPS; table 2 (512x144,
# A100, 16.58 FPS) encodes the whole sequence in one batch and is listed, not reproduced. TTT3R (ICLR 2026, arXiv
# 2509.26645, Inception3D/TTT3R @ edd6d8c, the code run here): "20 FPS, 6 GB, the same as CUT3R", one 48 GB GPU, frame
# by frame. StreamVGGT v2 table 7's CUT3R row (A800, 512x384, 99-102 ms per frame) is the primary reference: it times
# the last frame at the same resolution; table 8's 102.5 ms supports it. Weights cut3r_512_dpt_4_64.pth (sha256 in
# third_party/weights/SHA256SUMS), converted once by S2 (`convert` below) into a plain state_dict.
#
# Data. G37's sequence: the 64-frame KITTI-360 clip (third_party/data/kitti360/kitti360.mp4, 448x336) played back and
# forth, 0..63, 62..1, 2..63, ..., to 200 frames, at 512x384 (the authors') and 512x288 (ours, the phone's frame); no
# reset (speed does not depend on it, the state has a fixed size).
#
# Arms. All B = 1, fp32 with autocast off (inference_recurrent_lighter's setting), TF32 on as the authors' import sets
# it, bench/cut3r_step.py's step() (after the equivalence checks), outputs kept on the GPU.
#   step 0  cut3r-384-sdpa  512x384 cut3r return_attn=False  CUT3R's own attention path; table 7, CUT3R table 4; R1 R2
#           cut3r-384       512x384 cut3r return_attn=True   TTT3R's default path; TTT3R's 20 FPS; R4
#           ttt3r-384       512x384 ttt3r return_attn=True   R3's matched pair with cut3r-384
#   step 1  cut3r-288 and ttt3r-288 (return_attn=True); cut3r-288-sdpa, whose matched control is cut3r-288
# ttt3r cannot run with return_attn=False in the authors' code: its gate reads the cross-attention logits.
# Step 0's three arms interleaved, 2 repeats; only if R1-R4 all hold, step 1's three arms, interleaved, 2 repeats.
#
# Metrics. Per frame: model time (CUDA events around encoder, recurrent rollout, pose memory update and head), wall
# time with upload and download; peak allocated (reset before every frame), reserved, per-user state bytes
# (state_feat + mem), weight bytes. Flatness: median of frames 190-200 over median of frames 10-20, for time and for
# peak. The two paths: *-sdpa against the same resolution's return_attn=True arm, as time ratio, peak difference and
# output difference.
# Null. Reproduction: table 7's CUT3R row (101 ms) first, CUT3R table 4 (59 ms) and TTT3R (50 ms) beside it; the same
# protocol on another GPU. Their memory numbers are whole-run peaks with accumulated outputs, not per-frame peaks, and
# are not compared. The sdpa arms: the same resolution's return_attn=True arm. The two rules: each other.
#
# Thresholds, fixed before any number; each must hold in every repeat, and every repeat's value is reported:
#   R1 cut3r-384-sdpa, median model time of frames 10-200 <= 2.5 x 101 ms (the plan rounds it to 253); ratios to 59
#      and 50 ms reported.
#   R2 cut3r-384-sdpa, time flatness in 0.95-1.10.
#   R3 ttt3r-384 / cut3r-384 median time <= 1.15 (the authors say equal).
#   R4 cut3r-384, median model time of frames 10-200 <= 2.5 x 50 ms (125).
# Gate: unless R1-R4 all hold, exit 2 with no step 1; CUT3R stays out of the server and the user decides in plan mode.
# A failed R2 is G38's result as it stands; a bug found afterwards is fixed in a commit and rerun under a new number
# with the same thresholds.
#
# Registered predictions (estimates):
#   P1 R1 holds, cut3r-384-sdpa 60-150 ms per frame; R2 holds.
#   P2 cut3r-384 is 1.05-1.4x cut3r-384-sdpa (explicit matmul plus 1.59 GB of cloned logits); R3 holds with a ratio of
#      1.00-1.10; R4 holds.
#   P3 *-288 takes 0.75-0.95x the time of *-384 (576 against 768 patches, but the state stays 768 tokens).
#   P4 peak allocated at 512x384: sdpa 3.5-5 GB; return_attn=True 5-7.5 GB.
#   P5 cut3r-288-sdpa against cut3r-288: outputs equivalent (the sdpa tolerance below), time 0.7-0.95x, peak 1.0-1.5
#      GB lower. If not equivalent, that path is not the serving default; the numbers are reported.
#   P6 ranking only: N_c = floor(0.89 s / wall) is an upper bound, cut3r-288-sdpa 6-12 users; 3.75 MiB of state per
#      user means memory does not bound CUT3R at <= 200 frames, B = 1.
#
# Bug checks (exit 3, no numbers):
#   curope: no pos_embed.py:122 warning on import, and RoPE2D bound to the compiled CUDA kernel.
#   Load: S2's state_dict, weights_only=True, torch.nn.Module.load_state_dict(model, sd, strict=True) with no missing
#   and no unexpected keys, both lists in checks/.
#   Equivalence: on the same 12 frames, step() against the authors' inference_recurrent_lighter under both rules,
#   pts3d_in_self_view, pts3d_in_other_view, conf and camera_pose, max relative difference <= 1e-5 (expected bitwise
#   equal). Positive controls: cut3r against ttt3r from frame 3 on >= 1e-3, a one-frame shift >= 1e-2.
#   The sdpa path (another kernel, so values may differ): pts3d_in_self_view relative difference median <= 1e-3 and
#   99th percentile <= 1e-2, camera translation within 1e-3 of the trajectory's extent, rotation within 0.1 degree.
#   Every run: no NaN, conf >= 1, state exactly 3,932,160 B, peak flatness <= 1.05, peak <= 8 GB at 512x384.
#   S5's hygiene (bench/recon_lib.sh).
#
# Operational reading, fixed before any number (readings, not changes):
# - Frames are resized from the clip with PIL bilinear, as the server makes its 512x288 frames. The warm-up is the
#   sequence's first 5 frames, after which the state is cleared. Frame numbers are 1-based, windows inclusive.
# - step() is one frame of forward_recurrent_lighter (model.py:1180-1286) without the per-frame to_cpu and reset; it
#   passes true_shape on the GPU as the authors do, so the head's wrapper syncs once per frame inside the model time.
# - Wall time covers the upload of the uint8 frame, normalisation, step() and the download of pts3d_in_self_view,
#   conf_self and camera_pose (what a server streams); nothing else leaves the GPU.
# - The equivalence statistic is max |a - b| / max |b| per output over the frames; the positive controls use it over
#   frames 3-12 (cut3r against ttt3r) and over ours at frame k + 1 against the authors' at k. All bug checks run at both
#   resolutions. The sdpa check compares against the authors' cut3r path; its relative difference is per pixel,
#   |a - b| / |b| of the 3-vectors; the extent is the diagonal of the reference translations' bounding box; rotation is
#   the geodesic angle. P5's equivalence is read over the 200 frames of each repeat pair, on every 8th pixel in each
#   axis (outputs.npz), and reported without an exit.
# - S2's "793.3M values" counts the values in distinct storages (1,248 tensors share 1,236 storages; counted per tensor
#   it is 803.3M); the weight bytes count each storage once too (DPT's scratch.layer_rn holds layer1_rn..layer4_rn
#   again). R1's bound is applied as 2.5 x 101 = 252.5 ms. "8 GB" is 8e9 bytes. R3 pairs repeats by number.
# - A contaminated run (another process on the GPU in its smi.jsonl) is rerun once; a second contaminated run is kept,
#   marked, and enters the metrics as it is.
#
# Known when this header was written, before any GPU run: S2 ran (`convert`, image recon:05682bc-edd6d8c, id adddf97cd384):
# 1,248 tensors in 1,236 storages, 793,307,858 fp32 values, the four key shapes as audited, the weights_only reload
# equal to the source (checks/convert.json); the CPU strict load found no missing and no unexpected keys, and RoPE2D
# bound to curope's .so with no warning (checks/load_cpu.json, checks/curope_cpu.json); converted sha256 59dc706b05fc;
# the loaded model's weight bytes, each storage once, 3,173,231,432 (scratch/g38-weight-bytes).
# A CPU run of check() on 4 frames with curope's kernel transcribed into PyTorch (curope is CUDA-only), in
# outputs/stateful-recon/scratch/g38-cpu-check: step() bitwise equal to inference_recurrent_lighter for both rules at
# both resolutions, both positive controls far above their bounds, the SDPA path within its tolerance. Not a result,
# and it does not cover the CUDA kernels, the timing code in run() or the GPU hygiene.
#
# Frozen while this runs: this file, bench/cut3r_step.py, bench/recon_lib.sh, bench/sweep_lib.sh, docker/recon/*,
# third_party/TTT3R @ edd6d8c (the runner stops unless the clone is a clean checkout of it, and stamps the commit into
# every meta.json), third_party/weights/SHA256SUMS (with the converted file's sha256).
#
# Usage: bash experiments/stateful-recon/run_G38_cut3r-step0.sh convert   (S2 on the CPU, once)
#        bash experiments/stateful-recon/run_G38_cut3r-step0.sh           (resumable; exit 2 at the gate)
#        bash experiments/stateful-recon/run_G38_cut3r-step0.sh metrics   (re-derive outputs/stateful-recon/G38/metrics.json)
set -u
cd "$(dirname "$0")/../.."
ROOT=$PWD
PY=python3
OUT=$(realpath -m "${G38_OUT:-outputs/stateful-recon/G38}")
. bench/sweep_lib.sh
. bench/recon_lib.sh
CHECKS=$OUT/checks
TTT3R_SRC=$(realpath third_party/TTT3R/src)
WEIGHTS_DIR=$(realpath third_party/weights)
ORIGINAL=cut3r/cut3r_512_dpt_4_64.pth
CONVERTED=cut3r/cut3r_512_dpt_4_64.state_dict.pt
WEIGHTS=$WEIGHTS_DIR/$CONVERTED
VIDEO=$(realpath third_party/data/kitti360/kitti360.mp4)
STEP=$ROOT/bench/cut3r_step.py
TTT3R_COMMIT=edd6d8c000aaf2ef0f588403e1b3bd3300a54cc4
OFFLINE=(--network none --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$ROOT/bench:$ROOT/bench:ro")
CPU=(--cpus 8 -e OMP_NUM_THREADS=8)
GPU=(--gpus all -e PYTHONPATH="$TTT3R_SRC" -v "$TTT3R_SRC:$TTT3R_SRC:ro" -v "$WEIGHTS:$WEIGHTS:ro" -v "$VIDEO:$VIDEO:ro")
mkdir -p "$CHECKS"

convert() {  # the original is unpickled only in a container without TTT3R's code; the strict load runs in another
  if sums_ok "$CONVERTED"; then
    echo "ok       $CONVERTED"
    return
  fi
  grep -q "  $CONVERTED\$" "$WEIGHTS_DIR/SHA256SUMS" && { echo "$WEIGHTS does not match its line in SHA256SUMS"; exit 1; }
  sums_ok "$ORIGINAL" || { echo "$WEIGHTS_DIR/$ORIGINAL is missing or fails its sha256"; exit 1; }
  local staging staged
  staging=$(realpath -m outputs/stateful-recon/weights)
  staged=$staging/$(basename "$CONVERTED")
  mkdir -p "$staging"
  rm -f "$staged"
  docker run --rm "${OFFLINE[@]}" "${CPU[@]}" -v "$WEIGHTS_DIR/$ORIGINAL:$WEIGHTS_DIR/$ORIGINAL:ro" \
    -v "$staging:$staging" -v "$CHECKS:$CHECKS" "$RECON_IMAGE" \
    python -B "$STEP" convert-weights "$WEIGHTS_DIR/$ORIGINAL" "$staged" "$CHECKS" > "$CHECKS/convert.log" 2>&1
  recon_verdict $? "the conversion" "$CHECKS/convert.log"
  docker run --rm "${OFFLINE[@]}" "${CPU[@]}" -e PYTHONPATH="$TTT3R_SRC" -v "$TTT3R_SRC:$TTT3R_SRC:ro" \
    -v "$staged:$staged:ro" -v "$CHECKS:$CHECKS" "$RECON_IMAGE" \
    python -B "$STEP" load-check "$staged" "$CHECKS" > "$CHECKS/load_cpu.log" 2>&1
  recon_verdict $? "the strict load on the CPU" "$CHECKS/load_cpu.log"
  mv "$staged" "$WEIGHTS"
  (cd "$WEIGHTS_DIR" && sha256sum "$CONVERTED" >> SHA256SUMS)
  echo "ok       $CONVERTED, sha256 $(grep "  $CONVERTED\$" "$WEIGHTS_DIR/SHA256SUMS" | cut -c1-12)..."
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
recon_pinned third_party/TTT3R "$TTT3R_COMMIT"
[ "${1:-}" = convert ] && { convert; exit; }
sums_ok "$CONVERTED" || { echo "$WEIGHTS is missing or fails its sha256: run this runner's convert first"; exit 1; }
RECON_PROVENANCE=$("$PY" -c 'import json, sys; print(json.dumps(dict(zip(("weights", "weights_sha256", "ttt3r_commit"), sys.argv[1:]))))' \
  "$CONVERTED" "$(grep "  $CONVERTED\$" "$WEIGHTS_DIR/SHA256SUMS" | cut -d' ' -f1)" "$TTT3R_COMMIT")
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
for rep in 1 2; do
  for arm in cut3r-384-sdpa cut3r-384 ttt3r-384; do
    arm_run "$arm" "$rep"
  done
done
report
gate=$("$PY" -c 'import json, sys; m = json.load(open(sys.argv[1])); print("missing" if not m["step0_complete"] else m["step0_reproduced"])' \
  "$OUT/metrics.json")
[ "$gate" = missing ] && { echo "a step-0 run is missing: a bug"; exit 1; }
if [ "$gate" != True ]; then
  echo "gate: R1-R4 do not all hold; no step 1, as registered (CUT3R stays out of the server, the user decides)"
  exit 2
fi

# step 1
for rep in 1 2; do
  for arm in cut3r-288 ttt3r-288 cut3r-288-sdpa; do
    arm_run "$arm" "$rep"
  done
done
report
echo "G38 done"
