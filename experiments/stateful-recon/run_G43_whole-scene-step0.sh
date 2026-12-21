#!/usr/bin/env bash
# G43 (LOG.md): G42's registration (plan `misty-painting-summit`, the whole-scene step 0, approved in plan mode on
# 14 December 2026), rerun from nothing after G42 stopped at bug check 6.
#
# Amendment, approved in plan mode on 14 December 2026. G42's S-repro averaged 16.98 dB over the 7 scenes against a
# registered 20.66 dB, so bug check 6 stopped it before any main arm. The 20.66 was a misquote: it is ZipSplat†'s row
# in S2Tok's tables 2 and 6 (Mip-NeRF 360, 50 views, Final); S2Tok's own row is 18.00 dB (Intermediate 19.16). Only
# that reference changes; every arm, metric, threshold and prediction is G42's. The images, clones, weights and
# stage A are G42's; stage B starts from nothing under outputs/stateful-recon/G43.
#
# Question. StreamSplat reconstructs from two keyframes and keeps no scene, so a user only sees the current view; the
# user decided to replace it with a model that accumulates the whole scene as 3D Gaussians. Of the two released
# feed-forward models that take an unposed image stream causally and do that, S2Tok and ReCoSplat, which one should the
# live server use, or neither? On the RTX 6000 Ada (driver 595.112.07): the GPU time of one scene update, the users one
# GPU holds at one update per user per second, the memory each user holds over a 3-minute session, and the quality of
# the whole scene from held-out views. Exploratory lane: these numbers choose a model; the report's numbers come from
# the later integration and capacity runs.
#
# Borrowed.
#   S2Tok, arXiv 2610.08978v1 (Applied Intuition); code Applied-Intuition-Open-Source/S2Tok @ 96e8f58; weights
#   s2tok/s2tok_252.pt (HF AppliedIntuitionResearch/S2Tok @ ddfa402, CC BY-NC 4.0). Claims used: tables 2 and 6,
#   Mip-NeRF 360, 50 views, Final PSNR 18.00 over 9 scenes (the quality reproduction); table 1, 81 ms per view on an
#   A100 (another card: listed, not compared).
#   ReCoSplat, arXiv 2603.09968v2 (3DV 2027); code peelstnac/ReCoSplat @ 2aed81e (the code release a6f1f68 plus a README
#   change); weights recosplat/recosplat.safetensors (HF chfrn/ReCoSplat @ 5d0da4d, MIT; the code has no licence file,
#   so it is run from the untracked clone and never copied here). Claim used: section 4.2 and figure 6, 256-view
#   streams at 224x224 in chunks of 8 on an RTX 6000 Ada, 45.1 frames/s on average and 41.1 at the end (about 177 and
#   195 ms per chunk). The paper has no Mip-NeRF 360 number, so ReCoSplat's quality is not reproduced.
#   OF3GS (arXiv 2606.03254) ranked third in the survey (about 0.4 s per frame, memory without a bound) and is not run.
#
# Stage A (`look`, no number). After `setup` and `build`, each upstream's own entry point, unchanged, on garden:
# S2Tok's demo.py (fp32, 252, --no_viewer; it writes scene.ply and frames.json) and ReCoSplat's scripts/infer_colmap.py
# (posed_calibrated with COLMAP's cameras, its best case; chunks 8/8; images/ at full resolution, because its loader
# checks each image's size against COLMAP's camera). The two .ply are opened in our viewer and shown to the user. A
# model that does not run, or whose .ply is empty or not finite, stops the runner (exit 3) and goes back to the user;
# nothing else is decided from stage A.
#
# Data (stage B). Mip-NeRF 360 at ~/datasets/mipnerf360/360_v2 (override MIPNERF360), the 7 scenes on this machine:
# bicycle, bonsai, counter, garden, kitchen, room, stump. images_4 in file-name order (the capture order), COLMAP's
# sparse/0 cameras (PINHOLE, centred principal point). Every 8th image (index % 8 == 0, the dataset's convention) is
# held out; the others are fed in order, and the first fed frame defines the world. Every frame is centre-cropped to a
# square and resized with PIL LANCZOS to the model's size (S2Tok 252, ReCoSplat 224). Every score renders at 224x224
# against the held-out image cropped and resized the same way. Limitation: neighbouring photos are about as far apart
# as a phone walked slowly at one or two frames per second; at 4-8 frames/s a real video's frames would be denser.
#
# Arms (stage B).
#   S-fp32      S2Tok, released config (max_scene_tokens 4000), fp32 with TF32 matmul allowed (as ReCoSplat sets globally)
#   S-bf16      S2Tok, precision bf16 (autocast and flash SDPA in its backbone)
#   S-bf16-16k  S2Tok, bf16, model.config.max_scene_tokens = 16000 (a config value; no code change)
#   R8          ReCoSplat, unposed_uncalibrated, chunks of 8 (the released size)
#   R4          ReCoSplat, unposed_uncalibrated, a first chunk of 8, then chunks of 4
#   S-repro     S2Tok, released fp32 (no TF32), the paper's 50-view protocol (appendices D.5 and E): 99 frames evenly over
#               the sequence, even ones context and odd ones targets; shorter side 252, width cut to a multiple of 14
# Quality: every arm on all 7 scenes once (the outputs are deterministic). Time: one more repeat of S-fp32, S-bf16,
# S-bf16-16k, R8 and R4 on bonsai, garden and kitchen (the CUT3R probe's scenes). Every run is a fresh container; the
# arms are interleaved, the second repeat in reverse order. S-repro runs first. No concurrent users: U is an upper bound
# from one stream.
#
# Metrics, fixed before any number.
#   Update time t. S2Tok: one frame's model.step(). ReCoSplat: one chunk, from the entry of the backbone's
#   forward_inference to the end of AccumulatingGaussians.add_adapter_output. torch.cuda.synchronize at both ends;
#   inputs already on the GPU. Each run first streams the scene's first 16 fed frames as a warm-up (discarded), then
#   the timed stream, whose first 10 updates are dropped too. t is the median of the remaining updates pooled over the
#   timing runs (3 scenes x 2 repeats); p95 is reported. Growth, reported: S2Tok's steps 170-180 against 10-20 where a
#   scene has them; ReCoSplat's last 3 chunks against chunks 2-4.
#   U = floor(0.9 s / t): one update per user per second, the user's choice at approval; ReCoSplat therefore takes its
#   chunk size in frames per second from each user.
#   Per-user memory at 3 minutes. S2Tok: the bytes of its SceneMemory tensors at 180 fed frames (scenes with fewer:
#   extrapolated linearly over their last 32 frames, capped at max_scene_tokens). ReCoSplat: the bytes in use of its KV
#   cache per retained view and of its accumulated Gaussians per frame, extrapolated to 180 x c frames (c = 8 or 4);
#   an extrapolation, labelled as one. The worst scene counts. U_mem = floor((total GPU memory - the largest peak
#   reserved of the arm's runs) / per-user memory at 3 minutes).
#   Quality Q (Final). After the stream, the final scene rendered at every held-out camera; PSNR per view, mean per
#   scene; Q is the median over the 7 scenes. Cameras: COLMAP poses relative to the first fed frame (both OpenCV),
#   intrinsics from COLMAP scaled to images_4, then to the crop and 224; the same for both models. One global scale per
#   model, scene and time point: the multiplier on COLMAP's translations that minimises the MSE on up to 16 fed frames
#   spread evenly over those fed so far (a log grid, then a finer one around its best; one procedure for both). No
#   per-view pose refinement, so ghosting from pose drift costs PSNR as it would in the browser.
#   Accumulation A. The held-out views in the last third of the sequence; per scene, the mean PSNR of the final scene
#   minus that of the first-update scene (S2Tok after the first fed frame, ReCoSplat after the first chunk), the latter
#   with its own scale fitted on those same views (the null gets its most favourable scale).
#   Reported only: Intermediate (each held-out view rendered from the scene of the last update whose frames all precede
#   it), forgetting (held-out views in the first third: the scene at the end of the first third against Final),
#   ReCoSplat's camera error (Umeyama Sim(3) of its predicted centres to COLMAP's, RMSE over the diagonal of the
#   trajectory's bounding box), Gaussian count and .ply bytes, ReCoSplat's chunk fill wait ((c - 1) / c s, arithmetic).
#   Reference rows, not rerun: the CUT3R probe (about 50 ms per frame, a point cloud); StreamSplat's service time under
#   this driver, 66-74 ms (G36).
#
# Selection, fixed before any number.
#   A configuration is eliminated by any of: min(U, U_mem) < 3; Q < 15 dB; A >= 3 dB in fewer than 5 of the 7 scenes.
#   Each model's candidate is its surviving configuration with the highest Q; within 0.3 dB, the one with the smaller
#   t. S-repro is not a candidate.
#   Both models have a candidate: the higher Q wins; within 1 dB, the larger min(U, U_mem); then S2Tok (its scene has
#   a bound). One model has a candidate: it wins. Neither: neither is used, and the user decides the next plan.
#   Not selected on: camera error, Gaussian count and bytes, forgetting, Intermediate, the chunk fill wait, build effort.
#
# Registered predictions (estimates; a value outside its range refutes it):
#   P1 S-bf16 t 60-200 ms; S-fp32 1.2-1.8x S-bf16; the 4000-token cap fills between fed frames 40 and 150.
#   P2 R8 t 150-265 ms per chunk (within 1.5x of the authors' 177 ms: reproduced); R4 100-180 ms.
#   P3 U: S2Tok 4-12, ReCoSplat 3-6. Per-user memory at 3 minutes: S2Tok 10-300 MB, ReCoSplat 2-6 GB.
#   P4 S-repro within 2 dB of 18.00.
#   P5 Q: S-fp32 and S-bf16 15-19 dB; S-bf16-16k 0.5-2 dB above S-bf16; R8 and R4 15-20 dB.
#   P6 A >= 3 dB: R8 and R4 in 5-7 scenes; S-fp32 and S-bf16 in 2-6; S-bf16-16k in 5-7.
#   P7 ReCoSplat is selected.
#
# Bug checks (exit 3, no numbers):
#   1 The weights match SHA256SUMS; the clones are clean checkouts of the pinned commits; every meta.json records the
#     image id, the GPU and the driver.
#   2 Strict loads (no missing or unexpected keys); S2Tok's bf16 step runs.
#   3 Finite outputs, opacities in [0, 1]; S2Tok's Gaussians = 32 x its scene tokens; ReCoSplat's accumulated
#     Gaussians = 50,176 x the fed frames before pruning.
#   4 ReCoSplat without poses still needs placeholder extrinsics: x-translations linspace(0, 1) and linspace(0, 2) give
#     the same Gaussians (means within 1e-4 of the scene's extent).
#   5 ReCoSplat's chunk times sum to within 5% of the whole forward_streaming call.
#   6 Rendering: our renderer on ReCoSplat's exported .ply against its own DecoderSplattingGSPlat on the in-memory
#     Gaussians, at three cameras on garden, differ by less than 2/255 per pixel; for both models a .ply written and
#     read back renders the same as the Gaussians in memory; S-repro outside 2 dB of the paper stops the runner, to be
#     treated as our bug first.
#   7 bench/recon_lib.sh's hygiene, unchanged: recon_ready once before stage B (quiet CPU, no MPS, default clocks, G16's
#     calibration within 5% of G36), recon_measure for every stage-B run.
#   8 `metrics` re-derives outputs/stateful-recon/G43/metrics.json from the run directories.
#   A failed check is fixed and rerun as G44 with these thresholds; if S-repro still misses with no bug found, the
#   non-reproduction is G44's result.
#
# Operational reading, fixed after stage A and before any stage-B run (readings, not changes):
# - Stage A was shown as gsplat renders at COLMAP's cameras beside the photos, not in our browser viewer: ReCoSplat's
#   .ply is about 1 GB. Stage A produced no number.
# - The scale search: natural-log scale on a grid from -7 to 7 in steps of 0.5 at half resolution (112x112), then 16
#   golden-section steps within 0.5 of the grid's best. COLMAP and gsplat both put the pixel corner at the origin, so
#   a resize scales the intrinsics and a crop shifts them.
# - Scenes over time. S2Tok: its Gaussians kept after the first update, after the last fed frame before each target,
#   after a third of the sequence, and at the end. ReCoSplat: the authors' exporter output (opacity > 0.005), each
#   Gaussian tagged with its fed frame; its Gaussians never change once added, so the scene after n frames is the
#   Gaussians of frames before n, available at the last chunk end <= n.
# - Bug check 4 passes when the spread gap is within max(1e-4 x extent, the same-input repeat's gap).
# - S-repro is scored on Final only, its targets rendered at their own geometry (shorter side 252, sides cut to a
#   multiple of 14), the scale fitted on up to 16 of its 50 context views.
# - Reported only, added after a development run (S-bf16 and R8 on stump, outputs/stateful-recon/scratch/g42-dev, a
#   code test and not a result) showed ReCoSplat predicting 0.58x COLMAP's focal there: Final with one focal multiplier
#   fitted with the scale on the fed frames (21 points on a log grid from 0.4 to 2.5), and ReCoSplat's predicted focal
#   over COLMAP's. Neither enters the selection.
#
# Frozen while this runs: this file, bench/wholescene_step0.py, bench/recon_lib.sh, bench/sweep_lib.sh,
# docker/s2tok/*, docker/recosplat/*, third_party/S2Tok @ 96e8f58, third_party/ReCoSplat @ 2aed81e,
# third_party/weights/SHA256SUMS, the Mip-NeRF 360 scenes.
#
# Usage: bash experiments/stateful-recon/run_G43_whole-scene-step0.sh setup     (clones, weights, sha256)
#        bash experiments/stateful-recon/run_G43_whole-scene-step0.sh build     (both images)
#        bash experiments/stateful-recon/run_G43_whole-scene-step0.sh look      (stage A)
#        bash experiments/stateful-recon/run_G43_whole-scene-step0.sh           (stage B, resumable)
#        bash experiments/stateful-recon/run_G43_whole-scene-step0.sh metrics   (re-derive metrics.json)
set -u
cd "$(dirname "$0")/../.."
ROOT=$PWD
PY=python3
OUT=$(realpath -m "${G43_OUT:-outputs/stateful-recon/G43}")
. bench/sweep_lib.sh
. bench/recon_lib.sh
CHECKS=$OUT/checks
DATA=$(realpath -m "${MIPNERF360:-$HOME/datasets/mipnerf360/360_v2}")
SCENES=(bicycle bonsai counter garden kitchen room stump)
TIMING_SCENES=(bonsai garden kitchen)
WEIGHTS_DIR=$(realpath third_party/weights)
S2TOK=$(realpath -m third_party/S2Tok)
RECO=$(realpath -m third_party/ReCoSplat)
S2TOK_COMMIT=96e8f5885bc3ed9e4f5c5ffb2c66523d92447132
RECO_COMMIT=2aed81e3c4a591b487eb2a8630df12124521e229
S2TOK_IMAGE=s2tok:96e8f58
RECO_IMAGE=recosplat:2aed81e
S2TOK_WEIGHTS=s2tok/s2tok_252.pt
RECO_WEIGHTS=recosplat/recosplat.safetensors
STEP=$ROOT/bench/wholescene_step0.py
OFFLINE=(--network none --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$ROOT/bench:$ROOT/bench:ro" -v "$DATA:$DATA:ro")
S2TOK_RUN=(--gpus all "${OFFLINE[@]}" -v "$S2TOK:$S2TOK:ro" -e PYTHONPATH="$S2TOK"
           -v "$WEIGHTS_DIR/$S2TOK_WEIGHTS:$WEIGHTS_DIR/$S2TOK_WEIGHTS:ro")
RECO_RUN=(--gpus all "${OFFLINE[@]}" -v "$RECO:$RECO:ro" -e PYTHONPATH="$RECO" -w "$RECO"
          -v "$WEIGHTS_DIR/$RECO_WEIGHTS:$WEIGHTS_DIR/$RECO_WEIGHTS:ro")

fetch() {  # fetch <repo url> <dir> <commit>
  [ -d "$2/.git" ] || git clone -q "$1" "$2" || exit 1
  git -C "$2" checkout -q "$3" || exit 1
}

weights() {  # weights <path under third_party/weights> <url> <sha256>: download, verify, then record in SHA256SUMS
  local target=$WEIGHTS_DIR/$1
  grep -q "  $1\$" "$WEIGHTS_DIR/SHA256SUMS" || echo "$3  $1" >> "$WEIGHTS_DIR/SHA256SUMS"
  sums_ok "$1" && return
  mkdir -p "$(dirname "$target")"
  curl -sSfL --retry 20 --retry-all-errors -C - -o "$target.part" "$2" || exit 1
  echo "$3  $target.part" | sha256sum -c --status || { echo "$target.part fails its sha256"; exit 1; }
  mv "$target.part" "$target"
}

setup() {
  fetch https://github.com/Applied-Intuition-Open-Source/S2Tok.git "$S2TOK" "$S2TOK_COMMIT"
  fetch https://github.com/peelstnac/ReCoSplat.git "$RECO" "$RECO_COMMIT"
  weights "$S2TOK_WEIGHTS" \
    https://huggingface.co/AppliedIntuitionResearch/S2Tok/resolve/ddfa40260b30b6d3a4f52e5c7a4cf8a3a2e18fe0/s2tok_252.pt \
    e1a63805101a187297566ff25fb6a2f7730cae2c830eac556144a20d4934db7b
  weights "$RECO_WEIGHTS" \
    https://huggingface.co/chfrn/ReCoSplat/resolve/5d0da4d3d2dd58f4fba8622098aa5894a38338f2/recosplat.safetensors \
    ed02be9f9a118e3e56031f80c6fd14cabf58fcfaa46472fea0846dde9ae23c52
}

build() {
  local arch
  arch=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)
  docker build -t "$S2TOK_IMAGE" -f docker/s2tok/Dockerfile docker/s2tok || exit 1
  docker build --build-arg TORCH_CUDA_ARCH_LIST="$arch" -t "$RECO_IMAGE" -f docker/recosplat/Dockerfile "$RECO" || exit 1
}

provenance() {
  "$PY" -c 'import json, sys; keys = ("s2tok_commit", "recosplat_commit", "s2tok_weights_sha256", "recosplat_weights_sha256")
print(json.dumps(dict(zip(keys, sys.argv[1:]))))' "$S2TOK_COMMIT" "$RECO_COMMIT" \
    "$(grep "  $S2TOK_WEIGHTS\$" "$WEIGHTS_DIR/SHA256SUMS" | cut -d' ' -f1)" \
    "$(grep "  $RECO_WEIGHTS\$" "$WEIGHTS_DIR/SHA256SUMS" | cut -d' ' -f1)"
}

ready_to_run() {
  recon_pinned "$S2TOK" "$S2TOK_COMMIT"
  recon_pinned "$RECO" "$RECO_COMMIT"
  sums_ok "$S2TOK_WEIGHTS" && sums_ok "$RECO_WEIGHTS" || { echo "weights missing or failing their sha256 (setup)"; exit 3; }
  RECON_PROVENANCE=$(provenance)
}

look() {  # stage A
  local run=$OUT/look scene=$DATA/garden
  mkdir -p "$run"
  wait_free
  RECON_IMAGE=$S2TOK_IMAGE recon_run "$run/s2tok" "${S2TOK_RUN[@]}" -v "$run/s2tok:$run/s2tok" "$S2TOK_IMAGE" \
    python -B "$S2TOK/demo.py" --model_path "$WEIGHTS_DIR/$S2TOK_WEIGHTS" --seq_path "$scene/images_4" \
    --output_dir "$run/s2tok" --precision fp32 --no_viewer
  recon_verdict $? "S2Tok's demo" "$run/s2tok/container.log"
  wait_free
  RECON_IMAGE=$RECO_IMAGE recon_run "$run/recosplat" "${RECO_RUN[@]}" -v "$run/recosplat:$run/recosplat" "$RECO_IMAGE" \
    python -B "$RECO/scripts/infer_colmap.py" "$scene" --images-dir images --checkpoint "$WEIGHTS_DIR/$RECO_WEIGHTS" \
    --output-dir "$run/recosplat"
  recon_verdict $? "ReCoSplat's infer_colmap" "$run/recosplat/container.log"
  docker run --rm "${OFFLINE[@]}" -v "$run:$run" "$RECO_IMAGE" python -B "$STEP" look-check "$run" \
    || { echo "stage A: a .ply is empty or not finite; read the lines above"; exit 3; }
}

arm_run() {  # arm_run <arm> <scene> <repeat>
  local run=$OUT/$1/$2_r$3 image=$S2TOK_IMAGE args
  args=("${S2TOK_RUN[@]}")
  case $1 in R*) image=$RECO_IMAGE args=("${RECO_RUN[@]}") ;; esac
  RECON_IMAGE=$image recon_measure "$run" "${args[@]}" -v "$run:$run" "$image" \
    python -B "$STEP" run "$1" "$DATA/$2" "$run" "$WEIGHTS_DIR"
}

report() {  # scores every run in the ReCoSplat image (one rasterizer), then writes $OUT/metrics.json
  docker run --rm --gpus all "${OFFLINE[@]}" -v "$OUT:$OUT" -e PYTHONPATH="$RECO" -v "$RECO:$RECO:ro" -w "$RECO" \
    "$RECO_IMAGE" python -B "$STEP" metrics "$OUT" "$DATA" || { echo "the metrics failed"; exit 1; }
}

case ${1:-} in
  setup) setup; echo "setup done"; exit ;;
  build) build; echo "build done"; exit ;;
  metrics) report; exit ;;
  look) ready_to_run; look; echo "stage A done: $OUT/look"; exit ;;
  "") ;;
  *) echo "unknown subcommand $1"; exit 1 ;;
esac

ready_to_run
recon_ready
mkdir -p "$OUT/_redo" "$OUT/_aborted"
if [ ! -f "$CHECKS/checks.ok" ]; then
  wait_free
  docker run --rm "${RECO_RUN[@]}" -v "$CHECKS:$CHECKS" "$RECO_IMAGE" \
    python -B "$STEP" check-recosplat "$DATA/garden" "$CHECKS" "$WEIGHTS_DIR" > "$CHECKS/check-recosplat.log" 2>&1
  recon_verdict $? "ReCoSplat's bug checks" "$CHECKS/check-recosplat.log"
  docker run --rm "${S2TOK_RUN[@]}" -v "$CHECKS:$CHECKS" "$S2TOK_IMAGE" \
    python -B "$STEP" check-s2tok "$DATA/garden" "$CHECKS" "$WEIGHTS_DIR" > "$CHECKS/check-s2tok.log" 2>&1
  recon_verdict $? "S2Tok's bug checks" "$CHECKS/check-s2tok.log"
  touch "$CHECKS/checks.ok"
fi

for scene in "${SCENES[@]}"; do arm_run S-repro "$scene" 1; done
report
"$PY" -c 'import json, sys; sys.exit(0 if json.load(open(sys.argv[1]))["repro"]["within_2db"] else 3)' "$OUT/metrics.json" \
  || { echo "S-repro is more than 2 dB from the paper: treated as our bug first (bug check 6)"; exit 3; }

ARMS=(S-fp32 S-bf16 S-bf16-16k R8 R4)
for scene in "${SCENES[@]}"; do for arm in "${ARMS[@]}"; do arm_run "$arm" "$scene" 1; done; done
for scene in "${TIMING_SCENES[@]}"; do for ((i = ${#ARMS[@]} - 1; i >= 0; i--)); do arm_run "${ARMS[$i]}" "$scene" 2; done; done
report
echo "G43 done"
