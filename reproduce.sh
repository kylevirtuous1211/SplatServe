#!/usr/bin/env bash
# Reproduce the progress report's StreamSplat numbers on one NVIDIA GPU (README.md, "Reproduce").
#
#   ./reproduce.sh setup        fetch StreamSplat @ 5d686e9, StreamVGGT @ 05682bc, TTT3R @ edd6d8c, the weights, the
#                               KITTI-360 clip and DAVIS 2017; verify sha256
#   ./reproduce.sh build        build the StreamSplat, recon and TeX images, then convert CUT3R's checkpoint (G38's S2)
#   ./reproduce.sh smoke        ~10 GPU minutes: does this machine give the published numbers? (PASS/FAIL)
#   ./reproduce.sh experiments  rerun the final experiments G8, G12, G15, G16 (~3 GPU hours, needs an idle GPU),
#                               then redraw the figures from outputs/; `git diff` shows whether they moved
#   ./reproduce.sh report       rebuild the PDF from the committed sources and figures (byte-identical, no GPU)
#   ./reproduce.sh all          all of the above, in order
#
# Environment: STREAMSPLAT_IMAGE, RECON_IMAGE, TEXLIVE_IMAGE (image tags), DOCKER_BUILD_ARGS (extra docker build flags).
# The experiment runners use the default StreamSplat tag, so `experiments` needs STREAMSPLAT_IMAGE unset.
set -euo pipefail
cd "$(dirname "$0")"
ROOT=$PWD
export STREAMSPLAT_IMAGE=${STREAMSPLAT_IMAGE:-streamsplat:5d686e9}
export DOCKER_GPUS=${DOCKER_GPUS:-"--gpus all"}  # how a container gets the GPU; bench/capacity.py reads the same variable
export RECON_IMAGE=${RECON_IMAGE:-recon:05682bc-edd6d8c}
TEXLIVE_IMAGE=${TEXLIVE_IMAGE:-texlive-report:medium-usenix}
DOCKER_BUILD_ARGS=${DOCKER_BUILD_ARGS:-}
STREAMSPLAT=$ROOT/third_party/StreamSplat
STREAMSPLAT_COMMIT=5d686e9f5869207055802721eb736f977d1539ef
TTT3R=$ROOT/third_party/TTT3R
WEIGHTS=$ROOT/third_party/weights
DATA=$ROOT/third_party/data
TORCH_HUB=$HOME/.cache/torch/hub/checkpoints  # the runners mount ~/.cache/torch into the containers
REPORT=$ROOT/docs/reports/progress_2026-11
export SOURCE_DATE_EPOCH=1795564800  # 2026-11-25: fixed timestamps make the figures and the PDF byte-reproducible
REFERENCE=full-2026-11-25  # the tag whose results/ holds the published numbers that smoke compares against

# name | destination directory | sha256 | url
DOWNLOADS="
streamsplat.safetensors|$STREAMSPLAT/checkpoints|8a1506acbf65a07333c096cd0e2131f90eeff5be12d6e9fb716b3a840fc1b6dd|https://drive.usercontent.google.com/download?id=1xMsK8_EfFFdXX9oeP-696xWRDv4qhDnL&export=download&confirm=t
depth_anything_v2_vitl.pth|$STREAMSPLAT/checkpoints|a7ea19fa0ed99244e67b624c72b8580b7e9553043245905be58796a608eb9345|https://huggingface.co/depth-anything/Depth-Anything-V2-Large/resolve/cbbb86a30ce19b5684b7a05155dc7e6cbc7685b9/depth_anything_v2_vitl.pth
depth_anything_v2_vitb.pth|$STREAMSPLAT/checkpoints|0d2b7002e62d39d655571c371333340bd88f67ab95050c03591555aa05645328|https://huggingface.co/depth-anything/Depth-Anything-V2-Base/resolve/a4e71a6c2ce52fe50df0f212066b0d4a87be9b5e/depth_anything_v2_vitb.pth
depth_anything_v2_vits.pth|$STREAMSPLAT/checkpoints|715fade13be8f229f8a70cc02066f656f2423a59effd0579197bbf57860e1378|https://huggingface.co/depth-anything/Depth-Anything-V2-Small/resolve/03876f8651c73a60fe4c2c48294e09fcb6838fcf/depth_anything_v2_vits.pth
dinov2_vitb14_reg4_pretrain.pth|$TORCH_HUB|73182a088cf94833c94b1666d1c99e02fe87e2007bff57b564fb6206e25dba71|https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_reg4_pretrain.pth
vgg.pth|$TORCH_HUB|a78928a0af1e5f0fcb1f3b9e8f8c3a2a5a3de244d830ad5c1feddc79b8432868|https://raw.githubusercontent.com/richzhang/PerceptualSimilarity/082bb24f84c091ea94de2867d34c4544f68e0963/lpips/weights/v0.1/vgg.pth
vgg16-397923af.pth|$TORCH_HUB|397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0|https://download.pytorch.org/models/vgg16-397923af.pth
kitti360.mp4|$DATA/kitti360|8c6b13929b2c2aae8b95921d8626f5be06f6afffe05ea4e47940ffeb9906f9fc|https://raw.githubusercontent.com/InternRobotics/AnySplat/5f5e208a7dd57d52e43ea0d553a95eab526e8775/examples/video/kitti360.mp4
DAVIS-2017-trainval-480p.zip|$DATA/davis|e3d0b5b77c3d031b000a19e0e25e3e2cac65d183755601bc2cf066df1a2aa492|https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip
"

# The stateful models' weights (G37, G38): path under $WEIGHTS | sha256 | url
RECON_WEIGHTS="
streamvggt/model.safetensors|0ef9e440589da4f60445b463aec2174321ecc070cfe7939b14150e2bb0a5ed29|https://huggingface.co/lch01/StreamVGGT/resolve/f9ba55b1955bc4f34337c51142158a9aa2862c7f/model.safetensors
cut3r/cut3r_512_dpt_4_64.pth|45f7e98a0a64dbeb54901ae2b878cd8cd125f20a4497316483f0bd6f109f8103|https://drive.usercontent.google.com/download?id=1Asz-ZB3FfpzZYwunhQvNPZEUA8XUNAYD&export=download&confirm=t
"

fetch() {  # fetch <name> <dir> <sha256> <url>: download unless a verified copy exists
  local name=$1 dir=$2 sha=$3 url=$4
  mkdir -p "$dir"
  if [ -f "$dir/$name" ] && echo "$sha  $dir/$name" | sha256sum -c --status; then
    echo "ok       $name"
    return
  fi
  echo "fetching $name"
  curl -fL --retry 3 -o "$dir/$name.part" "$url"
  echo "$sha  $dir/$name.part" | sha256sum -c --status || { echo "sha256 mismatch for $name from $url"; exit 1; }
  mv "$dir/$name.part" "$dir/$name"
  echo "ok       $name"
}

pin() {  # pin <url> <dir> <commit>: clone at the commit unless a clone exists, then require it to be there
  local url=$1 dir=$2 commit=$3
  if [ ! -d "$dir/.git" ]; then
    git clone "$url" "$dir"
    git -C "$dir" checkout -q "$commit"
  fi
  [ "$(git -C "$dir" rev-parse HEAD)" = "$commit" ] || { echo "$dir is not at $commit"; exit 1; }
}

setup() {
  pin https://github.com/DSL-Lab/StreamSplat "$STREAMSPLAT" "$STREAMSPLAT_COMMIT"
  git -C "$STREAMSPLAT" submodule update --init --recursive
  echo "ok       StreamSplat @ ${STREAMSPLAT_COMMIT:0:7}"
  pin https://github.com/wzzheng/StreamVGGT "$ROOT/third_party/StreamVGGT" 05682bcb05683c4c71522e9cb618fc8ca349063c
  pin https://github.com/Inception3D/TTT3R "$TTT3R" edd6d8c000aaf2ef0f588403e1b3bd3300a54cc4
  echo "ok       StreamVGGT @ 05682bc, TTT3R @ edd6d8c"
  local name dir sha url path
  while IFS='|' read -r name dir sha url; do
    [ -n "$name" ] && fetch "$name" "$dir" "$sha" "$url"
  done <<< "$DOWNLOADS"
  while IFS='|' read -r path sha url; do  # appended, not rewritten: G38's convert adds the converted file's line
    [ -n "$path" ] || continue
    fetch "$(basename "$path")" "$WEIGHTS/$(dirname "$path")" "$sha" "$url"
    grep -qs "  $path\$" "$WEIGHTS/SHA256SUMS" || echo "$sha  $path" >> "$WEIGHTS/SHA256SUMS"
  done <<< "$RECON_WEIGHTS"
  while IFS='|' read -r name dir sha url; do  # bench/capacity.py stamps this file into every run's meta.json
    [ -n "$name" ] && echo "$sha  $name"
  done <<< "$(echo "$DOWNLOADS" | grep -e '\.pth|' -e '\.safetensors|')" > "$STREAMSPLAT/checkpoints/SHA256SUMS"
  cd "$DATA/davis"
  set -f  # the patterns are for unzip, not for the shell
  unzip -q -n DAVIS-2017-trainval-480p.zip 'DAVIS/ImageSets/2017/*' 'DAVIS/JPEGImages/480p/bear/*'
  unzip -q -n DAVIS-2017-trainval-480p.zip $(sed 's|.*|DAVIS/JPEGImages/480p/&/*|' DAVIS/ImageSets/2017/val.txt)
  set +f
  cd "$ROOT"
  echo "ok       DAVIS 2017 val ($(wc -l < "$DATA/davis/DAVIS/ImageSets/2017/val.txt") sequences) and bear"
}

build() {
  local arch
  arch=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)
  docker build $DOCKER_BUILD_ARGS --build-arg TORCH_CUDA_ARCH_LIST="$arch" -t "$STREAMSPLAT_IMAGE" \
    -f docker/streamsplat/Dockerfile "$STREAMSPLAT"
  docker build $DOCKER_BUILD_ARGS --build-arg TORCH_CUDA_ARCH_LIST="$arch" \
    --build-context curope="$TTT3R/src/croco/models/curope" -t "$RECON_IMAGE" -f docker/recon/Dockerfile docker/recon
  docker build $DOCKER_BUILD_ARGS -t "$TEXLIVE_IMAGE" docker/texlive-report
  bash experiments/stateful-recon/run_G38_cut3r-step0.sh convert
}

in_image() {  # in_image <gpu flag or ""> <writable dir> <command...>: the StreamSplat image, offline, as the runners use it
  local gpus=$1 writable=$2 davis
  shift 2
  davis=$(realpath "$DATA/davis/DAVIS")
  docker run --rm $gpus --network none --user "$(id -u):$(id -g)" -e HOME=/tmp -e TORCH_HOME=/torch_home \
    -e USER="$USER" -e PYTHONPATH="$STREAMSPLAT" -w "$STREAMSPLAT" -v "$ROOT:$ROOT:ro" -v "$STREAMSPLAT:$STREAMSPLAT:ro" \
    -v "$HOME/.cache/torch:/torch_home:ro" -v "$davis:$davis:ro" -v "$writable:$writable" "$STREAMSPLAT_IMAGE" "$@"
}

smoke() {  # G16's back-to-back step 0 for both arms, and G8's full-precision quality on the 2 shortest val sequences
  local OUT=$ROOT/outputs/reproduce/smoke PY=python3 frames short rep arm
  mkdir -p "$OUT"
  . bench/sweep_lib.sh
  check_no_mps
  for rep in 1 2; do
    for arm in fast depthbf16; do
      local flags=(--batch 1 --cache --bf16 --nosync --no-checkpointing --graphs)
      [ "$arm" = depthbf16 ] && flags+=(--depth-bf16)
      measure "$OUT/step0/${arm}_r$rep" contaminated --model streamsplat --no-compile --n 1 --period 0 \
        --max-updates 20 --warmup 3 "${flags[@]}" || { echo "step 0 run failed: $OUT/step0/${arm}_r$rep"; exit 1; }
    done
  done
  frames=$(realpath "$DATA/davis/DAVIS/JPEGImages/480p")
  short=$(for sequence in $(cat "$DATA/davis/DAVIS/ImageSets/2017/val.txt"); do
            echo "$(ls "$frames/$sequence" | wc -l) $sequence"; done | sort -n | head -2 | cut -d' ' -f2)
  if [ ! -f "$OUT/quality.done" ]; then
    rm -rf "$OUT/depth" "$OUT/windows.jsonl"
    wait_free
    in_image "$DOCKER_GPUS" "$OUT" python "$ROOT/experiments/streamsplat-repro/davis_eval.py" depth "$frames" "$OUT/depth" $short \
      > "$OUT/depth.log" 2>&1 || { echo "depth maps failed; read $OUT/depth.log"; exit 1; }
    in_image "$DOCKER_GPUS" "$OUT" python "$ROOT/experiments/streamsplat-repro/davis_eval.py" eval "$frames" "$OUT/depth" \
      "$OUT/windows.jsonl" val $short > "$OUT/eval.log" 2>&1 || { echo "evaluation failed; read $OUT/eval.log"; exit 1; }
    touch "$OUT/quality.done"
  fi
  mkdir -p "$OUT/reference/capacity/G16" "$OUT/reference/streamsplat-repro/G8"
  for file in capacity/G16/metrics.json streamsplat-repro/G8/windows.jsonl; do
    git show "$REFERENCE:results/$file" > "$OUT/reference/$file" \
      || { echo "cannot read tag $REFERENCE; run git fetch --tags"; exit 1; }
  done
  python3 - "$OUT" "$OUT/reference" <<'EOF'
import json, statistics, sys
from pathlib import Path
out, results = Path(sys.argv[1]), Path(sys.argv[2])

def updates_per_s(run):  # bench/sweep_lib.sh's definition
    rows = [json.loads(line) for log in sorted(run.glob("user*.jsonl")) for line in log.read_text().splitlines()]
    rows = [row for row in rows if row["event"] == "update"]
    return len(rows) / (max(row["end"] for row in rows) - min(row["start"] for row in rows))

published = json.loads((results / "capacity/G16/metrics.json").read_text())["derived"]
ours = {arm: statistics.mean(updates_per_s(out / f"step0/{arm}_r{rep}") for rep in (1, 2)) for arm in ("fast", "depthbf16")}
ratio, published_ratio = ours["depthbf16"] / ours["fast"], published["throughput_ratio"]
throughput = {arm: {"ours": ours[arm], "published": published["step0"][arm]["mean_updates_per_s"],
                    "change": ours[arm] / published["step0"][arm]["mean_updates_per_s"] - 1} for arm in ours}
windows = {(row["seq"], row["start"]): row for row in map(json.loads, (out / "windows.jsonl").read_text().splitlines())}
g8 = {(row["seq"], row["start"]): row for row in map(json.loads, (results / "streamsplat-repro/G8/windows.jsonl").read_text().splitlines())
      if row["split"] == "val" and (row["seq"], row["start"]) in windows}
assert windows.keys() == g8.keys(), "the smoke windows are not a subset of G8's: a bug"
gaps = [abs(windows[key][metric] - g8[key][metric]) for key in windows for metric in ("psnr_given", "psnr_novel")]
quality = {"sequences": sorted({sequence for sequence, _ in windows}), "windows": len(windows),
           "bitwise_equal_windows": sum(all(windows[key][m] == g8[key][m] for m in ("psnr_given", "psnr_novel")) for key in windows),
           "max_abs_change_dB": max(gaps)}
checks = {"throughput within 5% of G16": all(abs(entry["change"]) <= 0.05 for entry in throughput.values()),
          "ratio within 5% of G16": abs(ratio / published_ratio - 1) <= 0.05,
          "quality within 0.01 dB of G8": quality["max_abs_change_dB"] <= 0.01}
metrics = {"throughput": throughput, "ratio": {"ours": ratio, "published": published_ratio}, "quality": quality, "checks": checks}
(out / "metrics.json").write_text(json.dumps(metrics, indent=1))
for arm, entry in throughput.items():
    print(f"{arm:10s} {entry['ours']:6.2f} updates/s, published {entry['published']:6.2f} ({entry['change']:+.1%})")
print(f"ratio      {ratio:6.3f}, published {published_ratio:.3f}")
print(f"quality    {quality['bitwise_equal_windows']}/{quality['windows']} windows bitwise equal to G8's, "
      f"max change {quality['max_abs_change_dB']:.4f} dB ({', '.join(quality['sequences'])})")
for name, passed in checks.items():
    print("PASS" if passed else "FAIL", name)
sys.exit(0 if all(checks.values()) else 1)
EOF
}

experiments() {  # dependency order: G12 reads G8's outputs, G16 reads G8's and G12's
  local runner code summary=""
  for runner in experiments/streamsplat-repro/run_G8_davis-val-authors-metric.sh experiments/capacity/run_G12_streamsplat-bf16.sh \
      experiments/capacity/run_G15_streamsplat-fast-1hz.sh experiments/capacity/run_G16_streamsplat-depth-bf16.sh; do
    echo "=== $runner"
    code=0
    bash "$runner" || code=$?
    summary+="$(basename "$runner") exit $code"$'\n'
  done
  echo "=== exit codes (a registered gate that stops a runner, such as G9's exit 3, is a result; LOG.md says which):"
  printf '%s' "$summary"
  docker run --rm --network none -u "$(id -u):$(id -g)" -e HOME=/tmp -e MPLCONFIGDIR=/tmp -e SOURCE_DATE_EPOCH \
    -v "$ROOT:$ROOT" -w "$ROOT" "$STREAMSPLAT_IMAGE" python "$REPORT/make_figures.py"
  git status --short "$REPORT/figures"
}

report() {
  docker run --rm --network none -u "$(id -u):$(id -g)" -e SOURCE_DATE_EPOCH -e FORCE_SOURCE_DATE=1 \
    -v "$REPORT:/w" -w /w "$TEXLIVE_IMAGE" latexmk -g -pdf -interaction=nonstopmode -quiet main.tex
  echo "report: $REPORT/main.pdf"
}

[ $# -gt 0 ] || { sed -n '2,14p' "$0"; exit 2; }
for step in "$@"; do
  case $step in
    setup|build|smoke|experiments|report) "$step" ;;
    all) setup; build; smoke; experiments; report ;;
    *) echo "unknown step: $step"; sed -n '2,14p' "$0"; exit 2 ;;
  esac
done
