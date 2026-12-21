# Data

This page lists every kind of data the project uses: where it lives, where it comes from, how to get it and whether it is in git.
The system has no database.
Everything is a file on disk or a Docker image, and each script reads it from a path written in the script.

Paths are relative to the repository root, and `~` is the home directory.
The links behind each source and license are in [README.md](../README.md), under "Third-party code, models and data".
"Size here" was measured with `du` on the lab's RTX 6000 Ada machine on 2026-12-12, and for the S2Tok line on 2026-12-21.

| Kind | Path | Source and license | How to get it | In git | Size here |
|---|---|---|---|---|---|
| Dataset: DAVIS 2017 trainval 480p | `third_party/data/davis/DAVIS-2017-trainval-480p.zip`; the val sequences and `bear` unpacked in `third_party/data/davis/DAVIS/` | DAVIS 2017; CC BY-NC 4.0 | `./reproduce.sh setup` | No | 795 MB zip, 264 MB unpacked |
| Dataset: KITTI-360 test clip, 64 frames | `third_party/data/kitti360/kitti360.mp4` | KITTI-360, via AnySplat's examples; CC BY-NC-SA 3.0 | `./reproduce.sh setup` | No | 1.8 MB |
| Weights: StreamSplat checkpoint | `third_party/StreamSplat/checkpoints/streamsplat.safetensors` | StreamSplat's authors; no license published, so we do not redistribute it | `./reproduce.sh setup` | No | 702 MB |
| Weights: Depth Anything V2 Large, Base, Small | `third_party/StreamSplat/checkpoints/depth_anything_v2_vitl.pth`, `_vitb.pth`, `_vits.pth` | Depth Anything V2; Large and Base CC BY-NC 4.0, Small Apache 2.0 | `./reproduce.sh setup` | No | 1.3 GB, 372 MB, 95 MB |
| Weights: DINOv2 ViT-B/14 | `~/.cache/torch/hub/checkpoints/dinov2_vitb14_reg4_pretrain.pth` | DINOv2; Apache 2.0 | `./reproduce.sh setup` | No | 331 MB |
| Weights: LPIPS and VGG16 | `~/.cache/torch/hub/checkpoints/vgg.pth`, `vgg16-397923af.pth` | LPIPS BSD-2-Clause, torchvision BSD-3-Clause | `./reproduce.sh setup` | No | 8 KB, 528 MB |
| Checksums of the weights above | `third_party/StreamSplat/checkpoints/SHA256SUMS` | Written by `setup`; `bench/capacity.py` copies it into every run's `meta.json` | `./reproduce.sh setup` | No | 4 KB |
| Weights: StreamVGGT | `third_party/weights/streamvggt/model.safetensors` | StreamVGGT; CC BY-NC-SA 4.0 | `./reproduce.sh setup` | No | 4.7 GB |
| Weights: CUT3R checkpoint | `third_party/weights/cut3r/cut3r_512_dpt_4_64.pth` | CUT3R; CC BY-NC-SA 4.0 | `./reproduce.sh setup` | No | 3.0 GB |
| Weights: CUT3R as a plain state_dict | `third_party/weights/cut3r/cut3r_512_dpt_4_64.state_dict.pt` | Converted offline from the checkpoint above; the runners load this one, because the original's loader can run code | `./reproduce.sh build`, which runs `run_G38_cut3r-step0.sh convert` | No | 3.0 GB |
| Dataset: Mip-NeRF 360, 7 scenes (G42, G43 and the S2Tok quality runs) | `~/datasets/mipnerf360/360_v2` (override `MIPNERF360`) | Mip-NeRF 360 | Not scripted; download it from the Mip-NeRF 360 project page | No | 13 GB |
| Code: S2Tok and ReCoSplat clones | `third_party/S2Tok` at 96e8f58, `third_party/ReCoSplat` at 2aed81e | Their authors | `bash experiments/stateful-recon/run_G43_whole-scene-step0.sh setup` | No | 33 MB, 60 MB |
| Weights: S2Tok | `third_party/weights/s2tok/s2tok_252.pt` | Hugging Face `AppliedIntuitionResearch/S2Tok@ddfa402`; CC BY-NC 4.0 | `run_G43_whole-scene-step0.sh setup` | No | 6.4 GB |
| Weights: ReCoSplat | `third_party/weights/recosplat/recosplat.safetensors` | Hugging Face `chfrn/ReCoSplat@5d0da4d`; MIT | `run_G43_whole-scene-step0.sh setup` | No | 4.2 GB |
| Checksums of the StreamVGGT, CUT3R, S2Tok and ReCoSplat weights | `third_party/weights/SHA256SUMS` | `./reproduce.sh setup` adds StreamVGGT's and CUT3R's downloads, `convert` the converted file, G43's `setup` S2Tok's and ReCoSplat's | `./reproduce.sh setup`, then `build`; G43's `setup` | No | 4 KB |
| Weights: AnySplat and VGGT-1B, for G1 to G3 only | `~/.cache/huggingface/hub/` | Hugging Face `lhjiang/anysplat@d2e8c34` and `facebook/VGGT-1B@860abec`; not in README.md's license table | Not scripted; the README at tag `full-2026-11-25` says what those runs need | No | 2.8 GB, 9.4 GB |
| Recorded updates (SSU1) for the viewer | `outputs/streaming/G20/record/q8/record/user<r>/<keyframe>.ssu` for 4 users, and `.../fp16/record/user0/` | Our own: StreamSplat's updates on the KITTI-360 clip | Step 2 of `experiments/streaming/run_G20_stream-updates.sh`, which runs its other steps first | No | Not present here; about 0.5 GB of q8 and 0.2 GB of fp16 (G20: 240 files of 2.07 MB, 60 of 3.24 MB) |
| Experiment outputs | `outputs/<study>/G<n>/`, with each run's `meta.json` and the runner's `metrics.json`; dry runs in `outputs/scratch/` | Our own | The runner `experiments/<study>/run_G<n>_<slug>.sh`; `./reproduce.sh smoke` writes `outputs/reproduce/` | No | 2.9 GB in all |
| Raw results behind the report's tables | `results/` at tag `full-2026-11-25` | Our own | `git show full-2026-11-25:results/<path>` | Yes, at the tag only | 0.8 MB |
| Live server event log | `outputs/live/events.jsonl`, one JSON line per `/control` event | Our own | `bash bench/live.sh --log outputs/live/events.jsonl` | No | Grows with use; a local test session left 144 KB |
| Docker image: StreamSplat | `streamsplat:5d686e9`, built from `docker/streamsplat/Dockerfile` | Holds StreamSplat's code, so it is not published | `./reproduce.sh build` | Dockerfile only | 22.2 GB |
| Docker image: TeX | `texlive-report:medium-usenix`, built from `docker/texlive-report/Dockerfile` | TeX Live, pinned by digest | `./reproduce.sh build` | Dockerfile only | 3.3 GB |
| Docker image: recon | `recon:05682bc-edd6d8c`, built from `docker/recon/Dockerfile`; a saved copy at `third_party/images/recon-05682bc-edd6d8c.tar` | Holds StreamVGGT and TTT3R code; CC BY-NC-SA 4.0 | `./reproduce.sh build`, or `docker load -i` the saved copy | Dockerfile only | 19.7 GB; the saved copy 6.6 GB |
| Docker images: S2Tok and ReCoSplat (G42, G43, the S2Tok runners) | `s2tok:96e8f58` and `recosplat:2aed81e`, built from `docker/s2tok/` and `docker/recosplat/` | Hold the authors' code | `bash experiments/stateful-recon/run_G43_whole-scene-step0.sh build` | Dockerfiles only | 20.8 GB, 19.7 GB |
| Docker image: S2Tok live server | `s2tok-live:96e8f58`, built from `docker/s2tok-live/Dockerfile` | Only S2Tok's runtime; the repository, the S2Tok clone and the weights are mounted read-only | `docker build -t s2tok-live:96e8f58 -f docker/s2tok-live/Dockerfile docker/s2tok-live` | Dockerfile only | 20.3 GB |

## Notes

- `./reproduce.sh setup` checks every download against its sha256 and skips a file that already matches.
- The containers mount `~/.cache/torch` read-only as `TORCH_HOME` and run offline, so DINOv2, LPIPS and VGG16 must be in that cache before a run.
- The viewer's fake server reads `../outputs/streaming/G20/record/q8/user<r>/` from `viewer/` by default, one level above where G20 writes.
  Move the `user<r>` folders up one level, or pass `--rec ../outputs/streaming/G20/record/q8/record`.
- Today each script names its own paths, and only a few take an environment override, such as `CAPACITY_VIDEO` for the clip in `bench/capacity.py`.

## Next step

Moving the datasets out of `third_party/` into `data/datasets/` comes in the next restructure step.
So does a paths module that reads every location above with an environment override.
Both wait until the open PRs merge, because they change code those PRs also change.
