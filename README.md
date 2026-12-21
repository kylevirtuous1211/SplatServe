# Multi-user live feed-forward 3DGS on one GPU

Many users stream live video to one server.
One GPU runs the same feed-forward 3D Gaussian Splatting (3DGS) model, [StreamSplat](https://github.com/DSL-Lab/StreamSplat), to reconstruct each user's scene.
To our knowledge, no published system serves many users of a feed-forward 3DGS model from one GPU.
This project builds a framework for that setting and asks which methods serve more users, lower each user's latency and keep the reconstruction quality.
The progress report is [docs/reports/progress_2026-11/main.pdf](docs/reports/progress_2026-11/main.pdf) (5 pages).

## Findings so far

One NVIDIA RTX 6000 Ada; every user sends one keyframe per second, and every user's p95 latency must stay within 1 s.

| Goal | Result |
|---|---|
| More users | Time-slicing and MPS added no users to the released code. Less work per update raised capacity from 4 to 10 to 14 users. |
| Lower latency | At capacity, the worst user's p95 latency fell from 0.21 s to 0.07-0.09 s. |
| Keep quality | The two bf16 changes cost 0.19 dB of keyframe PSNR on DAVIS 2017 val. |

Memory is not the limit: 14 users use 4,884 MiB, about 10% of the card.

## Read first

1. The report PDF: the question, the setup and the four results in 5 pages.
2. `experiments/capacity/run_G16_streamsplat-depth-bf16.sh`: the final experiment; its header holds the predictions, written before the run.
3. `bench/capacity.py`: the harness that runs N users and checks the latency SLO.

## Repository map

| Path | What it holds |
|---|---|
| `bench/` | The measurement harness. `capacity.py` runs N users; `sweep_lib.sh` holds the functions the runners share. |
| `experiments/<study>/run_G<n>_<slug>.sh` | The runners of the four final experiments: G8 (quality of the released model), G12 (bf16 model), G15 (released against Opt), G16 (Opt+DepthBF16). Each writes its numbers to `outputs/` (untracked). |
| `experiments/isolation/run_G21_heavy-user-round-robin.sh` | Issue #5's first step: does one user who sends keyframes too fast delay the others, and does serving the users in turn (`--policy rr`) stop it? |
| `experiments/stateful-recon/` | The first step for models that remember past frames: G37 (StreamVGGT) and G38 (CUT3R/TTT3R), each one user's per-frame time and memory on our GPU against the published speeds; G42 and G43 (S2Tok against ReCoSplat, the whole-scene models that replace StreamSplat; G43 selects S2Tok). Each runner's header holds its registration; `bench/streamvggt_step.py`, `bench/cut3r_step.py` and `bench/wholescene_step0.py` hold the per-user code, `bench/recon_lib.sh` the measurement hygiene they share. |
| `probes/` | Checks that the runners call before they time anything: model equivalence, and the server's scheduling (`scheduler_check.py`, `serve_policy_check.py`). |
| `LOG.md` | The experiment log: question, command, number and what each entry overturns. Read an entry when you need the evidence for a number. |
| `.claude/rules/` | Rules for coding agents, such as the check before every push. |
| `docker/` | The StreamSplat image, the recon image (StreamVGGT and CUT3R/TTT3R, for G37 and G38), the S2Tok and ReCoSplat images (G42, G43) and the TeX image. |
| `docs/reports/progress_2026-11/` | The report's LaTeX source and figures. |
| `reproduce.sh` | Fetch, build, check and rerun everything below. |
| `viewer/` | The browser side (#3): WebSplatter plus the user page and the monitor of #20, and a fake server to develop them without a GPU. See [Browser viewer](#browser-viewer). |

## Where the report's numbers come from

- Each number in the report source carries a `% log: G<n>` tag; that entry in `LOG.md` gives the command and the number.
- The tip holds only the final experiments.
  The other runners (G3 to G18) and the raw results behind every table are at the tag `full-2026-11-25`: `git show full-2026-11-25:<path>`, or `git checkout full-2026-11-25 -- results experiments`.
- Earlier notes and plans are at commit `0784830`.

## Reproduce

You need Linux, an NVIDIA GPU, Docker with the NVIDIA Container Toolkit (and BuildKit), git, curl, unzip, Python 3 and about 55 GB of disk.

```bash
./reproduce.sh setup        # fetch StreamSplat @ 5d686e9, StreamVGGT @ 05682bc, TTT3R @ edd6d8c, the weights, the clip and DAVIS 2017; verify every sha256
./reproduce.sh build        # build the StreamSplat image (about 20 minutes), the recon image and the TeX image; convert CUT3R's checkpoint
./reproduce.sh smoke        # about 10 GPU minutes: PASS/FAIL against the published throughput and quality
./reproduce.sh experiments  # rerun the final experiments G8, G12, G15, G16 (about 3 GPU hours), then redraw the two figures
./reproduce.sh report       # rebuild the PDF from the committed sources and figures
```

- `smoke` compares against the published numbers at the tag `full-2026-11-25`, so it needs the tags (`git fetch --tags` in a shallow clone).
- Verified from a fresh clone of the tag's tree on 2026-11-25 (`LOG.md` G18): every download matched, both images built, `smoke` passed (throughput 3.0% and 2.9% below G16, quality windows bitwise equal to G8), and `report` rebuilt the PDF byte for byte.
- `report` uses the TeX image from `build` but no GPU, and it rebuilds the committed PDF byte for byte.
- `experiments` needs a GPU that nothing else uses: the runners redo any run that another process touched.
  After it, `git status docs/reports` shows whether the figures moved.
- The numbers come from an RTX 6000 Ada. On another GPU, a gate registered for that GPU (G15, G16) may stop a runner; `LOG.md` gives each gate.
- The AnySplat runs (G1 to G3, the first two rows of the sharing table) are not scripted; the tag's README says what they need.
- G37 and G38 run in the recon image: `bash experiments/stateful-recon/run_G37_streamvggt-step0.sh` and `run_G38_cut3r-step0.sh`, each with `metrics` to recompute its numbers from `outputs/stateful-recon/`.
  They start only after G36 has finished, and calibrate against its `depthbf16` step 0: `bash experiments/capacity/run_G36_driver-recheck.sh` writes it to `outputs/capacity/G36/`.
  Where that runner is absent, `./reproduce.sh smoke` runs the same step 0 into `outputs/reproduce/smoke/`; put `G36_STEP0=outputs/reproduce/smoke/step0 G36_DONE=outputs/reproduce/smoke/metrics.json` in front of either runner to use it.
  The two runners share a lock (`outputs/stateful-recon/.gpu.lock`), so they never run at the same time.
  `build` converts CUT3R's checkpoint once, offline, into a plain state_dict (`third_party/weights/cut3r/cut3r_512_dpt_4_64.state_dict.pt`, its sha256 added to `third_party/weights/SHA256SUMS`); nothing loads the original checkpoint, because its loader can run code.
- G43 (and G42 before it) run in their own images: `bash experiments/stateful-recon/run_G43_whole-scene-step0.sh setup` clones S2Tok and ReCoSplat and downloads their weights (sha256 in `third_party/weights/SHA256SUMS`), `build` builds both images, then the runner with no argument runs every arm on the Mip-NeRF 360 scenes (`MIPNERF360`, default `~/datasets/mipnerf360/360_v2`), and `metrics` recomputes `outputs/stateful-recon/G43/metrics.json`.
  It shares G37's lock, calibration and quiet-CPU rule.
  G42's runner, which stopped at its reproduction check on a misquoted reference, is kept at the tag `g42-whole-scene-step0`; to rerun it, take the runner and `bench/wholescene_step0.py` from d5faa28, where it ran (LOG G42).

## Live server

`bench/live_server.py` serves real browsers with the protocol of issue #20: `/user` (admitted, capture, SSU1 results; JPEG keyframes and `shown` back) and `/control` (dashboard events; `?preview=1` adds every result).
It runs the configuration the capacity experiments found best: OptD with ViT-S depth (G16, G22, G23), admission at 0.89 of the measured rate and latest-wins queueing (G19), round-robin or weighted users (G21, G32, `--policy wfq`, `/user?weight=4`), staggered capture phases (G29), JPEG decoding off the GPU loop (G30) and q8 updates (G20).

```bash
bash bench/live.sh --static viewer/dist --log outputs/live/events.jsonl   # 127.0.0.1:8765, the GPU in the StreamSplat image
ssh -N -L 8765:127.0.0.1:8765 <server>                                    # on each laptop, then open http://localhost:8765/user.html
python probes/live_client.py --users 4 --duration 30                      # headless users and a dashboard: checks the protocol
```

- `--static` serves the viewer's built pages on the same port; the build must include `user.html` and `monitor.html` as entries.
- Checked on 2026-12-09 with `probes/live_client.py` against the RTX 6000 Ada: 4 users at 1 Hz got 29 results each, e2e p50 about 53 ms; of 30 users connecting within 6 s, 22 were admitted (worst p95 0.48 s) and 8 refused with 4001.
- Not a measurement: the numbers above come from one run each; a registered experiment is still to come.

## Browser viewer

`viewer/` draws StreamSplat's updates (SSU1, `docs/update-format.md` on the G20 branch) in the browser with WebGPU.
It is [WebSplatter](https://github.com/websplatter/WebSplatter) at `16bb06e` (MIT) plus this project's code; `viewer/UPSTREAM.md` lists what was added.
It needs Node.js 18 or later and Chrome or Edge with WebGPU; no GPU server.

```bash
cd viewer && npm ci
npm run dev -- --port 5173 --strictPort                 # serves the pages at http://localhost:5173
node ssu/fake-server.mjs --capacity 4 --sim-users 3     # ws://localhost:8765, the #20 protocol, replaying G20's recordings
```

| Page | What it is |
|---|---|
| `http://localhost:5173/user.html` | One user (#20 `/user`): camera or test pattern, upload a JPEG on each `capture`, draw the results, send `shown` |
| `http://localhost:5173/monitor.html` | The monitor (#20 `/control?preview=1`): users, refusals, GPU memory, load, per-user end-to-end p50/p95, and up to four users' pictures |

- The fake server answers every keyframe with one of G20's q8 recordings, read from `outputs/streaming/G20/record/q8/user<r>/<keyframe>.ssu` (G20's step 2 writes them; `--rec` points elsewhere). Its service time and GPU memory are made up at G16's scale.
- `node ssu/check-fake-server.mjs` checks the protocol; `ssu/check-ssu.ts` checks the conversion (see its header).
- Add `ssu_gpu=1` to a page's URL to evaluate the Gaussians on the GPU (G33: 0.5 ms of CPU per update instead of 8-9 ms), and `ssu_interp=replay` to replay the motion between the two keyframes of each update over one period. The CPU path (G28) stays the default.
- `experiments/viewer/run_G28_viewer-browser.sh` and `run_G33_gpu-eval.sh` are the two browser experiments; G33's opens Chrome itself (`viewer/bench.html`) and needs nobody at the machine.
- The first multi-user replay page (`viewer/multi.html`, superseded by the monitor and the fake server) and the recordings' field-range check (`viewer/ssu/stats-ssu.ts`, used once to check G20's recordings against StreamSplat's activations) are at the tag `viewer-replay-page-2026-12-08`.

## Third-party code, models and data

`./reproduce.sh setup` downloads these; none are in this repository.

The browser renderer [WebSplatter](https://github.com/websplatter/WebSplatter) is the exception: it is in `viewer/` under its MIT license (`viewer/LICENSE`).

| Item | License |
|---|---|
| [StreamSplat](https://github.com/DSL-Lab/StreamSplat) code and checkpoint | none published, so we do not redistribute it |
| [Depth Anything V2 Large](https://huggingface.co/depth-anything/Depth-Anything-V2-Large) weights | CC BY-NC 4.0 |
| [Depth Anything V2 Base](https://huggingface.co/depth-anything/Depth-Anything-V2-Base) and [Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small) weights (`--depth-model`, G23) | CC BY-NC 4.0 and Apache 2.0 |
| [DINOv2](https://github.com/facebookresearch/dinov2) ViT-B/14 weights | Apache 2.0 |
| [LPIPS](https://github.com/richzhang/PerceptualSimilarity) and [torchvision](https://github.com/pytorch/vision) VGG16 weights | BSD-2-Clause, BSD-3-Clause |
| Test clip from [KITTI-360](https://www.cvlibs.net/datasets/kitti-360/), via AnySplat's examples | CC BY-NC-SA 3.0 |
| [DAVIS 2017](https://davischallenge.org/davis2017/code.html) trainval 480p | CC BY-NC 4.0 |
| [StreamVGGT](https://github.com/wzzheng/StreamVGGT) code and [weights](https://huggingface.co/lch01/StreamVGGT) | CC BY-NC-SA 4.0 |
| [TTT3R](https://github.com/Inception3D/TTT3R) code and the [CUT3R](https://github.com/CUT3R/CUT3R) weights; the recon image's compiled curope kernel derives from them | CC BY-NC-SA 4.0 |

## License

The code is under the MIT License ([LICENSE](LICENSE)).
