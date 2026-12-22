# SplatServe: live feed-forward 3D Gaussian Splatting for many users on one GPU

![Six users reconstructing six scenes at once on one GPU](docs/media/hero_six_sessions.gif)

*Six browser sessions on one RTX 6000 Ada, each rebuilding its own Mip-NeRF 360 scene from one photo per second with S2Tok's full update (a demo recording, sped up).*

![The user page](docs/media/user_page.png)

*The user page: a camera or a video goes in, the user's own 3D scene comes back and is drawn in the browser with WebGPU.*

Many users stream live video to one server.
One GPU runs a feed-forward 3D Gaussian Splatting (3DGS) model for each of them and streams each user's scene back to the browser.
Every user sends one keyframe per second and needs a result for every keyframe within 1 s at the 95th percentile.
To our knowledge, no published system does this.

## Four models on one GPU

| Model | Per-user state | Users | + partial update | + novelty gate |
|---|---|---|---|---|
| StreamSplat | previous keyframe's features, 25.5 MB | 20 | n/a | 30 pass |
| CUT3R | fixed recurrent state, 3.9 MB | 24 | not run | fails at 48 |
| StreamVGGT | 10-frame KV cache, 771 MB | 11 | n/a | 22 pass |
| S2Tok | whole-scene tokens, 26.7 MB when full | 5 | at least 13 | 20 pass |

Each column adds one technique to the one before it, on one RTX 6000 Ada.
*+ novelty gate* holds when every other upload repeats the previous view (a simulated held phone); without the gate, all four fail at those counts.
*n/a*: the state has no growing set of tokens to update in part; CUT3R's state has, but its gain is bounded at 3 users, so it was not run.

## The story in five steps

### 1. The starting point: 4 users

We started from StreamSplat, a feed-forward 3DGS model that turns each new video keyframe into Gaussians in one network pass.
Its released code serves only 4 users on one GPU.
The limit is compute, not memory: the GPU is busy all the time while most of its memory stays free.

### 2. Less compute per update: 4 to 20 users

The classic ways to share a GPU, time-slicing, MPS, batching and more processes, add no users, because the GPU is already busy.
Less work per update does: a per-user feature cache, bf16, CUDA graphs, pinned input and a smaller depth model take one GPU from 4 to 20 StreamSplat users.

### 3. SplatVisor: each session managed like a VM

SplatVisor serves the users in turn, keeps only each user's newest keyframe, and admits a new user only while the GPU stays under 89% busy.
Like a hypervisor, it suspends a StreamSplat session in under 50 ms, migrates it to another server with no keyframe lost, and a warm standby replaces a crashed server in under 3 s.

### 4. The novelty gate: skip the model when nothing changed

A phone held still sends nothing new.
The gate shrinks each upload to a 32x18 grey thumbnail and skips the model when no cell changed by more than 39.6 grey levels since the last frame that ran.
When half of the uploads repeat, three of four models serve up to twice the users.

### 5. S2Tok: the whole scene, and the partial update

StreamSplat sees only its latest keyframes; S2Tok keeps the whole scene in a memory of up to 4000 tokens.
As the memory fills, an update slows from 64 to 157 ms, so one GPU serves 5 users.
Our partial update runs 1000 random tokens per keyframe: 71 ms, at least 13 users, and the same median quality.

<details>
<summary>Where each number comes from, and its limits</summary>

Every measured number above has an entry in [LOG.md](LOG.md) with its command; the runners are under `experiments/`, and those not at the tip are at the tag `full-2026-11-25`.
The novelty claim rests on the progress report's related-work search of systems, architecture, networking and multimedia venues and arXiv, 2023 to November 2026.

- Table: users G34, G64, G63, G48; partial update G56, G65; novelty gate G61, G63, G64; state sizes G39, G64, G63, G47.
  StreamSplat's 20 was measured on a second RTX 6000 Ada under an earlier driver (G34).
  On our card, since a driver update on 2026-12-09, G16's code runs about 14% slower and the live server's settings 9% slower; the driver was not separated from other changes to the machine (G36).
  S2Tok's 13 is the top of the grid that was run, with full memories on one scene (G56); its gate column uses the partial update (G61).
- Step 1: G6, G15.
- Step 2: sharing G6, G9, G26; the 4 to 20 ladder G15, G16, G20, G22, G23, G34, where the live server's users are headless clients over loopback.
  bf16 costs 0.18 dB of keyframe PSNR on DAVIS val (G12); the smaller depth model, ViT-S, keeps the mean DAVIS PSNR, but 6.8% of novel-frame windows lose more than 0.5 dB (G23).
  At one keyframe per second, StreamSplat's in-between frames score 17.7 dB, 5.9 dB below the paper's 4.8 keyframes per second (G24).
  Each model runs in its own container and its users share one process: splitting the users over 2 or 3 processes adds no users and costs 4.5 GiB per extra process (G26), and containers do not isolate GPU time (G41).
- Step 3: round-robin G21; latest-wins and admission G16, G19.
  Admission charges a measured update time that undercharges as load or scenes grow: the live server admitted 22 StreamSplat users where 20 fit, and 1-4 missed the SLO (G34); 10 S2Tok users joining together were all admitted and all missed it (G46), until `--service-floor 0.157` charged each the full-memory cost (G51).
  A StreamSplat session suspends in at most 47 ms and migrates in 58-128 ms (G39); an S2Tok session suspends in 90-237 ms and migrates in 43-317 ms, and with 2 users on each of two servers sharing the GPU all 20 moves were refused (G47).
  Failover: 0.9-1.7 s for simulated users (G44) and 1.7-2.6 s on the live server (G45), StreamSplat only, a killed process rather than a GPU fault, on an RTX 5080; the standby is a second server holding 2.25-4.3 GiB of GPU memory.
- Step 4: the threshold was fixed on 3 Mip-NeRF 360 scenes and checked on 4 others, DAVIS and KITTI-360, and the held frames are simulated (G61); G63; CUT3R, tested at exactly twice its capacity, falls behind and the gate stops skipping (G64).
  Each gated upload resends the last result, so egress rises about 1.45x (G61); sending only the changed tokens brings S2Tok's to 40 Mbit/s (G62).
- Step 5: 64 to 157 ms G45b, G59; 5 users G48; 71 ms and at least 13 users G56; offline quality at 252x252, median +0.08 dB and worst -0.68 dB (G55); random tokens beat attention (G55), round-robin (G60) and an even stride (G66).

</details>

## Run the demo

You need Linux, an NVIDIA GPU with about 16 GB free (we use an RTX 6000 Ada), Docker with the NVIDIA Container Toolkit, Node.js 18 or later, git, curl and unzip, and about 80 GB of disk.
The first run downloads about 35 GB (the demo uses about 8 GB of the weights; the rest serve the experiments) and takes about 25 minutes on a fast link.

```bash
git clone https://github.com/kylevirtuous1211/SplatServe.git && cd SplatServe
./reproduce.sh setup                                                # StreamSplat, its checkpoints, the KITTI-360 clip
arch=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)
docker build --build-arg TORCH_CUDA_ARCH_LIST=$arch -t streamsplat:5d686e9 -f docker/streamsplat/Dockerfile third_party/StreamSplat
bash experiments/stateful-recon/run_G43_whole-scene-step0.sh setup  # S2Tok, ReCoSplat and their weights (11 GB, no progress output)
docker build -t s2tok-live:96e8f58 -f docker/s2tok-live/Dockerfile docker/s2tok-live
(cd viewer && npm ci && npm run build)
bash bench/live.sh --static viewer/dist                             # StreamSplat on 127.0.0.1:8765
MODEL=s2tok bash bench/live.sh --static viewer/dist                 # S2Tok on 127.0.0.1:8768, in a second terminal
```

Open http://localhost:8765/user.html, pick StreamSplat or S2Tok, choose Camera, Video file or Sample video, and press Connect.
From a laptop, forward both ports first: `ssh -N -L 8765:127.0.0.1:8765 -L 8768:127.0.0.1:8768 <server>`.
S2Tok starts with its full update (5 users); add `--active-tokens 1000 --select random` for the partial update of step 5 and `--novelty 39.58` for the gate of step 4.
Ports 8765 and 8768 taken? Start the servers with `PORT=8785 NAME=splatserve-a` and `MODEL=s2tok PORT=8788 NAME=splatserve-b`, then open `http://localhost:8785/user.html?servers=StreamSplat=ws://localhost:8785,S2Tok=ws://localhost:8788`.
We ran these steps from a fresh clone on 2026-12-22; [Live server](#live-server) below has the other models and SplatVisor's commands.

The checkpoints are the authors' own; the setup scripts download them and check their sha256:

| Model | File | From | License |
|---|---|---|---|
| StreamSplat | `streamsplat.safetensors` | the authors' Google Drive, linked from [StreamSplat](https://github.com/DSL-Lab/StreamSplat) | none published, so we do not redistribute it |
| Depth Anything V2 Small | `depth_anything_v2_vits.pth` | [Hugging Face](https://huggingface.co/depth-anything/Depth-Anything-V2-Small) | Apache 2.0 |
| DINOv2 ViT-B/14 | `dinov2_vitb14_reg4_pretrain.pth` | [DINOv2](https://github.com/facebookresearch/dinov2) | Apache 2.0 |
| S2Tok | `s2tok_252.pt` | [Hugging Face](https://huggingface.co/AppliedIntuitionResearch/S2Tok) | CC BY-NC 4.0 |

To stream a Mip-NeRF 360 scene as in the GIF, download [360_v2.zip](http://storage.googleapis.com/gresearch/refraw360/360_v2.zip) (12.5 GB, from the [Mip-NeRF 360 page](https://jonbarron.info/mipnerf360/)), turn one scene into a one-photo-per-second video with ffmpeg (built with libvpx), and choose it with Video file:

```bash
unzip 360_v2.zip 'garden/images_4/*' -d 360_v2
ffmpeg -framerate 1 -pattern_type glob -i '360_v2/garden/images_4/*.JPG' -vf "crop=iw:iw*9/16,scale=1024:576" -c:v libvpx-vp9 -b:v 3M garden.webm
```

## Repository map

| Path | What it holds |
|---|---|
| `bench/` | The measurement harness. `capacity.py` runs N users; `sweep_lib.sh` holds the functions the runners share. |
| `bench/live_ha.sh`, `bench/live_ha.py` | SplatServe with failover (G45, issue #42): a TCP proxy and supervisor holds the public port, runs the live server behind it and, by default, a warm standby beside it; when the active server dies it switches, closes the clients (the page reconnects by itself) and starts another standby. Same URLs as `live.sh`; `DOCKER_GPUS` as capacity.py. `--fault-at S` kills the active server for the experiment. |
| `experiments/<study>/run_G<n>_<slug>.sh` | The runners of the four final experiments: G8 (quality of the released model), G12 (bf16 model), G15 (released against Opt), G16 (Opt+DepthBF16). Each writes its numbers to `outputs/` (untracked). |
| `experiments/isolation/run_G21_heavy-user-round-robin.sh` | Issue #5's first step: does one user who sends keyframes too fast delay the others, and does serving the users in turn (`--policy rr`) stop it? |
| `experiments/isolation/run_G44_failover.sh` | Issue #42: when the one server process dies (`--fault-at` injects the fault), how long does each user wait for its next update with a new server started after the fault (`--recovery cold`) or a warm standby that takes over (`--recovery standby`), and what does the standby cost? It first ramps the load on the machine it runs on and picks the number of users from where the server stops holding. |
| `experiments/isolation/run_G45_live-failover.sh` | Issue #42 on the real server: with real WebSocket users, how long does each wait for its next result after the server process is killed, with a cold restart or a warm standby behind `live_ha.py`, and what do the proxy and the standby cost? Its header holds the registration. |
| `experiments/isolation/run_G41_cross-env-step0.sh` | StreamSplat and StreamVGGT, each in its own container on one GPU (registered for a nano4 H200; it ran on this machine's RTX 6000 Ada after the H200 smoke job failed): does time-slicing, MPS or MPS with an SM cap keep the light tenant's update time? No: LOG.md G41. The header holds the registration; `experiments/isolation/g41.py` runs one arm and computes the checks and numbers, `bench/tenant_loop.py` is one tenant, and `probes/g41_metrics_check.py` checks the metrics on synthetic runs. |
| `experiments/stateful-recon/` | The first step for models that remember past frames: G37 (StreamVGGT) and G38 (CUT3R/TTT3R), each one user's per-frame time and memory on our GPU against the published speeds; G42 and G43 (S2Tok against ReCoSplat, the whole-scene models that replace StreamSplat; G43 selects S2Tok). Each runner's header holds its registration; `bench/streamvggt_step.py`, `bench/cut3r_step.py` and `bench/wholescene_step0.py` hold the per-user code, `bench/recon_lib.sh` the measurement hygiene they share. |
| `probes/` | Checks that the runners call before they time anything: model equivalence, and the server's scheduling (`scheduler_check.py`, `serve_policy_check.py`), and its fault and takeover (`failover_check.py`, G44). |
| `LOG.md` | The experiment log: question, command, number and what each entry overturns. Read an entry when you need the evidence for a number. |
| `.claude/rules/` | Rules for coding agents, such as the check before every push. |
| `data/README.md` | Every kind of data the project uses (datasets, weights, recordings, outputs, images): where it lives, how to get it and whether it is in git. |
| `docker/` | The StreamSplat image, the recon image (StreamVGGT and CUT3R/TTT3R, for G37 and G38), the S2Tok and ReCoSplat images (G42, G43) and the TeX image. The StreamSplat Dockerfile's build args select another CUDA and torch for a GPU the pinned torch does not know (Blackwell: the `-cu128` build in its header, used on meow4 for G44); tag such an image apart and run with `STREAMSPLAT_IMAGE` set. |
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
- G41's numbers come from `bash experiments/isolation/run_G41_cross-env-step0.sh local` on this machine, which runs only between 01:00 and 06:00 Asia/Taipei and only on an idle GPU without MPS; its outputs go to `outputs/isolation/G41/local/`, and `metrics local` re-derives them.
  The registered nano4 path, whose smoke job failed on the H200 (LOG G41), runs over an open `ssh nano4` control socket: `G41_SIF_DIR=<dir with the two SIFs> G41_ACCOUNT=<the NCHC project the plan approved> G41_NANO_USER=<your nano4 user> bash experiments/isolation/run_G41_cross-env-step0.sh stage`, then, with `G41_NANO_USER` still set, `smoke`, `fetch`, `metrics smoke`, `submit`, `fetch` and `metrics`.
  `python3 probes/g41_metrics_check.py` checks the metrics and bug checks on synthetic runs, without a GPU.
- G43 (and G42 before it) run in their own images: `bash experiments/stateful-recon/run_G43_whole-scene-step0.sh setup` clones S2Tok and ReCoSplat and downloads their weights (sha256 in `third_party/weights/SHA256SUMS`), `build` builds both images, then the runner with no argument runs every arm on the Mip-NeRF 360 scenes (`MIPNERF360`, default `~/datasets/mipnerf360/360_v2`), and `metrics` recomputes `outputs/stateful-recon/G43/metrics.json`.
  It shares G37's lock, calibration and quiet-CPU rule.
  G42's runner, which stopped at its reproduction check on a misquoted reference, is kept at the tag `g42-whole-scene-step0`; to rerun it, take the runner and `bench/wholescene_step0.py` from d5faa28, where it ran (LOG G42).

## Live server

`bench/live_server.py` serves real browsers with the protocol of issue #20: `/user` (admitted, capture, SSU1 results; JPEG keyframes and `shown` back) and `/control` (dashboard events; `?preview=1` adds every result).
It runs the configuration the capacity experiments found best: OptD with ViT-S depth (G16, G22, G23), admission at 0.89 of the measured rate and latest-wins queueing (G19), round-robin or weighted users (G21, G32, `--policy wfq --allow-weight`, `/user?weight=4`), staggered capture phases (G29), JPEG decoding off the GPU loop (G30) and q8 updates (G20).

```bash
bash bench/live.sh --static viewer/dist --log outputs/live/events.jsonl   # 127.0.0.1:8765, the GPU in the StreamSplat image
ssh -N -L 8765:127.0.0.1:8765 <server>                                    # on each laptop, then open http://localhost:8765/user.html
python probes/live_client.py --users 4 --duration 30                      # headless users and a dashboard: checks the protocol
```

- `--static` serves the viewer's built pages on the same port; the build must include `user.html` and `monitor.html` as entries.
- Checked on 2026-12-09 with `probes/live_client.py` against the RTX 6000 Ada: 4 users at 1 Hz got 29 results each, e2e p50 about 53 ms; of 30 users connecting within 6 s, 22 were admitted (worst p95 0.48 s) and 8 refused with 4001.
- The numbers above come from one run each. G34 (`experiments/live/run_G34_live-capacity.sh`) measured it: 20 users at 1 Hz over loopback (worst p95 0.27-0.44 s at 20 users), 7 ms per update outside the GPU loop; its admission admits 22 of 30 and 1-4 of them miss the SLO, consistent with the update-time estimate being taken at low load.

### Choosing a model

Each model runs in its own server process and container on the same GPU, on its own port, and a user picks one by the link they open.

```bash
bash bench/live.sh --static viewer/dist --no-auto-suspend   # StreamSplat, 127.0.0.1:8765, StreamSplat image
bash bench/live.sh --model streamvggt --no-auto-suspend     # StreamVGGT, 127.0.0.1:8766, recon image
bash bench/live.sh --model cut3r --no-auto-suspend          # CUT3R, 127.0.0.1:8767, recon image
ssh -N -L 8765:127.0.0.1:8765 -L 8766:127.0.0.1:8766 -L 8767:127.0.0.1:8767 <server>   # on each laptop
```

Each laptop then opens http://localhost:8765/, whose banner links the user page of each model: `user.html?server=ws://localhost:8766` and `8767` for StreamVGGT and CUT3R.
The StreamSplat and S2Tok links open one user page with a button that switches between the two servers (`user.html?servers=StreamSplat=<url>,S2Tok=<url>&server=<the first one to join>`); the banner derives their URLs from its own address, ports 8765 and 8768 over http and 443 and 8443 over https (the tailnet's `tailscale serve`).
Opened with neither parameter, `user.html` derives the same two servers from its own address (`viewer/src/ssu/servers.ts`); the pad under its view moves the camera while held, and two fingers zoom and pan (`viewer/ssu/check-orbit.ts` checks both in Node).
Only the StreamSplat server needs `--static`, because the pages reach the other two through `?server=`; `monitor.html?server=ws://localhost:8766` watches another server, since `bench/live.sh` lets the pages from 8765 into the other two servers' `/control`.
The new links need a fresh viewer build (`cd viewer && npm run build`).

- StreamVGGT and CUT3R are point-map models that remember past frames (G37, G38).
  Each keyframe is one call of the step function checked bitwise against the authors' code (`bench/streamvggt_step.py`, `bench/cut3r_step.py`).
  `bench/recon_engines.py` draws the current view's depth as one Gaussian per 2x2 pixels in StreamSplat's update format, so the browser needs no change.
- StreamVGGT keeps frame 0 and the latest `--window` frames (9 by default) in its caches, and takes its depth from the depth head.
  CUT3R runs in fp32 with the authors' update rule `cut3r`.
- Opacity comes from the model's confidence, so regions it is unsure of fade into the grey background.
  These are often the sky and far buildings, and with CUT3R also near surfaces without texture, such as a plain white wall.
- Suspend and snapshot were checked for every model, and a server refuses a snapshot or a migrating session from another model.
  Migration between two servers of the same point-map model, and hibernation of a point-map server, have not been run.
  `bench/live.sh` keeps each point-map model's snapshots in its own folder, `outputs/live/snapshots/<model>/`.
- With the three servers up, 8766 is StreamVGGT's: a second StreamSplat server to migrate to goes on another port, e.g. `PORT=8768 NAME=splatserve-b bash bench/live.sh`, and `ws://127.0.0.1:8768` replaces `8766` in SplatVisor's migration examples below.
- The quality on the user page (`--quality`, 17.7 dB by default) is StreamSplat's.
  No PSNR was measured for StreamVGGT or CUT3R, so their user pages show it as not measured.
- Checked on 2026-12-12 (functional, not a measurement): each server alone, and the three together, served 2 headless users for 30 s with `probes/live_client.py` (LIVE_CLIENT_OK, no traceback).
  `probes/recon_gaussians_check.py` checks the conversion on the CPU in the recon image.

### S2Tok: each user's whole scene

S2Tok (G43) keeps a scene memory per user, up to 4000 tokens, and every update carries the user's whole scene so far (a static SSU1 update, `docs/update-format.md`).

```bash
bash bench/live.sh --model s2tok --static viewer/dist   # 127.0.0.1:8768, the s2tok-live image (docker/s2tok-live)
```

- One user's whole scene reaches a browser at one update per second: about 115 ms of server time and 1.5 MB per update, 28 ms to apply in the page, and the viewer draws it as gsplat does, at 58 dB PSNR between the two (G44b, `experiments/whole-scene/run_G44b_s2tok-step0.sh`).
- An update grows from about 60 ms to 157 ms as the scene memory fills, then stays flat.
- On the RTX 6000 Ada the server serves 5 users with full scenes at one update per second, and 6 fail (G48, `experiments/capacity/run_G48_s2tok-capacity-full.sh`; G45b, `experiments/capacity/run_G45b_s2tok-capacity.sh`, measured the same 5 on a scene that fills late).
- The admission charges every user the cost of an empty scene, so 10 users joining at once are all admitted and all miss the SLO (G46, `experiments/capacity/run_G46_s2tok-admission.sh`).
  Keep a demo at 5 phones.
- `--service-floor 0.157` makes the admission charge every user a full scene's update: of 10 users joining at once it admits 5, all within the SLO, and refuses the rest at the door (G51, `experiments/capacity/run_G51_s2tok-reserve.sh`).
- A smaller scene memory (`--scene-tokens 2000`) would make updates cheaper, but costs bonsai 1.31 dB of Final PSNR, so it is not a safe default and its capacity was not measured (G52, `experiments/capacity/run_G52_s2tok-token-cap.sh`).
- Almost all of a full-scene update is the network itself: at 4000 tokens 164.6 of 167.2 ms is `model.step`, and every copy between the CPU and the GPU together is under 3 ms; with the memory capped at 1000 tokens an update takes 68.7 ms, and the frame's own pass, the intercept, 37.5 ms (G54, `experiments/partial-update/run_G54_s2tok-time-split.sh`, whose `profile` attributes each kernel to the part of the network that launched it).
- The partial update (`bench/s2tok_partial.py`) sends only k scene tokens through the network each step and keeps the others' Gaussians: with k = 1000 picked at random, Final PSNR matches updating all 4000 at the median of the 7 scenes (+0.08 dB; worst -0.68), while picking them by the admission head's attention loses 0.30 dB and the newest 1000 lose 2.07 (G55, `experiments/partial-update/run_G55_s2tok-partial-quality.sh`).
  It replicates on an H200 within 0.05 dB, and k = 2000 loses nothing (G57, `run_G57_s2tok-partial-h200.sh`); refreshing the tokens in round robin loses 2.1 dB to random (G60, `run_G60_s2tok-partial-rr.sh`).
- With the partial update (`--active-tokens 1000 --select random`) one RTX 6000 Ada serves at least 13 S2Tok users with full scenes at one keyframe per second, against 5 with every token updated; 13 is the top of the grid that was run (G56, `experiments/partial-update/run_G56_s2tok-partial-capacity.sh`).
- `--park` sends a user whose memory is full its last scene again without running the model: once a crowd has scanned, the GPU idles (G58, `experiments/capacity/run_G58_s2tok-park.sh`).
- Where an update's time goes, part by part: `bench/s2tok_time_split.py profile` (G59, `experiments/partial-update/run_G59_s2tok-time-profile.sh`): attention is 21.5 of 157 ms.
- `--novelty 39.58` skips the model for an upload whose thumbnail barely differs from the user's last frame that ran it, for any model: with users holding still half the time it serves 20 S2Tok users and 30 StreamSplat users where both fail without it, and gates nothing when nobody pauses (G61, `experiments/capacity/run_G61_novelty-gate.sh`, its nano4 half `g61_nano4.sh`).
- `--delta` sends only the tokens that changed (`static-delta`, `docs/update-format.md`): with the partial update, egress at 10 users falls from 137.5 to 37.0 Mbit/s at the same capacity; the viewer does not read deltas yet (G62, `experiments/streaming/run_G62_delta-updates.sh`).
- With one user over capacity, `--policy wfq --allow-weight` and that user joining with `/user?weight=0.25` keep the other five within the SLO while it loses a third of its keyframes; served in turn, all six fail (G53, `experiments/isolation/run_G53_s2tok-weights.sh`).
- SplatVisor keeps each full scene through suspend and migration; hibernation takes about 4.2 s and wake 1.7 s for the 10.8 GiB process (G47, `experiments/visor/run_G47_s2tok-visor.sh`).
- The scan game (opt-in: the Game toggle before Connect, or `user.html?game=1`): the meter is the scene memory's fill, `tokens / max_tokens` from each update's header, and a purple wave plays once, until Clear, when the memory is full or at least half full with under 2% added over the last 10 shown updates.
  It reads "S2Tok finds nothing new in what you showed it", not "you scanned the whole room": standing still, the meter moved by at most 1.7 points; on a forward drive it stalled at 24% and never fired (G50, `experiments/coverage-game/run_G50_scan-game.sh`).
  A camera-based version, crediting cells seen from two directions, was not built: the camera direction recovered from S2Tok's own Gaussians was 13 degrees off (median) on stump, and the extra decode cost 42-45 ms per update (G49, `experiments/coverage-game/run_G49_coverage-game.sh`).
- `probes/live_client.py --video <photo folder> --frames 0 --bounce` sends a folder of photos, as the capacity runners do; `probes/live_client_check.py` checks its frame choice on the CPU.
- `probes/static_ssu_write.py` writes static updates from S2Tok scene snapshots, so the viewer can be tested without the server.

### Four models, four kinds of per-user state

The same live server and protocol (stump's photos, one keyframe per second, G34's SLO, two repeats per point) measured on every model, on one RTX 6000 Ada.
P = floor(0.89 / (1.12 t)) is the cost model's prediction from one user's update time t (G54); it is a floor in every row and within 1 user only where it was calibrated.

| model | per-user state | state's share of an update | t (ms) | P | capacity | gate, users holding still half the time |
|---|---|---|---|---|---|---|
| StreamSplat | 24.3 MiB feature cache, the last two windows only | not measured | 43.6-48.2 (G34) | 16-18 | 20 (G34, another day) | passes at 30 (G61) |
| S2Tok, full update | memory growing to 4000 tokens, 26.7 MB | about 0.78 (G54: 32.1 us per token over 37.5 ms) | 157.0 (G59) | 5 | 5 (G48) | |
| S2Tok, partial update | the same, a quarter updated per step | | 71.3 (G56) | 11 | at least 13 (G56, the grid's edge) | passes at 20 (G61) |
| StreamVGGT, W = 9 | KV cache of frame 0 + 9, full at keyframe 10, 771 MB | 0.37 (G37's a + b (W + 2)) | 85.5 (G63) | 9 | 11 (G63) | passes at 22 = 2C (G63) |
| CUT3R | fixed recurrent state, full at frame 0, 3.9 MB | 0.18 (G65) | 44.2 (G64) | 17 | 24 (G64) | fails at 48 = 2C (G64) |

- `bash experiments/capacity/run_G63_streamvggt-capacity.sh metrics` and `run_G64_cut3r-capacity.sh metrics` re-derive the two new rows from `outputs/capacity/G63`, `G64`.
- The gate on CUT3R fails because the overload starts while 48 users join, and once the queue drops keyframes every upload the server reaches is a new photo, so nothing is gated again (G64).
- A partial update of CUT3R's state could add at most 3 users by G65's rule (`experiments/partial-update/run_G65_cut3r-time-split.sh`); it was not run.
- Spreading S2Tok's active tokens evenly (the `stride` selector of `bench/s2tok_partial.py`, offline only) beats round robin by 1.33 dB but still trails random by 0.35 (G66, `experiments/partial-update/run_G66_s2tok-partial-stride.sh`).

### SplatVisor: each user's session managed like a virtual machine

The live server keeps one session per user: the feature cache StreamSplat carries from one keyframe to the next (24.3 MiB on the GPU) plus a share of the GPU.
SplatVisor gives each session the lifecycle a hypervisor gives a VM:

| Verb | What happens | VM analogue |
|---|---|---|
| profile `S` / `M` / `L` | one keyframe every 2 / 1 / 0.5 s, weight 1 / 1 / 2 in `wfq`; admission counts the new rate (`/user?profile=L`, or resize while running) | vGPU profile, live resize |
| pause / resume | no more keyframes; the state stays on the GPU; resume continues from it | pause |
| suspend | the state moves to host memory and the GPU memory is returned; resume moves it back | suspend to RAM, ballooning |
| `--auto-suspend` | off by default. A page that goes to the background (`visibilitychange`) is suspended; back in front, it resumes or queues, unless the operator changed its state meanwhile | idle reclaim |
| `--overcommit` | a user who does not fit waits in a queue instead of a 4001 refusal; the oldest waiting session starts when room frees | overcommit with admission |
| snapshot / restore | the state and the last result are saved to `--snapshots`; restore loads them into any session and sends the picture at once | VM snapshot |
| evict | closes the session (4003) | destroy |
| hibernate / wake | the whole server process leaves the GPU: NVIDIA's `cuda-checkpoint` copies every GPU allocation (model, CUDA graphs, paused sessions) to host memory and releases the GPU, while the CPU side keeps the sockets; a user joining wakes it. `--hibernate-after s` does it when no session has run for s seconds | VM suspend (transparent, the whole machine) |
| preempt | `--preempt outputs/live/batch.pid`: a best-effort GPU job (`bench/batch.sh`, here StreamSplat over a clip, unmodified) runs only while the server hibernates; a user joining checkpoints the job off the GPU before the server wakes, and hibernating restores it | spot / preemptible VMs |
| migrate | the session moves to another server process (on loopback, or one listed with `--peers ws://host:port`, since the browser and its camera follow): the destination reserves room, the keyframe in flight finishes, the features are copied, and the browser reconnects there with a token; keyframe numbers and capture times continue | live migration (stop-and-copy) |

Sessions that are paused, suspended or queued do not count in the admission load.
Commands come from the monitor's 工作階段 panel, from the user's own page (profile, idle), or from the CLI.
`/control` takes web pages only from the server's own origin (and vite's dev server, `--allow-origin` for others); for a demo where other people's browsers reach the port, start the server with `--control-token <secret>` and open `monitor.html?token=<secret>` (or `SPLATCTL_TOKEN=<secret> bash bench/splatctl.sh ...`); without the token, everything but `list` and `snapshots` is refused.
A laptop that reaches the servers through `ssh -L` needs a tunnel for every server a session may move to, e.g. `-L 8765:127.0.0.1:8765 -L 8766:127.0.0.1:8766`; if the page cannot follow a migration, it says so and 連線 retries within 30 s.

```bash
bash bench/live.sh --overcommit --static viewer/dist
bash bench/splatctl.sh list                  # state, profile, period, weight, quality, feature bytes per session
bash bench/splatctl.sh suspend 2             # also: pause, resume, evict, profile <rank> S|M|L
bash bench/splatctl.sh snapshot 0 demo       # then: snapshots, restore <rank> demo
bash bench/splatctl.sh migrate 0 ws://127.0.0.1:8766   # to a second server (PORT=8766 NAME=splatserve-b bash bench/live.sh)
```

Two levels of reclaiming GPU memory: suspend moves one session's 24.3 MiB and knows what it moves (application-aware); hibernate moves the whole process without the code knowing (transparent), about 2.7 GB including the CUDA context, and costs the next user a wake-up.
Hibernation needs the `cuda-checkpoint` binary from [NVIDIA/cuda-checkpoint](https://github.com/NVIDIA/cuda-checkpoint) (`bin/x86_64_Linux`, driver 550 or newer): `CUDA_CHECKPOINT=/path/to/cuda-checkpoint bash bench/live.sh --hibernate-after 20`, then `bench/splatctl.sh hibernate|wake` by hand.
Run on the host, the binary is refused (the server runs in a container's PID namespace), so live.sh mounts it into the container and the server toggles itself.

Live migration is stop-and-copy because StreamSplat rewrites all of a session's features at every keyframe (pre-copy would send everything again), but nothing changes between two keyframes, so a copy that ends before the next capture loses none.
The monitor offers 搬到… with `monitor.html?peers=ws://127.0.0.1:8766`.

- Checked on 2026-12-11 (functional, not a measurement) with 3 headless users, the CLI, 26 idle connections and the two pages in real-GPU headless Chrome:
  - pause and suspend dropped the planned load from 0.12 to 0.04, and suspend lowered allocated GPU memory from 1311 to 1286 MiB;
  - profile L gave a 0.5 s period and 20.3 dB; a 28.2 MB snapshot restored as a 2.07 MB picture;
  - with `--overcommit`, 19 sessions ran and 7 queued; an idle user was suspended and the first queued one started; a running user leaving started the next;
  - the server logged no traceback.
- Live migration, checked on 2026-12-11 (functional) with two servers on the same GPU and `probes/live_client.py`:
  - one session moved back and forth 14 times: 24.3 MiB each, 48–108 ms from the command to the features loaded at the destination, the browser reconnected 2–6 ms after the event;
  - no keyframe was lost (80 captures, 79 results, keyframe 0 has none) and results kept arriving 995–1010 ms apart;
  - a destination that cannot be reached leaves the session running where it was;
  - user.html follows a migration started from the monitor (real-GPU headless Chrome).
- Hibernation, checked on 2026-12-11 (functional) on driver 595.91.07:
  - with no running session for 10 s the server left the GPU in 1.1–1.3 s, and nvidia-smi listed no process (2704 MiB before);
  - a user joining woke it in 0.77–0.82 s, and a paused session kept its state through hibernation (keyframes 1 to 30 with no new keyframe 0);
  - hibernate is refused while a session runs; the monitor shows the server's state and has 整台休眠 / 喚醒.
- Preemption, checked on 2026-12-11 (functional): with the server idle the batch job ran 22–23 updates/s and was the only process on the GPU; two users joining froze it in 1.14 s, and the server woke, 1.9 s in all before the first user was served; it did no update while the users were served (both got every result), and 10 s after they left it was restored in 0.69 s and continued at 22–23 updates/s. The monitor shows 批次工作 and its state.
- Measured in G39 (LOG.md; runner `experiments/visor/run_G39_visor-costs.sh`, about 70 GPU minutes):
  - suspend replies within 47 ms and the session's next result comes within 0.93 s of resume; no other user was refused or got results out of order (their latency was not compared);
  - hibernate takes 1.0–1.1 s (2,312 MiB to no process) and wake 0.63–0.70 s; a user joining a hibernated server gets the first result 0.87 s later than on an awake one;
  - 20 migrations under load (16 other users): 58–128 ms each, no keyframe lost, the other users' p95 95.9 → 98.7 ms;
  - preemption: the batch job does nothing while users are served and runs at its full rate otherwise (1,088 updates per 120 s cycle, against 2,414 when sharing), but a joining user's first result comes after 3.1 s instead of 1.45 s and the users' p95 is 109 ms (60 ms without, 115 ms sharing). G40 found the tail's cause: the awake server ran `cuda-checkpoint --get-state` on the batch job every 0.5 s. Checking only when the state can change (`--batch-poll 0`, now the default) brings the users' p95 to 60 ms (58 ms without a batch job), with the batch job unchanged; the first result still comes after 3.1 s (1.65 s without).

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
| `http://localhost:5173/user.html` | One user (#20 `/user`): camera, a video file or the server's sample clip, upload a JPEG on each `capture`, draw the results, send `shown` |
| `http://localhost:5173/monitor.html` | The monitor (#20 `/control?preview=1`): users, refusals, GPU memory, load, per-user end-to-end p50/p95, and up to four users' pictures |

- The pages show each update in 3D: the Gaussians at their real depths, seen through a narrow camera that turns around the scene (drag to turn, right-drag or Shift-drag to move, wheel to zoom, double-click to go back to StreamSplat's front view; buttons for front, side and top). `ssu_view=flat` gives G28's thin slab at 512 x 288, which measurement mode (`measure=...`, G28 and G33) keeps as its default; `controls=fly` gives WebSplatter's own camera.
- On a phone the page uses the back camera; hold the phone sideways, since each capture is a centred 16:9 crop. A phone needs an https address (browsers give the camera only to https or localhost pages), e.g. a tunnel to the server, and `user.html?server=wss://<that host>`.
- Without a camera, the user page offers a video file from the computer or the sample clip (`source=sample`): the live server serves its `--video`, the real KITTI-360 clip the measurements use, at `/sample.mp4`. A file the browser cannot play is reported, and the page falls back to the sample clip. `source=pattern` keeps G28's and G33's flat test picture (gradient, moving disc, clock) unchanged, so their runners upload the same content as before.
- The fake server answers every keyframe with one of G20's q8 recordings, read from `outputs/streaming/G20/record/q8/user<r>/<keyframe>.ssu` (G20's step 2 writes them; `--rec` points elsewhere). Its service time and GPU memory are made up at G16's scale.
- `node ssu/check-fake-server.mjs` checks the protocol; `ssu/check-ssu.ts` checks the conversion (see its header).
- Add `ssu_gpu=1` to a page's URL to evaluate the Gaussians on the GPU (G33: 0.5 ms of CPU per update instead of 8-9 ms), and `ssu_interp=replay` to replay the motion between the two keyframes of each update over one period. The CPU path (G28) stays the default.
- `experiments/viewer/run_G28_viewer-browser.sh` and `run_G33_gpu-eval.sh` are the two browser experiments; G33's opens Chrome itself (`viewer/bench.html`) and needs nobody at the machine.
- The first multi-user replay page (`viewer/multi.html`, superseded by the monitor and the fake server) and the recordings' field-range check (`viewer/ssu/stats-ssu.ts`, used once to check G20's recordings against StreamSplat's activations) are at the tag `viewer-replay-page-2026-12-08`.

## Third-party code, models and data

`./reproduce.sh setup` downloads these unless a row says otherwise; none are in this repository.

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
| [S2Tok](https://github.com/Applied-Intuition-Open-Source/S2Tok) code and [weights](https://huggingface.co/AppliedIntuitionResearch/S2Tok), downloaded by `run_G43_whole-scene-step0.sh setup` | CC BY-NC 4.0 |
| [Mip-NeRF 360](https://jonbarron.info/mipnerf360/) scenes (Barron et al., CVPR 2022), used by the S2Tok runs and the demo; not scripted | none stated on its page; this README shows small renderings of our reconstructions and, in the user-page screenshot, one downscaled input photo of garden |

## License

The code is under the MIT License ([LICENSE](LICENSE)).
