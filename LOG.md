# Experiment log

Append-only.
A later entry corrects an earlier one; entries are never edited.
Entries carry the prefix `G` (GPU sharing: many users, one GPU) and a running integer that is never reused.
Collisions: G44 and G45 were each taken twice, by a teammate's failover entries (PR #43, from 2026-12-15; PR #44) and by the S2Tok whole-scene entries on another branch (2026-12-16).
The later ones, begun after the teammate's first commits, are G44b (step 0 in a browser) and G45b (capacity).
The prefix `V` used in `docs/implementation_plan.md` belongs to the earlier streaming plan and is not available here.
The index of refuted claims is at the foot of this file; new entries go above it.

Lane: G1 and G2 are exploratory numbers (learning lane), approved in plan mode on 2026-11-06 (plan `misty-painting-summit`).
G3 is exploratory too, approved in plan mode on 2026-11-13 (the same plan file, reused); G4 is the reproduction attempt that gated the StreamSplat entries, and G8 (approved 2026-11-14) replaced its gate.
They are not report results.

## G1 - One AnySplat user costs 0.12-0.86 s of GPU per update and 4.6-9.4 GiB, depending on frames per update

**Question.**
What does one user cost on the RTX 6000 Ada (48 GB), as a function of k, the number of frames reconstructed per update?

**Setup.**
- AnySplat (arXiv 2505.23716) at commit 5f5e208, weights `lhjiang/anysplat@d2e8c34`, env `event_camera_2DGS/envs/anysplat` (torch 2.2.0+cu121).
- Input: `examples/video/kitti360.mp4` from the AnySplat repo (64 frames, resized and centre-cropped to 448x448).
- One process, back to back (`--period 0`), 3 warm-up updates, then 20 measured updates per k.
- Harness commit 11f8bc7, clean tree; runs started 2026-11-06T11:43-11:45Z; no other GPU process during any run.
- Service time is reconstruction only: frames to GPU, `model.inference`, `torch.cuda.synchronize`; no rendering.

**Command.**
```
for k in 2 4 8 16; do ~/Desktop/event_camera_2DGS/envs/anysplat/bin/python -B bench/capacity.py sweep --n 1 --k $k --period 0 --max-updates 20 --warmup 3 --run-dir runs/G1/k$k; done
```
The numbers below are in `runs/G1/k*/summary.json` (`svc_p50`, `svc_p95`, `peak_alloc`, `proc_vram_mib_max`, `gpu_util_mean`, `gaussians_p50`).

**Result** (n = 20 updates per k, one run each).

| k | service p50 / p95 (s) | peak allocated (GiB) | process VRAM, nvidia-smi (MiB) | GPU util mean (%) | Gaussians p50 |
|---|---|---|---|---|---|
| 2 | 0.122 / 0.123 | 3.72 | 4726 | 56 | 271,223 |
| 4 | 0.192 / 0.195 | 4.69 | 5964 | 67 | 499,157 |
| 8 | 0.395 / 0.398 | 6.63 | 8640 | 88 | 895,842 |
| 16 | 0.859 / 0.864 | 8.12 | 9576 | 97 | 1,635,866 |

- Weights and buffers held by the process: 2,944,721,308 B (2.74 GiB, 2808 MiB), the same at every k.
- The summaries mark these runs `meets_slo=False`.
  That is an artifact of `--period 0`: every update is released at t0, so `latency` is queueing by design here.
  G1 is read from service time only.
- Spread: p95 is within 2% of p50 at every k.

**Null.**
None; this is the first measurement on this line.

**Predictions for G2 (k = 8, period 1 s), written before G2 ran.**
- Memory bound: 49,140 MiB / 8,640 MiB = 5.7, so at most 5 users fit; the dry run (`runs/dryrun_1`) saw one of two processes at 10,722 MiB, so possibly 4.
- Compute bound under time-slicing: 1 s / 0.395 s = 2.5 updates per second, so capacity 2 (registered prediction 3).
- One user already keeps the GPU 88% busy at k = 8, so MPS has about 12% to recover.
  I expect MPS capacity to also be 2, which would refute registered prediction 1 (MPS serves at least one more user) at k = 8.
  At k = 2 (56% util) MPS has more room; that is not part of G2.
- Registered prediction 2 (weights dominate a process's VRAM) is already answered at N = 1:
  at k = 8 the weights are 2,808 of 8,640 MiB (33%), so the rest is 67%, above the 50% bound.
  At k = 2 the weights are 59% of the process.
  Prediction 2 is refuted at k = 8, the G2 setting, and holds at k = 2.

**What it overturns.**
Nothing; first measurement.

## G2 - The RTX 6000 Ada serves 2 AnySplat users at k = 8 and 1 update/s; MPS does not raise that, and the GPU's compute, not its memory, is the limit

**Question.**
How many users, each its own process with its own AnySplat, can share the RTX 6000 Ada while every user keeps p95 update latency within 1 s, under time-slicing and under MPS?

**Setup.**
- Same model, weights, env and input as G1; k = 8 frames per update; each user releases one update per second for 60 s after 3 warm-up updates; users' phases are evenly staggered (user r starts r/N s late).
- `latency` = finish time minus release time, so it includes waiting behind the user's own late updates; an overloaded user's queue is unbounded (no frame dropping).
- Arms: `ts`, the driver's default time-slicing, and `mps`, a user-started MPS daemon with no limits; arms interleaved per N; 2 repeats per point.
- Registered before the run: SLO p95 ≤ 1.0 s, no OOM, all 60 updates done; capacity = the largest N where every user meets it; an arm stops after two consecutive N where neither repeat passes.
- `bench/capacity.py` is byte-identical across all runs (`git diff 9e64527 b3f2bb0 -- bench/capacity.py` is empty); N=1 for both arms and N=2 `ts` ran at 9e64527, the rest at b3f2bb0, all with clean trees; no other GPU process during any kept run (`foreign_procs` empty).
- Runs 2026-11-06 11:46-14:06Z.

**Command.**
```
bench/g2.sh
```
It reuses finished runs and redoes contaminated ones; the table is printed from `runs/G2/{ts,mps}/n*/r*/summary.json` and `meta.json`.

**Result** (one row per run; per-user ranges over the N users).

| arm | N | rep | p50 latency (s) | p95 latency (s) | mean service p50 (s) | min updates / 60 | total updates/s | GPU memory max (MiB) | util (%) | SLO |
|---|---|---|---|---|---|---|---|---|---|---|
| ts | 1 | 1 | 0.393 | 0.398 | 0.392 | 60 | 1.00 | 8,680 | 36 | pass |
| ts | 1 | 2 | 0.394 | 0.398 | 0.394 | 60 | 1.00 | 9,190 | 48 | pass |
| mps | 1 | 1 | 0.400 | 0.403 | 0.399 | 60 | 1.00 | 9,219 | 44 | pass |
| mps | 1 | 2 | 0.399 | 0.402 | 0.398 | 60 | 1.00 | 9,219 | 49 | pass |
| ts | 2 | 1 | 0.396-0.400 | 0.411 | 0.397 | 60 | 2.00 | 14,985 | 96 | pass |
| ts | 2 | 2 | 0.403 | 0.409-0.411 | 0.402 | 60 | 2.00 | 12,605 | 96 | pass |
| mps | 2 | 1 | 0.400-0.402 | 0.407 | 0.400 | 60 | 2.00 | 15,010 | 98 | pass |
| mps | 2 | 2 | 0.397-0.401 | 0.405-0.406 | 0.398 | 60 | 2.00 | 15,500 | 95 | pass |
| ts | 3 | 1 | 5.39-5.48 | 10.58-10.74 | 1.207 | 50 | 2.52 | 22,494 | 98 | fail |
| ts | 3 | 2 | 5.34-5.69 | 10.54-10.74 | 1.208 | 50 | 2.52 | 21,270 | 99 | fail |
| mps | 3 | 1 | 5.64-6.36 | 11.70-12.41 | 1.248 | 49 | 2.47 | 25,991 | 99 | fail |
| mps | 3 | 2 | 5.90-6.40 | 11.63-12.32 | 1.253 | 49 | 2.45 | 25,991 | 98 | fail |
| ts | 4 | 1 | 11.65-12.18 | 23.10-23.58 | 1.614 | 38 | 2.53 | 29,895 | 98 | fail |
| ts | 4 | 2 | 11.58-12.31 | 23.31-23.72 | 1.621 | 37 | 2.52 | 29,935 | 98 | fail |
| mps | 4 | 1 | 12.65-12.89 | 24.71-25.00 | 1.680 | 36 | 2.45 | 32,272 | 98 | fail |
| mps | 4 | 2 | 12.59-12.82 | 24.61-24.73 | 1.678 | 36 | 2.45 | 29,952 | 98 | fail |

- **Capacity: 2 under `ts` and 2 under `mps`, in both repeats.**
  The sweep stopped at N = 4 by the registered rule; N = 6 and above were not run.
- The GPU delivers about 2.5 updates/s however it is shared: `ts` 2.52-2.53, `mps` 2.45-2.47, against 1 / 0.395 s = 2.53 from G1.
  Past N = 2, each user's service time stretches to about N x 0.4 s and the backlog grows every second.
- The p95 values at N ≥ 3 are not stable quantities: with an unbounded queue they grow with the run length (60 s here).
  What is stable is that demand (N updates/s) exceeds about 2.5 updates/s, so latency diverges.
- MPS against time-slicing, the matched control: about 4 ms lower p95 at N = 2 (0.405-0.407 against 0.409-0.411 s) and about 2-3% less throughput at N ≥ 3 (2.45-2.47 against 2.52-2.53 updates/s), with p95 1.0-1.7 s higher.
  n = 2 runs per point, so treat these small gaps as direction only.
- Memory was never the limit: 4 users peaked at 29.9-32.3 GB of 48 GB, with no OOM.

**Null.**
Time-slicing is the matched control for MPS (one factor differs); N = 1 is the reference for slowdown.

**Against the predictions registered in plan `misty-painting-summit` and in G1.**
- Prediction 1, MPS serves at least one more user: **refuted** at k = 8; capacity is 2 in both arms and both repeats.
- Prediction 3, time-slicing capacity ≈ floor(1 s / 0.395 s) = 2: **holds** (2).
- G1's memory bound of 4-5 users is above the compute bound of 2, as predicted, so memory does not decide capacity at this setting.

**Failed attempts, kept for the record.**
- The first sweep (an inline shell loop, 2026-11-06 ~11:46-12:05Z) counted runs that the harness refused for a busy GPU as SLO failures and so stopped at N = 4 with no N ≥ 3 data; `bench/g2.sh` (b3f2bb0) replaced it.
- Another project's job (`digital_health_blood`, on the same GPU) started during `mps` N = 2 repeat 1 twice (11:57Z and 13:27Z); the harness flagged both runs, they are kept in `runs/G2/_contaminated/` and were redone.
  Its p95 under contamination was 2.04 s, which shows how large the effect of an unnoticed co-tenant is.

**What it overturns.**
Plan prediction 1, for k = 8.
It does not test small k, where one user leaves the GPU idle (56% at k = 2 in G1) and MPS has more room; that would be a new entry.

---

## G3 - At k = 2 and 2 updates/s the RTX 6000 Ada serves 5 AnySplat users under time-slicing and 5 under MPS; time-slicing alone already fills most of one user's idle GPU time

**Question.**
At k = 2 frames per update, where one AnySplat user leaves part of the GPU idle (G1), does MPS serve more users than time-slicing?

**Setup.**
- Lane: exploratory, like G1 and G2; plan `misty-painting-summit`, approved in plan mode on 2026-11-13.
- Runner `experiments/capacity/run_G3_k2-mps.sh` (a4261cd); its header holds the registration and was committed before any run.
- Same model, weights, env and input as G1 and G2; k = 2; each user releases one update every 0.5 s for 60 s (120 updates) after 3 warm-up updates; phases evenly staggered.
- Arms `ts` and `mps` as in G2, interleaved per N, 2 repeats per point; registered grid N in 1 2 3 4 5 6 7 8 10 12.
- Registered: SLO p95 ≤ 1.0 s, no OOM, 120/120 updates; a secondary SLO p95 ≤ 0.5 s is reported only; capacity = the largest N where both repeats pass; an arm stops after two consecutive N where neither repeat passes.
- Step 0, registered as a gate: 4 users back to back, 40 updates each, per arm; throughput = 160 / (last end - first start); a `ts` throughput ≥ 14 updates/s would have stopped the run.
- Code: step 0 `ts` ran at a4261cd (2026-11-13 23:56-23:59Z); every other kept run at 75884fd (2026-11-14 00:16-01:38Z), all with clean trees (`meta.json`).
  75884fd changes only where the MPS daemon keeps its sockets (see Failed attempts); the `ts` path is unchanged, so the header's "capacity.py unchanged since G2" holds for `ts` and not for `mps`.
- No kept run saw another GPU process (`foreign_procs` empty in all 30), so none was redone; no OOM and no crash in any run.

**Command.**
```
bash experiments/capacity/run_G3_k2-mps.sh           # resumable
bash experiments/capacity/run_G3_k2-mps.sh metrics   # re-derives outputs/capacity/G3/metrics.json
```
Every number below is in `outputs/capacity/G3/metrics.json` (`step0_updates_per_s`, `capacity`, `points.<arm>.<N>.<rep>`).

**Step 0.**
`ts` 10.06 updates/s and `mps` 10.92 updates/s, below the 14 updates/s gate, so the sweep ran at 0.5 s as registered.

**Result** (one row per run; maxima and ranges over the N users).

| arm | N | rep | p95 latency, max over users (s) | mean service p50 (s) | min updates / 120 | total updates/s | per-user VRAM min-max (MiB) | GPU memory max (MiB) | SLO 1 s | SLO 0.5 s |
|---|---|---|---|---|---|---|---|---|---|---|
| ts | 1 | 1 | 0.128 | 0.126 | 120 | 2.01 | 3,954-3,954 | 3,996 | pass | pass |
| ts | 1 | 2 | 0.134 | 0.129 | 120 | 2.01 | 3,954-3,954 | 3,994 | pass | pass |
| mps | 1 | 1 | 0.135 | 0.128 | 120 | 2.01 | 4,726-4,726 | 4,023 | pass | pass |
| mps | 1 | 2 | 0.133 | 0.130 | 120 | 2.01 | 4,726-4,726 | 4,023 | pass | pass |
| ts | 2 | 1 | 0.136 | 0.126 | 120 | 4.01 | 3,954-4,804 | 8,831 | pass | pass |
| ts | 2 | 2 | 0.142 | 0.130 | 120 | 4.01 | 3,954-3,954 | 7,953 | pass | pass |
| mps | 2 | 1 | 0.128 | 0.126 | 120 | 4.01 | 4,528-4,804 | 7,978 | pass | pass |
| mps | 2 | 2 | 0.131 | 0.127 | 120 | 4.01 | 4,008-4,804 | 9,026 | pass | pass |
| ts | 3 | 1 | 0.141 | 0.128 | 120 | 6.00 | 3,954-4,400 | 11,912 | pass | pass |
| ts | 3 | 2 | 0.138 | 0.129 | 120 | 6.00 | 3,954-4,726 | 12,684 | pass | pass |
| mps | 3 | 1 | 0.134 | 0.129 | 120 | 6.00 | 3,954-3,954 | 12,115 | pass | pass |
| mps | 3 | 2 | 0.137 | 0.129 | 120 | 6.00 | 3,954-5,002 | 11,933 | pass | pass |
| ts | 4 | 1 | 0.150 | 0.132 | 120 | 8.00 | 3,954-4,804 | 16,721 | pass | pass |
| ts | 4 | 2 | 0.147 | 0.138 | 120 | 8.00 | 3,954-3,954 | 16,643 | pass | pass |
| mps | 4 | 1 | 0.136 | 0.128 | 120 | 8.00 | 3,954-3,954 | 15,888 | pass | pass |
| mps | 4 | 2 | 0.152 | 0.131 | 120 | 8.00 | 3,954-3,958 | 16,660 | pass | pass |
| ts | 5 | 1 | 0.318 | 0.243 | 120 | 9.98 | 3,954-5,002 | 21,375 | pass | pass |
| ts | 5 | 2 | 0.330 | 0.238 | 120 | 9.98 | 3,954-4,726 | 21,453 | pass | pass |
| mps | 5 | 1 | 0.177 | 0.170 | 120 | 9.99 | 3,954-4,726 | 19,974 | pass | pass |
| mps | 5 | 2 | 0.180 | 0.171 | 120 | 9.99 | 3,954-4,726 | 21,386 | pass | pass |
| ts | 6 | 1 | 9.542 | 0.595 | 102 | 10.07 | 4,726-4,832 | 25,412 | fail | fail |
| ts | 6 | 2 | 9.581 | 0.595 | 102 | 10.07 | 4,726-4,804 | 24,640 | fail | fail |
| mps | 6 | 1 | 8.490 | 0.586 | 104 | 10.28 | 4,726-4,726 | 26,113 | fail | fail |
| mps | 6 | 2 | 8.464 | 0.584 | 104 | 10.29 | 4,726-4,726 | 25,915 | fail | fail |
| ts | 7 | 1 | 16.611 | 0.693 | 87 | 10.09 | 4,726-4,804 | 28,799 | fail | fail |
| ts | 7 | 2 | 16.603 | 0.693 | 87 | 10.09 | 4,726-4,726 | 29,293 | fail | fail |
| mps | 7 | 1 | 16.106 | 0.689 | 88 | 10.18 | 4,726-4,804 | 31,612 | fail | fail |
| mps | 7 | 2 | 16.006 | 0.687 | 88 | 10.20 | 4,726-4,804 | 31,794 | fail | fail |

- **Capacity: 5 under `ts` and 5 under `mps`, in both repeats** (the any-repeat capacity is also 5 for both).
  Both arms fail at N = 6 by latency, with no OOM; the stop rule ended the sweep after N = 7, so N = 8, 10 and 12 were not run.
- Saturated throughput is about 10.1 updates/s under both arms: `ts` 10.07-10.09 and `mps` 10.18-10.29 at N = 6-7, against 12-14 demanded.
  MPS gains 1-2% in the sweep and 8.5% in step 0, far short of the 2 updates/s a sixth user needs.
- Up to N = 4 both arms keep p95 at 0.128-0.152 s, close to the N = 1 service time (0.126-0.130 s).
- At N = 5, where demand (10 updates/s) meets the ceiling, MPS cuts p95 from 0.318-0.330 s to 0.177-0.180 s and the mean service p50 from 0.238-0.243 s to 0.170-0.171 s, in both repeats (n = 2).
  This is the only point in G1-G3 where MPS measurably helps a user, and it is a latency gain at a fixed N, not a capacity gain.
- Per-user VRAM clusters at a few values between 3,954 and 5,002 MiB under both arms, so a per-user memory difference at one N is an allocator step, not an arm effect.
  GPU memory at N = 7 was 28,799-31,794 MiB of 49,140 MiB.
- `gpu_util_mean` is not usable here: at N = 1 it reads 0.7% and 67.5% for two otherwise identical `ts` repeats and -1 (no sample) for one `mps` repeat, so it is left out of the table.

**Null.**
`ts` is the matched control for `mps` (one factor differs); N = 1 is the reference for slowdown.

**Against the predictions registered in the runner header.**
- P1, capacity(mps) ≥ capacity(ts) + 1: **refuted**.
  Both are 5 and both fail at 6 by latency, which is the registered refutation case.
- P2, `ts` ceiling 8.2 ± 0.4 updates/s: **refuted** (10.06, above the 9.0 bound).
  8.2 was 1 / 0.122 s, G1's k = 2 service time, which assumed time-slicing cannot overlap users.
  A likely reading is that one user's CPU-side gaps (G1's 44% idle) are filled by other processes' kernels without MPS; that explains the number but is not a tested mechanism.
- P3, `mps` ceiling ≥ 9.5 updates/s: holds as stated (10.92), but its premise does not.
  The threshold was set against a `ts` ceiling of 8.2; `ts` alone reaches 10.06, so MPS's margin is 0.86 updates/s.
- P4, MPS does not lower per-user memory (median within -300..+600 MiB of `ts` at N = 2 and 4): **not refuted** by the registered criterion, which needed `mps` ≥ 300 MiB lower at both N.
  Means of the two repeats' medians: N = 2 `mps` 4,536 against `ts` 4,167 MiB (+370); N = 4 `mps` 3,954 against `ts` 4,360 MiB (-406, outside the band).
  With the discrete levels above, this reads as no arm effect.
- P5, the memory wall lies between N = 8 and 10: **not tested**; the stop rule ended the sweep at N = 7.
- P6, `mps` N = 1 service p50 ≤ 0.128 s: **refuted in one of two repeats** (0.128 and 0.130 s).
  Against the matched `ts` N = 1 (0.126 and 0.129 s), MPS's single-user overhead is about 1%, inside the 5% the prediction was about; the absolute threshold came from G1 (0.122 s x 1.05), and this session's `ts` is itself 3-5% slower than G1.

**Failed attempts, kept for the record.**
- The first chain run (2026-11-13 23:56Z) gave up on step 0 `mps` after 5 attempts, because `nvidia-cuda-mps-control -d` exited 1 each time.
  Bisected on this machine, the daemon starts with a pipe directory of up to 87 characters and exits 1 at 88, that is once `<pipe dir>/control_privileged` reaches 107 bytes, consistent with the 108-byte `sun_path` of a Unix socket.
  G2's `runs/G2/...` paths fit; G3's `outputs/capacity/G3/step0/mps/mps/pipe` (96 characters) does not.
  75884fd moves the pipe directory to `/tmp/mps-*`, removed after the run, and keeps the MPS log in the run dir; a dry run under MPS from a 124-byte socket path then passed.
  The 5 attempts are in `outputs/capacity/G3/_aborted/`.

**Cost.**
30 kept runs (2 step 0, 28 sweep) and 5 aborted daemon starts; sweep wall clock 82 min plus about 4 min per step-0 arm, on the local GPU only.

**What it overturns.**
- Plan P1 now at k = 2 as well as at k = 8 (G2): in neither setting does MPS serve another user.
- Plan P2, the reasoning that chose k = 2 for G3: once 4 or more users share the GPU, time-slicing alone fills most of one user's idle time.
- Scope: evenly staggered phases, which favour time-slicing; a 0.5 s period; one RTX 6000 Ada.

---

## G4 - The released StreamSplat reconstructs DAVIS `bear` keyframes at 27.51 dB by my registered metric, below its 30 dB gate, so G5-G7 were not run

**Question.**
Does the released StreamSplat reproduce on the kind of data it was trained for, before G5-G7 time it?
The first run of a borrowed method is a reproduction attempt.

**Setup.**
- Lane: reproduction attempt that gates the exploratory G5-G7; plan `misty-painting-summit`, approved in plan mode on 2026-11-13; registration in the runner header, committed before the run.
- Method: StreamSplat, ICLR 2026, arXiv 2506.08862.
  Claims borrowed: feed-forward dynamic 3D Gaussians from an uncalibrated video stream at 0.049 s per frame (Section 4.2); Table 1 reports 37.83 dB keyframe PSNR on DAVIS.
- Code DSL-Lab/StreamSplat at 5d686e9 in `third_party/StreamSplat` (untracked: the repository has no LICENSE); weight hashes in `third_party/StreamSplat/checkpoints/SHA256SUMS`; image `streamsplat:5d686e9` (`docker/streamsplat/Dockerfile`, id sha256:1d92e87c0ede...).
- Data: DAVIS 2017 trainval 480p, sequence `bear`, 82 frames.
  `bear` is in the 2017 train split, and the paper trains on train and evaluates on val, so the model may have seen this sequence.
- Depth: Depth Anything V2 ViT-L as the authors' `preprocess_depth_davis.py` makes it; 82 depth maps for 82 frames, checked before inference because `splat_inference.py` silently uses zero depth for a missing map.
- Inference: the authors' `splat_inference.py` with every default (frame gap 3, batch 8, torch.compile on), so 28 keyframes form 27 pairs, compile drops the last partial batch, and 24 pairs give 25 keyframes and 73 rendered frames.
- Registered metric: mean PSNR of each rendered keyframe (render frame 3j) against input keyframe j, both read from the two mp4 files `splat_inference.py` writes (libx264, imageio quality 8), at 512x288; pass if ≥ 30 dB, otherwise stop and do not run G5-G7.
- Run 2026-11-14 01:38-01:41Z from the worktree at 88caf08, clean tree.

**Command.**
```
bash experiments/streamsplat-repro/run_G4_davis-bear.sh           # resumable
bash experiments/streamsplat-repro/run_G4_davis-bear.sh metrics   # re-derives outputs/streamsplat-repro/G4/metrics.json
bash experiments/streamsplat-repro/run_G4_davis-bear.sh checks    # the bug checks below
```

**Result.**
- Mean keyframe PSNR **27.51 dB** over 25 keyframes (min 26.59, max 28.18); one sequence, one run.
- **Below the registered 30 dB gate, so G5-G7 were not run**, as registered.
- The per-keyframe values move smoothly, from 26.97 dB at keyframe 0 up to 28.18 at keyframe 16 and down to 26.59 at keyframe 24; no keyframe collapses.

**Bug checks, added after the gate failed** (`checks` above, 81a1c5d).
- Alignment: render offset 0 gives 27.51 dB, against 21.84 at -1 and 21.68 at +1, so keyframe j is render frame 3j as the metric assumes.
- Input-side codec loss: the input video against the JPEG keyframes, resized as `splat_inference.py` resizes them, is 40.99 dB, so encoding the input costs little.
  The render side's codec loss is not measured, because the renders are not saved uncompressed.
- Neither check finds a bug in my metric.

**Where my metric differs from the paper's** (found after the run, by reading the paper and code).
- The paper evaluates "at a resolution of 256×256" (Section 4.1), and the authors' metric (`compute_losses` in `model/splat_model.py`) bilinearly resizes both 288x512 frames to 256x256 before PSNR; mine is at 512x288.
- The authors compute PSNR on tensors; mine reads two mp4 files.
- Table 1's DAVIS numbers are on the val split; `bear` is in train.
- The registered margin from 37.83 to 30 dB allowed only for video re-encoding and missed the resolution difference.
  That is a design error in my registration, not a finding about StreamSplat.
- So the result is that StreamSplat did not reach the gate by my registered metric; whether it reproduces by the authors' protocol is untested and would be a new entry, registered before its number is computed.

**Null.**
The paper's 37.83 dB belongs to its own protocol and is not a null for this metric; the registered gate was the criterion.

**Cost.**
One run, about 3 min of GPU (82 depth maps, then inference with compile), on the local GPU only.

**What it overturns.**
The registered expectation that the released StreamSplat clears 30 dB by this metric.
Under the plan, it blocks G5-G7 until a new registration decides otherwise.

---

## G8 - By the authors' own metric the released StreamSplat reproduces its paper on DAVIS 2017 val: 37.76 dB keyframe PSNR against 37.83, 23.76 dB on the middle frames against 23.66

**Question.**
By the authors' own metric, does the released StreamSplat come near its paper's Table 1 on DAVIS 2017 val?
It replaces G4's gate for G5-G7: G4 used a metric unlike the paper's, so G4 stays failed as registered and this entry decides G5-G7 afresh.

**Setup.**
- Lane: reproduction attempt that gates the exploratory G5-G7; plan `misty-painting-summit`, revision approved in plan mode on 2026-11-14; registration in the runner header, committed before the run (7f7ea74).
- Code, weights and image as G4.
- Model: the authors' training `SplatModel` (`model/splat_model.py`) with the inference options (`configs/options_inference.py`, whose heads match the checkpoint), 6 output frames, compile off, batch 1.
  The `strict=False` load is checked on the CPU first (`keycheck`): no unexpected key, and the missing keys are only in `condition_encoder` and `lpips_loss`, which the checkpoint never holds.
- Data: DAVIS 2017 trainval 480p, the 30 val sequences (1,999 frames), and `bear` (train, 82 frames) as a control.
- Windows: every run of 6 consecutive frames i..i+5, sampled and loaded as `datasets/provider_davis.py` does when not shuffled (6 output frames give interval 1); 1,849 val windows and 77 `bear` windows.
- Depth: `davis_bear.py depth`, as in G4; depth maps equal frames for all 31 sequences, checked before evaluation.
- Metric: `SplatModel.forward`'s own `metrics['psnr_given']` (the two keyframes of a window) and `metrics['psnr_novel']` (its middle 4), both computed by the authors' `compute_losses` at 256x256 bilinear; the registered number is the mean over windows per split.
- Known differences from the authors: 480p JPEGs instead of Full-Resolution (both are resized to 288x512); no `Annotations_unsupervised` (masks enter only the losses, not PSNR); compile off; the paper does not say which windows Table 1 uses.
- Registered: gate val `psnr_given` ≥ 35.0 dB; R1 val `psnr_given` in 36-38 dB; R2 val `psnr_novel` in 22-25 dB (reported, not a gate); R3 `bear` ≥ 33 dB by this protocol, refuted below 31.
- Run 2026-11-14 06:42-07:03Z at 7f7ea74, clean tree; deterministic inference, so one run.
- G5-G7 keep the numbers their runners registered on 2026-11-13, so their entries come after this one.

**Command.**
```
bash experiments/streamsplat-repro/run_G8_davis-val-authors-metric.sh            # resumable
bash experiments/streamsplat-repro/run_G8_davis-val-authors-metric.sh keycheck   # the CPU load check
bash experiments/streamsplat-repro/run_G8_davis-val-authors-metric.sh metrics    # re-derives outputs/streamsplat-repro/G8/metrics.json
```
Per-window values are in `outputs/streamsplat-repro/G8/windows.jsonl`, per-sequence mean, min and max in `metrics.json`.

**Result.**

| split | sequences | windows | `psnr_given` (dB) | `psnr_novel` (dB) | paper Table 1 (dB) |
|---|---|---|---|---|---|
| val | 30 | 1,849 | **37.76** | **23.76** | 37.83 / 23.66 |
| `bear` (train) | 1 | 77 | 35.94 | 32.30 | - |

- **The gate passes (37.76 ≥ 35.0), so G5-G7 run with their registrations unchanged.**
- Across val sequences the per-sequence mean `psnr_given` runs from 33.96 (`cows`) to 42.40 dB (`dogs-jump`), and single windows from 33.78 to 42.82 dB.
  `psnr_novel` per sequence runs from 17.09 (`drift-straight`) to 34.61 dB (`drift-chicane`).
- The mean over windows weights long sequences more; the mean of the 30 per-sequence means is 37.98 dB (`psnr_given`) and 23.62 dB (`psnr_novel`), so the weighting moves neither number by more than 0.22 dB.

**Null.**
The paper's Table 1 numbers are the reference for its own protocol, which this entry imitates; they are not a null for my capacity data.

**Against the registered predictions.**
- Gate: **passes**.
- R1, val `psnr_given` in 36-38 dB: **holds** (37.76).
- R2, val `psnr_novel` in 22-25 dB: **holds** (23.76).
- R3, `bear` ≥ 33 dB by this protocol: **holds** (35.94).
  The same sequence gives 27.51 dB in G4, so most of G4's gap to the paper is G4's protocol, not the model.
  G4 and G8 differ in more than the metric, though (resolution, codec, keyframe spacing 3 against 5, the inference against the training model class, sequence-wide against per-frame depth normalisation), so this does not say which of those carries the 8.4 dB.
- `bear`'s middle frames (32.30 dB) are far above val's (23.76); `bear` is a training sequence with slow motion, and this entry does not separate those two.

**Cost.**
One run, 21 min wall clock (depth for 2,081 frames about 6 min, then 1,926 windows about 14.5 min), on the local GPU only; coding and the CPU key check took about 1 hour.

**What it overturns.**
Nothing measured: G4's failed gate stands as registered, and the claim it made (30 dB by its own metric) is still refuted.
It removes G4's block on G5-G7, as the revised plan registered.

---

## G5 - One StreamSplat user costs 0.19 s of GPU per keyframe and 4.0 GiB on the RTX 6000 Ada, twice the predicted time, and a single back-to-back user already runs the GPU at 5.2 updates/s

**Question.**
What does one StreamSplat user cost on the RTX 6000 Ada, with torch.compile on and off?
The StreamSplat analogue of G1.

**Setup.**
- Lane: exploratory; plan `misty-painting-summit`, approved 2026-11-13; registration in the runner header (e760d10), run after G8 cleared the gate.
- `bench/capacity.py --model streamsplat`: one user in its own container (`streamsplat:5d686e9`), back to back (`--period 0`), 3 warm-up updates, then 20 measured updates, once with compile on (the authors' default) and once off.
- One update = one new keyframe of `examples/video/kitti360.mp4` (the clip G1-G3 use) at the checkpoint's 512x288: Depth Anything V2 ViT-L depth for it, then Gaussians for the (previous, new) keyframe pair; service time is upload plus GPU work, `service_depth` the depth part; no rendering, as in G1.
- KITTI-360 is out of distribution for this model; the cost depends only on the input shape, and quality is not measured here.
- Run 2026-11-14 07:06-07:08Z at 8090b64, clean tree, `foreign_procs` empty.

**Command.**
```
bash experiments/capacity/run_G5_streamsplat-cost.sh           # resumable
bash experiments/capacity/run_G5_streamsplat-cost.sh metrics   # re-derives outputs/capacity/G5/metrics.json
```

**Result** (one run per arm, 20 updates each).

| arm | service p50 / p95 (s) | depth p50 (s) | depth share | updates/s back to back | weights (B) | peak allocated (MiB) | process VRAM, nvidia-smi (MiB) | Gaussians |
|---|---|---|---|---|---|---|---|---|
| compile | 0.190 / 0.199 | 0.049 | 26% | 5.20 | 2,423,496,008 | 2,870 | 4,094 | 73,728 |
| no compile | 0.198 / 0.204 | 0.049 | 25% | 5.02 | 2,423,496,008 | 2,834 | 3,846 | 73,728 |

- The Gaussian part is about 0.14-0.15 s and depth about 0.05 s; compile saves 4% of service time and costs 248 MiB.
- `metrics.json` also lists a "capacity" of 0 for both arms: with `--period 0` every update queues behind the previous one, so that SLO field means nothing here and is not a result.
- Bug check, a one-off probe: `forward_gaussians` alone, one pair at batch 1 with inputs already on the GPU, compile off, takes p50 0.152 s (min 0.149, max 0.163, n = 20; `probes/streamsplat_forward_timing.py`, command in its docstring).
  That matches the harness's Gaussian part, so the harness adds no measurable overhead and 0.19 s is the model's cost on this GPU.

**Null.**
Nothing to subtract; this is the first StreamSplat cost measurement here. G1's k = 8 AnySplat user (0.395 s, 8,640 MiB) is the bound the "lighter" claim is checked against.

**Against the predictions registered in the runner header.**
- Service p50 0.09 s (range 0.06-0.15): **refuted** (0.190 and 0.198 s).
  The paper's 0.049 s per frame was measured on an unnamed GPU and excludes depth; whether it is per pair at batch 1 or amortised over a batch is not tested here.
- Depth 30-40% of service: **refuted, narrowly** (26% and 25%).
- Weights 2.39 GB: **holds** (2.42 GB).
- Process VRAM about 4,200 MiB (3,500-5,000): **holds** (4,094 and 3,846 MiB).
- "Lighter than AnySplat at k = 8", refuted if service p50 > 0.3 s or VRAM > 8,000 MiB: **holds** (0.19 s against 0.395 s, 4,094 against 8,640 MiB).

**Cost.**
2 runs, 3 min wall clock, local GPU only; the probe took about 1 min.

**What it overturns.**
Nothing measured before; it doubles the per-update cost that G6 and G7's predictions assumed (0.09 s).

---

## G6 - At one keyframe per user per second the RTX 6000 Ada serves 4 StreamSplat users under time-slicing and 4 under MPS; compute, not memory, is the limit

**Question.**
How many StreamSplat users, one container each, does the RTX 6000 Ada serve at one keyframe per user per second, under time-slicing and under MPS?
The StreamSplat analogue of G2.

**Setup.**
- Lane: exploratory; registration in the runner header (e760d10), run after G8 cleared the gate.
- As G5 with compile on; each user releases one update per second for 60 s after 3 warm-ups; phases evenly staggered; arms `ts` and `mps` interleaved per N, 2 repeats; registered grid N in 1 2 4 6 8 10 12 14.
- MPS: one user-started daemon, shared by the containers through the bind-mounted pipe directory, `--ipc=host` and the same UID; each container runs with `--pid=host`, so the host's nvidia-smi sees every user's own PID.
- Registered: SLO p95 ≤ 1.0 s, no OOM, 60/60 updates; capacity and stop rule as G2.
- Run 2026-11-14 07:08-08:14Z at 8090b64, clean tree; `foreign_procs` empty in all 20 runs, none redone; no OOM, no crash.

**Command.**
```
bash experiments/capacity/run_G6_streamsplat-1hz.sh           # resumable
bash experiments/capacity/run_G6_streamsplat-1hz.sh metrics   # re-derives outputs/capacity/G6/metrics.json
```

**Result** (one row per run; maxima and ranges over the N users).

| arm | N | rep | p95 latency, max over users (s) | mean service p50 (s) | mean depth p50 (s) | min updates / 60 | total updates/s | per-user VRAM min-max (MiB) | GPU memory max (MiB) | SLO |
|---|---|---|---|---|---|---|---|---|---|---|
| ts | 1 | 1 | 0.193 | 0.180 | 0.041 | 60 | 1.01 | 4,094-4,094 | 4,134 | pass |
| ts | 1 | 2 | 0.193 | 0.182 | 0.041 | 60 | 1.01 | 4,094-4,094 | 4,134 | pass |
| mps | 1 | 1 | 0.191 | 0.179 | 0.041 | 60 | 1.01 | 4,094-4,094 | 4,163 | pass |
| mps | 1 | 2 | 0.189 | 0.181 | 0.041 | 60 | 1.01 | 4,094-4,094 | 4,163 | pass |
| ts | 2 | 1 | 0.193 | 0.182 | 0.041 | 60 | 2.01 | 4,094-4,094 | 8,233 | pass |
| ts | 2 | 2 | 0.193 | 0.182 | 0.041 | 60 | 2.01 | 4,094-4,094 | 8,233 | pass |
| mps | 2 | 1 | 0.195 | 0.182 | 0.041 | 60 | 2.01 | 4,094-4,094 | 8,258 | pass |
| mps | 2 | 2 | 0.194 | 0.183 | 0.041 | 60 | 2.01 | 4,094-4,094 | 8,258 | pass |
| ts | 4 | 1 | 0.198 | 0.184 | 0.042 | 60 | 4.00 | 4,094-4,094 | 16,432 | pass |
| ts | 4 | 2 | 0.196 | 0.184 | 0.042 | 60 | 4.00 | 4,094-4,094 | 16,432 | pass |
| mps | 4 | 1 | 0.197 | 0.182 | 0.042 | 60 | 4.00 | 4,094-4,094 | 16,448 | pass |
| mps | 4 | 2 | 0.196 | 0.182 | 0.042 | 60 | 4.00 | 4,094-4,094 | 16,448 | pass |
| ts | 6 | 1 | 13.048 | 1.271 | 0.311 | 48 | 4.73 | 4,094-4,094 | 24,630 | fail |
| ts | 6 | 2 | 12.951 | 1.269 | 0.317 | 48 | 4.73 | 4,094-4,094 | 24,630 | fail |
| mps | 6 | 1 | 13.928 | 1.296 | 0.491 | 47 | 4.65 | 4,094-4,094 | 24,637 | fail |
| mps | 6 | 2 | 13.992 | 1.293 | 0.499 | 47 | 4.65 | 4,094-4,094 | 24,637 | fail |
| ts | 8 | 1 | 25.173 | 1.699 | 0.425 | 36 | 4.72 | 4,094-4,094 | 32,831 | fail |
| ts | 8 | 2 | 25.280 | 1.699 | 0.427 | 36 | 4.71 | 4,094-4,094 | 32,831 | fail |
| mps | 8 | 1 | 25.868 | 1.732 | 0.708 | 35 | 4.62 | 4,094-4,094 | 32,828 | fail |
| mps | 8 | 2 | 25.997 | 1.733 | 0.678 | 35 | 4.63 | 4,094-4,094 | 32,828 | fail |

- **Capacity: 4 under `ts` and 4 under `mps`, in both repeats.**
  Both fail at N = 6 by latency with no OOM; the stop rule ended the sweep after N = 8, so 10, 12 and 14 were not run.
  N = 5 is not in the grid, so the edge lies between 4 and 6; the saturated throughput below makes 5 users at 1 update/s unlikely to pass, but that is an inference, not a run.
- Saturated throughput: `ts` 4.71-4.73 and `mps` 4.62-4.65 updates/s at N = 6-8, below the 5.20 one back-to-back user reaches (G5), so sharing costs 9% (`ts`) to 11% (`mps`) of the GPU's throughput.
  MPS is 1.7-1.9% below time-slicing here (n = 2).
- Below the edge, p95 stays at 0.189-0.198 s for N = 1-4 under both arms, close to the service time.
- Every user's VRAM is 4,094 MiB under both arms, and 8 users peak at 32,831 MiB of 49,140 MiB, so the memory bound is about 12 users, three times the compute bound.

**Null.**
`ts` is the matched control for `mps`; N = 1 is the reference for slowdown.

**Against the prediction registered in the runner header.**
- ts 9 and mps 10-11 users, with the limit moving from compute (G2) to memory: **refuted** by the registered criterion (either capacity ≤ 5): both are 4, and the limit is compute.
  The prediction used 0.09 s per update; G5's 0.19 s alone puts the compute bound near 5.

**Cost.**
20 runs, 66 min wall clock, local GPU only.

**What it overturns.**
The registered expectation that StreamSplat moves the capacity limit from compute to memory; on this GPU it stays compute.

---

## G7 - At three keyframes per user per second the RTX 6000 Ada serves 1 StreamSplat user under time-slicing and 1 under MPS

**Question.**
At three keyframes per user per second, close to the paper's keyframe rate, does MPS serve more StreamSplat users than time-slicing?

**Setup.**
- Lane: exploratory; registration in the runner header (e760d10), run after G8 cleared the gate.
- As G6, but a period of 1/3 s (passed as 0.3333333333333333, so the expected and released counts are both 180) and the registered grid N in 1 2 3 4 6.
- Registered: SLO p95 ≤ 1/3 s, no OOM, 180/180 updates; capacity and stop rule as G6.
- Run 2026-11-14 08:14-08:50Z at 8090b64, clean tree; `foreign_procs` empty in all 12 runs, none redone; no OOM, no crash.

**Command.**
```
bash experiments/capacity/run_G7_streamsplat-3hz.sh           # resumable
bash experiments/capacity/run_G7_streamsplat-3hz.sh metrics   # re-derives outputs/capacity/G7/metrics.json
```

**Result** (one row per run; maxima and ranges over the N users).

| arm | N | rep | p95 latency, max over users (s) | mean service p50 (s) | mean depth p50 (s) | min updates / 180 | total updates/s | per-user VRAM min-max (MiB) | GPU memory max (MiB) | SLO |
|---|---|---|---|---|---|---|---|---|---|---|
| ts | 1 | 1 | 0.194 | 0.184 | 0.041 | 180 | 3.01 | 4,094-4,094 | 4,134 | pass |
| ts | 1 | 2 | 0.194 | 0.182 | 0.041 | 180 | 3.01 | 4,094-4,094 | 4,134 | pass |
| mps | 1 | 1 | 0.191 | 0.181 | 0.041 | 180 | 3.01 | 4,094-4,094 | 4,163 | pass |
| mps | 1 | 2 | 0.195 | 0.182 | 0.041 | 180 | 3.01 | 4,094-4,094 | 4,163 | pass |
| ts | 2 | 1 | 11.448 | 0.415 | 0.098 | 146 | 4.83 | 4,094-4,094 | 8,233 | fail |
| ts | 2 | 2 | 11.650 | 0.416 | 0.110 | 145 | 4.81 | 4,094-4,094 | 8,233 | fail |
| mps | 2 | 1 | 10.312 | 0.405 | 0.128 | 149 | 4.94 | 4,094-4,094 | 8,258 | fail |
| mps | 2 | 2 | 10.241 | 0.406 | 0.128 | 149 | 4.95 | 4,094-4,094 | 8,258 | fail |
| ts | 3 | 1 | 27.553 | 0.630 | 0.167 | 96 | 4.77 | 4,094-4,094 | 12,332 | fail |
| ts | 3 | 2 | 27.596 | 0.630 | 0.165 | 96 | 4.78 | 4,094-4,094 | 12,332 | fail |
| mps | 3 | 1 | 27.316 | 0.624 | 0.216 | 97 | 4.81 | 4,094-4,094 | 12,353 | fail |
| mps | 3 | 2 | 27.212 | 0.623 | 0.203 | 97 | 4.83 | 4,094-4,094 | 12,353 | fail |

- **Capacity: 1 under `ts` and 1 under `mps`, in both repeats.**
  Both fail at N = 2 by latency with no OOM; the stop rule ended the sweep after N = 3, so 4 and 6 were not run.
- One user at 3 updates/s needs 3 x 0.18 = 0.55 of the GPU, so two need 6 updates/s against a saturated 4.77-4.95; the queue grows and p95 reaches 10-12 s within the 60 s run.
- MPS delivers 2-3% more throughput than time-slicing at N = 2 (4.94-4.95 against 4.81-4.83 updates/s) and 0.6-1.3% more at N = 3, the opposite sign to G6 (n = 2 per point); either way the difference is a few percent.

**Null.**
`ts` is the matched control for `mps`; N = 1 is the reference for slowdown.

**Against the prediction registered in the runner header.**
- ts 3 and mps 3-4 users: **refuted** by the registered criterion (mps equals ts in both repeats); both are 1.
  As in G6, the prediction used 0.09 s per update; at 0.19 s the 27% per-user GPU share it assumed is 55%, so the low-utilisation regime it meant to test does not exist at this rate.

**Cost.**
12 runs, 36 min wall clock, local GPU only.

**What it overturns.**
Plan prediction 1 (MPS serves at least one more user) is refuted again, now for StreamSplat at 3 updates/s; G2, G3, G6 and G7 all find equal capacity under the two arms.

---

## G9 - Batching StreamSplat updates across users in one server does not raise throughput: batch 8 gives 4.52 updates/s against 4.92 at batch 1, so the registered gate stopped G9 before its sweep

**Question.**
Does one StreamSplat server that runs the pending updates of several users as one batch serve more users at one keyframe per user per second than the same server run one update at a time?
Application-level multiplexing, against the GPU-level sharing of G6 and G7.

**Setup.**
- Lane: exploratory; plan `misty-painting-summit`, approved 2026-11-15 (design drafted by a Fable 5.1 Plan agent); registration in the runner header (ec728bd), committed before any batch > 1 timing.
- `bench/capacity.py sweep --model streamsplat --batch B` (ffb40ee): one container, one copy of the weights, N users in one process.
  Each step takes the pending updates (at most one per user), oldest release first, up to B, and runs them as one batch: depth for the B new keyframes in one call, then `forward_gaussians` on B (previous, new) pairs, every depth min-max per sample.
  Service time is the whole batch's time; every user in it gets the same service and its own latency.
- Correctness, before any timing (`probes/streamsplat_batch_equivalence.py`, command in its docstring, 2026-11-16): 4 users at different places in the clip, served as one batch and one at a time; the second update's Gaussians agree at full FP32 (mean absolute difference xyz 1.2e-6, rgb 4.7e-6, against 2.3e-2 and 0.37 for a mismatched user).
- Step 0, the registered gate: back to back (`--period 0`, 20 steps after warm-up), N = B = b for b in 1 2 4 8, one run each, compile off; throughput = updates / (last end - first start).
- Run 2026-11-16 20:03-20:08Z at 7de58bf, clean tree, load average 0.52 at the start; `foreign_procs` empty in all 4 runs; no OOM, no crash; every step was a full batch (batch p50 = max = b).
- Deviations from the plan file, all fixed in the runner header or the probe before the timed runs:
  - The probe's criterion changed twice, both with the user's approval on 2026-11-15/16: from max absolute difference ≤ 1e-2 to a mean 100x below a mismatched user's with < 1% of values off by > 1e-3 (a few TF32 outliers beat the first), then to full FP32 (under TF32 3.1% of rgb values sit > 1e-3 apart from rounding alone).
  - The runner checks OOM at b = 8 before the 1.2x test, the reverse of the plan's order; nothing ran out of memory, so the order did not matter.
  - Warm-up is each user's first keyframe pair, then 3 rounds of every batch size the run can form, so no batch size is first seen while timed.
- Two earlier b = 1 runs were set aside, both reported here:
  - 16:30Z: `foreign_procs` caught another project's process on the GPU (digital_health_blood M21), and the harness redid the run, as it does for every such run.
  - 16:47Z: 4.32 updates/s (service p50 0.228 s, GPU utilisation 42%) with `foreign_procs` empty; that project's next stage had started 12 s earlier at 100% of a CPU core.
    I set this run aside **after seeing its number**, on that overlap.
    Kept, it would have failed gate (1) (4.32 is 14% below 5.02); the runner then exits 3 for a harness bug, and the quiet rerun below is the check that would have followed.
    That CPU contention caused the slowdown is not tested.
  - The run above started only after that project's chain had exited and the GPU had been empty for 10 min.

**Command.**
```
bash experiments/capacity/run_G9_streamsplat-batched.sh           # resumable; stops at the step-0 gate (exit 2)
bash experiments/capacity/run_G9_streamsplat-batched.sh metrics   # re-derives outputs/capacity/G9/metrics.json
```

**Result** (step 0, one run per batch size).

| b (users = batch) | updates/s | x b = 1 | service per batch p50 (s) | depth per batch p50 (s) | Gaussian part per batch (s) | GPU utilisation mean (%) | GPU memory max (MiB) |
|---|---|---|---|---|---|---|---|
| 1 | 4.92 | 1.00 | 0.202 | 0.049 | 0.153 | 72 | 3,890 |
| 2 | 4.83 | 0.98 | 0.411 | 0.093 | 0.318 | 78 | 5,090 |
| 4 | 4.70 | 0.96 | 0.846 | 0.192 | 0.654 | 93 | 7,162 |
| 8 | 4.52 | 0.92 | 1.767 | 0.394 | 1.373 | 96 | 11,220 |

- Gate (1) passes: b = 1 gives 4.92 updates/s, 2.0% below G5's 5.02, so the server adds no overhead that matters.
- Gate (2) passes: no OOM at b = 8.
- **Gate (3) fails: b = 8 gives 0.92x the b = 1 throughput, against the 1.2x required.** As registered, G9 stopped here; the serial-vs-batched sweep was not run, and the capacities of 0 in `metrics.json` are empty fields, not results.
- A batch of b takes b times as long as one update, or longer: depth 8.0x and the Gaussian part 9.0x at b = 8, so throughput falls slightly as b grows.
- GPU utilisation rises from 72% to 96% while throughput falls; the 28% of sample time with no kernel running at b = 1 was not spare capacity that batching could use.
- Bug check, a one-off probe: `forward_gaussians` alone, random inputs already on the GPU, compile off, takes p50 0.155, 0.324, 0.676 and 1.403 s at batch 1, 2, 4 and 8 (n = 20 each; `probes/streamsplat_forward_timing.py 1 2 4 8`, command in its docstring, 2026-11-16 20:09Z).
  That is 9.1x at batch 8, matching the server's Gaussian part (1.373 s), so the scaling is the model's own on this GPU, not the server's.
  Why the per-sample cost rises with batch is not tested.
- Memory grows by about 1,000-1,200 MiB per sample in the batch (3,890 MiB at b = 1, 11,220 MiB at b = 8).

**Null.**
b = 1 in the same server is the matched control for every b > 1 (only the batch size differs); G5's 5.02 updates/s is the reference that gate (1) checks the server against.

**Against the predictions registered in the runner header.**
- P1, b = 8 at 2.5x b = 1 (10-17 updates/s), rising with b; refuted if < 2.0x: **refuted** (0.92x, 4.52 updates/s, falling with b).
  Its reasoning, that G5's 64-73% utilisation at batch 1 left compute idle, does not hold: utilisation reached 96% and throughput did not rise.
- P2-P7: **not tested**; the gate stopped G9 before the sweep.
- P8, server memory 6,000-10,000 MiB at every N of the sweep: **not tested** as registered (no sweep).
  Its assumed 520 MiB of activations per sample is about half of what step 0 shows, and b = 8 alone reaches 11,220 MiB, above that range.

**Cost.**
4 runs, 5 min wall clock for step 0, plus the 2 set-aside b = 1 runs (16:29-16:47Z, about 18 min including waits), a 2 min dry run (2026-11-15), the correctness probe (about 2 min per attempt, 3 attempts) and the 2 min timing probe; local GPU only.
Waiting for other projects to leave the GPU took longer than the measurements (2026-11-15 13:01-13:29Z, 2026-11-16 10:42-16:29Z and 17:01-20:02Z).

**What it overturns.**
The plan's premise that cross-user batching could raise StreamSplat throughput on this GPU: at 288x512 on the RTX 6000 Ada the model gains nothing from batches of 2-8.
With G6 and G7, neither GPU-level sharing (time-slicing, MPS) nor application-level batching raises how many StreamSplat users this GPU serves; all are bounded near 5 updates/s.
That one server holding one copy of the weights for N users would save memory is not tested here; memory was not the limit in G6.

---

## G10 - A StreamSplat update spends 21% of its model time re-encoding the previous keyframe, and bf16 runs the model 2.4x faster; stage batching and a second CUDA stream gain nothing

**Question.**
Where does one StreamSplat update spend its GPU time on the RTX 6000 Ada, and which of the planned components is worth building: C1 a per-user cache of the previous keyframe's one-frame work (the paper's Algorithm 2), C2 bf16 autocast, C3 no host syncs, C4 CUDA graphs, C5 stage-level batching across users, C6 two CUDA streams with priority?
Step 0 of the plan that follows G9's negative result.

**Setup.**
- Lane: exploratory; plan `misty-painting-summit`, approved 2026-11-18 (drafted by two Fable 5.1 Plan agents, one for model efficiency and one for a parallel staged server); registration in the runner header (0bdbd3c).
- The code reading behind the stages is in `docs/reading_notes.md`, "StreamSplat released implementation" (15ebbfd).
- `bench/streamsplat_stages.py` splits `SplatPredictor.forward` into a one-frame stage (static encoder, DINO condition, static upsampler, static head, `encoder_proj`) and a pair stage (decoder, dynamic upsampler, dynamic head) by calling the predictor's submodules in forward's order; `split_forward` recombines them with forward's tensor shapes.
- `bench/streamsplat_profile.py`, one container, compile off, pairs from the clip as the batching server builds them (user b: frames 7b and 7b + 1):
  - stages: `forward_gaussians` end to end; `split_forward` per stage (CUDA events); the one-frame stage on the B new frames alone (what a cache would still compute); the pair stage alone; the depth stage (Depth Anything V2 plus min-max, never under autocast); activation peaks; TF32 and bf16 autocast at batch 1, 2, 4, 8; FP32 "highest" at batch 1.
  - profile: `torch.profiler` over one forward; busy share = kernel time over the unprofiled wall time.
  - ceiling: matmul and `scaled_dot_product_attention` with each backend forced.
  - overlap: the depth stage and the pair stage at batch 1 from two threads on two streams, work sized so both take about 1.7 s alone, with and without high priority for the depth stream.
  - 3 warm-ups, then 20 timed calls per point (50 for matmuls), each synchronised.
- Run 2026-11-18 16:40-16:47Z at 0bdbd3c, clean tree; the GPU sampler saw only the profiler's own process in all 722 samples; one attempt, nothing redone.
- A smoke run (2 calls per point, `outputs/scratch/G10-smoke`) checked the code after the plan's approval and before the runner was committed; its numbers are not used.

**Command.**
```
bash experiments/capacity/run_G10_streamsplat-stage-profile.sh           # one container, about 7 min
bash experiments/capacity/run_G10_streamsplat-stage-profile.sh metrics   # re-derives outputs/capacity/G10/run/metrics.json
```

**Result.**

`forward_gaussians` p50 (s; n = 20, min-max within 3% of p50 at every point):

| precision | b = 1 | b = 2 | b = 4 | b = 8 | b = 8 over b = 1 |
|---|---|---|---|---|---|
| TF32 (as served so far) | 0.158 | 0.326 | 0.683 | 1.428 | 9.03 |
| bf16 autocast | 0.066 | 0.119 | 0.240 | 0.500 | 7.58 |
| FP32 "highest" | 0.248 | | | | |

Stages of a cached update at batch 1 (ms, p50), and TF32 per-sample time at batch 4 over batch 1:

| stage | TF32 | bf16 | TF32 per sample, b = 4 over b = 1 |
|---|---|---|---|
| static encoder | 14.2 | 5.3 | 1.11 |
| DINO condition | 3.0 | 5.9 | 0.93 |
| static upsampler | 12.0 | 4.0 | 1.46 |
| static head | 4.4 | 9.4 | 0.44 |
| `encoder_proj` | 0.1 | 0.1 | 2.03 |
| one-frame stage, wall | 34.0 | 25.0 | |
| decoder | 53.4 | 14.8 | 1.09 |
| dynamic upsampler (both frames) | 28.5 | 9.4 | 1.25 |
| dynamic head (both frames) | 1.8 | 1.7 | 1.16 |
| pair stage, wall | 84.1 | 26.0 | |
| depth stage (no autocast in either) | 55.1 | 57.0 | 1.06 |

- **The split reproduces forward**: `split_forward` is bitwise identical to `forward_gaussians` at all 8 batch and precision points, and its stage times sum to 0.90-1.01 of forward's p50.
- **The cacheable work is 21%**: the one-frame stage of the frame a cache would keep takes 34.0 ms of the 158 ms forward at batch 1 (21.5%).
  Summing the stages, a cached update would cost about 55 + 34 + 84 = 173 ms against 213 ms today in TF32, and 57 + 25 + 26 = 108 ms with bf16 on the model; these are sums of stage timings, not server runs, and C1 and C2 measure them.
- **bf16 is 2.4x on the model** (0.066 against 0.158 s at batch 1).
  Attention explains most of it: in FP32 `scaled_dot_product_attention` has no flash kernel and runs the memory-efficient CUTLASS kernel at 13-19 TFLOP/s at the encoder, decoder and upsampler shapes, against 142-173 TFLOP/s for the flash kernel in bf16; attention takes 67% of kernel time at batch 1 in TF32 and 25% in bf16.
  In bf16 the static head and DINO got slower than in TF32 (9.4 against 4.4 ms, 5.9 against 3.0 ms); both hold host synchronisations, and why they slow down was not tested.
- **The GPU is busy 86% of a batch-1 forward in TF32 and 78% in bf16** (100% and 97% at batch 8).
  One forward makes 14 stream synchronisations: 8 device-to-host reads from the static head's `isnan` asserts and 6 pageable host-to-device copies of tensors built on the CPU; plus one device synchronise; 1,315 kernel launches in TF32, 1,599 in bf16.
- **Matmul ceilings on this card**, 8192^3: FP32 28.8, TF32 65.8, bf16 103.3 TFLOP/s; at the model's own GEMM shapes TF32 reaches 38-64 and bf16 86-101.
  Against the analytical 4.11 TFLOP per pair, batch 1 achieves 26 TFLOP/s, 39.5% of the TF32 ceiling.
- **Where the superlinear batch cost sits**: per sample, the two upsamplers cost 1.46x and 1.25x more at batch 4 than at batch 1, the encoder 1.11x, the decoder 1.09x; G9's 9.1x at batch 8 comes mostly from the upsamplers.
  The mechanism (the upsampler's windowed attention and `torch.roll` copies spilling the 96 MB L2 at larger batch was the hypothesis) was not tested.
- **Stage batching saves 2.9 ms per update at batch 4** by the C5 rule (only DINO at 2 and the static head at 8 qualify).
- **Two streams overlap nothing**: running the depth stage and the pair stage together took as long as running them one after the other (gain -0.1% without priority, -0.6% with the depth stream at high priority).
  Under load the depth stage's latency rose from 0.051 s to 0.062 s (p50) without priority and to 0.140 s with it; n = 32 calls, one run, not explained.
- **Activation memory** grows 381 MiB per extra sample in TF32 and 331 MiB in bf16 (peak allocated above the inputs, b = 8 against b = 1), peaking in the upsamplers; G9's 1,000-1,200 MiB per sample from nvidia-smi is mostly allocator reserve, not live tensors.

**Null.**
`forward_gaussians` at the same batch and precision is the reference every stage is checked and timed against; there is no arm to subtract, since this entry changes nothing in serving.

**Against the predictions registered in the runner header.**
- Gate (bitwise split, stage sum within 10%): **holds**.
- P1 cacheable share 20-30%: **holds** (21.5%).
- P2 bf16 at 0.55-0.75x TF32, refuted if > 0.87x: **not refuted, outside the predicted range on the fast side** (0.42x).
- P3 busy share 75-90% and >= 14 host waits, refuted if busy > 95%: **holds** (86%; 14 stream synchronisations, as predicted, plus one device synchronise).
- P4 memory-efficient kernel in FP32 and flash in bf16, attention 40-55% of TF32 kernel time, refuted if < 30%: **kernels as predicted; share above the range** (67%).
- P5 matmul ceilings TF32 70-95 and bf16 140-190 TFLOP/s, batch 1 at 28-38% of the TF32 ceiling, refuted if TF32 > 120: **not refuted; both ceilings below their ranges** (65.8 and 103.3), achieved share just above (39.5%).
- P6 DINO and both heads <= 0.6x per sample at batch 4, encoder, decoder, upsamplers and depth 0.9-1.15x, stage batching saving 5-15 ms: **refuted** (DINO 0.93x, dynamic head 1.16x, upsamplers 1.46x and 1.25x; only the static head at 0.44x; saving 2.9 ms).
- P7 two-stream overlap 5-15%: **refuted** (-0.1% and -0.6%).
- P8 650-750 MiB per extra sample, peaking in an upsampler or a head; bf16 330-400: **refuted for TF32** (381 MiB), holds for bf16 (331) and for the peak stage (the upsamplers).
- Decisions by the registered rules: C1 cache (21.5% >= 12%), C2 bf16 (0.42x <= 0.87x), C3 no syncs and C4 CUDA graphs (busy 86% < 90%) go ahead; C5 stage batching (2.9 ms < 10 ms) and C6 two streams (-0.6% < 5%) are dropped; the stop-all condition does not hold.

**Cost.**
One container, 7 min wall clock (16:40-16:47Z), local GPU only; the smoke run took about 5 min.

**What it overturns.**
G9 left open why per-sample cost rises with batch; G10 locates it mainly in the two upsamplers (mechanism untested).
The parallel-pipeline half of the plan loses its two scheduling components: on this GPU neither stage batching nor a second stream adds throughput, so what remains of it is the cache.
G9's reading that 1.0-1.2 GB of memory comes with each extra sample is corrected to 381 MiB of live activations.

---

## G11 - Keeping each user's previous keyframe features (the paper's Algorithm 2) raises StreamSplat throughput 1.27x at batch 1 and 1.21x at batch 4, for about 37 MiB of live memory per user

**Question.**
Does keeping each user's previous keyframe's one-frame features in the batching server, so an update encodes only the new keyframe, make an update cheaper, and what VRAM does it cost?
C1 of plan `misty-painting-summit`, built because G10 found that work to be 21.5% of the model's time (rule: >= 12%).

**Setup.**
- Lane: exploratory; registration in the runner header (00d7dce), written in plan mode before any cache timing.
- `bench/capacity.py` `--cache` (9443b83): the server keeps, per user, the previous keyframe's `encode_frames` output (`bench/streamsplat_stages.py`: encoder, DINO condition, static upsampler, static head, `encoder_proj`); an update runs depth and `encode_frames` on the B new keyframes only, then `pair_stage` on the cached and new features.
  The new keyframe's depth is normalised per frame, which equals the server's pair min-max only when every frame's disparity spans 0..255; the probe checks that premise.
- Equivalence probe first (`probes/streamsplat_cache_equivalence.py`, FP32 "highest"): 4 users, 3 updates, the server with and without `--cache`, G9's criterion on `pred_gs` xyz and rgb.
- Timing as G9's step 0: one server, N = batch = b users back to back (`--period 0 --max-updates 20 --warmup 3`), compile off, TF32, b in 1 4; arm `cache` adds `--cache`, arm `nocache` is the matched control (same server, only the cache differs); arms interleaved, 2 repeats each (n = 2 per cell).
- Run 2026-11-18: probe 16:50-16:52Z, the 8 timed runs 22:45-22:54Z, at 00d7dce; the tree was dirty only by an uncommitted edit to `experiments/streamsplat-repro/davis_eval.py`, which the server does not import, and by untracked docs.
  `foreign_procs` is empty in all 8 runs; nothing was redone.

**Command.**
```
bash experiments/capacity/run_G11_streamsplat-cache.sh           # probe, then 8 runs; resumable
bash experiments/capacity/run_G11_streamsplat-cache.sh metrics   # re-derives outputs/capacity/G11/metrics.json and the ratios
python3 -c 'import json,glob; [print(f, *(round(u[k],4) for k in ("svc_p50","svc_depth_p50")), u["peak_alloc"]>>20) for f in sorted(glob.glob("outputs/capacity/G11/*/n*/r*/summary.json")) for u in json.load(open(f))["users"][:1]]'   # service, depth, peak MiB per run
```

**Result.**

- **The cache gives the same Gaussians**: `CACHE_EQUIVALENCE_OK`; all 64 clip frames span exactly 0..255; at every update the mean absolute difference is <= 4.0e-8 in xyz (a mismatched user: 2.0-2.6e-2) and <= 4.2e-8 in rgb (0.37-0.38), and no value differs by more than 1e-3.

| b (users = batch) | arm | updates/s (r1, r2) | x nocache | service per batch p50 (s) | depth per batch p50 (s) | Gaussian part per batch (s) | peak allocated (MiB) | GPU memory max (MiB) |
|---|---|---|---|---|---|---|---|---|
| 1 | nocache | 4.65, 4.71 | 1.00 | 0.214 | 0.056 | 0.158 | 2,840 | 3,890 |
| 1 | cache | 5.94, 5.92 | 1.27 | 0.169 | 0.055 | 0.114 | 2,877 | 3,890 |
| 4 | nocache | 4.54, 4.49 | 1.00 | 0.883 | 0.223 | 0.661 | 5,021 | 7,162 |
| 4 | cache | 5.48, 5.42 | 1.21 | 0.734 | 0.226 | 0.508 | 5,164 | 7,174 |

(service, depth and Gaussian part are means of the two repeats' p50; Gaussian part = service minus depth.)

- **At batch 1 the cache cuts the Gaussian part to 0.72x** (0.114 against 0.158 s) and the update by 45 ms; throughput rises from 4.68 to 5.93 updates/s (means, x1.268).
  G10's stage sum predicted 173 ms per cached update against 213 ms; measured 169 against 214.
  The saving is 10 ms larger than G10's 34.0 ms one-frame stage; where the rest comes from was not tested.
- **At batch 4 the gain is smaller**, 1.207x (4.52 to 5.45 updates/s); the Gaussian part falls to 0.77x, 38 ms per update against 44 ms at batch 1.
  Why was not tested.
- **Memory**: the registered metric, whole-GPU memory from nvidia-smi, grows by 0 MiB at batch 1 and 12 MiB at batch 4, because the allocator's existing reserve absorbs the cache.
  Live tensors (`peak_alloc`) grow by 37 MiB at batch 1 and 143 MiB at batch 4, about 36 MiB per user, as estimated.
- Depth is unchanged by the cache (0.055 against 0.056 s at batch 1), as it should be.
- GPU utilisation means are 57-77% at batch 1 and 86-92% at batch 4 in both arms; with about 4 s of timed work per run the spread within an arm is larger than between arms, so they say nothing here.
- **The control drifted**: the same `step` code as G9 gives 4.68 updates/s at batch 1 against G9's 4.92 (2026-11-16), and 4.52 against 4.70 at batch 4; service 0.214 against 0.202 s at batch 1, depth 0.056 against 0.049 and the Gaussian part 0.158 against 0.153.
  G10's `forward_gaussians` on the same day (0.158 s) agrees with today's control, so the GPU ran this work about 5% slower on 2026-11-18; the cause was not tested.
  The ratios above are against the interleaved control and do not depend on it; absolute numbers compared across days do.

**Null.**
The matched control `nocache`: the same server, run interleaved with `cache`, differing only in `--cache`.

**Against the predictions registered in the runner header.**
- P1 at b = 1 from 4.92 to 5.6-6.2 updates/s, refuted if < 5.3: **holds** (5.93; x1.268 against the matched control, x1.205 against G9's 4.92).
- P2 batch 4's gain within 5 percentage points of batch 1's, refuted if they differ by > 10: **not refuted, outside the predicted band** (26.8% and 20.7%, 6.1 points apart).
- P3 `gpu_mem_mib_max` at b = 4 grows <= 250 MiB, refuted if > 500: **holds** (+12 MiB; +143 MiB of live tensors).
- Decision by the plan's rule: the cache stays in the final configuration; C2 (bf16) runs with `--cache` in both arms.

**Cost.**
About 2 min of GPU for the probe and 9 min for the runs; 6 h 5 min wall clock (16:49-22:54Z), almost all of it waiting for other projects to leave the GPU.

**What it overturns.**
Nothing is refuted.
It replaces G10's stage-sum estimate of a cached update (173 ms) with a server measurement (169 ms).
It shows that G9's 4.92 updates/s is not a stable reference across days: the same code gives 4.68 two days later, so the plan's final gate, written as an absolute `fast` b = 1 >= 6.0 updates/s (G9's 4.92 x 1.22), is now harder to pass by about 5%; changing that gate needs a new approval.

---

## G12 - With the cache, bf16 autocast on the model runs StreamSplat at 10.8 updates/s at batch 1 (1.77x TF32) and 11.0 at batch 4 (1.95x), for 0.18 dB of keyframe PSNR on DAVIS val

**Question.**
With each user's previous keyframe cached (G11), what does running the StreamSplat model under bf16 autocast do to an update's time and memory, and what does it cost in quality?
C2 of plan `misty-painting-summit`, built because G10 found bf16 to run the model at 0.42x TF32 (rule: <= 0.87x).

**Setup.**
- Lane: exploratory; registration in the runner header (b51a196), with the predictions approved in the plan before G10 ran and kept unchanged; G10's 0.42x and a dry run (`outputs/scratch/g12-dry`, batch 2) were seen before the header was written, and the header says so.
- `bench/capacity.py` `--bf16` (e664b77) wraps the StreamSplat model calls (`encode_frames` and `pair_stage` with the cache, `forward_gaussians` without) in `torch.autocast("cuda", dtype=torch.bfloat16)`; the depth model never runs under it, and the heads the authors pin to fp32 stay fp32.
- Quality: `experiments/streamsplat-repro/davis_eval.py eval --bf16` (1d559f2) on the 30 DAVIS 2017 val sequences, all 1,849 six-frame windows, G8's depth maps reused read-only, the authors' `psnr_given` (the two keyframes) and `psnr_novel` (the middle 4); `model/splat_model.py` keeps the renderer and the losses out of autocast.
  The control is G8's run (the same code, windows and depth without autocast; inference is deterministic, so it was not rerun), compared per window.
  This evaluates `SplatModel.forward` in bf16, not the cached server path; the cache's equivalence was checked in FP32 only (G11).
- Timing as G11: one server, N = batch = b users back to back (`--period 0 --max-updates 20 --warmup 3`), compile off, TF32 matmuls, `--cache` in both arms, b in 1 4; arm `bf16` adds `--bf16`, arm `tf32` is the matched control; arms interleaved, 2 repeats each (n = 2 per cell).
- Run 2026-11-18 at b51a196, the tree dirty only by untracked files: the evaluation 22:59-23:15Z, the timed runs 23:15-23:27Z.
  A co-tenant (`digital_health_blood`) appeared during the first `tf32` run at b = 1 and at b = 4; both were moved to `_redo` and redone; `foreign_procs` is empty in all 8 kept runs.

**Command.**
```
bash experiments/capacity/run_G12_streamsplat-bf16.sh           # the bf16 DAVIS evaluation, then 8 runs; resumable
bash experiments/capacity/run_G12_streamsplat-bf16.sh metrics   # re-derives outputs/capacity/G12/davis/metrics.json (with the per-window change against G8) and outputs/capacity/G12/metrics.json, and prints the ratios
python3 -c 'import json,glob; [print(f, *(round(u[k],4) for k in ("svc_p50","svc_depth_p50")), u["peak_alloc"]>>20) for f in sorted(glob.glob("outputs/capacity/G12/*/n*/r*/summary.json")) for u in json.load(open(f))["users"][:1]]'   # service, depth, peak MiB per run
```

**Result.**

Quality on DAVIS 2017 val (1,849 windows, mean dB):

| metric | G8 (no autocast) | bf16 | change | per-window change, min to max | windows dropping > 0.5 dB |
|---|---|---|---|---|---|
| `psnr_given` (keyframes) | 37.757 | 37.581 | -0.176 | -0.741 to +0.198 | 4.3% |
| `psnr_novel` (middle frames) | 23.761 | 23.750 | -0.011 | -0.520 to +0.446 | 0.1% |

Timing, both arms with the cache:

| b (users = batch) | arm | updates/s (r1, r2) | x tf32 | service per batch p50 (s) | depth per batch p50 (s) | Gaussian part per batch (s) | peak allocated (MiB) | GPU memory max (MiB) |
|---|---|---|---|---|---|---|---|---|
| 1 | tf32 | 6.10, 6.15 | 1.00 | 0.162 | 0.049 | 0.113 | 2,877 | 3,890 |
| 1 | bf16 | 10.73, 10.93 | 1.77 | 0.090 | 0.045 | 0.046 | 2,929 | 3,906 |
| 4 | tf32 | 5.66, 5.65 | 1.00 | 0.705 | 0.192 | 0.514 | 5,164 | 7,174 |
| 4 | bf16 | 11.03, 10.98 | 1.95 | 0.358 | 0.189 | 0.169 | 5,109 | 7,190 |

(service, depth and Gaussian part are means of the two repeats' p50; Gaussian part = service minus depth.)

- **bf16 cuts the Gaussian part to 0.40x at batch 1** (46 against 113 ms) and to 0.33x at batch 4; throughput rises 1.77x and 1.95x.
  G10's stage sum for a cached bf16 update was 108 ms; measured 90 ms.
- **With bf16, batch 4 no longer costs more per user than batch 1**: 42 ms of Gaussian part per user at batch 4 against 46 ms at batch 1 (0.93x), where TF32 pays 1.13x (128 against 113 ms); throughput at batch 4 is 1.02x batch 1.
  Why the superlinear batch cost of TF32 (G9, G10) disappears in bf16 was not tested.
- **Depth is now half of an update**: 45 of 90 ms at batch 1 and 47 of 89 ms per user at batch 4, against 30% and 27% in the `tf32` arm.
  Depth also measured 9% faster in the `bf16` arm at batch 1 (0.045 against 0.049 s), though it runs identically in both; not explained.
- **Memory hardly moves**: whole-GPU memory +16 MiB at both batch sizes; live tensors +52 MiB at batch 1 and -55 MiB at batch 4.
- **Quality**: the keyframe PSNR drops 0.18 dB on average and by more than 0.5 dB in 4.3% of windows (worst -0.74); the novel-view PSNR is unchanged on average (-0.01).
- **G11's drift reading does not hold as a day-level change**: the `tf32` arm here is G11's `cache` arm, the same code and flags, and 30 minutes later it ran 3.4% faster (6.13 against 5.93 updates/s at batch 1, 5.65 against 5.45 at batch 4), with depth at 0.049 s as in G9 rather than G11's 0.055.
  This GPU's speed for the same work varies by about 5% within one evening; the cause (co-tenant CPU load, clocks after a co-tenant's GPU work) was not tested, and cross-run absolute numbers carry it.

**Null.**
Timing: the matched control `tf32`, the same server with the cache, interleaved, differing only in `--bf16`.
Quality: G8's per-window PSNR from the same code, windows and depth without autocast.

**Against the predictions registered in the runner header.**
- P1 the Gaussian part at b = 1 at 0.55-0.75x the control: **refuted, faster than predicted** (0.40x).
- P2 7.0-8.5 updates/s at b = 1, refuted if < 1.15x the control: **not refuted, outside the predicted range on the fast side** (10.83, 1.77x).
- P3 `psnr_given` and `psnr_novel` each drop by 0-0.15 dB: **refuted for `psnr_given`** (-0.18 dB), **holds for `psnr_novel`** (-0.01 dB).
- Quality gate, either mean drop > 0.5 dB keeps bf16 out: **passes** (0.18 and 0.01 dB); bf16 stays in the final configuration, so C3 and later run with `--cache --bf16`.

**Cost.**
28 min wall clock (22:59-23:27Z): 15 min for the DAVIS evaluation, 12 min for 10 timed runs (2 redone after a co-tenant appeared), the rest waiting for the GPU.

**What it overturns.**
G9's and G10's superlinear per-user cost of batching holds for TF32 only; under bf16 a batch of 4 costs no more per user than a batch of 1 (mechanism untested).
G11's statement that the GPU ran about 5% slower on 2026-11-18 than on 2026-11-16 is corrected: the same configuration ran 3.4% faster later the same evening, so the variation is within a day, cause untested.
After bf16, the depth model, not StreamSplat, is the largest part of an update.

---

## G13 - Removing the host waits from StreamSplat's model calls (8 per cached update to 0) does not make an update measurably cheaper: 0.98x at batch 1, 1.02x at batch 4

**Question.**
With the cache (G11) and bf16 (G12), does removing the host waits in the model calls make an update cheaper?
C3 of plan `misty-painting-summit`, built because G10 found the GPU busy only 86% (TF32) and 78% (bf16) of a batch-1 forward (rule: < 90%); it is also C4's prerequisite, since a CUDA graph cannot be captured across a host wait.

**Setup.**
- Lane: exploratory; registration in the runner header (c2ddf3f), predictions as approved in the plan.
- `bench/capacity.py` `--nosync` (2cbd514): the server runs under `python -O`, which drops the static head's `isnan` asserts (each a device-to-host read), and the model calls run in `torch.device("cuda")`, so the tensors the model builds with factory functions start on the GPU instead of being copied there from pageable memory.
  The plan said to wrap the step; only the model calls are wrapped, since the depth stage builds nothing on the CPU.
  The server records `python_optimize` in its ready lines, and our two load checks became `raise`, which `-O` keeps.
- `bench/streamsplat_sync_count.py` (8459ca1) counts the CUDA runtime calls `torch.profiler` records in one cached bf16 update at batch 1 (`encode_frames` on the new keyframe, then `pair_stage`), once per arm, and checks that the default-device context leaves the output bitwise unchanged.
- Timing as G11 and G12: one server, N = batch = b users back to back (`--period 0 --max-updates 20 --warmup 3`), compile off, `--cache --bf16` in both arms, b in 1 4; arm `nosync` adds `--nosync`, arm `sync` is the matched control; arms interleaved, 2 repeats each (n = 2 per cell).
- A smoke run of the counter and two dry runs (`outputs/scratch/g13-smoke`, `g13-dry`, `g13-dry-sync`) checked the code before the runner was committed; the smoke run showed the same counts as below.
- Run 2026-11-18 23:33-23:42Z at c2ddf3f, the tree dirty only by untracked files; `foreign_procs` is empty in all 8 runs, nothing was redone.
  The runner's report crashed on a glob that also matched the `r*.out` files; fixed (2149f33, report code only) and re-derived with the `metrics` command below.

**Command.**
```
bash experiments/capacity/run_G13_streamsplat-nosync.sh           # sync counts, then 8 runs; resumable
bash experiments/capacity/run_G13_streamsplat-nosync.sh metrics   # re-derives outputs/capacity/G13/metrics.json (with the sync counts and the servers' -O record) and prints the ratios
```

**Result.**

| | `sync` (control) | `nosync` |
|---|---|---|
| `cudaStreamSynchronize` in one cached update | 8 | 0 |
| `cudaMemcpyAsync` in one cached update | 25 | 17 |
| `cudaDeviceSynchronize` (one is the counter's own) | 2 | 2 |
| output bitwise equal to the update without the device context | yes | yes |
| server ran under `python -O` (ready lines of all kept runs) | no | yes |

| b (users = batch) | arm | updates/s (r1, r2) | x sync | service per batch p50 (s) | depth per batch p50 (s) |
|---|---|---|---|---|---|
| 1 | sync | 11.11, 10.89 | 1.00 | 0.089 | 0.044 |
| 1 | nosync | 10.62, 10.84 | 0.98 | 0.092 | 0.045 |
| 4 | sync | 11.17, 10.91 | 1.00 | 0.356 | 0.188 |
| 4 | nosync | 11.19, 11.22 | 1.02 | 0.353 | 0.188 |

- **The waits are gone**: all 8 stream synchronisations of a cached update disappear, and the output is bitwise unchanged.
- **Throughput does not rise**: -2.4% at batch 1, where both `nosync` runs are below both control runs (whose own spread is 2.0%), and +1.5% at batch 4, within the control's spread (2.4%); n = 2 per cell.
  So in this server the GPU's idle time is not spent waiting on these 8 reads and copies; where it is spent was not measured here.
  Why batch 1 got slightly slower was not tested; one candidate is that the `torch.device` context intercepts every torch call in Python, which costs most where the GPU waits on the CPU.
- Memory is unchanged (peak allocated 2,927-2,929 MiB at batch 1 and 5,109 MiB at batch 4 in both arms).
- The `sync` arm here is G12's `bf16` arm, the same code and flags; it ran at 11.00 and 11.04 updates/s against G12's 10.83 and 11.00.

**Null.**
The matched control `sync`: the same server with `--cache --bf16`, interleaved, differing only in `--nosync`.

**Against the predictions registered in the runner header.**
- P1 the host waits in an update's model calls drop to 0, refuted if > 2 remain: **holds** (8 to 0).
- P2 back-to-back throughput rises 1-5%: **refuted** (-2.4% at batch 1; +1.5% at batch 4, within the control's own spread).
- Decision by the plan's rule: C3 stays in the configuration as C4's prerequisite, though it gains nothing by itself; C4's condition (C3 brings the waits to zero) holds, so C4 runs next with `--cache --bf16 --nosync` in both arms.

**Cost.**
9 min wall clock (23:33-23:42Z): 1 min for the counts, 7 min for the 8 runs.

**What it overturns.**
G10's reading that a batch-1 update leaves the GPU idle partly because of its host waits: removing all of them in the cached update gains nothing measurable.

---

## G14 - Replaying each update's stages as CUDA graphs speeds StreamSplat up 1.05x at batch 1 (11.54 updates/s) and not at all at batch 4, holding 0.3 GB more VRAM at batch 1 and 4.2 GB at batch 4

**Question.**
With the cache (G11), bf16 (G12) and no host waits (G13), does replaying each update's depth and model stages as CUDA graphs make it cheaper, and what VRAM does that hold?
C4 of plan `misty-painting-summit`, built because G10 found the GPU idle 14-22% of a batch-1 forward (rule: busy < 90%) and G13 brought the model's host waits to zero (rule).

**Setup.**
- Lane: exploratory; registration in the runner header (9a07deb), predictions as approved in the plan.
- `--graphs` (0f8d295; `bench/streamsplat_stages.py` `Graphed`): per batch size, the depth stage (Depth Anything plus min-max) and the model stage (`encode_frames` plus `pair_stage`) are each recorded as a CUDA graph on first use, after 3 warm-up calls, in one shared memory pool, and replayed after that; frames are uploaded and cached features gathered outside the graphs.
- Two deviations from the plan, both made before any graph timing and stated in the header:
  - graphs are recorded for every batch size the server forms, not for a fixed list with padding;
  - capture failed on StreamSplat's training-time block checkpointing (`torch.utils.checkpoint` reads the CUDA RNG state even under `no_grad`), so both arms run with the new `--no-checkpointing`, a prerequisite like G13's `-O`.
  Autocast keeps no cast cache under `--graphs`, as capture requires.
- `probes/streamsplat_graph_equivalence.py` (03ce095), run under `python -O` by the runner before timing: 4 users, 3 updates; `GRAPH_EQUIVALENCE_OK`, with checkpointing off bitwise equal to G13's server and the graphs bitwise equal to the eager control for every output key at every update.
- Timing as G11-G13: one server, N = batch = b users back to back (`--period 0 --max-updates 20 --warmup 3`), compile off, `--cache --bf16 --nosync --no-checkpointing` in both arms, b in 1 4; arm `graphs` adds `--graphs`, arm `eager` is the matched control; arms interleaved, 2 repeats each (n = 2 per cell).
- Run 2026-11-18 23:49-23:59Z, started at 9a07deb.
  A commit that touched only `bench/sweep_lib.sh` (1badee0) landed while the runs were going, so their `meta.json` names 1badee0; the runner had sourced `sweep_lib.sh` at its start, and `bench/capacity.py` and `bench/streamsplat_stages.py` are identical at both commits.
  The tree was otherwise dirty only by untracked files; `foreign_procs` is empty in all 8 runs, nothing was redone.

**Command.**
```
bash experiments/capacity/run_G14_streamsplat-graphs.sh           # the probe, then 8 runs; resumable
bash experiments/capacity/run_G14_streamsplat-graphs.sh metrics   # re-derives outputs/capacity/G14/metrics.json and prints the ratios
python3 -c 'import json,glob; [print(f, *(round(u[k],4) for k in ("svc_p50","svc_depth_p50")), u["peak_alloc"]>>20, s["gpu_mem_mib_max"]) for f in sorted(glob.glob("outputs/capacity/G14/*/n*/r*/summary.json")) for s in [json.load(open(f))] for u in s["users"][:1]]'
```

**Result.**

| b (users = batch) | arm | updates/s (r1, r2) | x eager | service per batch p50 (s) | depth per batch p50 (s) | Gaussian part per batch (s) | GPU memory max (MiB, r1, r2) | peak allocated (MiB) |
|---|---|---|---|---|---|---|---|---|
| 1 | eager | 10.96, 10.99 | 1.00 | 0.0885 | 0.0461 | 0.0424 | 3,906, 3,906 | 2,931 |
| 1 | graphs | 11.52, 11.57 | 1.05 | 0.0851 | 0.0478 | 0.0373 | 4,068, 4,366 | 2,461 |
| 4 | eager | 11.18, 11.11 | 1.00 | 0.352 | 0.188 | 0.165 | 7,200, 7,200 | 5,113 |
| 4 | graphs | 11.18, 10.95 | 0.99 | 0.356 | 0.190 | 0.166 | 11,352, 11,352 | 3,202 |

- **Batch 1 gains 5.2%**: both `graphs` runs above both control runs; the Gaussian part falls to 0.88x (37.3 against 42.4 ms), while the measured depth stage, upload included, rises from 46.1 to 47.8 ms (not explained).
- **Batch 4 gains nothing** (0.99x): at 4 frames per call the kernels are large enough that launching them was not what kept the GPU waiting; this reading is not tested.
- **Memory**: the graphs' pool holds 162-460 MiB more at batch 1 (whole-GPU maximum) and 4,152 MiB more at batch 4, where the server records graphs for batch sizes 1 to 4 during its warm-up; live tensors outside the pool fall (`peak_alloc` 2,461 against 2,931 MiB and 3,202 against 5,113), since the graphs' intermediates live in the pool.
- Throughput against G9's serial server (4.92 updates/s at batch 1, 2026-11-16): the components so far, cache, bf16, no host waits, no checkpointing and graphs, reach 11.54, 2.35x; this compares runs on different days (G12 found a few percent of variation within one evening).
- Checkpointing off alone is not measured here; the `eager` arm against G13's `nosync` arm (the same server with checkpointing on, run 15 minutes earlier) is an unmatched comparison, 10.97 against 10.73 updates/s at batch 1 and 11.14 against 11.20 at batch 4, inside the few percent that repeats of one configuration vary across runs.

**Null.**
The matched control `eager`: the same server with `--cache --bf16 --nosync --no-checkpointing`, interleaved, differing only in `--graphs`.

**Against the predictions registered in the runner header.**
- P1 1.08-1.20x the matched control, refuted if < 1.05x: **not refuted at batch 1, just above the bound and below the predicted range** (1.052x); **refuted at batch 4** (0.993x).
- P2 about 2 GB more VRAM in bf16, only batch 1 recorded if > 8 GB: **refuted as a size** (0.2-0.5 GB at batch 1, 4.2 GB at batch 4 with graphs for four batch sizes, against the plan's three); the 8 GB fallback is not triggered.
- Decision: the final 1 Hz sweep's `fast` arm runs the batch-1 server (`--batch 1`, the same as `serial`), where the graphs gain 5% for about 0.3 GB, so `--graphs` is in it: `fast` = `--batch 1 --cache --bf16 --nosync --no-checkpointing --graphs`.

**Cost.**
9 min wall clock (23:49-23:59Z): about 1 min for the probe, 8 min for the 8 runs.

**What it overturns.**
G10's 14-22% idle share at batch 1 predicted the graphs' gain as 8-20%; they recover 5%, and nothing at batch 4.
After G13 and G14, neither host waits nor kernel launches explain much of the remaining time: at batch 1 an update is 48 ms of depth and 37 ms of model.

---

## G15 - At one keyframe per user per second the RTX 6000 Ada serves 10 StreamSplat users with the fast server against 4 with the serial one, at 0.09 s p95 latency and about 1.0 GB more VRAM

**Question.**
At one keyframe per user per second, how many StreamSplat users does the RTX 6000 Ada serve with the components that passed G11-G14, against the serial server, and at what VRAM per user?
The last step of plan `misty-painting-summit`.

**Setup.**
- Lane: exploratory; registration in the runner header (5f7c77c), predictions as approved in the plan before G10-G14 ran and kept unchanged, although G11-G14's numbers were known when the header was written (the header says so).
- G6's protocol: period 1 s, phases evenly staggered, 60 s per point, 3 warm-ups, compile off; SLO p95 latency <= 1.0 s, 60/60 updates, no OOM; capacity is the largest N where both repeats pass.
- Two arms on the same server code, both batch 1, interleaved per N, 2 repeats (n = 2 per point):
  - `serial` = G9's server (`--batch 1`: TF32, no cache, checkpointing on, eager), the matched control;
  - `fast` = `--batch 1 --cache --bf16 --nosync --no-checkpointing --graphs`, every component that passed G11-G14.
  The arms differ in five settings at once, so this entry measures their sum; G11-G14 measured each one.
- Grid N in 1 2 4 5 6 7 8 10 12; an arm stops after two consecutive N where neither repeat passes.
- Step 0 before the sweep: each arm back to back at N = 1 (`--period 0 --max-updates 20 --warmup 3`); gate `fast` >= 6.0 updates/s.
- Selection criterion declared before the sweep: the capacity rule above; quality is not what `fast` is selected on (G12: bf16 costs 0.18 dB of keyframe PSNR on DAVIS val).
- Run 2026-11-19 00:00:48-00:55:08Z at 5f7c77c (every `meta.json`), tree dirty only by untracked files; `foreign_procs` is empty in all 30 runs, nothing was redone or aborted.

**Command.**
```
bash experiments/capacity/run_G15_streamsplat-fast-1hz.sh           # step 0, the gate, then the sweep; resumable
bash experiments/capacity/run_G15_streamsplat-fast-1hz.sh metrics   # re-derives outputs/capacity/G15/metrics.json and prints the checks below
python3 -c 'import json; m=json.load(open("outputs/capacity/G15/metrics.json")); [print(a, n, r, p["peak_alloc_max"]>>20, round(p["svc_p50_mean"],4), round(p["svc_depth_p50_mean"],4), round(p["gpu_util_mean"] or 0), p["updates_min"]) for a in m["points"] for n in sorted(m["points"][a], key=int) for r, p in sorted(m["points"][a][n].items())]'
```

**Result.**
Step 0, back to back at N = 1: `serial` 4.95, `fast` 11.53 updates/s (2.33x); the gate passed.

| N | `serial` pass | `serial` p95 worst user (s, r1, r2) | `fast` pass | `fast` p95 worst user (s, r1, r2) | GPU memory max (MiB), `serial` / `fast` | per user (MiB), `serial` / `fast` |
|---|---|---|---|---|---|---|
| 1 | 2/2 | 0.210, 0.209 | 2/2 | 0.090, 0.090 | 3,890 / 4,806 and 4,068 | 3,890 / 4,437 |
| 2 | 2/2 | 0.207, 0.210 | 2/2 | 0.087, 0.089 | 3,890 / 4,908 | 1,945 / 2,454 |
| 4 | 2/2 | 0.205, 0.209 | 2/2 | 0.090, 0.089 | 3,892 / 4,914 | 973 / 1,228 |
| 5 | 0/2 (58/60 updates) | 2.298, 2.778 | 2/2 | 0.089, 0.089 | 3,894 / 4,916 | 779 / 983 |
| 6 | 0/2 (48/60) | 11.847, 12.013 | 2/2 | 0.092, 0.089 | 3,894 / 4,918 | 649 / 820 |
| 7 | not run | | 2/2 | 0.090, 0.089 | - / 4,920 | - / 703 |
| 8 | not run | | 2/2 | 0.090, 0.089 | - / 4,922 | - / 615 |
| 10 | not run | | 2/2 | 0.096, 0.094 | - / 4,928 | - / 493 |
| 12 | not run | | 0/2 (55/60) | 4.963, 5.226 | - / 4,932 | - / 411 |

- **Capacity: `serial` 4, `fast` 10** (both repeats and any repeat alike); `serial` stopped after failing at 5 and 6, as registered; `fast` ran the whole grid and failed at 12, so 10 is not at the grid's edge, but 11 was not run: the capacity is 10 or 11.
- **The capacity follows step 0's throughput**: every N below the arm's back-to-back rate passed and every N above it failed (`serial` 4 of 4.95 passes, 5 fails; `fast` 10 of 11.53 passes, 12 fails); N between 10 and 11.53 was not tested.
- **Latency**: `fast`'s median service is 0.077-0.088 s at every passing N, against `serial`'s 0.191-0.196 s; its worst user's p95 stays at 0.087-0.096 s up to N = 10.
  Past the rate both arms queue without bound: p50 latency 0.89-1.34 s for `serial` at N = 5, 2.4 s for `fast` at N = 12.
- **VRAM**, the registered metric (`gpu_mem_mib_max / N`): `fast` holds about 1.0 GB more for the whole GPU at every shared N (4,914 against 3,892 MiB at N = 4), 1.14-1.26x `serial` per user.
  At each arm's own capacity, `fast` serves 10 users in 4,928 MiB (493 per user) and `serial` 4 users in 3,892 MiB (973 per user); both use 10% or less of the 49,140 MiB card.
  Live tensors (`peak_alloc`) grow by 24.6 MiB per user under `fast` (2,462 MiB at N = 1 to 2,732 at N = 12), the cached bf16 features, and by 2.6 MiB per user under `serial`.
  `fast`'s whole-GPU memory at N = 1 differs between repeats (4,806 against 4,068 MiB) with the same allocator reserve (3,474 MiB), and the reserve steps to 4,314 MiB from N = 2 on; neither was explained.
- **GPU utilisation** (nvidia-smi means) at the largest N each arm ran: `serial` 93% at N = 6, `fast` 94% at N = 12.
  Below saturation the means scatter between repeats of one point (`fast` N = 4: 9% and 68%; `serial` N = 2: 56% and 92%), so they say nothing there.
- Depth stays at 41-51 ms of every update in both arms; in `fast` it is now about half of the service time.

**Null.**
The matched control `serial`, G9's batch-1 server on the same code and protocol, interleaved per N; its capacity reproduces G6's 4 users (separate containers, time-slicing and MPS, 2026-11-14).

**Against the predictions registered in the runner header.**
- `serial` capacity 4 (5 possible), refuted if neither: **holds** (4).
- `fast` capacity 6 (5-8), refuted if <= `serial`: **not refuted; the estimate is missed high** (10).
- Saturated throughput `serial` 4.7-4.9, `fast` 7-9 updates/s: **missed high** for both (4.95; 11.53).
- p95 at N = 4 `serial` 0.19-0.21 s, `fast` 0.11-0.16 s, refuted if `fast` is not below 0.9x `serial`: **not refuted** (0.207 and 0.090 s, 0.43x); `fast` is below its range.
- `fast` GPU utilisation at saturation >= 85%, refuted if < 78%: **holds** (94% at N = 12).
- VRAM per served user, refuted if `fast` exceeds 2x `serial` at any shared N: **not refuted** (at most 1.26x).
- None of the plan's stop conditions was triggered.

**Cost.**
54 min wall clock, 30 runs (2 at step 0, 28 in the sweep: 10 `serial`, 18 `fast`), none redone; the lab's own GPU, no charge.

**What it overturns.**
No earlier entry is refuted outright; G15 changes how G6 reads.
G6 found 4 users at 1 Hz with the limit in compute, from the released inference code's 0.19 s per update; that bound belongs to the code, not to the card: with the paper's own feature cache (G11), the precision the model was trained in (G12) and CUDA graphs (G14), the same card serves 10, for 1.0 GB of VRAM and 0.18 dB of keyframe PSNR.
G2-G9 found that sharing mechanisms (time-slicing, MPS, batching across users) serve no more users; G15 does not change that: the gain comes from doing less work per update, not from sharing the GPU differently.
The capacity is still compute-bound: at 10 users the card uses about 5 GB, and depth (Depth Anything V2 ViT-L in TF32, untouched by every component) is about half of each update.

---

## G16 - Running Depth Anything V2 under bf16 autocast lets the RTX 6000 Ada serve 14 StreamSplat users at one keyframe per second against 10, for 0.013 dB of keyframe PSNR against G12

**Question.**
G15's fast server spends 47.6 ms of an 87 ms update in the depth model (Depth Anything V2 ViT-L in TF32, untouched by G11-G14).
Does running the depth model under bf16 autocast let the RTX 6000 Ada serve more users at one keyframe per user per second, and what does it cost in quality?
Plan `misty-painting-summit`, G16 version, approved 2026-11-19.

**Setup.**
- Lane: exploratory; registration in the runner header (ded164d), as approved in plan mode; the header lists what was known when it was written (G15's 11.53 updates/s, capacity 10, depth 47.6 ms; the reviewers' FLOP count) and the dry run and smoke runs that came before it.
- `--depth-bf16` (bench/capacity.py, 1c39de2): `disparity_of` runs the depth model alone under bf16 autocast with no cast cache, then casts to fp32 for the interpolation and the per-frame min-max; the priming frame and every update use it, and `--graphs` records it.
- Two arms on the same server code, both batch 1, interleaved at every step, 2 repeats (n = 2 per point):
  - `fast` = G15's `--batch 1 --cache --bf16 --nosync --no-checkpointing --graphs`, the matched control;
  - `depthbf16` = `fast` plus `--depth-bf16`, one factor apart.
- Bug checks first, exit 3 on failure: the graph equivalence probe with `--depth-bf16` under `python -O`; `bench/streamsplat_depth_check.py` on all 64 clip frames (positive control: the depth output is bf16 and the disparity differs; every frame still spans 0..255); every timed run's server ready line must carry `depth_bf16` as its arm says.
- Step 0: N = batch = 1 back to back (`--period 0 --max-updates 20 --warmup 3`), compile off; gate `depthbf16` / `fast` >= 1.10.
- Step 1, quality on the 30 DAVIS 2017 val sequences with the authors' `psnr_given` and `psnr_novel` (G8's protocol):
  - reproducibility first: G12's command rerun on the 2 shortest val sequences (car-shadow, judo), and judo's fp32 depth maps from the changed `davis_bear.py` compared byte for byte with G8's;
  - bf16 depth maps for all 1,999 val frames, then `eval --bf16` on all 1,849 val windows, paired per window against G12 (the same model precision, only the depth maps differ) and against G8's val windows (full precision);
  - quality gate: a cumulative mean drop against G8 > 0.5 dB in either metric stops the run before the sweep.
  - The check differs from the server in three ways, written in the header: G8's DAVIS depth ran in full fp32, the server's in TF32; DAVIS frames give 924x518 depth inputs (2,442 tokens) against the clip's 686x518 (1,813); the evaluation runs `SplatModel.forward`, not the cached server.
- Step 2: G6's and G15's 1 Hz protocol (period 1 s, phases evenly staggered, 60 s per point, 3 warm-ups, compile off; SLO p95 latency <= 1.0 s, 60/60 updates, no OOM; capacity is the largest N where both repeats pass), grid N in 10 11 12 13 14 15 16 17 18 20 22 24; an arm stops after two consecutive N where neither repeat passes.
- Selection criterion declared before the sweep: the capacity rule above; quality is not what the arms are selected on (Step 1 reports it).
- Run 2026-11-19 13:36:00-14:43:00Z at ded164d (every `meta.json`), tree dirty only by untracked files; no code changed after the header's commit; `foreign_procs` is empty in all 26 runs, nothing was redone or aborted.

**Command.**
```
bash experiments/capacity/run_G16_streamsplat-depth-bf16.sh           # bug checks, step 0, quality, sweep; resumable
bash experiments/capacity/run_G16_streamsplat-depth-bf16.sh metrics   # re-derives outputs/capacity/G16/metrics.json and davis/metrics.json, prints the step-0, quality and sweep numbers below
python3 -c 'import json; d=json.load(open("outputs/capacity/G16/checks/depth_check.json")); print({k: d[k] for k in d if k != "per_frame"})'
python3 -c 'import json; m=json.load(open("outputs/capacity/G16/metrics.json")); [print(a, n, r, p["peak_alloc_max"]>>20, round(p["svc_p50_mean"],4), round(p["svc_depth_p50_mean"],4), round(p["gpu_util_mean"] or 0), p["updates_min"], p["gpu_mem_mib_max"]) for a in m["points"] for n in sorted(m["points"][a], key=int) for r, p in sorted(m["points"][a][n].items())]'
for r in fast_r1 fast_r2 depthbf16_r1 depthbf16_r2; do python3 -c 'import json,sys; u=json.load(open(sys.argv[1]))["users"][0]; print(sys.argv[2], round(u["svc_p50"],4), round(u["svc_depth_p50"],4))' outputs/capacity/G16/step0/$r/summary.json $r; done
```

**Result.**
The bug checks passed: GRAPH_EQUIVALENCE_OK; the depth model's output was fp32 then bf16 on all 64 frames, the disparity differed, and every frame spans 0..255; every run's ready line carried its arm's `depth_bf16`.

Step 0, back to back at N = 1:

| | `fast` (r1, r2) | `depthbf16` (r1, r2) | `depthbf16` / `fast` |
|---|---|---|---|
| updates/s | 11.62, 11.66 | 15.84, 15.59 | 1.350x |
| service p50 (ms) | 83.9, 84.5 | 60.2, 61.9 | 0.73x |
| depth stage p50 (ms) | 46.7, 47.5 | 26.5, 28.5 | 0.584x |

The gate passed; `fast` runs 1.0% above G15's 11.53 updates/s.
The service falls 23.1 ms and the depth stage 19.6 ms; the 3.5 ms between them is a difference of medians and is not attributed.

Depth differences, in levels of 0..255:
- The server's input on the clip's 64 frames, TF32 against bf16: mean 0.29, max 8, 71% of pixels equal.
- The 1,999 DAVIS val maps, G8's full fp32 against bf16: mean 0.36, max 36, 67% of pixels equal.

Reproducibility: G12's rerun on car-shadow and judo gives 64 of 64 windows bitwise equal to G12's rows (max change 0.0 dB), so the per-window numbers below have no run-to-run noise floor; judo's fp32 depth maps from the changed `davis_bear.py` equal G8's PNGs byte for byte.

Quality on the 1,849 val windows in 30 sequences:

| metric | G8 (full precision) | G12 (model bf16) | G16 (model and depth bf16) | against G12: mean; per window min to max; windows dropping > 0.5 dB | against G8, cumulative: same columns |
|---|---|---|---|---|---|
| `psnr_given` | 37.757 | 37.581 | 37.568 | -0.013; -0.262 to +0.143; 0.0% | -0.189; -0.844 to +0.255; 5.1% (94 windows; G12 alone 4.3%) |
| `psnr_novel` | 23.761 | 23.750 | 23.749 | -0.001; -0.147 to +0.219; 0.0% | -0.012; -0.528 to +0.439; 0.05% (1 window) |

The quality gate passed (cumulative drops 0.19 and 0.01 dB against 0.5).

The sweep:

| N | `fast` pass | `fast` p95 worst user (s, r1, r2) | `depthbf16` pass | `depthbf16` p95 worst user (s, r1, r2) | GPU memory max (MiB), `fast` / `depthbf16` | GPU utilisation (%, r1, r2), `fast` / `depthbf16` |
|---|---|---|---|---|---|---|
| 10 | 2/2 | 0.094, 0.100 | 2/2 | 0.074, 0.077 | 4,928 / 4,766 | 79, 82 / 55, 55 |
| 11 | 0/2 (57/60 updates) | 3.618, 3.587 | 2/2 | 0.076, 0.076 | 4,930 / 4,768 | 85, 85 / 61, 60 |
| 12 | 0/2 (52/60) | 8.126, 8.363 | 2/2 | 0.075, 0.075 | 4,932 / 4,880 | 84, 84 / 64, 68 |
| 13 | not run | | 2/2 | 0.078, 0.074 | - / 4,882 | - / 72, 73 |
| 14 | not run | | 2/2 | 0.074, 0.087 | - / 4,884 | - / 85, 84 |
| 15 | not run | | 1/2 (r2 59/60) | 0.376, 1.130 | - / 4,888 | - / 91, 90 |
| 16 | not run | | 0/2 (57 and 56/60) | 3.617, 4.492 | - / 5,000 | - / 91, 88 |
| 17 | not run | | 0/2 (52/60) | 8.072, 8.530 | - / 5,002 | - / 88, 88 |

N = 18 to 24 ran for neither arm; each stopped after two consecutive failing N, as registered.

- **Capacity: `fast` 10, `depthbf16` 14** with both repeats; with any repeat, 10 and 15.
  Neither is at the grid's edge and the grid has no gap next to either, so both are exact on this grid; G15's "10 or 11" for `fast` is 10.
- **Where the boundary sits**: in both arms N passes up to about 0.89 of the back-to-back rate and fails from about 0.95 (`fast` 10 / 11.64 = 0.86 passes, 11 / 11.64 = 0.945 fails; `depthbf16` 14 / 15.71 = 0.89 passes, 15 / 15.71 = 0.955 passes once in 2).
  N below the rate is not enough, as G15 read it; why the last 5-10% of the rate cannot be used was not tested.
- **Latency**: at N = 10 the worst user's p95 is 0.076 s against 0.097 (0.78x); at its capacity of 14, `depthbf16`'s worst user's p95 is 0.074 and 0.087 s.
  Past capacity both arms queue without bound (p95 3.6-8.5 s).
- **Service under load**: `depthbf16`'s median service is 64.5-72.0 ms at every N, its depth stage 29.6-38.2 ms.
  `fast`'s is 85.6-89.2 ms at N = 10 but 96.3-96.7 ms at N = 11 and 12 (depth 57.8-58.0 ms), longer than at its step 0 (84.2 and 47.1 ms) and than G15's `fast` at N = 12 (90.0 ms, depth 50.8 ms), which also ran the GPU at 93-95% against 84% here and delivered 55/60 updates against 52/60; the cause was not tested.
- **VRAM**: whole-GPU memory at equal N is 52-162 MiB lower with `depthbf16`; live tensors (`peak_alloc`) are equal at equal N (2,682-2,683 MiB at N = 10, 2,732 at N = 12).
  At capacity, `depthbf16` serves 14 users in 4,884 MiB (349 per user), `fast` 10 users in 4,928 MiB (493 per user); both use 10% of the 49,140 MiB card.
- **GPU utilisation** (nvidia-smi means) at the largest N each arm ran: `fast` 84% (N = 12), `depthbf16` 88% (N = 17); at capacity, 79-82% and 84-85%.
- Depth is 44-46% of a `depthbf16` update at step 0 (26.5-28.5 of 60.2-61.9 ms), against 55-56% for `fast`.

**Null.**
The matched control `fast`, G15's server on the same code, differing only in `--depth-bf16` and interleaved at every step; it reproduces G15 (11.64 against 11.53 updates/s back to back, capacity 10).
For quality, G12's windows (the same model precision, only the depth maps differ) and G8's (full precision).

**Against the predictions registered in the runner header.**
- P1 depth stage 0.43-0.60x `fast`, refuted if > 0.80x: **holds** (0.584x, 47.1 to 27.5 ms).
- P2 step-0 throughput 1.30-1.45x, refuted if < 1.10x: **holds** (1.350x, 11.64 to 15.71 updates/s).
- P3 depth differences, reported only, the server's frames mean <= 1 level, DAVIS maps <= 3: **holds** (0.29; 0.36).
- P4 against G12 `psnr_given` 0 to -0.10 dB, `psnr_novel` 0 to -0.05 dB, <= 2% of windows dropping > 0.5 dB, refuted if a mean drops > 0.20 dB or > 5% of windows drop > 0.5 dB: **holds** (-0.013 and -0.001 dB, 0.0%); cumulative against G8 `psnr_given` 0.18-0.28 dB: **holds** (0.189).
- P5 `fast` 10 or 11, `depthbf16` 15 (14-16), refuted if `depthbf16`'s <= `fast`'s: **holds** (10; 14, the low end of the range).
- P6 each arm's capacity is the largest grid N below its step-0 throughput (11 and 15), refuted if either is more than one grid step lower: **not refuted, missed in both arms** (10 and 14, one step lower each).
- P7 `fast` step 0 within ±5% of 11.53: **holds** (+1.0%).
- P8 p95 at N = 10 below 0.85x `fast`, refuted if not below 0.9x: **holds** (0.78x).
- P9 whole-GPU memory at equal N within ±0.5 GB, refuted if it rises > 1.5 GB: **holds** (-0.05 to -0.16 GB).
- P10 GPU utilisation >= 85% at the largest N each arm ran, refuted if < 78%: **holds for `depthbf16`** (88%), **missed by 1 point for `fast`** (84%), not refuted.
- Both gates passed; none of the plan's stop conditions was triggered.

**Cost.**
67 min wall clock: bug checks 1.5 min, step 0 3.6 min, quality 19 min (reproducibility 1.3, depth maps 4.6, evaluation 13), sweep 43 min; 26 timed runs (4 at step 0, 22 in the sweep: 6 `fast`, 16 `depthbf16`), none redone; the lab's own GPU, no charge.

**What it overturns.**
- G15's reading that every N below the back-to-back rate passes at 1 Hz (G15 Result): `fast` fails at N = 11, below its 11.64 updates/s, which G15 had not run; in both arms N passes up to about 0.89 of the rate.
- G15's open capacity "10 or 11" is 10.
- G15's "depth is about half of each update" holds for `fast` (55-56% here); with `--depth-bf16` it is 44-46%, and the card serves 14 users at 1 Hz in 4.9 GB, under 10% of its memory.
No other entry is refuted; no earlier entry changed the depth model's precision.
The configuration carried forward is `fast` plus `--depth-bf16`.

---

## G17 - A fresh public clone set up by reproduce.sh fetched and verified every file and rebuilt the StreamSplat image with identical packages, but the TeX image failed on a CTAN mirror, so smoke and report never ran

**Question.**
Does a fresh clone of the public repository, set up only by `reproduce.sh`, give the published numbers?
Plan `misty-painting-summit`, public-release version, approved in plan mode on 2026-11-25.

**Setup.**
- Lane: quotable verification (the README cites it); registration in the runner header, committed before the run (0784830).
- The runner clones github.com/kylevirtuous1211/virtualization_final_project at e344823 into `outputs/reproduce/G17/clone` and runs, inside it, `STREAMSPLAT_IMAGE=streamsplat:g17 TEXLIVE_IMAGE=texlive-report:g17 DOCKER_BUILD_ARGS="--no-cache --pull" ./reproduce.sh setup build smoke report`.
- Controls: G16's step 0 (11.64 and 15.71 updates/s, ratio 1.350); G8's per-window PSNR and depth maps; the committed `main.pdf`.
- Known before the run: `reproduce.sh setup` on this machine (every file verified) and a smoke run on this machine with the existing image (PASS; a development test, not a result).
- Run 2026-11-25 14:30:30-14:50:00Z; setup 718 s, build 452 s.

**Command.**
```
bash experiments/reproduce/run_G17_fresh-clone-smoke.sh e344823a12c673b88b13864fdca0b0cc013b10de
cat outputs/reproduce/G17/steps.txt; grep -E '^(ok|fetching)' outputs/reproduce/G17/setup.log; grep -n 'cannot download' outputs/reproduce/G17/build.log
for i in 5d686e9 g17; do docker run --rm --network none --entrypoint cat streamsplat:$i /opt/freeze.txt > /tmp/freeze_$i.txt; done; diff /tmp/freeze_5d686e9.txt /tmp/freeze_g17.txt   # by hand, after the run
```

**Result.**
- `setup` exited 0. It cloned StreamSplat at 5d686e9 and fetched `streamsplat.safetensors` (Google Drive), `depth_anything_v2_vitl.pth` (Hugging Face), `kitti360.mp4` and the DAVIS zip afresh; every sha256 matched. The three torch hub weights were already in `~/.cache/torch` and were verified there.
- `build` exited 1. The StreamSplat image built first with `--no-cache --pull` (`streamsplat:g17`, sha256:5974afed6a09), and its `/opt/freeze.txt` equals the G16 image's in all 154 packages (checked by hand after the run).
- The TeX image then failed: `tlmgr install sttools breakurl` could not download `texlive.tlpdb.sha512` from the CTAN mirror `ctan.mirror.twds.com.tw`.
- Two `--no-cache` rebuilds of the same Dockerfile, minutes later, succeeded, so the mirror failure was transient. A reproduction step that needs a live CTAN mirror is still fragile, and it will break for good once TeX Live 2026 is frozen.
- `smoke`, `report`, the torch hub URL check and `metrics.json` did not run, because the runner stops on a failed build.

**Against the predictions registered in the runner header.**
- P1 every download matches its sha256, StreamSplat at 5d686e9, no login: **holds** for everything this run fetched; the torch hub URLs were not tested by the run.
- P2 the `--no-cache --pull` build succeeds and the freeze differs at most in jaxtyping: **refuted** by the TeX image; the StreamSplat image's freeze is identical.
- P3-P5: not tested.

**Cost.**
20 min wall clock, no GPU time, about 2.9 GB downloaded; the lab's own machine, no charge.

**Fix.**
208f59f ships `flushend.sty` and `breakurl.sty` (LPPL) beside the report, and the TeX Dockerfile is the pinned base image alone, so the build downloads nothing from CTAN.
With that image the report rebuilds byte-identical to the committed PDF.
G18 reruns this registration unchanged on the fixed commit.

**What it overturns.**
- No measured number.
- Correction found while building `results/tables.md`: G13's "1.02x at batch 4" (its title and table) is 1.01x. The ratio of the means is 11.205 / 11.04 = 1.0147, as G13's own "+1.5%" says. The report's Table 3 gives 1.01.

---

## G18 - From a fresh clone of the public repository, reproduce.sh gives G16's throughput within 3.0%, G8's quality windows bitwise, and the report byte for byte

**Question.**
G17's question, rerun after 208f59f removed the TeX build's CTAN download: does a fresh clone of the public repository, set up only by `reproduce.sh`, give the published numbers?

**Setup.**
- Lane: quotable verification; G17's registration unchanged, in the runner header (236120d), committed and pushed before the run.
- The runner clones github.com/kylevirtuous1211/virtualization_final_project at 236120d into `outputs/reproduce/G18/clone` and runs `STREAMSPLAT_IMAGE=streamsplat:g18 TEXLIVE_IMAGE=texlive-report:g18 DOCKER_BUILD_ARGS="--no-cache --pull" ./reproduce.sh setup build smoke report` inside it.
- `smoke` is G16's step 0 for `fast` and `depthbf16` (2 runs each, 20 updates after 3 warm-ups), then G8's full-precision depth maps and evaluation on the 2 shortest val sequences, car-shadow and judo.
- Known before the run: G17, and a PASS of `smoke` on this machine with the existing image (a development test).
- Run 2026-11-25 14:53:49-15:18:46Z on the RTX 6000 Ada, driver 595.91.07; images streamsplat:g18 sha256:e669696b5faf and texlive-report:g18 sha256:f534be1e15b6.

**Command.**
```
bash experiments/reproduce/run_G18_fresh-clone-smoke-rerun.sh 236120d7b06ec11f0d6251682fe34ed1a2a9ce33
python3 -c 'import json; m=json.load(open("outputs/reproduce/G18/metrics.json")); print(m["steps"], m["predictions_hold"]); print(m["smoke"]["throughput"], m["smoke"]["ratio"], m["smoke"]["quality"]); print(m["depth_maps"], m["pdf"], m["freeze_differs"])'
```

**Result.**
- Every step exited 0: setup 698 s (4 files fetched afresh, every sha256 matched), build 470 s, smoke 324 s, report 5 s.
- The three torch hub URLs, downloaded again into `hub_check`, match their sha256.
- The new StreamSplat image's `/opt/freeze.txt` equals the G16 image's in every package.

| | G18 (fresh clone) | Published (G16) | Change |
|---|---|---|---|
| `fast` back to back, updates/s | 11.29 | 11.64 | -3.0% |
| `depthbf16` back to back, updates/s | 15.25 | 15.71 | -2.9% |
| ratio | 1.351 | 1.350 | +0.1% |

- Quality: all 64 windows of car-shadow and judo equal G8's bitwise (largest change 0.0 dB), and all 74 fp32 depth maps of the two sequences equal G8's byte for byte (40 and 34).
- The report rebuilt from `results/` equals the committed `main.pdf` byte for byte, so its text is equal too.

**Against the predictions registered in the runner header.**
- P1 downloads match, StreamSplat at 5d686e9, no login: **holds**.
- P2 the `--no-cache --pull` build succeeds, freeze differs at most in jaxtyping: **holds** (no difference at all).
- P3 each arm within 5% of G16 and the ratio within 5% of 1.350: **holds** (-3.0%, -2.9%, +0.1%).
- P4 the shortest sequence's depth maps byte-equal to G8's and the windows bitwise equal: **holds**, for both sequences.
- P5 the rebuilt PDF has the committed PDF's text: **holds**, byte for byte.

**Cost.**
25 min wall clock, about 5 GPU minutes, about 2.9 GB downloaded; the lab's own machine, no charge.

**What it overturns.**
- G17's refuted P2 (the TeX image failed on a CTAN mirror): with 208f59f both images build from a fresh clone.
- No measured number is overturned. Both arms ran about 3% below G16, inside the drift between experiments that the report already states (about 7% for `fast` at saturation between G15 and G16); the ratio, the comparison the report rests on, matches to 0.1%.

---

## G19 - Past capacity, admission control keeps every admitted user within the SLO at up to 24 offered users (12-14 admitted, worst p95 0.07-0.42 s), latest-wins bounds the latency at about 1.05 s by dropping up to 37% of keyframes, and FIFO's p95 grows to 22.7 s

**Question.**
Issue #4. Past capacity, G16's server (FIFO, OptD) queues without bound (p95 3.6-8.5 s at N = 16 and 17).
Do admission control and latest-wins keep the users the server serves within the SLO, and what do they cost in rejected users, dropped keyframes and freshness?
Registered in plan mode, approved 2026-11-29.

**Setup.**
- Lane: exploratory; registration in the runner header (4bab1a8), as approved in plan mode; the header lists what was known when it was written (G16; a queueing simulation of the four arms, not a result) and the policy check and dry run that came before it.
- `bench/capacity.py` `serve()` gains two switches (4bab1a8); with neither it is G16's loop:
  - `--admission`: a user joins at its first release and is admitted only if (admitted + 1) / period <= `--admission-margin` (0.89, G16's capacity boundary) x the throughput the server measures (the median warm-up update, then an EWMA of each update's service); a rejected user stays out for the run.
  - `--latest-wins`: a served user gets its newest released keyframe; the older unserved ones are dropped, and the update pairs the newest with the last served keyframe. Keyframes still waiting when the schedule ends are dropped too, so every keyframe is served or dropped once.
- `summarise()`: a dropped keyframe counts as handled (served + dropped >= expected); a rejected user has no SLO; new per-user fields `rejected`, `dropped`, `age_mean`, `age_p95` (freshness: the age of the newest keyframe whose update has finished, sampled every 0.05 s from 5 s after the user's first release to the end of its schedule).
- Four arms, all G16's OptD server (`--batch 1 --cache --bf16 --nosync --no-checkpointing --graphs --depth-bf16`, compile off): `fifo` (no switch, the matched control), `admission`, `latest` (`--latest-wins`), `both`.
- Bug checks, exit 3 on failure: `probes/serve_policy_check.py` (no GPU: `serve()` with a fake 1/15.7 s update for 20 users, every arm; each keyframe served or dropped once, latest-wins serves the newest, the clip advances one frame per keyframe, the admitted users are the first k ranks with k the rule's); every timed run's ready lines carry its arm's switches. The runner refuses to start with locked clocks; G16 ran at the card's default clocks.
- Step 0: N = batch = 1 back to back (`--period 0 --max-updates 20 --warmup 3`), 2 repeats.
- Step 1: G16's 1 Hz protocol (period 1 s, phases evenly staggered, 60 s, 3 warm-ups; SLO p95 <= 1.0 s), N in 14 16 18 20 22 24, the four arms interleaved per N and repeat, 2 repeats, every point run (no stopping rule: the question is the overloaded regime). The unit is the run (n = 2 per point); numbers are per repeat.
- Deviations from the registration, both before or outside any timed number:
  - 0fe4821: the clock guard read one idle sample, which nvidia-smi's own query lifts (240-1830 MHz at idle), and stopped the first start before any run; it now takes the lowest of 10 samples.
  - 736aed5: the new keyframe index divided by the period, so the two step-0 runs (`--period 0`) crashed with no update. The fix touches only `--period 0` (and makes the two switches require a period); it was swapped in atomically while the sweep ran, which uses period 1 and so runs the same code before and after. The crashed step-0 runs are in `_redo/`; step 0 was rerun after the sweep.
- Run 2026-11-29 10:57:38-12:32:23Z on the RTX 6000 Ada, driver 595.91.07, default clocks (idle 240 MHz, max 3105 MHz), image `streamsplat:5d686e9` rebuilt from `docker/streamsplat/Dockerfile` (154 packages, as G17's); 50 runs, the first sweep run at 0fe4821, the rest at 736aed5; `foreign_procs` is empty in every run, none redone or aborted. The runs' `meta.json` record 8bfe781 and 3ad2282, the same trees as 0fe4821 and 736aed5 before the commits were re-authored for the push.

**Command.**
```
bash experiments/capacity/run_G19_admission-latest-wins.sh           # policy check, step 0, sweep; resumable
bash experiments/capacity/run_G19_admission-latest-wins.sh metrics   # re-derives outputs/capacity/G19/metrics.json and prints the table below
```

**Result.**
The policy check passed (20 users at 15.7 updates/s: `fifo` handled 189 of 240 keyframes, `admission` admitted 13, `latest` dropped 60 of 240); every run's ready lines carried its arm's switches.

Step 0: 15.75 and 15.47 updates/s (service p50 62.3 and 61.7 ms, depth 28.2 and 27.2 ms), mean 15.61, 0.6% below G16's 15.71.

The sweep, per repeat (r1, r2); p95 and age over the served (admitted) users:

| N | arm | pass | admitted / rejected | worst p95 (s) | dropped share | mean age (s) | updates/s |
|---|---|---|---|---|---|---|---|
| 14 | `fifo` | 2/2 | 14, 14 / 0, 0 | 0.073, 0.076 | 0 | 0.57, 0.57 | 14.0, 14.0 |
| | `admission` | 2/2 | 14, 13 / 0, 1 | 0.076, 0.072 | 0 | 0.57, 0.57 | 14.0, 13.0 |
| | `latest` | 2/2 | 14, 14 / 0, 0 | 0.074, 0.073 | 0 | 0.57, 0.57 | 14.0, 14.0 |
| | `both` | 2/2 | 13, 14 / 1, 0 | 0.073, 0.079 | 0 | 0.57, 0.58 | 13.0, 14.0 |
| 16 | `fifo` | 0/2 | 16, 16 / 0, 0 | 3.42, 4.22 | 0 | 2.30, 2.82 | 15.1, 14.9 |
| | `admission` | 2/2 | 13, 14 / 3, 2 | 0.129, 0.141 | 0 | 0.58, 0.59 | 13.0, 14.0 |
| | `latest` | 0/2 | 16, 16 / 0, 0 | 1.044, 1.027 | 0.050, 0.050 | 1.07, 1.10 | 15.0, 15.1 |
| | `both` | 2/2 | 13, 13 / 3, 3 | 0.139, 0.166 | 0 | 0.59, 0.59 | 13.0, 13.0 |
| 18 | `fifo` | 0/2 | 18, 18 / 0, 0 | 10.07, 9.82 | 0 | 6.07, 5.86 | 14.9, 15.0 |
| | `admission` | 2/2 | 13, 12 / 5, 6 | 0.213, 0.217 | 0 | 0.62, 0.62 | 13.0, 12.0 |
| | `latest` | 0/2 | 18, 18 / 0, 0 | 1.051, 1.054 | 0.154, 0.158 | 1.18, 1.18 | 15.0, 15.0 |
| | `both` | 2/2 | 14, 13 / 4, 5 | 0.232, 0.230 | 0 | 0.63, 0.62 | 14.0, 13.0 |
| 20 | `fifo` | 0/2 | 20, 20 / 0, 0 | 15.00, 14.84 | 0 | 8.77, 8.73 | 14.9, 15.0 |
| | `admission` | 2/2 | 14, 14 / 6, 6 | 0.295, 0.324 | 0 | 0.67, 0.68 | 14.0, 14.0 |
| | `latest` | 0/2 | 20, 20 / 0, 0 | 1.055, 1.055 | 0.250, 0.237 | 1.24, 1.23 | 14.8, 15.0 |
| | `both` | 2/2 | 14, 13 / 6, 7 | 0.316, 0.289 | 0 | 0.67, 0.66 | 14.0, 13.0 |
| 22 | `fifo` | 0/2 | 22, 22 / 0, 0 | 19.06, 19.05 | 0 | 11.08, 11.10 | 14.8, 14.9 |
| | `admission` | 2/2 | 13, 13 / 9, 9 | 0.328, 0.316 | 0 | 0.68, 0.68 | 13.0, 13.0 |
| | `latest` | 0/2 | 22, 22 / 0, 0 | 1.049, 1.051 | 0.317, 0.305 | 1.31, 1.30 | 14.9, 15.1 |
| | `both` | 2/2 | 13, 13 / 9, 9 | 0.364, 0.321 | 0 | 0.69, 0.68 | 13.0, 13.0 |
| 24 | `fifo` | 0/2 | 24, 24 / 0, 0 | 22.72, 22.14 | 0 | 13.04, 12.74 | 14.9, 15.0 |
| | `admission` | 2/2 | 13, 14 / 11, 10 | 0.381, 0.416 | 0 | 0.71, 0.72 | 13.0, 14.0 |
| | `latest` | 0/2 | 24, 24 / 0, 0 | 1.061, 1.061 | 0.367, 0.367 | 1.37, 1.37 | 15.0, 14.9 |
| | `both` | 2/2 | 13, 13 / 11, 11 | 0.410, 0.380 | 0 | 0.71, 0.70 | 13.0, 13.0 |

- **FIFO** reproduces G16 at N = 14 (p95 0.073-0.076 s) and N = 16 (3.4-4.2 s against G16's 3.6-4.5 s); past capacity the worst p95 grows about 2.3 s per added user, to 22.7 s at N = 24, and each user gets 37-38 of 60 updates.
- **Admission** admits 12-14 users at every N; every admitted user meets the SLO at every N.
  The throughput the server measured at the first join was 14.3-16.2 updates/s, which the 0.89 rule turns into 12-14 users; at N = 14, where G16 and `fifo` serve 14, it rejected one user in 2 of 4 runs (`admission` r2, `both` r1).
  The worst admitted p95 rises with N, 0.07 s at N = 14 to 0.38-0.42 s at N = 24, although the admitted count does not: the admitted users are the first ranks, whose phases crowd into the first 13/N of each second.
  The GPU then runs 12-14 updates/s against FIFO's 14.8-15.1.
- **Latest-wins** admits everyone and keeps the server at FIFO's 14.8-15.1 updates/s; it drops 5% of keyframes at N = 16 and 37% at N = 24.
  The worst p95 over served keyframes is 1.027-1.061 s at every N >= 16, flat in N (+0.03 s from 16 to 24): a served keyframe is at most about one period old plus one update. So it misses the 1 s SLO by 3-6% at every overloaded N while FIFO misses it by 3-23x.
- **Both** behaves as admission: no keyframe was dropped in any run, and its worst p95 is within 0.03 s of admission's at every N (mean of the 2 repeats).
- **Freshness** at N = 24 (mean age of the newest finished keyframe): `fifo` 12.7-13.0 s, `latest` 1.37 s, `admission` 0.71-0.72 s, `both` 0.70-0.71 s; at N = 14 every arm 0.57 s, which 1 Hz keyframes bound from below at about 0.5 s.
- **Memory**: whole-GPU memory is the same in every arm at equal N (4,854 MiB at N = 14, 5,100 MiB at N = 24).
- Service p50 under load, at N = 14 and 24: 62.0-65.2 ms in every arm (`fifo` 62.0-63.9 ms at N = 14, 65.0-65.2 at N = 24).

**Null.**
The matched control `fifo`, G16's loop on the same code and image, interleaved with the other arms at every N and repeat; it reproduces G16 (15.61 against 15.71 updates/s back to back; N = 14 passes, N = 16 at p95 3.4-4.2 s against 3.6-4.5 s).

**Against the predictions registered in the runner header.**
- P1 step 0 15.0-16.5 updates/s: **holds** (15.75, 15.47).
- P2 `fifo` passes N = 14 twice and fails every N >= 16, p95 2-7 s at 16 and 18-26 s at 24, refuted if it passes any N >= 16: **holds** (3.42, 4.22; 22.72, 22.14).
- P3 `admission` admits 12-14 at every N, every admitted user meets the SLO, worst p95 0.06-0.2 s at N = 14-16 and 0.25-0.5 s at 24, refuted if an admitted user misses the SLO or admitted is outside 11-15: **holds** (12-14; all pass; 0.072-0.141 s; 0.381, 0.416 s).
- P4 `latest` admits all, drops 2-12% at N = 16 and 30-42% at 24, worst p95 0.95-1.15 s at every N >= 16, refuted if p95 > 2 s or it rises > 0.3 s from 16 to 24: **holds** (5.0%; 36.7%; 1.027-1.061 s; +0.03 s).
- P5 `both` as `admission`, dropped <= 1%, worst p95 within 0.1 s, refuted if dropped > 5%: **holds** (0%; within 0.03 s).
- P6 mean age at N = 24: `fifo` 9-15 s, `latest` 1.0-1.6 s, `admission` and `both` 0.55-0.85 s, refuted if `latest` > 2 s: **holds** (12.7-13.0, 1.37, 0.70-0.72).
- P7 whole-GPU memory at equal N within 0.3 GB across arms: **holds** (equal).

**Cost.**
95 min wall clock (10:57-12:32Z): the policy check about 1.5 min, the sweep about 92 min, step 0 rerun 2 min; 50 timed runs kept, 2 crashed step-0 runs set aside; the lab's own GPU, no charge.

**What it overturns.**
No earlier entry is refuted.
The capacity rule of the report (0.89 x the back-to-back rate) works as an online admission rule, but with its margin and the run-to-run spread of the measured rate it admits 12-14 users, so it sometimes rejects the 14th user G16 serves.
With 1 Hz keyframes, latest-wins alone cannot meet a 1 s p95: its served latency settles at one period plus one update.
`both` is the configuration carried forward: in this protocol latest-wins never fires once admission holds the load, so it costs nothing here; whether it helps under bursts is #5's question.

---

## G20 - Streaming every update to its user costs 2 users of capacity at 1 Hz (15 to 13) in every format, fp32, fp16 or q8, while q8 is a third of fp32's 6.49 MB and changes keyframe PSNR by 0.005 dB

**Question.**
Issue #2. Every update's Gaussians stayed on the GPU; the server only recorded times.
How large is an update on the wire in each format, what does each format cost in image quality, and how much capacity does serializing and sending every update cost at G16's 1 Hz protocol?
Registered in plan mode, approved 2026-11-29.

**Setup.**
- Lane: exploratory; registration in the runner header (5185f07), as approved in plan mode; the header lists what was known when it was written (G16, G19; the update's fields) and the format check, a 2-update smoke run of step A and a dry run that came before it.
- Branch `feat/stream-updates` on top of G19's (both change `serve()`).
- `bench/update_format.py` defines one update as one message, SSU1 (`docs/update-format.md`): magic, a JSON header, then `xyz` [N,2,3], `rot` [N,2,4], `scale` [N,2], `opacity` [N,3], `rgb` [N,3]; `fp32`, `fp16`, or `q8` (per channel `min` and `step`; `xyz` uint16, the rest uint8). The encoder runs on the GPU and copies the payload to the host once.
- `bench/capacity.py --stream <format>`: after each update the server thread encodes it (its time counts against capacity: the next update waits for it) and hands it to a WebSocket server thread (`websockets` 12.0, already in the image), one connection per user on 127.0.0.1; the viewers (`bench/stream_client.py`) run in the server's container and log each receive time. With `--stream`, the SLO holds on delivery (receive time minus release, p95 <= 1 s, every update delivered). `--record-users K` saves users 0..K-1's updates as `.ssu` files.
- Four arms, all G16's OptD server (`--batch 1 --cache --bf16 --nosync --no-checkpointing --graphs --depth-bf16`, compile off): `off` (G16's, the matched control), `fp32`, `fp16`, `q8`.
- Bug checks, exit 3 on failure: `probes/update_format_check.py` (no GPU: round trips within each format's precision, alignment for JavaScript typed arrays, 2 users x 3 updates over the transport, the recorded files equal the bytes sent); every timed run's ready lines carry its arm. G19's policy check still passes on this code.
- Step A (`experiments/streaming/format_quality.py`): the clip's 63 updates (pairs (i, i+1)), each encoded, decoded and rendered with StreamSplat's renderer at t = 0, 0.5, 1; the unit is the update (n = 63, one clip).
- Step 0: N = batch = 1 back to back, arms interleaved, 2 repeats. Step 1: G16's 1 Hz protocol, N in 12..16, arms interleaved per N and repeat, 2 repeats, G2's stopping rule per arm; capacity = the largest N where both repeats pass. Step 2: recordings for the viewer (#3, #8), not measurements.
- Run 2026-11-29 13:14-14:30Z at 5185f07 (every `meta.json`), default clocks, nothing redone or aborted, `foreign_procs` empty in all 44 runs.

**Command.**
```
bash experiments/streaming/run_G20_stream-updates.sh           # format check, step A, step 0, sweep, recordings; resumable
bash experiments/streaming/run_G20_stream-updates.sh metrics   # re-derives outputs/streaming/G20/metrics.json and prints the numbers below
```

**Result.**
The format check passed; every run's ready lines carried its arm.

Step A, mean over the 63 updates (fp32's keyframe PSNR against the input frames: 33.67 dB):

| format | bytes | encode (ms) | decode (ms) | PSNR against fp32's render at t = 0, 0.5, 1 (dB); minimum | keyframe PSNR change (dB); worst update |
|---|---|---|---|---|---|
| `fp32` | 6,488,584 | 1.90 | 1.19 | - | 0 |
| `fp16` | 3,244,544 | 1.40 | 3.63 | 55.6, 59.8, 55.6; 53.5 | -0.031; -0.045 |
| `q8` | 2,065,599 | 1.84 | 5.89 | 63.1, 63.9, 63.1; 60.6 | -0.005; -0.007 |

`q8` is closer to `fp32` than `fp16` is: its positions are 16-bit over each update's own range (a step of about 3e-5), finer than fp16 near 1 (about 5e-4).

Step 0, back to back: `off` 15.62 and 15.51 updates/s; `fp32` 13.93, 13.45 (0.879x); `fp16` 14.29, 14.17 (0.914x); `q8` 13.82, 14.08 (0.896x); serialization p50 1.5-2.9 ms.

The sweep:

| N | `off` pass; worst p95 (s) | `fp32` pass; worst delivery p95 (s) | `fp16` | `q8` | service p50 (ms), `off` / `fp32` / `fp16` / `q8` |
|---|---|---|---|---|---|
| 12 | 2/2; 0.070, 0.071 | 2/2; 0.087, 0.084 | 2/2; 0.080, 0.077 | 2/2; 0.078, 0.076 | 59-62 / 60-62 / 60 / 60-62 |
| 13 | 2/2; 0.071, 0.072 | 2/2; 0.092, 0.089 | 2/2; 0.081, 0.080 | 2/2; 0.078, 0.081 | 62 / 69 / 63-64 / 63 |
| 14 | 2/2; 0.092, 0.076 | 0/2; 2.05, 2.04 (58/60) | 0/2; 1.71, 1.60 (59/60) | 0/2; 2.16, 1.54 (58, 59/60) | 64 / 71 / 71 / 71 |
| 15 | 2/2; 0.491, 0.238 | 0/2; 6.04, 5.84 | 0/2; 5.13, 5.27 | 0/2; 5.38, 5.50 | 65 / 71 / 71 / 71 |
| 16 | 0/2; 3.41, 3.83 | not run | not run | not run | 65 / - |

- **Capacity: `off` 15, `fp32`, `fp16` and `q8` 13.**
  `off` passes N = 15 in both repeats here; G16 passed it in 1 of 2 (capacity 14), so the control sits at the boundary G16 measured.
- **The cost does not depend on the format.** From N = 14 on, every streaming arm's median service is 71 ms against `off`'s 64-65 ms, the same for 6.49 MB (`fp32`) and 2.07 MB (`q8`) messages, while serialization takes 1.5-2.2 ms.
  So about 5 ms per update is lost outside the encoder; at N = 12 and 13, when the GPU has idle gaps, the loss is 0-1 ms for `fp16` and `q8` (6-7 ms for `fp32` at 13).
  The cause was not tested; the sender thread shares the server's Python process (and its GIL) and the viewers its container's CPUs.
- **Delivery** adds 6-15 ms to the server's p95 at N = 12 (`q8` 6-8, `fp16` 6-9, `fp32` 14-15 ms).
- **Bandwidth**, a calculation, not a measurement: 13 users at 1 Hz need 27 MB/s (215 Mbit/s) in `q8` and 84 MB/s (675 Mbit/s) in `fp32`.
- **Memory**: whole-GPU memory is the same in every arm at equal N (4,850-4,858 MiB).
- **Recordings** (`outputs/streaming/G20/record/`, 660 MB, untracked): `q8` 240 files for 4 users x 60 s, mean 2,065,659 bytes; `fp16` 60 files for user 0, mean 3,244,608 bytes; every file decodes.

**Null.**
The matched control `off`, G16's server on the same code, interleaved at every N and repeat; back to back it runs 15.57 updates/s against G16's 15.71 and G19's 15.61.

**Against the predictions registered in the runner header.**
- P1 bytes 6.49, 3.24, 2.07 MB, each ±0.1%: **holds for `fp32` and `fp16`; `q8` is 2.066 MB, 0.2% below the registered value**, a rounding of the registered number, not of the format.
- P2 encode `fp32` 2-8, `fp16` and `q8` 1-5 ms, decode 1-10 ms, reported only: `fp32` 1.90 ms, below its range; the others inside.
- P3 renders >= 45 dB against `fp32` at every t, keyframe PSNR within 0.05 dB, refuted if a drop > 0.2 dB: **holds** (minimum 53.5 dB; -0.031 and -0.005 dB).
- P4 step 0 `fp16` and `q8` 0.90-0.98x `off`, `fp32` 0.85-0.96x, refuted if `q8` < 0.85x: **holds for `fp16` and `fp32`; `q8` 0.896x, just below its range, not refuted.**
- P5 capacity `off` 14 (13-14), `q8` 14 (13-14), `fp16` 13-14, `fp32` 13 (12-14), refuted if `q8`'s is below `off`'s minus 1: **refuted** (`off` 15, `q8` 13); `fp16` and `fp32` inside their ranges.
- P6 at N = 12, delivery p95 minus server p95 `q8` and `fp16` <= 50 ms, `fp32` <= 80 ms, refuted if `q8` > 150 ms: **holds** (6-8, 6-9, 14-15 ms).
- P7 240 `q8` files of about 2.07 MB and 60 `fp16` of about 3.24 MB, all decoding: **holds**.

**Cost.**
76 min wall clock (13:14-14:30Z): step A 1 min, step 0 4 min, sweep 66 min (34 runs), recordings 3 min; 44 timed runs, none redone; the lab's own GPU, no charge.

**What it overturns.**
- The registration's expectation that a smaller format keeps capacity: the bytes are not what costs capacity on this machine; about 5 ms per update outside the encoder is, in every format.
- No earlier entry is refuted. `off` passing N = 15 in both repeats (G16: 1 of 2) moves no conclusion: G16's capacity of 14 was one repeat short at 15.
`q8` is the format carried forward (a third of `fp32`, no visible change); the next step is to take the send path out of the server's loop and measure whether capacity returns.

---

## G22 - Keeping the input frames in page-locked memory gives back the 2 users that streaming cost: `q8` streaming serves 15 at 1 Hz with pinned frames against 13 without, as many as not streaming at all

**Question.**
Follow-up of G20 (issue #2). Streaming every update cost 2 users of capacity in every format; the median service rose from 64-65 to 71 ms while serialization took 1.5-2.2 ms.
Where do the other ms go, and does keeping the input frames in page-locked memory give the capacity back?
Registered in plan mode, approved 2026-11-29.

**Setup.**
- Lane: exploratory; registration in the runner header (41a99c9), as approved in plan mode, with the diagnostics below written into it before the run.
- Diagnostics before the registration (back to back at N = 1, scripts in `outputs/scratch`, not results):
  - a sender process with a shared-memory ring and a 0.5 ms GIL switch interval (both at d4ce84f, removed in 41a99c9) did not help: 13.88 and 14.03 updates/s against 13.95 for G20's sender thread and 15.99 without streaming;
  - encoding without sending did not slow the next update (62-64 ms); sending did, from a thread or from another process alike (62.5-63.5 to 69.1-69.4 ms);
  - the loss was in the depth stage, and in it in `upload_keyframes`: the pageable host-to-device copy of the keyframe's pixels took 0.95-1.3 ms without sending and 9.6-9.9 ms while sending, the depth graph 26.3-26.4 ms either way; with pinned frames the copy took 0.20 ms, 0.53-0.55 ms while sending.
- `bench/capacity.py --pinned-inputs` (41a99c9): the clip's frames are pinned once, as a server would receive frames into pinned buffers, and `upload_keyframes` copies each with `non_blocking=True` and stacks them on the GPU; the values are the same.
- Four arms, all G16's OptD server: `off` (the matched control), `pinned` (`--pinned-inputs`), `q8` (`--stream q8`, G20's), `q8pinned` (both).
- Bug checks, exit 3 on failure: `probes/pinned_upload_check.py` (GPU, no model: pinned and pageable uploads bitwise equal for 1 and 3 frames); G20's `probes/update_format_check.py`; every timed run's ready lines carry its arm's `--stream` and `--pinned-inputs`.
- Step 0: N = batch = 1 back to back, arms interleaved, 2 repeats. Step 1: G16's 1 Hz protocol (SLO on delivery for the streaming arms, as G20), N in 13..17, arms interleaved per N and repeat, 2 repeats, G2's stopping rule per arm.
- Run 2026-11-29 14:47-16:02Z at 41a99c9 (every `meta.json`), default clocks, 44 runs, none redone or aborted, `foreign_procs` empty in all.

**Command.**
```
bash experiments/streaming/run_G22_pinned-inputs.sh           # bug checks, step 0, sweep; resumable
bash experiments/streaming/run_G22_pinned-inputs.sh metrics   # re-derives outputs/streaming/G22/metrics.json and prints the numbers below
```

**Result.**
Both bug checks passed; every run's ready lines carried its arm.

Step 0, back to back (r1, r2):

| arm | updates/s | service p50 (ms) | depth stage p50 (ms, upload included) |
|---|---|---|---|
| `off` | 15.53, 14.98 | 62.1, 64.9 | 27.8, 30.4 |
| `pinned` | 16.63, 16.65 (1.091x `off`) | 59.7, 59.6 | 25.7, 25.6 |
| `q8` | 13.92, 14.30 (0.925x `off`) | 69.0, 68.6 | 35.5, 35.6 |
| `q8pinned` | 15.87, 15.78 (0.951x `pinned`, 1.038x `off`) | 60.3, 60.2 | 26.5, 26.6 |

The sweep (worst user's p95 in s, on delivery for the streaming arms; service and depth stage p50 in ms):

| N | `off` | `pinned` | `q8` | `q8pinned` |
|---|---|---|---|---|
| 13 | 2/2; 0.073, 0.073; 62.3; 28.4 | 2/2; 0.062, 0.062; 60.1; 25.9 | 2/2; 0.078, 0.081; 63.3; 29.2 | 2/2; 0.073, 0.068; 60.3; 26.1 |
| 14 | 2/2; 0.075, 0.074; 64.0; 29.4 | 2/2; 0.064, 0.064; 61.0; 27.0 | 0/2; 1.84, 1.81 (59/60); 70.8; 36.3 | 2/2; 0.070, 0.071; 61.5; 27.2 |
| 15 | 2/2; 0.173, 0.282; 64.9; 29.6 | 2/2; 0.065, 0.065; 62.8; 27.6 | 0/2; 5.25, 5.37; 70.6; 36.3 | 2/2; 0.092, 0.150; 62.8; 27.7 |
| 16 | 0/2; 3.61, 3.29 (57/60); 64.9; 29.3 | 0/2; 1.27, 1.28 (59/60); 63.6; 28.0 | not run | 0/2; 3.30, 3.38 (57/60); 63.4; 28.2 |
| 17 | 0/2; 7.07, 7.10; 65.3; 29.6 | 0/2; 5.14, 4.99; 64.0; 28.3 | not run | 0/2; 6.65, 6.64; 63.4; 28.1 |

- **Capacity: `off` 15, `pinned` 15, `q8` 13, `q8pinned` 15.** Streaming with pinned frames serves as many users as not streaming.
- **The mechanism**: at N = 14, `q8`'s depth stage is 36.3 ms against `off`'s 29.4 (+6.9 ms), `q8pinned`'s 27.2 against `pinned`'s 27.0 (+0.2 ms); the service follows (+6.8 and +0.5 ms). The extra time of G20 was the pageable upload.
- **Pinned frames help without streaming too**: 1.09x back to back, 2.5-3 ms less service under load, and p95 at N = 15 of 0.065 s against 0.17-0.28 s; `pinned` misses N = 16 narrowly (59/60 updates, p95 1.27 s), so the capacity stays 15 on this grid.
- `off`'s depth stage is already 2-3 ms above `pinned`'s at every N without any sending, so the pageable copy is slow under load in general, not only next to the sender; why a pageable copy slows down (to 9-10 ms for about 1.5 MB in the diagnostics) was not found: Nsight Systems is not installed on this machine.
- Delivery adds 5-10 ms to the server's p95 for `q8pinned` at N = 13.
- Whole-GPU memory is the same in every arm at equal N (4,852-4,972 MiB).

**Null.**
The matched control `off`, G16's server on the same code, interleaved at every N and repeat (capacity 15, as G20's `off`); and `q8` reproduces G20's `q8` (capacity 13; service 70.6-70.8 ms from N = 14 against G20's 70.4-71.0).

**Against the predictions registered in the runner header.**
- P1 step 0 `off` 15.0-16.5, `pinned` 1.00-1.04x `off`, `q8` 0.86-0.93x, `q8pinned` 0.95-1.00x `pinned`, refuted if `q8pinned` < 0.93x `pinned`: **holds** (15.26; `pinned` 1.091x, above its range, not refuted; 0.925x; 0.951x).
- P2 depth stage at step 0, `q8` 5-12 ms above `off`, `q8pinned` within 1.5 ms of `pinned`, refuted if more than 3 ms above: **holds** (+6.5 ms; +0.9 ms).
- P3 capacity `off` 14-15, `pinned` 14-16 and not below `off`, `q8` 13 (12-14), `q8pinned` equal to `pinned` or one less, refuted if below `pinned` minus 1 or not above `q8`: **holds** (15, 15, 13, 15).
- P4 service p50 at N = 14, `q8pinned` within 2 ms of `pinned`, refuted if more than 4 ms: **holds** (+0.5 ms).
- P5 delivery p95 minus server p95 at N = 13 for `q8pinned` <= 50 ms: **holds** (5-10 ms).

**Cost.**
75 min wall clock (14:47-16:02Z); 44 timed runs, none redone; the diagnostics before it about 15 GPU minutes; the lab's own GPU, no charge.

**What it overturns.**
- G20's reading that about 5 ms per update is lost "outside the encoder" to the sender: it is lost in the pageable upload of the next keyframe, and pinned frames remove it.
- The GIL reading of G20's open question (diagnostics above): a sender process did not help.
- No measured number of an earlier entry is refuted.
The configuration carried forward is OptD with `--pinned-inputs`, and `--stream q8` when streaming.

---

## G23 - A smaller Depth Anything V2 raises 1 Hz capacity from 15 to 20 (ViT-B) or 23 (ViT-S) at the same mean DAVIS PSNR; ViT-B moves fewer than 2% of windows by more than 0.5 dB, ViT-S 6.8%

**Question.**
Issue #6, step 1: a new knob for the per-user quality table.
With pinned frames (G22) the depth model is 25.6 ms of a 60 ms update.
How much faster is an update with Depth Anything V2 ViT-B or ViT-S instead of the released ViT-L, what does it cost in the authors' DAVIS 2017 val PSNR, and how many users does each serve at 1 Hz?
Registered in plan mode, approved 2026-11-30.

**Setup.**
- Lane: exploratory; registration in the runner header (aa424ba), as approved in plan mode; the header lists what was known when it was written (G16-G22; the user's own pre-G19 numbers from outside this repository, at a locked clock and with the user's own PSNR) and a dry run and a smoke run before it.
- `bench/capacity.py --depth-model vitl|vitb|vits` (aa424ba) builds StreamSplat's `DepthAnythingWrapper` with that size; `davis_eval.py depth --model` and `davis_bear.depth` make the DAVIS depth maps with it. The weights are the official Hugging Face files, added to `reproduce.sh` with their sha256 (Base CC BY-NC 4.0, Small Apache 2.0). StreamSplat was trained with ViT-L depth: ViT-B and ViT-S are inference-time swaps the model never saw.
- Three arms, all G22's configuration (OptD with `--pinned-inputs`): `vitl` (the matched control), `vitb`, `vits`.
- Bug checks, exit 3 on failure: ViT-L bf16 depth maps of judo made twice are byte-equal; every timed run's ready lines carry its arm's depth model; ViT-B's and ViT-S's maps differ from ViT-L's (positive control).
- Step 0: N = batch = 1 back to back, arms interleaved, 2 repeats.
- Step 1, quality (G16's protocol): bf16 depth maps of the 30 val sequences (1,999 frames) with each model; `eval --bf16` on all 1,849 val windows with each model's maps; `psnr_given` and `psnr_novel` paired per window against `vitl`; each model's maps against ViT-L's in levels of 0..255.
- Step 2: G16's 1 Hz protocol, N in 14..24 and 26, arms interleaved per N and repeat, 2 repeats, G2's stopping rule per arm.
- Run 2026-11-30 02:04-04:20Z at aa424ba (every `meta.json`), default clocks; 56 timed runs, none redone or aborted, `foreign_procs` empty in all.
- The DAVIS frames are a local copy linked at `third_party/data/davis/DAVIS` (30 val sequences, 1,999 frames, as G16's).

**Command.**
```
bash experiments/capacity/run_G23_depth-model-size.sh           # bug checks, step 0, quality, sweep; resumable
bash experiments/capacity/run_G23_depth-model-size.sh metrics   # re-derives outputs/capacity/G23/metrics.json and prints the numbers below
```

**Result.**
The bug checks passed: judo's ViT-L maps were byte-equal across two runs; every run's ready lines carried its arm; ViT-B's and ViT-S's maps differ from ViT-L's.

Step 0, back to back (r1, r2):

| arm | updates/s | service p50 (ms) | depth stage p50 (ms, upload included) |
|---|---|---|---|
| `vitl` | 16.73, 16.58 | 59.7, 59.8 | 25.7, 25.8 |
| `vitb` | 21.30, 21.21 (1.276x) | 46.5, 47.0 | 12.8, 13.0 (0.50x) |
| `vits` | 24.52, 24.67 (1.477x) | 40.3, 40.2 | 6.4, 6.3 (0.246x) |

Quality on the 1,849 val windows in 30 sequences (`vitl`: `psnr_given` 37.568, `psnr_novel` 23.749 dB, equal to G16's 37.568 and 23.749):

| arm | `psnr_given`: mean; change against `vitl` (mean; per window min to max; windows dropping > 0.5 dB) | `psnr_novel`: same columns | depth maps against ViT-L's: mean abs levels; equal pixels |
|---|---|---|---|
| `vitb` | 37.593; +0.026; -0.89 to +1.05; 0.3% | 23.748; -0.001; -2.86 to +4.76; 1.9% (36 windows) | 5.2; 17% |
| `vits` | 37.605; +0.037; -0.97 to +1.67; 1.0% | 23.726; -0.022; -3.63 to +5.40; 6.8% (125 windows) | 8.5; 12% |

- Per sequence, `vitb`'s mean `psnr_novel` change is within -0.08 to +0.20 dB in all 30; `vits`'s within -0.22 (india) to +0.22 dB (camel), with 4 sequences below -0.1 (india -0.22, shooting -0.15, car-shadow -0.13, gold-fish -0.11).
  The windows dropping > 0.5 dB are spread over sequences (`vits`: cows 24, camel 18, india 17, bike-packing 9, of 125), and windows also gain > 0.5 dB (`vits` 77, `vitb` 57, against 125 and 36 dropping): the smaller models move individual windows both ways more than they move the mean.

The sweep (worst user's p95 in s; service and depth stage p50 in ms, mean of the repeats):

| N | `vitl` | `vitb` | `vits` |
|---|---|---|---|
| 14 | 2/2; 0.064, 0.064; 61.1; 27.0 | 2/2; 0.046, 0.046; 45.0; 12.3 | 2/2; 0.040, 0.040; 39.2; 6.5 |
| 15 | 2/2; 0.066, 0.066; 62.9; 27.7 | 2/2; 0.047, 0.047; 45.5; 12.6 | 2/2; 0.040, 0.040; 39.3; 6.5 |
| 16 | 0/2; 1.59, 1.61 (59/60); 63.9; 28.3 | 2/2; 0.048, 0.049; 46.1; 12.9 | 2/2; 0.041, 0.043; 39.7; 6.6 |
| 17 | 0/2; 5.07, 5.06; 64.0; 28.3 | 2/2; 0.050, 0.050; 47.4; 14.0 | 2/2; 0.042, 0.042; 40.2; 6.8 |
| 18 | not run | 2/2; 0.050, 0.050; 48.0; 14.2 | 2/2; 0.042, 0.042; 40.7; 7.2 |
| 19 | | 2/2; 0.051, 0.051; 49.0; 14.4 | 2/2; 0.043, 0.043; 41.3; 7.4 |
| 20 | | 2/2; 0.222, 0.319; 49.5; 14.3 | 2/2; 0.044, 0.043; 41.7; 7.4 |
| 21 | | 0/2; 2.96, 3.02 (57/60); 49.8; 14.3 | 2/2; 0.044, 0.044; 42.3; 7.4 |
| 22 | | 0/2; 5.43, 5.52; 49.7; 14.3 | 2/2; 0.045, 0.045; 43.2; 7.5 |
| 23 | | not run | 2/2; 0.835, 0.950; 43.9; 7.4 |
| 24 | | | 0/2; 3.22, 3.10 (57/60); 43.8; 7.4 |
| 26 | | | 0/2; 7.36, 7.46; 43.8; 7.4 |

- **Capacity: `vitl` 15, `vitb` 20, `vits` 23** (both repeats; none at the grid's edge, no gap next to any).
  Each is 0.90, 0.94 and 0.94 of its arm's back-to-back rate (16.66, 21.26, 24.60 updates/s).
- Below capacity the worst p95 is 0.064-0.066 s (`vitl`), 0.046-0.051 s (`vitb`), 0.040-0.045 s (`vits`).
- Whole-GPU memory: `vitl` 4,854-4,972 MiB, `vitb` 3,334-3,550, `vits` 2,804-3,048 at the N each ran.

**Null.**
The matched control `vitl`, G22's configuration on the same code, interleaved at every step: back to back 16.66 updates/s against G22's `pinned` 16.64, capacity 15 as G22's, and DAVIS val PSNR equal to G16's to 3 decimals (37.568, 23.749).

**Against the predictions registered in the runner header.**
- P1 step 0 `vitl` 15.8-17.2, `vitb` 1.20-1.45x, `vits` 1.35-1.75x, refuted if `vits` <= `vitb` or `vitb` < 1.10x: **holds** (16.66; 1.276x; 1.477x).
- P2 depth stage `vitb` 0.40-0.65x, `vits` 0.15-0.40x: **holds** (0.50x; 0.246x).
- P3 mean change -0.15 to +0.10 dB and <= 3% of windows dropping > 0.5 dB, refuted if a mean drops > 0.3 dB or > 5% of windows drop > 0.5 dB: **holds for `vitb`** (+0.026, -0.001 dB; 0.3%, 1.9%); **refuted for `vits`** by `psnr_novel`'s windows (6.8% drop > 0.5 dB), though its means hold (+0.037, -0.022 dB).
- P4 depth maps `vitb` <= 8 levels, `vits` <= 12: **holds** (5.2, 8.5).
- P5 capacity `vitl` 15-16, `vitb` 17-20, `vits` 20-24, refuted if `vitb` <= `vitl` or `vits` <= `vitb`: **holds** (15, 20, 23).
- P6 capacity 0.86-0.96x the step-0 rate: **holds** (0.90, 0.94, 0.94).

**Cost.**
About 2 h 20 min wall clock: the bug checks before 02:04Z, step 0 02:04-02:10Z, depth maps 02:10-02:16Z, evaluations 02:16-02:49Z, sweep 02:49-04:20Z; 56 timed runs, none redone; the lab's own GPU, no charge.

**What it overturns.**
- The report's capacity of 14 at its quality: at the same mean DAVIS PSNR (within 0.03 dB), ViT-B serves 20 users and ViT-S 23; the depth model, not the StreamSplat model, was the cheapest place to cut.
- The registration's claim that ViT-S changes few windows: it moves 6.8% of the novel-frame windows down by more than 0.5 dB (and 4.2% up); ViT-B moves 1.9% down (3.1% up). For a per-user allocator, `vitb` is the safe step and `vits` the fast one whose per-scene effect varies.
- Same-view PSNR cannot see geometry: ViT-S's depth maps differ from ViT-L's by 8.5 levels on average; how much the reconstructed geometry moves was not measured here.

---

## G24 - At one keyframe per second the novel frames score 17.7 dB of the authors' PSNR, 5.9 dB below the report's 23.6 at 4.8 keyframes per second; each halving of the keyframe rate costs 2.56 dB, and ViT-S or ViT-B depth costs nothing at any rate

**Question.**
Issue #6: the quality side of the per-user knob table.
The report's quality (G8, G12, G16) is measured on keyframes 5 frames apart (about 4.8 per second at DAVIS's 24 fps), its capacity at one keyframe per user per second (24 frames apart).
How does the authors' DAVIS 2017 val PSNR change with the keyframe gap, for each depth model?
Registered in plan mode, approved 2026-11-30.

**Setup.**
- Lane: exploratory; registration in the runner header (a21ae5e), as approved in plan mode, written after G23's results (listed in the header) and before this run.
- `davis_eval.py eval --gap g` (a21ae5e): frames i and i+g are the model's two inputs and the 4 novel frames are i + round(k g / 5), k = 1..4, rendered at their true times. `SplatModel.forward` normalises the timestamps by the last one and its predictor reads only the first and last frames (`model/model_utils.py`), so the window is the authors' with wider spacing; g = 5 is G8's window exactly (offsets 0..5).
- No server runs and no new depth maps: G23's bf16 maps per model, and G23's windows at gap 5. `eval --bf16` on the 30 val sequences.
- Gaps 8, 12, 24 on all 30 sequences, 48 on the 24 sequences longer than 48 frames; `vitl` and `vits` at every gap, `vitb` at 24.
- The unit is the sequence: windows are averaged per sequence, then over sequences (so `vitl` at gap 5 is 23.608 dB here against G23's window mean 23.749). Model changes are paired per window at equal gaps.
- Bug check, exit 3 on failure: `eval --gap 5` on judo with G23's ViT-L maps reproduces G23's rows bit for bit.
- Run 2026-11-30 07:09-08:25Z at a21ae5e.

**Command.**
```
G23_DAVIS=<G23's outputs/capacity/G23/davis> bash experiments/capacity/run_G24_quality-vs-keyframe-gap.sh   # resumable
bash experiments/capacity/run_G24_quality-vs-keyframe-gap.sh metrics   # re-derives outputs/capacity/G24/metrics.json
```

**Result.**
The bug check passed: `--gap 5` reproduced G23's 29 judo rows bit for bit.

Mean over sequences (dB); the last two columns on the 24 sequences that every gap covers:

| model@gap | keyframes per second | windows | `psnr_given` | `psnr_novel` | `psnr_given`, 24 seq. | `psnr_novel`, 24 seq. |
|---|---|---|---|---|---|---|
| `vitl`@5 | 4.8 | 1,849 | 37.794 | 23.608 | 37.621 | 24.218 |
| `vitl`@8 | 3 | 1,759 | 37.761 | 21.343 | 37.606 | 21.897 |
| `vitl`@12 | 2 | 1,639 | 37.731 | 20.202 | 37.579 | 20.759 |
| `vitl`@24 | 1 | 1,279 | 37.719 | 17.687 | 37.530 | 18.138 |
| `vitl`@48 | 0.5 | 603 | - | - | 37.431 | 16.751 |
| `vits`@5 | 4.8 | 1,849 | 37.828 | 23.581 | 37.661 | 24.199 |
| `vits`@8 | 3 | 1,759 | 37.800 | 21.355 | 37.646 | 21.915 |
| `vits`@12 | 2 | 1,639 | 37.767 | 20.212 | 37.623 | 20.771 |
| `vits`@24 | 1 | 1,279 | 37.752 | 17.700 | 37.572 | 18.146 |
| `vits`@48 | 0.5 | 603 | - | - | 37.482 | 16.753 |
| `vitb`@24 | 1 | 1,279 | 37.732 | 17.694 | 37.553 | 18.144 |

- **The novel frames fall 2.56 dB per doubling of the gap** (per-sequence slope over gaps 5, 8, 12, 24, mean over 30 sequences; 1.44 to 3.59), strictly in all 30 sequences; from gap 24 to 48 a further 1.39 dB on the 24 long sequences.
- **At one keyframe per second, `psnr_novel` is 17.69 dB** (window mean 17.86) against 23.61 (23.75) at the report's gap 5: the report's quality and its capacity are 5.9 dB apart.
- **The keyframes themselves barely move**: `psnr_given` changes by -0.075 dB from gap 5 to 24.
- **The depth model costs nothing at any gap**: `vits` against `vitl`, paired per window, changes `psnr_novel` by -0.022 (gap 5), +0.015 (8), +0.010 (12), +0.011 (24), +0.004 dB (48); `vitb` +0.007 at 24. The windows dropping > 0.5 dB with `vits` shrink as the gap grows, 6.8%, 3.1%, 1.4%, 0.3% and 0% (`vitb` at 24: 0%), and its per-doubling slope is 2.54 against `vitl`'s 2.56 dB.

**Null.**
`vitl`, the released depth model, at every gap; and at gap 5 G23's windows, which `--gap 5` reproduces bit for bit.

**Against the predictions registered in the runner header.**
- P1 the gap-5 check passes: **holds**.
- P2 `vitl` `psnr_novel` 1.2-2.6 dB per doubling, strictly decreasing in >= 26 of 30 sequences, 19.0-21.5 dB at gap 24, refuted if the slope is < 0.8 or > 3.5 dB or fewer than 22 sequences are monotone: **holds for the slope and the monotonicity** (2.56 dB, at the top of the range; 30 of 30); **the level at gap 24 is below its range** (17.69 dB), not a refutation condition.
- P3 `vitl` `psnr_given` -2.0 to +0.2 dB from gap 5 to 24: **holds** (-0.075).
- P4 `vits` and `vitb` within -0.15 to +0.10 dB of `vitl` at every gap, refuted if a mean drops > 0.3 dB: **holds** (-0.022 to +0.015).
- P5 `vits`'s slope within 0.3 dB of `vitl`'s, refuted if more than 0.6 dB apart: **holds** (0.015 dB apart).
- P6 gap 48 1.0-3.0 dB below gap 24 on the same sequences: **holds** (1.39).

**Cost.**
76 min wall clock (07:09-08:25Z), 9 evaluations and the check; the lab's own GPU, no charge.

**What it overturns.**
- The report's pairing of capacity (one keyframe per user per second) with its quality (keyframes 5 frames apart): at the capacity's rate the novel frames are 5.9 dB worse than the quality the report states. Every capacity number should be read with the rate it was measured at.
- G23's caution about ViT-S's per-window spread holds only at gap 5; at one keyframe per second it moves 0.3% of windows by more than 0.5 dB, and the mean not at all.
- For issue #6: the depth model is capacity at no quality cost, and the keyframe rate is the knob that trades quality against GPU time (2.56 dB per doubling).

---

## G25 - Choosing the depth model and keyframe rate per user serves 19 users who all meet their quality floors, against 11 with the best single configuration and 9 with the report's; every admitted user met the 1 s SLO on the server

**Question.**
Issue #6, step 2.
Each user declares a quality floor (the authors' `psnr_novel`); the server picks a depth model and a keyframe rate per user from G23's cost table and G24's quality table.
How many users does that serve against one configuration for everyone, and do the admitted users meet the 1 s SLO on the real server?
Registered in plan mode, approved 2026-11-30.

**Setup.**
- Lane: exploratory; registration in the runner header (6fba71b), as approved in plan mode, with the allocator's admissions computed before it (they follow from the two metrics files and the code).
- `bench/allocator.py` (6fba71b, stdlib): a configuration is (depth model, keyframe gap); its cost is G23's median back-to-back service for the model divided by the period (gap / 24 s), its quality G24's `psnr_novel` for that model and gap on the 24 sequences every gap covers. Users arrive in rank order and are admitted with their configuration while the summed cost stays within 0.89 GPU seconds per second (G16's boundary). Five policies:
  - `fixed`: the report's configuration for everyone, ViT-L at one keyframe per second, floors ignored;
  - `single`: one configuration for everyone, the cheapest meeting the highest offered floor (issue #6's baseline);
  - `per-user`: each user's cheapest configuration meeting its own floor;
  - `per-user-rate` and `per-user-model`: `per-user` with the depth model fixed at ViT-L, or the rate at one per second.
- `bench/capacity.py --plan` (6fba71b): a JSON list of `{depth_model, period}`, one per admitted user; batch 1, one depth model and depth graph per name the plan uses, each user released every its own period.
- Floors in arrival order high, mid, low, repeated: 20.7, 18.1, 16.7 dB (ViT-L meets them at 2, 1 and 0.5 keyframes per second: 20.76, 18.14, 16.75). Offered N in 12, 24, 36.
- Each (policy, N) plan ran on the server at G16's protocol (60 s, phases staggered, 3 warm-ups, compile off), OptD with pinned frames (G22, G23), 2 repeats. A run passes when every admitted user meets p95 <= 1 s with every keyframe served and no OOM.
- The quality each user gets is the table's (offline DAVIS val means for its configuration), not measured in the run.
- Bug checks, exit 3 on failure: `probes/plan_check.py` (no GPU: per-user periods, counts and ready lines); a GPU dry run of a 2-user plan mixing ViT-L and ViT-S; every timed run's ready lines carry its plan's model and period per user. G19's policy check still passes.
- Run 2026-11-30 10:23-11:19Z at 6fba71b (every `meta.json`), default clocks; 30 timed runs, none redone or aborted, `foreign_procs` empty in all.

**Command.**
```
G23_METRICS=<G23 metrics.json> G24_METRICS=<G24 metrics.json> bash experiments/capacity/run_G25_per-user-knobs.sh   # resumable
bash experiments/capacity/run_G25_per-user-knobs.sh metrics   # re-derives outputs/capacity/G25/metrics.json
```

**Result.**
The bug checks passed; every run's ready lines matched its plan.

| policy | offered | admitted (meeting floor) | high / mid / low admitted | configurations | planned load | pass | worst p95 (s), r1, r2 | measured over planned updates/s |
|---|---|---|---|---|---|---|---|---|
| `fixed` | 12 | 12 (8) | 4 / 4 / 4 | ViT-L @ 1/s | 0.717 | 2/2 | 0.061, 0.062 | 1.0004 |
| | 24, 36 | 14 (9) | 5 / 5 / 4 | ViT-L @ 1/s | 0.837 | 2/2, 2/2 | 0.063-0.065 | 1.0002 |
| `single` | 12, 24, 36 | 11 (11) | 4 / 4 / 3 | ViT-S @ 2/s | 0.885 | 2/2 each | 0.044-0.047 | 1.0000-1.0001 |
| `per-user` | 12 | 12 (12) | 4 / 4 / 4 | ViT-S @ 2, 1, 0.5/s | 0.563 | 2/2 | 0.084, 0.083 | 1.0007 |
| | 24, 36 | 19 (19) | 6 / 7 / 6 | ViT-S @ 2, 1, 0.5/s | 0.885 | 2/2, 2/2 | 0.103-0.105 | 0.9998-0.9999 |
| `per-user-rate` | 12 | 12 (12) | 4 / 4 / 4 | ViT-L @ 2, 1, 0.5/s | 0.837 | 2/2 | 0.145, 0.161 | 0.9997 |
| | 24, 36 | 13 (13) | 4 / 4 / 5 | ViT-L @ 2, 1, 0.5/s | 0.867 | 2/2, 2/2 | 0.166-0.170 | 0.9997-0.9998 |
| `per-user-model` | 12 | 8 (8) | 0 / 4 / 4 | ViT-S @ 1/s | 0.322 | 2/2 | 0.042, 0.040 | 1.0015 |
| | 24 | 16 (16) | 0 / 8 / 8 | ViT-S @ 1/s | 0.644 | 2/2 | 0.041, 0.042 | 1.0003 |
| | 36 | 22 (22) | 0 / 11 / 11 | ViT-S @ 1/s | 0.885 | 2/2 | 0.044, 0.044 | 1.0001 |

- **All 30 runs passed**: every admitted user met p95 <= 1 s with every keyframe served, at planned loads up to 0.885.
- **Users served at their floor, offered 24 or 36: `per-user` 19, `single` 11 (+73%), `fixed` 9** (14 admitted, but the 5 high-floor users get 18.14 dB against a 20.7 floor).
- **Both knobs are needed**: the rate alone (`per-user-rate`) serves 13, the depth model alone (`per-user-model`) serves up to 22 but admits no high-floor user, since ViT-S at one keyframe per second cannot reach 20.7 dB.
- **The cost table holds on the server**: the measured updates per second equal the plan's summed keyframe rate within 0.15% in every run, and the worst p95 at the highest planned load (0.885) is 0.044-0.105 s; `per-user`'s is the highest because its 2-per-second users release twice as often.
- Median service per update: ViT-S plans 38.3-42.8 ms, ViT-L plans 57.8-62.2 ms; whole-GPU memory 2,634-2,984 MiB with ViT-S, 4,850-4,854 MiB with ViT-L.

**Null.**
`single`, issue #6's best single configuration, and `fixed`, the report's configuration (ViT-L at one keyframe per second, G16's server with G22's pinned frames), run on the same code and interleaved with `per-user` at every N and repeat.

**Against the predictions registered in the runner header.**
- P1 the allocator's admissions as listed: **holds** (identical).
- P2 every admitted user meets the SLO in every run, refuted if a `per-user` or `single` run fails: **holds** (30 of 30).
- P3 `per-user`'s worst p95 at offered 24 and 36 0.04-0.30 s: **holds** (0.103-0.105).
- P4 measured updates per second within 1% of the plan's: **holds** (within 0.15%).
- P5 `per-user` 19 users meeting their floors with 6-7 per class, `single` 11, `fixed` 9: **holds** (19 as 6/7/6; 11; 9).

**Cost.**
56 min wall clock for the 30 runs (10:23-11:19Z), plus about 3 min of checks; the lab's own GPU, no charge.

**What it overturns.**
- Issue #6's baseline: with users whose floors differ, no single configuration serves as many; the best one serves 11 where per-user choice serves 19, all meeting their floors, at the same 0.885 load.
- The report's configuration serves 14 at one keyframe per second but leaves every high-floor user below its floor; its 14 is a count of users, not of users served at a quality they asked for.
- The gain comes from the users' differing floors: with every user at the same floor, `per-user` and `single` coincide by construction. This entry measured one mix (a third at each of three floors); other mixes were not run.

---

## G26 - Splitting the server into 2 or 3 processes serves 15 users at 1 Hz under time-slicing and under MPS, as one process does, for 4.5-4.6 GiB more per process; back to back the split runs 0.92-0.96x one process's rate, and past capacity its updates take 2-3x as long

**Question.**
Issue #7.
With OptD a forward keeps the GPU busy only part of the time (G10: 78%), so GPU sharing between server processes might now add users where it added none to the released code (G5, G6).
Does splitting the server into 2 or 3 processes, under time-slicing or under MPS, serve more users at 1 Hz than one process?
Registered in plan mode, approved 2026-12-01.

**Setup.**
- Lane: exploratory; registration in the runner header (5493526), as approved in plan mode; P3 was set from two dry runs (about 4.5 GB per server process) before any timed run.
- `bench/capacity.py sweep --servers k` (5493526): k server processes, each in its own container (as G6's users were); server i serves the users with rank % k == i, each user keeping the phase of its global rank, each server writing its own users' logs. `--mps` starts the user-level MPS daemon with no limits (G6).
- Every server is G22's configuration: OptD with pinned frames, ViT-L depth (`--batch 1 --cache --bf16 --nosync --no-checkpointing --graphs --depth-bf16 --pinned-inputs`), compile off.
- Arms: `p1` (one server, the matched control), `ts2`, `ts3` (2 and 3 servers, the driver's time-slicing), `mps2`, `mps3` (2 and 3 servers under MPS).
- Step 0: back to back, one user per server (`--n k --period 0 --max-updates 20 --warmup 3`), arms interleaved, 2 repeats; the aggregate rate is all updates over the span from the first start to the last end.
- Step 1: G16's 1 Hz protocol (period 1 s, phases evenly staggered, 60 s, 3 warm-ups; SLO p95 <= 1 s, 60/60, no OOM), N from 13, arms interleaved per N and repeat, 2 repeats, G2's stopping rule per arm; capacity = the largest N where both repeats pass.
- Bug checks, exit 3 on failure: every timed run's ready lines carry its arm's server count and each user's server index (rank % k), and a run with k servers shows k distinct server PIDs.
- Run 2026-12-01 03:18Z-15:41Z at 5493526 (every `meta.json`, not dirty), default clocks; 60 kept runs. Step 0's `mps3` r2 was contaminated 9 times (another project's vLLM jobs, then this project's G27 runner, which I let wait for the GPU while starting this one) and moved to `_redo`; it ran clean at 13:59Z, and step 1 ran 13:59-15:41Z alone. The 60 kept runs have `foreign_procs` empty.

**Command.**
```
bash experiments/capacity/run_G26_multi-server.sh           # resumable
bash experiments/capacity/run_G26_multi-server.sh metrics   # re-derives outputs/capacity/G26/metrics.json
```

**Result.**
The bug checks passed; every run's ready lines matched its arm, with k distinct server PIDs.

Step 0, back to back, one user per server:

| arm | updates/s, r1, r2 | against `p1` | median service (ms) |
|---|---|---|---|
| `p1` | 16.72, 16.60 | 1.000 | 59.7 |
| `ts2` | 15.27, 15.28 | 0.917 | 130.7 |
| `ts3` | 15.23, 15.33 | 0.917 | 194-197 |
| `mps2` | 15.97, 16.17 | 0.965 | 122-126 |
| `mps3` | 15.56, 15.71 | 0.938 | 191-193 |

Step 1, 1 Hz:

| arm | capacity | worst p95 at N = 13, 15 (s) | N = 16: worst p95 (s), median service (ms), updates/s | whole-GPU MiB at N = 15 |
|---|---|---|---|---|
| `p1` | **15** | 0.062; 0.066 | 1.73-1.89, 64, 15.5 | 4,858 |
| `ts2` | **15** | 0.063; 0.066-0.067 | 5.48-5.67, 139, 14.5 | 9,453 |
| `ts3` | **15** | 0.063; 0.066-0.067 | 10.9-11.1, 207, 14.5-14.6 | 14,162 |
| `mps2` | **15** | 0.063-0.064; 0.067 | 2.01-2.14, 80-116, 15.4-15.5 | 9,478 |
| `mps3` | **15** | 0.064; 0.067 | 5.69-6.25, 115-181, 15.1-15.2 | 14,183 |

- **Every arm serves 15 users** and fails at 16 in both repeats; at N <= 15 the worst p95 is within 0.005 s of `p1`'s in every arm.
- **Back to back, splitting the server loses throughput**: time-slicing 0.917x, MPS 0.94-0.96x of one process. Each process's update takes about k times as long, so the processes take turns on the GPU rather than overlapping.
- **Past capacity, more processes degrade faster**: at N = 16 the median service is 64 ms with one process, 139 ms with two and 207 ms with three under time-slicing, and the worst p95 1.7-1.9 s against 5.5-11.1 s.
- **Each extra server process holds 4.5-4.6 GiB** (4,595-4,710 MiB at equal N): its own weights, CUDA context and graphs. The MPS daemon itself holds 30 MiB.

**Null.**
`p1`: the same server code with one process, interleaved with every arm at every N and repeat.

**Against the predictions registered in the runner header.**
- P1 step 0 rate against `p1`: `ts2`, `ts3` 0.85-1.00x; `mps2`, `mps3` 0.95-1.10x; refuted if any arm >= 1.15x: **not refuted**; time-slicing inside (0.917, 0.917), MPS 0.965 inside and `mps3` 0.938 just below.
- P2 capacity `p1` 15 (14-15), `ts` 13-15, `mps` 14-16, refuted if any multi-process arm serves more than `p1` + 1: **holds** (15 in every arm).
- P3 each extra server adds 3.5-5.0 GB at equal N: **holds** (4.8-4.9 GB, 4,595-4,710 MiB).
- P4 worst p95 at N = 13: `p1` <= 0.08 s, others <= 0.30 s: **holds** (0.062; 0.063-0.064).

**Cost.**
1 h 42 min wall clock for step 1 (13:59-15:41Z), about 10 min for step 0's kept runs; the lab's own GPU, no charge.

**What it overturns.**
- Nothing new about GPU sharing: as on the released code (G5, G6), several processes on one GPU serve no more users than one; with OptD's server the single process already keeps the GPU 92-93% busy at capacity, and the processes take turns rather than fill each other's gaps.
- For isolation it is not free either: a process per tenant costs 4.5-4.6 GiB each and, past capacity, every tenant's updates slow 2-3x together; one process with admission control (G19) keeps the admitted users at their latency instead.

---

## G27 - Re-planning at every join and leave lifts users 2.79 dB above their floors at light load and 0.81 dB when saturated, admitting the same users; but every release lands on one of two instants per second, so the worst p95 reaches 0.88 s at the floors and 1.00 s with upgrades, and one saturated run fails

**Question.**
Issue #6, step 3.
G25's allocator holds every user at its floor; below capacity the rest of the GPU is idle.
If the server re-plans at every join and leave and spends the leftover budget on higher keyframe rates, does every user rise above its floor while the same users are admitted, and does every admitted user still meet the 1 s SLO while configurations change under it?
Registered in plan mode, approved 2026-12-01.

**Setup.**
- Lane: exploratory; registration in the runner header (9923bb9), as approved in plan mode, with the allocator's admissions and qualities replayed offline before it.
- `bench/allocator.py elastic()` (9923bb9): a newcomer is admitted if every admitted user at its floor configuration plus the newcomer fits 0.89 GPU s per s (G25's rule); then, with upgrades, the configuration change with the most dB per GPU second that still fits is applied, repeatedly. Cells: ViT-S at gaps 5, 8, 12, 24, 48 (G23's median service, 40.2 ms; G24's `psnr_novel` on 24 sequences).
- `bench/capacity.py --elastic` (9923bb9): user r joins at go + r x `--join-every` and leaves `--lifetime` s later; at each join and leave the server calls `elastic()` and applies its plan; a changed user takes its new period from its last release.
- Arms: `floor` (`--no-upgrade`: every user at its floor configuration, G25's `per-user` online) and `elastic` (`--upgrade`).
- 48 users offered, floors 20.7 / 18.1 / 16.7 dB in turn. Scenarios: light (a join every 3 s, 30 s stays, about 10 users at a time; 171 s) and saturated (every 2 s, 50 s stays, about 25 offered at a time; 144 s).
- Server: OptD with pinned frames and ViT-S depth (G23), batch 1, 3 warm-ups, compile off; arms interleaved per scenario and repeat, 2 repeats. A run passes when every admitted user meets p95 <= 1 s with every release before its leave served and no OOM.
- The quality a user gets is the table's for its configuration, weighted by the time each configuration held, not measured in the run.
- Bug checks, exit 3 on failure: `probes/elastic_check.py` (no GPU: admissions and every configuration change equal the allocator replayed over the same joins and leaves, floors always met, load <= 0.89, no release after a leave); every timed run's ready lines carry its arm's upgrade flag, each user's floor and ViT-S. A GPU dry run (8 users) passed before registration.
- Run 2026-12-01 11:22-12:10Z at 9923bb9 (every `meta.json`, not dirty; the same code is 78238a1 after rebasing onto G26's log entry), default clocks. Deviations: G27 ran before G26, against the plan's order (they share no code path or output). Seven attempts were moved to `_redo` as contaminated and rerun: two by another project's vLLM job, five by this project's G26 runner, which I started while an earlier G27 runner was still waiting for the GPU. The eight kept runs have `foreign_procs` empty.

**Command.**
```
G23_METRICS=<G23 metrics.json> G24_METRICS=<G24 metrics.json> bash experiments/capacity/run_G27_elastic-quality.sh   # resumable
bash experiments/capacity/run_G27_elastic-quality.sh metrics   # re-derives outputs/capacity/G27/metrics.json
```

**Result.**
The bug checks passed; every run's ready lines matched its arm.

| scenario | arm | pass | admitted / rejected | mean above floor, min (dB) | worst p95 (s), r1, r2 | reconfigurations | updates | median service (ms) | GPU util (%) |
|---|---|---|---|---|---|---|---|---|---|
| light | `floor` | 2/2 | 48 / 0 | 0.06, 0.05 | 0.385, 0.384 | 0 | 1,680 | 42 | 54, 75 |
| light | `elastic` | 2/2 | 48 / 0 | **2.79**, 0.30 | 0.488, 0.480 | 133 | 3,556-3,558 | 44 | 90, 90 |
| saturated | `floor` | 2/2 | 39 / 9 | 0.06, 0.05 | 0.884, 0.881 | 0 | 2,200 | 43 | 57, 56 |
| saturated | `elastic` | **1/2** | 39 / 9 | **0.81**, 0.05 | **1.000**, 0.999 | 148 | 2,936-2,937 | 44 | 83, 87 |

- **Admissions and qualities equal the offline replay** in every run (48/0 and 39/9; 0.06, 2.79 and 0.81 dB). With upgrades the light scenario's users average 21.29 dB against 18.56 at their floors, and every user's time-weighted quality is at least 0.30 dB above its floor.
- **Saturated `elastic` r1 fails**: its worst user's p95 is 1.000 s, just over the SLO; r2 passes at 0.999 s. The other six runs pass.
- **Why the tail is long at a planned load <= 0.885.** Users join at whole seconds and every period (5/24 to 2 s) divides into whole or half seconds, so every release falls on one of two slots per second: 2,200 of 2,200 releases in saturated `floor` r1 fall at 0 or 12/24 s past the second, with up to 20 releases at one instant (9 in light `floor`). Twenty updates of 44 ms queue for 0.88 s, the worst p95 observed; 9 queue for 0.40 s against 0.38 observed. In G25 the phases were staggered evenly and the same load gave 0.10 s.
- **The cost table is 9-10% optimistic under load**: median service is 41.7 ms in light `floor` and 43.7-44.2 ms in the other arms, against the table's 40.2 ms (G23, back to back), so a planned load of 0.885 is about 0.97 measured. The latency rises through the run in saturated `elastic` (mean 0.20 s at 20-50 s, 0.58-0.82 s at 100-130 s) as upgrades fill the budget.
- Whole-GPU memory 3.6 GB in every run. `nvidia-smi` utilisation differed between identical light `floor` runs (54 and 75%, same 1,680 updates); the busy share from the logged service times is 0.41 (light `floor`) and 0.91 (light `elastic`).

**Null.**
`floor`: the same server and joins with upgrades off, so every user stays at its floor configuration (G25's `per-user` policy applied online), interleaved with `elastic` at every scenario and repeat.

**Against the predictions registered in the runner header.**
- P1 admissions as replayed (light 48/0, saturated 39/9) in every run: **holds**.
- P2 every admitted user meets the SLO in every run, refuted if any `elastic` run fails: **refuted** (saturated `elastic` r1, worst p95 1.000 s; r2 0.999 s).
- P3 mean above the floor: `floor` 0.04-0.10 dB, `elastic` light 2.5-3.0, saturated 0.6-1.0, refuted if light `elastic` < 0.5: **holds** (0.06; 2.79; 0.81).
- P4 worst p95: `floor` 0.04-0.20 s, `elastic` 0.04-0.40 s (reported): **outside both ranges** (`floor` 0.38-0.88 s, `elastic` 0.48-1.00 s): the aligned releases above.
- P5 mean light utilisation, `elastic` at least 15 points above `floor` (reported): **holds on the means** (90.0 against 64.7, +25); the r2 pair alone is +14.7.

**Cost.**
48 min wall clock for the 8 kept runs (11:22-12:10Z), including the seven contaminated attempts (3-4 min each) and the waits between them; the lab's own GPU, no charge.

**What it overturns.**
- Elastic upgrades give the quality the idle GPU was leaving unused (2.79 dB per user at light load) without changing who is admitted, but they take the latency headroom with them: at a planned load near 0.89, upgrades plus releases aligned on two slots per second leave no room, and one run of two missed the SLO.
- A load bound alone does not bound latency once users choose their own start times: the floors-only arm at 0.885 planned load reached 0.88 s where G25, at the same load with phases staggered, reached 0.10 s. The server sets each user's period but not its phase.
- Next, not tested here: give each newcomer the phase (first-release offset) that spreads releases across the period, and calibrate the cost table with the server's measured service instead of G23's back-to-back number.

---

## G29 - Choosing each user's phase where the others' releases are fewest brings the worst p95 from 0.87-1.06 s to 0.13-0.18 s with the same admissions and configurations, whether users join at whole seconds or at random times; without it, elastic upgrades miss the SLO in 3 of 4 runs

**Question.**
Issue #6.
In G27 every release fell on one of two instants per second, so up to 20 updates queued at once (worst p95 0.88 s at the floors, 1.00 s with upgrades).
Does choosing each user's phase (the frame of its first release) where the other users' releases are fewest bring the worst p95 back under 0.25 s, with the same admissions and configurations, whether users join at whole seconds or at random times?
Registered in plan mode, approved 2026-12-02 (as G28; renumbered G29 before this entry because issue #3 had claimed G28 on 2026-12-01).

**Setup.**
- Lane: exploratory; registration in the runner header (42c7dec), as approved in plan mode, with the predictions set from serve_elastic replayed on a virtual clock with a fixed 44 ms update (which gave G27's measured worst p95 within 0.01-0.14 s).
- `bench/allocator.py place()` (42c7dec): for a newcomer, or a user whose configuration changes, the first release frame in its coming period whose frames (every gap-th over the 240-frame hyperperiod) hold the fewest other releases, then the fewest on those frames and their neighbours, then the earliest.
- `bench/capacity.py --phase`: every release on the frame grid (go + m / 24 s), each user's phase chosen by `place()` at admission and at every configuration change, kept otherwise. `--join-jitter J --join-seed s`: user r joins at go + 2r + U(0, J).
- Arms: `floor`, `floor-phase` (upgrades off), `elastic`, `elastic-phase` (upgrades on), G27's allocator in all four.
- Scenarios, G27's saturated one (48 offered, a join every 2 s, 50 s stays, 144 s, floors 20.7 / 18.1 / 16.7 dB): `aligned` (joins at whole seconds, as G27) and `jitter` (U(0, 2 s) added to each join, seed 0, the same joins in both repeats).
- Server: G27's (OptD with pinned frames, ViT-S, batch 1, 3 warm-ups, compile off); arms interleaved per scenario and repeat, 2 repeats. A run passes when every admitted user meets p95 <= 1 s with every release before its leave served and no OOM.
- Bug checks, exit 3 on failure: `probes/phase_check.py` (no GPU: `--phase` changes no admission or configuration; releases on the grid; a newcomer's first release within one period of its join; spacing equal to the period between changes; fewer releases on the busiest frame than without `--phase`; joins equal the seeded draw) and `probes/elastic_check.py`; every timed run's ready lines carry its arm's upgrade and phase flags, the scenario's jitter and each user's floor. A GPU dry run (10 users) passed before registration.
- Run 2026-12-02 12:34-13:26Z at 42c7dec (every `meta.json`, not dirty), default clocks; 16 runs, none redone, `foreign_procs` empty in all. Renumbering afterwards changed only names (the runner file, `outputs/capacity/G29`, comments), no code path.

**Command.**
```
G23_METRICS=<G23 metrics.json> G24_METRICS=<G24 metrics.json> bash experiments/capacity/run_G29_phase.sh   # resumable
bash experiments/capacity/run_G29_phase.sh metrics   # re-derives outputs/capacity/G29/metrics.json
```

**Result.**
The bug checks passed; every run's ready lines matched its arm.

| scenario | arm | pass | admitted / rejected | above floor (dB) | worst p95 (s), r1, r2 | most releases on one frame | first keyframe waits (s, mean) | updates |
|---|---|---|---|---|---|---|---|---|
| aligned | `floor` | 2/2 | 39 / 9 | 0.06 | 0.875, 0.870 | 20 | 0 | 2,200 |
| aligned | `floor-phase` | 2/2 | 39 / 9 | 0.06 | **0.167, 0.160** | 2 | 0.50 | 2,199 |
| aligned | `elastic` | **1/2** | 39 / 9 | 0.81 | 0.918, **1.012** | 19 | 0 | 2,935 |
| aligned | `elastic-phase` | 2/2 | 39 / 9 | 0.81 | **0.141, 0.148** | 2 | 0.38 | 2,902 |
| jitter | `floor` | 2/2 | 38 / 10 | 0.06 | 0.337, 0.346 | 4-5 | 0 | 2,200 |
| jitter | `floor-phase` | 2/2 | 38 / 10 | 0.06 | **0.129, 0.131** | 2 | 0.36 | 2,200 |
| jitter | `elastic` | **0/2** | 38 / 10 | 0.80 | **1.059, 1.062** | 4-5 | 0 | 2,915-2,917 |
| jitter | `elastic-phase` | 2/2 | 38 / 10 | 0.80 | **0.178, 0.178** | 3 | 0.38-0.40 | 2,891 |

- **Every phase run passes, at 0.13-0.18 s worst p95**, against 0.87-1.06 s without phase at the same admissions, configurations and quality.
- **Random joins do not save the unphased server**: with joins spread over each 2 s, the floors arm improves (0.34 s) but elastic upgrades still fail in both repeats (1.06 s), since 4-5 releases still coincide and upgrades fill the budget.
- **What phase costs**: a newcomer's first keyframe waits 0.36-0.50 s on average for its slot, and the elastic arms serve about 1% fewer updates (2,891-2,902 against 2,915-2,935), the releases skipped when a re-placed user's next release moves later.
- Median service 42.3-44.1 ms (table 40.2 ms, as in G27); whole-GPU memory 3.6 GB in every run.

**Null.**
`floor` and `elastic`: the same server, allocator and joins with `--no-phase` (G27's behaviour), interleaved with the phase arms at every scenario and repeat.

**Against the predictions registered in the runner header.**
- P1 `--phase` changes no decision (aligned 39 / 9, jitter 38 / 10; the same configuration sequences): **holds**.
- P2 every phase run meets the SLO, refuted if any fails: **holds** (8 of 8).
- P3 worst p95 in every phase run 0.05-0.25 s, refuted above 0.40 s: **holds** (0.129-0.178).
- P4 without phase (reported): aligned `floor` 0.85-0.92, `elastic` 0.90-1.05; jitter `floor` 0.25-0.45, `elastic` 0.70-1.05 s: **holds except jitter `elastic`**, 1.059-1.062 s, just above (the replay gave 0.985).
- P5 quality above the floor equal within 0.02 dB (reported): **holds** (identical); first keyframe waits 0-2 s: **holds** (mean 0.36-0.50 s).

**Cost.**
52 min wall clock for the 16 runs (12:34-13:26Z), plus about 3 min of checks; the lab's own GPU, no charge.

**What it overturns.**
- G27's latency tail was not the price of elastic upgrades but of unmanaged phases: with each user's phase chosen at admission and at each change, the same upgrades (+0.81 dB) keep every user at 0.14-0.18 s.
- A load bound alone does not bound latency even with random arrivals: the unphased elastic server fails at a planned load of 0.885 whether users join at whole seconds or not. The server should set each user's phase as well as its period.
- Not tested here: the cost table still underestimates service under load by 5-10% (42-44 ms against 40.2); calibrating it online is the next step.

---

## G30 - Decoding each keyframe from a 512x288 JPEG costs one user against pre-decoded frames (14 to 13) whether it runs in the GPU loop or on its own thread, and the 16:9 upload itself costs one more (15 to 14); GPU decode serves 9; in the loop the CPU decode has a 31 ms p99 that the thread bounds under 10 ms

**Question.**
Issue #22.
Every capacity so far (G16-G29) decoded and resized the clip before the run, so a timed update paid only the GPU work. With issue #20's uploads, each keyframe arrives as a 512x288 JPEG that the server must decode and resize for the depth model.
What does that cost per update, and what is the 1 Hz capacity when the decode runs in the GPU loop on the CPU, on its own thread from the keyframe's release, or on the GPU?
Registered in plan mode, approved 2026-12-02.

**Setup.**
- Lane: exploratory; registration in the runner header (f012792), as approved in plan mode.
- `bench/capacity.py --upload {orig,pre,cpu,thread,gpu} --jpeg-quality 90` (f012792). `orig` is G22's server unchanged (the KITTI-360 clip is 448x336, 4:3, so the depth input is about 692x518). The other arms take each keyframe as a JPEG (torchvision `encode_jpeg`, quality 90) of the model's 512x288 frame, so the depth input becomes 924x518 (shorter side 518, multiples of 14), bilinear from the decoded frame: `pre` decodes and resizes at load, in page-locked memory (the matched control for decode cost); `cpu` decodes and resizes in the GPU loop, copies to page-locked staging and uploads; `thread` does the same on a thread that starts at the keyframe's release, the loop waiting if it is unfinished; `gpu` uses `decode_jpeg(device="cuda")` and resizes on the GPU.
- Server otherwise G22's: OptD with pinned frames, ViT-L depth, batch 1, 3 warm-ups, compile off.
- Step 0: one user back to back (`--n 1 --period 0 --max-updates 60`), arms interleaved, 2 repeats. Step 1: G16's 1 Hz protocol (60 s, SLO p95 <= 1 s, 60/60, no OOM) over each arm's own N grid (orig 14-17, pre/cpu/thread 11-16, gpu 6-11), arms interleaved per N and repeat, 2 repeats, G2's stopping rule per arm; capacity = the largest N where both repeats pass.
- Bug checks, exit 3 on failure: every timed run's ready lines carry its arm's `--upload`; the thread arm raises if a decoded frame is not the clip frame its update takes. A GPU dry run (2 users per arm) passed before registration.
- Run 2026-12-02 15:03-16:51Z at f012792 (every `meta.json`, not dirty), default clocks; 62 runs, none redone, `foreign_procs` empty in all.

**Command.**
```
bash experiments/capacity/run_G30_jpeg-upload.sh           # resumable
bash experiments/capacity/run_G30_jpeg-upload.sh metrics   # re-derives outputs/capacity/G30/metrics.json
```

**Result.**
The bug checks passed; every run's ready lines matched its arm and no thread run raised.

| arm | step 0 updates/s (r1, r2) | against `pre` | service p50 back to back (ms) | 1 Hz capacity | worst p95 at capacity (s) | decode in the loop, p50 at 11-13 users (ms) |
|---|---|---|---|---|---|---|
| `orig` | 16.69, 16.41 | 1.13x | 59.9 | **15** | 0.066 | - |
| `pre` | 14.68, 14.57 | 1.00x | 68.3 | **14** | 0.549, 0.490 | - |
| `cpu` | 13.95, 13.48 | 0.94x | 70.3 | **13** | 0.328, 0.455 | 2.2-4.6 |
| `thread` | 14.12, 14.23 | 0.97x | 68.9 | **13** | 0.082, 0.081 | 5.0-8.0 (wait) |
| `gpu` | 9.28, 9.32 | 0.64x | 106.1 | **9** | 0.121, 0.122 | in the service |

- **The 16:9 upload costs a user before any decoding**: `pre` (the same frames as JPEG, decoded at load) serves 14 against `orig`'s 15, because the depth input grows from 692x518 to 924x518; back to back `pre` is 0.88x `orig`.
- **Decoding costs one more user, wherever it runs on the CPU**: `cpu` and `thread` both serve 13. At 14 users `thread` fails (1.21 s), with its decode wait at 0.02 ms: the loop is behind, so the frame is always ready, and the loss is the decode's CPU time contending with the loop.
- **The decode in the loop has a long tail, the thread does not**: at 12-13 users the `cpu` arm's decode is 2.1-3.3 ms at p50 but 30.8-32.3 ms at p99 (max 38.5), so its worst p95 swings (0.15-0.76 s at 12) where `pre` holds 0.07; on its own thread the wait is 5.0-8.0 ms at p50 and at most 9.4 ms at p99, and the worst p95 stays within 0.01 s of `pre` (0.077-0.082 s at 11-13).
- **GPU decode is the worst choice in this torchvision**: about 41 ms per frame, 106 ms per update, capacity 9.
- Whole-GPU memory 5.3-5.5 GB in the JPEG arms against 4.9 GB in `orig` (the larger depth input).

**Null.**
`pre`: the same JPEG frames, resized to the same depth input, decoded before the run, interleaved with every arm at every N and repeat. `orig` is the server every capacity since G22 used.

**Against the predictions registered in the runner header.**
- P1 step 0 against `pre`: `orig` 1.08-1.20x **holds** (1.13); `cpu` 0.90-0.98x **holds** (0.94); `thread` 0.97-1.02x **just below** (0.969); `gpu` 0.50-0.70x **holds** (0.64).
- P2 capacity: `orig` 15, `pre` 13-14, `cpu` 12-14 and not above `pre`, `thread` 13-14 and equal to `pre` or one less, `gpu` 7-9; refuted if `cpu` serves more than `pre` or `thread` less than `cpu`: **holds** (15, 14, 13, 13, 9).
- P3 median decode in the `cpu` arm's loop 1-8 ms: **holds** (2.1-4.6).
- P4 worst p95 within 0.05 s of `pre` (reported): there is no N every arm passes (the grids do not all overlap). At 11-13, where `pre`, `cpu` and `thread` all pass: `thread` **holds** (within 0.008 s); `cpu` **fails** (0.11-0.76 s against 0.07).

**Cost.**
1 h 47 min wall clock for the 62 runs (15:03-16:51Z), plus about 3 min of checks; the lab's own GPU, no charge.

**What it overturns.**
- G16-G29's capacities assumed free frames. With issue #20's uploads the same ViT-L server serves 13, not 15: one user to the 16:9 depth input, one to the decode.
- Where the decode runs matters for the tail, not the count: the GPU loop should not decode inline; a decode thread per release keeps the tail at `pre`'s.
- Next: upload at the clip's aspect, or resize the depth input to 692x518 for any upload, to get the first user back; and a decode pool off the Python thread (a process or a native decoder) for the second.

---

## G21 - One user sending 10 keyframes per second pushes all 10 other users past the 1 s SLO when the server serves the oldest update first; serving the users in turn keeps all 10 within 0.14 s p95, for 2% less throughput

**Question.**
Issue #5's first step: does one user who sends keyframes faster than the others delay them on G16's one-process server, and does serving the users round-robin keep the others within the SLO?
Plan `misty-painting-summit`, approved in plan mode on 2026-11-29.
Registered and run as G19 in PR #13; renamed G21 because PR #10 had taken G19 for admission control.

**Setup.**
- Lane: exploratory; registration in the runner header, committed before any run (b86615d, as G19, in PR #13).
- Both attempts ran the server at b86615d, on `develop` before PR #10.
  This branch puts the same change on top of #10 (e4ba312); with #10's two switches off, #10 adds only skipped checks to the server loop, and both CPU bug checks pass on it, but the runs were not repeated there.
- G16's `depthbf16` server (batch 1, `--cache --bf16 --nosync --no-checkpointing --graphs --depth-bf16`, compile off), 10 normal users at 1 Hz with evenly staggered phases, 60 s, 3 warm-ups, SLO p95 <= 1.0 s with every expected update.
- A heavy user (rank 0, `--heavy-period 1/r`) sends r = 0 (absent), 2, 5 or 10 keyframes per second.
- Two arms on the same server code, differing only in `--policy` (2f76cd7): `fifo`, oldest release first, the server as it was and the matched control; `rr`, users with a released update take turns.
- Every update costs about the same, so deficit round-robin is round-robin here; EDF orders like `fifo` when every user has the same SLO.
- Arms interleaved at every point, 2 repeats (n = 2).
- Bug checks: `probes/scheduler_check.py` on the CPU (fixed orders, then a simulated server where `rr` must keep the round-robin invariant and `fifo` must break it); every run's ready lines carry its policy and periods; every `rr` run keeps the invariant.
- Two attempts, the same commit and command:
  - first, 2026-11-29 14:03-15:03Z, while another project's CPU-only sweep kept 20-29 processes busy on the 32 cores (load average 30-36);
  - second, 23:12-23:42Z, after the load average had stayed below 8 for 10 minutes and G16's step 0 had come back within 5% (load average at most 13.5 during the run).
- The second attempt is the result; the first is reported below, because it ran a slower server than the one registered.

**Command.**
```
bash experiments/isolation/run_G21_heavy-user-round-robin.sh                    # the run
bash experiments/isolation/run_G21_heavy-user-round-robin.sh metrics            # every number in the table, from outputs/isolation/G21
G21_OUT=outputs/isolation/G21-cpu-loaded bash experiments/isolation/run_G21_heavy-user-round-robin.sh metrics   # the first attempt
python3 -c 'import json,sys; m=json.load(open(sys.argv[1]))["points"]; print(*sorted({(r, p, round(v["svc_p50_mean"]*1e3), round(v["gpu_util_mean"])) for r in m for p in m[r] for v in m[r][p].values()}, key=lambda t: (float(t[0]), t[1])))' outputs/isolation/G21/metrics.json   # service p50 (ms) and GPU use per run
# G16's step 0 (reproduce.sh smoke's measure line, into another directory), then updates/s, service and depth p50 (ms) per run:
python3 -c 'import json,glob; [print(d, round(len(r)/(max(x["end"] for x in r)-min(x["start"] for x in r)),2), round(u["svc_p50"]*1e3,1), round(u["svc_depth_p50"]*1e3,1)) for d in sorted(glob.glob("outputs/isolation/G21/step0-idle/step0/*_r?")+glob.glob("outputs/isolation/G21-cpu-loaded/backtoback/*")) for r in [[x for f in glob.glob(d+"/user*.jsonl") for x in map(json.loads,open(f)) if x["event"]=="update"]] for u in [json.load(open(d+"/summary.json"))["users"][0]]]'
```

**Result.**
The bug checks passed: the CPU check (simulated `rr` 0 violations, `fifo` 183), every ready line, and 0 violations in every `rr` run.
No run was contaminated and none was redone in the second attempt; the service p50 was 60-65 ms in every run, G16's 60-62 ms.

Worst p95 over the 10 normal users (s), how many of them miss the SLO, and total updates served per second (r1, r2):

| r | `fifo` worst p95 | `fifo` miss | `rr` worst p95 | `rr` miss | `rr` / `fifo` worst p95 | `fifo` served/s | `rr` served/s |
|---|---|---|---|---|---|---|---|
| 0 | 0.069, 0.069 | 0, 0 | 0.069, 0.070 | 0, 0 | 1.01x | 10.00, 10.00 | 10.00, 10.00 |
| 2 | 0.113, 0.104 | 0, 0 | 0.117, 0.112 | 0, 0 | 1.06x | 12.00, 12.00 | 12.00, 12.00 |
| 5 | 0.257, 0.208 | 0, 0 | 0.132, 0.133 | 0, 0 | 0.57x | 15.00, 15.00 | 14.97, 14.97 |
| 10 | 13.55, 14.38 | 10, 10 | 0.138, 0.133 | 0, 0 | 0.010x | 15.63, 15.33 | 15.20, 15.08 |

- At r = 10 demand is 20 updates/s against G16's 15.71 back to back, so the server falls behind under both arms.
- Under `fifo` the heavy user's backlog is always the oldest, so it takes 7.70 and 7.55 updates/s, above its max-min fair share (5.63 and 5.33), and every normal user waits behind it; `fifo` broke the round-robin invariant 3,979 and 3,901 times.
- Under `rr` the heavy user gets 5.20 and 5.08 updates/s, its fair share, and only its own backlog grows: its p95 is 27.1 and 28.0 s against 13.1 and 14.0 s under `fifo`.
- The normal users' worst p95 under `rr` still rises from 0.069 s at r = 0 to 0.135 s at r = 10 (1.95x): each of them can wait behind one heavy update, so the isolation is bounded, not complete.
- At r = 5 (15 updates/s, 0.95 of the back-to-back rate) both arms pass; `fifo`'s worst p95 is 1.75x `rr`'s.
- Jain's index over served / fair share: 0.963 and 0.954 under `fifo` at r = 10 while all 10 normal users miss the SLO, and 1.000 under `rr` by construction (the fair shares are computed from what was served). It does not separate the arms, as registered.

The first attempt, under the CPU sweep:
- The server ran 84-88 ms per update, about G16's `fast` arm (84 ms), and GPU use at saturation was 58-65% against 90-93% in the second attempt.
- One `depthbf16` user back to back gave 11.77 updates/s (service 83.9 ms, depth stage 51.1 ms) at load average 30, and 11.65 at about 22; after the sweep ended, 15.61 and 15.49 (61.5 and 62.9 ms, depth 27.4 and 29.2 ms), -1.0% from G16, and `fast` 11.34 and 11.56, -1.7%.
- So the slowdown came from the machine, not from the policy code: the same default server was as slow under the same load, and `bench/capacity.py`'s change (2f76cd7) touches only the order of the users. Why CPU load slows the depth stage in particular was not tested.
- With the server near 11.7 updates/s, r = 2 (12 updates/s) already exceeded it: `fifo` failed at r = 2, 5 and 10 (all 10 normal users missing, worst p95 2.6-27.8 s), and `rr` passed at every r (worst p95 0.18-0.31 s).
- The contamination check (`foreign_procs`) sees only GPU compute processes, so it passed every one of these runs.

**Against the predictions registered in the runner header (second attempt).**
- P1 at r = 0 and 2 both arms meet the SLO and the worst p95 differs by at most 30%: **holds** (1.01x and 1.06x). In the first attempt it was refuted at r = 2, by the slower server.
- P2 at r = 10 all 10 normal users miss the SLO under `fifo`: **holds**, in both repeats.
- P3 at r = 10 all 10 normal users meet the SLO under `rr`: **holds** (worst p95 0.138 and 0.133 s).
- P4 served/s differs by less than 5% at every r: **holds**; the largest gap is at r = 10, where `rr` serves 2.2% fewer (15.14 against 15.48, mean of 2). The gap is not attributed.

**Cost.**
About 95 GPU minutes over both attempts and the checks, and an 8-hour wait for the CPU; the lab's own machine, no charge.

**What it overturns.**
- No measured number.
- It scopes G16's capacity of 14: that holds only when every user sends at 1 Hz. Under the `fifo` server, 10 users at 1 Hz and one at 10 Hz, 11 users in all, put all 10 past the SLO.
- A run whose `foreign_procs` is empty can still be slowed by CPU load from other jobs (service 84 against 62 ms here); the runners do not check for it.

---

## G31 - Putting the heavy user in its own process capped at 35% of the SMs under MPS keeps all 10 normal users within the SLO (worst p95 0.13 s), as round-robin does in one process; two processes without the cap, under time-slicing or MPS, isolate nobody (13.7-15.2 s). The cap costs 4% of throughput, 3.6-4.0 GB of memory and 8% more energy per update, and slows the normal users' updates from 63 to 91 ms

**Question.**
Issue #5, the hardware-layer control.
G21 kept 10 normal users within the SLO next to one user sending 10 keyframes per second by serving the users round-robin in one process (software isolation).
Does putting the heavy user in its own process, limited by MPS to a share of the SMs (`CUDA_MPS_ACTIVE_THREAD_PERCENTAGE`), isolate the normal users as well, and at what cost?
Registered in plan mode, approved 2026-12-03.

**Setup.**
- Lane: exploratory; registration in the runner header (dacb6ab), as approved in plan mode.
- This branch merges G21 (`--policy`, `--heavy-period`) onto G30's server and adds `--split heavy` (with `--servers 2`: rank 0 alone in server 1, the other users in server 0) and `--sm-share` (with `--mps`: each server container's `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE`), plus board power in the nvidia-smi samples (`power_w_mean`).
- Server: G22's (OptD with pinned frames, ViT-L depth, batch 1, 3 warm-ups, compile off). 10 normal users at 1 Hz with evenly staggered phases and a heavy user (rank 0) at r = 10 or 5 keyframes per second, 60 s, SLO p95 <= 1 s with every expected update.
- Arms: `fifo` (one process, oldest release first: G21's control), `rr` (one process, round-robin: G21's software isolation), `ts2` (two processes, heavy alone in one, time-slicing), `mps2` (the same under MPS), `cap` (`mps2` with the heavy process at 35% of the SMs and the normal one at 100%; 35% is about the heavy user's max-min fair share, 5.5 of about 15.5 updates/s).
- Step 0 (positive control for the share): one user back to back under MPS at 100% and 35%, 2 repeats each; gate: stop if 35% runs at >= 0.90x. Step 1: r = 10 and 5, arms interleaved per r and repeat, 2 repeats.
- Bug checks, exit 3 on failure: `probes/scheduler_check.py`; every run's ready lines carry its arm's policy, periods, server split and SM share; `rr` keeps the round-robin invariant; no crash or OOM. All passed (`rr` 0 violations; `fifo` at r = 10 broke it about 4,050 times, the positive control).
- Run 2026-12-03 13:13-13:56Z at dacb6ab (every `meta.json`, not dirty), default clocks; 24 runs, none redone, `foreign_procs` empty in all.

**Command.**
```
bash experiments/isolation/run_G31_sm-share.sh           # resumable
bash experiments/isolation/run_G31_sm-share.sh metrics   # re-derives outputs/isolation/G31/metrics.json
```

**Result.**
Step 0: 16.32 updates/s at 100% of the SMs, 11.73 at 35% (0.72x; median service 60.6 against 84.9 ms), so the share binds and step 1 ran.

r = 10 (demand 20 updates/s, above the server's 15.7):

| arm | normal users within SLO, r1, r2 | normal worst p95 (s) | normal service p50 (ms) | heavy served (/s) | heavy service p50 (ms) | served (/s) | Jain | GPU MiB | power (W) | J / update |
|---|---|---|---|---|---|---|---|---|---|---|
| `fifo` | 0, 0 | 11.9, 12.5 | 62.8 | 7.9 | 62.8 | 16.1 | 0.97 | 4,738 | 280 | 17.4 |
| `rr` | **10, 10** | **0.125, 0.125** | 63.1 | 5.8 | 63.0 | 15.8 | 1.00 | 4,738 | 277 | 17.5 |
| `ts2` | 0, 0 | 15.2, 15.1 | 134.5 | 7.4 | 134.6 | 15.0 | 0.94 | 8,627-8,931 | 276 | 18.3 |
| `mps2` | 0, 0 | 13.8, 13.7 | 129.8 | 7.7 | 129.9 | 15.6 | 0.96 | 9,052 | 291 | 18.7 |
| `cap` | **10, 10** | **0.130, 0.127** | 91.1 | 5.1 | 205.4 | 15.1 | 1.00 | 8,342-8,742 | 288 | 19.0 |

- **The SM cap isolates as well as round-robin**: all 10 normal users within the SLO at 0.13 s worst p95, against 0.125 under `rr`; the heavy user gets its max-min fair share in both (Jain 1.00).
- **A second process alone isolates nobody**: under time-slicing or MPS without a cap, the two processes split the GPU about evenly, each update takes 130-135 ms, the normal process needs 1.3 s of work per second, and every normal user misses the SLO (13.7-15.2 s), worse than one `fifo` process.
- **The cap's isolation is not free**: the normal users' updates take 91 ms against 63 under `rr` (1.45x), since the heavy process still runs beside them on the remaining SMs and shares memory bandwidth; 10 of them then use about 0.91 s of their process's second, so the normal process has almost no headroom left, where `rr` would admit about 5 more users. Total served 15.1 against 15.8 updates/s (-4.3%); a second process holds 3.6-4.0 GB more; energy per update 19.0 against 17.5 J (+8.5%).

r = 5 (demand 15, just below capacity): every arm passes (worst p95 0.12-0.13 s for `fifo`, `rr`, `cap`; 0.16 `mps2`; 0.19-0.24 `ts2`), all serving 15.0 updates/s; the normal users' updates take 90-98 ms in every two-process arm against 62 in one process; 18.1-18.2 J per update in one process against 18.3-19.1 in two.

**Null.**
`fifo`: the same scenario on one process with the server as it was, interleaved at every r and repeat; `ts2` and `mps2`: the same two processes as `cap` without the share, which separates the effect of the cap from that of the second process.

**Against the predictions registered in the runner header.**
- P1 r = 10: `fifo`'s normal users all miss the SLO, `rr`'s all meet it: **holds** (0 and 10 of 10 in both repeats).
- P2 r = 10: `ts2` and `mps2` leave at least half the normal users outside the SLO: **holds** (all 10 miss in both).
- P3 r = 10: `cap` keeps every normal user within the SLO, worst p95 0.1-0.6 s: **holds** (0.127-0.130 s).
- P4 r = 10: `cap` serves 5-25% fewer updates than `rr`; heavy user 2-5 /s under `cap`, 4.5-5.5 under `rr`: **refuted**, all three just outside, in the cap's favour: 4.3% fewer, 5.1 /s under `cap`, 5.8 /s under `rr`.

**Cost.**
43 min wall clock for the 24 runs (13:13-13:56Z), plus about 2 min of checks; the lab's own GPU, no charge.

**What it overturns.**
- G26 found that a second process adds no capacity; G31 finds that without a share it also removes isolation: an extra process is only useful with a cap on it.
- Hardware-layer isolation (an MPS SM cap) and software-layer isolation (round-robin in one process) give the same latency protection here, but the cap costs 4% of throughput, 3.6-4.0 GB, 8.5% more energy per update, and 45% longer updates for the protected users, leaving them little headroom. On this GPU the application-layer scheduler is the better isolation mechanism; the cap is the fallback when the tenants cannot share one process.
- Not tested: other shares (35% only), more normal users under `cap` (the 1.45x service suggests about 10 is its limit), and the cause of the slowdown beside the capped process (SM sharing or memory bandwidth; Nsight would tell).

---

## G32 - Serving backlogged users in proportion to their weights (stride scheduling, like cgroup's cpu.weight) gives every user 0.99-1.02 of its weighted share, and under 15% overload keeps 6 premium users at weight 4 within the SLO (worst p95 0.16-0.24 s) while 12 best-effort users absorb the overload; round-robin and FIFO leave all 18 users at about 8 s

**Question.**
Issue #5, weighted allocation.
G21 and G31 isolated normal users from one heavy user by giving every user an equal share.
Does a scheduler that serves backlogged users in proportion to their weights, as cgroup's `cpu.weight` does for CPU time, give each user its weighted share of the GPU? And can weights keep a premium class within the SLO when the server is overloaded?
Registered in plan mode, approved 2026-12-05.

**Setup.**
- Lane: exploratory; registration in the runner header (fa7e306), as approved in plan mode.
- `bench/capacity.py --policy wfq --weights` (8dee6ab): stride scheduling (`Stride`, Waldspurger and Weihl 1995; Linux CFS's vruntime is the same idea). The released user with the lowest pass goes next, and serving it advances its pass by 1 / weight. A user returning from idle starts at the pass of the last update served, so idling earns no credit.
- Server: G22's (OptD with pinned frames, ViT-L depth, batch 1, 3 warm-ups, compile off), 60 s, SLO p95 <= 1 s with every expected update, phases evenly staggered.
- `shares`: 12 users at 4 keyframes per second (demand 48 updates/s, about 3x the server), weights 1, 2 and 4 (4 users each). Arms `rr` (G21, the matched control) and `wfq`.
- `tiers`: 18 users at 1 Hz (demand 18, about 15% over the server's 15.7): 6 premium at weight 4 and 12 best-effort at weight 1. Arms `fifo` (the server as it was), `rr` and `wfq`.
- Arms interleaved per scenario and repeat, 2 repeats.
- A user's share is its weighted max-min fair share of the run's own total served: users asking less than their weighted part get what they ask, and the rest is split by weight (`probes/stride_check.py check_run`).
- Bug checks, exit 3 on failure, all passed:
  - `probes/stride_check.py` simulated cases (STRIDE_OK): weighted counts within one service of the share; equal weights take turns; no burst after idling;
  - `probes/scheduler_check.py`;
  - every run's ready lines carry its arm's policy, period and weight;
  - no crash or OOM;
  - `rr` 0 round-robin violations.
- Run 2026-12-05 12:11-12:29Z at fa7e306 (every `meta.json`, not dirty), default clocks; 10 runs, none redone, `foreign_procs` empty in all.

**Command.**
```
bash experiments/isolation/run_G32_weights.sh           # resumable
bash experiments/isolation/run_G32_weights.sh metrics   # re-derives outputs/isolation/G32/metrics.json
```

**Result.**

`shares` (all 12 users backlogged; no user can meet the SLO at 3x overload):

| arm | served / share (r1, r2) | served per user, weight 1 / 2 / 4 (/s) | served (/s) | J / update |
|---|---|---|---|---|
| `rr` | 1.000-1.000, 0.989-1.002 | 1.33 / 1.33 / 1.33; 1.30 / 1.30 / 1.29 | 16.00, 15.57 | 17.6, 17.9 |
| `wfq` | **0.993-1.015, 0.989-1.019** | **0.57 / 1.12 / 2.23; 0.57 / 1.12 / 2.21** | 15.63, 15.57 | 18.0, 18.0 |

`tiers` (6 premium at weight 4, 12 best-effort at weight 1):

| arm | premium in SLO | premium worst p95 (s) | premium served (/s per user) | best-effort in SLO | best-effort p95 (s) | best-effort served (/s per user) | served (/s) |
|---|---|---|---|---|---|---|---|
| `fifo` | 0, 0 of 6 | 7.93, 8.03 | 0.87 | 0, 0 of 12 | 7.9-8.2 | 0.88 | 15.77, 15.73 |
| `rr` | 0, 0 of 6 | 8.19, 8.08 | 0.87 | 0, 0 of 12 | 8.1-8.3 | 0.87-0.88 | 15.68, 15.72 |
| `wfq` | **6, 6 of 6** | **0.21, 0.24** | 1.00 | 0, 0 of 12 | 11.7-12.7 | 0.81 | 15.73, 15.68 |

- **The weights hold**: under `wfq` every user's served rate is 0.99-1.02 of its weighted share, and the classes run at 1 : 1.96 : 3.89-3.91.
- **Weights turn an overload that every user shares into one that only the low class carries**:
  - with equal shares (`fifo` or `rr`), 15% overload puts all 18 users at about 8 s p95;
  - under `wfq` the premium users ask for less than their weighted part (1 of about 1.7 updates/s each: 15.7 x 4 / 36), so they are served in full at 0.16-0.24 s p95, and the 12 best-effort users split what is left (0.81 /s each, 12 s p95).
- **Weighting costs no work**: total served is within 1.2% of `rr`'s, and energy per update is 17.6-18.2 J in every arm. With equal periods `fifo` shares as evenly as `rr` (Jain 0.9999).

**Null.**
`rr`: the same scenarios and server with equal turns (G21's policy), interleaved at every scenario and repeat. `fifo` in `tiers`: the server as it was.

**Against the predictions registered in the runner header.**
- P1 `shares`, `wfq`: every user within 5% of its weighted share, and the classes at 1 : 2 : 4 within 5%: **holds** (0.989-1.019; 1 : 1.96 : 3.91).
- P2 `shares`, `rr`: every user within 5% of an equal share: **holds** (0.989-1.002).
- P3 `shares`: total served under `wfq` within 3% of `rr`'s: **holds** (15.60 against 15.79 /s on average, -1.2%).
- P4 `tiers`, `wfq`: all 6 premium users within the SLO at worst p95 <= 0.3 s, and every best-effort user outside it: **holds** (6 of 6 at 0.16-0.24 s; 0 of 12).
- P5 `tiers`, `rr` and `fifo`: all 18 users miss the SLO: **holds**.

**Cost.**
18 min wall clock for the 10 runs (12:11-12:29Z), plus about 1 min of checks; the lab's own GPU, no charge.

**What it overturns.**
- Nothing measured before; this extends G21's equal shares to weighted shares.
- With weights, admission control is no longer the only answer to overload: a server can serve a paying class within the SLO beyond capacity and let a best-effort class degrade. This is cgroup `cpu.weight` applied to GPU updates in the application layer.
- Not tested:
  - weights combined with `--admission` or `--latest-wins` (the best-effort class would then drop stale keyframes instead of queueing for 12 s);
  - a premium class that itself asks for more than its weighted part.

## G28 - The browser viewer adds about 50 ms (p50) between the server's result and the user's screen, applies an update in 9-10 ms and holds 60 fps with one view or four views in one page

**Question.**
Issue #3. The server side's latency is known (G16, G20); the browser's part never was.
On one desktop, how long does the viewer take to apply one StreamSplat update, how smooth are its frames, and how long from a keyframe's release to the user seeing its result?
And does one page drawing four users' results (the monitor) cost frames?

**Setup.**
- Lane: exploratory; registration in the runner header (c275daa), approved in plan mode on 2026-12-08; amended the same day after a failed first attempt (62251e3, approved in the conversation because the plan-approval dialog failed; predictions unchanged).
- Browser side only, no GPU server: `viewer/` (WebSplatter @ 16bb06e plus `viewer/src/ssu/`) against `viewer/ssu/fake-server.mjs`, which speaks #20's protocol and answers each keyframe with one of G20's q8 recordings after a made-up service time (65 ms +- 10%). Server, page server and browser run on the same machine, so there is no network and one clock.
- Machine: desktop, Ryzen 7 7700, 31 GB, NVIDIA RTX 3060 12 GB (driver 610.88), Windows 11 26H2, Chrome 158.0.8127.37 (WebGPU adapter nvidia / ampere), WSL2 for the servers (Node 18.19.1); one display reported at 59 Hz (16.9 ms).
- Arm A: one user, `user.html` with the moving test pattern (no camera here), `--capacity 1`. Arm B: `monitor.html` drawing four users' forwarded results (`/control?preview=1`, four iframes, one GPUDevice each), `--sim-users 4`. Each arm 2 runs of 60 s after a 5 s warm-up, one page open at a time, in front.
- Measured in the page: apply time (parse + evaluate + `writeBuffer` until `onSubmittedWorkDone`), the interval between animation frames, and in arm A capture request to first drawn frame. From the server's `--log`: `update.latency` (release to server end) and `shown.e2e` (release to the browser's `shown`); browser part = e2e - latency for the same keyframe. `shown` is sent after two animation frames and `onSubmittedWorkDone`, so it lands up to about two frames after the frame that first shows the result.
- Validity (the amendment): a page that turns hidden throws its window away and warms up again; a view counts only with >= 90% of the display's frames and of the updates sent.
- First attempt, 2026-12-08 12:08-12:15Z, thrown away: the Chrome window was covered by another window during the runs, Chrome on Windows stopped drawing it, and the views applied 0-25 updates and drew 1-1,402 frames in 60 s. Kept at `outputs/viewer/G28-attempt1-occluded`; all four runs fail the validity rule.
- Runs: 2026-12-08 13:23:10-13:31:55Z at 62251e3. Arm B run 2 threw away one window (the page was hidden once) and measured a full 60 s after it.

**Command.**
```
bash experiments/viewer/run_G28_viewer-browser.sh           # prints the four URLs to open in Chrome, then the tables
bash experiments/viewer/run_G28_viewer-browser.sh metrics   # re-derives outputs/viewer/G28/metrics.json
```

**Result.**
Every view of every run is valid (3,592-3,602 frames, 59-60 updates in 60 s).

| Run | Views | Apply to GPU done p50 / p95 (ms) | CPU part p50 (ms) | Frame interval p50 / p99 (ms) | fps |
|---|---|---|---|---|---|
| A 1 | 1 | 9.3 / 13.6 | 8.5 | 16.7 / 16.7 | 60.0 |
| A 2 | 1 | 9.7 / 15.3 | 9.0 | 16.7 / 16.7 | 59.8 |
| B 1 | 4 | 9.2-10.3 / 15.6-17.0 | 8.5-9.2 | 16.7 / 16.8 | 60.0 |
| B 2 | 4 | 9.1-9.4 / 14.4-15.0 | 8.2-8.6 | 16.7 / 16.8 | 60.0 |

| Arm A | Results | End to end p50 / p95 (ms) | Server p50 (ms) | Browser part p50 / p95 (ms) | Capture to drawn p50 (ms, page clock) |
|---|---|---|---|---|---|
| Run 1 | 59 | 120 / 123 | 65 | 53 / 60 | 126 |
| Run 2 | 59 | 107 / 123 | 65 | 47 / 58 | 121 |

- Applying an update is almost all CPU: 8-9 ms of the 9-10 ms is parsing and evaluating 73,728 Gaussians in JavaScript; the GPU copy adds about 1 ms.
- Four views in one page cost nothing measurable on this GPU: each view still applies in 9-10 ms and every frame comes at the display's rate.
- The browser part, 47-53 ms at p50, is the apply (about 10 ms) plus waiting for the frame that draws it and the two-frame wait before `shown` (2-3 frames at 16.7 ms); end to end stays near 120 ms against the 1 s SLO.

**Against the predictions registered in the runner header.**
- P1 apply p50 <= 20 ms in every view: **holds** (9.1-10.3 ms).
- P2 arm A frame interval p50 within 10% of the refresh interval, p99 <= 2x: **holds** (16.7 / 16.7 ms against 16.9 ms).
- P3 arm B frame interval p99 <= 2x the refresh interval: **holds** (16.8 ms).
- P4 arm A end to end p95 <= 250 ms: **holds** (123 ms).
- P5 arm A browser part p50 <= 80 ms: **holds** (47-53 ms).

**Cost.**
About 10 minutes of a person opening four pages, plus the failed attempt; no GPU server.

**What it does not show.**
- The real server, network and camera: the fake server's 65 ms service time stands in for the GPU, all on one machine. With the real server the server part is G16/G20's, plus the network.
- Headroom: the display's vsync caps frames at 59-60 Hz, so a 60 fps result says only that the viewer keeps up, not how much faster it could go. A heavier view, or more views, is #8 (shared GPUDevice, a noisy neighbour).
- One machine, one browser, one clip shape (73,728 Gaussians, q8).

**What it overturns.**
Nothing; it is the first measurement of the browser side.

---

## G33 - Evaluating StreamSplat's Gaussians on the GPU cuts the browser's CPU time per update from 8-9 ms to 0.5 ms, and evaluating them every frame to replay the motion costs 0.26 ms of GPU per frame

**Question.**
Issue #8, items 1 and 3. G28 found that applying one update in the browser takes 9-10 ms, 8-9 ms of it JavaScript evaluating 73,728 Gaussians on the CPU, and that the picture changes once per update.
Does evaluating on the GPU remove that CPU time, and can the GPU afford evaluating every frame so that the motion between two keyframes plays out (replay) instead of the picture jumping?

**Setup.**
- Lane: exploratory; registration in the runner header (4f97cb0), approved in plan mode on 2026-12-08; amended on 2026-12-09 (963bbbf, plan mode) so that no person has to open the pages. Predictions, arms, order and validity unchanged by the amendment.
- GPU path (`ssu_gpu=1`): the CPU reads the SSU1 header and copies the raw payload (q8, 2.07 MB) to the GPU; `viewer/src/ssu/ssu-eval.wgsl` dequantises it and applies `evaluateAt`'s formulas, writing the renderer's own buffers. Replay (`ssu_interp=replay`): the evaluation runs every frame through `GaussianRenderer.pre_frame` at t = (now - arrival) / 1 s, clamped to 1. CPU path: G28's.
- Fake server, recordings and machine as in G28 (RTX 3060, Chrome 158, Windows 11, one display at 59 Hz). Every arm with GPU timestamps (`gpu_timing=1`): per frame, the renderer's cull, preprocess, sort and render passes, and the evaluation pass when it ran.
- Arms, in this order and then again, 60 s after a 5 s warm-up: A-cpu, A-gpu, A-replay (one user, test pattern, `--capacity 1`), B-cpu, B-gpu (monitor with four views, `--sim-users 4`).
- Differences from G28's procedure (the amendment): the runner opened a new Chrome window (own temporary profile, maximised, no remote debugging) on `viewer/bench.html`, which ran the ten pages one after another, with `--disable-backgrounding-occluded-windows --disable-renderer-backgrounding --disable-background-timer-throttling`, so a covered window keeps drawing. All ten runs share these flags; G28 ran with default flags and a person opening the pages.
- Validity as in G28, plus: an arm A run needs >= 90% of its results shown in its own server's log. Bug check: in every GPU view, the first update evaluated on the GPU against `evaluateAt` on the CPU, the error normalised by each output component's largest magnitude, <= 1e-5.
- Before the runs: an attempt on 2026-12-08 waited 2 h for a person and measured nothing (removed); a smoke test of the automatic path with 5 s windows on 2026-12-09 (scratch outputs, numbers seen, not results, predictions unchanged).
- Runs: 2026-12-09 03:51:31-04:02:44Z at 963bbbf, no window thrown away.

**Command.**
```
bash experiments/viewer/run_G33_gpu-eval.sh           # opens Chrome on bench.html, runs the ten pages, prints the tables
bash experiments/viewer/run_G33_gpu-eval.sh metrics   # re-derives outputs/viewer/G33/metrics.json
```

**Result.**
Every view of every run is valid (59-60 updates, 60 fps); bug check: worst normalised error 2.6e-7.

| Arm | Views | CPU time per update p50 (ms) | Apply until GPU done p50 / p95 (ms) | Frame interval p50 / p99 (ms) | GPU per frame p50 / p99 (ms) | Evaluation pass p50 (ms) |
|---|---|---|---|---|---|---|
| A-cpu | 1 | 8.1-8.2 | 8.5-8.7 / 10.1-13.7 | 16.7 / 16.7 | 3.15-3.21 / 5.57-6.68 | - |
| A-gpu | 1 | 0.53 | 3.8-4.0 / 7.4-8.2 | 16.7 / 16.7 | 3.15 / 4.98-5.51 | - |
| A-replay | 1 | 0.52 | 3.8-4.0 / 7.5-9.0 | 16.7 / 16.7 | 3.41-3.47 / 5.18-5.64 | 0.26 |
| B-cpu | 4 | 8.2-9.3 | 8.8-9.9 / 14.3-35.9 | 16.7 / 16.7 | 3.01-3.74 / 3.54-4.52 | - |
| B-gpu | 4 | 0.51-0.55 | 3.6-4.1 / 6.5-7.8 | 16.7 / 16.7 | 3.08-3.74 / 3.54-4.26 | - |

| Arm A | End to end p50 / p95 (ms) | Server p50 (ms) | Browser part p50 / p95 (ms) |
|---|---|---|---|
| A-cpu runs 1, 2 | 122 / 124, 106 / 123 | 63, 64 | 51 / 62, 44 / 53 |
| A-gpu runs 1, 2 | 106 / 122, 105 / 108 | 66, 65 | 42 / 58, 40 / 49 |
| A-replay runs 1, 2 | 106 / 109, 105 / 121 | 66, 65 | 40 / 48, 40 / 59 |

- The CPU time per update falls from 8-9 ms to 0.5 ms (header and one 2 MB copy); the time until the GPU has the evaluated Gaussians falls from 8.5-9.9 ms to 3.6-4.1 ms.
- With four views in one page the CPU path's tail grows (p95 14-36 ms), the GPU path's does not (p95 6.5-7.8 ms). Probably the four same-origin iframes share one renderer process, so their evaluations queue on one main thread; not measured directly.
- Evaluating every frame (replay) adds about 0.26-0.3 ms of GPU per frame; the whole frame stays near 3.4 ms of the 16.9 ms a frame lasts; sorting (1.1-2.4 ms) and drawing (0.6-2.0 ms) remain the largest stages.
- Pooled over both runs, the browser part of end to end is 5 ms lower with the GPU path (P3).
- Not judged, as registered: replay shows the newer keyframe one period later by design; the end to end above is to the update's first drawn frame (t = 0), not to the newer keyframe at t = 1. During replay the middle frames look blurred: StreamSplat fades the older keyframe's Gaussians out and the newer one's in, and at 1 keyframe per second its novel frames score 17.7 dB (G24) against about 37 dB at keyframes.
- #8 item 3 (no hitch on an update): with the CPU work gone an update costs one 2 MB `writeBuffer`; WebGPU orders it between two submits, so no frame mixes old and new data and no second buffer is needed. Every arm kept 60 fps at p99.

**Against the predictions registered in the runner header.**
- P1 A-gpu and B-gpu CPU time per update p50 <= 1 ms: **holds** (0.51-0.55 ms).
- P2 the evaluation pass p50 <= 0.3 ms: **holds** (0.26 ms).
- P3 browser part p50, A-cpu minus A-gpu, 3-10 ms: **holds** (5 ms).
- P4 frame interval p99 <= 2x the refresh interval in every arm: **holds** (16.7 ms).
- P5 A-replay GPU per frame p99 <= 8 ms: **holds** (5.18-5.64 ms).

**Cost.**
About 11 minutes of an unattended Chrome window, plus the 5 s smoke test; no GPU server.

**What it does not show.**
- A weaker device: on this desktop the CPU path was already fast enough for 60 fps; the gain matters where JavaScript is slower (laptops, phones), which was not measured.
- Exact sub-millisecond GPU times: Chrome may coarsen WebGPU timestamps without its developer flag, so 0.26 ms is approximate.
- The real server, network and camera, as in G28.

**What it overturns.**
Nothing. It extends G28: the CPU part G28 measured is now optional.

---

## G34 - The live server, with real WebSocket users uploading JPEGs over loopback, serves 20 users at 1 Hz within the SLO (worst p95 0.27-0.44 s at 20 users); 21 and 22 pass one repeat of two. Outside the GPU loop an update spends 7 ms. Its admission control admits 22 of 30, and 1-4 of them miss the SLO, consistent with its update-time estimate falling to 38-40 ms while few users are served, against 45-46 ms at 20 users

**Question.**
Issues #20 and #3. Every capacity so far (G16-G32) simulated its users inside the server process. The live server (`bench/live_server.py`, #28) takes real WebSocket connections: it receives a JPEG, decodes it on a CPU thread, runs StreamSplat, encodes q8, sends it, and gets `shown` back.
How many users does it keep within the SLO, how much of the end-to-end time is outside the GPU, and does its admission control admit only users it can serve?

**Setup.**
- Lane: exploratory; registration in the runner header, approved in plan mode on 2026-12-09 (2b84ecd, cherry-picked from c2bdcde).
- Server: `bench/live.sh` defaults (OptD, ViT-S depth, round-robin, capture phases spread over the period, JPEG decode on 2 CPU threads, q8, period 1 s); a fresh server for every run.
- Users: `probes/live_client.py` in the same image, N headless users over loopback, one connecting every 0.25 s, each uploading a 512x288 KITTI-360 JPEG (quality 90) per capture, 60 s.
- SLO: a result for every uploaded keyframe except keyframe 0 and the last, and p95 of e2e (the JPEG's arrival to `shown`) <= 1 s. A run passes when every admitted user meets it.
- Step 1: admission off, N = 18-26, 2 repeats, G2's stopping rule; capacity = the largest N where both repeats pass. Step 2: the server's admission (margin 0.89), 30 users offered, 2 repeats.
- Contamination (redo): more than one GPU process, or CPUs over 25% busy on average. Bug checks: the client's protocol checks and no traceback in the server log.
- Machine: the RTX 6000 Ada on host t-3dgs-01-linux, driver 595.91.07 and max SM clock 3105 MHz in every run's `meta.json` (the metrics command prints it). The host was not recorded in `meta.json` then; the runner now records it. G36 (#34) measured driver 595.112.07 on another machine.
- Runs: 2026-12-09 12:19-12:52Z, after 2b84ecd. No run contaminated (one GPU PID everywhere, CPUs 3.9-10.7% busy), none redone; bug checks passed. Step 1 stopped after N = 24.

**Command.**
```
bash experiments/live/run_G34_live-capacity.sh           # step 1 and step 2, resumable
bash experiments/live/run_G34_live-capacity.sh metrics   # re-derives outputs/live/G34/metrics.json
```

**Result.**

| N | Pass (r1, r2) | Worst e2e p95 (s) | Median e2e p50 (ms) | Outside GPU loop p50 (ms) | Service p50 (ms) | Updates/s | Queue drops | J per update |
|---|---|---|---|---|---|---|---|---|
| 18 | yes, yes | 0.180, 0.179 | 53, 53 | 6.9, 6.8 | 42.3, 42.5 | 17.1, 16.9 | 0, 0 | 13.2, 13.4 |
| 19 | yes, yes | 0.227, 0.231 | 64, 65 | 6.7, 7.0 | 43.8, 43.9 | 17.8, 18.0 | 0, 0 | 13.0, 12.9 |
| 20 | yes, yes | 0.270, 0.438 | 99, 108 | 7.8, 7.4 | 44.3, 45.6 | 18.7, 18.7 | 0, 0 | 12.9, 12.8 |
| 21 | no, yes | 1.029, 0.944 | 130, 197 | 7.1, 7.1 | 45.8, 46.3 | 19.6, 19.6 | 1, 0 | 12.6, 12.7 |
| 22 | no, yes | 1.030, 0.531 | 435, 131 | 7.0, 6.7 | 46.2, 44.9 | 19.8, 20.5 | 32, 0 | 12.7, 12.5 |
| 23 | no, no | 1.040, 1.049 | 448, 489 | 7.1, 6.7 | 45.3, 45.9 | 20.2, 20.0 | 72, 83 | 12.4, 12.4 |
| 24 | no, no | 1.042, 1.048 | 485, 487 | 7.0, 6.7 | 46.1, 45.3 | 19.7, 20.2 | 145, 118 | 12.6, 12.4 |

| Step 2 | Admitted / refused | Users missing the SLO | Worst e2e p95 (s) | Median e2e p50 (ms) | Queue drops |
|---|---|---|---|---|---|
| r1 | 22 / 8 | 4 | 1.034 | 192 | 6 |
| r2 | 22 / 8 | 1 | 1.004 | 137 | 0 |

- Capacity 20. The server saturates near 20 updates/s, so 21 and 22 users sit at the edge: one repeat passes, the other builds a queue.
- The service time grows with load, from 42 ms at 18 users to 45-46 ms from 20 users on; the e2e median rises from 53 ms to about 0.45 s once the queue builds.
- Outside the GPU loop (e2e minus the server's arrival-to-encoded time), an update spends 6.7-7.8 ms at the median at every N: JPEG decode, encoding hand-off, the WebSocket send and `shown` over loopback.
- The client's capture-to-result time matches the server's e2e within 1 ms at the median.
- GPU power 225-258 W; 12.4-13.4 J per update, falling slightly with load. The metrics command prints power, J per update and each run's CPU busy (from `contamination.txt`).
- Admission: the warm-up measured 48.2 and 43.6 ms per update ("admits about 18" and "about 20"), but the estimate the server admitted with (load / users at each admission) fell to 38.1-40.0 ms. The estimate is an EWMA of measured updates, and while few users are served each update is faster. It admitted the 21st and 22nd users on that low estimate; at 22 users the service time is 45 ms, and 1-4 users missed the SLO. This is consistent with the low estimate causing the over-admission, but no arm tests it (see below).

**Against the predictions registered in the runner header.**
- P1 capacity 21-24, refuted below 19 or above 25: **not refuted, below the estimate** (20).
- P2 worst e2e p95 at the capacity 0.2-1.0 s; at N = 18 median e2e 50-200 ms: **holds** (0.27-0.44 s; 53 ms).
- P3 step 2 admits 19-24 and every admitted user meets the SLO: **refuted** (22 admitted in both repeats, within range, but 4 and 1 users missed the SLO, worst p95 1.034 and 1.004 s).
- P4 outside the GPU loop under 20 ms at the median at N = 18: **holds** (6.8-6.9 ms).

**Cost.**
About 34 minutes of GPU, unattended.

**What it does not show.**
- A real network: every user is on loopback; Wi-Fi or the internet adds its own delay and jitter.
- Real cameras and browsers: the users are headless clients replaying one clip; G28 and G33 measured the browser side.
- Whether admission with the loaded service time (45-46 ms) admits exactly 20: the fix is not run here and needs its own registration.

**What it overturns.**
Nothing outright. G19's admission rule (admit while (admitted + 1) / period <= margin x the measured rate) assumes the measured rate holds under load; here the EWMA measured at low load was 38-40 ms against 45-46 ms at 20 users, and the server admitted 22. This questions the rule for the live server, within this setup (one clip, loopback, margin 0.89), but does not refute G19.

---

## G36 - On 2026-12-11, under driver 595.112.07, G16's baseline does not hold: back to back `fast` runs 14% slower (10.02 against 11.64 updates/s) and `depthbf16` 14% on the mean of a stalled and a clean repeat (13.56 against 15.71; -22% and -5%), and neither 10 (`fast`) nor 14 (`depthbf16`) users pass at 1 Hz; G16's own code is as slow, so a code change is not the cause

**Question.**
G16 and G18 ran under NVIDIA driver 595.91.07.
An unattended upgrade installed 595.112.07 on 2026-12-05, and its kernel module has been loaded since 2026-12-09 12:45Z.
Does G16's baseline still hold: each arm's back-to-back rate, the `depthbf16`/`fast` ratio, and the 1 Hz capacity of 10 and 14 users?
Registered in plan mode as G34 (plan `misty-painting-summit`, step 0), approved 2026-12-09.
It is G36 because G34 and G35 were taken by open PRs #32 (live server capacity) and #31 (review findings) before it ran; the new number was approved in plan mode on 2026-12-11.

**Setup.**
- Lane: quotable verification, like G18; the registration and its operational reading are in the runner header, committed before the run (1b2d9c1). Every `meta.json` and every step stamp is at 1b2d9c1, not dirty.
- Method, as registered:
  - reproduce.sh's own `smoke()`, with only its output directory changed: G16's step 0 for `fast` and `depthbf16` (one user back to back, 20 updates after 3 warm-ups, 2 repeats, interleaved), then G8's full-precision quality on car-shadow and judo;
  - the top branch's default settings back to back (OptD with pinned frames and ViT-S depth, G23's `vits` arm, 2 repeats); develop 5adf04e is the top branch, with every PR merged;
  - a 1 Hz grid with G16's step-2 protocol (60 s, evenly staggered phases, 3 warm-ups, compile off) for `fast` at N = 10, 11 and `depthbf16` at N = 14, 15, interleaved per N, 2 repeats;
  - `probes/pinned_upload_check.py`, and G31's MPS step 0 (one user, 60 updates, 100% then 35% of the SMs, 2 repeats).
- Criterion, registered (G18's standard): each arm's rate within ±5% of G16, the ratio within ±5% of 1.350, and capacity still 10 (`fast`) and 14 (`depthbf16`), read as both repeats passing at 10 / 14 and at least one failing at 11 / 15. Report only: the default-settings rate and G31's 35%/100% ratio; `pinned_upload_check` passes by its own assertions.
- Before the run, after a review of the runner (all in 1b2d9c1, before any timed run):
  - the quiet-CPU wait passed its load to awk as `load`, a gawk builtin, so it would have waited forever; it was renamed and checked with fake loads below and above 8;
  - a grid run that `measure` gives up on is a bug (exit 1), never a capacity change;
  - `/proc/loadavg` is sampled every 5 s while each step runs, a record and not a pass rule;
  - a GPU dry run (`capacity.py --dry-run` with the default-settings flags, `outputs/scratch/g36-dry`) passed; not a result.
- CPU: the 10-minute quiet wait ended at 09:26:08Z (60 samples, last 1-minute load 0.35). The largest 1-minute load while each step ran: pinned check 0.43, smoke 3.71, default settings 2.27, grid 6.93, MPS 6.55.
- Run 2026-12-11 09:26:18-09:53:28Z on the RTX 6000 Ada (a VMware guest with the GPU passed through), default clocks, driver 595.112.07 in every stamp, image streamsplat:5d686e9 sha256:1d92e87c0ede. 18 timed runs, none redone, `foreign_procs` empty in all, no crash or OOM.
- Added after the result, not registered, no pass rule (b45a12c): a matched control for the code.
  G16's step 0 for both arms at the tag's code (`full-2026-11-25`, the published code, in a detached worktree) and at this commit's, interleaved per arm and repeat, 2 repeats.
  Run 09:54:48-10:02:50Z, largest 1-minute load 4.23; 8 runs, none redone, none contaminated; `meta.json` at 1c8fb29 (the tag) and b45a12c, not dirty.
- Added to `metrics` after a review of this entry, no new run (7c5a519): each smoke repeat's `depthbf16`/`fast` ratio, its per-update service and `nvidia-smi` samples, and the grid's and the post-hoc control's ratios.

**Command.**
```
bash experiments/capacity/run_G36_driver-recheck.sh           # resumable; the registered steps
bash experiments/capacity/run_G36_driver-recheck.sh control   # the post-hoc control, not registered
bash experiments/capacity/run_G36_driver-recheck.sh metrics   # re-derives outputs/capacity/G36/metrics.json, which holds every number below
```

**Result.**

| Back to back | G36 runs | G36 mean | G16 | Change |
|---|---|---|---|---|
| `fast`, updates/s | 10.02, 10.02 | 10.02 | 11.64 | -13.9% |
| `depthbf16`, updates/s | 12.22, 14.89 | 13.56 | 15.71 | -13.7% |
| ratio | 1.220, 1.486 | 1.353 | 1.350 | +0.2% |

- Service p50: `fast` 98.6 and 99.0 ms, of which the depth stage 54.3 and 54.7 ms; `depthbf16` 66.7 and 65.9 ms, depth stage 30.2 and 28.9 ms.
- `depthbf16` r1 stalled in its last 6 updates: the first 14 took 62-79 ms of service (depth stage 27-42 ms), the last 6 took 91-141 ms (depth stage 56-105 ms).
  The one `nvidia-smi` sample inside the stall read 26% GPU utilization, against 96-98% in the other `depthbf16` samples of both repeats, so the GPU sat mostly idle.
  No foreign process was on the GPU and the 1-minute load was 2.0-2.1 (`smoke/loadavg.txt`), so the runner, which redoes only runs with a foreign GPU process, kept the run, and the registered mean includes it; it was not redone, and its cause was not recorded.
- Alone, `depthbf16` r1 is 12.22 updates/s (-22.2%) and r2 14.89 (-5.3%); G16's two repeats differ by 1.6%.
  The post-hoc control's four `depthbf16` runs gave 13.31-13.99 (-11% to -15%).
- Per repeat the ratio is 1.220 (-9.7%) and 1.486 (+10.1%), both outside ±5%; only their mean lands at 1.353, so the smoke alone does not pin the ratio down.
  Two unregistered measures put it within 5%: the post-hoc control below (1.399 at the tag's code, 1.384 at this commit's), and the grid's served rates at N = 15 (`depthbf16`) over N = 11 (`fast`), 1.442 against G16's 1.435 at the same points (+0.4%).
- Quality: all 64 windows of car-shadow and judo equal G8's bitwise (largest change 0.0 dB). The computation is unchanged; only its speed moved.

1 Hz grid (pass = p95 <= 1 s with 60/60 updates and no OOM):

| Arm, N | G36 r1; r2: verdict, worst p95 (s), fewest updates | Served (updates/s) | Service p50 (ms) | G16 r1; r2 |
|---|---|---|---|---|
| `fast`, 10 | fail 2.34 58/60; fail 3.15 57/60 | 9.61, 9.48 | 103.0, 104.6 | pass 0.094; pass 0.100 |
| `fast`, 11 | fail 8.08 52/60; fail 7.92 52/60 | 9.49, 9.52 | 104.2, 104.0 | fail 3.62; fail 3.59 |
| `depthbf16`, 14 | fail 2.03 59/60; fail 1.84 59/60 | 13.54, 13.56 | 72.4, 72.2 | pass 0.074; pass 0.087 |
| `depthbf16`, 15 | fail 5.25 55/60; fail 4.85 55/60 | 13.65, 13.77 | 72.6, 71.8 | pass 0.376; fail 1.130 |

- Saturated, the server now serves 9.5-9.6 updates/s with `fast` and 13.5-13.8 with `depthbf16`, below the 10 and 14 the users ask for, so both arms fail at G16's capacity.
- N below 10 and 14 was not run, so the new capacities are not measured; the served rates put them at most 9 and 13.

Report only (no registered threshold):
- Default settings (OptD, pinned frames, ViT-S): 22.41 and 22.41 updates/s, 0.911x G23's `vits` (24.52, 24.67); service p50 44.5 ms, depth stage 6.9-7.0 ms.
- G31's MPS step 0: 14.99 and 15.05 updates/s at 100% of the SMs, 11.45 and 11.42 at 35%; ratio 0.761 against G31's 0.72 (16.32 and 11.73).
- `pinned_upload_check`: PINNED_UPLOAD_OK.

Post-hoc control (not registered; updates/s back to back):

| Arm | Tag's code, runs | This commit's, runs | This commit / tag | Tag against G16 |
|---|---|---|---|---|
| `fast` | 10.21, 9.66 | 9.84, 9.74 | 0.985 | -14.6% |
| `depthbf16` | 13.81, 13.99 | 13.78, 13.31 | 0.975 | -11.5% |

- G16's published code is as slow today as develop's, so the changes to `bench/capacity.py` since the tag are not the cause.
  What is left is the driver or another change to the machine since G18 (2026-11-25), which this design cannot separate.

**Null.**
G16's raw numbers, read by the runner from tag `full-2026-11-25` (`results/capacity/G16/metrics.json`), and G8's windows from the same tag (`results/streamsplat-repro/G8/windows.jsonl`).
For the post-hoc control: the tag's code run in the same half hour, which differs from develop's run in the code alone; a matched control for the code, not for the driver.

**Against the registered criterion.**
- Each arm's rate within ±5% of G16: **FAIL** (-13.9%, -13.7%); `depthbf16` r2, the repeat without the stall, is -5.3% alone, still outside.
- The ratio within ±5% of 1.350: **PASS** (1.353, +0.2%), on the mean of the repeats as registered; per repeat 1.220 and 1.486, both outside, because `depthbf16` r1 stalled.
- Capacity still 10 (`fast`): **FAIL** (both repeats fail at 10, worst p95 2.34 and 3.15 s).
- Capacity still 14 (`depthbf16`): **FAIL** (both repeats fail at 14, worst p95 2.03 and 1.84 s).
- The criterion does not hold. By the registration, every main result must be re-run under the new driver before its numbers are quoted again.

**Cost.**
27 min of GPU wall clock for the registered steps (09:26-09:53Z) after the 10-minute quiet wait, 8 min for the post-hoc control and about 1 min for the dry run; about 2 h of waiting for another project's GPU job beforehand; the lab's own GPU, no charge.

**What it does not show.**
- That the driver is the cause. The code is ruled out; the driver, the VM host and the GPU's state all changed together since 2026-11-25. Rolling the driver back (needs root) or a second machine on 595.112.07 would separate them.
- The new capacities: N below 10 and 14 was not run.
- Why `depthbf16` r1 stalled with the GPU mostly idle: the runner records no host or clock trace.
- A lead, not tested: spot `nvidia-smi` samples during the grid showed the software power cap active and the SM clock below its maximum. The runner records no clocks, and G16's clocks were not recorded, so this says nothing yet about the cause.

**What it overturns.**
- G16's numbers as a description of this machine today: back to back is 14% slower in both arms, and neither registered capacity holds. G16 itself is not retracted; it measured the machine as it then was, and G18 reproduced it within 3.0% on 2026-11-25 under 595.91.07.
- What survives this check: the quality (bitwise equal) and, less firmly, the `depthbf16`/`fast` ratio.
  The registered mean passes (1.353 against 1.350) only by averaging a stalled repeat with a clean one; the post-hoc control (1.384, 1.399) and the grid's served rates (1.442 against G16's 1.435) also put it within 5%.
  The MPS share ratio moved from 0.72 to 0.76 (report only).
- The main results' absolute numbers (updates/s, capacities) are not to be quoted for this machine until they are re-run under the current driver, as the registration says.

---

## G35 - G32's premium users kept a short tail by winning pass ties on rank, not by their weights: simulated, their worst p95 is 0.219 s only with ties by rank at ranks 0-5, and 0.807-0.824 s otherwise; G27's and G29's `elastic` arms without phase served and timed releases from before the configuration change, 1.0-3.4% of their updates in a replay, and no G27 or G29 run checked the releases still waiting at a leave

**Question.**
A review of the fixes on `fix/review-findings` found faults in the code that G27, G29 and G32 measured with.
Which of their claims do the faults touch?
For G32's premium tier, which a CPU simulation can replay, how short is the premium users' tail once equal passes no longer go to the lower rank?
For G27 and G29, replayed on a virtual clock as G29's predictions were, how many updates did the back-filled releases make, and is any release left waiting at a leave in the arms whose latencies stand?

**Setup.**
- Lane: a correction from CPU probes in the StreamSplat image, at this entry's commit; no GPU run and no registration.
- The faults, each fixed on this branch:
  - `Stride` (G32, at fa7e306) ordered equal passes by the lower rank, so G32's 6 premium users, ranks 0-5, won every tie with a best-effort user.
    Since 03599ca the older release wins a tie.
  - `serve_elastic` without `--phase` (G27 at 78238a1, G29 at 42c7dec): a user whose configuration changed took its next release from its last one with the new period even when that fell before the change, and a user not yet served kept its schedule from its join.
    Such releases were served and timed from before the decision that created them.
    Since 23dac71 and 94dcda5 no release after a decision falls before it, the join's own release at the admission excepted.
  - With and without `--phase`, a release already due at a configuration change and not yet served was replaced without a log line, and a release still waiting at a leave was never logged.
    Since 83b5683 and 136a295 each is logged as a drop (`at_change`, `at_leave`) and counted per user in the summary (`dropped_at_change`, `dropped_at_leave`); `meets_slo` is unchanged.
    Since 8e6ad33 a release within 1 ms of its user's leave counts as at the leave, because a release summed onto the leave in epoch seconds can land just short of it.
  - With and without `--phase`, a leave and a join at the same instant each applied their own plan, so a configuration changed and changed back at that instant was logged as two reconfigurations, and with `--phase` the user was placed again.
    In G27's scenarios and G29's `aligned` one, user r leaves as user r + 10 (light) or r + 25 (saturated) joins.
    Since 6b9dd23 only the last plan of one check is applied.
- Simulation (`probes/stride_check.py`, `tiers`): G32's `tiers` scenario on a batch-1 server with a fixed service of 1/15.7 s.
  18 users at 1 Hz with phases staggered by rank / 18 s, 60 s, nothing dropped; the 6 users at weight 4 are ranks 0-5 (as G32 ran) or 12-17, the other 12 at weight 1.
  Equal passes go to the older release (the rule now) or to the lower rank (`Stride.order(released, lambda rank: rank)`, the (pass, rank) order before 03599ca).
  Metric: the worst per-user p95 latency of the weight-4 users, from release to the end of service, nearest rank, as G32's premium worst p95.
- `probes/elastic_check.py` at this commit, and the same probe run against 5adf04e's `bench/` (develop before these fixes).
  Its `no_backfill` asserts that every release served or dropped after a configuration decision is at or after it, the join's own release at the admission excepted.
  Its backlog runs (updates 8x slower than the cells say, with and without upgrades) replay every release from the logged join and configurations and assert each was served or dropped once.
  It replays the allocator with the joins and leaves of one instant as one plan, and asserts that 12 users at gap 8 for 3 s, 9 periods each, get 9 updates and no drop.
- Replay (`probes/elastic_replay.py`): `serve_elastic` on a virtual clock with a fixed 44 ms update, as G29's predictions were made; ViT-S's cells at 40.2 ms with `elastic_check.py`'s qualities, and G27's 48 users and floors.
  G27's light scenario with `floor` and `elastic`, and its saturated one with G29's four arms, joins aligned or with U(0, 2 s) jitter (seed 0).
  Run at this commit (the rule now) and on 5adf04e's `bench/` (the old rule, as G27 and G29 measured it).
  Metrics: updates, reconfigurations, releases dropped at a leave, and the worst per-user p95 latency (nearest rank).

**Command.**
```
SS=$(readlink -f third_party/StreamSplat)
check() {  # check <tree> <probe>: a CPU probe in the StreamSplat image, no GPU
  docker run --rm --runtime runc --network none --user "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONPATH="$SS" -w "$1" \
    -v "$1:$1:ro" -v "$SS:$SS:ro" streamsplat:5d686e9 python "probes/$2"
}
check "$PWD" stride_check.py    # the four "worst p95 latency" lines, then STRIDE_OK
check "$PWD" elastic_check.py   # ELASTIC_OK
check "$PWD" elastic_replay.py  # the rule now: one line per scenario and arm
OLD=$(mktemp -d); git archive 5adf04e bench | tar -x -C "$OLD"; mkdir "$OLD/probes"; cp probes/elastic_check.py probes/elastic_replay.py "$OLD/probes/"
check "$OLD" elastic_check.py   # 5adf04e's server: AssertionError in no_backfill, exit 1
check "$OLD" elastic_replay.py  # the old rule
# G32's, G27's and G29's numbers quoted below, only where their runs' outputs/ are, the host that ran them:
bash experiments/isolation/run_G32_weights.sh metrics
bash experiments/capacity/run_G27_elastic-quality.sh metrics
bash experiments/capacity/run_G29_phase.sh metrics
```

**Result.**
Both probes pass at this commit (STRIDE_OK, ELASTIC_OK).

| Equal passes go to | weight 4 at ranks 0-5 | weight 4 at ranks 12-17 |
|---|---|---|
| the lower rank (before 03599ca) | **0.219** | 0.807 |
| the older release (now) | 0.824 | 0.807 |

Worst p95 latency of the 6 weight-4 users in seconds, simulated.

- Only the old rule with the premium users at ranks 0-5, G32's layout, gives them a short tail: 0.219 s, between the worst p95 G32 measured in its two runs (0.21 and 0.24 s).
- Under the same old rule at ranks 12-17, or under the rule now at either place, they reach 0.807-0.824 s, under the 1 s SLO by less than 0.2 s with no variance in service time.
- The two rules differ only in how equal passes are ordered, so the gap between 0.219 and 0.824 s is that rule alone; which ties decide it is not measured here.
- The tip's `elastic_check.py` against 5adf04e's server fails in `no_backfill`: an update served after a configuration change has its release before the change.
  At this commit it passes, with drops logged at changes and at leaves in its backlog runs.

| scenario | arm | old rule | rule now | measured (G27, G29) |
|---|---|---|---|---|
| light | `elastic` | 3,558 | 3,464 | 3,556-3,558 |
| aligned | `elastic` | 2,936 | 2,835 | 2,935-2,937 |
| aligned | `elastic-phase` | 2,902 | 2,902 | 2,902 |
| jitter | `floor-phase` | 2,198 | 2,198 (1) | 2,200 |
| jitter | `elastic` | 2,910 | 2,880 (4) | 2,915-2,917 |
| jitter | `elastic-phase` | 2,892 | 2,892 (2) | 2,891 |

Updates in the replay of G27 and G29, and in brackets the releases dropped at a leave under the rule now; the other four arms serve the same updates under both rules and drop none.

- The old rule reproduces what G27 and G29 measured: the same admissions (48 / 0, 39 / 9, 38 / 10), G27's reconfigurations exactly (133 light, 148 saturated), and every arm's updates within 0.3%.
  Its worst p95 is within 0.03 s of the measured one in the `floor` and phase arms, and 0.05-0.15 s under it in the unphased `elastic` arms.
- Under the rule now the unphased `elastic` arms serve 1.0-3.4% fewer updates (light 3,464 against 3,558, aligned 2,835 against 2,936, jitter 2,880 against 2,910): the back-filled releases.
  The phase arms' counts do not move, so under the rule now phase serves 0.4-2.4% more updates than no phase (aligned 2,902 against 2,835, jitter 2,892 against 2,880).
- Reconfigurations under the rule now are 57 light and 86 saturated, against 133 and 148: the rest were changes undone at the same instant.
  With jitter no leave meets a join, and both rules give 145.
- Under the rule now 1, 2 and 4 releases are still waiting at a leave in jitter `floor-phase`, `elastic-phase` and `elastic`, and none in the other seven arms; the old rule discarded them without a line.
- Under the rule now the unphased `elastic` worst p95 falls from 0.864 to 0.792 s aligned and from 0.986 to 0.343 s with jitter; the aligned `elastic-phase` moves from 0.146 to 0.165 s.

**Null.**
- For the simulation: the old rule with G32's layout, which has to reproduce G32's measured premium tail before the simulation can say anything about the new rule; it does (0.219 s against 0.21 and 0.24 s).
- For the elastic faults: the same probe on the fixed server, which passes.
- For the replay: the old rule on 5adf04e's `bench/`, which has to reproduce G27's and G29's admissions, reconfigurations and update counts before the rule now can be compared with it; it does.

**Cost.**
103 s of wall clock for the five probe runs; no GPU.

**What it overturns.**
- G32's premium claim, that under 15% overload weights keep 6 premium users at weight 4 within the SLO at worst p95 0.16-0.24 s (title, P4), is not supported: the short tail rests on the rank tie-break.
  With ties by release the simulation gives 0.807-0.824 s, and whether the GPU, whose service varies, keeps that under 1 s is for the re-run.
  G32's runner now runs the release rule; its re-run is pending.
- G32's weighted shares (0.99-1.02 of each user's weighted share in `shares`) are not affected: the tie rule only orders users with equal passes, and the served counts follow the passes.
- Withdrawn until re-run, because the `elastic` arms without `--phase` served and timed releases back-filled from before the configuration change:
  - G27: elastic upgrades take the latency headroom with them, and one saturated `elastic` run of two fails (title, What it overturns), with P2's refutation (saturated `elastic` r1 at 1.000 s) and the `elastic` half of P4's (0.48-1.00 s);
  - G29: without phase, elastic upgrades miss the SLO in 3 of 4 runs (title), with the `elastic` rows' worst p95 (0.918-1.062 s) and P4's jitter `elastic` refutation (1.059-1.062 s).
  Every other latency, update count and utilisation of those `elastic` arms goes with them, and so does G27 P5 (light `elastic` 25 points of utilisation above `floor`, busy share 0.91), whose GPU time included the back-filled updates.
  In the replay under the rule now the jitter `elastic` arm passes at 0.343 s, so G29's "random joins do not save the unphased server" may not survive the re-run.
- G29's "What phase costs", that the elastic arms serve about 1% fewer updates with phase (2,891-2,902 against 2,915-2,935), the releases skipped when a re-placed user's next release moves later, is not supported.
  The unphased counts include back-filled releases, and under the rule now the replay gives phase 0.4-2.4% more updates.
  Phase's other cost, the first keyframe's wait (0.36-0.50 s), stands.
- G27's reconfigurations (133 light, 148 saturated) count changes undone at the same instant; under the rule now the replay gives 57 and 86.
- Not affected: G27's and G29's admissions and qualities (the allocator's decisions, replayed offline in both), and the latencies and update counts of the `floor`, `floor-phase` and `elastic-phase` arms as measured.
  Without upgrades no configuration changes, `--phase` places every release after a change at or after it, and a release replaced at a change or left at a leave was not served before the fixes either, so logging it as a drop changes no latency.
  So G29's latency comparison of `floor` against `floor-phase` stands, as do the phase arms' worst p95 (P3).
- Not checked in any G27 or G29 run: their pass rule asks for every release before its leave served, but the summary expected no count from an elastic user, so a release left at a leave or replaced at a change failed no run; their passes rest on p95, exit code and OOM only.
  The replay under the rule now leaves 1 and 2 releases waiting at a leave in jitter `floor-phase` and `elastic-phase`, so G29 P2 (every phase run passes, 8 of 8) holds on p95 only, and the registered rule would fail those runs if the GPU did the same.
  The `floor` passes of G27 and G29 and the aligned phase passes are unchecked too, though the replay leaves no release at a leave in them.
  A re-run reports `dropped_at_leave` and `dropped_at_change` per user beside the pass, which `meets_slo` still does not use.

---

## G39 - SplatVisor's mechanisms on the live server: a session suspends in 47 ms and resumes by its next keyframe; the whole process leaves the GPU in 1.0-1.1 s (2,312 MiB to 0) and wakes in 0.63-0.70 s, which delays a joining user's first result by 0.87 s; a session migrates between two servers in 58-128 ms with no keyframe lost; preempting a batch job gives it the GPU only while nobody is served, at its full rate, but a joining user's first result comes after 3.1 s instead of 1.45 s, and the users' p95 is 109 ms (60 ms without a batch job)

**Question.**
PR #36 gives each user's session a VM's lifecycle on the live server (suspend, migrate) and takes the whole process off the GPU with NVIDIA's cuda-checkpoint (hibernate, preempting a best-effort job).
What does each cost the users, and what does it return?
Two levels of reclaiming GPU memory are compared: suspend moves one session's features and knows what they are (application-aware); hibernate moves every allocation of the process without the code knowing (transparent).

**Setup.**
- Lane: exploratory; registered and approved on 2026-12-11 (plan in the runner's header), run 2026-12-11 18:23-19:25Z (the first and last `smi.txt` samples).
- Machine: the RTX 6000 Ada on host t-3dgs-01-linux, driver 595.91.07, cuda-checkpoint 595.91.07. The run directories did not record them: they are the host's (`nvidia-smi`, the loaded module and the installed packages are all 595.91.07, and the host has been up since 2026-11-03), and the runner now writes host, driver, commit and start/end UTC into each run's `meta.json`. G36 (#34) measured driver 595.112.07 on another machine.
- Server: `bench/live.sh` defaults (OptD, ViT-S depth, round-robin, q8, 1 Hz, admission 0.89), a fresh server per run. Users: `probes/live_client.py` headless browsers on loopback.
- A1: 8 users; one session suspended, resumed 5 s later, 10 times (ranks 0-7 in turn).
- A2: an idle server hibernated and woken 10 times, 3 s apart; then 20 single-user joins, alternately to an awake and a hibernated server.
- B: two servers with 8 users each, 60 s without migration, then a 17th user moved between them 20 times. Before each command the driver waits a drawn 2.5-4.5 s (seed 39), so the command falls at random points of its period; with the reply and 1 s for the browser to be admitted, commands were 3.6-5.3 s apart (mean 4.5 s).
- C: cycles of 60 s with 4 users and 60 s without, 2 cycles per run, 3 runs per arm, arms interleaved. C0: no batch job. C1: `bench/batch.sh` (StreamSplat updates over the capacity clip, as fast as it can) runs throughout, sharing the GPU. C2: the same job with `--hibernate-after 10 --preempt`: it runs only while the server hibernates.
- Contamination: a run with a GPU process other than its own server(s) and batch job, or a mean CPU busy above 25%, is rerun. Bug checks: live_client's protocol checks, no traceback, and in C2 no batch progress while users are admitted.
- Deviations from the plan:
  - The runner's first pass stopped after A1 on a shell error in its log cleanup (`wait` on a killed logger under `set -e`); A1's outputs were complete and its contamination check was run by hand before the runner went on.
  - C1's first two attempts were flagged contaminated by two runner faults, not by other work: the batch job's PID was not recorded (`docker inspect` finds a container's init, not its child, when the PID namespace is shared; now `docker top`), and PyTorch's default threads made the batch job alone spin about 24% of the 32 cores. The batch job now runs on 2 CPU threads (`torch.set_num_threads(2)`, `OMP_NUM_THREADS=2`); a standalone check, not recorded in the outputs, showed it at the same 23 updates/s. Every clean C1 and C2 run had CPU busy under 25% (each run's `contamination.txt`). Both attempts are kept as `c_C1_1_contaminated_*`; every reported run is clean.

**Command.**
```
CUDA_CHECKPOINT=~/tools/cuda-checkpoint/cuda-checkpoint sg docker -c "bash experiments/visor/run_G39_visor-costs.sh"
bash experiments/visor/run_G39_visor-costs.sh metrics      # outputs/visor/G39/metrics.json from the raw outputs: every number
                                                            # here but the machine line and the standalone thread check
```

**Results.**

A. Reclaiming GPU memory at two levels.

| | suspend one session (A1) | hibernate the process (A2) |
|---|---|---|
| command to done | 47 ms at most (reply) | 1,008-1,120 ms |
| back | resume reply, next result within 0.93 s | wake 631-698 ms |
| GPU memory returned | allocator: 24.6-28.1 MiB per suspend; nvidia-smi: 10-14 MiB (350 MiB at the first, when the cache was emptied) | nvidia-smi: 2,312 MiB to no process |
| the other users | none was refused or got results out of order (their latency was not compared) | admitted after 0.77 s instead of 0.005 s; first result 2.46 s instead of 1.60 s (medians, 10 joins each) |

B. Live migration under load (20 migrations).
- 58-128 ms from the command to the features loaded at the destination, 25,512,764 bytes (24.3 MiB) copied each time.
- No keyframe lost in any migration; the migrated user's results 0.953-1.061 s apart around each migration (the period is 1 s).
- The other 16 users: e2e p95 95.9 ms without migration, 98.7 ms while migrations ran every 4.5 s on average; p50 54.5 and 55.6 ms.

C. Preempting a best-effort batch job (6 cycles per arm, from 3 runs; median over cycles, then the range over cycles; first results: 24 joins per arm).

| | C0 no batch | C1 sharing | C2 preempted |
|---|---|---|---|
| users' e2e p50 | 54.9 ms (53.0-56.2) | 109.8 ms (108.9-111.2) | 57.3 ms (54.7-58.4) |
| users' e2e p95 | 59.7 ms (58.1-60.3) | 114.5 ms (113.7-116.0) | 109.4 ms (98.9-130.5) |
| results over 80 ms | 0% | 100% | 7.6-9.7% |
| connect to first result (median, max) | 1.45, 2.03 s | 1.71, 2.11 s | 3.14, 4.12 s |
| batch updates/s while users are served | - | 17.9 (17.9-18.7) | 0 (no progress line in any cycle) |
| batch updates/s while nobody is | - | 22.0 (21.8-22.2) | 22.8 (22.5-22.9) |
| batch updates per 120 s cycle | - | 2,414 (2,404-2,445) | 1,088 (1,068-1,108) |
| GPU memory peak | 2,882 MiB | 5,190 MiB | 2,886 MiB |

- In C2 a join waits for the batch job to be checkpointed (1,125-1,217 ms, the server's log) and the server to wake (1.81-2.00 s in all), so its first result comes 1.7 s later than in C0 (medians 3.14 and 1.45 s); the batch job is restored 565-661 ms after the server hibernates.
- C2's p50 is C0's, but its p95 is close to C1's: 7.6-9.7% of results take over 80 ms, spread over the whole cycle and over all users, not only after the wake (per keyframe, C2's medians are 55-63 ms over keyframes 1-10).
  Not measured, a suspect: while awake the server runs `cuda-checkpoint --get-state` on the batch job every 0.5 s, a new process that loads the CUDA driver each time.

**Predictions.**
- P1 refuted in part: the suspend reply is at most 47 ms (≤ 100) and the next result comes within 0.93 s of the resume (≤ 1.2 s), but the allocator's drop is 24.6-28.1 MiB, outside 24.3 ± 1 MiB in 7 of 10 suspends (the other users' updates move the allocator between the two readings).
- P2 holds: hibernate 1,008-1,120 ms (0.8-2.0 s), wake 631-698 ms (0.5-1.5 s), no process on the GPU while hibernated, the first result 0.87 s later than on an awake server (0.5-1.5 s).
- P3 holds: 58-128 ms (40-200), 20 of 20 migrations with no keyframe lost and a gap ≤ 1.3 s, the other users' p95 2.8 ms higher (< 50).
- P4 refuted: C1's p95 is 1.92 x C0's (≥ 1.5, holds) and the batch job, while nobody is served, runs at 1.04 x its C1 rate in C2 (≥ 0.9, holds), but C2's p95 is 1.83 x C0's (within ± 25% predicted) and its first result takes 3.14 s, up to 4.12 s (1-3 s predicted).

**What it means.**
- Application-aware and transparent reclaiming are two different tools: suspend frees one session's 24 MiB in tens of milliseconds and nobody else notices; hibernate frees all 2.3 GB but only when nobody is served, and the next user pays 0.87 s.
- Migration is cheap here because StreamSplat's state is small and does not change between keyframes: stop-and-copy fits inside one period, so pre-copy is not needed.
- Preemption gives the idle GPU to a batch job at its full rate (1,088 updates per cycle, 45% of sharing's 2,414) without the users sharing the GPU with it, but in this implementation a joining user's first result comes 1.7 s later, and the users' p95 is 109 ms.
  The tail is not a cost of preemption itself until the polling suspect is tested; that needs its own registered run.

**Overturns.** Nothing earlier; G39 is the first measurement of PR #36's mechanisms. README's functional checks of 2026-12-11 are superseded by these numbers.

**Files.** `experiments/visor/run_G39_visor-costs.sh`, `experiments/visor/g39.py`; raw outputs under `outputs/visor/G39/` (untracked).

---

## G40 - The users' tail under preemption in G39 was the awake server asking cuda-checkpoint for the batch job's state every 0.5 s: asking only when the state can change brings the users' p95 back to 60 ms (58 ms without a batch job, 125 ms with the 0.5 s checks), with the batch job still frozen while users are served and at full rate otherwise

**Question.**
In G39's C2 the users' p50 matched no batch job, but their p95 was 109 ms against 60 ms, with slow results spread over the whole cycle.
The suspect: while awake, `auto_hibernate()` ran `cuda-checkpoint --get-state` on the batch job every 0.5 s, a new process each time.
Does asking only when the state can change remove the tail?

**Setup.**
- Lane: exploratory; registered and approved on 2026-12-12 (plan in the runner's header), run 2026-12-12 06:24-09:15Z on the RTX 6000 Ada, host t-3dgs-01-linux, driver 595.91.07 (the host's, as in G39; this runner did not yet write `meta.json`).
- The one change: `--batch-poll s` in `bench/live_server.py`. 0.5 is G39's behaviour (`set_batch()` every 0.5 s while awake); 0 reads the PID file every 0.5 s and runs cuda-checkpoint only when the PID changes, at hibernate and at wake. `list` reports `batch_queries`, the number of cuda-checkpoint runs on the batch job.
- As G39's part C: `bench/live.sh` defaults, a fresh server per run; cycles of 60 s with 4 users and 60 s without, 2 cycles per run, 3 runs per arm, arms interleaved. C0: no batch job. C2P: `--hibernate-after 10 --preempt --batch-poll 0.5`. C2E: the same with `--batch-poll 0`.
- Bug checks: live_client's protocol checks, no traceback, no batch progress while users are served, C2E's batch job preempted and restored in every run, and C2E with fewer than 10 cuda-checkpoint runs per cycle.
- Deviation: C0_3's first attempt ran beside another job's CPU work (CPU busy 57%) and was redone after a 2 h wait for the CPUs; kept as `c_C0_3_contaminated_2`. Every reported run is clean (CPU busy 1.7-9.4%).
- Before the run, a functional check (not a measurement) showed the batch job frozen and restored under both settings, and 2 vs 18 cuda-checkpoint runs in 10 s awake.

**Command.**
```
CUDA_CHECKPOINT=~/tools/cuda-checkpoint/cuda-checkpoint sg docker -c "bash experiments/visor/run_G40_preempt-polling.sh"
bash experiments/visor/run_G40_preempt-polling.sh metrics      # outputs/visor/G40/metrics.json (experiments/visor/g40.py)
```

**Results** (6 cycles per arm; median over cycles, range over cycles in brackets; first results: 24 joins per arm).

| | C0 no batch | C2P checks every 0.5 s | C2E checks on change |
|---|---|---|---|
| users' e2e p50 | 53.7 ms (52.5-56.3) | 57.7 ms (55.5-58.5) | 55.3 ms (54.0-57.0) |
| users' e2e p95 | 57.9 ms (57-60) | 124.8 ms (100-136) | 60.0 ms (59-61) |
| results over 80 ms | 0% (0-0.4%) | 9.3% (7.5-11.1%) | 0.2% (0-0.4%) |
| cuda-checkpoint runs per cycle | - | 187-202 | 4 |
| connect to first result (median, max) | 1.65, 2.03 s | 3.12, 3.89 s | 3.07, 4.12 s |
| batch updates/s while users are served | - | 0 | 0 |
| batch updates/s while nobody is | - | 22.7 | 23.0 |
| batch updates per 120 s cycle | - | 1,085 | 1,096 |

- C2P reproduces G39's tail (p95 125 against G39's 109 ms; 9% of results over 80 ms against 8-10%).
- With the checks only on change, the tail is gone: C2E's p95 is within 2 ms of C0's, and its 4 cuda-checkpoint runs per cycle are the preempt at the first join and the restore after the last leave (each a get-state and a toggle).
- The first-result cost of preemption is unchanged (3.07 against 3.12 s; C0 1.65 s): it is the freeze of the batch job and the wake, not the checks.

**Predictions.**
- P1 holds: C2E's p95 is 1.04 x C0's (≤ 1.25; refuted at ≥ 1.6).
- P2 holds: C2P's p95 is 2.15 x C0's (≥ 1.5), so G39's tail reproduced and P1 explains it.
- P3 holds: no batch progress while users are served in C2E; while nobody is, it runs at 1.01 x C2P's rate (≥ 0.9); the first-result median differs by 0.05 s (≤ 0.5).

**What it means.**
- Preemption itself does not slow the users down; their only cost is the first result, 1.4 s later (3.07 against 1.65 s), the batch job's freeze plus the server's wake.
- How cuda-checkpoint is driven matters: one extra process every 0.5 s doubled the users' p95. Why a get-state on another process delays this one's updates is not measured here.
- `--batch-poll 0` becomes the default (G39's runner now passes `--batch-poll 0.5` to keep its C2 as it ran).

**Overturns.** Nothing; it explains G39's P4 tail (still refuted as registered).

**Files.** `experiments/visor/run_G40_preempt-polling.sh`, `experiments/visor/g40.py` (with `g39.py`'s part C); raw outputs under `outputs/visor/G40/` (untracked).

## G45 - On the live server with real WebSocket users, a warm standby behind a proxy brings every user's next result back 1.7-2.6 s after the server process is killed, against 12.2-13.1 s with a cold restart, for 2.25 GiB of GPU memory, under 1 ms of proxy latency and no latency before the fault; half of the standby's 2 s is the server priming a rejoining user on keyframe 0, which a restored snapshot would remove (meow4, RTX 5080)

**Question.**
Issue #42, fault tolerance on the real system.
G44 measured what a warm standby buys on `bench/capacity.py`'s simulated users (meow4: 1.3 s and no keyframe lost against a 13 s cold restart). Does the same hold on the live server (`bench/live_server.py`, SplatVisor branch) with real WebSocket users who must notice the death and reconnect, and what do the pieces that make it deployable cost: a proxy that holds the public port, and the standby's GPU memory?
Registered in plan mode, approved 2026-12-16; the registration is the runner header (a23d5de).

**Setup.**
- Lane: exploratory; branch `feat/live-ha` from `feat/visor` (PR #36). `bench/live_server.py`, `bench/live.sh` and `probes/live_client.py` are not changed.
- `bench/live_ha.py` (fdc215d): holds the public port 8765 as a TCP proxy and supervisor, runs the live server in a container behind it on 8771 (the `docker run` of `live.sh`, with the port, the name and `DOCKER_GPUS` as parameters) and, in standby mode, a second one on 8772, set up and warmed up beside it. When the active server's docker client exits it switches to the standby (or, cold, starts a new server and holds new connections until it is ready), and in standby mode starts another standby. The proxy copies bytes; the pages, the dashboard and splatctl keep their URLs. `--fault-at S` runs `docker kill --signal=KILL` on the active server S seconds after the first `/user` connection.
- Users: `probes/live_failover_client.py`, 5 headless users at 1 Hz joining 0.5 s apart, 60 s, reconnecting after an abnormal close as `viewer/src/ssu/user-client.ts` now does (0.5 s, doubling to 2 s). A reconnecting user joins anew: admission, a new capture slot, keyframes from 0.
- Server: the live server's defaults (ViT-S depth, round-robin, admission, q8, period 1 s), as Doreen's G34.
- Arms `cold` and `standby`, interleaved, 3 repeats each; the fault 20 s after the first user. Step 0: each arm with 2 users, 30 s, fault at 5 s; and two 2-user 30 s runs without a fault, `proxied` (through 8765) and `direct` (to 8771), for P4.
- Bug checks, exit 3 on failure, all passed: `probes/live_ha_check.py` (LIVE_HA_OK: both modes against fake backends without a GPU); per run exactly one fault, one death of the active server and one switch, the fault 20-22 s after the first user; every user admitted, reconnected after the death and served after it; no result between the death and the switch; the standby arm's switch from the standby; the client's protocol checks (LIVE_FAILOVER_CLIENT_OK).
- Environment as G44's: meow4, RTX 5080 (16 GB, driver 580.196.07), Docker 29.10.1 with `DOCKER_GPUS="--device nvidia.com/gpu=all"`, image `streamsplat:5d686e9-cu128` (sha256:8a8968aa..., torch 2.7.1+cu128, no xformers; G44's smoke: G8's quality within 0.054 dB). Absolute numbers are this machine's.
- Run 2026-12-16: step 0 `cold` 09:25Z at a23d5de; the rest 09:55-10:09Z at 6a26628 (every `meta.json`, not dirty); 10 runs, none redone. The first attempt stopped after step 0 `cold` on a bug in the check, not the run: the server stopped at the end of the run was logged as a second death of the active server; 6a26628 labels deaths during the shutdown and the checks read the run's events only. The run directory of step 0 `cold` was kept. A second attempt started at the old commit was stopped before any run.
- Analysis fix after the run, before this entry (e6220cb): the summary paired a capture with its result by (rank, keyframe), and a user readmitted at its old rank (user 2 in every run) gets keyframe 0 again, so results after the takeover were paired with captures before the fault: e2e after the takeover read 19-30 s, and one lost capture per affected run was counted as answered. Pairing by connection gives the numbers below from the same raw `users.json`; no verdict changes.

**Command.**
```
STREAMSPLAT_IMAGE=streamsplat:5d686e9-cu128 DOCKER_GPUS="--device nvidia.com/gpu=all" \
  bash experiments/isolation/run_G45_live-failover.sh           # resumable; on the Ada, without the two variables
bash experiments/isolation/run_G45_live-failover.sh metrics   # re-derives outputs/isolation/G45/metrics.json
bash bench/live_ha.sh --mode standby                          # the demo: same URLs as bench/live.sh
```

**Result.**

Step 0, no fault, 2 users:

| | e2e p50 (s) | worst e2e p95 (s) |
|---|---|---|
| through the proxy | 0.0742 | 0.076 |
| direct | 0.0732 | 0.075 |

Timed runs, 5 users, `docker kill` 20 s after the first user, 3 repeats each:

| arm | users recovered | recovery median, min, max (s) | gap between results (s) | worst e2e p95 before (s) | worst e2e p95 from 3 s after the switch (s) | GPU MiB before the fault | server setup (s) |
|---|---|---|---|---|---|---|---|
| `cold` | 15/15 | 12.591, 12.188, 13.113 | 12.51-13.80 | 0.075 | 0.090 | 2812 | 9.8-10.0 |
| `standby` | 15/15 | **1.987, 1.705, 2.557** | 1.84-3.34 | 0.074 | 0.163 | 5115 | 12.0-12.2 (both at once), 10.9 (the next standby) |

Where a user's recovery goes (mean over the 15 users of each arm; the fault is the `docker kill`):

| from the fault | `cold` (s) | `standby` (s) |
|---|---|---|
| to the user readmitted | 11.04 | 0.53 |
| then to its first capture (its slot in the period) | 0.50 (0.08-0.98) | 0.47 (0.10-0.96) |
| then to its first result | 1.075 | 1.075 |

- **A cold restart costs every user 12.2-13.1 s** in every repeat: 0.2 s for `docker kill` to end the container, **9.8 s for the new server to set up and warm up**, about 1 s until the user's next reconnect attempt (its backoff is at 2 s by then), then its capture slot and its first result.
- **The standby brings users back in 1.7-2.6 s**: 0.5 s to readmission (0.16 s for the kill, then the page's first 0.5 s backoff), up to one period for the user's capture slot, then **1.075 s for the first result**. That last part is the server, not the failover: a rejoining user's keyframe 0 only primes its cached features (`gpu_loop`: `prime`, no result), so its first result is keyframe 1's, one period plus one update (75 ms) later.
- **The proxy costs under 1 ms**: e2e p50 0.98 ms higher through it.
- **The standby costs memory, not latency, until the failover**: 2812 against 5115 MiB before the fault, **2.25 GiB (1.8x)** with the ViT-S server, and worst e2e p95 before the fault 0.074 against 0.075 s.
- **Getting redundant again costs latency for 11 s**: after the switch the supervisor starts the next standby, which loads its models on the same GPU; while it sets up (10.9 s) the active server's e2e p95 is 0.173 s (p50 0.074), and 0.074 s once it is ready. Cold runs have no such window (0.074 s).
- Lost captures, 2-3 per user in both arms, are not comparable with G44's: here a server asks for each capture, so no capture is asked while no server is up; the count is the capture in flight at the fault plus the primed keyframe 0. The gap between results (above) is the measure of the outage.
- `connections_closed` was 0 in every run: the killed server's sockets reset first and the proxy closed each client as its server side ended, before the failover ran.

**Null.**
`cold`: the same proxy, fault, users and server, with the recovery that needs no second server, interleaved with `standby` at every repeat; `direct` for the proxy.

**Against the predictions registered in the runner header.**
- P1 cold: every user's recovery 10-60 s; refuted if any is under 5 s: **holds** (12.188-13.113 s).
- P2 standby: every user's recovery <= 3 s and <= 3 captures lost: **holds** (1.705-2.557 s; 2-3 lost).
- P3 the standby's median recovery <= 1/5 of cold's: **holds** (1.987 against 12.591 / 5 = 2.518 s; 6.3x).
- P4 the proxy: e2e p50 through it within 5 ms of direct: **holds** (+0.98 ms).
- P5 the standby adds 2.0-5.0 GiB, and before the fault the two arms' worst e2e p95 are within 10 ms: **holds** (2.25 GiB; 0.074 against 0.075 s).

**Cost.**
About 14 min of GPU for step 0 and the 6 timed runs (09:55-10:09Z) plus 1 min for the first step 0 run; meow4, no charge.

**What it overturns.**
- Nothing measured before. With G44 it shows that the failover survives the move to the real server, with a smaller gain: the standby's median outage is 6.3x shorter than cold's here (1.987 against 12.591 s), against 10.0x in G44 (1.303 against 12.995 s). The cold restart is about as long (12.6 against 13.0 s), while the standby's recovery grows from 1.3 to 2.0 s: the page must notice the close and reconnect (0.5 s), wait for its capture slot (up to one period) and prime keyframe 0 (1.075 s) before its first result.
- The next second is the server's, not the failover's: 1.075 s of the standby's 2 s is priming keyframe 0, and up to one period is the wait for the user's capture slot. Kyle's snapshot (`restore()` of the cached features on `/user?resume=<token>`) would remove the priming, and asking a resumed user for a keyframe at once (as a migrated session already does) would remove the slot wait; together they would bring the standby to about 0.6 s. The runner's third arm (`ARMS="cold standby resume"`) measures it once the server has the hooks.
- Not tested: a heartbeat timeout (here the container's exit is seen at once); a fault that leaves the process alive but stuck; a whole-GPU fault; the next standby set up with a lower priority or on another GPU (its 11 s of setup doubles the active server's p95); the Ada with the pinned image (planned, the second environment).

---

## G37 - The released StreamVGGT reproduces v2's table 7 on the RTX 6000 Ada: memory grows 0.112 GB and time 3.9 ms per cached frame, and the fitted frame 40 takes 216-225 ms against 216; at our 518x294, a cache trimmed to frame 0 plus the latest W frames costs 68 ms per frame at W = 4 (80 ms in a repeat under another project's CPU load) and 209-212 ms at W = 64, a + b (W + 2) ms with a = 47-53 and b = 2.3-2.5 over the two repeats, while the authors' untrimmed 518x392 setting (every frame's outputs kept on the GPU, the default allocator) runs out of memory at frame 192 with 31 GB allocated and 50 GB reserved

**Question.**
How do the per-frame time and memory of the released StreamVGGT grow with the number of frames in its KV cache on the RTX 6000 Ada?
In the authors' setting (518x392, one bf16 autocast over the sequence, three heads, outputs kept on the GPU, no trimming), does it reproduce v2's table 7?
With the cache trimmed to frame 0 plus the latest W frames, what does one user's frame cost, and how much memory does each user hold?
Registration one of plan `misty-painting-summit`, approved in plan mode on 2026-12-11.

**Setup.**
- Lane: exploratory (the learning lane).
  The registration and its operational readings are in the runner header, committed before any number (88757a5).
  Three fixes landed before any GPU run (08:45-08:47Z): 6ad578b (the metrics report each threshold's range and every run's reserved peak), 1bd07e0 (the guard that G36 has finished, and the GPU lock G37 and G38 share), 100b768 (the resident set no longer counts the profiled warm-up step's outputs).
- Borrowed: StreamVGGT, arXiv 2507.11539v2 (2026-03-31), section 4.6.
  Table 7 is the primary reference: on an A800 at 518x392 with FlashAttention-2, the last frame takes 63, 88, 120, 152, 184 and 216 ms at 1, 5, 10, 20, 30 and 40 frames, and memory grows 0.115 GB per frame.
  Table 8 is a weaker one: frame 200 of 200 takes 733 ms untrimmed and 219-220 ms with 50-frame windows.
  Code wzzheng/StreamVGGT @ 05682bc; weights `streamvggt/model.safetensors`, sha256 0ef9e440589d.
- Data: the 64-frame KITTI-360 clip played back and forth to 200 frames, at 518x392 (the authors', the clip resized) and 518x294 (the server's 512x288 frame, resized bicubically).
- Arms, as registered, all B = 1, bf16 autocast in one context over the sequence, `torch.inference_mode`, our `step()` (`bench/streamvggt_step.py`) after the equivalence check:
  - step 0, the authors' setting: `full-392` (camera, depth and point heads, every frame's outputs kept on the GPU as `inference()` does, no trimming), 40 frames x 5 repeats (`full-392-40`, for R1 and R2) and 200 frames x 2 (R3); `w50-392`, the same with frame 0 plus the latest 50, 200 frames x 2 (table 8, reported only);
  - step 1, only if R1-R3 all hold, the serving setting: `full-294` (camera and point heads, no outputs kept, no trimming) and `w4-294`, `w9-294`, `w16-294`, `w32-294`, `w64-294` (frame 0 plus the latest W), interleaved, 2 repeats of 200 frames.
  - `full-294` is the matched control for each window arm: the same frames and the same `step()`, only the trimming differs.
    Frames 1 to W + 1 have identical caches in both, an A/A floor.
    Skipping the depth head is the serving setting, not the authors'.
- Metrics: model time (CUDA events around the whole step, without upload and download), the aggregator alone (the paper does not say which it timed), wall time, trim time; peak allocated (reset every frame), reserved, cache bytes and the resident set after a 5-frame warm-up.
  t(W), and likewise the aggregator, wall and trim figures, is the median of frames 100-200; c(W) is the cache bytes once the window is full.
- Operational readings, fixed in the header before any number:
  - The flash-only setting, `sdp_kernel(enable_flash=True, enable_math=False, enable_mem_efficient=False)`, wraps the aggregator alone.
    Around the whole step it would stop every run in the camera head, which runs in fp32 with autocast off (`streamvggt.py:126`), while the flash kernel takes only fp16 and bf16; the DPT heads have no attention.
    The authors' FA2 is the aggregator's attention, the one the SDPA check names, and the equivalence check runs `inference()` under the same flash-only aggregator.
    The camera head keeps the default selection; the profiler found it on the fp32 memory-efficient kernel.
    The user was told of this reading and did not object.
  - Model time excludes the trimming; wall time covers the upload, `step()`, the trimming and the download of the point map, confidence and pose; trim time is timed on its own.
  - Bounds stated as multiples are applied exactly: R2's are 157.5, 300 and 540 ms (the plan rounds the first to 158).
    A GB is 1e9 bytes, and R3's t(40)/t(1) uses the fitted line.
  - P4 compares t(W) with the same repeat's `full-294` fit over frames 5-200 at frame W + 2; N_m uses the run's resident set and largest transient; c(W) includes the camera cache.
  - A contaminated run (another process on the GPU in its `smi.jsonl`) is rerun once; CPU load is not contamination.
- The machine: G36 (PR #34) found it about 14% slower back to back than at G16 under driver 595.112.07, with a code change ruled out and the driver not separated from other host changes.
  These are learning-lane numbers measured on that machine.
  The calibration against G36 is their standard, and their absolute times are not comparable to entries before G36 without that caveat.
- Hygiene and calibration (`bench/recon_lib.sh`): the 1-minute load stayed below 8 for the registered 10 minutes (10:22:11-10:32:01Z, load 0.1-1.0), no MPS daemon, idle SM clock 210 MHz (default clocks).
  G16's step 0 (`depthbf16`, one user back to back) then ran at 14.13 updates/s against G36's `depthbf16` mean of 13.56, +4.2%, inside the registered 5%.
- Bug checks (exit 3 on any failure) passed at 10:34:51Z, at both resolutions:
  - `step()` in the authors' mode is bitwise equal to `inference()` on 12 frames (max relative difference 0 for pts3d, conf, depth and camera_pose); the one-frame shift gives 0.030-0.769 at 518x392 and 0.031-0.875 at 518x294 (bound >= 1e-2);
  - W = 4 over 12 frames: all 7 trims correct, and dropping slot 0 on purpose fails every time;
  - the profiler found global attention on the bf16 flash kernel; no NaN; smallest conf 1.0.
- Run 2026-12-11 10:21:59-11:19:16Z: step 0 at 10:35-10:48Z (9 runs), step 1 at 10:49-11:19Z (12 runs), with a 15-minute wait for quiet CPU (10:51:26-11:06:07Z) after `w4-294_r1`.
  Every `meta.json` is at 100b768, not dirty; image `recon:05682bc-edd6d8c`, sha256:adddf97cd384; driver 595.112.07; StreamVGGT 05682bc.
- Contamination: none by the registered definition; `contaminated_runs` is empty, `_redo` and `_aborted` are empty, and `foreign_procs` is empty in all 21 runs.
  `w4-294_r1` ran while two CPU-bound processes of another project raised the 1-minute load from 2.73 to 13.90.
  CPU load is not contamination under the registration, so the run was kept and enters the metrics as it is: its t(W) is 79.6 ms against 67.7 in `w4-294_r2`, as G21 found CPU load can slow a run with an empty `foreign_procs`.
  `full-294_r1` also ran slow in its first frames (load 2.44 at its start, no other GPU process): its A/A ratios are 0.71-0.93 against 0.99-1.05 in r2, and its fit's intercept 55.3 against 46.0 ms; the cause was not verified.

**Command.**
```
bash experiments/stateful-recon/run_G37_streamvggt-step0.sh           # resumable; exit 2 at the gate, 3 on a failed bug check
bash experiments/stateful-recon/run_G37_streamvggt-step0.sh metrics   # re-derives outputs/stateful-recon/G37/metrics.json and prints every number below
python3 -m json.tool outputs/stateful-recon/G37/checks/calibration.json   # the calibration against G36
python3 -m json.tool outputs/stateful-recon/G37/checks/equivalence.json   # the bug checks
python3 -c 'import json,sys; w=json.load(open(sys.argv[1]))["step1"]["windows"]; [print(k, r, round(e["trim_ms"]/e["t_ms"], 3), round(e["wall_ms"]-e["t_ms"], 1)) for k in w for r, e in w[k].items()]' outputs/stateful-recon/G37/metrics.json   # trim time as a share of t(W), and wall minus t(W)
python3 -c 'import json, sys, statistics as s; w = json.load(open(sys.argv[1]))["step1"]["windows"]; x = [int(k) + 2 for k in w]; [print("r" + r, "a", round(f.intercept, 1), "b", round(f.slope, 2), "R^2", round(s.correlation(x, y) ** 2, 3)) for r in "12" for y in [[w[k][r]["t_ms"] for k in w]] for f in [s.linear_regression(x, y)]]' outputs/stateful-recon/G37/metrics.json   # P5's fit for each repeat alone
python3 -c 'import json, sys; m = json.load(open(sys.argv[1])); w = m["step1"]["windows"]; [print(k, r, round(m["runs"][f"w{k}-294_r{r}"]["reserved_max_gb"], 2), round(n / 1e9, 2), round(m["runs"][f"w{k}-294_r{r}"]["reserved_max_gb"] * 1e9 / n, 3)) for k in w for r, e in w[k].items() for n in [e["resident_after_warmup"] + e["c_bytes"] + e["transient_max"]]]' outputs/stateful-recon/G37/metrics.json   # each window run's reserve, the allocated bytes N_m counts, and their ratio
python3 -c 'import json, sys, statistics as s; f = s.linear_regression([5, 10, 20, 30, 40], [88, 120, 152, 184, 216]); line = lambda x: f.intercept + f.slope * x; print("table 7 line", round(line(10), 1), round(line(10) / 120, 3), round(f.slope, 2)); r = json.load(open(sys.argv[1]))["step0"]["R"]["R2"]["per_repeat"]; [print(k, round((v["40"]["fit_ms"] - v["10"]["fit_ms"]) / 30, 2), round(v["10"]["fit_ms"] / line(10), 3), round(120 - v["10"]["fit_ms"], 1)) for k, v in r.items()]' outputs/stateful-recon/G37/metrics.json   # R2's flag: table 7's own line at frame 10; per repeat, our slope, frame 10 against that line, and the shortfall from 120 ms
```

**Result.**

Step 0, memory, `full-392-40` (n = 5; every value is identical in all five repeats):

| | Measured | Table 7 |
|---|---|---|
| Peak allocated against frame, slope over frames 1-40 (R1) | 0.1124 GB per frame | 0.115 |
| Cache per frame | 102,334,464 B, plus 262,144 B for the camera head | - |
| Resident set after warm-up (fp32 weights 5.026 GB, plus the bf16 copies) | 6.863 GB | - |
| Peak at frame 40 | 12.08 GB, the resident set plus 5.22 GB | 6.6 GB, definition not given |
| Reserved, largest | 17.98 GB | - |

Step 0, time, `full-392-40`: R2's linear fit of model time over frames 5-40, read at frames 1, 10 and 40 (ms; ratio to table 7):

| Repeat | Frame 1 | Frame 10 | Frame 40 |
|---|---|---|---|
| r1 | 59.4 (0.94x) | 97.5 (0.81x) | 224.5 (1.04x) |
| r2 | 73.4 (1.17x) | 106.3 (0.89x) | 215.7 (1.00x) |
| r3 | 65.1 (1.03x) | 100.2 (0.83x) | 217.0 (1.00x) |
| r4 | 70.9 (1.13x) | 104.6 (0.87x) | 217.0 (1.00x) |
| r5 | 52.0 (0.83x) | 91.3 (0.76x) | 222.4 (1.03x) |
| Table 7 | 63 | 120 | 216 |
| R2's bound | 157.5 | 300 | 540 |

- The raw per-frame model time over the five repeats is 1.19-1.39x table 7 at frame 1, 0.90-0.99x at 5, 0.76-0.91x at 10, 0.86-0.93x at 20, 0.95-0.99x at 30 and 0.98-1.08x at 40.
- The aggregator alone is 0.84-1.02x, 0.65-0.72x, 0.58-0.72x, 0.72-0.79x, 0.84-0.86x and 0.88-0.97x at the same frames.

Step 0, 200 frames at 518x392 (n = 2):

| Run | Frames | Last frame, model / aggregator (ms) | R3's fit over frames 5-last: slope (ms per frame), R^2, t(40)/t(1) | Peak, largest (GB) | Peak minus resident, last frame (GB) | Reserved, largest (GB) |
|---|---|---|---|---|---|---|
| `full-392` r1 | 191, OOM at 192 | 884.3 / 863.2 | 3.905, 0.977, 3.34 | 30.96 | 24.09 | 50.17 |
| `full-392` r2 | 191, OOM at 192 | 886.2 / 865.1 | 3.920, 0.975, 3.53 | 30.96 | 24.09 | 50.17 |
| `w50-392` r1 | 200 | 257.6 / 236.3, 1.171x table 8's 220 | - | 14.30 | 7.44 | 23.27 |
| `w50-392` r2 | 200 | 257.1 / 236.9, 1.169x | - | 14.30 | 7.44 | 23.27 |

- Both untrimmed runs ran out of memory at frame 192, in the only condition run: the authors' setting, with every frame's outputs kept on the GPU, and PyTorch's default caching allocator.
  At their peak they held 30.96 GB allocated, of which the cache at frame 191 was 19.6 GB, and 50.17 GB (47,842 MiB) reserved of the card's 49,140 MiB (51.53 GB).
  The plan estimated about 31 GB allocated at frame 200 and expected it to fit; the 30.96 GB is at frame 191, about 32 GB at frame 200 by R1's 0.112 GB per frame, so the allocated part came close, but the reserve came within 1,298 MiB (1.36 GB) of the card's size.
  Why the allocator's reserve grew that far was not tested, nor whether the cache alone, without the kept outputs or with another allocator setting, would last 200 frames.
- With the OOM, `full-392` has no frame 200 to set against table 8's 733 ms.

Step 1, 518x294 (n = 2 per arm, values for r1, r2):

| W | t(W) (ms) | Aggregator (ms) | Wall (ms) | Trim (ms) | t(W) against `full-294`'s fit at W + 2 (P4) | A/A ratio, frames 1 to W + 1 | c(W) (GB) | Reserved, largest (GB) | N_c | N_m |
|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 79.6, 67.7 | 64.9, 54.4 | 82.1, 70.2 | 1.06, 1.06 | +13.4%, +11.0% | 0.71, 1.04 | 0.386 | 8.07 | 10, 12 | 108 |
| 9 | 71.5, 72.6 | 58.3, 59.1 | 74.8, 76.1 | 1.99, 1.99 | -13.4%, -1.2% | 0.74, 1.05 | 0.771 | 9.19 | 11, 11 | 54 |
| 16 | 87.9, 86.4 | 75.1, 74.0 | 92.7, 91.1 | 3.33, 3.33 | -12.0%, -5.1% | 0.83, 0.99 | 1.311 | 10.11 | 9, 9 | 31 |
| 32 | 129.5, 129.3 | 117.8, 117.7 | 137.3, 137.1 | 6.44, 6.44 | -7.2%, -1.3% | 0.85, 1.00 | 2.545 | 14.05 | 6, 6 | 16 |
| 64 | 209.2, 211.7 | 197.8, 200.1 | 223.1, 225.8 | 12.56, 12.56 | -4.4%, +0.4% | 0.93, 1.02 | 5.014 | 24.81 | 3, 3 | 8 |

- `full-294` completed 200 frames in both repeats; its fit over frames 5-200 has a slope of 2.475 and 2.499 ms per frame, an intercept of 55.3 and 46.0 ms, and R^2 0.965 and 0.969.
  It stays below 900 ms at frame 200 in both repeats, so the largest cache length for the plan's step 7 is ">= 200 (bound)", not an optimum.
  Its reserve reached 49.85 GB in both repeats.
- Every window's c(W) equals (1 + W)(76,873,728 + 262,144) B to the byte, so a cached frame at 518x294 holds 76.9 MB plus 0.26 MB for the camera head.
  The resident set after warm-up is 6.859 GB; the largest transient is 0.629 GB at W = 4, 9 and 16, 0.696 GB at 32 and 1.111 GB at 64.
- The reserve, identical in both repeats, is 1.03x (W = 4) to 1.91x (W = 64) the allocated bytes N_m counts (the resident set plus c(W) plus the largest transient: 7.87 to 12.98 GB).
- The trim grows with W: 1.3-1.6% of t(W) at W = 4, 2.7-2.8% at 9, 3.8-3.9% at 16, 5.0% at 32 and 5.9-6.0% at 64.
  Wall minus t(W), which holds the upload, normalisation, trim and download, is 2.4-2.5 ms at W = 4 and 14.0-14.1 ms at W = 64.
- P5's fit of the mean t(W) over the two repeats against W + 2: a = 49.8 ms, b = 2.40 ms per frame, R^2 0.989.
  Fitted to each repeat alone: r1 a = 52.8 ms, b = 2.32, R^2 0.979, with the CPU-loaded `w4-294_r1`; r2 a = 46.9 ms, b = 2.47, R^2 0.995.
- How much a window moves the outputs, against `full-294` on frames 41-200 (identical in both repeats; every 8th pixel; translation in the pose encoding's units; not quality):

| W | Point map relative difference, median | Translation gap, median | Translation gap, max |
|---|---|---|---|
| 4 | 0.210 | 0.320 | 0.962 |
| 9 | 0.238 | 0.181 | 0.843 |
| 16 | 0.247 | 0.223 | 0.723 |
| 32 | 0.230 | 0.184 | 0.400 |
| 64 | 0.112 | 0.056 | 0.177 |

**Null.**
- Reproduction: v2's table 7, the same protocol on another GPU; table 8 is reported only.
- The authors' numbers are the null for the reproduction only, never for our serving numbers.
- The windows: `full-294`, which differs from each window arm in the trimming alone; frames 1 to W + 1 give the A/A floor.

**Against the registered gate (R1-R3 on `full-392`, each in every repeat).**
- R1, memory slope in 0.09-0.14 GB per frame: **holds** (0.1124 in all 5 repeats; table 7 0.115, the cache alone 0.1026).
- R2, fitted model time at frames 1, 10 and 40 within 157.5, 300 and 540 ms: **holds** (52.0-73.4, 91.3-106.3 and 215.7-224.5 ms over the 5 repeats).
  Flag: r5's fit at frame 10 is 0.761x table 7, below 0.8x, which the registration marks "protocol may differ" and asks this entry to explain.
  A missing component is ruled out: `step()` in the authors' mode is bitwise equal to `inference()` with all three heads, and global attention ran on the bf16 flash kernel.
  That supports timing the same components as the authors' code; it does not explain the time gap.
  A small part of the gap is table 7's own shape, which the plan had already marked as suspect: it rises 32 ms from frame 5 to frame 10 and then 32 ms every 10 frames, so a least-squares line through its own frames 5-40, fitted as R2 fits ours, gives 113.4 ms at frame 10, 0.945x its 120.
  That step accounts for 6.6 ms of r5's 28.7 ms shortfall, about 5.5 of its 23.9 percentage points.
  Against table 7's own line, our frame-10 fits are still 0.81-0.94x (r5 0.805x), and our fits are steeper, 3.65-4.37 ms per frame against the line's 3.51.
  The gap is not confined to frame 10: r5's fit is also 0.83x table 7 at frame 1, and the raw per-frame times are 1.19-1.39x table 7 at frame 1 but 0.76-0.91x at frame 10 and 0.86-0.93x at frame 20, so our curve over frames 1-40 has another shape than table 7's.
  The rest of the gap was not explained; why table 7 steps at frame 10 and why our curve differs were not tested.
- R3 on frames 5-191 (both repeats ran out of memory at frame 192, which the registration counts as no bug), R^2 >= 0.95, slope <= 9.8 ms per frame, t(40)/t(1) in 2.3-5.1: **holds** (R^2 0.975-0.977, slope 3.90-3.92, ratio 3.34-3.53; table 7's 3.9 ms and 3.43).
- All three hold, so the released code reproduces table 7 under this protocol, and step 1 ran.
  By the registration, later registrations may quote t(W) and c(W), and the plan's step 6 (StreamVGGT in the server) may be registered.

**Against the predictions registered in the runner header.**
- P1, R1 holds; per frame the cache grows by exactly 102.3 MB + 0.26 MB (392) and 76.9 MB + 0.26 MB (294); the peak at frame 40 is the resident set (about 6.8 GB) plus 4.5-5.5 GB: **holds** (102,334,464 + 262,144 B; 76,873,728 + 262,144 B; 6.86 + 5.22 GB).
- P2, R2 and R3 hold, at 0.85-2.1x table 7: **refuted in part, on the fast side**.
  R2 and R3 hold, and R3's slope is 1.00-1.01x table 7's and its t(40)/t(1) 0.97-1.03x.
  But R2's fits are 0.76-1.17x, with frame 10 below 0.85x in 3 of 5 repeats (0.76, 0.81, 0.83) and frame 1 below it in r5 (0.83).
- P3, `w50-392` takes 0.85-2.1x 220 ms at frame 200, with a peak of the resident set plus 5.5-6.5 GB: the time **holds** (1.169-1.171x); the peak is **refuted** (plus 7.44 GB in both repeats).
  R1's slope is about 0.01 GB per frame above the cache's own 0.1026, and the 392 arms keep every frame's outputs on the GPU, as `inference()` does; that is a likely source of the difference, not separated.
- P4, every window arm within 10% of `full-294`'s fit at frame W + 2: **refuted** (6 of 10 runs within; outside, W = 4 at +13.4% and +11.0%, W = 9 r1 at -13.4%, W = 16 r1 at -12.0%; none beyond 25%).
  The r1 misses below the line come with their reference: `full-294_r1`'s fit sits about 9 ms above r2's at its intercept (55.3 against 46.0 ms), while the window arms' t(W) agree across repeats within 2.6 ms for W >= 9.
  W = 4 lies above the line in both repeats, the quiet r2 included; why was not tested.
  The registration does not fit together here: P4's risk note expects a miss beyond 25% to reveal the trim's copy cost, but t(W) is model time, which excludes the trimming by the header's own reading, so P4 cannot see that cost.
  The trim is therefore reported on its own: 1.06 ms at W = 4 to 12.56 ms at W = 64, 1.3-6.0% of t(W).
  Whether that calls for the audit's ring buffer (approach B) is for the user to decide; neither P4's ratio nor the trim's share comes near 25%.
- P5, t(W) = a + b (W + 2) with a in 50-130 ms and b in 2-6 ms per frame, and c(W) = (1 + W)(73.3 MiB + 256 KiB): **refuted on a** (the fit of the two repeats' mean t(W): a = 49.8 ms, 0.2 ms below 50; b = 2.40 holds; R^2 0.989).
  By repeat the miss is larger: the quiet r2 gives a = 46.9 ms, 3.1 ms below, with b = 2.47; r1 gives a = 52.8 ms, inside, with b = 2.32, but it includes the CPU-loaded `w4-294_r1`.
  So a holds only in the repeat with the CPU-loaded run, and the mean's 0.2 ms understates the miss.
  c(W) **holds** to the byte at every W.
- P6, no W with N_m < N_c: **holds** (N_c 3-12, N_m 8-108; N_m exceeds N_c at every W).
  N_c uses G16's 0.89, calibrated on the server's back-to-back rate before G36's slowdown, and nothing here converts point clouds or streams, so it ranks the windows and is not a capacity.
  N_m counts allocated bytes, so it is an upper bound too: in these runs the reserve was 1.03-1.91x the allocated bytes, and the untrimmed `full-392` ran out of memory at 31 GB allocated, so N_m may overstate how many users fit; the plan's step 6 measures it in the server.

**Cost.**
About 20 minutes of GPU (the 21 timed runs about 18 minutes, the calibration 27 s, the bug checks about 1 minute) in 57 minutes of wall clock, of which 10 minutes were the registered quiet wait and 15 minutes a wait for another project's CPU load; the lab's own GPU, no charge.

**What it does not show.**
- Quality: the output differences above say how far a window moves the outputs, not whether they get worse; quality is the plan's step 7, whose long-sequence data still needs approval.
- Serving capacity: everything is B = 1, one process and at most 200 frames, with no point-cloud conversion or streaming.
- Which components table 7 times: at frame 40 our whole step is 0.98-1.08x table 7 and the aggregator alone 0.88-0.97x; both meet the one-sided bound, and this run cannot tell which the authors timed.
- Why our fits at frame 10 run 0.81-0.94x even of table 7's own line, with steeper slopes, and why table 7 steps at frame 10.
- Why the untrimmed runs' reserve reached about 50 GB with 31 GB allocated, and whether an allocator setting would let `full-392` reach frame 200.
- Why `w4-294` sits 11-13% above `full-294`'s line in both repeats, and why `full-294_r1` started slow.
- How much CPU load slowed `w4-294_r1` beyond the 79.6 against 67.7 ms seen; it was kept as registered, and every number that uses it (P4 at W = 4, P5's fit for r1 and for the mean, N_c at W = 4) carries it.

**What survives.**
- The released StreamVGGT at 05682bc reproduces v2 table 7's memory slope, its time slope and its level at frame 40 on this GPU under the registered protocol (n = 5 at 40 frames, n = 2 at 200).
- At 518x294 the serving costs may be quoted by later registrations, with the machine caveat: one frame takes a + b (W + 2) ms of model time, with a = 46.9 ms and b = 2.47 in the quiet repeat (52.8 and 2.32 in the repeat with the CPU-loaded run), plus a trim of 1-13 ms, and each user holds (1 + W) x 77.1 MB of cache, in allocated bytes; the allocator reserved more (P6).
- Trimming to frame 0 plus the latest W frames is correct (7 of 7 trims in the bug check at both resolutions, with the dropped-slot control failing each time) and keeps the cache constant once the window is full.
- In the authors' setting at 518x392 (every frame's outputs kept on the GPU, the default allocator), the untrimmed run does not reach frame 200 on this card: both repeats ran out of memory at frame 192 with 31 GB allocated and 50 GB reserved.
  Whether the cache alone would last 200 frames was not tested.

**What it overturns.**
- Nothing in this log: it is the first measurement of StreamVGGT here.
- Outside the log, the near-constant time of v1's figure 2 and v2's table 14, already withdrawn by the authors in issue #21, finds no support either (3.9 ms per cached frame).
- The plan's estimate that the untrimmed 518x392 run fits on the card to frame 200: its allocated memory came close (30.96 GB at frame 191, about 32 GB at frame 200 by extrapolation, against about 31 GB at frame 200), but the run ran out of memory at frame 192.
- That estimate and its own predictions P2 (in part), P3's peak, P4 and P5's a enter the refuted-claims index.

---

## G38 - CUT3R/TTT3R step 0 stopped at its bug checks with no timed run and no gate measured: at 512x384 the SDPA attention path's camera translation differs from the authors' path by up to 0.0092 over 12 frames, 2.2x the registered tolerance of 0.0042, while our step function matches the authors' code bitwise under both update rules at both resolutions

**Question.**
With the authors' CUT3R weights under TTT3R's code and both state update rules (`cut3r`, `ttt3r`), how long does one frame take on the RTX 6000 Ada, how much memory does it hold, and does the time stay flat as the sequence grows?
Does CUT3R's own attention path (SDPA, `return_attn=False`) at 512x384 reproduce the three published speeds, what does TTT3R's path (`return_attn=True`) add, and do the two rules run equally fast?
Registration two of plan `misty-painting-summit`, approved in plan mode on 2026-12-11.

**Setup.**
- Lane: exploratory (the learning lane).
  The registration and its operational readings are in the runner header, committed before any number (902c9a1); the shared hygiene fix 1bd07e0 landed before any GPU run.
- Borrowed, with the three published speeds the reproduction compares against, each from another GPU:
  - StreamVGGT v2 (arXiv 2507.11539v2) table 7's CUT3R row: A800, 512x384, 99-102 ms per frame, 101 ms the primary reference, because it times the last frame at our resolution; table 8's 102.5 ms at frame 200 supports it;
  - CUT3R (CVPR 2025, arXiv 2501.12387) table 4: 512x384, 17.00 FPS, about 59 ms per frame, GPU not stated;
  - TTT3R (ICLR 2026, arXiv 2509.26645): 20 FPS, 50 ms per frame, frame by frame on an unnamed 48 GB GPU, "the same as CUT3R".
  - The three disagree among themselves: 101 ms is 1.71x the 59 ms and 2.02x the 50 ms, and 59 ms is 1.18x the 50 ms.
    CUT3R's table 2 (512x144, A100, 16.58 FPS) times a whole-sequence batch protocol and is listed only.
  - Code: Inception3D/TTT3R @ edd6d8c; weights `cut3r_512_dpt_4_64.pth`, converted once offline into a plain state_dict (sha256 59dc706b05fc) and loaded with `weights_only=True`.
- Data: G37's 200-frame KITTI-360 sequence at 512x384 (the authors') and 512x288 (ours), with no reset.
- Arms, as registered, all B = 1, fp32 with autocast off, TF32 on as the authors' import sets it, our `step()` (`bench/cut3r_step.py`), outputs kept on the GPU:
  - step 0, interleaved, 2 repeats: `cut3r-384-sdpa` (rule `cut3r`, `return_attn=False`: CUT3R's own SDPA path), `cut3r-384` (rule `cut3r`, `return_attn=True`: TTT3R's explicit-matmul path, its default) and `ttt3r-384` (rule `ttt3r`, `return_attn=True`);
  - step 1, only if R1-R4 all hold: `cut3r-288`, `ttt3r-288` and `cut3r-288-sdpa`.
- The gates, each in every repeat, and the path each reads:
  - R1, `cut3r-384-sdpa` (SDPA): median model time of frames 10-200 at most 2.5 x 101 = 252.5 ms, applied exactly (the plan rounds it to 253); the ratios to 59 and 50 ms reported;
  - R2, `cut3r-384-sdpa` (SDPA): time flatness, the median of frames 190-200 over that of frames 10-20, in 0.95-1.10;
  - R3, `ttt3r-384` over `cut3r-384` (both `return_attn=True`): median time ratio at most 1.15;
  - R4, `cut3r-384` (`return_attn=True`): median model time of frames 10-200 at most 2.5 x 50 = 125 ms.
- Bug checks, where any failure exits 3 with no numbers, all at both resolutions on the same 12 frames:
  - curope bound with no fallback warning; the converted weights loaded strictly, with no missing and no unexpected keys;
  - `step()` against the authors' `inference_recurrent_lighter` under both rules, max relative difference at most 1e-5; positive controls, the two rules from frame 3 at least 1e-3 apart and a one-frame shift at least 1e-2;
  - the SDPA path against the authors' `cut3r` path, within its own tolerance because the kernels differ: point map relative difference median at most 1e-3 and 99th percentile at most 1e-2, camera translation within 1e-3 of the trajectory's extent, rotation within 0.1 degree;
  - no NaN, conf at least 1.
- Bug checks on every timed run, as registered: no NaN, conf at least 1, each user's state exactly 3,932,160 B, peak flatness at most 1.05, and a peak of at most 8 GB at 512x384.
- Operational readings, fixed in the header before any number: the SDPA relative difference is per pixel, |a - b| / |b| of the 3-vectors; the extent is the diagonal of the reference translations' bounding box; the rotation gap is the geodesic angle; R3 pairs repeats by number; "8 GB" is 8e9 bytes.
- The machine: G36 (PR #34) found it about 14% slower back to back than at G16 under driver 595.112.07, with a code change ruled out and the driver not separated from other host changes.
  The calibration against G36's `depthbf16` mean (13.56 updates/s, within 5%) is the standard for G37 and G38, and any absolute time here would not be comparable to entries before G36 without that caveat.
- Calibration:
  - The first attempt (11:35:31Z) had another project's process on the GPU and was redone, as registered, at 11:39:35Z, by which time the 1-minute load had risen from 1.2 to about 7.
    It gave 12.81 updates/s, -5.5% from G36, outside 5%, so the runner did not start (exit 1, 11:40:07Z).
  - The registration (S5) says only that a calibration more than 5% off does not start the run; it neither allows nor forbids a second one.
    Following G21, whose second attempt ran after the host had quieted and G16's step 0 had come back within 5%, the operator ran the same command once more at 11:41:40Z, having decided beforehand to allow one retry only.
    After another 10-minute quiet wait (11:41:48-11:51:38Z, load 0.9-7.0), it gave 13.03 updates/s, -3.9%, inside 5%.
    The host had not quieted at once: the load peaked at 6.99 at 11:42:48Z, the level of the failed attempt, and stayed at 0.9-1.4 only from 11:46:08Z to the end of the wait; every sample stayed below 8, so the registered quiet rule held.
    Both values are in `checks/calibration.json`.
    This choice was made after seeing a number, so it is named here: had the retry failed as well, G38 would not have started.
    G38's only result, the SDPA bug check, compares two paths' outputs on the same frames and does not depend on the calibration's speed, so the retry does not change it.
    Whether a calibration may be retried when G38 is rerun under a new number is for the user to decide in plan mode; the three calibrations on one day span nearly the whole ±5% band (below).
  - With G37's 14.13 (+4.2%) at 10:32Z, three calibrations on one day span 12.81-14.13 updates/s (n = 3), 9.7 percentage points, nearly the width of the ±5% band.
  - The idle SM clock was 210 MHz at both attempts (default clocks); no MPS daemon.
- Run 2026-12-11 11:22:04-11:54:30Z at 100b768, not dirty; image `recon:05682bc-edd6d8c`, sha256:adddf97cd384; driver 595.112.07; TTT3R edd6d8c.
  The first start, at 11:22:04Z, was stopped by the operator at 11:22:22Z before any GPU work and restarted with the same command, to record its exit code.
- Contamination: only the first calibration attempt, kept in `_redo`; no timed run exists to be contaminated.

**Command.**
```
bash experiments/stateful-recon/run_G38_cut3r-step0.sh           # resumable; here it stopped with exit 3, a failed bug check
bash experiments/stateful-recon/run_G38_cut3r-step0.sh metrics   # re-derives outputs/stateful-recon/G38/metrics.json: R1-R4 missing, step 0 not reproduced
python3 -m json.tool outputs/stateful-recon/G38/checks/equivalence.json   # every bug-check number below
python3 -m json.tool outputs/stateful-recon/G38/checks/calibration.json   # both calibrations
```

**Result.**
`metrics.json` holds no timed number: R1-R4 are missing and step 0 is not reproduced, because the bug checks failed before any timed run.

Bug checks (12 frames; `checks/equivalence.json`, `checks/curope.json`, `checks/load_gpu.json`):

| Check | 512x384 | 512x288 | Bound | Verdict |
|---|---|---|---|---|
| `step()` against `inference_recurrent_lighter`, rule `cut3r`, max relative difference | 0, bitwise | 0, bitwise | <= 1e-5 | pass |
| The same, rule `ttt3r` | 0, bitwise | 0, bitwise | <= 1e-5 | pass |
| Positive control, `cut3r` against `ttt3r` from frame 3 | 0.027-0.323 | 0.055-0.277 | >= 1e-3 | pass |
| Positive control, one-frame shift | 0.154-0.852 | 0.151-0.851 | >= 1e-2 | pass |
| SDPA path, point map relative difference, median | 1.91e-4 | 1.88e-4 | <= 1e-3 | pass |
| SDPA path, point map relative difference, 99th percentile | 3.82e-3 | 3.17e-3 | <= 1e-2 | pass |
| SDPA path, camera translation gap, max | **0.00921**, bound 0.00420 (extent 4.198) | 0.00258, bound 0.00374 (extent 3.736) | <= 1e-3 x extent | **fail** at 512x384 |
| SDPA path, rotation gap, max | 0.075 degree | 0.057 degree | <= 0.1 degree | pass |
| No NaN; smallest conf | yes; 1.0 | yes; 1.0 | conf >= 1 | pass |

- curope: RoPE2D is bound to the compiled `.so`, and nothing was printed on import.
  The strict load on the GPU found 1,248 tensors with no missing and no unexpected keys.
- The one failure: at 512x384 the SDPA path's largest camera translation gap over the 12 frames is 2.2x its tolerance.
  The other three SDPA statistics at 512x384, and all four at 512x288, are inside.
- The bug checks registered for every timed run (the state's 3,932,160 B, peak flatness, the 8 GB peak) read timed runs; none ran, so these checks were not run.
- After the stop, by reading the code rather than by a new run: the comparison (`path_difference` in `bench/cut3r_step.py`) computes what the header registers, with the translation bound at 1e-3 of the reference translations' bounding-box diagonal.
  `step()` takes its rule from its argument, not from `model.config`, so the SDPA arm ran the `cut3r` rule against the authors' `cut3r` path.
- Before the run, a CPU run of the check on 4 frames, with curope's kernel transcribed into PyTorch, had the SDPA path within its tolerance (runner header); it covered no CUDA kernel and a third of the frames.

**Null.**
- Reproduction: table 7's CUT3R row (101 ms) first, with CUT3R's table 4 (59 ms) and TTT3R's 50 ms beside it; the same protocol on other GPUs.
- The authors' numbers are the null for the reproduction only, never for our serving numbers.
- The SDPA path: the authors' explicit-matmul `cut3r` path on the same frames.

**Against the registered gates.**

| Gate | Path | Threshold | Per repeat | Verdict |
|---|---|---|---|---|
| R1 | `cut3r-384-sdpa`, SDPA | median of frames 10-200 <= 252.5 ms | none | not measured |
| R2 | `cut3r-384-sdpa`, SDPA | flatness in 0.95-1.10 | none | not measured |
| R3 | `ttt3r-384` over `cut3r-384`, both `return_attn=True` | <= 1.15 | none | not measured |
| R4 | `cut3r-384`, `return_attn=True` | median of frames 10-200 <= 125 ms | none | not measured |

- R3 and R4 do not read the SDPA path, but the bug checks gate every timed run together, as registered, so none ran.
- The reproduction is therefore neither established nor refuted.
- What the registration says follows: a failed bug check gives no numbers, and with step 0 not reproduced CUT3R stays out of the server while the user decides the next step in plan mode.
  The options for that decision: change the tolerance or the registration; first find the cause (the translation gap frame by frame, which SDPA kernel is selected, what turning TF32 off does); or record the SDPA path's divergence as a result.
  A rerun after a fix is a new entry under a new number, with the same thresholds.

**Against the predictions registered in the runner header.**
- P1-P6 are not tested: each reads timed runs, and none ran.
- P5's equivalence is read over the 200 frames of each `cut3r-288-sdpa` and `cut3r-288` repeat pair; the 12-frame bug check at 512x288 is inside the tolerance, which is not that reading.

**Cost.**
About 2.8 minutes of GPU (three calibration runs of 46, 32 and 32 s, and the bug checks about 1 minute, 11:53:32-11:54:29Z, counted as G37 counts its own) in 32 minutes of wall clock, most of it two 10-minute quiet waits and about 3 minutes waiting for another project's GPU process; the lab's own GPU, no charge.

**What it does not show.**
- Any speed or memory of CUT3R or TTT3R on this GPU: nothing was timed, so the three published speeds are neither reproduced nor contradicted.
- Whether the SDPA divergence is a property of the kernels (fp32 with TF32, through a recurrent state that carries each frame's difference forward), a tolerance too tight for 512x384, or a bug in our check.
  The reading above found no bug, but the gap frame by frame (only its maximum was recorded), the kernel selected and the effect of TF32 were not measured.
- Whether the gap grows with the number of frames, or reaches 512x288 over a longer sequence.

**What survives.**
- `step()` reproduces the authors' `inference_recurrent_lighter` frame by frame, bitwise, under both rules at both resolutions, and both positive controls clear their bounds by more than a factor of 10.
- The converted weights load strictly, and curope runs its CUDA kernel.
- The plan's step 6 needs exactly these, but by the registration no G38 number may be quoted until R1-R4 hold.
- The SDPA path agrees with the authors' path on the point map (median 1.9e-4, 99th percentile 3.2e-3 to 3.8e-3) and on rotation (at most 0.075 degree); only the camera translation at 512x384 falls outside.

**What it overturns.**
Nothing: no claim in this log concerns CUT3R or TTT3R, and G38 produced no timed number, so it adds no row to the refuted-claims index.

---

## G42 - Whole-scene step 0 (S2Tok against ReCoSplat) stopped at its reproduction check with no main arm run: S2Tok's 50-view Mip-NeRF 360 Final PSNR came out at 16.98 dB over 7 scenes against a registered 20.66 dB, which was a misquote of ZipSplat's row; S2Tok's own row is 18.00 dB, and G43 reruns the step with that reference

**Question.**
The user decided to replace StreamSplat, which reconstructs from two keyframes and keeps no scene, with a model that accumulates the whole scene as 3D Gaussians.
Of the two released feed-forward models that take an unposed image stream causally and do that, S2Tok and ReCoSplat, which one should the live server use, or neither?
Registered in plan mode (plan `misty-painting-summit`, the whole-scene step 0) and approved on 2026-12-14; the registration is the runner header.

**Setup.**
- Lane: exploratory; the registration was committed before any GPU run (4625c82), and its operational readings after stage A and before stage B (d5faa28).
- Borrowed:
  - S2Tok, arXiv 2610.08978v1, code @ 96e8f58, weights `s2tok/s2tok_252.pt` (CC BY-NC 4.0);
  - ReCoSplat, arXiv 2603.09968v2 (3DV 2027), code @ 2aed81e, weights `recosplat/recosplat.safetensors` (MIT; the code has no licence file and is run from the untracked clone only).
  - Both sha256 are in `third_party/weights/SHA256SUMS`; each model runs in its own image, `s2tok:96e8f58` (sha256:40b6d04bbc8e) and `recosplat:2aed81e` (sha256:8022170823c4), built from the clones' requirements and `uv.lock` (`docker/s2tok`, `docker/recosplat`).
- Stage A, a look with no number: each upstream's own entry point on garden.
  S2Tok's demo kept 59,904 Gaussians (6.2 MB); ReCoSplat's COLMAP entry point, given COLMAP's cameras, 3,953,476 (980 MB).
  The two scenes were shown to the user as gsplat renders beside the photos (`outputs/stateful-recon/G42/look/garden-sheet.png`), not in our viewer, because ReCoSplat's .ply is about 1 GB.
- Stage B, registered: 7 Mip-NeRF 360 scenes, every 8th image held out, arms S-fp32, S-bf16, S-bf16-16k, R8 and R4 (the runner header), with S-repro first, S2Tok's 50-view protocol from its appendices D.5 and E, as the quality reproduction.
- Run 2026-12-14 10:33-10:56Z at d5faa28, not dirty; RTX 6000 Ada, driver 595.112.07; quiet CPU 10:33-10:43Z (load 0.0-1.4), idle SM clock 210 MHz, no MPS.
  Calibration: G16's step 0 at 13.48 updates/s, -0.5% from G36's mean, inside 5%.

**Command.**
```
git checkout d5faa28 -- experiments/stateful-recon/run_G42_whole-scene-step0.sh bench/wholescene_step0.py   # the runner and scoring as run (reference 20.66)
bash experiments/stateful-recon/run_G42_whole-scene-step0.sh look      # stage A
bash experiments/stateful-recon/run_G42_whole-scene-step0.sh           # stage B; here it stopped with exit 3 at bug check 6
python3 -m json.tool outputs/stateful-recon/G42/metrics.json            # S-repro per scene and the check
git checkout HEAD -- bench/wholescene_step0.py                          # back to the current scoring (reference 18.00)
```

**Result.**
- Bug checks 1-5 passed on garden:
  - ReCoSplat's Gaussians did not move when its placeholder extrinsics changed (gap 0, and 0 between two identical calls);
  - its chunk times summed to the whole call within 5%;
  - our renderer on its exported .ply differed from its own gsplat decoder by at most 0.49/255;
  - S2Tok's .ply read back within 2e-7 of the Gaussians in memory, and its bf16 step ran.
- S-repro, Final PSNR at the 49 targets per scene, on the 7 of the paper's 9 scenes we have (flowers and treehill are not on this machine): bicycle 15.40, bonsai 17.58, counter 16.73, garden 18.23, kitchen 17.12, room 16.68, stump 17.13 dB; mean 16.98 dB (n = 7 scenes, one run each: the outputs are deterministic).
- Against the registered 20.66 dB, 3.68 dB below, outside 2 dB: bug check 6 stopped the runner (exit 3) before any main arm, as registered.
- Our code was checked first, as the registration asks (`probes/g42_repro_diagnostics.py`, output in `outputs/stateful-recon/G42/checks/repro_diagnostics.json`):
  - each scene's first context frame rendered from its own camera, where neither the scale nor the poses enter, gives 13.7-18.7 dB, the level of the targets (16.98) and of the context views (15.4-18.2);
  - the scale search's best grid point lies inside its grid in every scene;
  - fitting a focal multiplier with the scale raises the targets by 0-0.5 dB.
- The cause was the reference: 20.66 dB is ZipSplat†'s row in S2Tok's tables 2 and 6 (Mip-NeRF 360, 50 views, Final); S2Tok's own row is 18.00 dB (Intermediate 19.16).
  The number came from the literature-survey agent and was not checked against the paper before approval.
  Against 18.00 dB, 16.98 is 1.02 dB below, inside 2 dB.
- The other borrowed numbers were re-checked against the papers and hold: S2Tok's 81 ms per view on an A100 (table 1), ReCoSplat's 45.1 and 41.1 frames/s on an RTX 6000 Ada (section 4.2).
- A development run before stage B (S-bf16 and R8 on stump, `outputs/stateful-recon/scratch/g42-dev`, a code test) already computed every metric on that one scene, among them R8's A of -0.90 and S-bf16's 3.07, and showed ReCoSplat predicting 0.58x COLMAP's focal.
  The operational readings in the runner header were written after it (d5faa28): most fix how the registered metrics are computed, but two are changes, the stage A presentation and the added focal-fitted Final, reported only; no threshold, arm or metric of the selection changed.

**Null.**
None measured: no main arm ran.

**Against the registration.**
Bug check 6 failed, so as registered G42 gives no selection and no other number; the fix (the reference corrected to 18.00 dB) and the rerun are G43, approved as an amendment in plan mode on 2026-12-14 with every other arm, metric, threshold and prediction unchanged.

**Cost.**
This machine's GPU: stage B 23 minutes including the 10-minute quiet wait, stage A 3 minutes and the development run about 2; the two images hold 18.1 GB of new disk, the weights 11.4 GB.

**What it overturns.**
Nothing; it is the first measurement of either model here.
The misquote is a lesson for registrations that borrow a number: quote it from the paper's table, with the row named.

## G43 - S2Tok is selected to replace StreamSplat: in bf16 one frame's update takes 78 ms at the median (p95 126 ms), a one-stream bound of 11 users at one update per second (8-14 by scene), and its whole scene scores 16.7 dB from held-out views, with every scene's late views 3.4-5.7 dB above the first frame's scene; ReCoSplat without poses or focal reproduces its authors' speed (182 ms per 8-frame chunk against 177) but fails both quality rules: 13.9 dB, and its late views gain 3 dB in none of the 7 scenes

**Question.**
G42's question, rerun from nothing under its registration with one correction: of S2Tok and ReCoSplat, the two released feed-forward models that take an unposed image stream causally and accumulate a whole scene as 3D Gaussians, which should the live server use, or neither?
G42 stopped at its reproduction check on a misquoted reference (G42); the amendment, approved in plan mode on 2026-12-14, set S2Tok's reference to its own 18.00 dB and changed nothing else.

**Setup.**
- Lane: exploratory; the registration is the runner header (`experiments/stateful-recon/run_G43_whole-scene-step0.sh`, 4b29efd), committed before any G43 run; the scoring code with the corrected reference is d93e0c0.
- Models, images, weights, data and arms as in G42: 7 Mip-NeRF 360 scenes, every 8th image held out, the rest fed in order; S-fp32, S-bf16 and S-bf16-16k (S2Tok with 4000, 4000 and 16000 tokens), R8 and R4 (ReCoSplat, unposed and uncalibrated, chunks of 8 and of 8 then 4), S-repro first.
  Quality from one run per arm and scene (the outputs are deterministic); time from those runs plus a second repeat on bonsai, garden and kitchen.
- Metrics and selection as registered (the runner header): update time t (pooled median after 10 updates and a 16-frame warm-up), U = floor(0.9 s / t), per-user memory at 3 minutes of one update per second and U_mem, Q (Final PSNR at held-out COLMAP cameras with one fitted scale, median over scenes), and A (late-third held-out views, final scene minus the first update's scene with its most favourable scale).
- Run 2026-12-14 14:06-23:36Z at 4b29efd, not dirty, every run uncontaminated; RTX 6000 Ada, driver 595.112.07; images `s2tok:96e8f58` (40b6d04bbc8e) and `recosplat:2aed81e` (8022170823c4).
  - Calibration: G16's step 0 at 13.15 updates/s (-3.0% from G36) at 14:16Z, and 13.13 (-3.1%) at the resume, inside 5%; idle SM clock 210 MHz both times, no MPS.
  - At 17:16Z another project of the operator's started a CPU-heavy job (load 11-19); the runner waited, as registered, for 10 quiet minutes before its next run, found none within the hour, and stopped (exit 1, 18:13Z) after 29 of the 50 main runs.
    It was restarted unchanged once the load had stayed below 8 for 5 minutes (19:36Z), redid its quiet wait and calibration, and resumed with the remaining runs; no run was redone.
  - The registered check is the 1-minute load before each run, and it was below 8 for all 57 runs.
    Seventeen runs ended with it at 8.2-13.6, partly from their own image decoding and .ply writing.
    Nine of them are among the 30 runs pooled into t: both repeats of R4 and S-bf16-16k on garden and of R4 and R8 on kitchen, and R4's first on bonsai.
    Their repeats agree with each other (below), but both members of those pairs ended loaded, so the agreement does not show the load was harmless.

**Command.**
```
bash experiments/stateful-recon/run_G43_whole-scene-step0.sh           # stage B, resumable
bash experiments/stateful-recon/run_G43_whole-scene-step0.sh metrics   # re-derives outputs/stateful-recon/G43/metrics.json
python3 -m json.tool outputs/stateful-recon/G43/metrics.json            # every number below
```

**Result.**
Bug checks 1-7 passed, as in G42 (ReCoSplat's placeholder extrinsics changed nothing, its chunk times summed to its call within 5%, our renderer matched its decoder within 0.49/255, S2Tok's .ply read back within 2e-7).
S-repro: 16.98 dB over the 7 scenes against S2Tok's 18.00, 1.02 dB below, inside 2 dB (bug check 6).

| arm | t median / p95 (ms) | U | per-user memory at 3 min, worst scene (extrapolated) | U_mem | Q (dB) | scenes with A >= 3 dB | eliminated by |
|---|---|---|---|---|---|---|---|
| S-fp32 | 145.2 / 343.3 | 6 | 27 MB | 1,507 | 16.72 | 7 | no |
| S-bf16 | 77.7 / 126.3 | 11 | 27 MB | 1,453 | 16.71 | 7 | no |
| S-bf16-16k | 77.6 / 125.8 | 11 | 66 MB | 540 | 16.71 | 7 | no (selected) |
| R8 | 182.0 / 193.0 per chunk | 4 | 8.8 GB | 4 | 13.94 | 0 | Q, A |
| R4 | 116.9 / 128.8 per chunk | 7 | 5.2 GB | 7 | 13.89 | 0 | Q, A |

- Per scene (S-bf16-16k): Q bicycle 17.15, bonsai 16.42, counter 16.26, garden 16.71, kitchen 17.03, room 16.54, stump 18.38 dB; A 3.44 (stump) to 5.66 dB.
  R8: Q 12.09 (counter) to 17.71 (stump), A -0.90 to 2.29 dB.
- Per-user memory is an extrapolation, as registered: S2Tok's worst (66 MB) comes from stump's 109 fed frames, and ReCoSplat's from at most 272 fed frames to 720 or 1440.
- Selection, as registered: both ReCoSplat arms fall to Q and to A; the three S2Tok arms survive, all within 0.3 dB of the best Q (S-fp32's 16.72), so the smaller t picks S-bf16-16k over S-bf16 by 0.16 ms.
  That last step is a coin toss: S-bf16 and S-bf16-16k are the same run in the five scenes whose memory never reached 4000 tokens, and differ only on bicycle (+0.33 dB) and stump (+0.20 dB), where it filled at fed frames 32 and 29.
- Time depends on the scene, because S2Tok's step grows with its tokens: S-bf16 per run 102.6-103.7 ms on bonsai (3,205 tokens), 77.5-78.4 on garden, 64.0-64.3 on kitchen (1,922); S-bf16's repeats agree within 0.5-1.1% (all 15 pairs within 0.1-3.6%), and U is 8-14 by scene.
  From steps 10-20 to 170-180 the step slows 1.5-2.4x in bf16 and 2.7-4.9x in fp32, so late in a long session U is lower still (S-bf16-16k on bonsai: 122 ms at steps 170-180, U = 7).
  ReCoSplat's chunk is flatter: the last 3 chunks take 1.15-1.30x chunks 2-4.
- ReCoSplat's speed reproduces its paper: 182.0 ms per 8-frame chunk against 177 (1.03x) on the same card model.
- Reported only; the focal-fitted Final was added after the development run (G42), post hoc, and enters no rule:
  - ReCoSplat predicted a focal 0.58-0.71 of COLMAP's; fitting one focal multiplier with the scale on the fed frames gives R8 15.35 dB, against S2Tok's 16.83-17.03, whose fitted multipliers are 0.63-1.10.
    Whether the focal is why ReCoSplat fails A is not tested: the fit enters Final only, and on stump S2Tok fits a similar multiplier (0.63) and passes A while R8 does not.
  - ReCoSplat's camera error, RMSE over the trajectory's diagonal: 0.017-0.134.
  - Gaussians and .ply: S-bf16-16k 59k-270k (6-28 MB); R8 2.7-3.4M after the authors' opacity pruning (0.68-0.84 GB).
  - Intermediate (S-bf16-16k): 15.65-18.42 dB; forgetting (the first third's views at a third of the stream minus Final): -0.59 to +1.50 dB.
  - The scale search hit its grid's lower edge (0.0009) once, R8 on kitchen; that scene's R8 Q (12.42 dB) is a value at the edge of the search, not a fitted optimum.

**Null.**
Quality: each model's first-update scene for A (same model, same scene, only the later frames missing, given its best scale on the scored views); the other model, the same renderer, crop and cameras for Q.
Time: the authors' numbers (ReCoSplat's 177 ms on this card; S2Tok's 81 ms on an A100, another card, listed only) and StreamSplat's 66-74 ms per update here (G36).

**Against the registered predictions.**
- P1: S-bf16 at 77.7 ms holds; S-fp32 at 1.87x S-bf16, outside 1.2-1.8, is refuted; the 4000-token cap filled in 2 of 7 scenes (frames 29-32), not between frames 40 and 150 everywhere: refuted.
- P2 holds: R8 182.0 ms, inside 150-265 and within 1.5x of 177 (reproduced); R4 116.9 ms, inside 100-180.
- P3: U holds for S2Tok (6 and 11) and R8 (4); R4's 7 is above 3-6: refuted. Memory: S2Tok 12-66 MB holds; R8's 8.8 GB is above 2-6 GB: refuted; R4's 5.2 GB holds.
- P4 holds (16.98 against 18.00).
- P5: S2Tok's 16.7 dB holds; S-bf16-16k's gain over S-bf16 is 0.0 dB at the median, not 0.5-2: refuted; ReCoSplat's 13.9 dB is below 15-20: refuted.
- P6: S-bf16-16k in 7 scenes holds; S-fp32 and S-bf16 pass in 7, not 2-6, and R8 and R4 in 0, not 5-7: refuted.
- P7, ReCoSplat selected: refuted.

**Cost.**
This machine's GPU: 8.1 hours of wall clock (14:06-23:36Z less the 83-minute stop), most of it the hygiene's waits between runs; the containers ran 0.6 hours and the scoring passes about 2.2 hours (the runner scores every finished run at each report, so the resume added a full pass).
With G42 (0.4 hours) and the development run, the step used about 3.4 GPU hours against the plan's cap of 2.5; the overrun is the scoring, not the runs.
Outputs 23 GB, untracked.

**What it overturns.**
- Our expectation that ReCoSplat would be the better whole-scene model (P5-P7): on these 7 photo streams, without poses or focal, it scores 2.8 dB below S2Tok and its later frames add little from held-out views; why is not tested.
- Nothing in earlier entries; the capacity numbers so far are StreamSplat's, and G43's U is a one-stream bound, not a capacity.
- Not tested: ReCoSplat given the true focal (its calibrated mode), phone video instead of photos, several users at once, moving objects.

## G41 - Two tenants in two containers with different software, on the RTX 6000 Ada after the H200 smoke job failed: the heavy tenant (StreamVGGT) makes the light tenant's (StreamSplat's) update 1.48x slower under time-slicing and 1.73-1.74x under MPS, and capping the heavy tenant at 25% of the SMs brings it only to 1.41x, 0.95 of time-slicing where the registration needed 0.85; a negative result: the GPU layer does not protect the light tenant. MPS gives the pair 0.11-0.12 more normalised throughput than time-slicing, all of it to the heavy tenant

**Question.**
Step 0 of the cross-environment co-location line.
StreamSplat (the light tenant; its image runs Python 3.9 and CUDA 12.4) and StreamVGGT (the heavy tenant; Python 3.11 and torch 2.3.1) cannot share a process, so the in-process scheduling that protected users in G21 cannot help them; only the GPU layer's modes are left.
Under time-slicing, MPS, and MPS with an SM cap on the heavy tenant, how much slower is the light tenant's update than alone, and what does the heavy tenant pay?
Registered in plan mode and approved on 2026-12-12, with an approved amendment before any run (the number G41, since G40 was taken; each tenant encodes its result as SSU1 after every update, as the server does; every container binds the host's /dev/shm so MPS clients reach their server).

**Setup.**
- Lane: exploratory; the registration is in the runner header.
- Where: the registration's fallback, this lab's RTX 6000 Ada with driver 595.112.07 (about 14% slower since 9 December, G36), under Docker (`--ipc=host --pid=host`), between 01:00 and 06:00 Asia/Taipei, because the nano4 smoke job failed on the H200 (below).
  These numbers are the Ada's and are compared only with arms on the same card; the predictions were estimates for the H200.
- Tenants: `bench/tenant_loop.py`, the live server's engines (StreamSplat: ViT-S depth, OptD, CUDA graphs; StreamVGGT: W = 9, three heads, 518x294), on the KITTI-360 clip played back and forth, updating back to back for 180 s from a common go; only updates that end 5-175 s after go count.
  After each update a tenant encodes the result as SSU1 q8 and checks it, outside the timed span.
- Arms, nine per repeat, two repeats on one card, the second in reverse order: `solo-ss`, `solo-ss-mps` (MPS at 100%), `solo-vggt`, `solo-vggt-cap25`, `solo-vggt-cap50`, `ts` (both tenants, no MPS), `mps` (both, MPS, no cap), `cap25` and `cap50` (`mps` with the heavy tenant at 25% or 50% of the SMs).
- Run 2026-12-13 17:12-19:03Z (01:12-03:03 Asia/Taipei) at 46cfab4 (every `meta.json`, not dirty), StreamSplat @ 5d686e9, StreamVGGT @ 05682bc, in the Docker images the nano4 SIFs were built from.
  Before this branch was pushed, its history was rewritten to replace the nano4 user name in the runner's nano4 paths with a placeholder, so the run commit is 0ab744e here; its files are identical to 46cfab4's apart from that string, which the local path does not read.
  Five times, once before the first run and before four others, the runner waited 10 minutes for a quiet CPU (a 1-minute load average below 8), as the local hygiene asks; no run was marked contaminated, redone or aborted.
- Bug checks, all passed: MPS attached in every MPS arm (both tenants are clients of our daemon, typed M+C) and absent elsewhere (typed C); the cap binds (`solo-vggt-cap25` at 0.58x and `solo-vggt-cap50` at 0.84-0.85x of `solo-vggt`'s rate, gate below 0.90); only our processes on the GPU; one card and driver over all runs; both tenants exit 0 with finite outputs and overlap for at least 170 s; provenance.
- After the runs, daffedd moved the nano4 user name out of the runner into `G41_NANO_USER`; it touches only the nano4 subcommands, not the local path that produced these numbers.
  The merge e6bbf41 then brought PR #36's changes to the frozen `bench/live_server.py`; they are all in its `Server` class, module helpers for it and the command line, and the `Engine` class and frame size `bench/tenant_loop.py` uses are unchanged, so rerunning at the branch tip measures the same path.

**Command.**
```
bash experiments/isolation/run_G41_cross-env-step0.sh local           # 01:00-06:00 Asia/Taipei, idle GPU, no MPS
bash experiments/isolation/run_G41_cross-env-step0.sh metrics local   # re-derives outputs/isolation/G41/local/metrics.json
```

**Result.**
Each cell gives the two repeats (one value when they agree to the shown digits); F is the light tenant's median update time over `solo-ss`'s, and S is the two tenants' rates over their rates alone, summed.

| arm | light p50 / p95 (ms) | light updates/s | F | heavy p50 (ms) | heavy updates/s | heavy / alone | S | GPU memory (MiB) | power (W) |
|---|---|---|---|---|---|---|---|---|---|
| `solo-ss` | 47.3 / 54.9-55.0 | 20.05-20.06 | 1 | | | | | 2,353 | 283 |
| `solo-ss-mps` | 48.0-48.1 / 55.9 | 19.68-19.77 | 1.015-1.016 | | | | | 2,382 | 278-279 |
| `solo-vggt` | | | | 79.7-80.5 | 12.18-12.24 | 1 | | 8,847-8,919 | 279 |
| `solo-vggt-cap25` | | | | 138.7-138.9 | 7.11 | 0.58 | | 8,492-8,520 | 241-242 |
| `solo-vggt-cap50` | | | | 94.5-94.6 | 10.32-10.37 | 0.84-0.85 | | 8,610 | 283-284 |
| `ts` | 70.0-70.2 / 87.6-88.1 | 13.01-13.06 | **1.479-1.482** | 216.3-218.2 | 4.51-4.56 | 0.37 | 1.019-1.024 | 11,164 | 280-281 |
| `mps` | 81.6-82.5 / 86.4-86.9 | 11.83-11.96 | **1.726-1.742** | 148.3-150.8 | 6.61-6.69 | 0.54-0.55 | 1.132-1.143 | 11,189-11,261 | 293 |
| `cap25` | 66.8 / 70.2-70.3 | 14.51 | **1.411-1.413** | 285.2-285.9 | 3.47-3.48 | 0.285 | 1.008 | 10,805-10,833 | 287 |
| `cap50` | 72.7-72.9 / 77.0 | 13.37-13.38 | 1.537-1.539 | 191.7-191.9 | 5.15 | 0.42 | 1.088-1.089 | 10,923-11,021 | 291-292 |

- **The problem exists (D1 holds)**: without a cap the heavy tenant makes the light tenant's update 1.48x slower under time-slicing and 1.73-1.74x under MPS, in both repeats.
- **The cap does not help enough (D2 fails)**: under `cap25` the light tenant's update is 1.41x, 0.952 and 0.955 of the better uncapped mode (time-slicing); the registration needed 0.85 or less.
  So, as registered, this is a negative result: none of the GPU layer's three modes protects the light tenant here, and the capacity run is not registered.
- Reported, not a criterion: against its matched control `mps`, the cap does shorten the light tenant's update (1.41 against 1.73-1.74x, 0.81-0.82), but it is only 4.5-4.8% shorter than under time-slicing without MPS.
  The light tenant's p95, reported only, is lowest under `cap25` (70.2-70.3 ms against 86.4-88.1 without a cap).
- The cap's price falls on the heavy tenant: 0.285 of its rate alone under `cap25`, against 0.37 under time-slicing and 0.54-0.55 under MPS.
- MPS against time-slicing, the sentence the roadmap asked for: S_mps - S_ts is +0.113 and +0.119, above 0.05, so on this card and pair MPS adds normalised throughput over time-slicing; all of it goes to the heavy tenant (0.54-0.55 of alone against 0.37), while the light tenant loses (11.83-11.96 against 13.01-13.06 updates/s).
- The MPS daemon alone costs StreamSplat 1.4-1.9% of its rate (`solo-ss-mps` at 0.981-0.986 of `solo-ss`).

**Null.**
`solo-ss` for every co-location arm (another tenant or not, one factor), interleaved in each repeat; `mps` for `cap25` (the cap or not); `ts` against `mps` differs only in MPS.
F = 1 is rejected in every co-location arm.
The registration's second null, equal F among the modes, is rejected too (reported, not a decision): `mps` is 0.24-0.26 above `ts` and `cap25` 0.07 below it, against at most 0.016 between the repeats of one arm.

**Against the thresholds and predictions registered in the runner header.**
- D1, min(F_ts, F_mps) >= 1.15: **holds** (1.482, 1.479).
- D2, F_cap25 <= 0.85 x min(F_ts, F_mps): **fails** (0.952, 0.955).
- P1, alone on the H200, StreamSplat 25-45 ms and StreamVGGT 40-70 ms per update: **not tested**; it is an estimate for the H200, and the fallback's numbers are not compared with the H200 (on the Ada: 47.3 and 79.7-80.5 ms).
- P2, F_ts and F_mps both 1.7-2.3, less than 0.15 apart: **refuted**; F_mps is inside (1.73-1.74), F_ts below (1.48), 0.25-0.26 apart.
- P3, F_cap25 1.15-1.5, F_cap50 1.3-1.8, the heavy tenant under `cap25` at 0.3-0.6 of alone: **refuted** by the last part only (0.285); both F are inside (1.41, 1.54).
- P4, S_ts 0.90-1.02, S_mps 0.95-1.10, S_mps - S_ts 0.00-0.08: **refuted** (S_ts 1.019-1.024, S_mps 1.132-1.143, 0.113-0.119 apart).
- P5, `solo-ss-mps` at 0.97-1.00 of `solo-ss`'s rate: **holds** (0.981-0.986).

**The nano4 smoke job, which produced no number here.**
The registration's smoke job runs the nine arms for 30 s each on an H200 before any main job.
It failed its tenant check at `solo-vggt-cap25`: StreamVGGT raised cuDNN's `CUDNN_STATUS_NOT_INITIALIZED` under MPS at 25% (the recon image: torch 2.3.1+cu121, cuDNN 8.9.2; driver 580.196.11), after `solo-ss`, `solo-ss-mps` and `solo-vggt` had passed.
The same image under MPS at 25% runs on the Ada (`solo-vggt-cap25` above); the cause on the H200 was not diagnosed.
As registered, the line moved to the local fallback with the registration unchanged, and the main job was never submitted.
The job directories on nano4 were deleted once the diagnostics were back here; the shared images and weights stay until 2026-12-26.

**Cost.**
nano4: the first smoke submission pended on its partition's minimum GPU count and was cancelled before it started (0 GPU hours); the second ran 3 min 23 s and failed (0.056 GPU hours, 3.38 SU at 60 SU per GPU hour, of the 2.25 GPU hours the plan allowed).
Here: 01:02-03:03 Asia/Taipei, about 50 minutes of it the quiet-CPU waits; the lab's own GPU, no charge.

**What it overturns.**
- Nothing earlier is withdrawn; this entry's refuted predictions P2, P3 and P4 enter the refuted-claims index.
- G31 found an MPS cap protecting normal users as well as round-robin, with two StreamSplat processes in one software environment on an RTX 6000 Ada (2026-12-03), where two processes without a cap made StreamSplat's update 2.06-2.13x slower.
  With StreamVGGT as the heavy tenant in another environment, time-slicing alone costs the light tenant only 1.48x and a 25% cap brings that to 1.41x, so G31's margin of the cap over the uncapped modes does not carry over to this pair; the two setups also differ in load (G31: users at 1 keyframe per second against an SLO; here both tenants back to back).
- G26 found that MPS admitted no more users than time-slicing for split StreamSplat servers on an RTX 6000 Ada (2026-12-01), at 1 keyframe per second per user; back to back its split servers ran 0.94-0.965x one process's rate under MPS against 0.917x under time-slicing.
  Here, with two different tenants back to back, MPS adds 0.11-0.12 of normalised throughput over time-slicing. Both hold in their own scope; why MPS gives this pair more is not tested.
- For the report: across software environments only the GPU layer is left, and on this card the cap does not shorten the light tenant's update by the registered 15% below the best uncapped mode (0.952-0.955 of time-slicing).
- Not tested: the H200 (the smoke job failed); caps other than 25% and 50%; users at 1 keyframe per second with an SLO (the capacity run); the cause of the cuDNN failure under MPS on the H200.

---

## G44b - One S2Tok user's whole scene reaches a headless browser at one update per second: the server takes 115 ms per update (p95 118 ms) and sends 1.5 MB (at most 1.8 MB), the browser parses and uploads it in 28 ms (p95 38 ms), and the viewer draws it within 58.4-58.7 dB of gsplat at all 7 views; every step 0 gate holds

**Question.**
Step 0 of the whole-scene integration (G43 chose S2Tok): before any multi-user number, does one user's whole scene reach a browser at one update per second within the registered budgets, and does the browser draw the scene the server sent?

**Setup.**
- Lane: exploratory, not the report's main table; registered as step 0 of the integration plan approved in plan mode on 2026-12-14, with the browser moved from a public tunnel to this machine by the plan approved on 2026-12-16.
- Run 2026-12-16 10:30Z on this machine's RTX 6000 Ada, driver 595.112.07, commit 74f05d3 (clean).
- Server: `bench/live.sh --model s2tok` (448x252 input, 4000 scene tokens, q8 static whole-scene updates, round-robin, period 1 s), a fresh process.
- Browser: headless Chrome for Testing 153 on the same GPU (WebGPU over Vulkan) opening `user.html`; its camera a fake one playing the Mip-NeRF 360 garden photos (185, `images_4`, name order) at one frame per second, centre-cropped to 16:9 and 512x288 as `probes/live_client.py` sends them (`g44b.py clip`); 120 s.
- Comparison: the last update the page received, drawn by the viewer's eval mode at 7 cameras about the scene's centre (its home view, turned 20 and 40 degrees left and right and 15 degrees up and down; 640x360, 50 degree vertical field of view), and by gsplat 1.5.3 (classic, grey 0.5 background as the viewer draws a static scene) from the same decoded update at the same cameras.
- Contamination: no GPU process besides the server and this Chromium; CPUs 4.3% busy.
- Deviation: the plan's second browser, a real phone over the tailnet, was not run (it needs the user); the plan's StreamSplat control is quoted from G20 and G28 instead of rerun, because StreamSplat is out of the demo since 2026-12-16.

**Command.**
```
bash experiments/whole-scene/run_G44b_s2tok-step0.sh
bash experiments/whole-scene/run_G44b_s2tok-step0.sh metrics    # outputs/whole-scene/G44b/metrics.json (g44b.py metrics)
```

**Results** (n = 119 updates, all shown; no drops).

| | p50 | p95 | max | gate |
|---|---|---|---|---|
| server update (model and q8 encoding) | 115.0 ms | 117.6 ms | | p95 <= 300 ms: holds |
| bytes per update | 1.52 MB | | 1.82 MB | <= 4 MB: holds |
| browser apply (parse and GPU upload) | 28.0 ms | 38.0 ms | | p95 <= 300 ms: holds |
| JPEG arrival to shown | 201 ms | 221 ms | | reported |
| PSNR, viewer against gsplat, 7 views | | | | min >= 30 dB: holds (58.37-58.68 dB) |

- The scene held 2,673 of its 4,000 tokens after 120 updates (state 17.8 MB), and the last update carried 54,369 Gaussians; the process reserved 10.7 GiB.
- The viewer's pixels differ from gsplat's by at most 2/255 at six views and 5/255 at one; 9% of pixels differ at all.
- StreamSplat's numbers for comparison, from other settings: q8 updates of 2.07 MB at a fixed 73,728 Gaussians (G20) and an apply of 9-10 ms in Chrome on Windows on an RTX 3060 (G28). They were not measured on this machine and this browser, so the ratio is not a matched comparison.

**What it means.**
- One S2Tok user fits every step 0 budget with room: the server uses 12% of each second, an update is under half the 4 MB budget, and the browser's work is an eighth of its budget.
- The browser draws what the server sent: the WebGPU viewer and gsplat agree to within a few levels per pixel, so any quality loss a user sees comes from the model or the q8 encoding, not the viewer.
- This is one user on one scene for 2 minutes; the multi-user numbers are G45 onward.

**Overturns.** Nothing; it is the first measurement of S2Tok in a browser.

**Files.** `experiments/whole-scene/run_G44b_s2tok-step0.sh`, `experiments/whole-scene/g44b.py`, `experiments/whole-scene/g44b_browser.mjs`; raw outputs under `outputs/whole-scene/G44b/` (untracked).

---

## G45b - S2Tok's live server serves 5 users at one update per second on the RTX 6000 Ada, as one user's cost at a full scene memory (155-157 ms) predicts, and 6 fail in both repeats; but on the scene the rule chose (bonsai, full only at update 165) just 8-22% of the updates ran with a full memory, so the 5 holds for 3-minute bonsai sessions, not for every user's memory full

**Question.**
How many S2Tok users does the live server serve at one update per second when every user's scene memory is full, and does one user's cost at the full memory predict that number?
S2Tok had served one user at a time; G43's 11 users was a one-stream bound from a 78 ms update at a smaller input, and an S2Tok update grows slower as the user's scene grows, until its 4000 tokens are full.

**Setup.**
- Lane: the report's main table; registered in plan mode on 2026-12-16 (step 1 and 2 of the capacity plan), the hypotheses fixed in the runner's header before any run.
- Numbered G45b: G45 is a teammate's warm-standby entry (PR #44), begun earlier the same day.
- Runs 2026-12-16 10:33-11:54Z on this machine's RTX 6000 Ada, driver 595.112.07, commits 74f05d3 and 6606417 (the same code; clean).
- Server: `bench/live.sh --model s2tok` (448x252 input, 4000 scene tokens, q8 static whole-scene updates, round-robin, latest-wins, period 1 s), admission off (margin 100), a fresh server per run.
- Users: `probes/live_client.py` over loopback, 0.25 s apart, each walking a Mip-NeRF 360 scene's `images_4` photos at one per second (centre-cropped to 16:9 and 512x288) to the end and back, user i starting 7 photos after user i - 1; 180 s.
- Step 1: one user on each of the 7 scenes; from its updates, the update at which the memory is full, the cost t at the cap (median of the last 30 updates), and the prediction floor(0.89 s / t), the server's own admission rule.
- Step 2: N users on the most expensive of the scenes that fill the cap, N = 1, 2, ... with 2 repeats, until two N in a row fail in both.
- Pass (G34): every keyframe but the first and last gets a result, and every user's p95 from JPEG arrival to shown is at most 1 s.
- Contamination: every run had only the server on the GPU and the CPUs 0.8-3.9% busy; no run was redone.
- The GPU's busy share is the server loop's (the sum of update times over the run's span), because nvidia-smi's `utilization.gpu` reads near 0 during S2Tok updates while the power rises.

**Pre-registered hypotheses.**
- H1: capacity of at least 3; refuted below 3.
- H2: capacity within 1 of step 1's prediction; refuted at 2 or more below.
- Flat at the cap: refuted for a scene when a 50-update block's median rises more than 10% after the memory is full.
- Scope: every user's scene memory full; typical scenes are cheaper and not claimed.

**Command.**
```
bash experiments/capacity/run_G45b_s2tok-capacity.sh            # step 1, then step 2
bash experiments/capacity/run_G45b_s2tok-capacity.sh metrics    # outputs/capacity/G45b/metrics.json
```

**Results, step 1** (one user, 179 updates per scene).

| scene | tokens at the end | full at update | t | prediction | bytes per update, max | e2e p95 |
|---|---|---|---|---|---|---|
| bicycle | 4000 | 19 | 155 ms | 5 | 2.45 MB | 178 ms |
| bonsai | 4000 | 165 | 157 ms | 5 | 2.20 MB | 183 ms |
| stump | 4000 | 21 | 157 ms | 5 | 1.74 MB | 176 ms |
| counter | 3754 | | 144 ms | 6 | 1.85 MB | 167 ms |
| room | 2894 | | 115 ms | 7 | 1.78 MB | 139 ms |
| garden | 2723 | | 110 ms | 8 | 1.82 MB | 132 ms |
| kitchen | 2209 | | 96 ms | 9 | 1.29 MB | 119 ms |

- Bicycle and stump stay flat after the cap: their three 50-update blocks' medians are 155 ms and 157 ms, within 0.5% of each other.
- Bonsai fills too late for a 50-update block, so its flatness is untested; the runner reports it as flat because no block rose.
- Bonsai's update grows from 64 ms (its first 10 updates) to 157 ms as its scene grows from 601 to 4000 tokens.
- For the scenes that do not fill, t is the last 30 updates' median, a cost below the cap's.

**Results, step 2** (bonsai, the most expensive of the three that fill by under 1 ms; 2 repeats per N).

| N | pass | worst e2e p95 | update p50 | updates at the cap | update at the cap, p50 | loop busy, whole run | loop busy, last 30 s | egress | GPU memory | dropped |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2 of 2 | 177-182 ms | 110-112 ms | 8% | 157-159 ms | 0.11-0.12 | 0.16 | 13.7 Mbit/s | 12,507 MiB | 0 |
| 2 | 2 of 2 | 179-181 ms | 116-117 ms | 18% | 158-159 ms | 0.24 | 0.32 | 28.8 Mbit/s | 12,549-12,555 MiB | 0 |
| 3 | 2 of 2 | 183-184 ms | 121 ms | 22% | 161-162 ms | 0.36 | 0.48 | 43.2 Mbit/s | 12,671-12,677 MiB | 0 |
| 4 | 2 of 2 | 182-187 ms | 117 ms | 17% | 160-162 ms | 0.47 | 0.63 | 56.3-56.5 Mbit/s | 12,793-12,795 MiB | 0 |
| 5 | 2 of 2 | 282-287 ms | 121-122 ms | 18% | 176 ms | 0.62 | 0.84 | 71.0 Mbit/s | 12,891-12,913 MiB | 0 |
| 6 | 0 of 2 (4 of 6 users miss) | 984-994 ms | 126 ms | 19% | 178 ms | 0.75 | 1.00 | 85.2 Mbit/s | 12,985 MiB | 10 |
| 7 | 0 of 2 (7 of 7 miss) | 1,062-1,094 ms | 125-126 ms | 17% | 178 ms | 0.83 | 1.00 | 93.0 Mbit/s | 13,073-13,075 MiB | 75 |

- Capacity 5, in both repeats: H1 holds (5 against 3) and H2 holds (5 against the prediction of 5).
- The columns "updates at the cap", "update at the cap" and "loop busy, last 30 s" were computed after the run from the events' `state_bytes` and times; the others are the runner's.
- Each user adds about 95 MiB of GPU memory and 14 Mbit/s of egress.

**The scope did not hold.**
- The registered rule picked bonsai, which fills only at update 165 of 179, so in step 2 only 8-22% of the updates ran with a full memory: the run measured 3-minute bonsai sessions whose memories fill near their end, not every user's memory full.
- At the cap an update costs 157-162 ms up to N = 4 and 176-178 ms from N = 5; 5 users at 176 ms take 0.88 s of every second, at the 0.89 s margin, so whether 5 users all at a full memory pass is not measured here.
- Stump fills at update 21 and costs the same 157 ms; its step 2 would answer that and is not run (a change to the registration).

**The MPS trigger.**
- The plan asks for a new plan when the GPU is less than 80% busy at capacity; the registered reading, the loop's busy share over the whole run, is 0.62 at N = 5, so it fires.
- Over the last 30 s, when more memories are full, the loop is 0.84 busy at N = 5 and 1.00 at N = 6 and 7: the whole-run share averages in the cheap early updates, and the users fail when the loop is saturated, not while the GPU waits.
- How busy the GPU itself is inside an update is not measured (nvidia-smi reads near 0).

**What it means.**
- On this GPU the live server serves about 5 S2Tok users, half of G43's one-stream bound, because at the live input and a full memory an update costs 155-157 ms, not 78 ms.
- One user's cost at the cap predicts the capacity through the admission rule; sharing the loop adds about 12% per update from N = 5 (176 against 157 ms), a mechanism not tested.
- For the demo, 5 phones is the measured limit on this scene and 4 the safe number until a scene that fills early is measured.

**Overturns.** Nothing refuted.
G43's 11 users was a one-stream bound at a 78 ms median update; the capacity measured on the live server is 5.

**Files.** `experiments/capacity/run_G45b_s2tok-capacity.sh`, `bench/live_lib.sh`, `bench/live_metrics.py`, `probes/live_client.py`; raw outputs under `outputs/capacity/G45b/` (untracked).

---

## G46 - When twice G45b's capacity (10 S2Tok users) join within 2.25 s, the live server's admission admits all 10, because it charges each one the 60 ms update of an empty scene; as their scenes grow, all 10 miss the SLO (worst p95 1.11 s, 138 of 178 results each) and 407 keyframes are dropped, the same in both repeats

**Question.**
When many S2Tok users join at once, does the live server's admission admit more users than it can serve once their scenes grow?
The server admits a user while (admitted + 1) / period is at most 0.89 times its estimated update rate, one estimate charged to every user, which starts from the warm-up and then follows the measured updates; an S2Tok update is cheap while a scene is small and about 2.5 times slower once it is full (G45b).

**Setup.**
- Lane: the report's main table; registered in plan mode on 2026-12-16 (step 3 of the capacity plan), the hypothesis fixed in the runner's header before any run.
- Runs 2026-12-16 11:54-12:01Z on this machine's RTX 6000 Ada, driver 595.112.07, commit 6606417 (clean).
- G45b's server, users and checks, with the server's own admission (`--admission-margin 0.89`, its default since G19).
- 10 users offered (2 x G45b's capacity of 5), joining 0.25 s apart, all on G45b's step 2 scene (bonsai), 180 s each; 2 repeats.
- Contamination: only the server on the GPU, the CPUs under 4% busy, in both runs.

**Pre-registered hypothesis.**
The server admits more than the capacity, and some admitted users miss the SLO or lose keyframes.
Refuted if, in both repeats, at most 5 users are admitted, every admitted user meets the SLO and no keyframe is dropped.

**Command.**
```
bash experiments/capacity/run_G46_s2tok-admission.sh            # after G45b
bash experiments/capacity/run_G46_s2tok-admission.sh metrics    # outputs/capacity/G46/metrics.json
```

**Results.**

| | r1 | r2 |
|---|---|---|
| admitted of 10 offered | 10 | 10 |
| admitted users missing the SLO | 10 | 10 |
| results per user, of 178 | 138 | 138 |
| worst e2e p95 | 1.107 s | 1.110 s |
| median user's e2e p50 | 0.356 s | 0.359 s |
| keyframes dropped (queue, latest-wins) | 407 | 407 |
| updates per second | 7.62 | 7.62 |
| update p50 / p95 | 120 / 180 ms | 121 / 179 ms |
| loop busy, whole run | 0.94 | 0.94 |
| egress | 105 Mbit/s | 105 Mbit/s |

- The admission's load at each join, from the events, rose by 0.06 per user to 0.599 at the tenth, below 0.89, so no one was refused.
- The hypothesis holds in both repeats: twice the capacity was admitted and every admitted user missed the SLO.
- A dropped keyframe is a view that never enters that user's scene, so the over-admission costs scene coverage as well as latency.
- On bonsai the memories fill late (G45b), so the overload builds over the session; on a scene that fills early it would come sooner, not run.

**What it means.**
- With S2Tok the admission's single estimate, taken while scenes are empty, charges each user about 40% of what the user will cost once the scene is full, so a crowd that joins together is admitted on the cheap cost.
- A fix charges every user the full-scene cost (157 ms on these scenes) or re-checks as scenes grow; no fix is part of this entry.

**Overturns.** Nothing refuted.
G19's admission kept every admitted user within the SLO with StreamSplat, whose update cost does not grow; that result does not carry to S2Tok.

**Files.** `experiments/capacity/run_G46_s2tok-admission.sh`, with G45b's; raw outputs under `outputs/capacity/G46/` (untracked).

---

## G47 - SplatVisor works with S2Tok and keeps each user's full scene: a session suspends in 90-237 ms and resumes with its 26.7 MB scene intact; the process hibernates in 4.1-4.7 s (10,824 MiB to 0) and wakes in 1.7-1.9 s, delaying a joining user's first result by 1.9 s; a session with a full scene migrates in 43-317 ms with no keyframe lost; but two servers on one GPU slow each other's updates to about 320 ms, and at 2 users each the destination's admission refused all 20 moves

**Question.**
What do SplatVisor's suspend and resume, hibernate and wake, and live migration cost with S2Tok, and does a user's scene survive them?
G39 measured them with StreamSplat; S2Tok's per-user state is the whole scene memory (26.7 MB when full, about StreamSplat's 24.3 MiB of features), and its server process holds about 11 GiB of GPU memory, against StreamSplat's 2.3 GiB.

**Setup.**
- Lane: the report's main table, beside G39; registered in plan mode on 2026-12-16 (step 4 of the capacity plan), the pass criteria fixed in the runner's header before any run.
- Runs 2026-12-16 12:01-12:27Z on this machine's RTX 6000 Ada, driver 595.112.07; parts A1 and A2 at commit 6606417, part B at 3825670 (both clean).
- G39's driver (`experiments/visor/g39.py`) in the S2Tok live image, fresh S2Tok servers (`bench/live.sh --model s2tok`, admission on at 0.89) on 8780 and 8781, users walking G45b's step 2 scene (bonsai) to its end and back.
- Every part waits 180 s, G45b's fill time for bonsai plus 15 s, so every user's scene memory is full before the first action.
- A1: 4 users (min(8, C - 1), C = 5 from G45b); one session suspended and resumed 5 s later, 10 times.
- A2: an idle server hibernated and woken 10 times with NVIDIA's cuda-checkpoint (NVIDIA/cuda-checkpoint at ffac063f, driver 595.112.07), then 20 single-user joins, alternately to an awake and a hibernated server.
- B: two servers with one user each, then a third user moved between them 20 times (G39: 8 users each).
- Scene check (`experiments/visor/g47.py`): a user's state before a suspend equals its state at its first update after the resume, and a migrated user's state on arrival equals its state at its last update on the source; both full (4000 tokens, 26,672,008 B).
- Contamination: only the parts' own server processes on the GPU and the CPUs 2-3% busy, in every part.
- Deviation: part B first ran 2 users on each server ((C - 1) / 2) and measured no migration (below); it was rerun with one user on each, after a fix to `g47.py`, which had counted no migration as no keyframe lost.

**Pre-registered pass criteria.**
No migration loses a keyframe, every scene is full and kept through every suspend and migration, and hibernation leaves no GPU memory in use.
Times are reported beside G39's, without a threshold.

**Command.**
```
bash experiments/visor/run_G47_s2tok-visor.sh            # after G45b
bash experiments/visor/run_G47_s2tok-visor.sh metrics    # outputs/visor/G47/metrics.json
```

**Results.**

| | S2Tok (G47) | StreamSplat (G39) |
|---|---|---|
| suspend reply | 90-237 ms, median 102 ms | at most 47 ms |
| resume, next result | 0.24-1.16 s after the resume | within 0.93 s |
| scene after resume | full and equal to before, 10 of 10 | (not measured) |
| hibernate | 4,121-4,719 ms, median 4,227 ms | 1,008-1,120 ms |
| wake | 1,689-1,872 ms, median 1,730 ms | 631-698 ms |
| GPU memory while hibernated | 10,824 MiB to no process | 2,312 MiB to no process |
| a joining user's first result, awake / hibernated (medians of 10) | 1.64 / 3.57 s (+1.93 s) | 1.60 / 2.46 s (+0.87 s) |
| migration, command to state loaded | 43-317 ms, median 129 ms, 26,674,060 B each | 58-128 ms, 25,512,764 B |
| keyframes lost in 20 migrations | 0; results 0.98-1.02 s apart around each | 0; 0.953-1.061 s apart |
| scene after migration | full and equal to the source's, 20 of 20 | (not measured) |
| other users' e2e p95, without / during migrations | 211 / 214 ms (2 users) | 95.9 / 98.7 ms (16 users) |

- Every pass criterion holds: no keyframe lost, every scene full and kept through 10 suspends and 20 migrations, and nothing left on the GPU while hibernated.
- The allocator's allocated memory fell by -4 to 25 MiB at 8 of the 10 suspends, and by 1,037 and 1,732 MiB at the two whose reply took 232-237 ms: the other users' updates move the allocator between the two readings, as in G39.

**The first part B, 2 users on each server.**
- With 5 users on two servers sharing the GPU, an update at a full scene took 311-327 ms (median per server), twice G45b's 157 ms on one server; with 3 users it took 172-184 ms.
- The destination's admission charges the joining user that estimate, so (2 + 1) x 0.32 s exceeded 0.89 s and all 20 moves were refused ("the GPU is full"); the other users' p95 was 383 ms.
- Its outputs are kept in `outputs/visor/G47/refused_b_2_per_server/`.

**What it means.**
- Suspend and migration carry S2Tok's whole scene without loss, in about G39's time, because the state moved is about the same size.
- Hibernation copies the whole process, so it is about 4 times slower with S2Tok's 11 GiB than with StreamSplat's 2.3 GiB, and a user joining a hibernated server waits about 2 s longer.
- Migrating between two servers on one GPU needs room under the destination's admission, and two processes sharing the GPU each run at about half speed.
  The pair held 3 users here and refused moves at 5, where one server serves 5 (G45b); the pair's capacity was not measured.

**Overturns.** Nothing; it is the first measurement of SplatVisor with S2Tok.

**Files.** `experiments/visor/run_G47_s2tok-visor.sh`, `experiments/visor/g47.py`, `experiments/visor/g39.py`; raw outputs under `outputs/visor/G47/` (untracked).

---

## G48 - With every user's scene memory full (stump, 89-92% of updates at the cap), the live server still serves 5 S2Tok users at one update per second, as predicted, and 6 fail in both repeats; at 5 users the loop is 84% busy while every memory is full, and from 6 it saturates at 5.7 updates per second, so no MPS plan follows

**Question.**
How many S2Tok users does the live server keep within the SLO when every user's scene memory is full?
G45b measured 5 on bonsai, which fills only at update 165 of 179, so 8-22% of its updates ran with a full memory and its 5 was not the full-memory capacity.

**Setup.**
- Lane: the report's main table; registered in plan mode on 2026-12-16 as an amendment to the capacity plan (step 2 on stump instead of the rule's bonsai, plus the scope check and the MPS reading below), fixed in the runner's header before any run.
- Runs 2026-12-16 12:41-13:34Z on this machine's RTX 6000 Ada, driver 595.112.07, commit da1f3ee (clean).
- G45b's step 2 unchanged but for the scene: a fresh server per run (`bench/live.sh --model s2tok`, admission off), N simulated users 0.25 s apart, each walking stump's 125 `images_4` photos to the end and back from 7 photos after the previous user, 180 s, N = 1, 2, ... with 2 repeats until two N in a row fail in both, G34's SLO.
- Prediction: G45b's step 1 for stump, floor(0.89 s / 157 ms) = 5.
- Contamination: only the server on the GPU and the CPUs 1.0-3.9% busy in every run; no run was redone.

**Pre-registered hypotheses.**
- Scope: at least 80% of each run's updates are made with a full memory.
- H1: capacity of at least 3; refuted below 3.
- H2: capacity within 1 of the prediction; refuted at 3 or fewer.
- MPS: the loop's busy share while every memory is full, at capacity, under 0.8 asks for a separate MPS or multi-process plan; at 0.8 or more, none.

**Command.**
```
bash experiments/capacity/run_G48_s2tok-capacity-full.sh            # after G45b
bash experiments/capacity/run_G48_s2tok-capacity-full.sh metrics    # outputs/capacity/G48/metrics.json
```

**Results** (2 repeats per N; the ranges are over the repeats).

| N | pass | worst e2e p95 | median user's e2e p50 | update p50 | updates at the cap | every memory full from | loop busy then | updates per second | egress | GPU memory | power | dropped |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2 of 2 | 176-177 ms | 167-172 ms | 155-156 ms | 89% | 20 s | 0.15-0.16 | 1.01 | 11.4 Mbit/s | 11,977 MiB | 100-105 W | 0 |
| 2 | 2 of 2 | 178-179 ms | 172-174 ms | 156 ms | 90% | 20-21 s | 0.31 | 2.00 | 23.0 Mbit/s | 12,031-12,047 MiB | 140-142 W | 0 |
| 3 | 2 of 2 | 179 ms | 168-169 ms | 157-158 ms | 91% | 20 s | 0.47 | 2.99 | 33.7 Mbit/s | 11,923 MiB | 176-178 W | 0 |
| 4 | 2 of 2 | 180-182 ms | 171 ms | 159 ms | 92% | 21 s | 0.63 | 3.99 | 44.2 Mbit/s | 12,007 MiB | 216-217 W | 0 |
| 5 | 2 of 2 | 281-284 ms | 195-196 ms | 169-170 ms | 92% | 21 s | 0.84 | 4.99 | 55.5-55.6 Mbit/s | 12,095 MiB | 252-254 W | 0 |
| 6 | 0 of 2 (6 of 6 users miss) | 1,134-1,136 ms | 589-590 ms | 176 ms | 92% | 21 s | 1.00 | 5.70-5.71 | 62.7 Mbit/s | 12,165 MiB | 278-279 W | 48 |
| 7 | 0 of 2 (7 of 7 miss) | 1,146-1,155 ms | 626-633 ms | 176 ms | 91% | 21 s | 1.00 | 5.75-5.77 | 64.9-65.1 Mbit/s | 12,237-12,297 MiB | 280 W | 213 |

- Every hypothesis holds: the scope (89-92% of updates at the cap in every run), H1 (5 against 3) and H2 (5 against the prediction of 5).
- MPS: the busy share while every memory is full is 0.84 at capacity, above 0.8, so no MPS plan follows; from N = 6 the loop is busy all the time and serves at most 5.7-5.8 updates per second, so every user falls behind at once.
- Bytes per update: median 1.33-1.44 MB, at most 2.13 MB; each user adds about 11 Mbit/s of egress.
- The update at the cap costs 155-159 ms up to N = 4 and 169-176 ms from N = 5, while the board's power rises from 100 W at one user to 280 W at six; whether the GPU slows its clock near its power limit was not measured.

**What it means.**
- On this GPU the live server serves 5 S2Tok users with full scenes at one update per second, the number the single-user cost predicts; G45b's 5 on bonsai also holds when every memory is full.
- The limit is the loop's own time: one process doing one user's update at a time is busy 84% of each second at 5 users and saturated at 6, so there is no time between updates to give another process.
  Whether the GPU idles inside an update was not measured (nvidia-smi reads near 0); in G47 two processes on the GPU made each other's updates about twice as long.
- For the demo, 5 phones at most.

**Overturns.** Nothing refuted.
It settles G45b's open scope: 5 users holds with every memory full.

**Files.** `experiments/capacity/run_G48_s2tok-capacity-full.sh`, with G45b's `bench/live_lib.sh` and `bench/live_metrics.py`; raw outputs under `outputs/capacity/G48/` (untracked).

---

## G49 - S2Tok's own Gaussians give a keyframe's camera direction within 2.2 degrees (median) on bonsai but 13.0 on stump, against a registered 10, and the extra decode they need costs 42-45 ms per update against 30, so the camera-based coverage game was not built

**Question.**
Can S2Tok's own output give each keyframe's camera centre, well enough for a coverage game that credits a cell seen from two directions, and at what cost to the live server?
S2Tok outputs no pose and the phone sends none.

**Setup.**
- Lane: exploratory, for a demo feature; registered in plan mode on 2026-12-17 (the coverage game, opt-in per user), the hypotheses fixed in the runner's header before any run.
- Runs 2026-12-17 07:19-07:21Z on this machine's RTX 6000 Ada, driver 595.112.07, commit d0196e9 (clean); offline in the s2tok-live image, with the demo server stopped.
- Method (`bench/coverage.py`): after each `step()`, the keyframe's 576 patches are decoded once more from the encoding `step()` computed (the scene it returns is untouched); each patch's 3D point is the opacity-weighted geometric median of its 32 Gaussians (S2Tok's `token_centroids`); a DLT, Hartley-normalised and reweighted by reprojection error, gives the camera centre with no focal length.
  A synthetic self-check recovers a known camera to 1e-3, and to 0.1 with a tenth of the points moved off their rays.
- Data: Mip-NeRF 360 stump (125 photos) and bonsai (292), every photo in name order, as the live server receives them (the client's 16:9 crop, 448x252, bf16).
- Metric: the centres aligned to COLMAP's (`poses_bounds.npy`) by one similarity per scene; the angle between the direction from the scene's centre (the last update's median Gaussian, mapped the same way) to the camera and COLMAP's.
- Null: every camera at COLMAP's first centre.
- Bug check: the first photo's centre within 10% of its median depth of the origin, since S2Tok's world frame is the first camera's.
- Contamination: only the run's own process on the GPU (one per scene, in turn); the CPUs 9.4% busy.

**Pre-registered hypotheses.**
- H1: angle at most 10 degrees at the median and 20 at the 90th percentile, on both scenes; refuted otherwise, and then the game is not built and the user chooses a pose-free variant or none.
- H2: the extra decode and the DLT cost at most 30 ms per update at a full memory (stump); at 5 users the loop is 84% busy (G48), about 32 ms a second per user left.
- H3 (capacity with every user playing) and H4 (a stump replay fires the game) were to follow the server and page code, which H1's refutation stopped.

**Command.**
```
bash experiments/coverage-game/run_G49_coverage-game.sh pose      # then metrics
bash experiments/coverage-game/run_G49_coverage-game.sh metrics   # outputs/coverage-game/G49/metrics.json
```

**Results.**

| Scene | Photos | Angle p50 | Angle p90 | Null p50 / p90 | First centre from origin | Centre error / camera spread | Step p50 | Extra p50 at a full memory |
|---|---|---|---|---|---|---|---|---|
| stump | 125 | 13.0 deg | 25.2 deg | 87.2 / 147.5 deg | 2.6% of depth | 0.35 | 158 ms | 42.3 ms (104 photos) |
| bonsai | 292 | 2.2 deg | 4.1 deg | 33.4 / 53.0 deg | 8.1% of depth | 0.12 | 150 ms | 45.3 ms (127 photos) |

- The bug check holds on both scenes.
- H1 is refuted by stump; bonsai passes with room to spare.
  On stump the median is 10.7 degrees (p90 17.6) before its memory fills at photo 22 and 13.2 (p90 28.6) after, with five photos at 41-69 degrees; bonsai stays near 2 degrees throughout (2.0 before, 2.5 after, worst 9.9).
- H2 is refuted: the extra decode costs 42-45 ms at a full memory, as its decoder runs over the memory's 4000 tokens and all 576 patches.

**What it means.**
- S2Tok's Gaussians do carry the camera: every direction beats the null by far, and on bonsai, a compact indoor scene, it is within a few degrees of COLMAP.
  On stump, an outdoor scene with grass and far background, the error is near the game's 30-degree coverage rule at the 90th percentile, so standing still could score from the error alone.
  Which property of the scene matters was not tested; two scenes do not separate indoor from outdoor.
- At 42-45 ms per update, 5 users who all play would need about 5 x (170 + 43) ms, more than a second, so the camera costs about one user of capacity; not measured.
- The game goes on without a camera (the user's choice): a pose-free variant, registered separately.

**Overturns.** Nothing earlier; H1 and H2 are added to the index of refuted claims.

**Files.** `bench/coverage.py`, `experiments/coverage-game/run_G49_coverage-game.sh`, `experiments/coverage-game/g49.py`; raw outputs under `outputs/coverage-game/G49/` (untracked).

---

## G50 - A pose-free scan game on S2Tok's memory fill fires in all seven recorded walks (18-164 s) and, through the real page, at the update the rule predicts, 0.20 s after its capture; but standing still on stump grows the memory 12% against a registered 2%, and a forward drive stalls the meter at 24%

**Question.**
Does S2Tok's own scene-memory fill work as a pose-free scan meter: does it stay still when the player does, when does the game fire, and does the real page fire it as the rule says?
G49 refuted the camera-based game; the user chose a pose-free variant.

**Setup.**
- Lane: exploratory, for a demo feature; registered in plan mode on 2026-12-17, the hypotheses fixed in the runner's header before any run.
- The meter: `tokens / max_tokens`, which every S2Tok update's header now carries; the memory grows only by the patches S2Tok's admission head finds new, and never shrinks until Clear.
- The rule (`g50.py fires`, the page's `scan-game.ts`): the wave plays once, until Clear, at the first shown update where the memory is full, or at least half full with the last 10 shown updates adding under 2% of its tokens.
  The rule was chosen after seeing the seven walks' tokens at every 10th update (G45b's step 1 summary), so the replay below is a consistency check, not a test.
- Opt-in: a Game toggle before Connect, or `user.html?game=1`; the server does not know who plays.
- Runs 2026-12-17 on this machine's RTX 6000 Ada, driver 595.112.07: replay, still and unseen 07:40-07:42Z at commit 42d5e18; the browser walk 08:37-08:39Z at 2e8398b and again 08:41-08:43Z at 717e0d2 (a taller window so the screenshot shows the meter, and the wave's text in white); all clean, the GPU free of other processes before each part.
- replay: G45b's seven single-user walks (Mip-NeRF 360, one photo a second, 179 updates each), tokens from their update events.
- still: the first photo of stump and of bonsai sent 60 times through S2Tok offline, as the live server receives it (the client's 16:9 crop, 448x252, bf16).
- unseen: the KITTI-360 clip the server ships for its warm-up (64 frames, a forward drive), the same way, with no hypothesis.
- browser: G44b's protocol (a fresh live server, a headless Chromium on this GPU whose fake camera plays garden's photos at one a second, 120 s), with `game=1`; the page sampled every 250 ms, screenshots when the wave shows and at the end.

**Pre-registered hypotheses.**
- H1: the rule fires within 180 s in all seven recorded walks.
- H2: standing still, the memory grows by under 2% of the first photo's tokens over 60 photos, and the rule does not fire; refuted, the game stops for the user's decision.

**Command.**
```
bash experiments/coverage-game/run_G50_scan-game.sh replay     # then still, unseen, browser
bash experiments/coverage-game/run_G50_scan-game.sh metrics    # outputs/coverage-game/G50/metrics.json
```

**Results.**

| Walk | Fires at update | After | Memory then |
|---|---|---|---|
| bicycle | 19 | 18 s | full |
| stump | 21 | 20 s | full |
| garden | 41 | 40 s | 66% |
| room | 70 | 69 s | 54% |
| counter | 89 | 88 s | 74% |
| kitchen | 126 | 125 s | 52% |
| bonsai | 165 | 164 s | full |

- H1 holds (a consistency check, as said).
- H2 is refuted: standing still, bonsai's memory stays at 576 tokens, but stump's grows to 645 (+12.0%), all within the first 8 photos and none in the last 50; the meter moves 1.7 points, and the rule fires on neither.
- unseen: the forward drive grows the memory from 576 to 974 tokens (24% of the limit), already 945 by the 17th frame; the rule does not fire. Whether S2Tok finds the street views alike or the clip's 448x336 frames, stretched to 16:9, matter was not separated.
- browser: 119 of 119 updates shown in both runs; the page showed the wave once, at keyframe 39 and then 40, the keyframe the rule gives on the shown updates in each run, 37.9 and 38.9 s after the first result, with the memory 65-66% full; that update took 0.20 s from capture to display in both, and the event log holds the page's `wave` event.
  Capture to display p50 0.19-0.20 s and p95 0.20-0.22 s; update p50 115-117 ms and 1.52-1.54 MB, as G44b's 115 ms and 1.5 MB on the same scene: the header's two integers cost nothing measurable.
  No page errors. The view in the screenshots is black, as headless screenshots do not capture the WebGPU canvas; the page reported every update drawn.

**What it means.**
- The meter follows what S2Tok finds new, not the player's movement: standing still it can still rise a little once (stump), and showing new things it may not rise (the drive).
  What the wave honestly says is "S2Tok has stopped finding new things in what you showed it", not "you scanned the room".
- On slow walks around a scene, the kind the demo will see, it fires between 18 s and 164 s; on scenes whose memory fills fast (stump, bicycle) it fires at about 20 s whatever the player does next.
- The page and the rule agree, and the wave shows at the same moment as its update, so the wave's display time is that update's capture-to-display latency.
- Built anyway at the user's choice, with H2's refutation recorded here.

**Overturns.** Nothing earlier; H2 is added to the index of refuted claims.

**Files.** `experiments/coverage-game/run_G50_scan-game.sh`, `g50.py`, `g50_browser.mjs`; `viewer/src/ssu/scan-game.ts`, `user-client.ts`, `user.html`, `ui.css`; `bench/recon_engines.py` (the header keys), `bench/live_server.py` (the wave event); raw outputs under `outputs/coverage-game/G50/` (untracked; the first browser run in `browser-first/`).

---

## G51 - Charging every S2Tok user a full scene's update (157 ms) at admission admits 5 of 10 users who join within 2.25 s, and all 5 meet the SLO (worst p95 0.29 s, nothing dropped); the server's measured estimate, 62 ms while the scenes are empty, admits all 10 and all 10 miss it (p95 1.15 s, 717-728 keyframes dropped), the same in both repeats

**Question.**
Does charging each joining user the update cost of a full scene, instead of the server's measured estimate, stop the over-admission G46 found?
G46: the server charged every user one estimate, about 60 ms while the scenes were empty, admitted 10 users who would each cost about 157 ms once their scenes filled (G45b), and all 10 missed the SLO.
This is admission control with a reservation, as a hypervisor admits a VM on its reserved size rather than on what it uses at boot.

**Setup.**
- Lane: the report's main table; registered in plan mode on 2026-12-17 (the allocation plan's first experiment), the hypotheses fixed in the runner's header before any run.
- `bench/live_server.py --service-floor <s>`: admission charges every session max(the measured estimate, the floor); 0, the default, is the server as before.
  Only `load()` and `fits()` use it, so joins, resumes, profile changes and incoming migrations all see the same price.
- Step 0, no GPU: `probes/admission_floor_check.py` calls `Server.fits` as a join does (floor 0 admits 10, floor 0.157 admits 5, an estimate of 0.2 s above the floor admits 4): passed.
  G46's event logs replayed: the loop is busy 0.82 at 20-30 s after the first admission, 0.89 at 30-40 s and 0.96-1.0 from 40 s; the first keyframe is dropped at 61.2 s; the ten memories fill at 122-177 s.
- G46's setup (`bench/live_lib.sh`, a fresh server per run, the server's own admission at margin 0.89, 10 users joining 0.25 s apart, 180 s each), on stump as G48: it fills at about update 20, so the admitted users run at the full cost.
- Arms, one factor apart: `ewma` (no floor) and `floor` (`--service-floor 0.157`, G45b step 1's full-scene update alone); repeat 1 ran `ewma` then `floor`, repeat 2 `floor` then `ewma`.
- Runs 2026-12-17 13:29-13:45Z on this machine's RTX 6000 Ada, driver 595.112.07; `ewma` r1 at 105af96, the other three at 67c335b, all clean.
  Before the branch was pushed its commit messages were rewritten to drop a trailer, so the runs' `meta.json` name the pre-rewrite commits; each has the same tree as the commit named here (c8f2f51 is 105af96, 82ae755 is 67c335b, 891963a is 96c3e3b).
  Between the two commits `bench/live_server.py` and `bench/live_lib.sh` are unchanged; they add G52's and G53's runners and harness arms and `probes/live_client.py --last-weight`, off unless given.
- Checks, all passed: each run's `meta.json` carries its arm's server arguments; the `floor` servers logged "charged 157.0 ms, admits about 5", the `ewma` servers 62.1 and 62.8 ms (about 14); only the server on the GPU and the CPUs 3.3-4.8% busy; no run was redone.

**Pre-registered hypotheses.**
- H1 `floor`: in both repeats exactly 5 users are admitted, every admitted user's e2e p95 is at most 1 s and no keyframe is dropped; refuted if either repeat admits other than 5, an admitted user's p95 exceeds 1 s, or a keyframe is dropped.
- H2 `ewma` (the control reproduces G46 on stump): in both repeats all 10 are admitted and every one misses the SLO; refuted if either repeat admits fewer than 10 or has an admitted user meeting the SLO.

**Command.**
```
bash experiments/capacity/run_G51_s2tok-reserve.sh            # resumable; the GPU must be free
bash experiments/capacity/run_G51_s2tok-reserve.sh metrics    # outputs/capacity/G51/metrics.json, with G46's timeline
```

**Results.**

| | `ewma` r1 | `ewma` r2 | `floor` r1 | `floor` r2 |
|---|---|---|---|---|
| admitted of 10 offered | 10 | 10 | 5 | 5 |
| admitted users missing the SLO | 10 | 10 | 0 | 0 |
| results per admitted user, of 177-178 | 106-107 | 105-106 | 178-179 | 178-179 |
| worst e2e p95 | 1.151 s | 1.155 s | 0.287 s | 0.288 s |
| median user's e2e p50 | 0.637 s | 0.644 s | 0.202 s | 0.205 s |
| keyframes dropped | 717 | 728 | 0 | 0 |
| updates per second | 5.92 | 5.85 | 4.99 | 4.99 |
| update p50 / p95 | 175 / 179 ms | 177 / 180 ms | 173 / 178 ms | 173 / 178 ms |
| loop busy, whole run | 0.99 | 0.99 | 0.82 | 0.83 |
| egress | 67.0 Mbit/s | 66.8 Mbit/s | 55.6 Mbit/s | 55.5 Mbit/s |
| power | 282 W | 283 W | 256 W | 256 W |

- H1 holds in both repeats: the floor admits 5, refuses the sixth to the tenth at the door, and the 5 run as G48's 5 users at a full memory did (worst p95 281-284 ms there, 287-288 ms here).
- H2 holds in both repeats: the measured estimate admits all 10; on stump the overload comes sooner than on G46's bonsai, and each user gets only 105-107 of its 177-178 keyframes answered (G46: 138 of 178).
- The cost, by arithmetic and not run: the floor charges 157 ms on every scene, so on a scene whose memory never fills it refuses users who would fit; on counter (144 ms alone, capacity 6 in G45b step 1) it admits 5.

**What it means.**
- With S2Tok, admission has to charge what a user will cost once its scene is full, not what it costs at join: by G46's timeline the loop is already busy 0.89 at 30-40 s, half a minute before the first drop and 1.5-2 minutes before the memories fill, so re-pricing when the scenes fill comes too late.
- One constant, the full-scene update alone, is enough on this card and model: it is a reservation, the hypervisor's answer to a tenant whose use grows to a known bound.
- It adds no capacity (5, as G48); it turns "10 users all failing" into "5 users all served and 5 told at the door".
- The constant is this card's and this cap's; another GPU or `--scene-tokens` needs its own full-scene number (G52 runs the cap at 2000).

**Overturns.** Nothing refuted.
It completes G46: G19's admission rule holds for S2Tok when the price is the full-scene cost.

**Files.** `bench/live_server.py` (`--service-floor`), `bench/live_lib.sh` (`SERVER_ARGS`), `probes/admission_floor_check.py`, `experiments/capacity/run_G51_s2tok-reserve.sh`; raw outputs under `outputs/capacity/G51/` (untracked).

---

## G52 - Capping S2Tok's scene memory at 2000 tokens costs bonsai 1.31 dB of Final PSNR, over the registered 1 dB, so G52 stops at its quality step and runs no capacity: the other six scenes change by -0.29 to +0.05 dB, and a cap of 1000 loses 0.40-2.13 dB in six of seven

**Question.**
Is the cap on each S2Tok user's scene memory a capacity knob worth turning?
A smaller cap makes each update cheaper once a scene fills (G45b step 1: 96 ms at 2209 tokens against 155-157 ms at 4000), so more users would fit at one update per second, at some cost in quality; the step-0 gate measures that cost before any capacity run.
In virtualization terms the cap is the size of each tenant's slice, like a vGPU profile.

**Setup.**
- Lane: exploratory (a gate); registered in plan mode on 2026-12-17 (the allocation plan's second experiment), the gate and hypothesis fixed in the runner's header before any run.
- G43's harness and protocol, unchanged (`bench/wholescene_step0.py`, brought from `exp/g42-whole-scene-step0` at 716b245): the 7 Mip-NeRF 360 scenes, every 8th photo held out and the rest fed in order at 252x252, Final PSNR at the held-out cameras with one fitted scale, scored with gsplat in the ReCoSplat image.
- Arms: S2Tok in bf16 with `max_scene_tokens` 2000 (`S-bf16-2k`) and 1000 (`S-bf16-1k`), one run per scene and cap (the outputs are deterministic).
  The control is G43's `S-bf16` per scene (cap 4000), not rerun.
- Bug check, passed: `S-bf16` on stump, rerun first, scores 18.1716 dB, identical to G43's to every printed digit.
- Runs 2026-12-17 14:00-14:15Z on this machine's RTX 6000 Ada, driver 595.112.07, commit 96c3e3b (clean; `meta.json` says 891963a, the same tree before a commit-message rewrite, as in G51), images `s2tok:96e8f58` and `recosplat:2aed81e`; every run uncontaminated (no other process on the GPU, 1-minute load 0.4-1.7), none redone.
- Gate: if the cap 2000 loses more than 1 dB on any scene against G43's `S-bf16`, G52 stops after step 0 and reports the quality cost only.
  Had it passed: G48's capacity protocol at `--scene-tokens 2000`, H1 capacity >= 7 (prediction 8 +- 1).

**Command.**
```
bash experiments/capacity/run_G52_s2tok-token-cap.sh step0     # quality, resumable; the GPU must be free
bash experiments/capacity/run_G52_s2tok-token-cap.sh metrics   # outputs/capacity/G52/metrics.json
```

**Results.**
Final PSNR (dB) per scene; in brackets, the most tokens the scene reached at the cap 4000 (G43).

| scene | 4000 (G43) | 2000 | change | 1000 | change |
|---|---|---|---|---|---|
| bicycle (4000) | 16.83 | 16.53 | -0.29 | 14.69 | -2.13 |
| bonsai (3205) | 16.42 | 15.11 | **-1.31** | 14.38 | -2.04 |
| counter (2581) | 16.26 | 16.04 | -0.22 | 15.02 | -1.24 |
| garden (1856) | 16.71 | 16.71 | 0.00 | 16.30 | -0.40 |
| kitchen (1922) | 17.03 | 17.03 | 0.00 | 16.28 | -0.75 |
| room (2988) | 16.54 | 16.34 | -0.20 | 15.23 | -1.31 |
| stump (4000) | 18.17 | 18.22 | +0.05 | 18.22 | +0.05 |
| median change | | | -0.20 | | -1.24 |

- The gate fails on one scene: bonsai loses 1.31 dB at 2000, so, as registered, no capacity run; H1 is not tested.
- Garden and kitchen never reach 2000 tokens in this protocol, so the cap 2000 changes nothing there; it binds in the other five, where bicycle, counter and room lose 0.20-0.29 dB, stump gains 0.05 dB and bonsai loses 1.31.
- Stump, the scene that fills first, scores 0.05 dB higher at both smaller caps.
- The accumulation A (late views, final scene minus the first update's) stays 2.9-5.6 dB at 2000 and 2.3-5.1 dB at 1000.

**What it means.**
- The cap is a real knob but not a free one: halving the memory costs about 0.2-0.3 dB on most scenes and more than a decibel on one whose memory grows late (bonsai), so a uniform cap of 2000 is not safe as the server default.
- The capacity half (7-9 users predicted at 2000) remains untested; the live server feeds 448x252 frames (576 patches, against 324 here), which fill the memory sooner, so the quality cost in the live setting may be larger than this table's.
- A per-scene or per-user cap would need a quality signal the server does not have; G25's allocator chose per-user settings against known quality floors, which S2Tok lacks.

**Overturns.** Nothing refuted; H1 was not reached.

**Files.** `bench/wholescene_step0.py` (arms `S-bf16-2k`, `S-bf16-1k`), `experiments/capacity/run_G52_s2tok-token-cap.sh`; raw outputs under `outputs/capacity/G52/step0/` (untracked).

---

## G53 - With one S2Tok user over capacity, giving that user weight 0.25 under stride scheduling keeps the other five within the SLO (worst p95 0.46 s, nothing dropped) while it drops 32-33% of its keyframes; served in turn, all six miss the SLO (p95 1.14 s), the same in both repeats

**Question.**
When one user too many is served anyway, can weighted sharing of the GPU put the whole shortfall on that user and keep the other five within the SLO?
G48: at 6 users on stump the loop is saturated and, served in turn, all six miss the SLO.
The mechanism is G32's stride scheduling (`--policy wfq`), the idea of cgroup's `cpu.weight` and a hypervisor's CPU shares.

**Setup.**
- Lane: exploratory; registered in plan mode on 2026-12-17 (the allocation plan's third experiment), the hypothesis fixed in the runner's header before any run.
  The plan replaced the survey's deadline-aware dropping (Janus's LST-IMH): at one keyframe per second with a 1 s SLO its drop rule is latest-wins, already in the server, and the survey notes gave no checkable source for it.
- Step 0, no GPU (`probes/overload_weights_sim.py`: the server's loop with `capacity.Stride`, a fixed 176 ms update, latest-wins, phases evenly spread): round-robin gives the 6 users p95 1.125 s and 5.0% dropped each, as G48 measured (1.13 s); with the sixth user at weight 0.5 or 0.25 the first five drop nothing at p95 0.381 s and the sixth drops 31.1%; gate passed.
- G48's setup at N = 6 (`bench/live_lib.sh`: a fresh server per run, admission off with margin 100, 6 users 0.25 s apart on stump, 180 s each).
  `probes/live_client.py --last-weight 0.25` makes the last user join with `/user?weight=0.25` in both arms; the server counts it only under `--policy wfq --allow-weight`.
- Arms: `rr` (`--policy rr`, G48's setting) and `wfq` (`--policy wfq --allow-weight`); repeat 1 ran `rr` then `wfq`, repeat 2 `wfq` then `rr`.
- Runs 2026-12-17 13:45-14:00Z on this machine's RTX 6000 Ada, driver 595.112.07; `rr` r1 at 67c335b, the other three at 96c3e3b (it adds only G51's LOG entry), all clean; `meta.json` names them by their pre-rewrite hashes, as G51 explains.
- Checks, all passed: each server log names its arm's policy; in the `wfq` runs the admitted events give rank 5 weight 0.25 and the others 1; only the server on the GPU and the CPUs 3.8-3.9% busy; no run was redone.

**Pre-registered hypothesis.**
H1 `wfq`: in both repeats the five users at weight 1 each have e2e p95 <= 1 s and no keyframe dropped; refuted if, in either repeat, one of them has p95 > 1 s or a dropped keyframe.
Predictions, reported: the sixth user drops at least 30% of its keyframes; under `rr` all six miss the SLO.

**Command.**
```
bash experiments/isolation/run_G53_s2tok-weights.sh            # step 0 on the CPU, then the GPU runs; resumable
bash experiments/isolation/run_G53_s2tok-weights.sh metrics    # outputs/isolation/G53/metrics.json
```

**Results.**

| | `rr` r1 | `rr` r2 | `wfq` r1 | `wfq` r2 |
|---|---|---|---|---|
| users missing the SLO, of 6 | 6 | 6 | 1 (the light one) | 1 (the light one) |
| the five at weight 1: worst e2e p95 | 1.140 s | 1.135 s | 0.465 s | 0.459 s |
| the five at weight 1: keyframes dropped | 47 | 50 | 0 | 0 |
| the light user: e2e p95, dropped | 1.140 s, 9 | 1.121 s, 10 | 0.804 s, 59 of 180 (33%) | 0.800 s, 58 of 180 (32%) |
| median user's e2e p50 | 0.609 s | 0.602 s | 0.303 s | 0.301 s |
| updates per second | 5.66 | 5.64 | 5.66 | 5.66 |
| update p50 / p95 | 177 / 180 ms | 178 / 180 ms | 177 / 180 ms | 177 / 180 ms |
| loop busy | 0.97 | 0.97 | 0.97 | 0.97 |
| power | 280 W | 279 W | 279 W | 280 W |

Under `rr` the light user is rank 5 with weight 1, like the others.

- H1 holds in both repeats: the five at weight 1 have every keyframe answered at worst p95 0.459-0.465 s.
- Both predictions hold: the light user drops 32-33% (step 0: 31.1%), and under `rr` all six miss the SLO at p95 1.14 s, as G48's six (1.13 s).
- The loop does the same work in both arms (5.66 updates/s, 0.97 busy): the weights only choose whose keyframes are dropped.
- The light user's answered keyframes still arrive in 0.80 s at p95; it misses the SLO by the third of its keyframes that are never answered.

**What it means.**
- Proportional sharing turns an overload that fails everyone into one that fails only the user who was told it is second class, with no change to the work the GPU does.
- With S2Tok the price of being the light user is not only latency: each dropped keyframe is a view that never enters its scene (G46), so a third of its walk is missing from what it sees.
- The CPU simulation predicted the five's worst p95 (0.381 against 0.459-0.465 s), round-robin's (1.125 against 1.135-1.140 s) and the light user's drop share (31.1% against 32-33%), but not the light user's p95 (0.335 against 0.800-0.804 s); it leaves out the network, the page and the capture protocol, and which of them makes the gap was not separated.
- It is not G35's pending StreamSplat re-run of G32; it shows the same weights on S2Tok, with ties between equal passes broken by release (the rule since 03599ca).

**Overturns.** Nothing refuted.

**Files.** `probes/overload_weights_sim.py`, `probes/live_client.py` (`--last-weight`), `experiments/isolation/run_G53_s2tok-weights.sh`; raw outputs under `outputs/isolation/G53/` (untracked).

---

## G54 - Step 0: an S2Tok update on the live server's path costs 58.5, 68.7, 98.9 and 167.2 ms back to back with the memory capped at 576, 1000, 2000 and 4000 tokens, so a partial update of k = 1000 tokens would cost about 70 ms (P = 11 users) and the fixed cost is 37.5 ms; the registered calibration failed (167.2 ms against 150-165), because back-to-back updates hold the card at its power cap, and the timing line stopped as registered

**Question.**
Where does one S2Tok update's time go on the live server's path, and what would an update cost if only k = 1000 of the 4000 scene tokens went through the network (G55's partial update)?
The answer sets G56's capacity prediction before any partial-update code exists, and says whether the CPU-GPU copies matter.

**Setup.**
- Lane: exploratory; registered in plan mode on 2026-12-20 (Taipei; the Tuesday plan's first experiment), the derivation, calibration and predictions fixed in the runner's header before the run.
- `bench/s2tok_time_split.py step0` in the `s2tok-live:96e8f58` image: `S2TokEngine` as the server builds it (448x252, tf32 matmuls, bf16 model, then the q8 encode), stump's photos through the client's 512x288 JPEG at quality 90 and the server's decode, the clip bounced.
- For each memory cap (576, 1000, 2000, 4000 tokens) the memory was filled, then 20 updates were timed as `gpu_loop` times them (service = `engine.update` plus encode), 20 with the parts split by synchronizes (frame upload, `model.step`, `static_scene`, encode), and 20 with the model's admission and token-position steps timed alone; medians.
- Registered derivation: t = service(1000) + [static + encode + admission + positions](4000) - [the same](1000), because a partial update runs the network on 1000 tokens but still post-processes, encodes, admits against and re-centres the whole 4000-token scene; P = floor(0.89 / (1.12 t)), the admission budget over G48's 12% slowdown under load.
- Calibration (a bug check): service at the cap 4000 between 150 and 165 ms (G48 measured 155-159 ms at the cap).
- Predictions, reported: t 70-85 ms, P 9-11, the intercept of service against the cap 51-62 ms (Fable's estimate from G45b's fit).
- Run 2026-12-19 17:08Z on this machine's RTX 6000 Ada, driver 595.112.07, commit 64325dd, no other process on the GPU, 1-minute load 0.2; `meta.json` says dirty because an untracked file of the next experiment (`bench/s2tok_partial.py`) appeared in the worktree during the run, which the run does not import.

**Command.**
```
bash experiments/partial-update/run_G54_s2tok-time-split.sh step0     # the GPU must be free
bash experiments/partial-update/run_G54_s2tok-time-split.sh metrics   # outputs/partial-update/G54/metrics.json
```

**Results.**
Medians of 20 updates each, back to back (ms):

| cap (tokens) | service | `model.step` | upload | `static_scene` | encode | admission | positions | bytes |
|---|---|---|---|---|---|---|---|---|
| 576 | 58.5 | 56.4 | 0.1 | 0.7 | 1.1 | 1.2 | 1.6 | 0.41 MB |
| 1000 | 68.7 | 66.6 | 0.1 | 0.6 | 1.1 | 1.3 | 1.6 | 0.64 MB |
| 2000 | 98.9 | 96.8 | 0.1 | 0.7 | 1.3 | 1.4 | 1.6 | 1.05 MB |
| 4000 | **167.2** | 164.6 | 0.1 | 0.9 | 1.8 | 1.4 | 1.6 | 1.72 MB |

- t(k = 1000) = 68.7 + 5.7 - 4.6 = **69.8 ms**, so **P = 11**; just under the predicted 70-85 ms, P inside 9-11.
- The line of service against the cap has intercept **37.5 ms** and slope 32.1 us per token, below the predicted 51-62 ms: the frame's own pass is cheaper than Fable's estimate.
- What does not shrink with k (post-processing, encode, admission and positions over the whole scene) is 5.7 ms at 4000 tokens; the frame's upload from pageable memory is 0.1 ms.
- **Calibration failed**: 167.2 ms at the cap 4000, outside 150-165 ms; as registered, the Ada's timing work (G54's profile, G56, G58) stopped until the plan is revised.
- Diagnostic after the failure, not registered (`outputs/partial-update/G54/diagnostics/duty1hz`, commit 3ba478f): back to back the board drew 281 W of its 300 W cap with the SM clock near 1,690 MHz; with the service-pass updates one second apart, as G48's users send them, the cap 4000 took **158.4 ms** (inside G48's 155-159) and the cap 1000 68.2 ms.
  G48 itself measured 169-176 ms per update once its loop was saturated at 278-280 W.
  So the card had not drifted; the registered window compared a back-to-back measurement with G48's one-per-second one.

**What it means.**
- If quality allows (G55), updating 1000 tokens instead of 4000 cuts an update from about 160 to about 70 ms; at one keyframe per second that is 11 users against 5 (G56 measures it).
- The network itself is the cost: at the cap 4000, 164.6 of 167.2 ms is `model.step`, and every copy between the CPU and the GPU together is under 3 ms; the pinned-frame fix of G22 has little to win here.
- The fixed cost of 37.5 ms bounds any scheme that updates fewer tokens: even with none, about floor(0.89 / (1.12 x 0.0375)) = 21 users (an estimate).
- The calibration window was mis-specified, not the card: a revised window (one update per second) needs plan mode before the timing line resumes.

**Overturns.** The prediction that the fixed cost is 51-62 ms (G54's reported prediction, from Fable's fit) is refuted (37.5 ms).

**Files.** `bench/s2tok_time_split.py`, `experiments/partial-update/run_G54_s2tok-time-split.sh`; raw outputs under `outputs/partial-update/G54/` (untracked).

---

## G55 - Updating 1000 of S2Tok's scene tokens per step instead of all of them costs a median 0.30 dB of Final PSNR when the admission head's attention picks them (worst -0.98 dB, so the gate passes by 0.004 and 0.02 dB), but 1000 picked at random lose nothing at the median (+0.08 dB; worst -0.68) and beat attention by 0.38 dB, so H2 is refuted and the registered rule gives G56 the random selector; the newest 1000 lose 2.07 dB

**Question.**
Once S2Tok's scene memory is full, every keyframe rewrites and re-decodes all 4000 scene tokens (G54: 164.6 of 167.2 ms is `model.step`).
If only k tokens go through the network each step and the rest keep their tokens and Gaussians (the partial update), how much held-out quality is lost?
And does choosing the k by the admission head's attention beat choosing the newest k or k at random?
This is the gate for G56 (capacity with the partial update) and the test of whether "the model's own attention picks what to update" is worth a slide.

**Setup.**
- Lane: exploratory (a gate); registered in plan mode on 2026-12-20 (Taipei; the Tuesday plan's second experiment), the arms, statistic, hypotheses and selector rule fixed in the runner's header before any run.
- The partial update (`bench/s2tok_partial.py`, `PartialStep`): the k active tokens go through `_encode` and `_decode`; the frozen tokens keep their tokens, colours and 32 Gaussians each; the admission head always sees all M tokens (the active ones as updated this step), so a frozen token can still earn weight; the tokens admitted at a step are always active at the next.
- Selectors: `attn`, the previous step's admission attention summed over the frame's patches, top k; `recent`, the newest k tokens; `random`, k at random (seeds 0 and 1, the chance control).
- G43's and G52's harness unchanged (`bench/wholescene_step0.py`): the 7 Mip-NeRF 360 scenes at 252x252, every 8th photo held out and the rest fed in order, Final PSNR at the held-out cameras with one fitted scale, scored with gsplat in the ReCoSplat image; S2Tok in bf16, memory cap 4000, one run per scene and arm (deterministic on this card).
- Arms, 7 scenes each: `P-1000-attn`, `P-1000-recent`, `P-1000-random-s0`, `P-1000-random-s1`; `P-500-attn` and `P-500-recent` (reported only); `S-bf16-freeze` (once the memory is full the frame is not run: the server's `--park`, G58).
- Control: G43's `S-bf16` per scene, not rerun. Statistic: each scene's difference against it (delta), its median and its worst; selectors compared by the per-scene paired difference, random as the mean of its two seeds.
- H1 (the gate): `P-1000-attn`'s median delta >= -0.3 dB and its worst >= -1.0 dB; prediction, median in [-0.3, +0.3].
- H2: attn beats recent and beats random, each by a paired median of at least +0.1 dB with attn ahead in at least 5 of 7 scenes.
- G56's selector: of the k = 1000 selectors that pass H1's two thresholds, the one with the highest median delta, attn if it is within 0.05 dB of the best; none passes, G56 does not run.
- Bug checks, all passed:
  - in one process before any run (`check-partial`, stump): with k >= M the partial update equals `model.step` bit for bit at all 40 steps; with k < M and each selector, over 38 steps, the frozen rows keep their tokens, colours and Gaussians, the active rows change, at most k rows are active, the score covers every token, the memory stays within its cap;
  - `S-bf16` on stump, rerun first: 18.1716 dB, identical to G43's;
  - `S-bf16-freeze` writes G43's `scene.ply` byte for byte on the 5 scenes that never fill the memory.
- Runs 2026-12-19 17:13-22:37Z on this machine's RTX 6000 Ada, driver 595.112.07, commit 56f2505 (clean in all 50 runs), images `s2tok:96e8f58` and `recosplat:2aed81e`; none contaminated or redone.
  Another project's CPU load (1-minute load 10-16) stopped the runner three times for an hour each, as its rule says (a run starts only after 10 minutes below 8); the runs themselves started at loads of 0.1-8.6.

**Command.**
```
bash experiments/partial-update/run_G55_s2tok-partial-quality.sh            # resumable; the GPU must be free
bash experiments/partial-update/run_G55_s2tok-partial-quality.sh metrics    # outputs/partial-update/G55/summary.json
```

**Results.**
Final PSNR delta (dB) against G43's `S-bf16` per scene; random is the mean of its two seeds (each seed in brackets).

| scene (G43 dB) | attn 1000 | recent 1000 | random 1000 | attn 500 | recent 500 | freeze |
|---|---|---|---|---|---|---|
| bicycle (16.83) | -0.45 | -1.53 | -0.50 (-0.59, -0.40) | -0.99 | -1.74 | -0.53 |
| bonsai (16.42) | -0.15 | -3.31 | -0.68 (-0.75, -0.61) | -1.07 | -3.53 | 0.00 |
| counter (16.26) | **-0.98** | -2.13 | +0.17 (+0.27, +0.07) | -2.31 | -2.78 | 0.00 |
| garden (16.71) | -0.30 | -1.00 | +0.08 (+0.06, +0.10) | -1.21 | -1.83 | 0.00 |
| kitchen (17.03) | +0.06 | -2.07 | -0.07 (+0.03, -0.18) | -0.49 | -2.69 | 0.00 |
| room (16.54) | -0.49 | -2.17 | +0.26 (+0.35, +0.18) | -2.02 | -4.10 | 0.00 |
| stump (18.17) | -0.19 | +0.17 | +0.25 (+0.22, +0.28) | +0.23 | -0.50 | -0.33 |
| median | **-0.30** | -2.07 | **+0.08** | -1.07 | -2.69 | 0.00 |
| worst | -0.98 | -3.31 | -0.68 | -2.31 | -4.10 | -0.53 |

- **H1 holds, on its boundary**: attn's median is -0.2965 dB against -0.3 and its worst -0.985 against -1.0; one scene's run, n = 7, cannot tell this from a failure.
  The prediction (median in [-0.3, +0.3]) holds by the same margin.
- **H2 is refuted**: attn beats recent by a paired median of +1.15 dB (ahead in 6 of 7) but trails random by 0.38 dB (ahead in 3 of 7; counter -1.16, room -0.75, stump -0.44).
- Random passes H1's thresholds with the highest median (+0.08 dB, worst -0.68 on bonsai), so **the registered rule gives G56 the random selector**; recent fails them.
- The two seeds agree within 0.2 dB on every scene.
- Every token went through the network at least once in every arm and scene (`ever_active` equals the token count), so no selector froze a token for good.
- The partial update changes how many tokens the memory admits, which nothing here controls for. Most tokens reached (G43 `S-bf16` in brackets):
  - random: bonsai 4000 (3205), counter 3879-3932 (2581), garden 2217-2249 (1856), kitchen 2294-2323 (1922), room 3715-3902 (2988), 16-52% more;
  - attn: bonsai 3454, counter 2848, garden 1772, kitchen 1981, room 2494, -17 to +10%;
  - recent: bonsai and garden reach 4000.
  Random's scenes carry more Gaussians, and that alone could explain part of its lead; untested.
- Freeze, once the memory is full: bicycle -0.53 dB and stump -0.33 dB, the two scenes that fill (G58's quality cost); the other five are unchanged byte for byte.
- k = 500 loses a median 1.07 dB (attn) and 2.69 dB (recent).
- Time per step on stump at the cap, offline at 252x252 (reported, not used to choose): `S-bf16` 152.7 ms, k = 1000 57.2-57.8 ms (all three selectors), k = 500 47.6 ms.

**What it means.**
- Updating a quarter of the scene tokens per keyframe, chosen at random, matches updating them all at the median of these 7 scenes (+0.08 dB), though bonsai loses 0.68 dB and bicycle 0.50, at about 38% of the step's time offline; this is what G56 would put on the live server.
- On these scenes the admission head's attention is a worse guide to which tokens to update than chance: updating the tokens the frame attends to loses to updates spread at random over the memory, so the slides do not say the attention selection helps.
- Why random wins is not settled: it admits 16-52% more tokens, so a selector that spreads updates evenly (round robin over the memory) and a random arm with the token count held fixed are the next tests, not run.
- Newest-first is ruled out: the old tokens are never refreshed and the scene decays (-2.07 dB).
- G56 and G57 cannot follow the rule as written yet: the live server's `--select` and G57's arm list were written for attn and recent only, so `random` there needs plan mode; and the Ada timing line is stopped since G54's calibration.

**Overturns.** The plan's premise that the admission head's attention picks the tokens worth updating (G55 H2) is refuted: random beats it by a paired median of 0.38 dB.

**Files.** `bench/s2tok_partial.py`, `bench/wholescene_step0.py` (arms and `check-partial`), `experiments/partial-update/run_G55_s2tok-partial-quality.sh`; raw outputs under `outputs/partial-update/G55/` (untracked).

---

## G59 - With a full memory, 150.5 of an S2Tok update's 157.0 ms is GPU work: the 14 global blocks take 54.5 ms, the 13 scene-local blocks 45.0 and the decoder 22.2, attention 21.5 ms in all (below the predicted 30-64) and copies plus idle 6.6 ms, so neither an attention arm nor a pinned-memory experiment follows; the revised calibration passed (157.0 ms at one update per second)

**Question.**
Where does one S2Tok update's GPU time go, part by part, on the live server's path, and how much of it is attention, copies between the CPU and the GPU, and the GPU waiting?
The answer says whether optimizing attention (the user's question) or the data movement (G22's pinned frames) could win users, and it carries the timing line's revised calibration.

**Setup.**
- Lane: exploratory; the profile registered in the plan of 2026-12-20 01:30 (Taipei) as part of G54, moved to its own entry in the plan revised at 09:30 because G54's entry was written; the calibration revised there to one update per second.
- `bench/s2tok_time_split.py profile` in the `s2tok-live:96e8f58` image (`S2TokEngine` as the server builds it: 448x252, tf32 matmuls, bf16 model, then the q8 encode), stump's photos through the client's JPEG and the server's decode, memory caps 576 and 4000, updates one second apart.
- At each cap: fill the memory, 20 updates timed without the profiler, then 20 under `torch.profiler`; every GPU kernel and copy attributed to the innermost `record_function` around the part that launched it (forward hooks on the blocks, the Gaussian head and the admission head's attention modules; wrappers on `_admit`, `_decode`, `_color_features`, `_next_positions`, `model.step`, `static_scene`); medians over the 20 updates.
- "Attention", fixed before the run: kernels whose names hold flash, fmha, sdpa or softmax, plus everything the admission head's two MultiheadAttention modules launch.
- Idle: the unprofiled update's median less the profiled updates' median GPU busy time (the union of their GPU intervals).
  This definition was set before the registered run, after a 3-update smoke of the instrument at cap 576 showed the profiler adding about 40 ms of CPU time per update; the profiled wall time less GPU busy (reported below) measures mostly the profiler.
- Calibration (bug check, exit 3): the unprofiled update at cap 4000 within 150-165 ms.
- Null: the FLOP split counted from the code at 4000 tokens (fixed 11%, linear in the tokens 62%, attention 27%); this is the first measurement.
- Predictions, reported: at cap 4000 attention 30-64 ms; copies and idle 5-15 ms; the frame upload at most 3 ms.
- Decisions, fixed before the run: attention >= 60 ms sends an attention arm to plan mode; copies and idle >= 15 ms send a pinned-memory and overlap experiment to plan mode.
- Run 2026-12-20 01:36-01:39Z on this machine's RTX 6000 Ada, driver 595.112.07, commit 9a9a24f (clean), uncontaminated, 1-minute load 0.3.

**Command.**
```
bash experiments/partial-update/run_G59_s2tok-time-profile.sh            # the GPU must be free
bash experiments/partial-update/run_G59_s2tok-time-profile.sh metrics    # outputs/partial-update/G59/metrics.json
```

**Results.**
Medians of 20 profiled updates (ms of GPU time by part), with the unprofiled update for comparison:

| part | cap 576 | cap 4000 |
|---|---|---|
| unprofiled update (calibration at 4000) | 64.2 | **157.0** |
| GPU busy | 52.4 | 150.5 |
| idle (unprofiled less GPU busy) | 11.8 | 6.5 |
| global blocks (14, frame + scale + scene) | 14.3 | 54.5 |
| scene-local blocks (13, scene only) | 9.4 | 45.0 |
| decoder (3 layers over scene + admitted) | 4.3 | 22.2 |
| frame-local blocks (13, frame only) | 8.8 | 9.5 |
| `model.step` rest (patch embed, gathers, concatenations) | 7.4 | 8.5 |
| frame blocks 0-12 | 6.9 | 6.8 |
| Gaussian head | 0.2 | 1.2 |
| admission, positions, colour, `static_scene`, encode | 0.8 | 1.9 |
| copies (host to device, device to host) | 0.0 | 0.1 |
| **attention** (across the parts above) | 1.6 | **21.5** |

- The calibration passed: 157.0 ms at cap 4000 one second apart, inside 150-165 and G48's 155-159; the Ada timing line resumed (G56, G58).
- Attention is 21.5 ms at cap 4000 (21.3-21.7 over the 20 updates), 14% of the GPU time against 27% of the FLOPs: below the predicted 30-64 ms, and under the 60 ms that would have sent an attention arm to plan mode.
- Copies and idle are 6.6 ms, inside the predicted 5-15 and under 15: no pinned-memory experiment; the frame's upload rounds to 0.0 ms.
- What grows with the memory: global blocks +40 ms, scene-local blocks +36, decoder +18 from 576 to 4000 tokens; what the frame alone costs (frame blocks 0-12, frame-local blocks, `model.step` rest) is about 24-25 ms at both caps.
- The profiled updates took 107.8 and 163.7 ms of wall time against 64.2 and 157.0 unprofiled; the profiler's overhead is CPU time that the GPU hides when it is busy (cap 4000) and shows when it is not (cap 576).

**What it means.**
- An S2Tok update at a full memory is GPU-bound: 96% of it is kernels, and the non-attention work over the tokens (MLPs and projections in the global and scene-local blocks, the decoder) is about two thirds of it, so only sending fewer tokens through the network (G55's partial update) cuts much; a faster attention could save at most 21.5 ms of 157.
- The CPU-GPU data path is not where the time is on this card: under 7 ms of copies and gaps together.
- At cap 576 the GPU idles 11.8 ms per update; whether a partial update (about 1000 tokens through the network) leaves similar gaps is for G56's live numbers, not this run.

**Overturns.** The prediction that attention takes 30-64 ms of a full-memory update (G59, from the plan) is refuted: 21.5 ms.

**Files.** `bench/s2tok_time_split.py` (`profile`, `annotate`, `attribute`), `experiments/partial-update/run_G59_s2tok-time-profile.sh`; raw outputs, including both traces, under `outputs/partial-update/G59/` (untracked).

---

## G56 - With the partial update (1000 random scene tokens per keyframe), one RTX 6000 Ada serves at least 13 S2Tok users with full memories at one keyframe per second against G48's 5: every point of the grid passed in both repeats, 13 being its top edge (worst p95 0.32 s, nothing dropped, the loop 95% busy); an update takes 71.3 ms against 158.0, and egress reaches 179 Mbit/s

**Question.**
How many S2Tok users does one RTX 6000 Ada serve at one keyframe per second when each update runs only k = 1000 of the 4000 scene tokens through the network (G55's partial update, with G55's selector, random)?
This is the main-table number of the Tuesday plan: what the algorithm-level change buys in users.

**Setup.**
- Lane: main table; registered in plan mode on 2026-12-20 01:30 (Taipei), revised at 09:30: the random selector (G55's registered choice) with each scene's own seed carried in the user's state, and the run gated on G59's calibration.
- G48's protocol unchanged (`bench/live_lib.sh`): a fresh server per run, admission off with margin 100, N users 0.25 s apart walking stump's photos to the end and back, 180 s, G34's SLO (worst user's p95 at most 1 s, nothing missing) and contamination rule; the server with `--active-tokens 1000 --select random`.
- Step 0: calibration, one user, partial update off: the median update at the cap within 155-159 ms (G48), else exit 3; then one user with the partial update: t = the median of the last 30 updates at the cap, P = floor(0.89 / (1.12 t)).
- Grid: N = P-2 .. P+2, two repeats each, upwards, stopping after two N in a row where neither repeat passes; capacity = the largest N where both repeats pass.
- H1: capacity >= 9; refuted below 9. H2: capacity within 1 of P; refuted otherwise. Null: G48's 5 users with every token updated (same scene, protocol, card), and the same-day calibration.
- Bug checks, passed: check-partial on stump first (every selector; a `PartialStep` rebuilt every update from the last one's `dump()` picks the same rows and writes the same memory as one kept, 40 steps each); no update had more than 1000 active or 4000 tokens; no traceback.
- Reported, not criteria: egress, GPU memory, loop busy, the share of updates at a full memory (94-95% in every run, so the scope is "all full"), and two runs of G51's admission check with `--service-floor` t and 10 users offered.
- Runs 2026-12-20 01:40-02:33Z on this machine's RTX 6000 Ada, driver 595.112.07, commit 9a9a24f (clean in all 14 runs), image `s2tok-live:96e8f58`; every run clean by G34's rule (one GPU process, CPU 0.8-4.2% busy), none redone.

**Command.**
```
bash experiments/partial-update/run_G56_s2tok-partial-capacity.sh step0      # after G55 and G59; the GPU must be free
bash experiments/partial-update/run_G56_s2tok-partial-capacity.sh capacity
bash experiments/partial-update/run_G56_s2tok-partial-capacity.sh metrics    # outputs/partial-update/G56/metrics.json
```

**Results.**
- Calibration: **158.0 ms** per update at the cap with the partial update off, inside 155-159.
- Step 0: t = **71.3 ms** (G54 predicted 69.8), 71.2 ms over the walk's second half with 1000 tokens active; P = 11.

| N | worst p95 (s), r1 / r2 | median e2e p50 (s) | updates/s | service p50 (ms) | loop busy | egress (Mbit/s) | GPU memory (MiB) |
|---|---|---|---|---|---|---|---|
| 9 | 0.11 / 0.11 | 0.09 | 8.95 | 70.6-70.9 | 0.63-0.64 | 124 | 12,035 |
| 10 | 0.14 / 0.14 | 0.09 | 9.90 | 71.3-72.3 | 0.71-0.72 | 137 | 12,123-12,197 |
| 11 | 0.16 / 0.22 | 0.11 | 10.9 | 73.6-73.7 | 0.79 | 151 | 12,043-12,129 |
| 12 | 0.32 / 0.31 | 0.11 | 11.9 | 74.0 | 0.87 | 165 | 12,307 |
| 13 | 0.32 / 0.32 | 0.12-0.13 | 12.8 | 74.3-74.4 | 0.95 | 179 | 12,155 |

- Every run passed the SLO with nothing dropped or missing, so **capacity = 13, the top edge of the registered grid**: a lower bound, not a measured limit.
  At 13 the loop is 95% busy; 14 users at the measured 74.4 ms would need 104% of it (an estimate; 14 was not run).
- **H1 holds** (at least 13 against 9). **H2 is refuted**: the capacity is at least 2 above P = 11; the 12% slowdown under load that P assumes (G48) was 4% here (71.3 to 74.4 ms).
- Against the null: 13 users against G48's 5 on the same card, scene and protocol, 2.6x.
- GPU memory stays about 12 GB for all users together (one model in one process); each update is about 1.75 MB, so egress grows 13.8 Mbit/s per user.
- Admission check (reported): with `--service-floor 0.0713` the server admitted all 10 users offered, and all 10 met the SLO (worst p95 0.14 s) in both runs.

**What it means.**
- Sending a random quarter of the scene tokens through the network per keyframe takes S2Tok from 5 to at least 13 users per GPU at one keyframe per second with full scenes, at a median quality change of +0.08 dB on G55's seven scenes (worst -0.68).
- The service time hardly grows with load (71 to 74 ms), unlike the full update's 12% (G48), so the admission price t is close to what the GPU delivers; a floor of 0.0713 s admits floor(0.89 / 0.0713) = 12 users.
- The next limit is likely the network: 13 users take 179 Mbit/s, all of it the whole scene resent every second, which is what delta streaming would cut.

**Overturns.** G56's H2, that the capacity lies within 1 of the step-0 prediction P = 11, is refuted (at least 13). G48's 5 users stands for the full update; the README's "keep a demo at 5 phones" holds only without the partial update.

**Files.** `bench/s2tok_partial.py`, `bench/recon_engines.py` (seed per scene), `bench/live_server.py` (`--active-tokens`, `--select random`, `--seed`), `experiments/partial-update/run_G56_s2tok-partial-capacity.sh`; raw outputs under `outputs/partial-update/G56/` (untracked).

---

## G58 - Parking S2Tok users whose memory is full (--park) frees the GPU once a crowd has scanned: with 10 or 20 users all memories fill within 21 and 53 s, after which the model runs 0% of the time and parked users get their scene back in 0.02 s (p95), while without park the GPU stays 100% busy and every user misses the SLO; the scans themselves still overload it (0 s at 10 users, 20 s at 20)

**Question.**
Once a user's S2Tok memory is full, no patch can enter it, so updating it again changes little (G55's freeze arm: -0.53 dB on bicycle, -0.33 on stump, nothing on the other five).
If the server sends such a user its last scene again instead of running the model (`--park`), does the GPU go idle once a crowd has filled its memories, as idle VMs hand their CPU back?

**Setup.**
- Lane: exploratory; registered in plan mode on 2026-12-20 01:30 (Taipei), revised at 09:30 to run after G59's and G56's calibrations passed.
- G48's protocol (`bench/live_lib.sh`): a fresh server per run, N users 0.25 s apart walking stump's photos to the end and back, 180 s, admission off with margin 100 (an overcommit on purpose), the full update (no partial update), N = 10 and 20, two repeats, the arms interleaved.
- Arms: control (today's server) and park (`--park`: a parked update rewrites the last result's header and runs no model step; its update event says parked).
- H1, fixed before any run: in every park run each user's memory is full within 120 s of its first update, and in the last 60 s the model's busy share (the service time of the updates that ran the model, over 60 s) is below 0.05; refuted if a user is not full by the end of a run or the busy share is 0.2 or more.
- Bug checks, passed: `probes/park_check.py` on the CPU (`Server.parked()` parks only a full memory with a result to resend, only under `--park`; the header rewrite keeps the payload); no parked update in a control run; no traceback.
- Runs 2026-12-20 02:34-03:05Z on this machine's RTX 6000 Ada, driver 595.112.07, commit 9a9a24f (clean in all 8 runs), image `s2tok-live:96e8f58`; every run clean by G34's rule (one GPU process, CPU 1.5-4.6% busy).

**Command.**
```
bash experiments/capacity/run_G58_s2tok-park.sh            # after G59 and G56; the GPU must be free
bash experiments/capacity/run_G58_s2tok-park.sh metrics    # outputs/capacity/G58/metrics.json
```

**Results.**

| arm | N | all full by (s) | model busy, last 60 s | overloaded (s) | queue drops | p95, last 60 s (s) | worst p95 (s) | SLO | egress (Mbit/s) |
|---|---|---|---|---|---|---|---|---|---|
| control | 10 | 25.1 / 23.1 | 1.00 / 0.99 | 170 / 170 | 729 / 719 | 1.15 / 1.14 | 1.15 / 1.16 | fail / fail | 68 / 67 |
| park | 10 | 21.1 / 20.1 | 0.00 / 0.00 | 0 / 0 | 13 / 10 | 0.023 / 0.025 | 0.39 / 0.22 | fail (3 short) / pass | 145 / 148 |
| control | 20 | 68.7 / 77.6 | 1.00 / 1.00 | 170 / 170 | 2442 / 2434 | 1.14 / 1.15 | 1.17 / 1.16 | fail / fail | 69 / 70 |
| park | 20 | 51.0 / 53.1 | 0.00 / 0.00 | 20 / 20 | 323 / 315 | 0.024 / 0.024 | 0.76 / 0.78 | fail / fail | 242 / 245 |

- **H1 holds**: under park every user is full within 21 s (10 users) and 53 s (20 users), and in the last 60 s the model runs 0% of the time; resending the parked scenes takes 1-2.5% of the loop.
- Without park the same crowd keeps the GPU 100% busy for the whole run (overloaded 170 of 180 s), drops 720-2440 keyframes and misses the SLO at every user (p95 1.14-1.17 s).
- The scans themselves are the cost park cannot remove: while memories fill, the loop is overloaded (20 s at 20 users), keyframes are dropped and those users fall short of the SLO's results; at 10 users one repeat passes the SLO and the other falls 3 results short.
- Parked users get many more results back than overloaded ones, so egress doubles to tripled (145-245 Mbit/s): every parked keyframe resends the whole scene.

**What it means.**
- For whole-scene memories, a full memory is an idle tenant: parking it costs the GPU nothing, so a crowd that has finished scanning leaves the card free for newcomers; the overcommit is safe after the scans, not during them.
- The quality price is G55's freeze arm (bicycle -0.53 dB, stump -0.33, the five scenes that never fill unchanged).
- Resending whole scenes makes the network the cost of parking; G62's deltas would send a parked user an empty update instead.
- G58 ran the full update; with the partial update (G56) each update during the scans costs less than half (71 against 158 ms), which was not run here.

**Overturns.** Nothing; this is the first measurement of park.

**Files.** `bench/live_server.py` (`--park`, `Server.parked`), `bench/update_format.py` (`rewrite`), `probes/park_check.py`, `experiments/capacity/run_G58_s2tok-park.sh`; raw outputs under `outputs/capacity/G58/` (untracked).

---

## G57 - On an H200, G55 replicates: 1000 random tokens per step change Final PSNR by a median +0.04 dB against the H200's own full update (Ada +0.08) and beat attention by 0.34 dB, k = 2000 loses nothing (median +0.03, worst -0.07), and a 16000-token memory adds 0.27 dB with the full update but nothing with the partial one, at 0-2% more time per step

**Question.**
Does G55's quality result hold on another card, and what are k = 2000 and a memory of 16000 tokens worth?

**Setup.**
- Lane: exploratory; registered in plan mode on 2026-12-20 01:30 (Taipei), revised at 09:30 after G55 chose random (the arms had been written for attn or recent).
- G55's harness on one NCHC nano4 H200 per job (`bench/wholescene_step0.py`, 7 Mip-NeRF 360 scenes at 252x252, every 8th photo held out, Final PSNR at the held-out cameras), the s2tok image as an Apptainer SIF (sha256 467aa038...), scored on this machine with G43's scorer (recosplat image).
- Arms, 7 scenes: `S-bf16` (the H200's own control), `P-1000-random-s0`/`-s1`, `P-1000-attn`, `P-1000-recent`, `P-2000-random-s0`/`-s1`; bicycle and stump: `S-bf16-16k`, `P-1000-random-16k-s0`/`-s1`; random always the mean of its two seeds.
- Pre-registered: "replicated" if `P-1000-random`'s median delta has Ada's sign (+0.081 dB) and lies within 0.1 dB of it, the two conditions reported apart; secondary, attn minus random has a paired median < 0 with random ahead in at least 4 of 7; a bug check that the H200's `S-bf16` is within 0.5 dB of the Ada's (G43) on every scene; the 16k time ratio predicted <= 1.15.
- Bug checks, passed: check-partial on the H200 (k >= M equals `model.step` bit for bit at 40 steps; the frozen paths); every shared asset's sha256 on the compute node; outputs fetched and sha256-checked.
- Jobs on GOV115166, partition 8gpus: smoke 1072331 (1 GPU, 67 s) and main 1072556 (2 tasks of 1 GPU, 12.8 and 12.5 min): 0.44 GPU hours, 26.4 SU of the 480 approved; the job tree was deleted after the checked fetch.
- Code: commit 9a9a24f (clean), except `S-bf16` on stump, run by the smoke job at 6a44c13 (the same offline harness) and reused.

**Command.**
```
G57_NANO_USER=<user> G57_ACCOUNT=<account> bash experiments/partial-update/run_G57_s2tok-partial-h200.sh stage   # then submit smoke, fetch, score, submit main, fetch, score
bash experiments/partial-update/run_G57_s2tok-partial-h200.sh metrics    # outputs/partial-update/G57/metrics.json
```

**Results.**
Final PSNR delta (dB) against the H200's `S-bf16` per scene:

| scene (H200 S-bf16 dB) | random 1000 (s0, s1) | attn 1000 | recent 1000 | random 2000 (s0, s1) |
|---|---|---|---|---|
| bicycle (16.82) | -0.50 (-0.37, -0.63) | -0.43 | -1.60 | +0.03 (-0.02, +0.07) |
| bonsai (16.45) | -0.72 (-0.76, -0.68) | -0.19 | -3.51 | -0.07 (-0.07, -0.06) |
| counter (16.24) | +0.20 (+0.12, +0.29) | -0.95 | -2.17 | +0.03 (+0.04, +0.02) |
| garden (16.71) | +0.04 (+0.09, -0.00) | -0.29 | -1.14 | 0.00 |
| kitchen (17.04) | -0.04 (-0.07, -0.01) | +0.09 | -1.90 | 0.00 |
| room (16.53) | +0.56 (+0.53, +0.59) | -0.53 | -3.13 | +0.04 (+0.08, +0.01) |
| stump (18.18) | +0.25 (+0.26, +0.24) | -0.19 | +0.14 | +0.14 (+0.14, +0.13) |
| median | **+0.04** | -0.29 | -1.90 | **+0.03** |

- The H200's `S-bf16` is within 0.035 dB of the Ada's on every scene (largest bonsai +0.034).
- **Replicated**: random's median +0.04 dB has the Ada's sign and lies 0.04 dB from it; attention's median -0.29 against the Ada's -0.30.
- **Random beats attention on the H200 too**: paired median -0.34 dB for attn minus random, random ahead in 4 of 7 (counter -1.15, room -1.09, stump -0.44).
- k = 2000 loses nothing: median +0.03 dB, worst -0.07 (bonsai), both seeds.
- 16000 tokens (bicycle, stump): the full update gains +0.32 and +0.21 dB over 4000 (17.14, 18.39 dB); with 1000 random tokens per step the 16k memory scores -0.03 and -0.02 dB against the 4k one.
- Time per step on the H200, stump, median over the run: full update 80.1 ms, k = 1000 49.2, k = 2000 51.9, full 16k 129.7, k = 1000 with 16k 50.1 (ratio 1.00 on bicycle, 1.02 on stump, under the predicted 1.15); H200 times are not compared with the Ada's and are not a capacity.

**What it means.**
- The partial update's quality result is not a property of one card: both the near-zero cost of random selection and attention's loss to it reproduce within 0.05 dB on an H200.
- k = 2000 is a free safety margin in quality (worst -0.07 dB) for a modest time cost on the H200; its live cost on the Ada was not measured.
- A bigger memory needs more of it refreshed: with 1000 tokens updated per step, 16000 slots buy nothing, so the partial update and memory size trade against each other.

**Overturns.** Nothing.

**Files.** `experiments/partial-update/run_G57_s2tok-partial-h200.sh`, `bench/wholescene_step0.py` (the random arms); raw outputs and `nano4/job.yaml` (cost, deletion) under `outputs/partial-update/G57/` (untracked).

---

## G60 - Round-robin refresh is the worst way to pick S2Tok's 1000 active tokens: a cursor walking the memory loses a median 1.95 dB of Final PSNR and trails random by 2.12 dB (ahead in 1 of 7), so even refreshing is not why random won, and neither is admitting more tokens, since round robin fills every memory to 4000

**Question.**
In G55, 1000 tokens chosen at random per step beat the admission head's attention by 0.38 dB.
Is it because random spreads the refreshes over the whole memory? A round-robin selector spreads them evenly and deterministically: a scheduling policy, fair share against attention's priority.

**Setup.**
- Lane: exploratory; registered in plan mode on 2026-12-20 09:30 (Taipei), the hypothesis fixed in the runner's header before any run.
- G55's protocol and harness unchanged; one arm, `P-1000-rr`: k = 1000, the tokens admitted at a step active at the next, the rest from a cursor that walks the memory in token order and wraps, so at a full memory every token is refreshed every 4 steps.
- Comparisons, not rerun: G43's `S-bf16`, G55's `P-1000-random` (the mean of its two seeds) and `P-1000-attn`.
- H1: rr's paired median difference against random within +-0.10 dB and rr passing G55's gate thresholds (median delta >= -0.3, worst >= -1.0 dB); refuted if rr trails random by more than 0.10 dB with random ahead in at least 5 of 7.
- Bug check, passed: check-partial on stump, every selector rr included (frozen rows unchanged, at most k active, the score covering every token, a PartialStep rebuilt every step from `dump()` equal to one kept, 40 steps each).
- Runs 2026-12-20 03:06-03:12Z on this machine's RTX 6000 Ada, commit 9a9a24f (clean), none contaminated or redone.

**Command.**
```
bash experiments/partial-update/run_G60_s2tok-partial-rr.sh            # resumable; the GPU must be free
bash experiments/partial-update/run_G60_s2tok-partial-rr.sh metrics    # outputs/partial-update/G60/summary.json
```

**Results.**

| scene | rr vs S-bf16 | rr minus random | rr minus attn | tokens reached: rr / random s0 / S-bf16 |
|---|---|---|---|---|
| bicycle | -0.86 | -0.37 | -0.41 | 4000 / 4000 / 4000 |
| bonsai | -2.81 | -2.13 | -2.66 | 4000 / 4000 / 3205 |
| counter | -1.95 | -2.12 | -0.96 | 4000 / 3932 / 2581 |
| garden | -0.92 | -1.00 | -0.62 | 4000 / 2249 / 1856 |
| kitchen | -2.35 | -2.28 | -2.42 | 4000 / 2323 / 1922 |
| room | -2.80 | -3.06 | -2.31 | 4000 / 3902 / 2988 |
| stump | +0.28 | +0.03 | +0.47 | 4000 / 4000 / 4000 |
| median | **-1.95** | **-2.12** | -0.96 | |

- **H1 is refuted**: rr trails random by a paired median of 2.12 dB, random ahead in 6 of 7; rr also fails G55's gate (median -1.95, worst -2.81 dB) and trails attention by 0.96 dB.
- Every token went through the network (ever active 4000 in each scene) and 1000 were active at every step once the memory passed k, so the cursor was not stuck.
- rr fills the memory to 4000 tokens in all 7 scenes, more than random (2217-4000) and the full update (1856-4000).
- Time per step 57.6 ms (median over all steps), as the other k = 1000 arms.

**What it means.**
- Even refreshing does not explain random's lead, and neither does admitting more tokens: rr refreshes as evenly and admits more, yet loses 2 dB.
- One difference that fits all three selectors, untested: rr's active set is a contiguous run of tokens, which come from a few consecutive photos; attention's is what the current photo sees; random's is spread over the whole scene. Only the spread sample keeps quality.
- For the talk: the obvious scheduling policies (priority by attention, fair round robin) both lose to random sampling; the partial update's selector stays random.

**Overturns.** G60's H1, that round-robin refresh matches random within 0.1 dB, is refuted (-2.12 dB).

**Files.** `bench/s2tok_partial.py` (the rr selector), `bench/wholescene_step0.py` (`P-1000-rr`, check-partial), `experiments/partial-update/run_G60_s2tok-partial-rr.sh`; raw outputs under `outputs/partial-update/G60/` (untracked).

---

## G61 - A novelty gate that reads only the uploaded JPEG lets the same server serve 20 S2Tok users and 30 StreamSplat users holding still half the time, where without it both fail the SLO, and costs nothing when nobody pauses (0 updates gated at 13 S2Tok users); offline it also protects S2Tok's quality, since feeding it a held phone's repeats costs a median 0.35 dB that the gate gives back, while a threshold 4x too loose loses 1.48 dB

**Question.**
When a user's phone is held still, the next keyframe shows nothing new, so running the model on it is wasted.
Can a gate that reads only the upload, never the model, tell a held phone from a new view, skip the model for it (sending the last result again) and turn the saved time into users, on two different models?
Park (G58) is the S2Tok-only special case: it needs a full memory and reads the model's state.

**Setup.**
- Lane: exploratory; registered in plan mode on 2026-12-20 (Taipei, the model-agnostic plan), the threshold rule, splits and hypotheses fixed in the runner's header before any run.
- `bench/novelty.py`: the novelty of an upload is the largest cell difference (grey levels) between 32x18 grey thumbnails of it and of the user's last frame that ran the model; the server (`--novelty tau`) computes it on the decoder thread and, below tau, rewrites the last result's header (gated) instead of running the model.
- A held phone's repeat: `novelty.jitter_jpeg`, up to 1 px of shift, noise of 2 grey levels and a JPEG re-encode, seeded; `live_client --hold 0.5` sends each photo, then one jittered repeat of it.
- Step 0 (CPU): tau from the calibration scenes bicycle, garden, room (seed 1) as the geometric mean of the repeats' 99th percentile and the new views' 1st percentile, separately for the offline (252x252 square) and live (client JPEG) pipelines, then fixed in the code; H1 (at most 1% of new views below tau) and H1b (at least 90% of repeats below tau) judged on the held-out scenes bonsai, counter, kitchen, stump (seed 2); false skips reported on DAVIS 2017 val at 1 Hz and KITTI-360, and the share below tau on teleego's 1 fps egocentric frames.
- Offline (nano4 H200, G55's harness): `S-bf16` (same job), `S-bf16-h3` (each photo fed 4 times, 3 of them jittered, no gate), `S-bf16-h3-gate` (the same stream, gate at the offline tau), `S-bf16-gate4` (no repeats, tau x 4), 7 scenes.
  H2: h3-gate minus h3 has a median >= -0.3 dB and a worst >= -1.0 dB.
- Live (Ada): G48/G56's protocol and S2Tok server (partial update, random 1000), two repeats each, interleaved: control and gate at N = 20 with `--hold 0.5`, and at N = 13 with `--hold 0`; then the StreamSplat live server (G34: 20 users pass, 23 and 24 fail) with control and gate at N = 30 with `--hold 0.5`.
  H3: S2Tok's gate at N = 20 passes both repeats and its control fails both. H4: at N = 13 without pauses the gate marks under 1% of updates gated and passes both repeats (undecided if the control fails). H5: the same as H3 for StreamSplat at N = 30.
- Bug checks, passed: `probes/gate_check.py` (the gate's rule; stump's repeats all below tau, its adjacent photos all above); no gated update in a control run; the nano4 smoke (`check-gate` on stump: tau 0 reproduces `S-bf16` bit for bit at 18 snapshots, 120 of 120 identical repeats skipped, 0 of 40 photos skipped); every gate row skipped exactly when its novelty was below its tau; `S-bf16-h3-gate` equals `S-bf16` bit for bit in the 6 scenes where all repeats and no photo were skipped (kitchen skipped one photo, so not applicable); the H200's `S-bf16` on stump equals G57's run bit for bit.
- Runs 2026-12-20: step 0 on this machine's CPU; live 03:29-04:13Z on its RTX 6000 Ada at commit 3a48ffe (clean in all 12 runs, none contaminated or redone); offline on nano4 jobs 1072980 (smoke, 72 s) and 1072985 (2 tasks, 9.1 and 8.2 min) at commit b77c070: 0.31 GPU hours, 18.5 SU on GOV115166, the job tree deleted after the checked fetch; scored on the Ada with G43's scorer.

**Command.**
```
bash experiments/capacity/run_G61_novelty-gate.sh step0
bash experiments/capacity/run_G61_novelty-gate.sh live          # then streamsplat; the GPU must be free
G61_NANO_USER=<user> G61_ACCOUNT=<account> bash experiments/capacity/run_G61_novelty-gate.sh stage   # submit smoke, fetch, submit main, fetch, score, clean
bash experiments/capacity/run_G61_novelty-gate.sh metrics       # outputs/capacity/G61/metrics.json
bash experiments/capacity/run_G61_novelty-gate.sh report_offline   # outputs/capacity/G61/offline/metrics.json
```

**Results.**
Step 0:

| pipeline | repeats p99 | new views p1 | tau | held-out false skips | held-out repeats skipped |
|---|---|---|---|---|---|
| live (client JPEG) | 22.1 | 70.9 | **39.58** | 0.11% (1 of 932) | 100% |
| offline (252x252) | 38.0 | 78.0 | **54.44** | 0.12% (1 of 814) | 100% |

- **H1 and H1b hold** in both pipelines; out of sample, 0 of 71 DAVIS keyframe pairs and 0 of 63 KITTI-360 pairs fall below the live tau; 27% of teleego's adjacent 1 fps egocentric frames do.

Live (worst p95 in s, both repeats):

| model, load | arm | SLO | worst p95 | gated | loop busy | drops | egress (Mbit/s) |
|---|---|---|---|---|---|---|---|
| S2Tok, 20 users, `--hold 0.5` | control | fail / fail | 1.06 / 1.07 | 0 | 0.98 | 1154 / 1158 | 190 / 188 |
| | **gate** | **pass / pass** | 0.47 / 0.52 | 0.50 | 0.73 | 0 | 276 / 277 |
| S2Tok, 13 users, no pauses | control | pass / pass | 0.31 / 0.31 | 0 | 0.95 | 0 | 179 |
| | gate | pass / pass | 0.32 / 0.32 | **0.00** | 0.95 | 0 | 179 / 180 |
| StreamSplat, 30 users, `--hold 0.5` | control | fail / fail | 1.04 / 1.06 | 0 | 0.97 | 1693 / 1709 | 327 / 326 |
| | **gate** | **pass / pass** | 0.42 / 0.44 | 0.50 | 0.71-0.72 | 0 | 477 / 480 |

- **H3, H4 and H5 hold**: the gate skips exactly the half of the uploads that are repeats, turns the saved model time into users on both servers, and gates no update when nobody pauses.
- Egress rises with the gate (276 against 190 Mbit/s for S2Tok), because every gated keyframe resends the whole scene; G62's deltas take it to 40 Mbit/s.

Offline (Final PSNR, dB):

| scene | h3 minus S-bf16 (repeats, no gate) | h3-gate minus h3 | gate4 minus S-bf16 | gate4 photos skipped |
|---|---|---|---|---|
| bicycle | -1.56 | +1.56 | -1.04 | 56% |
| bonsai | -0.37 | +0.37 | -3.64 | 97% |
| counter | -0.21 | +0.21 | -1.59 | 96% |
| garden | -0.35 | +0.35 | -4.94 | 99% |
| kitchen | -0.40 | +0.41 | -1.38 | 99% |
| room | +0.08 | -0.08 | -1.48 | 97% |
| stump | +0.02 | -0.02 | -0.31 | 88% |
| median | -0.35 | **+0.35** | **-1.48** | |

- **H2 holds**: with the gate, a stream with repeats scores a median 0.35 dB above the same stream without it (worst -0.08); h3-gate skipped all repeats and no photo (kitchen one), so it rebuilt `S-bf16`'s scene bit for bit in six scenes.
- Feeding S2Tok a held phone's repeats is not free: a median -0.35 dB and -1.56 on bicycle, without the gate.
- A threshold 4 times too loose skips 56-99% of the new photos and loses a median 1.48 dB (worst -4.94): the gate's value rests on tau staying between the two distributions.

**What it means.**
- A gate that looks only at the uploaded frames saves the model whenever a user pauses, on S2Tok and on StreamSplat alike: the first technique in this project measured on two models with one switch.
- For S2Tok it also protects quality: today's server degrades a scene when the user holds still (repeats cost 0.35 dB), and the gate stops that.
- How much it buys depends on how often real users pause; the 50% here is injected, and teleego's egocentric video suggests about a quarter of 1 fps frames repeat (one dataset, not phone scans).

**Overturns.** Nothing.

**Files.** `bench/novelty.py`, `bench/live_server.py` (`--novelty`, `Server.gated`), `probes/live_client.py` (`--hold`), `probes/gate_check.py`, `bench/wholescene_step0.py` (`GateStep`, the hold and gate arms, `check-gate`, `TAU_OFFLINE`), `experiments/capacity/run_G61_novelty-gate.sh`, `experiments/capacity/g61_nano4.sh`; raw outputs under `outputs/capacity/G61/` (untracked).

---

## G62 - Sending S2Tok users only the tokens that changed cuts egress at 10 users from 137.5 to 37.0 Mbit/s (0.27x) and leaves the capacity of 13 untouched, since with the partial update a quarter of the tokens change per keyframe; with the novelty gate as well, 20 half-paused users take 40 Mbit/s instead of G61's 276

**Question.**
S2Tok resends each user's whole scene every keyframe: 1.75 MB per update, 179 Mbit/s at 13 users (G56).
With the partial update only the active tokens and the newly admitted ones change, and the rest keep their Gaussians bit for bit (G55's check-partial), so how much does sending only the changed tokens save, and does it cost the GPU anything?
This is the partial update's companion on the network: it needs Gaussians that survive between updates, which StreamSplat's per-view updates and S2Tok's full update do not have.

**Setup.**
- Lane: exploratory; registered in plan mode on 2026-12-20 (Taipei, the model-agnostic plan), server side only (no viewer change).
- `bench/update_format.py`'s `static-delta` kind and `--delta` on the live server (s2tok only, off by default; today's messages byte-identical with it off): rows are numbered token x 32 + j, the memory being append-only; a delta carries the changed tokens' indices, a visibility mask per token (the server's float rule, opacity > 1/255) and only the visible rows, q8 with ranges of its own, and the keyframe it applies to (`base`); the first message to a user is a full one with the masks; gated or parked keyframes send a zero-row delta; the outbox is first-in first-out in delta mode; restore and suspend restart the chain with a full message.
- H6 (CPU, from G55's and G57's steps.jsonl): on bicycle, bonsai and stump, after the memory is full, the median of each scene's median changed share ((active + admitted) / tokens) is at most 0.5; predicted 0.25-0.30.
- Live: G48/G56's protocol and server (stump, 180 s, admission off with margin 100, `--active-tokens 1000 --select random`), arms interleaved in one session with two repeats each: `--delta` at N = 10, `--delta` at N = 13, control at N = 13.
  - H7: both `--delta` runs at N = 10 send at most 0.6 x G56's 137.5 Mbit/s; predicted 45-60.
  - H8: both `--delta` runs and both controls at N = 13 pass G34's SLO; refuted if a delta run fails while both controls pass.
  - Optional combined arm: `--novelty 39.58 --delta`, N = 20, `--hold 0.5`, two repeats, egress reported.
- Bug checks, passed: `probes/delta_check.py` on the CPU (synthetic memories: only changed or new tokens sent, the client copy within each message's q8 step / 2, the zero-row delta, a Gaussian crossing 1/255, restore); the smoke run (1 user, 30 s, `--delta --delta-check`): the server rebuilt each user's scene from the deltas alone and found it bit for bit equal to the update at all 29 updates, one full message, no error event; in every run the client checked that each delta's base is the keyframe before.
- Runs 2026-12-20 04:17-04:49Z on this machine's RTX 6000 Ada, commit b77c070 (clean in all 9 runs), every run clean by G34's rule (one GPU process, CPU 3.1-3.6% busy).

**Command.**
```
bash experiments/streaming/run_G62_delta-updates.sh offline    # H6 on the CPU
bash experiments/streaming/run_G62_delta-updates.sh smoke      # the bit-exact chain check; the GPU must be free
bash experiments/streaming/run_G62_delta-updates.sh live
bash experiments/streaming/run_G62_delta-updates.sh combined
bash experiments/streaming/run_G62_delta-updates.sh metrics    # outputs/streaming/G62/metrics.json
```

**Results.**
- **H6 holds**: 0.25 in G55's (Ada) and G57's (H200) runs alike; with the full update the share is 1.0.

| arm | N | egress (Mbit/s), r1 / r2 | message p50 | worst p95 (s) | loop busy | service p50 (ms) | SLO |
|---|---|---|---|---|---|---|---|
| `--delta` | 10 | **37.0 / 37.1** | 447 KB | 0.13 / 0.13 | 0.71 | 71.6 | pass / pass |
| `--delta` | 13 | 48.2 / 48.1 | 451 KB | 0.31 / 0.31 | 0.95 | 74.2-74.4 | pass / pass |
| control | 13 | 179.6 / 179.5 | 1.76 MB | 0.32 / 0.32 | 0.95 | 74.2-74.3 | pass / pass |
| gate + delta, `--hold 0.5` | 20 | 40.1 / 40.0 | 341 KB | 0.52 / 0.59 | 0.72 | 60.3-60.4 | pass / pass |

- **H7 holds**: 0.27x of G56's egress at 10 users (37.0 and 37.1 against 137.5 Mbit/s), better than the predicted 45-60.
- **H8 holds**: at 13 users the deltas pass as the control does, at the same loop busy (difference -0.0002) and service time; the encoding costs nothing measurable.
- Measured live, a message carries 0.25 of the memory's tokens (the median over updates with a full memory, every delta run).
- Each user gets one full message (its first) and deltas after it; GPU memory stays 12.1-12.5 GB.
- Gate and delta together: 20 users holding still half the time take 40 Mbit/s, against 276-277 Mbit/s with the gate alone (G61), since a gated keyframe now costs a 104-byte zero-row delta.

**What it means.**
- With the partial update, a whole-scene stream costs each user about 3.7 Mbit/s instead of 13.8, so the network stops being the next limit before the GPU's 13 users.
- It is not model-agnostic: it needs Gaussians that survive between updates; StreamSplat's per-view updates are new Gaussians each time (1.0 by construction, not measured), and so is S2Tok's full update (H6's 1.0).
- The browser's apply time for a delta was not measured (the viewer was not changed); the demo keeps sending full updates.

**Overturns.** Nothing.

**Files.** `bench/update_format.py` (`static-delta`), `bench/live_server.py` (`--delta`, `--delta-check`), `bench/recon_engines.py` (unfiltered rows under `--delta`), `probes/live_client.py` (the base check), `probes/delta_check.py`, `bench/delta_share.py`, `docs/update-format.md`, `experiments/streaming/run_G62_delta-updates.sh`; raw outputs under `outputs/streaming/G62/` (untracked).

---

## G63 - One RTX 6000 Ada serves 11 StreamVGGT users at one keyframe per second, 2 more than the cost model's P = 9 from one user's 85.5 ms, so H1 is refuted on the safe side; each holds a 771 MB KV cache that stops growing at the tenth keyframe, and the novelty gate carries over: 22 users holding still half the time fail without it and pass with it, in both repeats

**Question.**
The server ran StreamVGGT for one user (G37's step, the README's live path) but its capacity was never measured.
Its per-user state is an append-only KV cache trimmed to frame 0 plus the latest W = 9 frames, the third kind of state after StreamSplat's two-window cache and S2Tok's growing memory.
How many users does one card serve, does one user's update time predict it with the formula S2Tok used (G54, G56), and does G61's novelty gate turn pauses into users here too?

**Setup.**
- Lane: exploratory; registered in plan mode on 2026-12-20 (Taipei, the main-axis plan), the hypotheses fixed in the runner's header before any run.
- Protocol: G48/G56/G61's, unchanged (`bench/live_lib.sh`): a fresh server per run, admission off (margin 100), N users 0.25 s apart walking stump's photos (`--frames 0 --bounce --offset 7`), 180 s, G34's SLO (every keyframe but the first and last got a result, every user's p95 <= 1 s), contamination: one GPU process and CPUs under 25% busy, else redone.
- Server: `LIVE_MODEL=streamvggt` with its defaults (518x294, bf16 autocast, the authors' three heads, `--window 9`).
- Step 0: 1 user, 180 s; t = the median service from keyframe 10 on; P = floor(0.89 / (1.12 t)), G54's rule; t had to lie in 71-120 ms.
- Grid: N from P-2 up, two repeats, stopping after two N in a row with no pass, or at 44,000 MiB of GPU memory; capacity C = the largest N that passes both.
- H1: C within P +- 1. H2: at N = 2C with `--hold 0.5 --hold-seed 2`, the control fails both repeats and `--novelty 39.58` passes both.
- Optional (cut first): one user each at `--window 4` and `16` against G37's t = 46.9 + 2.47 (W + 2) ms, reported, not judged.
- Bug checks, passed: `probes/recon_gaussians_check.py` and `probes/live_client_check.py` on the CPU; StreamVGGT a clean 05682bc and its weights' sha256; the 30 s smoke's state from keyframe 10 on exactly (1 + 9)(76,873,728 + 262,144) = 771,358,720 B, G37's cache, and constant after it; no error event, no traceback, no gated update in a control run.
- Runs 2026-12-20 16:11-20:05Z on this machine's RTX 6000 Ada (driver 595.112.07), commit f4d5d7c for the smoke and step 0, f5dea98 for the rest (the commits between add only G65's and G66's files), every tree clean.
- Contamination: six runs were redone, five because another session's software renders kept the CPUs 27-47% busy, one because a second process held the GPU; every kept run had one GPU process and CPUs 0.8-4.4% busy, except step 0 at 21.9%.

**Command.**
```
bash experiments/capacity/run_G63_streamvggt-capacity.sh step0      # checks, smoke, step 0; the GPU must be free
bash experiments/capacity/run_G63_streamvggt-capacity.sh capacity
bash experiments/capacity/run_G63_streamvggt-capacity.sh gate
bash experiments/capacity/run_G63_streamvggt-capacity.sh windows
bash experiments/capacity/run_G63_streamvggt-capacity.sh metrics    # outputs/capacity/G63/metrics.json
```

**Results.**
- Step 0: t = 85.5 ms, P = 9, inside the registered window.

| N | worst p95 (s), r1 / r2 | service p50 (ms) | loop busy | egress (Mbit/s) | GPU memory (MiB) | SLO |
|---|---|---|---|---|---|---|
| 7 | 0.11 / 0.11 | 86.2 / 81.8 | 0.60 / 0.58 | 59.5 | 13,991 / 13,941 | pass / pass |
| 8 | 0.11 / 0.11 | 85.4 / 87.2 | 0.68 / 0.69 | 68.2 / 68.0 | 14,869 / 14,795 | pass / pass |
| 9 | 0.15 / 0.16 | 85.4 / 85.1 | 0.77 / 0.76 | 76.5 / 76.2 | 15,825 / 15,781 | pass / pass |
| 10 | 0.20 / 0.21 | 84.3 / 85.0 | 0.84 / 0.85 | 84.4 / 84.8 | 16,743 / 16,765 | pass / pass |
| **11** | **0.32 / 0.30** | 85.2 / 85.7 | 0.93 / 0.93 | 92.8 / 93.0 | 17,717 / 17,625 | **pass / pass** |
| 12 | 1.05 / 1.06 | 83.8 / 85.5 | 0.98 / 0.98 | 99.8 / 98.1 | 18,729 / 18,653 | fail / fail (12 users miss) |
| 13 | 1.05 / 1.07 | 84.5 / 84.6 | 0.98 / 0.99 | 99.3 / 99.6 | 19,611 / 19,565 | fail / fail (13 miss) |

- **C = 11; H1 is refuted** (P + 1 = 10), on the safe side: the service time under load is 1.00 t, where G54's 1.12 assumed S2Tok's 12% slowdown (G48); 11 users take 0.94 GPU seconds per second.
- Every user's state stays at 771,358,720 B from keyframe 10 on, in every run; GPU memory grows about 940 MiB per user, so the 44,000 MiB stop would come near 39 users, far past the compute limit.
- **H2 holds**: at N = 22 with half the keyframes held, the control fails both repeats (p95 1.07 / 1.08 s, 22 users miss, loop 0.98-0.99 busy, nothing gated) and the gate passes both (p95 0.65 / 0.66 s, nothing missed, 0.50 of the updates gated, loop 0.92-0.94 busy, 0-2 keyframes dropped).
- Windows, one user each: W = 4 78.3 ms, W = 9 85.5 (step 0), W = 16 102.1, against G37's line 61.7, 74.1 and 91.4: the live path adds 11-17 ms (the depth head, the trim and the conversion), and its slope from W = 4 to 16 is 1.98 ms per cached frame against G37's 2.47.

**What it means.**
- StreamVGGT's KV cache is the costliest state per user in the table (0.77 GB), but on this card compute still binds first, at 11 users.
- The gate needs nothing from the model, and it turns pauses into users on a third model: twice the capacity, half of it still.
- One user's update time predicts the capacity only as a floor here; the load factor 1.12 belongs to S2Tok's full update and does not carry over.

**Overturns.** G63's H1 (C within P +- 1): 11 against 9.

**Files.** `experiments/capacity/run_G63_streamvggt-capacity.sh`; raw outputs under `outputs/capacity/G63/` (untracked).

---

## G64 - One RTX 6000 Ada serves 24 CUT3R users at one keyframe per second, against the cost model's P = 17 from one user's 44.2 ms, so H1 is refuted on the safe side; each user's fixed state is 3.9 MB and GPU memory does not move with N, but the novelty gate fails at 48 users holding still half the time, because once the queue drops a keyframe every upload the server reaches is a new photo and nothing is gated after the first minute

**Question.**
CUT3R (CVPR 2025, run through TTT3R's code, G38) keeps a fixed-size recurrent state that every frame rewrites: the fourth kind of state, full from frame 0 and never growing.
Same questions as G63, with only the model changed: how many users, does the cost model predict it, and does the gate carry over?

**Setup.**
- Lane: exploratory; registered in plan mode with G63, the hypotheses fixed in the runner's header before any run.
- Protocol, grid, H1 and H2 exactly as G63's; `LIVE_MODEL=cut3r` with its defaults (512x288, fp32, the authors' `cut3r` update rule and `return_attn=True` path, the one G38 checked bit for bit).
- Step 0: t = the median service from keyframe 10 on, within 30-250 ms; the state of one size from keyframe 1 on and at least G38's 3,932,160 B.
- G38 never reached the published speed, so t is the cost of our serving path on this card, not a literature number.
- Bug checks, passed: the same CPU probes; TTT3R a clean edd6d8c and the converted checkpoint's sha256; the smoke's state 3,944,448 B from keyframe 1 on (G38's state and pose memory plus 12,288 B of the server's own tensors), constant; no error event, no traceback, no gated update in a control run.
- Runs 2026-12-20 17:31-19:57Z on this machine's RTX 6000 Ada, commit f5dea98, every tree clean; none redone, every run one GPU process with CPUs 0.6-4.8% busy.

**Command.**
```
bash experiments/capacity/run_G64_cut3r-capacity.sh step0      # checks, smoke, step 0; the GPU must be free
bash experiments/capacity/run_G64_cut3r-capacity.sh capacity
bash experiments/capacity/run_G64_cut3r-capacity.sh gate
bash experiments/capacity/run_G64_cut3r-capacity.sh metrics    # outputs/capacity/G64/metrics.json
```

**Results.**
- Step 0: t = 44.2 ms, P = 17, inside the registered window (the plan predicted 55-95 ms).

| N | worst p95 (s), r1 / r2 | service p50 (ms) | loop busy | egress (Mbit/s) | SLO |
|---|---|---|---|---|---|
| 15 | 0.06 / 0.06 | 43.2 / 43.0 | 0.63 | 122.4 / 122.3 | pass / pass |
| 17 | 0.08 / 0.08 | 42.3 / 41.9 | 0.70 | 138.2 / 138.1 | pass / pass |
| 19 | 0.20 / 0.20 | 40.8 / 41.0 | 0.77 / 0.78 | 153.9 / 154.4 | pass / pass |
| 21 | 0.33 / 0.34 | 40.3 / 40.3 | 0.83 / 0.84 | 169.6 | pass / pass |
| 23 | 0.46 / 0.46 | 40.4 / 40.4 | 0.91 / 0.92 | 185.0 / 185.5 | pass / pass |
| **24** | **0.53 / 0.50** | 40.5 / 40.6 | 0.95 / 0.96 | 192.7 / 193.6 | **pass / pass** |
| 25 | 1.02 / 1.01 | 40.7 / 40.6 | 0.97 | 195.1 / 194.7 | fail / fail (25 miss) |
| 26 | 1.02 / 1.02 | 40.6 / 40.6 | 0.97 | 195.5 | fail / fail (26 miss) |

(16, 18, 20 and 22 passed both repeats as well; every point of the grid is in metrics.json.)
- **C = 24; H1 is refuted** (P + 1 = 18), on the safe side: the service time falls under load to 0.92 t (40.6 against 44.2 ms), and 24 users take 0.97 GPU seconds per second, past G16's 0.89.
- GPU memory reads 5,535 MiB at every N from 15 to 26: 24 states are 95 MB.
- **H2 is refuted**: at N = 48 with half the keyframes held, the control fails both repeats (p95 1.04 / 1.04 s) and so does the gate (p95 1.03 / 1.03 s, every user missing), with 0.12 and 0.05 of the updates gated instead of about 0.5.
- What the events show: in the two gate repeats the first queue drop came at 9.9 and 11.5 s, while users were still joining (48 users take 12 s), and from 60 to 170 s the gated share was 0.0 in both, with 23.8 and 23.7 model updates per second, the control's 23.9; 3,712 and 4,064 keyframes were dropped.
  In r1 the gated share was 0.31 and 0.39 in the first two 15 s windows and 0.0 from 45 s on.
- An explanation that fits but was not tested: each user keeps one queued upload, the newest; once a user is served every 2 s or more, the upload the server reaches is always a different photo from the last one that ran the model (the held repeat is compared with the photo before it), so nothing is gated, the load stays at the control's, and the queue never drains.
  At G63's 22 users nothing was dropped and the gated share stayed 0.50 throughout.

**What it means.**
- With a 3.9 MB state, CUT3R is the cheapest model per user here, and the only one whose memory does not move with N; compute binds at 24.
- The gate saves work only while the server keeps up: N = 2C with half the time held is exactly C's model load, which left StreamVGGT a margin and CUT3R none, and an overload that starts during the joins never recovers.
- So the gate cannot be counted on at admission when the base load is at capacity; comparing an upload with the user's previous upload instead of the last one that ran, or N below 2C, would need its own registration.
- As in G63, one user's time predicts a floor, not the capacity.

**Overturns.** G64's H1 (C within P +- 1): 24 against 17; G64's H2 (the gate carries over at 2C).

**Files.** `experiments/capacity/run_G64_cut3r-capacity.sh`; raw outputs under `outputs/capacity/G64/` (untracked).

---

## G65 - The state branch is 18% of a CUT3R update (8.7 of 48.1 ms: the 12 state-decoder blocks 7.5, the pose memory 1.2), so by the registered rule a quarter-state partial update could add at most 3 users to P = 17, worth its own registration and not run; a third of the update (15.9 ms) is the GPU idle

**Question.**
On S2Tok, updating a quarter of the state per step took the capacity from 5 to at least 13 (G56).
How much of a CUT3R update is spent on its state, and so how much could the same idea gain there?

**Setup.**
- Lane: exploratory; registered in plan mode with G63, the decision rule fixed in the runner's header before the run.
- `bench/cut3r_time_split.py profile`, in the recon image: `Cut3rEngine` as the server builds it (512x288, fp32, the `return_attn=True` path, then the q8 encode), stump's photos through the client's JPEG and the server's decode; 10 keyframes to settle, 20 updates one second apart timed without the profiler, 20 under `torch.profiler` with each GPU kernel attributed to the innermost part that launched it (G59's `attribute`).
- s = (the state decoder `dec_blocks_state` + the pose memory `pose_retriever`) / the unprofiled update's median.
- Decision rule: the users a quarter-state partial update could add are at most floor(0.89 / (1.12 t (1 - 0.75 s))) - P, with t and P from G64's step 0; at most 1 is a negative result, 2 or more is worth its own registration, and nothing is run tonight either way.
- Predictions, reported: s in 0.20-0.30; the encoder 40-50% of the GPU time.
- Bug check, passed: the unprofiled update 48.1 ms against G64's 44.2 (within 10%).
- Run 2026-12-20 17:36-17:38Z on this machine's RTX 6000 Ada, commit f5dea98, clean, not contaminated.

**Command.**
```
bash experiments/partial-update/run_G65_cut3r-time-split.sh            # after G64 step 0; the GPU must be free
bash experiments/partial-update/run_G65_cut3r-time-split.sh metrics    # outputs/partial-update/G65/metrics.json
```

**Results.**

| part | ms | share of the update |
|---|---|---|
| image encoder (24 blocks) | 8.7 | 0.18 |
| image decoder (12 blocks) | 4.9 | 0.10 |
| **state decoder (12 blocks)** | **7.5** | **0.16** |
| **pose memory** | **1.2** | **0.03** |
| DPT head | 9.5 | 0.20 |
| the rest (step, Gaussians, encode) | 0.5 | 0.01 |
| GPU idle | 15.9 | 0.33 |
| update (unprofiled median) | 48.1 | 1 |

- s = 0.18 (0.27 of the GPU's busy time), below the predicted 0.20-0.30; the encoder is 27% of the GPU time, below the predicted 40-50%; attention 13.9 ms in all, copies 0.1 ms.
- The rule gives floor(0.89 / (1.12 x 0.0442 x (1 - 0.75 x 0.18))) - 17 = 20 - 17 = **3 users: worth its own registration, not run.**

**What it means.**
- The state is a small part of CUT3R's update, unlike S2Tok's, where nearly all of it scales with the memory (G54: 32.1 us per token over a 37.5 ms fixed cost).
- Measured in users, a quarter-state update is worth up to 3 on paper; the rule counts from P = 17, G64 measured 24, and the image tokens would still read the whole state, so the gain in measured users is untested.
- A third of a one-user update is the GPU waiting, a larger lever than the state branch; G64's service time fell from 44.2 to 40.6 ms under load, which fits that idle partly closing, untested.

**Overturns.** The plan's predictions of s in 0.20-0.30 and the encoder at 40-50% of the GPU time (0.18 and 27%).

**Files.** `bench/cut3r_time_split.py`, `experiments/partial-update/run_G65_cut3r-time-split.sh`; raw outputs under `outputs/partial-update/G65/` (untracked).

---

## G66 - Spreading S2Tok's 1000 active tokens evenly over the memory (stride) closes most of round robin's loss, beating it by a paired median of 1.33 dB, but still trails random by 0.35 dB (random ahead in 7 of 7) and fails G55's gate (worst -1.48 dB), so H1 is refuted: spread is not all of why random wins

**Question.**
G60's round robin refreshes every token every 4 steps and still loses 2.12 dB to random; its active set is a contiguous run of tokens from a few photos, random's is spread over the whole scene.
A stride selector refreshes as often as round robin, as deterministically, and differs only in that its active tokens are spread: does spread alone explain random's lead?

**Setup.**
- Lane: exploratory; registered in plan mode with G63, the hypothesis fixed in the runner's header before any run.
- G55/G60's protocol and harness unchanged; one arm, `P-1000-stride`: k = 1000, the tokens admitted at a step active at the next, the rest every s-th token of the memory (s = max(1, n // room)) starting at a phase that moves by 1 each step, kept in rr's `cursor`, so saving and restoring are unchanged.
- Comparisons, not rerun: G43's `S-bf16`, G55's `P-1000-random` (the mean of its two seeds) and `P-1000-attn`, G60's `P-1000-rr`.
- H1: stride's paired median difference against random within +-0.10 dB and stride passing G55's gate (median >= -0.3, worst >= -1.0 dB against the full update); refuted if stride trails random by more than 0.10 dB with random ahead in at least 5 of 7.
- Bug check, passed: check-partial on stump with every selector, stride included (frozen rows unchanged over 38 steps, at most k active, 4000 tokens ever active, a step rebuilt from `dump()` equal to the one kept at all 40 steps).
- Runs 2026-12-20 19:14-19:24Z on this machine's RTX 6000 Ada, commit f5dea98, clean in all 7, none contaminated or redone.

**Command.**
```
bash experiments/partial-update/run_G66_s2tok-partial-stride.sh            # resumable; the GPU must be free
bash experiments/partial-update/run_G66_s2tok-partial-stride.sh metrics    # outputs/partial-update/G66/summary.json
```

**Results.**

| scene | stride vs S-bf16 | stride minus random | stride minus rr | stride minus attn | tokens: stride / random s0 / rr |
|---|---|---|---|---|---|
| bicycle | -0.50 | -0.01 | +0.36 | -0.05 | 4000 / 4000 / 4000 |
| bonsai | -1.48 | -0.80 | +1.33 | -1.33 | 4000 / 4000 / 4000 |
| counter | -0.13 | -0.30 | +1.82 | +0.86 | 4000 / 3932 / 4000 |
| garden | -0.36 | -0.44 | +0.56 | -0.06 | 3223 / 2249 / 4000 |
| kitchen | -0.79 | -0.72 | +1.56 | -0.85 | 4000 / 2323 / 4000 |
| room | -0.08 | -0.35 | +2.71 | +0.41 | 4000 / 3902 / 4000 |
| stump | +0.23 | -0.01 | -0.04 | +0.43 | 4000 / 4000 / 4000 |
| median | **-0.36** | **-0.35** | **+1.33** | -0.05 | |

- **H1 is refuted**: stride trails random by a paired median of 0.35 dB, random ahead in all 7 (by 0.01 on bicycle and stump), and stride fails G55's gate (median -0.36, worst -1.48 dB on bonsai).
- Stride beats round robin in 6 of 7 (median +1.33 dB) and ties attention (-0.05, ahead in 3 of 7).
- Stride fills garden's memory to 3223 tokens, between random (2249) and round robin (4000); time per step 57.4 ms, as the other k = 1000 arms.

**What it means.**
- Spread explains most of what round robin lost but not all of random's lead: an evenly spread deterministic set still loses 0.35 dB, so random's draw, which changes which tokens meet each other from step to step, carries something a fixed stride does not (untested).
- The partial update's selector stays random; the two obvious deterministic policies, contiguous and evenly spread, both lose to it.

**Overturns.** G66's H1, that an evenly spread stride matches random within 0.1 dB (-0.35, random ahead in 7 of 7).

**Files.** `bench/s2tok_partial.py` (the stride selector), `bench/wholescene_step0.py` (`P-1000-stride`, check-partial), `experiments/partial-update/run_G66_s2tok-partial-stride.sh`; raw outputs under `outputs/partial-update/G66/` (untracked).

---

## G44 - When the one server process dies, a warm standby brings every user's next update back in 0.9-1.7 s with no keyframe lost, against 12.6-13.4 s and 11-12 lost keyframes with a cold restart, for 4.3 GiB of GPU memory and no latency before the fault; the standby's median recovery is 1.303 s against cold's 12.995, 10.0x and 4 ms short of the registered 10x (meow4, RTX 5080)

**Question.**
Issue #42, fault tolerance.
G26 showed that splitting the server into processes adds no users and costs 4.5 GiB each; what the split buys is isolation, never measured. The one server process exits on a bug, an undecodable keyframe or an OOM, and every user it serves disconnects together. After such a fault, how long does each user wait for its next update with a new server started after the fault (cold restart), how much of that wait does a second server set up and warmed up beside the first remove (warm standby: Cuju's primary/backup, FaaS's warm pool), and what does the standby cost before the fault?
Registered in plan mode, approved 2026-12-09 as G34; renumbered G44 on 2026-12-15 (G34 taken by the live server's capacity, G36 by the driver recheck). Amended, approved before any timed run: 2026-12-15 (step 0.5, P4/P5 tied to the ramp, the run length 60 -> 90 s) and 2026-12-16 (the ramp's own threshold tied to its lowest point); the runner header carries the text.

**Setup.**
- Lane: exploratory; registration in the runner header (c339fee).
- `bench/capacity.py sweep --fault-at 20 --fault-rank 0 --recovery {cold,standby}` (88be601): the primary raises at user 0's first update released 20 s or more after go, after a fault line in every user's log, and exits 1. `cold`: once the primary's docker client exits, sweep starts a new server container, which sets up (torch, the models to the GPU), primes and warms up, then takes over. `standby`: a second server container, set up and warmed up beside the primary from the start, waits for a takeover file that sweep writes once the primary has exited. The process that takes over resumes from the users' logs: a user's next keyframe follows the last one handled, the keyframes released in between except the newest are dropped as outage, and its cached features are gone, so its first update primes again, as a joining user's does. Detection is the docker client's exit, not a heartbeat timeout.
- Server: G22's configuration (OptD with pinned frames, ViT-L depth, `--batch 1 --cache --bf16 --nosync --no-checkpointing --graphs --depth-bf16 --pinned-inputs`), compile off, time-slicing, one server.
- Load: N users at 1 Hz, phases evenly staggered, 3 warm-ups, 90 s, SLO p95 <= 1 s. N from step 0.5 (below): the ramp held 6 and 8 users (worst p95 0.1177 and 0.1176 s) and not 10 (5.77 s), so N* = 8 and **N = 5** (2/3 of N*, at most 10).
- Arms `cold` and `standby`, interleaved, 3 repeats each.
- Step 0 (2 users, 40 s, fault at 3 s): both arms through the bug checks; cold recovery 11.9 s, standby 1.0-1.1 s.
- Bug checks, exit 3 on failure, all passed: `probes/failover_check.py` in the image without a GPU (FAILOVER_OK); in every run the primary exited non-zero, every user has exactly one fault line, all at the same time, 20-21.5 s after go, every keyframe handled exactly once across the processes, every drop an outage drop released before the takeover, no update between the fault and the takeover, the primary silent after its fault and the replacement before its takeover, the resume line in the arm's role.
- **Environment: meow4, not the Ada.** RTX 5080 (16 GB, compute 12.0, driver 580.196.07), Ubuntu 26.04, Docker 29.10.1 with the GPU given by CDI (`DOCKER_GPUS="--device nvidia.com/gpu=all"`; that Docker rejects `--gpus all`), image `streamsplat:5d686e9-cu128` (sha256:8a8968aa...: the pinned environment with torch 2.7.1+cu128, torchvision 0.22.1, triton 3.3.1, sympy 1.14, typing-extensions 4.16, no xformers, whose 0.0.31 flash-attention kernel fails on this GPU; DINOv2 then runs PyTorch's attention). `reproduce.sh smoke` with that image: G8's quality on `car-shadow` and `judo`, 64 windows, max change **0.054 dB** from G8 (0 bitwise equal; registered gate 0.1 dB); `fast` 8.23 and `depthbf16` 8.56 updates/s back to back (the Ada: 11.64 and 15.71), ratio 1.04 against 1.35. Absolute numbers here are this machine's; the Ada with the pinned image is the planned second environment and has not run yet.
- Run 2026-12-15 18:29-18:57Z at c339fee (every `meta.json`), default clocks; step 0 2 runs, ramp 3 runs, timed 6 runs, none redone, `foreign_procs` empty in all. (The ramp's 6-user point ran at an earlier revision of the runner whose absolute 0.10 s threshold rejected it; the point itself is unchanged and the amended rule re-read it.)

**Command.**
```
STREAMSPLAT_IMAGE=streamsplat:5d686e9-cu128 DOCKER_GPUS="--device nvidia.com/gpu=all" \
  bash experiments/isolation/run_G44_failover.sh           # resumable; on the Ada, without the two variables
bash experiments/isolation/run_G44_failover.sh metrics   # re-derives outputs/isolation/G44/metrics.json
```

**Result.**

Step 0.5, the load ramp (no fault, 40 s each):

| N | holds | worst p95 (s) | GPU MiB max |
|---|---|---|---|
| 6 | yes | 0.1177 | 4450 |
| 8 | yes | 0.1176 | 4656 |
| 10 | no | 5.7681 | 4662 |

Capacity at 1 Hz on this machine is 8-9 users (8.6 updates/s saturated); p95 is flat at the 117 ms service time below it. P4's and P5's threshold: 1.5 x 0.1177 = 0.177 s.

Timed runs, 5 users, fault at 20 s, 3 repeats each:

| arm | users recovered | recovery median, min, max (s) | gap max (s) | outage drops, max per user | worst p95 before (s) | p95 after, max (s) | GPU MiB before the fault |
|---|---|---|---|---|---|---|---|
| `cold` | 15/15 | 12.995, 12.578, 13.402 | 14.085 | 12 | 0.118 | 0.118 | 4448 |
| `standby` | 15/15 | **1.303, 0.894, 1.726** | 1.810 | **0** | 0.117 | 0.117 | 8891 |

Where the time goes (mean over the 3 repeats):

| phase | `cold` (s) | `standby` (s) |
|---|---|---|
| detect: fault to the docker client's exit | 0.743 | 0.698 |
| start: `docker run` to the process | 0.208 | - |
| setup: torch, models to the GPU | 9.163 | - |
| warmup | 2.268 | - |
| handover: takeover file to the resume line | 0.000 | 0.002 |
| first update after the takeover | 0.204 | 0.204 |
| last user's first update after the takeover | 1.017 | 1.011 |

- **A cold restart costs every user 12.6-13.4 s**, in every repeat (medians 12.995, 12.996, 12.984 s): 0.7 s to notice, 0.2 s to start the container, **9.2 s of setup** (importing torch, loading the models), 2.3 s of warm-up, then the 5 users' first updates, 0.2 s each in turn. Each user loses 11-12 keyframes (one per second of outage, less the newest, which is served).
- **The standby takes over in 0.9-1.7 s and loses nothing**: 0.7 s to notice, then the same 0.2 s per user to prime again; no keyframe is dropped because the outage is shorter than the 1 s period, so at most one keyframe is pending and it is the newest.
- **Recovery is serial after both**: user k's recovery is the common part plus k x 0.204 s (standby 0.899, 1.101, 1.303, 1.504, 1.706 s), because each user's first update primes its cache again and the server serves them in turn. With N users the last one waits N x 0.2 s more than the first.
- **The standby costs memory, not latency**: before the fault, worst p95 0.117 s against 0.118 s, and 8891 against 4448 MiB on the GPU: **4.34 GiB, 2.0x**, a whole second server (weights, CUDA context and graphs; G26's per-process 4.5-4.6 GiB on the Ada). The server's memory is per process, not per user (37 MiB each, G11), so a standby doubles it at any N. Whether that is a real cost depends on the card: on one serving this system alone the memory was idle (G26: a second process adds no users), on a shared card it is taken from the other tenants, and an 8 GB card has no room for it.
- **Both arms are back at the unloaded latency after the takeover**: every user's p95 from 3 s after it is 0.117-0.118 s, the service time.

**Null.**
`cold`: the same fault, load and server with the recovery that needs no second process, interleaved with `standby` at every repeat.

**Against the predictions registered in the runner header.**
- P1 cold: every user's recovery 10-60 s; refuted if any user's is under 5 s: **holds** (12.578-13.402 s; none under 5 s).
- P2 standby: every user's recovery <= 2 s and <= 2 keyframes lost: **holds** (0.894-1.726 s; 0 lost).
- P3 the standby's median recovery <= 1/10 of cold's: **refuted** (1.303 s against 12.995 / 10 = 1.2995 s: 10.0x, 4 ms over). The miss is the serial re-priming, 0.204 s per user, which the standby pays as cold does; detection (0.70 s) and the median user's three primes (0.61 s) make its 1.30 s.
- P4 before the fault, the standby arm's worst p95 within 10 ms of cold's, both <= 1.5x the ramp's p95 at the chosen N (0.177 s), and 3.5-5.0 GiB added: **holds** (0.117 against 0.118 s; 4.34 GiB).
- P5 from 3 s after the takeover, every user's p95 <= 0.177 s in both arms: **holds** (0.117-0.118 s).

**Cost.**
28 min wall clock on meow4 (18:29-18:57Z; step 0 3 min, ramp 10 min, timed 14 min), after a 10 min smoke; the lab's own GPU, no charge. Building the `-cu128` image took three attempts (sympy and typing-extensions pins, then xformers).

**What it overturns.**
- Nothing measured before; this is the first measurement of what G26's split buys. Its 4.5 GiB per process is the price of a standby that turns a 13 s outage with 12 lost keyframes into a 1-2 s one with none.
- P3's 10x was almost exactly met and not beaten: the standby removes setup and warm-up (11.4 s of cold's 13.0) but keeps detection and the per-user re-prime. The next 1 s would come from keeping the standby's caches warm (replicating state, as Cuju does) or detecting the fault faster, not from more GPU.
- Not tested: a heartbeat timeout (a deployment adds its timeout to every number here); a whole-GPU fault (a standby on the same card does not survive it); a standby on another card; this experiment on the Ada with the pinned image (planned, the second environment).

---

## Refuted claims

| Claim | Refuted by | Note |
|---|---|---|
| Per-user VRAM is dominated by the user's own copy of the weights (plan prediction 2) | G1 | Holds at k = 2 (59% weights), fails at k = 8 (33%) and k = 16 (29%). |
| MPS serves at least one more user than time-slicing (plan prediction 1) | G2, G3, G6, G7 | Equal capacity in every setting: AnySplat 2 at k = 8 and 1 update/s (G2), 5 at k = 2 and 2 updates/s (G3); StreamSplat 4 at 1 update/s (G6), 1 at 3 updates/s (G7). |
| At k = 2, time-slicing tops out near one user's rate, 1 / 0.122 s = 8.2 updates/s (G3 P2) | G3 | Step 0 reached 10.06 updates/s with 4 users back to back. |
| The released StreamSplat clears 30 dB keyframe PSNR on DAVIS `bear`, from its mp4 outputs at 512x288 (G4 gate) | G4 | 27.51 dB. By the paper's protocol (256x256, tensors, val split), G8 gives 37.76 dB on val and 35.94 dB on `bear`. |
| One StreamSplat update (depth plus a keyframe pair) costs about 0.09 s on the RTX 6000 Ada (G5) | G5 | 0.190 s with compile, 0.198 s without; `forward_gaussians` alone is 0.152 s. |
| With StreamSplat at 1 update/s, the capacity limit moves from compute to memory, about 9-11 users (G6) | G6 | 4 users under both arms; compute-bound at about 4.7 updates/s, memory would allow about 12. |
| At 3 updates/s, a StreamSplat user leaves the GPU mostly idle, so MPS serves more users (G7) | G7 | 1 user under both arms; one user takes 55% of the GPU. |
| Batching the updates of 8 StreamSplat users into one call raises throughput about 2.5x, because batch 1 leaves the GPU 27-36% idle (G9 P1) | G9 | 0.92x (4.52 against 4.92 updates/s); a batch of 8 takes 8.7x as long, `forward_gaussians` alone 9.1x. |
| Batching one stage across users helps the small stages: DINO and both heads cost <= 0.6x per sample at batch 4, saving 5-15 ms per update (G10 P6) | G10 | DINO 0.93x, dynamic head 1.16x, upsamplers 1.25-1.46x; only the static head reaches 0.44x; 2.9 ms saved. |
| Running the depth stage and the pair stage on two CUDA streams overlaps 5-15% of their work (G10 P7) | G10 | -0.1% without priority, -0.6% with a high-priority depth stream. |
| Each extra StreamSplat sample in a batch adds 650-750 MiB of live activations in TF32 (G10 P8) | G10 | 381 MiB; G9's 1.0-1.2 GB per sample from nvidia-smi is mostly allocator reserve. |
| With the cache, bf16 autocast brings the Gaussian part of a batch-1 update to 0.55-0.75x TF32 (G12 P1) | G12 | 0.40x, faster than predicted; 0.33x at batch 4. |
| bf16 autocast costs StreamSplat at most 0.15 dB of keyframe PSNR on DAVIS val (G12 P3) | G12 | -0.18 dB (37.58 against 37.76); 4.3% of windows drop > 0.5 dB; novel-view PSNR -0.01 dB. |
| The RTX 6000 Ada ran StreamSplat about 5% slower on 2026-11-18 than on 2026-11-16 (G11, its control at 4.68 against G9's 4.92 updates/s) | G12 | The same configuration ran 3.4% faster 30 minutes after G11, with depth back at G9's 0.049 s; the speed varies within a day, cause untested. |
| Removing the host waits from the model calls raises back-to-back StreamSplat throughput 1-5% (G13 P2) | G13 | -2.4% at batch 1 (both runs below both control runs), +1.5% at batch 4 (within the control's spread); the 8 waits per cached update did go to 0. |
| Replaying the cached bf16 update as CUDA graphs raises back-to-back StreamSplat throughput 1.08-1.20x, about G10's idle share (G14 P1) | G14 | 1.052x at batch 1 (not refuted, below the range), 0.993x at batch 4 (refuted). |
| The CUDA graphs hold about 2 GB more VRAM in bf16 (G14 P2) | G14 | 0.2-0.5 GB at batch 1; 4.2 GB at batch 4, with graphs for batch sizes 1 to 4. |
| The fast StreamSplat server runs 7-9 updates/s back to back and serves 6 (5-8) users at 1 Hz, at 0.11-0.16 s p95 with 4 users (G15 estimates) | G15 | 11.53 updates/s, 10 users (11 not run), 0.090 s; all beyond the estimates in the favourable direction, no registered refutation criterion met. |
| The 1 Hz capacity is the largest N below the server's back-to-back throughput (G15's reading; G16 P6) | G16 | `fast` fails at 11 below its 11.64 updates/s (57/60 updates, p95 3.6 s) and `depthbf16` passes 15 below 15.71 in 1 of 2 repeats: capacity 10 and 14, one grid step below the rule in both arms, inside P6's tolerance; N passed up to about 0.89 of the rate. |
| `reproduce.sh` builds both images from a fresh public clone (G17 P2) | G17 | The TeX image's `tlmgr install` failed on a CTAN mirror; 208f59f ships the two `.sty` files instead; rerun as G18. |
| Removing the host waits gives 1.02x at batch 4 (G13 title and table) | G17 | A rounding error: the ratio of the means is 1.0147, so 1.01x, as G13's "+1.5%" says. |
| ViT-S depth moves <= 5% of DAVIS val windows' novel-frame PSNR down by more than 0.5 dB (G23 P3) | G23 | 6.8% (125 of 1,849) drop and 4.2% (77) gain; the mean change is -0.022 dB and ViT-B's share is 1.9%. |
| Streaming every update in `q8` costs at most one user of capacity (G20 P5) | G20 | `off` 15, `q8` 13 (`fp16` and `fp32` 13 too): from N = 14 every streaming arm's service is 71 ms against 64-65, in every format, with 1.5-2.2 ms of it serialization. |
| Every admitted user meets the 1 s SLO while elastic upgrades re-plan configurations at every join and leave (G27 P2) | G27 | Saturated `elastic` r1 failed at 1.000 s (r2 0.999 s): releases aligned on two slots per second, and measured service 9-10% above the table. |
| Worst p95 with re-planning at every join and leave: 0.04-0.20 s at the floors, 0.04-0.40 s with upgrades (G27 P4) | G27 | 0.38-0.88 s and 0.48-1.00 s: up to 20 releases at one instant, since joins at whole seconds and harmonic periods align every user's phase. |
| Without phase placement, worst p95 under elastic upgrades with joins spread at random over each 2 s is 0.70-1.05 s (G29 P4, reported) | G29 | 1.059-1.062 s; both runs failed the SLO (the replay gave 0.985 s). |
| Running the JPEG decode on its own thread keeps back-to-back StreamSplat at 0.97-1.02x pre-decoded frames (G30 P1) | G30 | 0.969x; with `--period 0` every release is at go, so the thread decodes ahead, yet its CPU time still slows the loop. |
| Decoding each keyframe in the GPU loop on the CPU keeps the worst p95 within 0.05 s of pre-decoded frames (G30 P4, reported) | G30 | 0.11-0.76 s against 0.07 at 11-13 users: the inline decode's p99 is 31 ms; on a thread the tail matches. |
| Capping the heavy user's process at 35% of the SMs costs 5-25% of the updates served with round-robin, and leaves the heavy user 2-5 updates/s against 4.5-5.5 (G31 P4) | G31 | 4.3% (15.1 against 15.8 /s); the heavy user got 5.1 /s under the cap and 5.8 under round-robin, all just outside in the cap's favour. |
| A warm standby's median recovery is at most 1/10 of a cold restart's (G44 P3) | G44 | 1.303 against 1.2995 s (10.0x): detection 0.7 s and 0.2 s per user to prime again are paid by both arms; only setup and warm-up (11.4 s) are saved |
| The live server's admission control admits only users it can serve: every admitted user meets the 1 s SLO with 30 offered (G34 P3) | G34 | 22 admitted in both repeats; 4 and 1 missed (worst p95 1.034 and 1.004 s). Its EWMA estimate fell to 38-40 ms at low load, against 45-46 ms at 20 users. |
| G16's baseline holds on this machine under driver 595.112.07: each arm within 5% of 11.64 and 15.71 updates/s back to back, capacity 10 (`fast`) and 14 (`depthbf16`) at 1 Hz (G36, registered as G34) | G36 | -13.9% and -13.7% (`depthbf16` -22.2% and -5.3% per repeat, r1 stalled in its last 6 updates); 10 and 14 fail in both repeats (served 9.5-9.6 and 13.5-13.8 updates/s). G16's own code is as slow (post-hoc), so the cause is the driver or the machine, not separated. |
| Under 15% overload, weights keep 6 premium users at weight 4 within the SLO at worst p95 0.16-0.24 s while 12 best-effort users absorb the overload (G32 title, P4) | G35 | The short tail came from ordering equal passes by rank with the premium users at ranks 0-5: simulated 0.219 s, against 0.807-0.824 s at ranks 12-17 or with ties by release; GPU re-run pending. |
| Elastic upgrades take the latency headroom, one saturated `elastic` run of two fails (1.000 s), so G27 P2 is refuted; and P4's `elastic` worst p95 0.48-1.00 s (G27) | G35 | Withdrawn until re-run: the `elastic` arm without `--phase` served releases back-filled from before a configuration change; admissions, qualities and the `floor` arm's latencies stand. |
| Without phase, elastic upgrades miss the SLO in 3 of 4 runs (`elastic` worst p95 0.918-1.062 s), and G29 P4's jitter `elastic` range is refuted at 1.059-1.062 s (G29) | G35 | Withdrawn until re-run, as for G27; replayed under the rule now, jitter `elastic` passes at 0.343 s. The other three arms' latencies stand. |
| With upgrades the light-load GPU is 25 points busier than at the floors (90.0 against 64.7%, busy share 0.91), and the `elastic` arms serve 3,556-3,558 and 2,935-2,937 updates, 2,915-2,917 with jitter (G27 P5, G29) | G35 | Withdrawn until re-run: the GPU time and the counts include back-filled releases, 1.0-3.4% of the updates in the replay. |
| Phase costs the elastic arms about 1% of their updates (2,891-2,902 against 2,915-2,935), the releases skipped when a re-placed user's next release moves later (G29) | G35 | The unphased counts include back-filled releases; replayed under the rule now, phase serves 0.4-2.4% more. |
| Every phase run meets the SLO, 8 of 8 (G29 P2) | G35 | Holds on p95, exit code and OOM only: no run checked that every release before its leave was served, and the replay leaves 1-2 releases at a leave in each jitter phase arm. |
| G27's elastic arms reconfigure users 133 times light and 148 saturated (G27) | G35 | Counts changes undone at the same instant, when a leave and a join coincide; 57 and 86 in the replay under the rule now. |
| Suspending a session lowers the allocator's allocated memory by its features' 24.3 ± 1 MiB (G39 P1) | G39 | 24.6-28.1 MiB, outside in 7 of 10: other users' updates move the allocator between the readings. The suspend reply (≤ 47 ms) and the resume (next result ≤ 0.93 s) hold. |
| Preempting the batch job keeps users' p95 within 25% of no batch job and their first result within 1-3 s (G39 P4) | G39 | p95 109.4 ms against 59.7 ms (1.83 x), first result 3.14 s median, up to 4.12 s; p50 57.3 against 54.9 ms. |
| StreamVGGT's released code runs at 0.85-2.1x v2's table 7 on the RTX 6000 Ada, with R2 and R3 holding (G37 P2) | G37 | R2 and R3 hold, but R2's fit at frame 10 is 0.76-0.89x table 7 in the 5 repeats (below 0.85 in 3) and at frame 1 0.83x in r5: faster than predicted; frame 40 is 1.00-1.04x. Table 7's own step from frame 5 to 10 explains a small part (its 5-40 line is 0.945x at frame 10); against that line our frame 10 is still 0.81-0.94x, and the rest was not explained. |
| `w50-392`'s peak at frame 200 is the resident set plus 5.5-6.5 GB (G37 P3) | G37 | Plus 7.44 GB in both repeats; its time held (1.17x table 8's 220 ms). The 392 arms keep every frame's outputs on the GPU, a likely source, not separated. |
| A trimmed StreamVGGT cache, once full, runs within 10% of the untrimmed fit at frame W + 2 (G37 P4) | G37 | 6 of 10 runs within; W = 4 at +13.4% and +11.0%, W = 9 r1 at -13.4%, W = 16 r1 at -12.0%; none beyond 25%. t(W) excludes the trim by definition; the trim costs 1.06-12.56 ms, 1.3-6.0% of t(W). |
| At 518x294, t(W) = a + b (W + 2) with a in 50-130 ms (G37 P5) | G37 | a = 49.8 ms from the two repeats' mean, 0.2 ms below; by repeat 46.9 ms in the quiet r2 (3.1 ms below) and 52.8 ms in r1, which includes the CPU-loaded `w4-294_r1`. b = 2.32-2.47 ms per frame and c(W), to the byte, held. |
| The untrimmed StreamVGGT run at 518x392, the authors' setting, reaches frame 200 at about 31 GB allocated, within the 48 GB card (plan `misty-painting-summit`, memory bound) | G37 | Both repeats ran out of memory at frame 192: 30.96 GB allocated at frame 191 (about 32 GB at frame 200 by extrapolation) and 50.17 GB reserved; why the reserve grew that far was not tested. |
| ReCoSplat, given no poses or focal, builds the better whole scene and is selected over S2Tok (G42/G43 P5-P7) | G43 | On 7 Mip-NeRF 360 photo streams: 13.9 dB against S2Tok's 16.7 dB from held-out views, and its late views gain 3 dB over its first chunk in 0 of 7 scenes. |
| S2Tok's 4000-token memory fills between fed frames 40 and 150 (G43 P1) | G43 | It filled in 2 of 7 Mip-NeRF 360 scenes, at frames 29-32; in the other 5 it ended at 1,856-3,205 tokens. |
| Raising S2Tok's memory to 16000 tokens adds 0.5-2 dB (G43 P5) | G43 | 0.0 dB at the median; +0.33 and +0.20 dB in the two scenes that reached 4000 tokens. |
| S2Tok with 4000 tokens fails to add 3 dB to its late views in 1-5 of 7 scenes (G43 P6) | G43 | It adds 3.05-5.60 dB in all 7, in fp32 and in bf16. |
| ReCoSplat holds 2-6 GB per user over 3 minutes at one chunk per second (G43 P3) | G43 | 8.8 GB with chunks of 8; 5.2 GB with chunks of 4. |
| S2Tok in fp32 (TF32) takes 1.2-1.8x its bf16 time; ReCoSplat in chunks of 4 has a one-stream bound of 3-6 users (G43 P1, P3) | G43 | 1.87x; 7 users. |
| Without a cap, the heavy tenant makes the light tenant's update 1.7-2.3x slower under both time-slicing and MPS, the two less than 0.15 apart (G41 P2) | G41 | 1.48x under time-slicing and 1.73-1.74x under MPS, 0.25-0.26 apart, on the RTX 6000 Ada fallback (the prediction was for the H200). |
| Under a 25% cap the heavy tenant keeps 0.3-0.6 of its rate alone (G41 P3) | G41 | 0.285; the light tenant's F under the 25% and 50% caps (1.41, 1.54) were inside their ranges. |
| MPS gives the pair 0.00-0.08 more normalised throughput than time-slicing, with S_ts 0.90-1.02 and S_mps 0.95-1.10 (G41 P4) | G41 | +0.113 and +0.119; S_ts 1.019-1.024, S_mps 1.132-1.143. |
| S2Tok's own Gaussians give each keyframe's camera direction within 10 degrees at the median and 20 at the 90th percentile on stump and bonsai (G49 H1) | G49 | Bonsai 2.2 / 4.1 degrees; stump 13.0 / 25.2, worse once its memory is full (13.2 / 28.6). The camera-based coverage game was not built. |
| The extra decode of a keyframe's 576 patches and the DLT cost at most 30 ms per update at a full memory (G49 H2) | G49 | 42.3 ms on stump, 45.3 ms on bonsai (p50 at a full memory). |
| Standing still, S2Tok's scene memory grows by under 2% of the first photo's tokens over 60 photos (G50 H2) | G50 | Bonsai +0.0%, stump +12.0% (576 to 645 tokens, all in the first 8 photos, 1.7 points of the scan meter); the rule fired on neither. |
| An S2Tok update's fixed cost on the live path (the frame's own pass, the intercept against the memory cap) is 51-62 ms (G54 prediction) | G54 | 37.5 ms; 32.1 us per token above it (448x252, back to back). |
| Choosing S2Tok's k active tokens by the admission head's attention beats choosing them at random, by a paired median of at least 0.1 dB (G55 H2) | G55 | Random wins by 0.38 dB (attn ahead in 3 of 7); attn beats the newest k by 1.15 dB. |
| Attention takes 30-64 ms of an S2Tok update at a full memory (G59 prediction, from the plan) | G59 | 21.5 ms of 157.0 (14% of the GPU time against 27% of the FLOPs). |
| S2Tok's capacity with the partial update lies within 1 of step 0's P = 11 (G56 H2) | G56 | At least 13 (the grid's top edge); the service time grew 4% under load, not the 12% P assumed. |
| Refreshing S2Tok's active tokens in round robin matches random selection within 0.1 dB (G60 H1) | G60 | Round robin trails random by 2.12 dB (paired median, random ahead in 6 of 7) and fails G55's gate. |
| One StreamVGGT user's update time predicts the live capacity within 1 user, P = floor(0.89 / (1.12 t)) (G63 H1) | G63 | P = 9 from 85.5 ms, capacity 11: the service time did not grow under load (1.00 t). |
| One CUT3R user's update time predicts the live capacity within 1 user (G64 H1) | G64 | P = 17 from 44.2 ms, capacity 24: the service time fell under load to 0.92 t. |
| The novelty gate passes CUT3R at twice its capacity with users holding still half the time (G64 H2) | G64 | Both repeats fail at 48 users; after the queue starts dropping, nothing is gated (0.0 from 60 s on). |
| CUT3R's state branch is 20-30% of an update and the encoder 40-50% of the GPU time (G65 predictions) | G65 | 18% (8.7 of 48.1 ms) and 27%; a third of the update is the GPU idle. |
| Spreading S2Tok's active tokens evenly (stride) matches random selection within 0.1 dB (G66 H1) | G66 | Stride trails random by 0.35 dB (random ahead in 7 of 7) but beats round robin by 1.33 dB. |
