#!/usr/bin/env python
"""Capacity probe (LOG.md G1-G9): N users share one GPU, each a separate process with its own model copy,
or (--batch, streamsplat only) all N users served by one process that batches their pending updates.

  user   : load the model, then every --period s run one update; one JSONL line per update.
           anysplat: reconstruct the latest --k frames.
           streamsplat: estimate depth for the next keyframe, then predict Gaussians for the (previous, next) pair.
  server : streamsplat with one model for --n users on the same release schedules as user; each step takes the
           pending updates (at most one per user), oldest release first (--policy fifo) or round-robin over the
           users (--policy rr), up to --batch, and runs them as one batch. --heavy-period gives rank 0 its own period.
  sweep  : wait until the 1-minute load average is below $LOAD_MAX (default 8; exit 1 after $LOAD_WAIT_S, default
           3600 s), refuse to run unless the GPU is free, optionally start a user-level MPS daemon, spawn --n users
           (or one server), sample nvidia-smi every 0.5 s, then write summary.json (with /proc/loadavg before any
           container, at go and at the end) into a fresh --run-dir.

The sweep itself only needs the stdlib. anysplat users run on the host with ENV_PY; each streamsplat user is
its own container from STREAMSPLAT_IMAGE (--pid=host, so nvidia-smi on the host sees the user's own PID).
"""
import argparse, hashlib, json, math, os, random, shutil, subprocess, sys, tempfile, threading, time
from pathlib import Path

HOME = Path.home()
REPO = Path(__file__).resolve().parent.parent
ANYSPLAT = Path(os.environ.get("ANYSPLAT_DIR", REPO / "third_party/AnySplat"))  # @ 5f5e208, read only
ENV_PY = Path(os.environ.get("ANYSPLAT_PY", REPO / "third_party/envs/anysplat/bin/python"))  # torch 2.2.0+cu121
HF_REPO, HF_REV = "lhjiang/anysplat", "d2e8c343672646041ad4ea518184968f94362f01"
VIDEO = Path(os.environ.get("CAPACITY_VIDEO", REPO / "third_party/data/kitti360/kitti360.mp4"))  # 64 real frames, 448x336
SIZE = 448
STREAMSPLAT = (REPO / "third_party/StreamSplat").resolve()  # @ 5d686e9, untracked: the repository has no license
STREAMSPLAT_IMAGE = os.environ.get("STREAMSPLAT_IMAGE", "streamsplat:5d686e9")  # docker/streamsplat/Dockerfile
# how a container gets the GPU: "--gpus all" (the Ada); Docker 29.10 on meow4 rejects that form, so there
# DOCKER_GPUS="--device nvidia.com/gpu=all" (CDI). An environment setting, not a parameter of any experiment.
DOCKER_GPUS = os.environ.get("DOCKER_GPUS", "--gpus all").split()
TORCH_HUB = HOME / ".cache/torch"                            # holds dinov2_vitb14_reg4 and vgg16, so users run offline


def load_frames(path):
    """All frames as uint8 [F, 3, 448, 448], resized and centre-cropped like AnySplat's process_image."""
    import imageio.v2 as iio, numpy as np, torch
    from PIL import Image
    out = []
    for array in iio.get_reader(path):
        image = Image.fromarray(array).convert("RGB")
        scale = SIZE / min(image.size)
        image = image.resize((int(image.width * scale), int(image.height * scale)))
        left, top = (image.width - SIZE) // 2, (image.height - SIZE) // 2
        image = image.crop((left, top, left + SIZE, top + SIZE))
        out.append(torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1))
    return torch.stack(out)


def tensor_bytes(*modules):
    return sum(tensor.numel() * tensor.element_size()
               for module in modules for tensor in [*module.parameters(), *module.buffers()])


def setup_anysplat(args):
    """Returns (step, weight_bytes); step(update) runs one update and returns the fields it adds to the log."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    sys.path.insert(0, str(ANYSPLAT))
    import torch
    from src.model.model.anysplat import AnySplat
    frames = load_frames(args.video)
    model = AnySplat.from_pretrained(HF_REPO, revision=HF_REV).cuda().eval()
    for param in model.parameters():
        param.requires_grad = False
    windows = len(frames) - args.k + 1
    assert windows > 0, f"clip has {len(frames)} frames, fewer than k={args.k}"

    def step(update):
        first = (args.rank * 7 + update) % windows  # each user at its own place in the clip
        batch = frames[first:first + args.k].cuda().float().div_(255).unsqueeze(0)  # [1, k, 3, 448, 448] in [0, 1]
        gaussians, _ = model.inference(batch)
        torch.cuda.synchronize()
        return {"gaussians": gaussians.means.shape[1]}

    return step, tensor_bytes(model)


def load_streamsplat(compile_model, device="cuda", checkpointing=True):
    """StreamSplat's inference model with its released weights, loaded as splat_inference.py does, plus the check
    that its strict=False load hides: no unexpected key, and missing keys only in the DINO condition encoder.
    checkpointing=False turns off the training option that runs every encoder and decoder block through
    torch.utils.checkpoint, which reads the CUDA RNG state even under no_grad and so cannot be in a CUDA graph."""
    import torch
    from safetensors.torch import load_file
    from configs.options_inference import Options
    from model.splat_model_inference import SplatModel
    torch.set_float32_matmul_precision("high")
    opt = Options()
    opt.input_frames, opt.output_frames, opt.epoch, opt.compile = 1, 2, 0, compile_model
    opt.checkpointing = checkpointing
    if (opt.image_height, opt.image_width) != (288, 512):  # raise, not assert: --nosync servers run under python -O
        raise ValueError(f"unexpected model resolution {(opt.image_height, opt.image_width)}")
    model = SplatModel(opt).to(device)
    remapped = {}
    for key, value in load_file(str(STREAMSPLAT / "checkpoints/streamsplat.safetensors"), device=device).items():
        if "_orig_mod." in key and not compile_model:
            key = key.replace("_orig_mod.", "")
        if "_orig_mod." not in key and compile_model:
            key = key.replace("model.", "model._orig_mod.", 1)
        remapped[key] = value
    missing, unexpected = model.load_state_dict(remapped, strict=False)
    if unexpected or [key for key in missing if "condition_encoder" not in key]:
        raise ValueError(f"checkpoint mismatch: missing {missing}, unexpected {unexpected}")
    return model.eval(), opt


def load_streamsplat_inputs(args):
    """StreamSplat, its depth model, and every clip frame resized on the CPU for both."""
    sys.path.insert(0, str(STREAMSPLAT))
    import imageio.v2 as iio, numpy as np, torch
    from PIL import Image
    from model.depth_wrapper import DepthAnythingWrapper
    model, opt = load_streamsplat(args.compile, checkpointing=getattr(args, "checkpointing", True))
    # --depth-model (G23): the Depth Anything V2 size; the released config's is vitl
    depth_model = DepthAnythingWrapper(getattr(args, "depth_model", None) or opt.depth_model_name).to("cuda")
    height, width = opt.image_height, opt.image_width
    model_inputs, depth_inputs = [], []
    for array in iio.get_reader(args.video):
        image = Image.fromarray(array).convert("RGB")
        model_inputs.append(torch.from_numpy(np.asarray(image.resize((width, height), Image.BILINEAR)).copy()).permute(2, 0, 1))
        scale = 518 / min(image.size)
        shorter = image.resize((int(image.width * scale), int(image.height * scale)), Image.BILINEAR)
        depth_size = (round(shorter.width / 14) * 14, round(shorter.height / 14) * 14)
        depth_inputs.append(torch.from_numpy(np.asarray(shorter.resize(depth_size, Image.BILINEAR)).copy()).permute(2, 0, 1))
    return model, depth_model, height, width, model_inputs, depth_inputs


def setup_streamsplat(args):
    """Returns (step, weight_bytes). One update = one new keyframe: Depth Anything V2 depth for it, prepared as
    preprocess_depth_davis.py does (un-normalised RGB at shorter side 518, min-max to uint8), then Gaussians for
    the (previous, new) keyframe pair as splat_inference.py prepares it. Frames are resized on the CPU at load time,
    like AnySplat's; service time is upload plus GPU work. Each user walks the clip from its own offset."""
    import torch, torch.nn.functional as functional
    model, depth_model, height, width, model_inputs, depth_inputs = load_streamsplat_inputs(args)
    previous, consumed = None, 0
    times = torch.tensor([[0.0, 1.0]], device="cuda")

    def keyframe(index):
        rgb = model_inputs[index].cuda().float().div_(255)  # [3, H, W]
        disparity = depth_model(depth_inputs[index].cuda().float().div_(255).unsqueeze(0))  # [1, h, w]
        disparity = functional.interpolate(disparity[:, None], size=(height, width), mode="bilinear", align_corners=True)[0]
        disparity = ((disparity - disparity.min()) / (disparity.max() - disparity.min() + 1e-8) * 255).floor()
        return rgb, disparity  # [3, H, W], [1, H, W] in 0..255

    def step(update):
        nonlocal previous, consumed
        with torch.no_grad():
            if previous is None:
                previous = keyframe((args.rank * 7 + consumed) % len(model_inputs))
                consumed += 1
            depth_start = time.time()
            current = keyframe((args.rank * 7 + consumed) % len(model_inputs))
            torch.cuda.synchronize()
            depth_seconds = time.time() - depth_start
            consumed += 1
            frames = torch.stack([previous[0], current[0]]).unsqueeze(0)  # [1, 2, 3, H, W]
            depths = torch.stack([previous[1], current[1]]).unsqueeze(0)  # [1, 2, 1, H, W]
            depths = (depths - depths.min()) / (depths.max() - depths.min() + 1e-8)
            output = model.forward_gaussians(frames, depths, times)
            torch.cuda.synchronize()
        previous = current
        return {"gaussians": output["pred_gs"]["xyz"].shape[1], "service_depth": depth_seconds}

    return step, tensor_bytes(model, depth_model)


def upload_keyframes(inputs, indices, pinned=False):
    """inputs as load_streamsplat_inputs returns them; the listed clip frames on the GPU as one batch: RGB in [0, 1]
    [B, 3, H, W] for the model, and the depth model's uint8 pixels [B, 3, h, w]. pinned (--pinned-inputs, G22): the
    frames are in page-locked memory and each is copied by DMA, then stacked on the GPU; the values are the same."""
    import torch
    _, _, _, _, model_inputs, depth_inputs = inputs
    if pinned:
        rgb = torch.stack([model_inputs[index].cuda(non_blocking=True) for index in indices]).float().div_(255)
        return rgb, torch.stack([depth_inputs[index].cuda(non_blocking=True) for index in indices])
    rgb = torch.stack([model_inputs[index] for index in indices]).cuda().float().div_(255)
    return rgb, torch.stack([depth_inputs[index] for index in indices]).cuda()


def jpeg_depth_size(height, width):
    """G30: the depth model's input size for a height x width keyframe, as load_streamsplat_inputs sizes it (shorter
    side 518, both sides rounded to a multiple of 14): (h, w)."""
    scale = 518 / min(height, width)
    return round(height * scale / 14) * 14, round(width * scale / 14) * 14


def decode_keyframe(data, depth_hw, device):
    """G30: one uploaded JPEG (uint8 bytes) to the model's uint8 pixels [3, H, W] and the depth model's [3, h, w],
    decoded and resized on device ("cpu" or "cuda"); bilinear, as load_streamsplat_inputs resizes."""
    import torch, torch.nn.functional as functional
    from torchvision.io import decode_jpeg
    rgb = decode_jpeg(data, device=device)
    pixels = functional.interpolate(rgb[None].float(), size=depth_hw, mode="bilinear", align_corners=False)[0]
    return rgb, pixels.round_().clamp_(0, 255).to(torch.uint8)


def disparity_of(inputs, pixels, bf16=False):
    """Depth Anything disparity for upload_keyframes' pixels, at the model's size, min-maxed to 0..255 per frame:
    [B, 1, H, W]. Waits on nothing, so a CUDA graph can hold it. bf16 (--depth-bf16, G16) runs the depth model
    alone under bf16 autocast, with no cast cache so a graph can hold it too; the rest stays fp32."""
    import torch, torch.nn.functional as functional
    _, depth_model, height, width, _, _ = inputs
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16, cache_enabled=False):
        disparity = depth_model(pixels.float().div_(255))  # [B, h, w]
    disparity = disparity.float()
    disparity = functional.interpolate(disparity[:, None], size=(height, width), mode="bilinear", align_corners=True)
    low, high = disparity.amin(dim=(1, 2, 3), keepdim=True), disparity.amax(dim=(1, 2, 3), keepdim=True)
    return ((disparity - low) / (high - low + 1e-8) * 255).floor()


def streamsplat_keyframes(inputs, indices, bf16=False):
    """RGB in [0, 1] and Depth Anything disparity min-maxed to 0..255 per frame, for the listed clip frames, as one
    batch: [B, 3, H, W], [B, 1, H, W]."""
    rgb, pixels = upload_keyframes(inputs, indices)
    return rgb, disparity_of(inputs, pixels, bf16)


def per_frame_depth(disparity):
    """[B, 1, H, W] disparity in 0..255 to [0, 1], each frame by its own min-max. It equals the server's pair
    min-max whenever every frame spans exactly 0..255, which probes/streamsplat_cache_equivalence.py checks."""
    low, high = disparity.amin(dim=(1, 2, 3), keepdim=True), disparity.amax(dim=(1, 2, 3), keepdim=True)
    return (disparity - low) / (high - low + 1e-8)


def batch_of(rows):
    """Per-user feature dicts (leading dim 1, nested dicts allowed) to one batch, in order."""
    import torch
    if len(rows) == 1:
        return rows[0]
    return {key: batch_of([row[key] for row in rows]) if isinstance(value, dict) else torch.cat([row[key] for row in rows])
            for key, value in rows[0].items()}


def row_of(features, slot, copy):
    """One user's slice of a batch of feature dicts; copied when other users' rows would otherwise stay alive."""
    import torch
    return {key: row_of(value, slot, copy) if isinstance(value, dict) else
            (value[slot:slot + 1].clone() if copy else value[slot:slot + 1]) if isinstance(value, torch.Tensor) else value
            for key, value in features.items()}


def model_context(args):
    """The context the batching server's StreamSplat model calls run in: bf16 autocast with --bf16 (C2 of G10's
    plan), and with --nosync (C3) CUDA as the default device, so the tensors the model builds with factory functions
    start on the GPU instead of being copied there with a host wait. The depth model never runs in it. With
    --graphs (C4) autocast keeps no cast cache, as CUDA graph capture requires."""
    import contextlib, torch
    stack = contextlib.ExitStack()
    stack.enter_context(torch.autocast("cuda", dtype=torch.bfloat16, enabled=getattr(args, "bf16", False),
                                       cache_enabled=not getattr(args, "graphs", False)))
    if getattr(args, "nosync", False):
        stack.enter_context(torch.device("cuda"))
    return stack


def user_plan(args):
    """[(depth model, period in s)] per rank: --plan's JSON list of {"depth_model", "period"} (G25), else every user
    with --depth-model and --period."""
    if getattr(args, "plan", None):
        plan = [(entry["depth_model"], float(entry["period"])) for entry in json.loads(Path(args.plan).read_text())]
        if len(plan) != args.n:
            raise ValueError(f"--plan lists {len(plan)} users, --n is {args.n}")
        return plan
    plan = [(getattr(args, "depth_model", "vitl"), args.period)] * args.n
    if getattr(args, "heavy_period", 0.0) and plan:  # G21: rank 0 is the heavy user
        plan[0] = (plan[0][0], args.heavy_period)
    return plan


def setup_streamsplat_server(args):
    """Returns (step, weight_bytes); step(ranks) runs one update for each listed user as one batch and returns
    (fields, pred_gs). The same update as setup_streamsplat's, with every min-max taken per sample, since a
    batch-wide one would let users change each other's inputs. With --cache (C1 of G10's plan, the paper's
    Algorithm 2) each user keeps its previous keyframe's one-frame features, so an update encodes only the new
    keyframe and then runs the pair stage (bench/streamsplat_stages.py). The model calls run in model_context."""
    import torch
    plan = user_plan(args)
    models = sorted({name for name, _ in plan})
    inputs = load_streamsplat_inputs(argparse.Namespace(**{**vars(args), "depth_model": models[0]}))
    model, depth_model, _, _, model_inputs, _ = inputs
    upload = getattr(args, "upload", "orig")
    if upload != "orig":  # G30: every keyframe arrives as a JPEG of the model's 512x288 frame (issue #20)
        from torchvision.io import encode_jpeg
        jpegs = [encode_jpeg(frame.contiguous(), quality=args.jpeg_quality) for frame in model_inputs]
        depth_hw = jpeg_depth_size(*model_inputs[0].shape[1:])
        decoded = [decode_keyframe(data, depth_hw, "cpu") for data in jpegs]  # what every arm's pixels are
        inputs[4][:] = [rgb for rgb, _ in decoded]
        inputs[5][:] = [pixels for _, pixels in decoded]
        if upload in ("cpu", "thread"):  # page-locked staging buffers the decoded frame is copied into, as G22's
            import torch as _torch
            stage = [_torch.empty_like(decoded[0][0]).pin_memory(), _torch.empty_like(decoded[0][1]).pin_memory()]
        from concurrent.futures import Future
        ready, base, going = {}, [0] * args.n, []  # --upload thread: (rank, j) -> Future of the decoded frame
    pinned = getattr(args, "pinned_inputs", False)
    if pinned:  # G22: the clip's frames in page-locked memory, as a server would receive them into pinned buffers
        for frames in inputs[4:6]:
            frames[:] = [frame.pin_memory() for frame in frames]
    by_model = {models[0]: inputs}  # G25: one depth model per name the plan uses, sharing the frames and StreamSplat
    if len(models) > 1:
        if args.batch != 1:
            raise ValueError("a plan with several depth models needs --batch 1")
        from model.depth_wrapper import DepthAnythingWrapper
        for name in models[1:]:
            by_model[name] = (model, DepthAnythingWrapper(name).to("cuda"), *inputs[2:])
    rank_inputs = [by_model[name] for name, _ in plan]
    previous, consumed = [None] * args.n, [0] * args.n
    times = torch.tensor([[0.0, 1.0]], device="cuda")
    depth_bf16 = getattr(args, "depth_bf16", False)
    if getattr(args, "cache", False):
        import streamsplat_stages
        predictor = streamsplat_stages.predictor_of(model)

    def keyframes(indices, rank=0):
        return streamsplat_keyframes(rank_inputs[rank], indices, depth_bf16)

    def clip_index(rank):
        return (rank * 7 + consumed[rank]) % len(model_inputs)

    depths = {name: (lambda pixels, name=name: disparity_of(by_model[name], pixels, depth_bf16)) for name in by_model}

    def update(rgb, disparity, previous_features):
        with model_context(args):
            features = streamsplat_stages.encode_frames(predictor, rgb, per_frame_depth(disparity))
            return features, streamsplat_stages.pair_stage(predictor, previous_features, features)

    graphs = getattr(args, "graphs", False)
    if graphs:  # C4: one graph per batch size for each stage, recorded on first use, one shared memory pool
        pool = torch.cuda.graph_pool_handle()
        depths = {name: streamsplat_stages.Graphed(fn, pool) for name, fn in depths.items()}
        update = streamsplat_stages.Graphed(update, pool)

    def cached_step(ranks):
        """pred_gs is valid until the next step; with --graphs it is the graph's own buffer."""
        with torch.no_grad():
            unprimed = [rank for rank in ranks if previous[rank] is None]
            if unprimed:
                rgb, disparity = keyframes([clip_index(rank) for rank in unprimed], unprimed[0])  # one model per batch
                with model_context(args):
                    features = streamsplat_stages.encode_frames(predictor, rgb, per_frame_depth(disparity))
                for slot, rank in enumerate(unprimed):
                    previous[rank] = row_of(features, slot, len(unprimed) > 1)
                    consumed[rank] += 1
            depth_start = time.time()
            decode_seconds = None
            if upload in ("orig", "pre"):
                rgb, pixels = upload_keyframes(inputs, [clip_index(rank) for rank in ranks], pinned)
            elif upload == "gpu":  # nvJPEG on the GPU, resize there; only the compressed bytes cross PCIe
                rgb, pixels = decode_keyframe(jpegs[clip_index(ranks[0])], depth_hw, "cuda")
                rgb, pixels = rgb[None].float().div_(255), pixels[None]
            else:  # cpu: decode here, in the GPU loop; thread: take the decode the release started (wait if unfinished)
                rank = ranks[0]
                begin = time.time()
                if upload == "thread" and going:  # before go (first keyframes, warm-ups) no thread decodes
                    index, frame = ready.setdefault((rank, consumed[rank] - base[rank]), Future()).result()
                    if index != clip_index(rank):  # the thread decoded another frame than this update takes: a bug
                        raise RuntimeError(f"user {rank}: decoded clip frame {index}, the update takes {clip_index(rank)}")
                else:
                    frame = decode_keyframe(jpegs[clip_index(rank)], depth_hw, "cpu")
                decode_seconds = time.time() - begin
                stage[0].copy_(frame[0])
                stage[1].copy_(frame[1])
                rgb = stage[0].cuda(non_blocking=True)[None].float().div_(255)
                pixels = stage[1].cuda(non_blocking=True)[None]
            disparity = depths[plan[ranks[0]][0]](pixels)  # batch 1 when the plan mixes models
            torch.cuda.synchronize()
            depth_seconds = time.time() - depth_start
            features, pred_gs = update(rgb, disparity, batch_of([previous[rank] for rank in ranks]))
            torch.cuda.synchronize()
        for slot, rank in enumerate(ranks):  # a graph's buffers are overwritten by its next replay, so always copy
            previous[rank] = row_of(features, slot, graphs or len(ranks) > 1)
            consumed[rank] += 1
        return {"gaussians": pred_gs["xyz"].shape[1], "service_depth": depth_seconds,
                **({"service_decode": decode_seconds} if upload != "orig" else {})}, pred_gs

    def step(ranks):
        with torch.no_grad():
            unprimed = [rank for rank in ranks if previous[rank] is None]
            if unprimed:
                rgb, disparity = keyframes([clip_index(rank) for rank in unprimed])
                for slot, rank in enumerate(unprimed):
                    previous[rank] = (rgb[slot], disparity[slot])
                    consumed[rank] += 1
            depth_start = time.time()
            rgb, disparity = keyframes([clip_index(rank) for rank in ranks])
            torch.cuda.synchronize()
            depth_seconds = time.time() - depth_start
            frames = torch.stack([torch.stack([previous[rank][0], rgb[slot]]) for slot, rank in enumerate(ranks)])  # [B, 2, 3, H, W]
            depths = torch.stack([torch.stack([previous[rank][1], disparity[slot]]) for slot, rank in enumerate(ranks)])  # [B, 2, 1, H, W]
            low, high = depths.amin(dim=(1, 2, 3, 4), keepdim=True), depths.amax(dim=(1, 2, 3, 4), keepdim=True)
            depths = (depths - low) / (high - low + 1e-8)
            with model_context(args):
                output = model.forward_gaussians(frames, depths, times.expand(len(ranks), 2))  # cond_times is unused upstream
            torch.cuda.synchronize()
        for slot, rank in enumerate(ranks):
            previous[rank] = (rgb[slot], disparity[slot])
            consumed[rank] += 1
        return {"gaussians": output["pred_gs"]["xyz"].shape[1], "service_depth": depth_seconds}, output["pred_gs"]

    def skip(rank, count):  # --latest-wins (G19): the user's next update takes the keyframe count clip frames later
        consumed[rank] += count

    def forget(rank):  # G44: a process that takes a user over holds none of its features; the next update primes again
        previous[rank] = None

    def mark_go():  # --upload thread: update j of a user after go takes clip frame (rank * 7 + base + j)
        base[:] = consumed[:]
        going.append(True)

    def prefetch(rank, j):  # --upload thread: decode update j's keyframe now (called at its release)
        index = (rank * 7 + base[rank] + j) % len(model_inputs)
        ready.setdefault((rank, j), Future()).set_result((index, decode_keyframe(jpegs[index], depth_hw, "cpu")))

    chosen = cached_step if getattr(args, "cache", False) else step
    chosen.skip, chosen.forget = skip, forget
    if upload == "thread":
        chosen.mark_go, chosen.prefetch = mark_go, prefetch
    return chosen, tensor_bytes(model, *[entry[1] for entry in by_model.values()])


class Streamer:
    """--stream (G20): a WebSocket server on 127.0.0.1:port in its own thread, one connection per user at /user/<rank>,
    and the viewers' process (bench/stream_client.py) in the same container. send() hands an encoded update to the
    user's connection and returns at once; close() sends the end of stream and waits for the viewers to finish."""

    def __init__(self, n, port, run, record):
        import asyncio, websockets
        self.n, self.loop, self.queues, self.connected = n, asyncio.new_event_loop(), {}, threading.Event()
        started = threading.Event()

        async def handler(socket):
            rank = int(socket.path.rsplit("/", 1)[1])
            queue = self.queues[rank] = asyncio.Queue()
            if len(self.queues) == n:
                self.connected.set()
            while (message := await queue.get()) is not None:
                await socket.send(message)

        async def start():
            self.server = await websockets.serve(handler, "127.0.0.1", port, max_size=None, compression=None,
                                                 ping_interval=None)
            started.set()

        def run_loop():
            asyncio.set_event_loop(self.loop)
            self.loop.run_until_complete(start())
            self.loop.run_forever()

        threading.Thread(target=run_loop, daemon=True).start()
        started.wait()
        self.viewers = subprocess.Popen([sys.executable, str(Path(__file__).with_name("stream_client.py")), "--port", str(port),
                                         "--n", str(n), "--out", str(Path(run, "recv.jsonl")), "--record", str(record),
                                         "--record-dir", str(Path(run, "record"))])
        if not self.connected.wait(120):
            raise RuntimeError("the viewers did not connect")

    def send(self, rank, message):
        self.loop.call_soon_threadsafe(self.queues[rank].put_nowait, message)

    def close(self):
        for rank in range(self.n):
            self.send(rank, None)
        self.viewers.wait(timeout=300)

        async def shutdown():
            self.server.close()
            await self.server.wait_closed()

        import asyncio
        asyncio.run_coroutine_threadsafe(shutdown(), self.loop).result(30)
        self.loop.call_soon_threadsafe(self.loop.stop)


def user_period(args, rank):
    return user_plan(args)[rank][1]


def server_of(args, rank):
    """The server process that serves rank: rank % --servers (G26), or with --split heavy the heavy user (rank 0)
    alone on server 1 and every other user on server 0 (G31)."""
    if getattr(args, "split", "mod") == "heavy":
        return 1 if rank == 0 else 0
    return rank % getattr(args, "servers", 1)


def order_pending(pending, release, policy, last_served, n):
    """The released ranks in the order a server step takes them: oldest release first under fifo; under rr, the
    ranks after the last one served, wrapping around."""
    if policy == "rr":
        return sorted(pending, key=lambda rank: (rank - last_served - 1) % n)
    return sorted(pending, key=release)


class Stride:
    """G32's --policy wfq: weighted fair sharing by stride scheduling (Waldspurger and Weihl 1995; Linux CFS's
    vruntime is the same idea). Each user has a pass; a step takes the released user with the lowest pass, the one
    with the oldest release on a tie, and serving a user advances its pass by 1 / weight, so backlogged users are
    served in proportion to their weights. A user whose updates were all served and who releases again starts from
    the pass of the last update served, so being idle earns no credit for a later burst."""

    def __init__(self, weights):
        self.weights, self.passes, self.virtual, self.waiting = weights, [0.0] * len(weights), 0.0, set()

    def order(self, released, release):
        """released: the ranks with an update waiting; release(rank): when its oldest waiting update was released."""
        for rank in released:
            if rank not in self.waiting:
                self.passes[rank] = max(self.passes[rank], self.virtual)
        self.waiting = set(released)
        return sorted(released, key=lambda rank: (self.passes[rank], release(rank), rank))

    def served(self, rank):
        self.virtual = self.passes[rank]
        self.passes[rank] += 1 / self.weights[rank]


WEIGHT_MIN, WEIGHT_MAX = 0.1, 100.0


def weight_ok(text):
    """A G32 weight is a number in [0.1, 100]: an inf weight never advances its user's pass, 0 cannot divide it."""
    try:
        return WEIGHT_MIN <= float(text) <= WEIGHT_MAX  # false for nan
    except ValueError:
        return False


def user_weights(args):
    """--weights as a list of floats, one per user; every user 1 without it."""
    return [float(weight) for weight in args.weights.split(",")] if getattr(args, "weights", "") else [1.0] * args.n


def serve(args):
    """One process, --n users: the release schedule, termination and log lines of user, for every user at once.
    G19 adds two switches; with neither, the loop is G16's.
      --admission  : a user joins at its first release; the server admits it only if (admitted + 1) / period
                     <= --admission-margin x the throughput it measures (updates/s, from the median warm-up update,
                     then an EWMA of each update's service), else rejects it for the whole run.
      --latest-wins: when a user is served, the keyframes released before its newest one are dropped unserved
                     and the update takes the newest one, paired with the last served keyframe.
    G44 adds --fault-at and three roles (--role, which sweep --recovery sets):
      primary: as above. With --fault-at S, the step that would serve --fault-rank's first keyframe released S s or
               more after go raises instead, as an update that meets a bug or an undecodable keyframe would, after
               a fault line in every user's log; the process exits 1 and all its users lose service.
      standby: sets up and warms up beside the primary, writes its PID to ready.standby, then waits for the takeover
               file, writing nothing to the users' logs before it; takeover {"at": null} means no fault: it exits.
      restart: started by sweep once the primary has died; sets up, warms up and takes over at once.
    A process that takes over resumes from the users' logs: a user's next keyframe follows the last one served or
    dropped, the keyframes released in between except the newest are dropped as outage, and the user's cached
    features are forgotten, so its first update primes again, as a joining user's does."""
    t_process = time.time()  # G44: before torch is imported
    import torch
    servers, index = getattr(args, "servers", 1), getattr(args, "server_index", 0)
    own = [rank for rank in range(args.n) if server_of(args, rank) == index]  # G26, G31: this server's users
    role = getattr(args, "role", "primary")
    fault_at, fault_rank = getattr(args, "fault_at", 0.0), getattr(args, "fault_rank", 0)
    # G44: a standby or restart opens the users' logs to append only when it takes over
    outs = {rank: open(Path(args.out, f"user{rank}.jsonl"), "w") for rank in own} if role == "primary" else {}
    admission, latest_wins = getattr(args, "admission", False), getattr(args, "latest_wins", False)
    stream = getattr(args, "stream", "off")
    if stream != "off":
        import update_format
    policy = getattr(args, "policy", "fifo")

    def emit(rank, **fields):
        outs[rank].write(json.dumps({"rank": rank, "pid": os.getpid(), "t": time.time(), **fields}) + "\n")
        outs[rank].flush()

    try:
        step, weight_bytes = setup_streamsplat_server(args)
        setup_done = time.time()
        for first in range(0, len(own), args.batch):  # every user's first keyframe
            step(own[first:first + args.batch])
        warm_services = []
        for _ in range(args.warmup):  # every batch size the run can form
            for size in range(1, min(args.batch, len(own)) + 1):
                start = time.time()
                _, warm_gs = step(own[:size])
                if size == 1:
                    warm_services.append(time.time() - start)
                if stream != "off":  # the encoder's first calls allocate
                    update_format.encode(warm_gs, 0, stream, {})
        service_estimate = percentile(warm_services, .5)
        streamer = Streamer(args.n, args.stream_port, args.out, args.record_users) if stream != "off" else None
        torch.cuda.reset_peak_memory_stats()
        warm_done = time.time()
        go = Path(args.barrier, "go")
        takeover_at = None
        if role == "primary":
            for rank in own:
                emit(rank, event="ready", weight_bytes=weight_bytes, reserved=torch.cuda.memory_reserved(),
                     python_optimize=not __debug__,  # true under -O (--nosync)
                     depth_bf16=getattr(args, "depth_bf16", False),  # what the server itself received
                     admission=admission, latest_wins=latest_wins, stream=stream,
                     pinned_inputs=getattr(args, "pinned_inputs", False), depth_model=user_plan(args)[rank][0],
                     upload=getattr(args, "upload", "orig"), policy=policy, weight=user_weights(args)[rank],
                     period=user_plan(args)[rank][1], servers=servers, server_index=index,
                     split=getattr(args, "split", "mod"), sm_share=os.environ.get("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"),
                     fault_at=fault_at, fault_rank=fault_rank, recovery=getattr(args, "recovery", "none"))
            Path(args.barrier, f"ready.{index}").touch()
            while not go.exists():
                time.sleep(0.01)
        else:  # G44: the PID lets the sweep's summary count this process as ours, not as another GPU user
            Path(args.barrier, f"ready.{role}").write_text(str(os.getpid()))
            if role == "standby":
                takeover = Path(args.barrier, "takeover")  # sweep writes it whole, by rename
                while not takeover.exists():
                    time.sleep(0.005)
                takeover_at = json.loads(takeover.read_text())["at"]
                if takeover_at is None:  # the primary ended without a fault
                    return
        t_go = float(go.read_text())
        periods = [period for _, period in user_plan(args)]  # G25: each user's own keyframe period
        origin = [t_go + rank / args.n * periods[rank] for rank in range(args.n)]  # as user's t0
        done = [0] * args.n
        active = set(own)
        undecided, admitted = set(own) if admission else set(), set()
        last = [math.ceil(args.duration / period) - 1 if period else None for period in periods]  # each user's last keyframe
        if args.max_updates:
            last = [args.max_updates - 1 if value is None else min(value, args.max_updates - 1) for value in last]
        if role != "primary":  # G44: take the primary's users over, from their logs
            resume_at = time.time()
            for rank in own:
                path = Path(args.out, f"user{rank}.jsonl")
                rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
                handled = [row["j"] for row in rows if row["event"] in ("update", "drop")]
                outs[rank] = open(path, "a")
                first = max(handled) + 1 if handled else 0
                # the newest keyframe released by now is served next; past the schedule's end, none is left
                newest = max(first, min(math.floor((resume_at - origin[rank]) / periods[rank]), last[rank] + 1))
                for j in range(first, newest):
                    emit(rank, event="drop", j=j, release=origin[rank] + j * periods[rank], outage=True)
                if newest > first:
                    step.skip(rank, newest - first)
                done[rank] = newest
                step.forget(rank)
                emit(rank, event="resume", role=role, t_process=t_process, setup_done=setup_done, warm_done=warm_done,
                     takeover_at=takeover_at, resume_at=resume_at, from_j=first, next_j=newest)

        last_served = args.n - 1
        stride = Stride(user_weights(args)) if policy == "wfq" else None

        def release(rank):
            return origin[rank] + done[rank] * periods[rank]

        if getattr(args, "upload", "orig") == "thread":  # G30: each keyframe is decoded on its own thread at release
            step.mark_go()
            schedule = sorted((origin[rank] + j * periods[rank], rank, j) for rank in own for j in range(last[rank] + 1))

            def decoder():
                for at, rank, j in schedule:
                    time.sleep(max(0.0, at - time.time()))
                    step.prefetch(rank, j)
            threading.Thread(target=decoder, daemon=True).start()

        while active:
            now = time.time()
            active = {rank for rank in active if not (args.max_updates and done[rank] >= args.max_updates)
                      and max(release(rank), now) - origin[rank] < args.duration}
            for rank in sorted((rank for rank in undecided if origin[rank] <= now), key=lambda rank: origin[rank]):
                undecided.discard(rank)
                rate = 1 / service_estimate
                if (len(admitted) + 1) / args.period <= args.admission_margin * rate:
                    admitted.add(rank)
                    emit(rank, event="admitted", join=origin[rank], rate=rate, admitted=len(admitted))
                else:
                    active.discard(rank)
                    emit(rank, event="rejected", join=origin[rank], rate=rate, admitted=len(admitted))
            released = [rank for rank in active if release(rank) <= now]
            pending = (stride.order(released, release) if stride else order_pending(released, release, policy, last_served, args.n))[:args.batch]
            if not pending:
                if active:
                    time.sleep(max(0.0, min(release(rank) for rank in active) - time.time()))
                continue
            if latest_wins:
                for rank in pending:
                    newest = min(int((now - origin[rank]) // periods[rank]), last[rank])
                    for j in range(done[rank], newest):
                        emit(rank, event="drop", j=j, release=origin[rank] + j * periods[rank])
                    if newest > done[rank]:
                        step.skip(rank, newest - done[rank])
                        done[rank] = newest
            if fault_at and role == "primary" and fault_rank in pending and release(fault_rank) >= t_go + fault_at:
                at = time.time()  # G44: the injected fault
                for rank in own:
                    emit(rank, event="fault", at=at, fault_rank=fault_rank, fault_j=done[fault_rank])
                raise RuntimeError(f"G44 injected fault: user {fault_rank}'s keyframe {done[fault_rank]} could not be decoded")
            start = time.time()
            fields, pred_gs = step(pending)
            end = time.time()
            sent = {}
            if streamer:  # serialize on this thread (pred_gs is overwritten by the next step), send on the streamer's
                for slot, rank in enumerate(pending):
                    begin = time.time()
                    message = update_format.encode(pred_gs, slot, stream, {"user": rank, "keyframe": done[rank],
                                                                            "release": release(rank), "server_end": end})
                    streamer.send(rank, message)
                    sent[rank] = {"serialize": time.time() - begin, "bytes": len(message)}
            if admission:  # EWMA of one update's service
                service_estimate = 0.8 * service_estimate + 0.2 * (end - start) / len(pending)
            for rank in pending:
                emit(rank, event="update", j=done[rank], release=release(rank), start=start, end=end,
                     latency=end - release(rank), service=end - start, batch=len(pending),
                     peak_alloc=torch.cuda.max_memory_allocated(), reserved=torch.cuda.memory_reserved(), **fields,
                     **sent.get(rank, {}))
                done[rank] += 1
                if stride:
                    stride.served(rank)
            last_served = pending[-1]
        if latest_wins:  # a keyframe still waiting when its user's schedule ends is dropped, not left uncounted
            for rank in own:
                if not admission or rank in admitted:
                    for j in range(done[rank], last[rank] + 1):
                        emit(rank, event="drop", j=j, release=origin[rank] + j * periods[rank], at_end=True)
        if streamer:
            streamer.close()
    except (torch.cuda.OutOfMemoryError, RuntimeError) as error:
        if "out of memory" not in str(error).lower():
            raise
        for rank in outs:  # G44: a standby that has not taken over has no logs open
            emit(rank, event="oom", msg=str(error)[:300])
        sys.exit(3)


RELEASE_TOL = 1e-3  # epoch seconds are 2.4e-7 apart, and each release summed from the last loses up to 1e-7 (2e-5 in 50 s)


def serve_elastic(args):
    """G27: users join over time and the server re-plans each user's keyframe period at every join.
    --elastic: the allocator's cells for one depth model (bench/allocator.py profile); --floors: one quality floor per
    rank; user r joins at go + r * --join-every and, if admitted, is released every its current period until it
    leaves, --lifetime s after joining (0: at go + --duration). At each join bench/allocator.py elastic() admits or
    rejects the newcomer (every admitted user at its floor configuration must fit 0.89 GPU s per s), and at each join
    and leave, unless --no-upgrade, spends the rest of the budget raising configurations; the joins and leaves due at
    one check are taken in order and only the last plan is applied, so a configuration changed and changed back within
    a check is no change. A user whose configuration changes drops its releases already due under the old one, keeps
    its last release (served or dropped) and takes the new period from it, but no earlier than the change, for every
    release from then on. A release within RELEASE_TOL of its user's leave is at the leave, not before it.
    --join-jitter J (G29): user r joins at go + r * --join-every + U(0, J), seeded by --join-seed.
    --phase (G29): releases fall on the frame grid (go + m / 24 s); a newcomer, or a user whose configuration changes,
    takes its next release in the coming period at the frame bench/allocator.py place() picks, where the other users'
    releases are fewest, and keeps that phase until its configuration changes again.
    Logs: admitted/rejected/left, config (gap, period, quality, load; with --phase the next release) at every change,
    update as serve's, drop for each release still waiting when its user leaves (at_leave) or its configuration
    changes (at_change). Batch 1."""
    import torch
    import allocator
    cells = {(cell["model"], cell["gap"]): cell for cell in json.loads(Path(args.elastic).read_text())}
    floors = dict(enumerate(json.loads(Path(args.floors).read_text())))
    if len(floors) != args.n or {model for model, _ in cells} != {args.depth_model}:
        raise ValueError("--floors must list --n floors and --elastic must hold --depth-model's cells only")
    outs = {rank: open(Path(args.out, f"user{rank}.jsonl"), "w") for rank in range(args.n)}

    def emit(rank, **fields):
        outs[rank].write(json.dumps({"rank": rank, "pid": os.getpid(), "t": time.time(), **fields}) + "\n")
        outs[rank].flush()

    try:
        step, weight_bytes = setup_streamsplat_server(args)
        for rank in range(args.n):  # every user's first keyframe
            step([rank])
        for _ in range(args.warmup):
            step([0])
        torch.cuda.reset_peak_memory_stats()
        for rank in range(args.n):
            emit(rank, event="ready", weight_bytes=weight_bytes, reserved=torch.cuda.memory_reserved(), elastic=True,
                 upgrade=args.upgrade, floor=floors[rank], depth_model=args.depth_model, phase=args.phase,
                 join_jitter=args.join_jitter, python_optimize=not __debug__)
        Path(args.barrier, "ready.0").touch()
        go = Path(args.barrier, "go")
        while not go.exists():
            time.sleep(0.01)
        t0 = float(go.read_text())
        jitter = random.Random(args.join_seed)
        join = [t0 + rank * args.join_every + jitter.uniform(0, args.join_jitter) for rank in range(args.n)]
        horizon = allocator.hyperperiod(gap for _, gap in cells)
        frame_of = lambda t: math.ceil((t - t0) * allocator.FPS - 1e-6)  # the first grid frame at or after t
        phases = {}  # --phase: rank -> (gap, offset)
        end_time = t0 + args.duration
        leave = [min(join[rank] + args.lifetime, end_time) if args.lifetime else end_time for rank in range(args.n)]
        events = sorted([(join[rank], 1, rank) for rank in range(args.n)]  # a leave only if it comes before the end
                        + [(leave[rank], 0, rank) for rank in range(args.n) if leave[rank] < end_time])
        admitted, config, next_release, last_release, count, not_before = set(), {}, {}, {}, {}, {}

        def after(rank, released):  # the release that follows released, not before not_before; with --phase on the grid
            following = released + cells[config[rank]]["period"]
            if args.phase:
                return t0 + max(round((following - t0) * allocator.FPS), frame_of(not_before[rank])) / allocator.FPS
            return max(not_before[rank], following)

        def drop(rank, until, **why):  # log each release before until that was never served, and move past it
            while next_release[rank] < until:
                emit(rank, event="drop", j=count[rank], release=next_release[rank], **why)
                last_release[rank], count[rank] = next_release[rank], count[rank] + 1
                next_release[rank] = after(rank, next_release[rank])

        while True:
            now, plan = time.time(), None
            while events and events[0][0] <= now:
                _, joining, who = events.pop(0)
                if joining:
                    accepted, plan, load = allocator.elastic(cells, floors, admitted, who, upgrade=args.upgrade)
                    if accepted:
                        admitted.add(who)
                        next_release[who], count[who] = join[who], 0
                    emit(who, event="admitted" if accepted else "rejected", join=join[who], load=load)
                elif who in admitted:
                    admitted.discard(who)  # no release from now on; what was served stays served
                    drop(who, leave[who] - RELEASE_TOL, at_leave=True)
                    config.pop(who, None)
                    phases.pop(who, None)
                    accepted, plan, load = allocator.elastic(cells, floors, admitted, None, upgrade=args.upgrade)
                    emit(who, event="left", at=now, load=load)
            for rank, key in sorted((plan or {}).items()):  # the check's last plan against the configurations before it
                if config.get(rank) != key:
                    if rank in config:  # a change, not the newcomer's first configuration
                        drop(rank, min(now + RELEASE_TOL, leave[rank] - RELEASE_TOL), at_change=True)
                    config[rank], not_before[rank] = key, now
                    if args.phase:
                        phases.pop(rank, None)
                        earliest = max(frame_of(now), frame_of(join[rank]),
                                       frame_of(last_release[rank]) + 1 if rank in last_release else 0)
                        first = allocator.place(phases, key[1], earliest, horizon)
                        phases[rank] = (key[1], first % key[1])
                        next_release[rank] = t0 + first / allocator.FPS
                    elif rank in last_release:
                        next_release[rank] = after(rank, last_release[rank])
                    emit(rank, event="config", at=now, gap=key[1], period=cells[key]["period"],
                         quality=cells[key]["quality"], load=load,
                         **({"next_release": next_release[rank]} if args.phase else {}))
            active = [rank for rank in admitted if next_release[rank] < leave[rank] - RELEASE_TOL]
            if not active and not events:
                break
            due = sorted((rank for rank in active if next_release[rank] <= now), key=lambda rank: next_release[rank])
            if not due:
                wake = min([next_release[rank] for rank in active] + ([events[0][0]] if events else []))
                time.sleep(max(0.0, wake - time.time()))
                continue
            rank = due[0]
            start = time.time()
            fields, _ = step([rank])
            end = time.time()
            released = next_release[rank]
            emit(rank, event="update", j=count[rank], release=released, start=start, end=end, latency=end - released,
                 service=end - start, batch=1, gap=config[rank][1], peak_alloc=torch.cuda.max_memory_allocated(),
                 reserved=torch.cuda.memory_reserved(), **fields)
            last_release[rank], count[rank] = released, count[rank] + 1
            next_release[rank] = after(rank, released)
    except (torch.cuda.OutOfMemoryError, RuntimeError) as error:
        if "out of memory" not in str(error).lower():
            raise
        for rank in range(args.n):
            emit(rank, event="oom", msg=str(error)[:300])
        sys.exit(3)


def user(args):
    import torch
    out = open(args.out, "w")

    def emit(**fields):
        out.write(json.dumps({"rank": args.rank, "pid": os.getpid(), "t": time.time(), **fields}) + "\n")
        out.flush()

    try:
        step, weight_bytes = (setup_streamsplat if args.model == "streamsplat" else setup_anysplat)(args)
        for update in range(args.warmup):
            step(update)
        torch.cuda.reset_peak_memory_stats()
        emit(event="ready", weight_bytes=weight_bytes, reserved=torch.cuda.memory_reserved())
        Path(args.barrier, f"ready.{args.rank}").touch()
        go = Path(args.barrier, "go")
        while not go.exists():
            time.sleep(0.01)
        t0 = float(go.read_text()) + args.rank / args.n * args.period  # evenly staggered phases
        update = 0
        while not (args.max_updates and update >= args.max_updates):
            release = t0 + update * args.period
            if max(release, time.time()) - t0 >= args.duration:
                break
            time.sleep(max(0.0, release - time.time()))
            start = time.time()
            fields = step(update)
            end = time.time()
            # latency includes waiting behind this user's own late updates; service is compute only
            emit(event="update", j=update, release=release, start=start, end=end, latency=end - release,
                 service=end - start, peak_alloc=torch.cuda.max_memory_allocated(),
                 reserved=torch.cuda.memory_reserved(), **fields)
            update += 1
    except (torch.cuda.OutOfMemoryError, RuntimeError) as error:
        if "out of memory" not in str(error).lower():
            raise
        emit(event="oom", msg=str(error)[:300])
        sys.exit(3)


def smi(*query):
    result = subprocess.run(["nvidia-smi", *query, "--format=csv,noheader,nounits"], capture_output=True, text=True)
    return result.stdout.strip()


def sample(path, stop):
    with open(path, "w") as out:
        while not stop.is_set():
            now = time.time()
            out.write(json.dumps({"t": now, "apps": smi("--query-compute-apps=pid,process_name,used_memory").splitlines(),
                                  "gpu": smi("--query-gpu=utilization.gpu,memory.used,power.draw")}) + "\n")
            out.flush()
            stop.wait(max(0.0, 0.5 - (time.time() - now)))


def provenance(args):
    def git(where, *command):
        return subprocess.run(["git", "-C", str(where), *command], capture_output=True, text=True).stdout.strip()
    common = {"argv": sys.argv, "args": vars(args), "commit": git(REPO, "rev-parse", "HEAD"),
              "dirty": bool(git(REPO, "status", "--porcelain")), "video": str(args.video),
              "gpu": smi("--query-gpu=name,driver_version,memory.total"),
              "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if args.model == "streamsplat":
        image = subprocess.run(["docker", "image", "inspect", "--format", "{{.Id}}", STREAMSPLAT_IMAGE],
                               capture_output=True, text=True).stdout.strip()
        return {**common, "streamsplat_commit": git(STREAMSPLAT, "rev-parse", "HEAD"), "image": f"{STREAMSPLAT_IMAGE} {image}",
                "weights_sha256": (STREAMSPLAT / "checkpoints/SHA256SUMS").read_text()}
    return {**common, "anysplat_commit": git(ANYSPLAT, "rev-parse", "HEAD"), "hf": f"{HF_REPO}@{HF_REV}",
            "env_freeze_sha256": hashlib.sha256((ENV_PY.parent.parent / "freeze.txt").read_bytes()).hexdigest()}


def percentile(values, q):
    """Nearest-rank percentile; None for no values."""
    values = sorted(values)
    return values[max(0, math.ceil(q * len(values)) - 1)] if values else None


def fault_fields(rows, updates):
    """G44: one user's outage. gap: from its last update finished before the fault to its first finished after it,
    the time its picture stood still; recovery: from the fault to that first update; outage_drops: the keyframes no
    process served; pre_p95: latency p95 before the fault; post_p95: of the keyframes released 3 s or more after the
    takeover, once every user has primed again."""
    fault = next((row for row in rows if row["event"] == "fault"), None)
    if not fault:
        return {"fault": None}
    resume = next((row for row in rows if row["event"] == "resume"), None)
    at = fault["at"]
    before, after = [row for row in updates if row["end"] <= at], [row for row in updates if row["end"] > at]
    last_before = max((row["end"] for row in before), default=None)
    first_after = min((row["end"] for row in after), default=None)
    post = [row["latency"] for row in after if resume and row["release"] >= resume["resume_at"] + 3]
    return {"fault": at, "resume": resume["resume_at"] if resume else None, "first_after": first_after,
            "gap": first_after - last_before if first_after is not None and last_before is not None else None,
            "recovery": first_after - at if first_after is not None else None,
            "outage_drops": sum(row["event"] == "drop" and row.get("outage", False) for row in rows),
            "pre_p95": percentile([row["latency"] for row in before], .95),
            "post_p95": percentile(post, .95), "post_updates": len(post)}


def fault_summary(run, users, resume, samples):
    """G44: the run's fault, its detection and takeover (fault.json, which sweep writes) and where the time went.
    restart: the replacement's container and interpreter start, setup (torch import, the models to the GPU), priming
    and warm-up (CUDA graphs), handover; standby: the takeover signal and handover. first_update: from the takeover
    to the first and the last user's first update. Whole-GPU memory before the fault and over the whole run."""
    path = run / "fault.json"
    record = json.loads(path.read_text()) if path.exists() else {}
    at = min((user["fault"] for user in users if user.get("fault")), default=None)
    firsts = [user["first_after"] for user in users if user.get("first_after") is not None]
    phases = {}
    if at and record.get("detect"):
        phases["detect"] = record["detect"] - at
    if resume and record.get("launch"):  # restart
        phases.update(start=resume["t_process"] - record["launch"], setup=resume["setup_done"] - resume["t_process"],
                      warmup=resume["warm_done"] - resume["setup_done"], handover=resume["resume_at"] - resume["warm_done"])
    if resume and record.get("takeover"):  # standby
        phases.update(signal=record["takeover"] - record["detect"], handover=resume["resume_at"] - record["takeover"])
    if resume and firsts:
        phases.update(first_update=min(firsts) - resume["resume_at"], last_first_update=max(firsts) - resume["resume_at"])
    memory = [(row["t"], int(row["gpu"].split(", ")[1])) for row in samples if row["gpu"].split(", ")[1].isdigit()]
    return {**record, "at": at, "role": resume["role"] if resume else None, "phases": phases,
            "gpu_mem_mib_pre_fault": max((mib for t, mib in memory if at and t < at), default=None),
            "gpu_mem_mib_max": max((mib for _, mib in memory), default=None)}


def summarise(run, args, procs, t_go):
    plan = user_plan(args)
    fault_at = getattr(args, "fault_at", 0)
    pids_seen, resume = set(), None  # G44: every process that wrote a user's log, and the takeover's resume line
    expected_of = [args.max_updates or math.ceil(args.duration / period) for _, period in plan]  # G25: per user
    elastic = bool(getattr(args, "elastic", None))
    if elastic:  # G27: no fixed count; every release up to the end is served before the server stops
        expected_of = [0] * args.n
    expected = max(expected_of)
    users = []
    streamed = getattr(args, "stream", "off") != "off"
    recv = [json.loads(line) for line in (run / "recv.jsonl").read_text().splitlines()] if streamed and (run / "recv.jsonl").exists() else []
    for rank in range(args.n):
        proc = procs[server_of(args, rank) if args.batch else rank]
        log = run / f"user{rank}.jsonl"
        rows = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
        updates = [row for row in rows if row["event"] == "update"]
        ready = next((row for row in rows if row["event"] == "ready"), {})
        pids_seen.update(row["pid"] for row in rows)
        resume = resume or next((row for row in rows if row["event"] == "resume"), None)
        latency, service = [row["latency"] for row in updates], [row["service"] for row in updates]
        oom = any(row["event"] == "oom" for row in rows)
        rejected = any(row["event"] == "rejected" for row in rows)
        quality_mean, configs = None, [row for row in rows if row["event"] == "config"]
        if elastic and configs and t_go:  # G27: the table's quality, weighted by the time each configuration held
            stop = next((row["at"] for row in rows if row["event"] == "left"), t_go + args.duration)
            spans = [(row["at"], nxt["at"] if nxt else stop, row["quality"]) for row, nxt in zip(configs, configs[1:] + [None])]
            spans = [(max(a, configs[0]["at"]), min(b, stop), q) for a, b, q in spans if min(b, stop) > a]
            quality_mean = sum((b - a) * q for a, b, q in spans) / sum(b - a for a, b, _ in spans) if spans else None
        # --stream (G20): delivery = the viewer's receive time; the SLO then holds on delivery, not on the server's end
        received = {row["keyframe"]: row for row in recv if row["rank"] == rank}
        delivery = [received[row["j"]]["recv"] - row["release"] for row in updates if row["j"] in received]
        slo_latency = delivery if streamed else latency
        dropped = sum(row["event"] == "drop" for row in rows)
        # freshness (G19): the age of the newest keyframe whose update has finished, every 0.05 s from 5 s after
        # the user's first release to the end of its schedule
        origin = t_go + rank / args.n * plan[rank][1] if t_go else None
        expected = expected_of[rank]
        finished = sorted((row["end"], row["release"]) for row in updates)
        ages, newest, index = [], None, 0
        for tick in range(int((args.duration - 5) / 0.05)) if origin and finished else []:
            now = origin + 5 + tick * 0.05
            while index < len(finished) and finished[index][0] <= now:
                newest = max(newest or finished[index][1], finished[index][1])
                index += 1
            if newest is not None:
                ages.append(now - newest)
        # the PID the user process reports itself: under docker --pid=host that is its host PID, not the client's
        users.append({"rank": rank, "pid": rows[0]["pid"] if rows else proc.pid, "rc": proc.returncode, "oom": oom,
                      "updates": len(updates), "expected": expected, "period": plan[rank][1], "rejected": rejected, "dropped": dropped,
                      **({"quality_time_mean": quality_mean, "reconfigurations": max(len(configs) - 1, 0),
                          "dropped_at_leave": sum(bool(row.get("at_leave")) for row in rows),
                          "dropped_at_change": sum(bool(row.get("at_change")) for row in rows),
                          "join": next((row["join"] for row in rows if row["event"] in ("admitted", "rejected")), None)}
                         if elastic else {}),
                      "age_mean": sum(ages) / len(ages) if ages else None, "age_p95": percentile(ages, .95),
                      "lat_p50": percentile(latency, .5), "lat_p95": percentile(latency, .95),
                      "svc_p50": percentile(service, .5), "svc_p95": percentile(service, .95),
                      "svc_depth_p50": percentile([row["service_depth"] for row in updates if "service_depth" in row], .5),
                      "gaussians_p50": percentile([row["gaussians"] for row in updates], .5),
                      "weight_bytes": ready.get("weight_bytes"),
                      "peak_alloc": max((row["peak_alloc"] for row in updates), default=None),
                      # a dropped keyframe counts as handled (--latest-wins); a rejected user has no SLO
                      "meets_slo": None if rejected else proc.returncode == 0 and not oom
                                   and len(updates) + dropped >= expected and bool(slo_latency)
                                   and (not streamed or len(delivery) == len(updates))
                                   and percentile(slo_latency, .95) <= args.slo,
                      **({"delivered": len(delivery), "dlv_p50": percentile(delivery, .5), "dlv_p95": percentile(delivery, .95),
                          "ser_p50": percentile([row["serialize"] for row in updates], .5),
                          "ser_p95": percentile([row["serialize"] for row in updates], .95),
                          "bytes_p50": percentile([row["bytes"] for row in updates], .5)} if streamed else {}),
                      **({"batch_p50": percentile([row["batch"] for row in updates], .5),
                          "batch_max": max((row["batch"] for row in updates), default=None)} if args.batch else {}),
                      **(fault_fields(rows, updates) if fault_at else {})})
    samples = [json.loads(line) for line in (run / "smi.jsonl").read_text().splitlines()]
    proc_mib, foreign = {}, set()
    # G44: a standby or restart process is ours too; it wrote its PID to ready.<role>
    ours = {entry["pid"] for entry in users} | pids_seen | {
        int(path.read_text()) for path in run.glob("ready.*") if path.read_text().strip().isdigit()}
    for row in samples:
        for line in row["apps"]:
            pid, rest = line.split(", ", 1)
            name, mib = rest.rsplit(", ", 1)
            if int(pid) not in ours and not name.endswith("nvidia-cuda-mps-server"):
                foreign.add(line)  # someone else used the GPU during the run: the run is contaminated
            if mib.isdigit():  # MPS clients can report [N/A]
                proc_mib[int(pid)] = max(proc_mib.get(int(pid), 0), int(mib))
    util = [int(row["gpu"].split(", ")[0]) for row in samples if t_go and row["t"] >= t_go]
    # G31: board power in W over the timed run (the third field; runs before G31 sampled only two)
    power = [float(row["gpu"].split(", ")[2]) for row in samples if t_go and row["t"] >= t_go
             and len(row["gpu"].split(", ")) > 2 and row["gpu"].split(", ")[2].replace(".", "", 1).isdigit()]
    return {"n": args.n, "k": args.k, "period": args.period, "mps": args.mps,
            **({"batch": args.batch, "cache": args.cache, "bf16": args.bf16, "nosync": args.nosync, "checkpointing": args.checkpointing, "graphs": args.graphs, "depth_bf16": args.depth_bf16,
                "admission": args.admission, "admission_margin": args.admission_margin, "latest_wins": args.latest_wins,
                "stream": args.stream, "pinned_inputs": args.pinned_inputs, "depth_model": args.depth_model,
                "upload": args.upload, "jpeg_quality": args.jpeg_quality,
                "servers": args.servers, "elastic": bool(args.elastic), "upgrade": args.upgrade,
                "join_every": args.join_every, "lifetime": args.lifetime, "phase": args.phase,
                "join_jitter": args.join_jitter, "join_seed": args.join_seed,
                "policy": args.policy, "heavy_period": args.heavy_period, "split": args.split, "sm_share": args.sm_share,
                "weights": args.weights, "fault_at": args.fault_at, "fault_rank": args.fault_rank,
                "recovery": args.recovery} if args.batch else {}),
            **({"fault": fault_summary(run, users, resume, samples)} if fault_at else {}),
            "slo": args.slo, "expected": max(expected_of), "rejected": sum(entry["rejected"] for entry in users),
            **({"plan": [{"depth_model": name, "period": period} for name, period in plan]} if getattr(args, "plan", None) else {}),
            "all_meet_slo": all(entry["meets_slo"] for entry in users if not entry["rejected"]),
            "normal_meet_slo": all(entry["meets_slo"] for entry in users if entry["period"] == args.period and not entry["rejected"]),
            "users": users,
            "proc_vram_mib_max": proc_mib, "foreign_procs": sorted(foreign), "gpu_util_mean": sum(util) / len(util) if util else None,
            "gpu_mem_mib_max": max((int(row["gpu"].split(", ")[1]) for row in samples), default=None),
            "power_w_mean": sum(power) / len(power) if power else None}


def sweep(args):
    if args.dry_run:
        args.n, args.max_updates, args.warmup, args.period = 2, 3, 1, 1.0
    args.video = str(Path(args.video).resolve())  # also the mount path inside a container
    run = Path(args.run_dir).resolve()
    if run.exists():
        sys.exit(f"{run} exists; every run gets a fresh directory")
    load_max, load_wait = float(os.environ.get("LOAD_MAX", 8)), float(os.environ.get("LOAD_WAIT_S", 3600))
    waited = time.time()
    while os.getloadavg()[0] >= load_max:  # G21's first attempt ran slow under other jobs' CPU load
        if time.time() - waited > load_wait:
            sys.exit(f"the 1-minute load average stayed at or above LOAD_MAX={load_max} for LOAD_WAIT_S={load_wait:.0f} s:"
                     " not measuring")
        print(f"1-minute load average {os.getloadavg()[0]:.1f}, waiting for it to fall below {load_max} "
              f"({time.time() - waited:.0f} of {load_wait:.0f} s)", file=sys.stderr, flush=True)
        time.sleep(10)
    loadavg = {"pre": Path("/proc/loadavg").read_text().strip()}
    busy = smi("--query-compute-apps=pid,process_name,used_memory")
    if busy:
        sys.exit(f"GPU not free, refusing to measure:\n{busy}")
    run.mkdir(parents=True)
    env = dict(os.environ, HF_HUB_OFFLINE="1")
    # MPS sockets must fit sun_path: the daemon exits 1 once pipe/control_privileged reaches 107 bytes, which
    # run dirs under outputs/capacity/ do, so the pipe dir is a short one in /tmp (the log stays with the run)
    pipe = Path(tempfile.mkdtemp(prefix="mps-", dir="/tmp")) if args.mps else None
    if args.mps:
        env.update(CUDA_MPS_PIPE_DIRECTORY=str(pipe), CUDA_MPS_LOG_DIRECTORY=str(run / "mps/log"))
        (run / "mps/log").mkdir(parents=True)
        subprocess.run(["nvidia-cuda-mps-control", "-d"], env=env, check=True)
    if args.elastic:  # G27: the cells and the floors travel with the run
        shutil.copy(args.elastic, run / "cells.json")
        shutil.copy(args.floors, run / "floors.json")
        args.elastic, args.floors = str(run / "cells.json"), str(run / "floors.json")
    if args.plan:  # G25: the plan travels with the run, where the server's container can read it
        shutil.copy(args.plan, run / "plan.json")
        args.plan = str(run / "plan.json")
    (run / "meta.json").write_text(json.dumps(provenance(args), indent=1, default=str))
    forwarded = ["--model", args.model, "--n", args.n, "--k", args.k, "--period", args.period, "--duration", args.duration,
                 "--max-updates", args.max_updates, "--warmup", args.warmup, "--video", args.video, "--barrier", run,
                 "--batch", args.batch, "--compile" if args.compile else "--no-compile",
                 "--cache" if args.cache else "--no-cache", "--bf16" if args.bf16 else "--no-bf16",
                 "--nosync" if args.nosync else "--no-nosync", "--graphs" if args.graphs else "--no-graphs",
                 "--checkpointing" if args.checkpointing else "--no-checkpointing",
                 "--depth-bf16" if args.depth_bf16 else "--no-depth-bf16",
                 "--admission" if args.admission else "--no-admission", "--admission-margin", args.admission_margin,
                 "--latest-wins" if args.latest_wins else "--no-latest-wins",
                 "--stream", args.stream, "--stream-port", args.stream_port, "--record-users", args.record_users,
                 "--pinned-inputs" if args.pinned_inputs else "--no-pinned-inputs", "--depth-model", args.depth_model,
                 "--upload", args.upload, "--jpeg-quality", args.jpeg_quality,
                 *(["--plan", args.plan] if args.plan else []), "--servers", args.servers,
                 *(["--elastic", args.elastic, "--floors", args.floors, "--join-every", args.join_every,
                    "--upgrade" if args.upgrade else "--no-upgrade", "--lifetime", args.lifetime,
                    "--phase" if args.phase else "--no-phase", "--join-jitter", args.join_jitter,
                    "--join-seed", args.join_seed] if args.elastic else []),
                 "--policy", args.policy, "--heavy-period", args.heavy_period, "--split", args.split,
                 *(["--weights", args.weights] if args.weights else []),
                 "--fault-at", args.fault_at, "--fault-rank", args.fault_rank, "--recovery", args.recovery]
    workers = args.servers if args.batch else args.n  # G26: --servers server processes, or a process per user
    containers = [f"capacity-{os.getpid()}-{rank}" for rank in range(workers)] if args.model == "streamsplat" else []

    shares = [int(share) for share in args.sm_share.split(",")] if args.sm_share else []

    def launcher(rank, name=None):
        if args.model == "anysplat":
            return [str(ENV_PY)]
        # one container per user; the same absolute paths inside, so nothing is translated
        mounts = [f"{REPO}:{REPO}:ro", f"{STREAMSPLAT}:{STREAMSPLAT}:ro", f"{TORCH_HUB}:/torch_home:ro",
                  f"{Path(args.video).resolve()}:{Path(args.video).resolve()}:ro", f"{run}:{run}",
                  *([f"{pipe}:{pipe}"] if pipe else [])]
        return ["docker", "run", "--rm", "--name", name or containers[rank], *DOCKER_GPUS, "--network", "none",
                "--pid=host", "--ipc=host", "--user", f"{os.getuid()}:{os.getgid()}",
                "-e", "HOME=/tmp", "-e", "TORCH_HOME=/torch_home", "-e", f"USER={os.environ.get('USER', 'user')}",
                "-e", "CUDA_MPS_PIPE_DIRECTORY", "-e", "CUDA_MPS_LOG_DIRECTORY",
                # G31: an MPS client's share of the SMs, set before CUDA starts in the container
                *(["-e", f"CUDA_MPS_ACTIVE_THREAD_PERCENTAGE={shares[rank]}"] if shares and args.batch else []),
                *[part for mount in mounts for part in ("-v", mount)], STREAMSPLAT_IMAGE, "python",
                *(["-O"] if args.nosync else [])]  # -O drops the static head's isnan asserts, each a host wait

    def start(index, role, log):  # a server process; G44's standby and restart get container names of their own
        name = containers[index] if role == "primary" else f"capacity-{os.getpid()}-{role}"
        if role != "primary":
            containers.append(name)
        return subprocess.Popen([*launcher(index, name), __file__, "server", "--out", str(run), *map(str, forwarded),
                                 "--server-index", str(index), "--role", role], env=env,
                                stdout=open(run / log, "w"), stderr=subprocess.STDOUT)

    def hand_over(at):  # G44: the standby's signal, written whole by rename; at None tells it to exit
        Path(run, "takeover.tmp").write_text(json.dumps({"at": at}))
        Path(run, "takeover.tmp").replace(Path(run, "takeover"))

    standby = replacement = None
    if args.batch:  # --servers servers (default one); server i writes user{rank}.jsonl of rank % servers == i, and ready.i
        procs = [start(index, "primary", "server.log" if args.servers == 1 else f"server{index}.log")
                 for index in range(args.servers)]
        if args.recovery == "standby":  # G44: the standby sets up and warms up beside the primary
            standby = start(0, "standby", "standby.log")
    else:
        procs = [subprocess.Popen([*launcher(rank), __file__, "user", "--rank", str(rank), "--out", str(run / f"user{rank}.jsonl"),
                                   *map(str, forwarded)], env=env, stdout=open(run / f"user{rank}.log", "w"),
                                  stderr=subprocess.STDOUT) for rank in range(args.n)]
    stop, t_go = threading.Event(), None
    threading.Thread(target=sample, args=(run / "smi.jsonl", stop), daemon=True).start()
    ready_seconds = 1800 if args.model == "streamsplat" else 900  # every streamsplat user compiles its own model
    try:
        deadline = time.time() + ready_seconds
        while not (all(Path(run, f"ready.{rank}").exists() or proc.poll() is not None for rank, proc in enumerate(procs))
                   and (standby is None or Path(run, "ready.standby").exists() or standby.poll() is not None)):
            if time.time() > deadline:
                raise SystemExit(f"users never got ready within {ready_seconds} s")
            time.sleep(0.2)
        t_go = time.time() + 1.0
        Path(run, "go").write_text(repr(t_go))
        loadavg["go"] = Path("/proc/loadavg").read_text().strip()
        if args.recovery == "none":
            for proc in procs:
                proc.wait()
        else:  # G44: watch the primary; once it dies, start a restart or hand over to the standby
            primary = procs[0]
            while primary.poll() is None:  # detection is the docker client's exit, not a heartbeat timeout
                time.sleep(0.01)
            record = {"detect": time.time(), "primary_rc": primary.returncode}
            if primary.returncode != 0 and args.recovery == "cold":
                record["launch"] = time.time()
                replacement = start(0, "restart", "restart.log")
            elif primary.returncode != 0:
                record["takeover"] = time.time()
                hand_over(record["takeover"])
                replacement = standby
            elif standby:  # the primary ended without a fault: the standby exits
                hand_over(None)
            (run / "fault.json").write_text(json.dumps(record))
            for proc in (replacement, standby):
                if proc:
                    proc.wait()
    finally:
        for name in containers:  # killing a docker client leaves its container running
            subprocess.run(["docker", "kill", name], capture_output=True)
        for proc in [*procs, *(proc for proc in (standby, replacement) if proc)]:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        stop.set()
        time.sleep(0.6)
        if args.mps:
            subprocess.run(["nvidia-cuda-mps-control"], input="quit\n", text=True, env=env)
            shutil.rmtree(pipe, ignore_errors=True)
    # G44: a user's exit code is that of the last process that served it
    summary = {**summarise(run, args, [replacement] if replacement else procs, t_go),
               "loadavg": {**loadavg, "end": Path("/proc/loadavg").read_text().strip()}}
    (run / "summary.json").write_text(json.dumps(summary, indent=1))
    for entry in summary["users"]:
        print(f"user{entry['rank']} rc={entry['rc']} oom={entry['oom']} upd={entry['updates']}/{entry['expected']} "
              f"lat p50/p95={entry['lat_p50']}/{entry['lat_p95']} svc p50/p95={entry['svc_p50']}/{entry['svc_p95']} "
              f"weights={entry['weight_bytes']} peak_alloc={entry['peak_alloc']} slo={entry['meets_slo']}")
    print(f"n={args.n} k={args.k} mps={args.mps} batch={args.batch} cache={args.cache} bf16={args.bf16} nosync={args.nosync} checkpointing={args.checkpointing} graphs={args.graphs} depth_bf16={args.depth_bf16} policy={args.policy} heavy_period={args.heavy_period} all_meet_slo={summary['all_meet_slo']} "
          f"util={summary['gpu_util_mean']} proc_vram_mib={summary['proc_vram_mib_max']}")
    if summary["foreign_procs"]:
        print(f"CONTAMINATED, other processes used the GPU: {summary['foreign_procs']}")
    if args.dry_run:  # the smallest check that fails if the harness breaks
        assert all(entry["rc"] == 0 and entry["lat_p95"] is not None  # G44: outage drops count with the updates
                   and entry["updates"] + (entry["outage_drops"] if args.fault_at else 0) == 3
                   for entry in summary["users"]), summary["users"]
        assert summary["proc_vram_mib_max"] and summary["gpu_util_mean"] is not None and not summary["foreign_procs"], summary
        print("dry run OK")


def build_parser():
    """The command line; G44's probe parses its servers' arguments with it, so they carry every default."""
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["user", "server", "sweep"])
    parser.add_argument("--model", choices=["anysplat", "streamsplat"], default="anysplat")
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True,
                        help="streamsplat only: torch.compile the predictor (its inference default)")
    parser.add_argument("--n", type=int, default=1)
    parser.add_argument("--k", type=int, default=8, help="frames per update")
    parser.add_argument("--period", type=float, default=1.0, help="seconds between a user's updates; 0 = back to back")
    parser.add_argument("--duration", type=float, default=60.0)
    parser.add_argument("--max-updates", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--slo", type=float, default=1.0, help="p95 latency bound in seconds")
    parser.add_argument("--video", default=str(VIDEO))
    parser.add_argument("--mps", action="store_true")
    parser.add_argument("--batch", type=int, default=0,
                        help="streamsplat only: one server for all --n users, batching up to this many updates; 0 = a process per user")
    parser.add_argument("--cache", action=argparse.BooleanOptionalAction, default=False,
                        help="with --batch: keep each user's previous keyframe's one-frame features (G10 plan, C1)")
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=False,
                        help="with --batch: run the StreamSplat model (not depth) under bf16 autocast (G10 plan, C2)")
    parser.add_argument("--nosync", action=argparse.BooleanOptionalAction, default=False,
                        help="with --batch: run the server under python -O and the model with CUDA as default device (C3)")
    parser.add_argument("--checkpointing", action=argparse.BooleanOptionalAction, default=True,
                        help="with --batch, --no-checkpointing turns off StreamSplat's training-time block checkpointing")
    parser.add_argument("--graphs", action=argparse.BooleanOptionalAction, default=False,
                        help="with --cache --nosync: replay each batch size's depth and model stages as CUDA graphs (C4)")
    parser.add_argument("--depth-bf16", action=argparse.BooleanOptionalAction, default=False,
                        help="with --batch: run the depth model (Depth Anything V2) under bf16 autocast (G16)")
    parser.add_argument("--admission", action=argparse.BooleanOptionalAction, default=False,
                        help="with --batch: admit a user at its first release only within --admission-margin of the measured throughput (G19)")
    parser.add_argument("--admission-margin", type=float, default=0.89,
                        help="share of the measured throughput the admitted users' keyframe rate may use (G16's 0.89)")
    parser.add_argument("--latest-wins", action=argparse.BooleanOptionalAction, default=False,
                        help="with --batch: serve each user's newest released keyframe and drop the older ones (G19)")
    parser.add_argument("--stream", choices=["off", "fp32", "fp16", "q8"], default="off",
                        help="with --batch: send every update to its user's WebSocket in this format (G20, bench/update_format.py)")
    parser.add_argument("--stream-port", type=int, default=8765)
    parser.add_argument("--record-users", type=int, default=0,
                        help="with --stream: the viewers save users 0..k-1's updates as .ssu files under <run>/record")
    parser.add_argument("--pinned-inputs", action=argparse.BooleanOptionalAction, default=False,
                        help="with --batch --cache: keep the clip's frames in page-locked memory and upload them by DMA (G22)")
    parser.add_argument("--depth-model", choices=["vitl", "vitb", "vits"], default="vitl",
                        help="streamsplat: the Depth Anything V2 size (G23); the released config uses vitl")
    parser.add_argument("--elastic", help="with --batch 1 --cache: one depth model's allocator cells; users join over time (G27)")
    parser.add_argument("--floors", help="with --elastic: a JSON list of quality floors, one per user")
    parser.add_argument("--join-every", type=float, default=4.0, help="with --elastic: seconds between joins")
    parser.add_argument("--lifetime", type=float, default=0.0, help="with --elastic: seconds a user stays; 0 = to the end")
    parser.add_argument("--upgrade", action=argparse.BooleanOptionalAction, default=True,
                        help="with --elastic: spend the budget left above the floors on higher keyframe rates")
    parser.add_argument("--upload", choices=["orig", "pre", "cpu", "thread", "gpu"], default="orig",
                        help="with --batch 1 --cache (G30): orig = frames from the video, pre-resized (as G16-G29); "
                             "the others take each keyframe as a 512x288 JPEG: pre = decoded at load, cpu = decoded in "
                             "the GPU loop, thread = decoded on its own thread at release, gpu = decoded with nvJPEG")
    parser.add_argument("--jpeg-quality", type=int, default=90, help="with --upload: the JPEG quality the keyframes use")
    parser.add_argument("--phase", action=argparse.BooleanOptionalAction, default=False,
                        help="with --elastic: place each user's releases on the frame where the others' are fewest (G29)")
    parser.add_argument("--join-jitter", type=float, default=0.0,
                        help="with --elastic: add U(0, this) seconds to every join time (G29)")
    parser.add_argument("--join-seed", type=int, default=0, help="with --join-jitter: the random seed")
    parser.add_argument("--servers", type=int, default=1,
                        help="with --batch: this many server processes, server i serving users rank % servers == i (G26)")
    parser.add_argument("--server-index", type=int, default=0)
    parser.add_argument("--plan", help="with --batch 1 --cache: a JSON list, one {depth_model, period} per user (G25)")
    parser.add_argument("--policy", choices=["fifo", "rr", "wfq"], default="fifo",
                        help="with --batch: which released updates a step takes first (G21)")
    parser.add_argument("--heavy-period", type=float, default=0.0,
                        help="with --batch: rank 0's seconds between updates, the others keep --period; 0 = same (G21)")
    parser.add_argument("--weights", default="",
                        help="with --policy wfq: comma list, one weight per user, like cgroup cpu.weight (G32)")
    parser.add_argument("--split", choices=["mod", "heavy"], default="mod",
                        help="with --servers 2: heavy = rank 0 (the --heavy-period user) alone on server 1 (G31)")
    parser.add_argument("--sm-share", default="",
                        help="with --mps: comma list, server i's CUDA_MPS_ACTIVE_THREAD_PERCENTAGE (G31)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--run-dir")
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--out")
    parser.add_argument("--barrier")
    parser.add_argument("--fault-at", type=float, default=0.0,
                        help="with --batch: the server raises at --fault-rank's first update released this many s after "
                             "go, as a bug or an undecodable keyframe would (G44); 0 = no fault")
    parser.add_argument("--fault-rank", type=int, default=0, help="with --fault-at: the user whose update raises")
    parser.add_argument("--recovery", choices=["none", "cold", "standby"], default="none",
                        help="with --fault-at (G44): none; cold = start a new server once the first has died; "
                             "standby = a second server, set up and warmed up from the start, takes over")
    parser.add_argument("--role", choices=["primary", "standby", "restart"], default="primary",
                        help="server only, set by sweep --recovery (G44)")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.period == 0 and not args.max_updates:
        parser.error("--period 0 needs --max-updates")
    if args.batch and args.model != "streamsplat":
        parser.error("--batch needs --model streamsplat")
    if args.cache and not args.batch:
        parser.error("--cache needs --batch")
    if args.bf16 and not args.batch:
        parser.error("--bf16 needs --batch")
    if args.nosync and not args.batch:
        parser.error("--nosync needs --batch")
    if args.graphs and not (args.cache and args.nosync and not args.checkpointing):
        parser.error("--graphs needs --cache, --nosync and --no-checkpointing")
    if not args.checkpointing and not args.batch:
        parser.error("--no-checkpointing needs --batch")
    if args.depth_bf16 and not args.batch:
        parser.error("--depth-bf16 needs --batch")
    if (args.admission or args.latest_wins) and not args.batch:
        parser.error("--admission and --latest-wins need --batch")
    if args.pinned_inputs and not (args.batch and args.cache):
        parser.error("--pinned-inputs needs --batch and --cache")
    if args.upload != "orig" and not (args.batch == 1 and args.cache and not args.elastic and not args.latest_wins):
        parser.error("--upload needs --batch 1 --cache, without --elastic or --latest-wins")
    if args.elastic and not (args.batch == 1 and args.cache and args.floors and not args.admission and not args.plan
                             and not args.latest_wins and args.stream == "off" and args.servers == 1):
        parser.error("--elastic needs --batch 1 --cache --floors and none of --admission, --plan, --latest-wins, --stream, --servers")
    if args.servers > 1 and not (args.batch and not args.admission and not args.plan and args.stream == "off"):
        parser.error("--servers > 1 needs --batch and no --admission, --plan or --stream")
    if args.plan and not (args.batch == 1 and args.cache and not args.admission):
        parser.error("--plan needs --batch 1 --cache and no --admission")
    if args.stream != "off" and not args.batch:
        parser.error("--stream needs --batch")
    if (args.admission or args.latest_wins) and args.period == 0:
        parser.error("--admission and --latest-wins need --period > 0")
    if (args.policy != "fifo" or args.heavy_period) and not args.batch:
        parser.error("--policy and --heavy-period need --batch")
    if args.heavy_period < 0:
        parser.error("--heavy-period must be positive, or 0 for none")
    if args.split == "heavy" and not (args.servers == 2 and args.heavy_period and (args.n >= 2 or args.dry_run)):
        parser.error("--split heavy needs --servers 2, --heavy-period and --n >= 2")
    if args.sm_share and not (args.mps and args.batch and len(args.sm_share.split(",")) == args.servers
                              and all(share.isdigit() and 1 <= int(share) <= 100 for share in args.sm_share.split(","))):
        parser.error("--sm-share needs --mps, --batch and one percentage (1-100) per server")
    if args.weights and not (args.policy == "wfq" and len(args.weights.split(",")) == args.n
                             and all(weight_ok(weight) for weight in args.weights.split(","))):
        parser.error("--weights needs --policy wfq and one weight in [0.1, 100] per user")
    if args.heavy_period and args.plan:
        parser.error("--heavy-period does not work with --plan")
    if args.heavy_period and (args.admission or args.latest_wins):
        parser.error("--heavy-period does not work with --admission or --latest-wins yet")
    if args.fault_at < 0:
        parser.error("--fault-at must be positive, or 0 for no fault")
    if args.recovery != "none" and not args.fault_at:
        parser.error("--recovery needs --fault-at")
    if args.fault_at and not (args.batch and args.servers == 1 and args.period > 0 and not args.elastic and not args.admission
                              and not args.plan and args.stream == "off" and args.upload == "orig"
                              and args.split == "mod" and not args.sm_share):
        parser.error("--fault-at needs --batch, --servers 1 and --period > 0, and none of --elastic, --admission, "
                     "--plan, --stream, --upload, --split or --sm-share")
    if args.fault_at and not 0 <= args.fault_rank < (2 if args.dry_run else args.n):
        parser.error("--fault-rank must be one of the --n users")
    {"user": user, "server": serve_elastic if args.elastic else serve, "sweep": sweep}[args.mode](args)


if __name__ == "__main__":
    main()
