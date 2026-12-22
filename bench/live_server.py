"""The live SplatServe server (issue #20): real browsers connect, upload keyframes as JPEGs, and get StreamSplat
updates back as SSU1 frames, on one RTX 6000 Ada. bench/capacity.py measures the same server with simulated users;
this module puts the pieces those experiments kept behind one WebSocket port:

  G16/G22  OptD (feature cache, bf16, CUDA graphs, no host waits) with page-locked staging buffers;
  G23      --depth-model (vits by default: capacity 15 to 23 at the same mean DAVIS PSNR as vitl);
  G19      admission: a user is admitted only while (admitted + 1) / period <= margin x the measured update rate;
           G51: --service-floor charges each user at least a given update time (S2Tok's full-scene cost);
           a keyframe still queued when its user's next one arrives is dropped (latest wins);
  G21/G32  the GPU loop takes users round-robin, or by weight (--policy wfq: stride scheduling);
  G29      each user's capture phase is chosen where the other users' phases are farthest away;
  G30      each JPEG is decoded and resized on a CPU thread when it arrives, not in the GPU loop;
  G20      updates are sent as SSU1 q8 (docs/update-format.md); at most one unsent result per user, newer replaces older.
  G62      --delta (s2tok): each user gets its scene once, then only the tokens changed since its last message (static-
           delta), queued in order and never dropped; a gated or parked keyframe sends a delta with no rows.

Routes, on one port (default 127.0.0.1:8765), as issue #20 and its comments fix them:
  ws /user[?weight=w]    one browser per user: admitted / capture / config (JSON) and SSU1 (binary) down; JPEG
                         (binary, after a capture) and {"event": "shown", "keyframe": k} up. Rejected: close 4001.
                         {"event": "reset"} up drops the user's scene; {"event": "reset", "keyframe": k} down
                         acknowledges it, and every result after it starts from keyframe k.
                         w counts only with --policy wfq --allow-weight, clamped to [0.1, 100]; not a finite
                         number: close 4002.
  ws /control[?preview=1] dashboards: snapshot / admitted / rejected / config / left / update / shown / drop / error /
                         state; with preview=1 also every SSU1 result, the same bytes the user gets. A dashboard (or
                         bench/splatctl.py) may send SplatVisor commands, {"cmd": ..., "id": ...}, answered by
                         {"event": "reply", "id": ..., "ok": ..., ...}; see SplatVisor below.
  GET /sample.mp4        the --video clip (KITTI-360 by default), the user page's 範例影片.
  GET anything else      the files under --static (the viewer's `npm run build` output), index.html for "/".
/user accepts any Origin (the pages may come from another port). /control accepts a web page only from this server's
own origin or --allow-origin (vite's dev server by default), and tools that send no Origin; with --control-token
its commands other than list and snapshots need ?token=. /migrate refuses web pages. Close codes 1000 and 1001 are
both a normal leave; 4006 is an origin refused.

SplatVisor: each user's session is managed like a small virtual machine of the GPU (libvirt's verbs):
  vGPU profiles   S, M, L: keyframe period 2, 1, 0.5 x --period, stride weight 1, 1, 2, and the expected PSNR of
                  the frames between keyframes (G24: about 2.56 dB per doubling of the keyframe rate). /user?profile=S
                  asks for one at join (default M); `profile` resizes a running session, if the GPU has room.
  states          running (gets keyframes), paused (no keyframes, its cached features stay on the GPU), suspended
                  (no keyframes, its features moved to host memory: the GPU memory comes back), queued (admitted
                  under --overcommit while the GPU is full; started when room frees up). Only running sessions count
                  in the load that admission, resume and resize check (and migrating ones, until they leave).
  commands        list, pause, resume, suspend, profile, snapshot, restore, snapshots, evict; a user's own page may
                  send {"event": "idle"} / {"event": "active"} (page hidden / shown): with --auto-suspend (off by
                  default) an idle session is suspended and resumed when it comes back, unless the operator changed
                  its state meanwhile. A page playing the scan game (G50) sends {"event": "wave", "keyframe": k}
                  when it shows the wave, recorded in the event log.
  snapshots       a session's cached features and its last SSU1 result, saved under --snapshots; restoring one into
                  a session shows that result and continues streaming from that state.
  live migration  `migrate` moves a session to another server process (`to`, a ws:// URL on loopback or given with
                  --peers, since the browser and its camera follow): the destination admits
                  it first (a reservation that counts in its load), the session stops asking for keyframes and
                  finishes the one in flight, its cached features are copied (stop-and-copy: StreamSplat rewrites
                  all of them at every keyframe, so pre-copy would resend everything, but nothing changes between
                  two keyframes), and the browser gets {"event": "migrate", "url", "token"} and reconnects to
                  <url>/user?resume=<token>. The destination continues the keyframe numbers and capture times (if the
                  next capture time has passed, it captures at once and shifts the user's times), so no keyframe
                  is lost. The source closes the old socket
                  (4004) if the browser has not left 10 s later; an unclaimed reservation expires after 30 s.
  hibernation     the whole server process off the GPU (NVIDIA's cuda-checkpoint, driver 550+): `hibernate` (or
                  --hibernate-after s with no running session) has the driver copy every GPU allocation of this
                  process (the model, CUDA graphs, paused sessions' features) to host memory and release the GPU;
                  the CPU side keeps serving the sockets. A user joining, a migration arriving or a command that
                  needs the GPU wakes it first (`wake` by hand). Transparent to the code above, unlike suspend,
                  which moves only one session's features and knows what they are.
  preemption      --preempt <pidfile>: a best-effort GPU tenant (bench/batch_job.py, in this container's PID
                  namespace) gets the GPU only while this server hibernates; waking checkpoints it off the GPU
                  first, hibernating restores it after. The tenant's code knows nothing of it (spot VMs).
                  --batch-poll s: how often an awake server asks cuda-checkpoint for the tenant's state (0, default: only
                  when its PID changes, at hibernate and at wake).
  ws /migrate     server to server: {"event": "offer", ...} answered {"ok", "token"}, then the features in binary
                  chunks and {"event": "end"}, answered {"ok"}; an offer must finish within 30 s, or its
                  reservation is dropped. Loopback only, as the server itself.

Models (--model): streamsplat (default, the configuration above), or a point-map model with per-user memory,
streamvggt or cut3r (bench/recon_engines.py), each drawn as one Gaussian per 2x2 pixels of its current view, or s2tok,
whose every update is the user's whole scene so far (a static SSU1 update, G43). One process serves one model; they run
side by side on one GPU, each on its own port.

  python -O bench/live_server.py [--port 8765] [--host 127.0.0.1] [--static viewer/dist] [--log events.jsonl]
(bench/live.sh starts it with the GPU, in the StreamSplat image, the recon image (streamvggt, cut3r) or the s2tok-live
image (s2tok).)
"""
import argparse, asyncio, collections, concurrent.futures, http, io, json, math, mimetypes, os, secrets, shutil, sys, threading, time
import urllib.parse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import capacity  # noqa: E402

WIDTH, HEIGHT = 512, 288
MAX_JPEG = 1 << 20
CHUNK = 512 << 10  # live migration: bytes per WebSocket message (the server's max_size is about 1 MiB)


def now():
    return time.time()


def weight_of(query, allowed):
    """The user's G32 weight from /user?weight=w: 1 unless allowed, else w clamped to [0.1, 100]; ValueError unless w
    is a finite number (an inf weight never advances its user's pass, so it would take the whole GPU)."""
    if not allowed or "weight" not in query:
        return 1.0
    weight = float(query["weight"][0])
    if not math.isfinite(weight):
        raise ValueError(f"weight {weight}")
    return min(capacity.WEIGHT_MAX, max(capacity.WEIGHT_MIN, weight))


# SplatVisor's vGPU profiles: (period as a multiple of --period, stride weight, dB added to --quality). G24 measured
# 2.56 dB per doubling of the keyframe rate on DAVIS val's frames between keyframes.
PROFILES = {"S": (2.0, 1.0, -2.56), "M": (1.0, 1.0, 0.0), "L": (0.5, 2.0, 2.56)}
STATES = ("running", "paused", "suspended", "queued", "migrating", "migrated")


def valid_offer(offer, model):
    """A migration offer of `model` (this server's), its numbers within what a server sends: positive period and
    weight, a finite quality for streamsplat and none (not measured) for the point-map models."""
    number = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
    release, quality = offer.get("next_release"), offer.get("quality")
    return (offer.get("model", "streamsplat") == model
            and (number(quality) if model == "streamsplat" else quality is None)
            and number(offer.get("period")) and 0.1 <= offer["period"] <= 60 and number(offer.get("weight"))
            and 0 < offer["weight"] <= 16 and isinstance(offer.get("next_keyframe"), int)
            and offer["next_keyframe"] >= 0 and isinstance(offer.get("bytes"), int) and 0 < offer["bytes"] <= 1 << 30
            and (release is None or number(release)))


def tensors_to(value, device):
    """A user's state (nested dicts, lists and tuples of tensors: capacity.row_of, or a recon model's caches) moved to
    `device`."""
    if isinstance(value, dict):
        return {key: tensors_to(item, device) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(tensors_to(item, device) for item in value)
    if hasattr(value, "to"):
        return value.to(device, non_blocking=False)
    return value


def tensors_bytes(value):
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, (list, tuple)):
        return sum(tensors_bytes(item) for item in value)
    return value.numel() * value.element_size() if hasattr(value, "numel") else 0


class User:
    def __init__(self, rank, socket, join, period, quality, weight, profile="M"):
        self.rank, self.socket, self.join, self.period, self.quality, self.weight = rank, socket, join, period, quality, weight
        self.phase, self.next_keyframe, self.waiting = 0.0, 0, None  # waiting: the keyframe asked for, not yet uploaded
        self.previous = None  # this user's cached features of its last keyframe (GPU thread only)
        self.releases = {}  # keyframe -> release time, until shown
        self.outbox, self.sending, self.active, self.task = collections.deque(maxlen=1), False, True, None
        self.profile, self.state, self.idle = profile, "running", False  # SplatVisor
        self.last_message, self.state_bytes = None, 0  # the last SSU1 result (for snapshots); cached features' size
        self.decoding, self.next_release = 0, None  # JPEGs on the decoder threads; the next capture's time
        self.idle_suspended = False  # suspended by its own page going to the background, not by the operator
        self.fresh_from = 0  # keyframes below it belong to a scene the user reset
        self.ran_thumb = None  # G61: the thumbnail of this user's last frame that ran the model
        # G62 --delta, GPU thread: the float rows this user last got (None: send the next one whole), its keyframe,
        # and --delta-check's scene rebuilt from the messages; last_full, the last whole one, is for snapshots
        self.mirror, self.sent, self.check, self.last_full = None, None, None, None


class Engine:
    """StreamSplat on the GPU, used by one thread only: prime(rgb, pixels) and update(user, rgb, pixels)."""

    def __init__(self, args):
        import torch
        sys.path.insert(0, str(capacity.STREAMSPLAT))
        import streamsplat_stages
        from model.depth_wrapper import DepthAnythingWrapper
        self.torch, self.stages = torch, streamsplat_stages
        self.opts = argparse.Namespace(bf16=True, nosync=True, graphs=True)
        model, _ = capacity.load_streamsplat(False, checkpointing=False)
        depth_model = DepthAnythingWrapper(args.depth_model).to("cuda")
        self.inputs = (model, depth_model, HEIGHT, WIDTH, None, None)
        self.predictor = streamsplat_stages.predictor_of(model)
        self.depth_hw = capacity.jpeg_depth_size(HEIGHT, WIDTH)
        self.weight_bytes = capacity.tensor_bytes(model, depth_model)
        pool = torch.cuda.graph_pool_handle()
        self.depth = streamsplat_stages.Graphed(lambda pixels: capacity.disparity_of(self.inputs, pixels, True), pool)
        self.pair = streamsplat_stages.Graphed(self._update, pool)
        self.stage_rgb = torch.empty((3, HEIGHT, WIDTH), dtype=torch.uint8).pin_memory()
        self.stage_pixels = torch.empty((3, *self.depth_hw), dtype=torch.uint8).pin_memory()

    def _update(self, rgb, disparity, previous):
        with capacity.model_context(self.opts):
            features = self.stages.encode_frames(self.predictor, rgb, capacity.per_frame_depth(disparity))
            return features, self.stages.pair_stage(self.predictor, previous, features)

    def decode(self, data):
        """One JPEG to the model's uint8 frame [3, 288, 512] and the depth model's [3, h, w], on the CPU (G30)."""
        import torch, torch.nn.functional as functional
        from torchvision.io import ImageReadMode, decode_jpeg
        rgb = decode_jpeg(torch.frombuffer(bytearray(data), dtype=torch.uint8), mode=ImageReadMode.RGB)
        if tuple(rgb.shape[1:]) != (HEIGHT, WIDTH):  # the browser should send 512x288; anything else is resized
            rgb = functional.interpolate(rgb[None].float(), size=(HEIGHT, WIDTH), mode="bilinear",
                                         align_corners=False)[0].round_().clamp_(0, 255).to(torch.uint8)
        pixels = functional.interpolate(rgb[None].float(), size=self.depth_hw, mode="bilinear", align_corners=False)[0]
        return rgb, pixels.round_().clamp_(0, 255).to(torch.uint8)

    def _upload(self, frame):
        self.stage_rgb.copy_(frame[0])
        self.stage_pixels.copy_(frame[1])
        rgb = self.stage_rgb.cuda(non_blocking=True)[None].float().div_(255)
        return rgb, self.depth(self.stage_pixels.cuda(non_blocking=True)[None])

    def prime(self, frame):
        """Features of a user's first keyframe (keyframe 0 starts the pair and yields no result)."""
        torch = self.torch
        with torch.no_grad():
            rgb, disparity = self._upload(frame)
            with capacity.model_context(argparse.Namespace(bf16=True, nosync=True, graphs=False)):
                features = self.stages.encode_frames(self.predictor, rgb, capacity.per_frame_depth(disparity))
            torch.cuda.synchronize()
        return capacity.row_of(features, 0, True)

    def update(self, previous, frame):
        """(features of this keyframe, pred_gs) for the pair (previous keyframe, this one); pred_gs is the graph's
        buffer, valid until the next update."""
        torch = self.torch
        with torch.no_grad():
            rgb, disparity = self._upload(frame)
            features, pred_gs = self.pair(rgb, disparity, previous)
            torch.cuda.synchronize()
        return capacity.row_of(features, 0, True), pred_gs


class Server:
    def __init__(self, args):
        self.args, self.loop = args, None
        self.users, self.controls, self.rejected = {}, {}, 0
        self.jobs, self.cond = {}, threading.Condition()  # rank -> (user, keyframe, release, frame): the newest only
        self.gpu_tasks = []  # SplatVisor: (function, asyncio future) run by the GPU thread between updates
        self.pending = {}  # live migration: token -> incoming session (offer, features), until its browser connects
        self.decoder = concurrent.futures.ThreadPoolExecutor(max_workers=args.decoders)
        import novelty, update_format
        self.update_format, self.novelty = update_format, novelty
        if args.model == "streamsplat":
            self.engine = Engine(args)
        else:  # the StreamSplat image has no recon code and needs none
            import recon_engines
            self.engine = recon_engines.ENGINES[args.model](args)
        self.service_estimate = self.warm_up()
        self.stride = capacity.Stride([1.0] * args.max_users) if args.policy == "wfq" else None
        self.last_served = -1
        self.epoch = now()
        self.log = open(args.log, "a") if args.log else None
        self.hibernated, self.hibernations, self.last_busy = False, 0, now()  # SplatVisor: the process off the GPU
        self.gpu_lock = None  # asyncio.Lock, made in main(): one hibernate or wake at a time
        self.batch = {"pid": None, "state": None}  # --preempt: the best-effort tenant's PID and CUDA state
        self.batch_queries, self.batch_polled = 0, 0.0  # cuda-checkpoint runs on the tenant; last --batch-poll

    # ---- GPU side ----
    def warm_up(self):
        """Records the CUDA graphs on real keyframes (the capacity clip) and returns the median update time."""
        import imageio.v2 as iio, numpy as np, torch
        from PIL import Image
        from torchvision.io import encode_jpeg
        frames = []
        for index, array in enumerate(iio.get_reader(self.args.video)):
            if index >= 8:
                break
            image = Image.fromarray(array).convert("RGB").resize((WIDTH, HEIGHT), Image.BILINEAR)
            data = encode_jpeg(torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).contiguous(), quality=90)
            frames.append(self.engine.decode(bytes(data.numpy())))
        previous, times = self.engine.prime(frames[0]), []
        for frame in frames[1:] * 3:
            start = now()
            previous, pred_gs = self.engine.update(previous, frame)
            self.update_format.encode(pred_gs, 0, "q8", {})
            times.append(now() - start)
        times = sorted(times[3:])
        return times[len(times) // 2]

    def gpu_loop(self):
        torch = self.engine.torch
        while True:
            with self.cond:
                while not self.jobs and not self.gpu_tasks:
                    self.cond.wait()
                tasks, self.gpu_tasks = self.gpu_tasks, []
            for function, future in tasks:  # SplatVisor: moves of cached features, snapshots
                try:
                    result = function()
                    self.loop.call_soon_threadsafe(lambda f=future, r=result: f.done() or f.set_result(r))
                except Exception as error:
                    self.loop.call_soon_threadsafe(lambda f=future, e=error: f.done() or f.set_exception(e))
            with self.cond:
                if not self.jobs:
                    continue
                ranks = sorted(self.jobs)
                if self.stride:
                    rank = self.stride.order(ranks, lambda rank: self.jobs[rank][2])[0]
                else:  # round-robin: the first rank after the last one served (G21)
                    rank = min(ranks, key=lambda r: (r - self.last_served - 1) % self.args.max_users)
                user, keyframe, release, frame = self.jobs.pop(rank)
            if not user.active or keyframe < user.fresh_from:
                continue
            thumb = None
            if self.args.novelty:
                frame, thumb = frame
            start = now()
            gated = self.gated(user, keyframe, thumb)
            owes_full = self.args.delta and user.mirror is None
            if (gated is not None or self.parked(user)) and not owes_full:
                end = now()
                extra = {"parked": True} if gated is None else {"gated": True, "novelty": gated}
                meta = dict(user=rank, keyframe=keyframe, release=release, server_end=end, **extra)
                if self.args.delta:
                    message = self.update_format.empty_delta({"base": user.sent, **meta})
                    user.sent = keyframe
                else:
                    message = self.update_format.rewrite(user.last_message, **meta)
                self.last_served = rank
                self.loop.call_soon_threadsafe(self.deliver, user, keyframe, release, end, now() - start, message,
                                               torch.cuda.memory_reserved(), extra)
                continue
            user.ran_thumb = thumb if thumb is not None else user.ran_thumb
            try:
                if user.previous is None or keyframe == 0:  # keyframe 0, or the user's first job to reach the GPU
                    user.previous = self.engine.prime(frame)
                    user.state_bytes = tensors_bytes(user.previous)
                    user.mirror = user.check = None
                    continue
                user.previous, pred_gs = self.engine.update(user.previous, frame)
                end = now()
                user.state_bytes = tensors_bytes(user.previous)  # StreamVGGT's caches grow until the window is full
                meta = {"user": rank, "keyframe": keyframe, "release": release, "server_end": end}
                if self.args.delta:
                    message, flags = self.delta_message(user, pred_gs, meta)
                else:
                    message, flags = self.update_format.encode(pred_gs, 0, "q8", meta), {}
            except torch.cuda.OutOfMemoryError as error:
                self.loop.call_soon_threadsafe(self.broadcast, {"event": "error", "msg": f"GPU out of memory: {error}"})
                continue
            except Exception as error:  # a bad frame must not stop the server
                self.loop.call_soon_threadsafe(self.broadcast, {"event": "error", "msg": f"user {rank}: {error!r}"})
                continue
            service = now() - start
            self.service_estimate = 0.8 * self.service_estimate + 0.2 * (end - start)
            self.last_served = rank
            if self.stride:
                self.stride.served(rank)
            header = pred_gs.get("_header", {}) if isinstance(pred_gs, dict) else {}
            self.loop.call_soon_threadsafe(self.deliver, user, keyframe, release, end, service, message,
                                           torch.cuda.memory_reserved(),
                                           {**{key: header[key] for key in ("tokens", "active") if key in header}, **flags})

    def delta_message(self, user, pred_gs, meta):
        """G62's --delta, on the GPU thread: (the message, its update event's extra keys, with changed: the tokens it
        carries). A full message when the user holds no scene from this server (a join, reset, restore or migration),
        else a static-delta of the tokens whose rows changed since its last message."""
        fmt = self.update_format
        rows = pred_gs.pop("_rows")
        full = user.mirror is None or len(rows["opacity"]) < len(user.mirror["opacity"])
        tokens = None if full else fmt.changed_tokens(rows, user.mirror)
        base = {} if full else {"base": user.sent}
        message, carried = fmt.encode_rows(rows, tokens, "q8", {**pred_gs["_header"], **base, **meta})
        flags = {"full": True} if full else {}
        flags["changed"] = len(rows["opacity"]) // fmt.PER_TOKEN if full else int(tokens.numel())
        if self.args.delta_check:
            self.check_delta(user, rows, message, carried, meta["keyframe"])
            flags["checked"] = True
        user.mirror = {name: value.clone() for name, value in rows.items()}
        user.sent = meta["keyframe"]
        return message, flags

    def check_delta(self, user, rows, message, carried, keyframe):
        """--delta-check: the scene rebuilt from the float rows every message carried (update_format.apply, a client's
        code) equals this update's visible rows bit for bit and its hidden ones are 0, and the message decodes to the
        rows it carried within half its own q8 step; otherwise, or if the check itself raises, the server stops with
        exit code 3."""
        try:
            problems = self.delta_problems(user, rows, message, carried)
        except Exception as error:
            problems = [repr(error)]
        if problems:
            text = f"user {user.rank} keyframe {keyframe}: --delta-check failed: {', '.join(problems)}"
            print(f"{time.strftime('%H:%M:%S')} DELTA_CHECK_FAILED {text}", flush=True)
            self.loop.call_soon_threadsafe(self.stop, text)
            raise SystemExit(3)

    def delta_problems(self, user, rows, message, carried):
        import numpy as np, torch
        fmt = self.update_format
        header, decoded = fmt.decode(message)
        sent = {name: value.cpu().numpy() for name, value in carried.items()}
        user.check = fmt.apply(user.check, header, sent)
        visible = rows["opacity"] > fmt.VISIBLE
        problems = [name for name in fmt.INDEX_FIELDS if name in sent and not np.array_equal(decoded[name], sent[name])]
        for name in fmt.STATIC_FIELDS:
            shown = torch.where(visible.reshape(-1, *[1] * (rows[name].dim() - 1)), rows[name], 0).cpu()
            if not torch.equal(torch.from_numpy(user.check[name]), shown):
                problems.append(f"{name} rebuilt")
            step = np.asarray(next(e for e in header["fields"] if e["name"] == name)["step"], np.float32)
            want = sent[name].reshape(-1, len(step))
            tolerance = step / 2 + np.abs(want).max(axis=0, initial=0) * 4e-6 + 1e-6  # float32 rounding of min + q * step
            if not (np.abs(decoded[name].reshape(want.shape) - want) <= tolerance).all():
                problems.append(f"{name} q8")
        return problems

    def stop(self, text):
        self.broadcast({"event": "error", "msg": text})
        os._exit(3)

    # ---- event loop side ----
    def price(self):
        """The update time admission charges every session: the measured estimate, or --service-floor if larger
        (G51: S2Tok's update grows with its scene, so the estimate taken while scenes are small undercharges)."""
        return max(self.service_estimate, self.args.service_floor)

    def load(self, extra=0.0):
        """The GPU share the running sessions take (paused, suspended and queued ones take none) and the incoming
        migrations reserve, plus `extra`."""
        running = sum(self.price() / user.period for user in self.users.values()
                      if user.state in ("running", "migrating"))  # a migration that fails resumes here
        incoming = sum(self.price() / p["offer"]["period"] for p in self.pending.values() if p["running"])
        return running + incoming + extra

    def fits(self, period, minus=0.0):
        """Whether one more running session at `period` keeps the load within --admission-margin (G19)."""
        return self.load(self.price() / period - minus) <= self.args.admission_margin

    def quality(self, profile):
        """The dB shown to a user at `profile`: StreamSplat's (G24); None (not measured) for the point-map models."""
        return self.args.quality + PROFILES[profile][2] if self.args.model == "streamsplat" else None

    def state(self, user):
        return {"rank": user.rank, "join": user.join, "period": user.period, "quality": user.quality,
                "profile": user.profile, "state": user.state, "weight": user.weight, "idle": user.idle,
                "state_bytes": user.state_bytes}

    def broadcast(self, message, binary=None):
        message = {"t": now(), **message}
        text = json.dumps(message)
        if self.log:
            self.log.write(text + "\n")
            self.log.flush()
        for socket, preview in list(self.controls.items()):
            asyncio.ensure_future(self.safe_send(socket, text))
            if binary is not None and preview["on"] and not preview["busy"]:
                preview["busy"] = True
                asyncio.ensure_future(self.preview_send(socket, preview, binary))

    async def safe_send(self, socket, data):
        try:
            await socket.send(data)
        except Exception:
            pass

    async def preview_send(self, socket, preview, data):
        await self.safe_send(socket, data)
        preview["busy"] = False

    def choose_phase(self, period, user=None):
        """G29's idea for live users: the phase in [0, period) on a 1/48 grid farthest from every other running
        user's."""
        others = [other.phase for other in self.users.values() if other is not user and other.state == "running"]
        best, best_gap = 0.0, -1.0
        for slot in range(48):
            phase = slot * period / 48
            gap = min((min(abs(phase - other) % period, period - abs(phase - other) % period) for other in others),
                      default=period)
            if gap > best_gap + 1e-9:
                best, best_gap = phase, gap
        return best

    async def capture_loop(self, user, first=None):
        """Ask for a keyframe every period, at the user's phase; one not uploaded by the next ask is dropped."""
        start = now() + 0.05
        cycles = math.ceil((start - self.epoch - user.phase) / user.period)
        release = self.epoch + user.phase + cycles * user.period if first is None else first
        while user.active:
            user.next_release = release
            await asyncio.sleep(max(0.0, release - now()))
            if not user.active:
                break
            if user.waiting is not None:
                self.broadcast({"event": "drop", "rank": user.rank, "keyframe": user.waiting, "stage": "queue"})
            user.waiting = user.next_keyframe
            user.next_keyframe += 1
            await self.safe_send(user.socket, json.dumps({"event": "capture", "t": now(), "keyframe": user.waiting}))
            release += user.period

    def uploaded(self, user, data):
        if user.waiting is None or len(data) > MAX_JPEG:  # nobody asked for it, or too large: ignored (#20)
            return
        keyframe, release = user.waiting, now()
        user.waiting = None
        user.decoding += 1
        future = self.decoder.submit(self.decode_and_thumb if self.args.novelty else self.engine.decode, data)
        future.add_done_callback(lambda done: self.loop.call_soon_threadsafe(self.decoded, user, keyframe, release, done))

    def decoded(self, user, keyframe, release, done):
        user.decoding -= 1
        if not user.active or user.state not in ("running", "migrating"):  # SplatVisor: paused while it was decoded
            return
        try:
            frame = done.result()
        except Exception as error:
            self.broadcast({"event": "error", "msg": f"user {user.rank}: keyframe {keyframe} is not a JPEG ({error!r})"})
            return
        with self.cond:
            old = self.jobs.get(user.rank)
            if old is not None and old[1] != 0:  # latest wins (G19); keyframe 0 is never replaced, it primes the user
                self.broadcast({"event": "drop", "rank": user.rank, "keyframe": old[1], "stage": "queue"})
            if old is not None and old[1] == 0:  # the user is still being primed: this keyframe is dropped
                self.broadcast({"event": "drop", "rank": user.rank, "keyframe": keyframe, "stage": "queue"})
                return
            self.jobs[user.rank] = (user, keyframe, release, frame)
            self.cond.notify()

    def decode_and_thumb(self, data):
        return self.engine.decode(data), self.novelty.thumb(data)

    def gated(self, user, keyframe, thumb):
        """G61's --novelty: the novelty of this upload against the user's last frame that ran the model, when it is
        below the threshold and there is a result to send again; None otherwise (the model runs)."""
        if (thumb is None or keyframe == 0 or user.previous is None or user.last_message is None
                or user.ran_thumb is None):
            return None
        value = self.novelty.novelty(thumb, user.ran_thumb)
        return value if value < self.args.novelty else None

    def parked(self, user):
        """G58's --park: a user whose S2Tok memory is full gets its last scene again and costs no model step, since no
        patch can enter a full memory."""
        return (self.args.park and user.previous is not None and user.last_message is not None
                and int(user.previous["tokens"].shape[0]) >= self.engine.model.config.max_scene_tokens)

    def deliver(self, user, keyframe, release, end, service, message, reserved, extra=None):
        if keyframe < user.fresh_from:
            return
        extra = extra or {}
        whole = not self.args.delta or extra.get("full")  # the monitor's preview cannot apply a delta
        self.broadcast({"event": "update", "rank": user.rank, "keyframe": keyframe, "latency": end - release,
                        "service": service, "batch": 1, "reserved": reserved, "bytes": len(message),
                        "state_bytes": user.state_bytes, **extra}, binary=message if whole else None)
        if not user.active:
            return
        user.last_message = message
        if extra.get("full"):  # it replaces every delta still queued
            user.last_full = message
            self.drop_outbox(user)
        user.releases[keyframe] = release
        for old in [k for k in user.releases if k < keyframe - 30]:
            del user.releases[old]
        if user.sending:  # at most one unsent result per user, the newer replacing the older; --delta queues all
            if len(user.outbox) == user.outbox.maxlen:
                self.broadcast({"event": "drop", "rank": user.rank, "keyframe": user.outbox[0][0], "stage": "send"})
            user.outbox.append((keyframe, message))
            return
        user.outbox.append((keyframe, message))
        asyncio.ensure_future(self.sender(user))

    def drop_outbox(self, user):
        for old, _ in user.outbox:
            self.broadcast({"event": "drop", "rank": user.rank, "keyframe": old, "stage": "send"})
        user.outbox.clear()

    async def sender(self, user):
        user.sending = True
        while user.outbox and user.active:
            _, message = user.outbox.popleft()
            try:
                await user.socket.send(message)
            except Exception:
                break
        user.sending = False

    def shown(self, user, keyframe):
        release = user.releases.pop(keyframe, None)
        if release is not None:
            self.broadcast({"event": "shown", "rank": user.rank, "keyframe": keyframe, "e2e": now() - release})

    async def handle_user(self, socket):
        args = self.args
        try:
            await self.wake("user joined")
        except ValueError as error:
            print(f"{time.strftime('%H:%M:%S')} cannot wake: {error}", flush=True)
            await socket.close(1011, "cannot wake the GPU")
            return
        query = urllib.parse.parse_qs(urllib.parse.urlparse(socket.path).query)
        incoming = None
        if "resume" in query:  # live migration: the browser of a session another server sent here
            incoming = self.pending.pop(query["resume"][0], None)
            if incoming is None or incoming.get("previous") is None:
                await socket.close(4005, "unknown or expired migration")
                return
        offer = incoming["offer"] if incoming else {}
        profile = offer.get("profile") or query.get("profile", ["M"])[0]
        if profile not in PROFILES:
            await socket.close(4002, "bad profile")
            return
        period = offer.get("period") or args.period * PROFILES[profile][0]
        if incoming:  # its reservation already counted in the load
            state = "running" if offer["state"] == "running" else offer["state"]
        else:
            queue = any(u.state == "queued" for u in self.users.values())  # a join does not overtake the queue
            state = "running" if self.fits(period) and not queue else "queued" if args.overcommit else None
        if state is None or len(self.users) >= args.max_users:
            self.rejected += 1
            self.broadcast({"event": "rejected", "load": self.load()})
            await socket.close(4001, "server full")
            return
        rank = next(r for r in range(args.max_users) if r not in self.users)
        try:
            explicit = "weight" in query and self.stride is not None and args.allow_weight
            weight = offer.get("weight") or (weight_of(query, True) if explicit else PROFILES[profile][1])
        except ValueError:
            await socket.close(4002, "bad weight")
            return
        user = User(rank, socket, now(), period, offer.get("quality", self.quality(profile)), weight, profile)
        user.state = state
        if args.delta:
            user.outbox = collections.deque()
        if incoming:
            user.previous, user.next_keyframe = incoming["previous"], offer["next_keyframe"]
            user.state_bytes = tensors_bytes(user.previous)
        if self.stride:  # a reused rank starts at the current pass, as a user back from idle does
            with self.cond:
                self.stride.weights[rank] = weight
                self.stride.passes[rank] = self.stride.virtual
        self.users[rank] = user
        await self.safe_send(socket, json.dumps({"event": "admitted", "t": now(), "rank": rank, "period": user.period,
                                                 "quality": user.quality, "width": WIDTH, "height": HEIGHT,
                                                 "profile": profile, "state": state, "migrated": bool(incoming)}))
        extra = {"migrated": {"loaded": incoming["loaded"], "offered": incoming["t"]}} if incoming else {}
        self.broadcast({"event": "admitted", **self.state(user), "load": self.load(), **extra})
        print(f"{time.strftime('%H:%M:%S')} user {rank} {'migrated in' if incoming else 'admitted'}, {state} "
              f"({len(self.users)} in service)", flush=True)
        if state == "running":  # a migrated session keeps its capture times, or captures at once if it missed one
            release = offer.get("next_release")
            first = None if release is None else max(release, now() + 0.01)
            self.start_capture(user, None if first is None else (first - self.epoch) % period, first)
        try:
            async for message in socket:
                if isinstance(message, bytes):
                    self.uploaded(user, message)
                else:
                    try:
                        event = json.loads(message)
                    except ValueError:
                        continue
                    if event.get("event") == "shown" and isinstance(event.get("keyframe"), int):
                        self.shown(user, event["keyframe"])
                    elif event.get("event") == "wave" and isinstance(event.get("keyframe"), int):
                        self.broadcast({"event": "wave", "rank": user.rank, "keyframe": event["keyframe"]})
                    elif event.get("event") in ("idle", "active"):
                        await self.user_idle(user, event["event"] == "idle")
                    elif event.get("event") == "reset":
                        await self.reset(user)
                    elif event.get("event") == "profile":  # a user resizing its own session
                        reply = await self.command({"cmd": "profile", "rank": rank, "profile": event.get("profile")})
                        if not reply["ok"]:
                            await self.safe_send(socket, json.dumps({**reply, "event": "refused", "t": now()}))
        except Exception:
            pass
        finally:  # any close code (1000, 1001, or a dropped connection) is a leave
            user.active = False
            if user.task:
                user.task.cancel()
            with self.cond:
                self.jobs.pop(rank, None)
            # on the GPU thread, after any update in flight writes them back; the User itself waits for the cyclic gc
            self.on_gpu(lambda: vars(user).update(previous=None, mirror=None, check=None))
            del self.users[rank]
            self.broadcast({"event": "left", "rank": rank, "migrated": user.state == "migrated"})
            print(f"{time.strftime('%H:%M:%S')} user {rank} left ({len(self.users)} in service)", flush=True)
            await self.promote()

    # ---- SplatVisor: session lifecycle ----
    def start_capture(self, user, phase=None, first=None):
        """(Re)start asking `user` for keyframes, at `phase` or one away from the other running users' (G29); the
        first at time `first` if given (a migrated session)."""
        if user.task:
            user.task.cancel()
        user.waiting = None
        user.phase = self.choose_phase(user.period, user) if phase is None else phase
        user.task = asyncio.ensure_future(self.capture_loop(user, first))

    def stop_capture(self, user):
        if user.task:
            user.task.cancel()
            user.task = None
        user.waiting = None
        with self.cond:
            self.jobs.pop(user.rank, None)

    def on_gpu(self, function):
        """Runs `function` on the GPU thread between two updates; an asyncio future of its result."""
        future = self.loop.create_future()
        with self.cond:
            self.gpu_tasks.append((function, future))
            self.cond.notify()
        return future

    async def set_state(self, user, state):
        """Moves a session between running, paused and suspended (with its cached features to host memory and
        back). Returns None, or why it cannot."""
        old = user.state
        if state == old:
            return None
        if state == "running" and not self.fits(user.period):
            return "the GPU is full"
        user.state = state  # first, so that the load counts it and a JPEG still decoding is dropped (decoded())
        if state in ("paused", "suspended", "queued"):
            self.stop_capture(user)
        if state == "suspended" and user.previous is not None:
            def to_host():
                torch = self.engine.torch
                user.previous = tensors_to(user.previous, "cpu")
                user.mirror = user.check = None  # G62: the next message after a resume is full
                torch.cuda.empty_cache()
                return torch.cuda.memory_allocated()
            await self.on_gpu(to_host)
        if old == "suspended" and user.previous is not None:
            await self.on_gpu(lambda: setattr(user, "previous", tensors_to(user.previous, "cuda")))
        if state == "running":
            self.start_capture(user)
        await self.safe_send(user.socket, json.dumps({"event": "config", "t": now(), "period": user.period,
                                                      "quality": user.quality, "profile": user.profile,
                                                      "state": state}))
        self.broadcast({"event": "state", **self.state(user), "load": self.load()})
        print(f"{time.strftime('%H:%M:%S')} user {user.rank}: {old} -> {state}", flush=True)
        if old == "running":
            await self.promote()
        return None

    async def promote(self):
        """Starts queued sessions, oldest first, while the GPU has room (--overcommit)."""
        for user in sorted((u for u in self.users.values() if u.state == "queued"), key=lambda u: u.join):
            if not self.fits(user.period):
                break
            await self.set_state(user, "running")

    async def reset(self, user):
        """Drops the user's scene: its queued and in-flight keyframes, its unsent result and its model state; the
        next keyframe primes a new one."""
        user.fresh_from, user.waiting, user.last_message = user.next_keyframe, None, None
        user.outbox.clear()
        with self.cond:
            self.jobs.pop(user.rank, None)
        await self.on_gpu(lambda: setattr(user, "previous", None))
        await self.safe_send(user.socket, json.dumps({"event": "reset", "t": now(), "keyframe": user.fresh_from}))
        self.broadcast({"event": "reset", "rank": user.rank, "keyframe": user.fresh_from})

    async def user_idle(self, user, idle):
        user.idle = idle
        if not self.args.auto_suspend:
            return
        if not idle:
            await self.wake(f"user {user.rank} back")
        if idle and user.state == "running":
            await self.set_state(user, "suspended")
            user.idle_suspended = True
        elif not idle and user.state == "suspended" and user.idle_suspended:  # not one the operator suspended
            user.idle_suspended = False
            if await self.set_state(user, "running"):  # no room: wait in the queue
                await self.set_state(user, "queued")

    async def set_profile(self, user, profile):
        period = self.args.period * PROFILES[profile][0]
        if user.state == "running" and not self.fits(period, minus=self.price() / user.period):
            return "the GPU is full"
        smaller = period > user.period
        user.profile, user.period = profile, period
        user.quality = self.quality(profile)
        user.weight = PROFILES[profile][1]
        if self.stride:
            with self.cond:
                self.stride.weights[user.rank] = user.weight
        if user.state == "running":
            self.start_capture(user)
        await self.safe_send(user.socket, json.dumps({"event": "config", "t": now(), "period": user.period,
                                                      "quality": user.quality, "profile": profile,
                                                      "state": user.state}))
        self.broadcast({"event": "state", **self.state(user), "load": self.load()})
        print(f"{time.strftime('%H:%M:%S')} user {user.rank}: profile {profile}", flush=True)
        if smaller:
            await self.promote()
        return None

    def snapshot_path(self, name):
        if not name or not all(c.isalnum() or c in "-_" for c in name):
            raise ValueError(f"bad snapshot name {name!r}")
        return Path(self.args.snapshots) / f"{name}.pt"

    async def snapshot(self, user, name):
        if user.previous is None or user.last_message is None:
            raise ValueError("no result yet")
        path = self.snapshot_path(name)
        # ponytail: under --delta the picture is the session's last full message, older than its scene; a restore's
        # next result is full again, so the picture catches up one keyframe later
        message = user.last_full if self.args.delta else user.last_message
        meta = {"rank": user.rank, "profile": user.profile, "t": now(), "model": self.args.model}

        def save():
            torch = self.engine.torch
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"previous": tensors_to(user.previous, "cpu"), "ssu": bytes(message), "meta": meta}, path)
            return path.stat().st_size
        return await self.on_gpu(save)

    async def restore(self, user, name):
        path = self.snapshot_path(name)
        if not path.is_file():
            raise ValueError(f"no snapshot {name}")

        def load():
            saved = self.engine.torch.load(path, map_location="cpu")
            model = saved["meta"].get("model", "streamsplat")
            if model != self.args.model:
                raise ValueError(f"snapshot {name} is of {model}, not {self.args.model}")
            device = "cpu" if user.state == "suspended" else "cuda"
            user.previous = tensors_to(saved["previous"], device)
            user.state_bytes = tensors_bytes(user.previous)
            user.mirror = user.check = None
            return saved["ssu"]
        message = self.update_format.rewrite(await self.on_gpu(load), user=user.rank, keyframe=-1, restored=name)
        if self.args.delta:  # the queued deltas apply to the scene the picture replaces; the next message is full
            self.drop_outbox(user)
        user.last_message = user.last_full = message
        await self.safe_send(user.socket, message)  # the snapshot's picture, at once
        self.broadcast({"event": "restored", "rank": user.rank, "name": name}, binary=message)
        return len(message)

    async def migrate(self, user, url, public=None):
        """Live migration of `user` to the server at `url` (see the module's docstring); `public` is the URL the
        browser should use, if not `url`. Returns the token, the bytes copied and the timeline."""
        import websockets
        if not isinstance(url, str) or not url.startswith(("ws://", "wss://")):
            raise ValueError("migrate needs `to`, a ws:// URL of another server")
        if not self.peer_allowed(url):
            raise ValueError(f"{url} is not a peer (loopback, or one given with --peers)")
        if user.state not in ("running", "paused", "suspended") or user.previous is None:
            raise ValueError(f"cannot migrate a {user.state} session" if user.previous is not None else "no state yet")
        was, times = user.state, {"start": now()}
        if user.task:  # no more captures; the keyframe in flight (asked, uploaded, decoding or queued) finishes
            user.task.cancel()
            user.task = None
        user.state = "migrating"
        deadline = now() + user.period + 1.0
        while (user.waiting is not None or user.decoding or user.rank in self.jobs) and now() < deadline:
            await asyncio.sleep(0.002)
        user.waiting = None
        times["quiet"] = now()

        def pack():  # on the GPU thread, after the update in flight
            buffer = io.BytesIO()
            self.engine.torch.save(tensors_to(user.previous, "cpu"), buffer)
            return buffer.getvalue()
        blob = await self.on_gpu(pack)
        times["packed"] = now()
        if not user.active:  # left while its keyframe finished: nothing to move, nothing to reserve
            raise ValueError("the user left")
        offer = {"event": "offer", "model": self.args.model, "profile": user.profile, "period": user.period,
                 "quality": user.quality, "weight": user.weight, "state": was, "next_keyframe": user.next_keyframe,
                 "next_release": user.next_release if was == "running" else None, "bytes": len(blob)}
        try:
            async with websockets.connect(url.rstrip("/") + "/migrate", max_size=None, compression=None) as peer:
                await peer.send(json.dumps(offer))
                answer = json.loads(await peer.recv())
                times["reserved"] = now()
                if answer["ok"] and not user.active:  # closing the socket drops the destination's reservation
                    answer = {"ok": False, "error": "the user left"}
                if answer["ok"]:
                    for start in range(0, len(blob), CHUNK):
                        await peer.send(blob[start:start + CHUNK])
                    await peer.send(json.dumps({"event": "end"}))
                    answer = json.loads(await peer.recv())
        except Exception as error:
            answer = {"ok": False, "error": f"cannot reach {url}: {error!r}"}
        if not answer["ok"]:  # the session stays here, as it was
            user.state = was
            if was == "running":
                self.start_capture(user)
            raise ValueError(f"destination: {answer['error']}")
        times["copied"] = now()
        user.state = "migrated"
        await self.safe_send(user.socket, json.dumps({"event": "migrate", "t": now(), "url": public or url,
                                                      "token": answer["token"]}))
        self.broadcast({"event": "state", **self.state(user), "load": self.load()})
        print(f"{time.strftime('%H:%M:%S')} user {user.rank}: migrated to {url} ({len(blob) / 2**20:.1f} MiB, "
              f"{(times['copied'] - times['start']) * 1000:.0f} ms)", flush=True)
        asyncio.ensure_future(self.close_later(user, 10.0, 4004, "migrated"))
        if was == "running":
            await self.promote()
        return {"token": answer["token"], "bytes": len(blob), "times": times}

    def peer_allowed(self, url):
        """Where a session may be sent (its browser follows, camera included): loopback, or --peers."""
        host = urllib.parse.urlparse(url).hostname
        return host in ("127.0.0.1", "localhost", "::1") or any(url.rstrip("/") == p.rstrip("/") for p in self.args.peers)

    async def close_later(self, user, delay, code, reason):
        await asyncio.sleep(delay)
        if user.active:
            await user.socket.close(code, reason)

    async def handle_migrate(self, socket):
        """The destination side of a live migration."""
        token = None
        if socket.request_headers.get("Origin") is not None:  # servers send none; a web page may not reserve room
            await socket.close(4006, "origin not allowed")
            return
        try:
            await self.wake("migration arriving")
            offer = json.loads(await asyncio.wait_for(socket.recv(), 10.0))
            running = offer.get("state") == "running"
            if offer.get("event") != "offer" or offer.get("profile") not in PROFILES:
                raise ValueError("bad offer")
            if offer.get("model", "streamsplat") != self.args.model:
                raise ValueError(f"this server runs {self.args.model}, not {offer.get('model', 'streamsplat')}")
            if not valid_offer(offer, self.args.model):
                raise ValueError("bad offer")
            if offer.get("state") not in ("running", "paused", "suspended"):
                raise ValueError(f"cannot take a {offer.get('state')} session")
            if running and not self.fits(offer["period"]):
                raise ValueError("the GPU is full")
            if len(self.users) + len(self.pending) >= self.args.max_users:
                raise ValueError("too many users")
            token = secrets.token_urlsafe(12)
            self.pending[token] = {"offer": offer, "running": running, "previous": None, "t": now()}
            await socket.send(json.dumps({"ok": True, "token": token}))
            chunks = []

            async def receive():
                while True:
                    message = await socket.recv()
                    if isinstance(message, bytes):
                        chunks.append(message)
                    elif json.loads(message).get("event") == "end":
                        return
            await asyncio.wait_for(receive(), 30.0)  # an offer left open does not pin its reservation
            blob = b"".join(chunks)
            if len(blob) != offer["bytes"]:
                raise ValueError(f"got {len(blob)} of {offer['bytes']} bytes")

            def unpack():
                features = self.engine.torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
                return tensors_to(features, "cpu" if offer["state"] == "suspended" else "cuda")
            previous = await self.on_gpu(unpack)
            if token not in self.pending:
                raise ValueError("reservation expired")
            self.pending[token].update(previous=previous, loaded=now())
            await socket.send(json.dumps({"ok": True, "token": token}))
            asyncio.ensure_future(self.expire(token, 30.0))
        except Exception as error:
            if self.pending.pop(token, None) is not None:
                await self.promote()  # its reserved room goes to the queue
            await self.safe_send(socket, json.dumps({"ok": False, "error": str(error) or type(error).__name__}))

    async def expire(self, token, delay):
        await asyncio.sleep(delay)
        if self.pending.pop(token, None) is not None:
            print(f"{time.strftime('%H:%M:%S')} migration {token[:6]}: nobody came, reservation dropped", flush=True)
            await self.promote()

    # ---- SplatVisor: the whole process off the GPU ----
    async def cuda_checkpoint(self, *arguments):
        """Runs NVIDIA's cuda-checkpoint; its output, or ValueError."""
        tool = shutil.which(self.args.cuda_checkpoint)
        if tool is None:
            raise ValueError(f"no {self.args.cuda_checkpoint} (NVIDIA/cuda-checkpoint; bench/live.sh mounts it from "
                             "$CUDA_CHECKPOINT)")
        process = await asyncio.create_subprocess_exec(tool, *arguments, stdout=asyncio.subprocess.PIPE,
                                                       stderr=asyncio.subprocess.PIPE)
        out, err = await process.communicate()
        if process.returncode != 0 or err.strip():
            raise ValueError(f"cuda-checkpoint: {(out + err).decode().strip() or process.returncode}")
        return out.decode().strip()

    async def toggle(self):
        """cuda-checkpoint --toggle on this process: running <-> checkpointed (its GPU memory in host memory)."""
        text = await self.cuda_checkpoint("--toggle", "--pid", str(os.getpid()))
        if text:
            raise ValueError(f"cuda-checkpoint: {text}")

    async def set_batch(self, running, reason):
        """--preempt: puts the best-effort tenant in `running` (True) or checkpointed (False) state."""
        if not self.args.preempt:
            return
        try:
            pid = int(Path(self.args.preempt).read_text())
            os.kill(pid, 0)
        except (OSError, ValueError):
            self.batch = {"pid": None, "state": None}
            return
        try:
            self.batch_queries += 1
            state = await self.cuda_checkpoint("--get-state", "--pid", str(pid))
            want = "running" if running else "checkpointed"
            ms = None
            if state != want and state in ("running", "checkpointed"):
                start = now()
                self.batch_queries += 1
                await self.cuda_checkpoint("--toggle", "--pid", str(pid))
                ms, state = (now() - start) * 1000, want
                print(f"{time.strftime('%H:%M:%S')} batch {pid} {'restored' if running else 'preempted'} ({reason}): "
                      f"{ms:.0f} ms", flush=True)
        except ValueError as error:
            print(f"{time.strftime('%H:%M:%S')} batch {pid}: {error}", flush=True)
            return
        if self.batch != {"pid": pid, "state": state} or ms is not None:
            self.batch = {"pid": pid, "state": state}
            self.broadcast({"event": "batch", **self.batch, "ms": ms, "reason": reason})

    async def hibernate(self, reason):
        """Moves this process's whole GPU state to host memory; only while no session is running."""
        async with self.gpu_lock:
            if self.hibernated:
                return {"hibernated": True}
            busy = [u.rank for u in self.users.values() if u.state in ("running", "migrating")]
            if busy or self.pending:
                raise ValueError(f"sessions {busy} are running" if busy else "a migration is arriving")
            torch = self.engine.torch
            reserved = torch.cuda.memory_reserved()
            await self.on_gpu(torch.cuda.synchronize)  # the GPU thread is between updates and idle
            start = now()
            await self.toggle()
            self.hibernated, self.hibernations = True, self.hibernations + 1
            ms = (now() - start) * 1000
            await self.set_batch(True, "server hibernated")
        self.broadcast({"event": "server", "hibernated": True, "ms": ms, "reason": reason, "reserved": reserved})
        print(f"{time.strftime('%H:%M:%S')} hibernated ({reason}): {ms:.0f} ms, {reserved / 2**20:.0f} MiB of tensors "
              "plus the CUDA context off the GPU", flush=True)
        return {"hibernated": True, "ms": ms, "reserved": reserved}

    async def wake(self, reason):
        async with self.gpu_lock:  # no unlocked shortcut: a hibernate in progress finishes first, then is undone
            if not self.hibernated:
                return {"hibernated": False}
            start = now()
            await self.set_batch(False, reason)  # the GPU back from the best-effort tenant first
            await self.toggle()
            self.hibernated, self.last_busy = False, now()
            ms = (now() - start) * 1000
        self.broadcast({"event": "server", "hibernated": False, "ms": ms, "reason": reason})
        print(f"{time.strftime('%H:%M:%S')} woke ({reason}): {ms:.0f} ms", flush=True)
        return {"hibernated": False, "ms": ms}

    def batch_due(self):
        """--batch-poll s: every s seconds; 0: only when the tenant's PID file names another live process."""
        if self.args.batch_poll > 0:
            return now() - self.batch_polled >= self.args.batch_poll
        try:
            pid = int(Path(self.args.preempt).read_text())
            os.kill(pid, 0)
        except (OSError, ValueError):
            pid = None
        return pid != self.batch["pid"]

    async def auto_hibernate(self):
        """--hibernate-after s: hibernates once no session has been running for s seconds; --preempt: keeps the
        best-effort tenant checkpointed while this server is awake (it may start after the server)."""
        while True:
            await asyncio.sleep(0.5)
            if self.args.preempt and not self.gpu_lock.locked() and self.batch_due():
                async with self.gpu_lock:
                    self.batch_polled = now()
                    await self.set_batch(self.hibernated, "server hibernated" if self.hibernated else "server awake")
            if self.args.hibernate_after <= 0:
                continue
            busy = any(u.state in ("running", "migrating") for u in self.users.values()) or self.pending or self.jobs
            if busy or self.hibernated:
                self.last_busy = now() if busy else self.last_busy
                continue
            if now() - self.last_busy >= self.args.hibernate_after:
                try:
                    await self.hibernate(f"no running session for {self.args.hibernate_after:g} s")
                except ValueError as error:
                    print(f"{time.strftime('%H:%M:%S')} cannot hibernate: {error}", flush=True)
                    self.last_busy = now()

    async def command(self, m):
        """One SplatVisor command (from /control or a user's own page). Returns the reply."""
        cmd, rank = m.get("cmd"), m.get("rank")
        user = self.users.get(rank) if isinstance(rank, int) else None
        reply = {"event": "reply", "id": m.get("id"), "cmd": cmd, "rank": rank, "ok": True}
        try:
            if cmd not in ("list", "snapshots", "hibernate", "wake"):
                await self.wake(f"command {cmd}")
            if user is not None and cmd in ("pause", "suspend", "resume"):
                user.idle_suspended = False  # the operator's state; the page coming back does not undo it
            if cmd == "list":
                reply["users"] = [self.state(u) for u in self.users.values()]
                reply["load"], reply["service"] = self.load(), self.service_estimate
                reply["gpu_allocated"] = self.engine.torch.cuda.memory_allocated()
                reply["hibernated"], reply["hibernations"] = self.hibernated, self.hibernations
                reply["batch"], reply["batch_queries"] = self.batch, self.batch_queries
            elif cmd == "hibernate":
                reply.update(await self.hibernate("operator"))
            elif cmd == "wake":
                reply.update(await self.wake("operator"))
            elif cmd == "snapshots":
                folder = Path(self.args.snapshots)
                reply["snapshots"] = sorted(p.stem for p in folder.glob("*.pt")) if folder.is_dir() else []
            elif user is None:
                raise ValueError(f"no user {rank}")
            elif cmd in ("pause", "suspend"):
                why = await self.set_state(user, "paused" if cmd == "pause" else "suspended")
                if why:
                    raise ValueError(why)
            elif cmd == "resume":
                why = await self.set_state(user, "running")
                if why:
                    raise ValueError(why)
            elif cmd == "profile":
                if m.get("profile") not in PROFILES:
                    raise ValueError(f"profile must be one of {', '.join(PROFILES)}")
                why = await self.set_profile(user, m["profile"])
                if why:
                    raise ValueError(why)
            elif cmd == "snapshot":
                name = m.get("name") or f"user{rank}-{time.strftime('%H%M%S')}"
                reply["name"], reply["bytes"] = name, await self.snapshot(user, name)
            elif cmd == "restore":
                reply["bytes"] = await self.restore(user, m.get("name"))
            elif cmd == "evict":
                await user.socket.close(4003, "evicted by the operator")
            elif cmd == "migrate":
                reply.update(await self.migrate(user, m.get("to"), m.get("public")))
            else:
                raise ValueError(f"unknown command {cmd!r}")
        except Exception as error:
            reply.update(ok=False, error=str(error))
        return reply

    def control_allowed(self, socket, query):
        """/control from a web page only from this server's own pages (or --allow-origin); tools send no Origin."""
        headers = socket.request_headers
        origin, host = headers.get("Origin"), headers.get("Host")
        return origin is None or urllib.parse.urlparse(origin).netloc == host or origin in self.args.allow_origin

    async def handle_control(self, socket):
        query = urllib.parse.parse_qs(urllib.parse.urlparse(socket.path).query)
        if not self.control_allowed(socket, query):
            await socket.close(4006, "origin not allowed")
            return
        token = self.args.control_token
        operator = token is None or secrets.compare_digest(query.get("token", [""])[0], token)
        self.controls[socket] = {"on": query.get("preview") == ["1"], "busy": False}
        await self.safe_send(socket, json.dumps({"event": "snapshot", "t": now(),
                                                 "users": [self.state(user) for user in self.users.values()],
                                                 "load": self.load(), "profiles": PROFILES,
                                                 "hibernated": self.hibernated, "batch": self.batch}))
        try:
            async for message in socket:  # SplatVisor commands
                if isinstance(message, bytes):
                    continue
                try:
                    m = json.loads(message)
                except ValueError:
                    continue
                if isinstance(m, dict) and "cmd" in m:
                    if operator or m["cmd"] in ("list", "snapshots"):
                        reply = await self.command(m)
                    else:
                        reply = {"event": "reply", "id": m.get("id"), "cmd": m["cmd"], "rank": m.get("rank"),
                                 "ok": False, "error": "needs the control token (/control?token=...)"}
                    await self.safe_send(socket, json.dumps({"t": now(), **reply}))
        except Exception:
            pass
        finally:
            self.controls.pop(socket, None)

    async def handler(self, socket):
        route = urllib.parse.urlparse(socket.path).path
        if route == "/user":
            await self.handle_user(socket)
        elif route == "/control":
            await self.handle_control(socket)
        elif route == "/migrate":
            await self.handle_migrate(socket)
        else:
            await socket.close(1008, "unknown route")

    def static(self, path, headers):
        """Plain HTTP for every path but the two WebSocket routes: the viewer's built files."""
        route = urllib.parse.urlparse(path).path
        if route in ("/user", "/control", "/migrate"):
            return None
        if route == "/sample.mp4" and Path(self.args.video).is_file():  # the user page's 範例影片: the warm-up clip
            return http.HTTPStatus.OK, [("Content-Type", "video/mp4"), ("Cache-Control", "max-age=3600"),
                                        ("Cross-Origin-Resource-Policy", "same-origin")], Path(self.args.video).read_bytes()
        root = Path(self.args.static).resolve() if self.args.static else None
        if root is None:
            return http.HTTPStatus.NOT_FOUND, [("Content-Type", "text/plain")], b"SplatServe: WebSocket routes /user and /control\n"
        target = (root / route.lstrip("/")).resolve()
        if target.is_dir():
            target = target / "index.html"
        if root not in target.parents and target != root or not target.is_file():
            return http.HTTPStatus.NOT_FOUND, [("Content-Type", "text/plain")], b"not found\n"
        kind = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        return http.HTTPStatus.OK, [("Content-Type", kind), ("Cache-Control", "no-cache"),  # as the viewer's vite server
                                    ("Cross-Origin-Opener-Policy", "same-origin"),
                                    ("Cross-Origin-Embedder-Policy", "require-corp")], target.read_bytes()

    async def main(self):
        import websockets
        self.loop = asyncio.get_running_loop()
        self.gpu_lock = asyncio.Lock()
        threading.Thread(target=self.gpu_loop, daemon=True).start()
        if self.args.hibernate_after > 0 or self.args.preempt:
            asyncio.ensure_future(self.auto_hibernate())
        async with websockets.serve(self.handler, self.args.host, self.args.port, max_size=MAX_JPEG + 4096,
                                    compression=None, process_request=self.static, ping_interval=20, ping_timeout=60):
            print(f"{time.strftime('%H:%M:%S')} SplatServe on {self.args.host}:{self.args.port}: one update "
                  f"{self.service_estimate * 1000:.1f} ms, charged {self.price() * 1000:.1f} ms, admits about "
                  f"{int(self.args.admission_margin / self.price() * self.args.period)} users at "
                  f"{self.args.period} s, model {self.args.model}, depth {self.args.depth_model}, policy "
                  f"{self.args.policy}", flush=True)
            await asyncio.Future()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--static", help="the viewer's built files, served over HTTP on the same port")
    parser.add_argument("--period", type=float, default=1.0, help="seconds between a user's keyframes")
    parser.add_argument("--quality", type=float, default=17.7,
                        help="streamsplat: dB shown to users (G24: novel frames at 1 Hz)")
    parser.add_argument("--model", choices=["streamsplat", "streamvggt", "cut3r", "s2tok"], default="streamsplat")
    parser.add_argument("--scene-tokens", type=int, default=4000,
                        help="s2tok: the scene memory's cap in tokens, 32 Gaussians each (G43; 4000 is the release's)")
    parser.add_argument("--window", type=int, default=9,
                        help="streamvggt: frames kept in the KV caches besides frame 0 (G37's trimmed cache)")
    parser.add_argument("--weights", help="streamvggt, cut3r, s2tok: the weights (default under third_party/weights)")
    parser.add_argument("--depth-model", choices=["vitl", "vitb", "vits"], default="vits", help="streamsplat only")
    parser.add_argument("--admission-margin", type=float, default=0.89, help="G16's share of the measured rate")
    parser.add_argument("--service-floor", type=float, default=0.0,
                        help="seconds: the least update time admission charges each session (G51: a full scene's "
                             "update for s2tok); 0 charges the measured estimate alone")
    parser.add_argument("--active-tokens", type=int, default=0,
                        help="s2tok: run only this many scene tokens through the network each update (G56's partial "
                             "update, bench/s2tok_partial.py); 0 runs all of them")
    parser.add_argument("--select", choices=["attn", "recent", "random"], default="attn",
                        help="--active-tokens: choose them by the admission head's attention, the newest, or at random")
    parser.add_argument("--seed", type=int, default=0,
                        help="--select random: the n-th scene this server starts (the warm-up's first) draws from seed + n")
    parser.add_argument("--park", action="store_true",
                        help="s2tok: a user whose memory is full gets its last scene again, with no model step (G58)")
    parser.add_argument("--novelty", type=float, default=0.0,
                        help="G61: skip the model for an upload whose 32x18 thumbnail differs from the user's last frame "
                             "that ran it by less than this (grey levels, the largest cell), sending the last result again; "
                             "0 is off")
    parser.add_argument("--delta", action="store_true",
                        help="s2tok: send each user its scene once, then only the tokens changed since its last message "
                             "(G62, static-delta in docs/update-format.md)")
    parser.add_argument("--delta-check", action="store_true",
                        help="--delta: rebuild each user's scene from its messages on the CPU every update and exit with "
                             "code 3 unless it equals the update bit for bit (G62's smoke; slow)")
    parser.add_argument("--policy", choices=["rr", "wfq"], default="rr")
    parser.add_argument("--allow-weight", action="store_true",
                        help="with --policy wfq: take each user's weight from /user?weight=w; off, every user weighs 1")
    parser.add_argument("--max-users", type=int, default=64)
    parser.add_argument("--decoders", type=int, default=2, help="CPU threads decoding JPEGs")
    parser.add_argument("--video", default=str(capacity.VIDEO), help="frames for the warm-up")
    parser.add_argument("--log", help="append every /control event as one JSON line")
    parser.add_argument("--overcommit", action="store_true",
                        help="SplatVisor: admit users while the GPU is full, queued until running sessions make room")
    parser.add_argument("--auto-suspend", action=argparse.BooleanOptionalAction, default=False,
                        help="SplatVisor: suspend a session while its page is hidden, resume it when shown")
    parser.add_argument("--hibernate-after", type=float, default=0,
                        help="SplatVisor: seconds with no running session before the process leaves the GPU (0: never)")
    parser.add_argument("--preempt", help="SplatVisor: PID file of a best-effort GPU tenant (bench/batch.sh) that runs "
                                           "only while this server hibernates")
    parser.add_argument("--batch-poll", type=float, default=0,
                        help="SplatVisor: seconds between state checks of the --preempt tenant while awake (0, the "
                             "default: only when its PID changes; G40: checks every 0.5 s doubled the users' p95)")
    parser.add_argument("--cuda-checkpoint", default="cuda-checkpoint", help="NVIDIA's cuda-checkpoint binary")
    parser.add_argument("--snapshots", default="outputs/live/snapshots", help="SplatVisor: where snapshots are saved")
    parser.add_argument("--control-token", help="SplatVisor: /control commands other than list need ?token=<this>")
    parser.add_argument("--allow-origin", action="append", default=["http://localhost:5173", "http://127.0.0.1:5173"],
                        help="a web page origin, besides this server's own, that may open /control (vite's by default)")
    parser.add_argument("--peers", action="append", default=[],
                        help="SplatVisor: a ws:// URL sessions may migrate to, besides loopback ones")
    args = parser.parse_args()
    if (args.hibernate_after > 0 or args.preempt) and shutil.which(args.cuda_checkpoint) is None:
        parser.error(f"--hibernate-after and --preempt need NVIDIA's cuda-checkpoint ({args.cuda_checkpoint} not found; "
                     "bench/live.sh mounts it from $CUDA_CHECKPOINT)")
    if (args.active_tokens or args.park) and args.model != "s2tok":
        parser.error("--active-tokens and --park need --model s2tok")
    if args.delta and args.model != "s2tok":
        parser.error("--delta needs --model s2tok: the other models' Gaussians do not outlive an update")
    if args.delta_check and not args.delta:
        parser.error("--delta-check needs --delta")
    if args.allow_weight and args.policy != "wfq":
        parser.error("--allow-weight needs --policy wfq")
    if args.window < 1:
        parser.error("--window must be at least 1")
    server = Server(args)
    asyncio.run(server.main())


if __name__ == "__main__":
    main()
