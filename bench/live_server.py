"""The live SplatServe server (issue #20): real browsers connect, upload keyframes as JPEGs, and get StreamSplat
updates back as SSU1 frames, on one RTX 6000 Ada. bench/capacity.py measures the same server with simulated users;
this module puts the pieces those experiments kept behind one WebSocket port:

  G16/G22  OptD (feature cache, bf16, CUDA graphs, no host waits) with page-locked staging buffers;
  G23      --depth-model (vits by default: capacity 15 to 23 at the same mean DAVIS PSNR as vitl);
  G19      admission: a user is admitted only while (admitted + 1) / period <= margin x the measured update rate;
           a keyframe still queued when its user's next one arrives is dropped (latest wins);
  G21/G32  the GPU loop takes users round-robin, or by weight (--policy wfq: stride scheduling);
  G29      each user's capture phase is chosen where the other users' phases are farthest away;
  G30      each JPEG is decoded and resized on a CPU thread when it arrives, not in the GPU loop;
  G20      updates are sent as SSU1 q8 (docs/update-format.md); at most one unsent result per user, newer replaces older.

Routes, on one port (default 127.0.0.1:8765), as issue #20 and its comments fix them:
  ws /user[?weight=w]    one browser per user: admitted / capture / config (JSON) and SSU1 (binary) down; JPEG
                         (binary, after a capture) and {"event": "shown", "keyframe": k} up. Rejected: close 4001.
                         w counts only with --policy wfq --allow-weight, clamped to [0.1, 100]; not a finite
                         number: close 4002.
  ws /control[?preview=1] dashboards: snapshot / admitted / rejected / config / left / update / shown / drop / error;
                         with preview=1 also every SSU1 result, the same bytes the user gets.
  GET /sample.mp4        the --video clip (KITTI-360 by default), the user page's 範例影片.
  GET anything else      the files under --static (the viewer's `npm run build` output), index.html for "/".
The WebSocket routes accept any Origin (the pages may come from another port), and close codes 1000 and 1001 are
both a normal leave.

  python -O bench/live_server.py [--port 8765] [--host 127.0.0.1] [--static viewer/dist] [--log events.jsonl]
(bench/live.sh starts it in the StreamSplat image with the GPU.)
"""
import argparse, asyncio, concurrent.futures, http, json, math, mimetypes, sys, threading, time, urllib.parse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import capacity  # noqa: E402

WIDTH, HEIGHT = 512, 288
MAX_JPEG = 1 << 20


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


class User:
    def __init__(self, rank, socket, join, period, quality, weight):
        self.rank, self.socket, self.join, self.period, self.quality, self.weight = rank, socket, join, period, quality, weight
        self.phase, self.next_keyframe, self.waiting = 0.0, 0, None  # waiting: the keyframe asked for, not yet uploaded
        self.previous = None  # this user's cached features of its last keyframe (GPU thread only)
        self.releases = {}  # keyframe -> release time, until shown
        self.outbox, self.sending, self.active, self.task = None, False, True, None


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
        self.decoder = concurrent.futures.ThreadPoolExecutor(max_workers=args.decoders)
        import update_format
        self.update_format = update_format
        self.engine = Engine(args)
        self.service_estimate = self.warm_up()
        self.stride = capacity.Stride([1.0] * args.max_users) if args.policy == "wfq" else None
        self.last_served = -1
        self.epoch = now()
        self.log = open(args.log, "a") if args.log else None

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
                while not self.jobs:
                    self.cond.wait()
                ranks = sorted(self.jobs)
                if self.stride:
                    rank = self.stride.order(ranks, lambda rank: self.jobs[rank][2])[0]
                else:  # round-robin: the first rank after the last one served (G21)
                    rank = min(ranks, key=lambda r: (r - self.last_served - 1) % self.args.max_users)
                user, keyframe, release, frame = self.jobs.pop(rank)
            if not user.active:
                continue
            start = now()
            try:
                if user.previous is None or keyframe == 0:  # keyframe 0, or the user's first job to reach the GPU
                    user.previous = self.engine.prime(frame)
                    continue
                user.previous, pred_gs = self.engine.update(user.previous, frame)
                end = now()
                message = self.update_format.encode(pred_gs, 0, "q8", {"user": rank, "keyframe": keyframe,
                                                                       "release": release, "server_end": end})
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
            self.loop.call_soon_threadsafe(self.deliver, user, keyframe, release, end, service, message,
                                           torch.cuda.memory_reserved())

    # ---- event loop side ----
    def load(self):
        return sum(self.service_estimate / user.period for user in self.users.values())

    def state(self, user):
        return {"rank": user.rank, "join": user.join, "period": user.period, "quality": user.quality}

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

    def choose_phase(self, period):
        """G29's idea for live users: the phase in [0, period) on a 1/48 grid farthest from every other user's."""
        others = [user.phase for user in self.users.values()]
        best, best_gap = 0.0, -1.0
        for slot in range(48):
            phase = slot * period / 48
            gap = min((min(abs(phase - other) % period, period - abs(phase - other) % period) for other in others),
                      default=period)
            if gap > best_gap + 1e-9:
                best, best_gap = phase, gap
        return best

    async def capture_loop(self, user):
        """Ask for a keyframe every period, at the user's phase; one not uploaded by the next ask is dropped."""
        start = now() + 0.05
        cycles = math.ceil((start - self.epoch - user.phase) / user.period)
        release = self.epoch + user.phase + cycles * user.period
        while user.active:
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
        future = self.decoder.submit(self.engine.decode, data)
        future.add_done_callback(lambda done: self.loop.call_soon_threadsafe(self.decoded, user, keyframe, release, done))

    def decoded(self, user, keyframe, release, done):
        if not user.active:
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

    def deliver(self, user, keyframe, release, end, service, message, reserved):
        self.broadcast({"event": "update", "rank": user.rank, "keyframe": keyframe, "latency": end - release,
                        "service": service, "batch": 1, "reserved": reserved}, binary=message)
        if not user.active:
            return
        user.releases[keyframe] = release
        for old in [k for k in user.releases if k < keyframe - 30]:
            del user.releases[old]
        if user.sending:  # at most one unsent result per user: the newer replaces the older
            if user.outbox is not None:
                self.broadcast({"event": "drop", "rank": user.rank, "keyframe": user.outbox[0], "stage": "send"})
            user.outbox = (keyframe, message)
            return
        user.outbox = (keyframe, message)
        asyncio.ensure_future(self.sender(user))

    async def sender(self, user):
        user.sending = True
        while user.outbox is not None and user.active:
            _, message = user.outbox
            user.outbox = None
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
        if (len(self.users) + 1) / args.period > args.admission_margin / self.service_estimate or len(self.users) >= args.max_users:
            self.rejected += 1
            self.broadcast({"event": "rejected", "load": self.load()})
            await socket.close(4001, "server full")
            return
        rank = next(r for r in range(args.max_users) if r not in self.users)
        query = urllib.parse.parse_qs(urllib.parse.urlparse(socket.path).query)
        try:
            weight = weight_of(query, self.stride is not None and args.allow_weight)
        except ValueError:
            await socket.close(4002, "bad weight")
            return
        user = User(rank, socket, now(), args.period, args.quality, weight)
        if self.stride:  # a reused rank starts at the current pass, as a user back from idle does
            with self.cond:
                self.stride.weights[rank] = weight
                self.stride.passes[rank] = self.stride.virtual
        user.phase = self.choose_phase(user.period)
        self.users[rank] = user
        await self.safe_send(socket, json.dumps({"event": "admitted", "t": now(), "rank": rank, "period": user.period,
                                                 "quality": user.quality, "width": WIDTH, "height": HEIGHT}))
        self.broadcast({"event": "admitted", **self.state(user), "load": self.load()})
        print(f"{time.strftime('%H:%M:%S')} user {rank} admitted ({len(self.users)} in service)", flush=True)
        user.task = asyncio.ensure_future(self.capture_loop(user))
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
        except Exception:
            pass
        finally:  # any close code (1000, 1001, or a dropped connection) is a leave
            user.active = False
            user.task.cancel()
            with self.cond:
                self.jobs.pop(rank, None)
            del self.users[rank]
            self.broadcast({"event": "left", "rank": rank})
            print(f"{time.strftime('%H:%M:%S')} user {rank} left ({len(self.users)} in service)", flush=True)

    async def handle_control(self, socket):
        query = urllib.parse.parse_qs(urllib.parse.urlparse(socket.path).query)
        self.controls[socket] = {"on": query.get("preview") == ["1"], "busy": False}
        await self.safe_send(socket, json.dumps({"event": "snapshot", "t": now(),
                                                 "users": [self.state(user) for user in self.users.values()],
                                                 "load": self.load()}))
        try:
            await socket.wait_closed()
        finally:
            self.controls.pop(socket, None)

    async def handler(self, socket):
        route = urllib.parse.urlparse(socket.path).path
        if route == "/user":
            await self.handle_user(socket)
        elif route == "/control":
            await self.handle_control(socket)
        else:
            await socket.close(1008, "unknown route")

    def static(self, path, headers):
        """Plain HTTP for every path but the two WebSocket routes: the viewer's built files."""
        route = urllib.parse.urlparse(path).path
        if route in ("/user", "/control"):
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
        threading.Thread(target=self.gpu_loop, daemon=True).start()
        async with websockets.serve(self.handler, self.args.host, self.args.port, max_size=MAX_JPEG + 4096,
                                    compression=None, process_request=self.static, ping_interval=20, ping_timeout=60):
            print(f"{time.strftime('%H:%M:%S')} SplatServe on {self.args.host}:{self.args.port}: one update "
                  f"{self.service_estimate * 1000:.1f} ms, admits about "
                  f"{int(self.args.admission_margin / self.service_estimate * self.args.period)} users at "
                  f"{self.args.period} s, depth {self.args.depth_model}, policy {self.args.policy}", flush=True)
            await asyncio.Future()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--static", help="the viewer's built files, served over HTTP on the same port")
    parser.add_argument("--period", type=float, default=1.0, help="seconds between a user's keyframes")
    parser.add_argument("--quality", type=float, default=17.7, help="dB shown to users (G24: novel frames at 1 Hz)")
    parser.add_argument("--depth-model", choices=["vitl", "vitb", "vits"], default="vits")
    parser.add_argument("--admission-margin", type=float, default=0.89, help="G16's share of the measured rate")
    parser.add_argument("--policy", choices=["rr", "wfq"], default="rr")
    parser.add_argument("--allow-weight", action="store_true",
                        help="with --policy wfq: take each user's weight from /user?weight=w; off, every user weighs 1")
    parser.add_argument("--max-users", type=int, default=64)
    parser.add_argument("--decoders", type=int, default=2, help="CPU threads decoding JPEGs")
    parser.add_argument("--video", default=str(capacity.VIDEO), help="frames for the warm-up")
    parser.add_argument("--log", help="append every /control event as one JSON line")
    args = parser.parse_args()
    if args.allow_weight and args.policy != "wfq":
        parser.error("--allow-weight needs --policy wfq")
    server = Server(args)
    asyncio.run(server.main())


if __name__ == "__main__":
    main()
