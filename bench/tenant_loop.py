"""One G41 tenant (experiments/isolation/run_G41_cross-env-step0.sh): the live server's engine for --model
(bench/live_server.py's StreamSplat Engine, bench/recon_engines.py's StreamVGGT one, with live_server.py's defaults)
without the server, updating back to back on the KITTI-360 clip played back and forth (0..63, 62..1, 0..63, ...).

Every clip frame is resized to 512x288, encoded as the browser does (JPEG quality 0.85, viewer/src/ssu/user-client.ts)
and decoded by the engine's decode(), once, before the loop. Then prime, 10 warm-up updates, {"event": "ready"} with
this process's PID, a wait for the --go file (it holds the go time), and updates back to back from the go time until
--seconds after it. One JSON line per update: start and end around update(), which synchronises. After its end each
result is encoded as SSU1 q8, as the server's GPU thread does, and checked finite (StreamVGGT: both confidences >= 1
too, as G37 checked). A summary line last, or an error line with this process's PID. Exit 1 on an exception (an OOM
included), 3 on a failed check.

  python -O bench/tenant_loop.py --model streamsplat|streamvggt --log L.jsonl --go GO [--seconds 180] [--weights W]
"""
import argparse, json, os, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import live_server  # noqa: E402
import update_format  # noqa: E402

WARMUP, JPEG_QUALITY, GO_WAIT_S = 10, 85, 1800


class Unhealthy(Exception):
    pass


class Recorded:
    """streamvggt_step with the last step()'s outputs kept for the checks."""

    def __init__(self, module):
        self.module, self.out = module, {}

    def __getattr__(self, name):
        return getattr(self.module, name)

    def step(self, *args):
        self.out = self.module.step(*args)
        return self.out


def run(args, emit):
    import imageio.v2 as iio, numpy as np, torch
    from PIL import Image
    from torchvision.io import encode_jpeg
    settings = argparse.Namespace(model=args.model, depth_model="vits", window=9, weights=args.weights)
    if args.model == "streamsplat":
        engine, recorded = live_server.Engine(settings), None
    else:
        import recon_engines
        engine = recon_engines.ENGINES[args.model](settings)
        engine.steps = recorded = Recorded(engine.steps)
    frames = []
    for array in iio.get_reader(args.video):
        image = Image.fromarray(array).convert("RGB").resize((live_server.WIDTH, live_server.HEIGHT), Image.BILINEAR)
        data = encode_jpeg(torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).contiguous(), quality=JPEG_QUALITY)
        frames.append(engine.decode(bytes(data.numpy())))
    order = list(range(len(frames))) + list(range(len(frames) - 2, 0, -1))
    state, keyframe = engine.prime(frames[0]), 0

    def update():
        nonlocal state, keyframe
        keyframe += 1
        frame = order[keyframe % len(order)]
        start = time.time()
        state, result = engine.update(state, frames[frame])
        end = time.time()
        update_format.encode(result, 0, "q8", {})
        values = [value for value in result.values() if torch.is_tensor(value)]
        confs = [recorded.out["conf"], recorded.out["depth_conf"]] if recorded else []
        values += list(recorded.out.values()) if recorded else []
        flags = [torch.isfinite(value).all() for value in values] + [(conf >= 1).all() for conf in confs]
        if not bool(torch.stack(flags).all()):
            raise Unhealthy(f"keyframe {keyframe}: a non-finite output or a confidence below 1")
        return {"keyframe": keyframe, "frame": frame, "start": start, "end": end}

    for _ in range(WARMUP):
        update()
    emit(event="ready", pid=os.getpid(), model=args.model, warmup=WARMUP, torch=torch.__version__,
         device=torch.cuda.get_device_name(), sm_share=os.environ.get("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"),
         mps_pipe=os.environ.get("CUDA_MPS_PIPE_DIRECTORY"))
    deadline = time.time() + GO_WAIT_S
    while not os.path.exists(args.go):
        if time.time() > deadline:
            raise TimeoutError(f"no {args.go} within {GO_WAIT_S} s")
        time.sleep(0.005)
    go = float(Path(args.go).read_text())
    stop = go + args.seconds
    time.sleep(max(0.0, go - time.time()))
    updates = 0
    while time.time() < stop:
        emit(event="update", **update())
        updates += 1
    emit(event="summary", go=go, stop=stop, updates=updates, peak_reserved=torch.cuda.max_memory_reserved())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=["streamsplat", "streamvggt"], required=True)
    parser.add_argument("--log", required=True, help="the JSON lines this tenant writes")
    parser.add_argument("--go", required=True, help="the file whose appearance starts the timed updates")
    parser.add_argument("--seconds", type=float, default=180.0)
    parser.add_argument("--weights", help="streamvggt: model.safetensors")
    parser.add_argument("--video", default=str(live_server.capacity.VIDEO))
    args = parser.parse_args()
    with open(args.log, "w") as out:
        def emit(**fields):
            out.write(json.dumps({"t": time.time(), **fields}) + "\n")
            out.flush()
        try:
            run(args, emit)
        except Exception as error:
            emit(event="error", pid=os.getpid(), oom=type(error).__name__ == "OutOfMemoryError", msg=repr(error)[:500])
            sys.exit(3 if isinstance(error, Unhealthy) else 1)


if __name__ == "__main__":
    main()
