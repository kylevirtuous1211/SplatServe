"""G54 (LOG.md): where one S2Tok update's time goes on the live server's path (S2TokEngine at 448x252, tf32 matmuls,
bf16 model, then the q8 encode), in the s2tok-live image.

step0 <images> <out>: for each memory cap in --caps, fill the memory with the images (the client's 512x288 JPEG at
quality 90, then the server's decode, the clip bounced), then time --steps updates three ways:
  service     engine.update plus update_format.encode, as gpu_loop times one update (G48's "update");
  parts       the same work split with a synchronize between the parts: frame upload, model.step, static_scene, encode;
  inner       model.step with model._admit and model._next_positions timed alone (synchronize around each).
Writes <out>/step0.json with every sample and the medians.
"""
import argparse, dataclasses, io, json, statistics, sys, time
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import recon_engines, update_format  # noqa: E402


def keyframes(images, count):
    files = sorted(p for p in Path(images).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    order = files + files[-2:0:-1]
    out = []
    for i in range(count):
        buffer = io.BytesIO()
        Image.open(order[i % len(order)]).convert("RGB").resize((512, 288), Image.BILINEAR).save(buffer, "JPEG", quality=90)
        out.append(recon_engines.decode_rgb(buffer.getvalue(), recon_engines.S2TokEngine.SIZE))
    return out


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


class Timed:
    """Wraps a bound method of the model so each call is timed alone, between two synchronizes."""

    def __init__(self, model, name):
        self.model, self.name, self.inner, self.samples = model, name, getattr(model, name), []

    def __call__(self, *args, **kwargs):
        start = now()
        result = self.inner(*args, **kwargs)
        self.samples.append(now() - start)
        return result

    def __enter__(self):
        setattr(self.model, self.name, self)
        return self

    def __exit__(self, *exc):
        delattr(self.model, self.name)


def tokens(state):
    return int(state["tokens"].shape[0])


def step0(args):
    engine = recon_engines.S2TokEngine(argparse.Namespace(model="s2tok", weights=args.weights, scene_tokens=4000))
    model = engine.model
    frames = keyframes(args.images, args.max_frames)
    result = {"caps": {}, "steps": args.steps, "images": str(args.images), "gpu": torch.cuda.get_device_name()}
    for cap in args.caps:
        model.config.max_scene_tokens = cap
        engine.capacity = model.config.gaussians_per_token * cap
        state, index = engine.prime(frames[0]), 1
        while tokens(state) < cap:
            if index >= len(frames) - 3 * args.steps:
                sys.exit(f"cap {cap}: the memory reached only {tokens(state)} tokens in {index} frames")
            state, _ = engine.update(state, frames[index])
            index += 1
        fill = index
        row = {"fill_updates": fill, "service": [], "upload": [], "step": [], "static": [], "encode": [], "bytes": []}
        for _ in range(args.steps):  # as gpu_loop: start, engine.update, encode, service = now - start
            if args.period:
                time.sleep(max(0.0, args.period - (time.perf_counter() - row.get("_last", 0.0))))
                row["_last"] = time.perf_counter()
            start = time.perf_counter()
            state, pred = engine.update(state, frames[index])
            message = update_format.encode(pred, 0, "q8", {})
            row["service"].append(time.perf_counter() - start)
            row["bytes"].append(len(message))
            index += 1
        for _ in range(args.steps):  # engine.update's body with a synchronize between the parts
            with torch.no_grad():
                memory = engine.memory(**state)
                start = now()
                frame = frames[index].cuda()
                upload = now()
                out, memory = model.step(frame.float().div_(255), memory, precision="bf16")
                stepped = now()
                pred = recon_engines.static_scene(out.gaussians, engine.capacity)
                pred["_header"].update(tokens=memory.num_tokens, max_tokens=cap)
                static = now()
            update_format.encode(pred, 0, "q8", {})
            encoded = time.perf_counter()
            state = {field.name: getattr(memory, field.name) for field in dataclasses.fields(memory)}
            for key, value in (("upload", upload - start), ("step", stepped - upload), ("static", static - stepped),
                               ("encode", encoded - static)):
                row[key].append(value)
            index += 1
        with Timed(model, "_admit") as admit, Timed(model, "_next_positions") as positions:
            for _ in range(args.steps):
                state, _ = engine.update(state, frames[index])
                index += 1
        row["admit"], row["positions"] = admit.samples, positions.samples
        assert tokens(state) == cap, f"cap {cap}: {tokens(state)} tokens after the timed updates"
        row.pop("_last", None)
        row["median_ms"] = {key: 1000 * statistics.median(row[key]) for key in
                            ("service", "upload", "step", "static", "encode", "admit", "positions")}
        row["bytes_median"] = statistics.median(row["bytes"])
        result["caps"][str(cap)] = row
        print(f"cap {cap}: filled after {fill} updates;", {k: round(v, 1) for k, v in row["median_ms"].items()},
              flush=True)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "step0.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    s0 = sub.add_parser("step0")
    s0.add_argument("images")
    s0.add_argument("out")
    s0.add_argument("--weights", required=True)
    s0.add_argument("--caps", type=int, nargs="+", default=[576, 1000, 2000, 4000])
    s0.add_argument("--steps", type=int, default=20)
    s0.add_argument("--max-frames", type=int, default=400)
    s0.add_argument("--period", type=float, default=0.0,
                    help="seconds between the starts of the service-pass updates (G48's users send one per second); 0 back to back")
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    {"step0": step0}[args.command](args)
