"""G54 (LOG.md): where one S2Tok update's time goes on the live server's path (S2TokEngine at 448x252, tf32 matmuls,
bf16 model, then the q8 encode), in the s2tok-live image.

step0 <images> <out>: for each memory cap in --caps, fill the memory with the images (the client's 512x288 JPEG at
quality 90, then the server's decode, the clip bounced), then time --steps updates three ways:
  service     engine.update plus update_format.encode, as gpu_loop times one update (G48's "update");
  parts       the same work split with a synchronize between the parts: frame upload, model.step, static_scene, encode;
  inner       model.step with model._admit and model._next_positions timed alone (synchronize around each).
Writes <out>/step0.json with every sample and the medians.

profile <images> <out>: for each cap in --caps, fill the memory, time --steps updates as the service pass does, then
run --steps more under torch.profiler with each part of the network inside a record_function, and attribute every GPU
kernel and copy to the innermost part that launched it. "attention" is every kernel whose name holds flash, fmha, sdpa
or softmax, plus everything the admission head's two MultiheadAttention modules launch. Idle is the unprofiled
update's median time less the profiled updates' median GPU busy time (the union of their GPU intervals); the profiled
wall time less GPU busy is kept too, but the profiler's own CPU overhead inflates it. Writes <out>/profile.json
(per-update sums, medians) and one trace per cap.
"""
import argparse, dataclasses, io, json, re, statistics, sys, time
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


ATTENTION = re.compile("flash|fmha|sdpa|softmax", re.I)


def annotate(model):
    """record_function around each part of the network, by forward hooks on modules and wrappers on methods."""
    from torch.profiler import record_function
    vit = model.vit

    def hook(module, label):
        stack = []
        module.register_forward_pre_hook(lambda m, a: stack.append(record_function(label).__enter__()))
        module.register_forward_hook(lambda m, a, o: stack.pop().__exit__(None, None, None))

    for i, blk in enumerate(vit.blocks):
        hook(blk, "frame blocks 0-12" if i < vit.alt_start else "global blocks" if vit.is_global(i) else "frame-local blocks")
    for blk in model.scene_local_blocks:
        hook(blk, "scene-local blocks")
    hook(model.admission_head.cross, "admission attention")
    hook(model.admission_head.self_attn, "admission attention")
    hook(model.gaussian_head, "gaussian head")
    def wrap(owner, name, label):
        inner = getattr(owner, name)

        def wrapped(*args, **kwargs):
            with record_function(label):
                return inner(*args, **kwargs)
        setattr(owner, name, wrapped)

    for name, label in (("step", "model.step rest"), ("_admit", "admission"), ("_decode", "decoder"),
                        ("_color_features", "colour"), ("_next_positions", "positions")):
        wrap(model, name, label)
    wrap(recon_engines, "static_scene", "static_scene")


def attribute(trace):
    """Per update: GPU milliseconds by part, attention, copies by direction, and idle (wall less GPU busy)."""
    events = [e for e in json.loads(Path(trace).read_text())["traceEvents"] if e.get("ph") == "X"]
    launch = {e["args"]["correlation"]: e["ts"] for e in events
              if e.get("cat") in ("cuda_runtime", "cuda_driver") and "correlation" in e.get("args", {})}
    spans = sorted((e["ts"], e["ts"] + e["dur"], e["name"]) for e in events if e.get("cat") == "user_annotation")
    updates = [(a, b) for a, b, name in spans if name == "update"]
    within = [[(x, y, name) for x, y, name in spans if a <= x and y <= b and name != "update"] for a, b in updates]
    gpu = [e for e in events if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
    rows = [{"wall": (b - a) / 1000, "parts": {}, "attention": 0.0, "HtoD": 0.0, "DtoH": 0.0, "busy": []}
            for a, b in updates]
    for e in gpu:
        t = launch.get(e.get("args", {}).get("correlation"))
        if t is None:
            continue
        u = next((n for n, (a, b) in enumerate(updates) if a <= t <= b), None)
        if u is None:
            continue
        inside = [(b - a, name) for a, b, name in within[u] if a <= t <= b]
        part = min(inside)[1] if inside else "other"
        ms, row = e["dur"] / 1000, rows[u]
        row["parts"][part] = row["parts"].get(part, 0.0) + ms
        if ATTENTION.search(e["name"]) or part == "admission attention":
            row["attention"] += ms
        for direction in ("HtoD", "DtoH"):
            if e.get("cat") == "gpu_memcpy" and direction in e["name"]:
                row[direction] += ms
        row["busy"].append((e["ts"], e["ts"] + e["dur"]))
    for row in rows:
        busy, end = 0.0, float("-inf")
        for a, b in sorted(row.pop("busy")):
            busy += max(0.0, b - max(a, end))
            end = max(end, b)
        row["gpu_busy"], row["idle"] = busy / 1000, row["wall"] - busy / 1000
    return rows


def profile(args):
    from torch.profiler import ProfilerActivity, record_function
    from torch.profiler import profile as torch_profile
    engine = recon_engines.S2TokEngine(argparse.Namespace(model="s2tok", weights=args.weights, scene_tokens=4000))
    model = engine.model
    annotate(model)
    frames = keyframes(args.images, args.max_frames)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    result = {"caps": {}, "steps": args.steps, "period": args.period, "gpu": torch.cuda.get_device_name()}
    for cap in args.caps:
        model.config.max_scene_tokens = cap
        engine.capacity = model.config.gaussians_per_token * cap
        state, index = engine.prime(frames[0]), 1
        while tokens(state) < cap:
            if index >= len(frames) - 2 * args.steps:
                sys.exit(f"cap {cap}: the memory reached only {tokens(state)} tokens in {index} frames")
            state, _ = engine.update(state, frames[index])
            index += 1
        service, last = [], 0.0

        def update(state, index):
            nonlocal last
            if args.period:
                time.sleep(max(0.0, args.period - (time.perf_counter() - last)))
                last = time.perf_counter()
            start = time.perf_counter()
            with record_function("update"):
                with record_function("engine.update rest"):
                    state, pred = engine.update(state, frames[index])
                with record_function("encode"):
                    update_format.encode(pred, 0, "q8", {})
            service.append(time.perf_counter() - start)
            return state

        for _ in range(args.steps):
            state = update(state, index)
            index += 1
        plain = service[:]
        service.clear()
        with torch_profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for _ in range(args.steps):
                state = update(state, index)
                index += 1
        assert tokens(state) == cap, f"cap {cap}: {tokens(state)} tokens after the profiled updates"
        trace = out / f"trace_cap{cap}.json"
        prof.export_chrome_trace(str(trace))
        rows = attribute(trace)
        assert len(rows) == args.steps, f"cap {cap}: {len(rows)} updates in the trace"
        parts = sorted({p for r in rows for p in r["parts"]})
        med = {p: statistics.median(r["parts"].get(p, 0.0) for r in rows) for p in parts}
        for key in ("wall", "gpu_busy", "idle", "attention", "HtoD", "DtoH"):
            med[key] = statistics.median(r[key] for r in rows)
        med["service_plain"] = 1000 * statistics.median(plain)
        med["service_profiled"] = 1000 * statistics.median(service)
        med["idle_unprofiled"] = med["service_plain"] - med["gpu_busy"]
        result["caps"][str(cap)] = {"fill_updates": index - 2 * args.steps, "updates": rows, "median_ms": med}
        print(f"cap {cap}:", {k: round(v, 1) for k, v in med.items()}, flush=True)
    (out / "profile.json").write_text(json.dumps(result, indent=1))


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
    pr = sub.add_parser("profile")
    pr.add_argument("images")
    pr.add_argument("out")
    pr.add_argument("--weights", required=True)
    pr.add_argument("--caps", type=int, nargs="+", default=[576, 4000])
    pr.add_argument("--steps", type=int, default=20)
    pr.add_argument("--max-frames", type=int, default=400)
    pr.add_argument("--period", type=float, default=0.0)
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    {"step0": step0, "profile": profile}[args.command](args)
