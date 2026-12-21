"""G65 (LOG.md): where one CUT3R update's GPU time goes on the live server's path (Cut3rEngine at 512x288, fp32, the
authors' return_attn=True path, then the q8 encode), in the recon image, as bench/s2tok_time_split.py's profile did
for S2Tok (G59).

profile <images> <out>: stump's photos through the client's 512x288 JPEG and the server's decode; the first keyframe
primes the state and --settle more update it; then --steps updates, one --period apart, are timed as gpu_loop times
them (engine.update plus update_format.encode), and --steps more run under torch.profiler with every GPU kernel and
copy attributed to the innermost part that launched it (s2tok_time_split.attribute): enc_blocks (the 24 ViT-L blocks
over the image patches), dec_blocks (the 12 blocks over the image tokens), dec_blocks_state (the 12 blocks over the
768 state tokens), pose_retriever (inquire and update_mem on the pose memory), head (DPT), step rest (patch embed,
projections, gathers), gaussians (the depth map to SSU1 rows), engine rest (the frame's upload and normalisation)
and encode. The attn and cross_attn modules inside the three stacks are labelled "<stack> attention", so a stack's
total is its label plus that one. Writes <out>/profile.json (per-update sums, medians, the state's bytes) and the
trace.
"""
import argparse, io, json, statistics, sys, time
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cut3r_step, recon_engines, update_format  # noqa: E402
from s2tok_time_split import attribute  # noqa: E402

STACKS = ("enc_blocks", "dec_blocks", "dec_blocks_state")


def keyframes(images, count):
    files = sorted(p for p in Path(images).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    order = files + files[-2:0:-1]
    out = []
    for i in range(count):
        buffer = io.BytesIO()
        Image.open(order[i % len(order)]).convert("RGB").resize((512, 288), Image.BILINEAR).save(buffer, "JPEG", quality=90)
        out.append(recon_engines.decode_rgb(buffer.getvalue(), recon_engines.Cut3rEngine.SIZE))
    return out


def annotate(model):
    """record_function around each part: forward hooks on the block stacks and the head, wrappers on the pose
    memory's two methods (called directly, so no forward hook fires) and on cut3r_step.step and
    recon_engines.gaussians, which Cut3rEngine looks up by name at each call."""
    from torch.profiler import record_function

    def hook(module, label):
        stack = []
        module.register_forward_pre_hook(lambda m, a: stack.append(record_function(label).__enter__()))
        module.register_forward_hook(lambda m, a, o: stack.pop().__exit__(None, None, None))

    def wrap(owner, name, label):
        inner = getattr(owner, name)

        def wrapped(*args, **kwargs):
            with record_function(label):
                return inner(*args, **kwargs)
        setattr(owner, name, wrapped)

    for name in STACKS:
        for blk in getattr(model, name):
            hook(blk, name)
            for attention in ("attn", "cross_attn"):
                if getattr(blk, attention, None) is not None:
                    hook(getattr(blk, attention), f"{name} attention")
    hook(model.downstream_head, "head")
    for name in ("inquire", "update_mem"):
        wrap(model.pose_retriever, name, "pose_retriever")
    wrap(cut3r_step, "step", "step rest")
    wrap(recon_engines, "gaussians", "gaussians")


def state_bytes(state):
    return sum(value.numel() * value.element_size() for value in state.values())


def profile(args):
    from torch.profiler import ProfilerActivity, record_function
    from torch.profiler import profile as torch_profile
    engine = recon_engines.Cut3rEngine(argparse.Namespace(model="cut3r", weights=args.weights))
    annotate(engine.model)
    frames = keyframes(args.images, 1 + args.settle + 2 * args.steps)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    state = engine.prime(frames[0])
    for frame in frames[1:1 + args.settle]:
        state, _ = engine.update(state, frame)
    index = 1 + args.settle
    service, last = [], 0.0

    def update(state, index):
        nonlocal last
        if args.period:
            time.sleep(max(0.0, args.period - (time.perf_counter() - last)))
            last = time.perf_counter()
        start = time.perf_counter()
        with record_function("update"):
            with record_function("engine rest"):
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
    trace = out / "trace.json"
    prof.export_chrome_trace(str(trace))
    rows = attribute(trace)
    assert len(rows) == args.steps, f"{len(rows)} updates in the trace"
    parts = sorted({p for r in rows for p in r["parts"]})
    med = {p: statistics.median(r["parts"].get(p, 0.0) for r in rows) for p in parts}
    for key in ("wall", "gpu_busy", "idle", "attention", "HtoD", "DtoH"):
        med[key] = statistics.median(r[key] for r in rows)
    med["service_plain"] = 1000 * statistics.median(plain)
    med["service_profiled"] = 1000 * statistics.median(service)
    med["idle_unprofiled"] = med["service_plain"] - med["gpu_busy"]
    result = {"steps": args.steps, "settle": args.settle, "period": args.period, "images": str(args.images),
              "gpu": torch.cuda.get_device_name(), "state_bytes": state_bytes(state), "service_plain_s": plain,
              "updates": rows, "median_ms": med}
    print({k: round(v, 1) for k, v in med.items()}, flush=True)
    (out / "profile.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    pr = sub.add_parser("profile")
    pr.add_argument("images")
    pr.add_argument("out")
    pr.add_argument("--weights", required=True)
    pr.add_argument("--settle", type=int, default=9, help="updates after the priming keyframe before any is timed")
    pr.add_argument("--steps", type=int, default=20)
    pr.add_argument("--period", type=float, default=1.0, help="seconds between the starts of updates; 0 back to back")
    args = parser.parse_args()
    {"profile": profile}[args.command](args)
