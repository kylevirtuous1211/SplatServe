"""The models behind the live server besides StreamSplat (bench/live_server.py --model streamvggt|cut3r|s2tok), with the
interface of its StreamSplat Engine: decode(jpeg) on a CPU thread, then prime(frame) and update(state, frame) on the
GPU thread.

Each keyframe is one call of the per-user step that G37 and G38 checked bitwise against the authors' code:
  streamvggt  bench/streamvggt_step.py at 518x294 (the 512x288 keyframe resized, as G37), bf16 autocast, flash SDPA in
              the aggregator; the state is the two KV caches, trimmed after every step to frame 0 plus the latest
              --window frames. The picture takes the depth head's depth: in a cache trimmed to W = 9 the point
              head's world points and the camera head's pose drift apart (on the KITTI-360 clip, every 4th frame, a
              quarter of the pixels fall behind the camera by the 14th keyframe), so step() runs the three heads, as
              the authors' inference does.
  cut3r       bench/cut3r_step.py at 512x288, fp32, update rule "cut3r" with the authors' attention path
              (return_attn=True); the state is the state tokens and the pose memory.
  s2tok       S2Tok (arXiv 2610.08978, G43's choice) at 448x252, the 512x288 keyframe at S2Tok's evaluation size (shorter
              side 252, sides multiples of 14), bf16, max_scene_tokens 4000; the state is its scene memory, and each
              update is the WHOLE scene in the first keyframe's camera frame, sent as a static SSU1 update.
The recon image runs streamvggt and cut3r with that model's src/ alone on PYTHONPATH, the s2tok-live image runs s2tok
with the S2Tok clone on it (bench/live.sh), so this module imports model code only inside each engine.

gaussians() turns one depth map of the current view into the SSU1 fields the viewer draws for StreamSplat
(viewer/src/ssu/ssu.ts, docs/update-format.md): one Gaussian per 2x2 pixels at x, z = the pixel's normalised image
coordinates (z = +1 at the top), y = normalised inverse depth (the viewer draws depth 1 / (y * 9.8 + 0.2)), no motion,
opacity from the model's confidence and colour from the keyframe. The picture is the current view, as StreamSplat's is.
"""
import io

import torch

import capacity

STRIDE = 2  # one Gaussian per 2x2 pixels: 36,864 at 512x288
SIGMA_PX = 0.65 * STRIDE  # each Gaussian's standard deviation, as viewer/ssu/fake-ssu.mjs's pixel-aligned grid
PIVOT_D = 0.6  # the viewer's depth that the median depth lands on (ssu.ts PIVOT_D, about StreamSplat's median)
OPACITY = 0.95
WEIGHTS = {"streamvggt": "streamvggt/model.safetensors", "cut3r": "cut3r/cut3r_512_dpt_4_64.state_dict.pt",
           "s2tok": "s2tok/s2tok_252.pt"}


def gaussians(depth, conf, rgb):
    """SSU1 fields, each [1, N, ...] as bench/update_format.encode takes them, from depth [H, W] along the current
    camera's optical axis, conf [H, W] (>= 1 in both models) and rgb [3, H, W] in 0..1, on one device."""
    height, width = depth.shape
    device = depth.device
    depth, conf = depth[::STRIDE, ::STRIDE].float(), conf[::STRIDE, ::STRIDE].float()
    rows, cols = depth.shape
    n = rows * cols
    x = ((torch.arange(0, width, STRIDE, device=device) + 0.5) * (2 / width) - 1).expand(rows, cols)
    z = (1 - (torch.arange(0, height, STRIDE, device=device) + 0.5) * (2 / height))[:, None].expand(rows, cols)
    # ponytail: one scale per update keeps the shape but can jump between updates; smooth it per user if it flickers
    d = depth * (PIVOT_D / depth.median().clamp(min=1e-6))
    y = ((1 / d.clamp(min=1e-6) - 0.2) / 9.8).clamp(0, 1)
    xyz = torch.zeros(n, 2, 3, device=device)
    xyz[:, 0] = torch.stack([x, y, z], -1).reshape(n, 3)
    rot = torch.zeros(n, 2, 4, device=device)
    rot[:, 0, 0] = 1
    scale = torch.tensor([SIGMA_PX * 2 / width, SIGMA_PX * 2 / height], device=device).expand(n, 2)
    # (o0, 0, 0): with o1 = 0 the viewer's alpha is o0 at every t, so both halves of the update stay drawn
    opacity = torch.zeros(n, 3, device=device)
    opacity[:, 0] = (OPACITY * (1 - 1 / conf.clamp(min=1)) * (depth > 0)).reshape(n)
    colour = rgb[:, ::STRIDE, ::STRIDE].float().permute(1, 2, 0).reshape(n, 3)
    return {"xyz": xyz[None], "rot": rot[None], "scale": scale[None], "opacity": opacity[None], "rgb": colour[None]}


def decode_rgb(data, size):
    """One JPEG as uint8 [3, H, W] at size (W, H): to 512x288 first if the browser sent another size (PIL bilinear),
    then to size (PIL bicubic), as G37 and G38 prepared their frames."""
    import numpy as np
    from PIL import Image
    image = Image.open(io.BytesIO(data)).convert("RGB")
    if image.size != (512, 288):
        image = image.resize((512, 288), Image.BILINEAR)
    if image.size != size:
        image = image.resize(size, Image.BICUBIC)
    return torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).contiguous()


def load_args(args):
    """The weights and the strict-load report path."""
    report = capacity.REPO / "outputs/live" / f"load-{args.model}.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    return args.weights or str(capacity.REPO / "third_party/weights" / WEIGHTS[args.model]), report


class StreamVGGTEngine:
    SIZE = (518, 294)  # multiples of 14

    def __init__(self, args):
        import streamvggt_step
        self.torch, self.steps, self.window = torch, streamvggt_step, args.window
        self.model = streamvggt_step.load_model(*load_args(args), "cuda")

    def decode(self, data):
        return decode_rgb(data, self.SIZE)

    def prime(self, frame):
        state = self.steps.new_state(self.model)
        self.update(state, frame)
        return state

    def update(self, state, frame):
        """(state, Gaussians); the caches in state are updated in place, so a failed step (an OOM in a head) empties
        them and the user's next keyframe starts over, instead of a half-written frame staying in the caches."""
        steps = self.steps
        try:
            with torch.no_grad():
                image = steps.to_image(frame, "cuda")
                with torch.autocast("cuda", dtype=torch.bfloat16), steps.flash_aggregator(self.model):
                    out = steps.step(self.model, image, state, steps.AUTHOR_HEADS)
                    steps.trim(state, self.window)
                result = gaussians(out["depth"][0, ..., 0], out["depth_conf"][0], image[0, 0])
                torch.cuda.synchronize()
        except BaseException:
            state.update(steps.new_state(self.model))
            raise
        return state, result


class Cut3rEngine:
    SIZE = (512, 288)

    def __init__(self, args):
        import cut3r_step
        self.torch, self.steps = torch, cut3r_step
        self.model, _, _ = cut3r_step.load_model(*load_args(args), "cuda")
        self.model.config.model_update_type = "cut3r"
        self.true_shape = torch.tensor([[self.SIZE[1], self.SIZE[0]]], dtype=torch.int32, device="cuda")

    def decode(self, data):
        return decode_rgb(data, self.SIZE)

    def prime(self, frame):
        return self.update(None, frame)[0]

    def update(self, state, frame):
        """(next state, Gaussians); state None is a user's first frame."""
        with torch.no_grad(), torch.cuda.amp.autocast(enabled=False):
            pixels = frame.cuda()
            image = self.steps.normalized(pixels)
            res, state = self.steps.step(self.model, image, self.true_shape, state, "cut3r", True)
            result = gaussians(res["pts3d_in_self_view"][0, ..., 2], res["conf_self"][0], pixels.float() / 255)
            torch.cuda.synchronize()
        return state, result


SCENE_SCALE = 10.0  # S2Tok puts the first keyframe's median depth near 1; the viewer culls everything nearer than 0.2


def static_scene(gaussians, capacity):
    """A static SSU1 update (bench/update_format.py) of S2Tok's activated Gaussians: the ones the viewer would draw
    (opacity above 1/255, its cull), scaled by SCENE_SCALE, log scales, and the orbit's centre and radius (the median
    position and the 90th percentile distance from it)."""
    keep = gaussians.opacities > 1 / 255
    means = gaussians.means[keep].float() * SCENE_SCALE
    center = means.median(dim=0).values
    radius = torch.quantile((means - center).norm(dim=1), 0.9)
    fields = {"xyz": means, "rot": gaussians.quats[keep].float(), "scale": (gaussians.scales[keep].float() * SCENE_SCALE).log(),
              "opacity": gaussians.opacities[keep].float()[:, None], "sh": gaussians.sh[keep].float()}
    sh_degree = round(gaussians.sh.shape[1] ** 0.5) - 1
    header = {"sh_degree": sh_degree, "capacity": capacity, "center": center.tolist(), "radius": float(radius)}
    return {"_kind": "static", "_header": header, **{name: value[None] for name, value in fields.items()}}


def scene_rows(gaussians):
    """G62's --delta: static_scene's fields of every Gaussian, unfiltered, in token order (32 per token)."""
    return {"xyz": gaussians.means.float() * SCENE_SCALE, "rot": gaussians.quats.float(),
            "scale": (gaussians.scales.float() * SCENE_SCALE).log(), "opacity": gaussians.opacities.float()[:, None],
            "sh": gaussians.sh.float()}


class S2TokEngine:
    SIZE = (448, 252)

    def __init__(self, args):
        from s2tok import load_model
        torch.backends.cuda.matmul.allow_tf32 = True
        self.torch = torch
        self.model = load_model(load_args(args)[0], device="cuda")
        self.model.config.max_scene_tokens = args.scene_tokens
        self.capacity = self.model.config.gaussians_per_token * args.scene_tokens
        self.memory = type(self.model.init_memory())
        self.active, self.select = getattr(args, "active_tokens", 0), getattr(args, "select", "attn")
        self.seed, self.scenes = getattr(args, "seed", 0), 0  # the n-th scene started here draws from seed + n
        self.delta = getattr(args, "delta", False)
        if self.active:
            from s2tok_partial import PartialStep
            self.partial = PartialStep

    def decode(self, data):
        return decode_rgb(data, self.SIZE)

    def prime(self, frame):
        return self.update(None, frame)[0]

    def update(self, state, frame):
        """(the scene memory after this keyframe, the whole scene as a static update); state None is a first keyframe.
        The memory travels as a dict of its fields, the form the server pauses, snapshots and migrates; with
        --active-tokens (G56) the partial update's cache travels in the same dict under "_" keys."""
        import dataclasses
        with torch.no_grad():
            state = state or {}
            cache = {key: value for key, value in state.items() if key.startswith("_")}
            fields = {key: value for key, value in state.items() if not key.startswith("_")}
            memory = self.memory(**fields) if fields else self.model.init_memory()
            image = frame.cuda().float().div_(255)
            if self.active:
                if not cache:
                    self.scenes += 1
                step = self.partial(self.model, self.active, self.select, "bf16", self.seed + self.scenes - 1)
                step.load(cache)
                out, memory = step(image, memory)
                cache = step.dump()
            else:
                out, memory = self.model.step(image, memory, precision="bf16")
            result = static_scene(out.gaussians, self.capacity)
            result["_header"].update(tokens=memory.num_tokens, max_tokens=self.model.config.max_scene_tokens)
            if self.active:
                result["_header"]["active"] = step.last_active
            if self.delta:
                result["_rows"] = scene_rows(out.gaussians)
            torch.cuda.synchronize()
        return {**{field.name: getattr(memory, field.name) for field in dataclasses.fields(memory)}, **cache}, result


ENGINES = {"streamvggt": StreamVGGTEngine, "cut3r": Cut3rEngine, "s2tok": S2TokEngine}
