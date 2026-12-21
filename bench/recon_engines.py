"""The point-map models behind the live server (bench/live_server.py --model streamvggt|cut3r), with the interface of
its StreamSplat Engine: decode(jpeg) on a CPU thread, then prime(frame) and update(state, frame) on the GPU thread.

Each keyframe is one call of the per-user step that G37 and G38 checked bitwise against the authors' code:
  streamvggt  bench/streamvggt_step.py at 518x294 (the 512x288 keyframe resized, as G37), bf16 autocast, flash SDPA in
              the aggregator; the state is the two KV caches, trimmed after every step to frame 0 plus the latest
              --window frames. The picture takes the depth head's depth: in a cache trimmed to W = 9 the point
              head's world points and the camera head's pose drift apart (on the KITTI-360 clip, every 4th frame, a
              quarter of the pixels fall behind the camera by the 14th keyframe), so step() runs the three heads, as
              the authors' inference does.
  cut3r       bench/cut3r_step.py at 512x288, fp32, update rule "cut3r" with the authors' attention path
              (return_attn=True); the state is the state tokens and the pose memory.
The recon image runs it with that model's src/ alone on PYTHONPATH (bench/live.sh), so this module imports model code
only inside each engine.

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
WEIGHTS = {"streamvggt": "streamvggt/model.safetensors", "cut3r": "cut3r/cut3r_512_dpt_4_64.state_dict.pt"}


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


ENGINES = {"streamvggt": StreamVGGTEngine, "cut3r": Cut3rEngine}
