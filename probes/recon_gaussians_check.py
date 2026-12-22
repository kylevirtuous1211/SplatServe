#!/usr/bin/env python
"""Bug check for the live server's point-map models (bench/recon_engines.py), no GPU, in the recon image:
  1. gaussians() on a synthetic point map at 512x288 (CUT3R) and 518x294 (StreamVGGT): the SSU1 shapes and dtypes the
     viewer reads (viewer/src/ssu/ssu.ts), x left to right and z top to bottom in -1..1, y in 0..1 and falling with
     depth, the median depth at the viewer's depth 0.6, no motion, identity rotation, a constant pixel footprint,
     opacity from the confidence and 0 behind the camera, the viewer's alpha the same at t = 0, 0.5 and 1, and the
     input's colours.
  2. One update through bench/update_format.py q8: encode, decode, every value within half a step.
  3. decode_rgb on 512x288 and 640x360 JPEGs, and the live server's tensors_to / tensors_bytes on a StreamVGGT-like
     state (a dict of lists of (k, v) tuples, with None before the first frame).
  4. A StreamVGGT step that fails after writing to the caches leaves them empty, so the next keyframe starts over.
  5. live_server.valid_offer: a point-map model's migration offer (no quality) is valid only on a server of that model,
     and a StreamSplat offer (a finite quality; old servers send no model) only on a StreamSplat server.
Prints RECON_GAUSSIANS_OK.
  docker run --rm --network none --user "$(id -u):$(id -g)" -v "$PWD:$PWD:ro" -w "$PWD" recon:05682bc-edd6d8c \\
    python -B probes/recon_gaussians_check.py
"""
import contextlib, io, math, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))
import numpy as np, torch
import live_server, recon_engines, update_format

torch.manual_seed(0)
for height, width in ((288, 512), (294, 518)):
    rows, cols = (height + 1) // 2, (width + 1) // 2
    n = rows * cols
    depth = torch.linspace(1.0, 9.0, width).expand(height, width).clone() * 3.7
    depth[:4, :4] = -1.0
    conf = 1 + torch.rand(height, width) * 20
    rgb = torch.rand(3, height, width)
    gs = recon_engines.gaussians(depth, conf, rgb)
    shapes = {"xyz": [1, n, 2, 3], "rot": [1, n, 2, 4], "scale": [1, n, 2], "opacity": [1, n, 3], "rgb": [1, n, 3]}
    assert {k: list(v.shape) for k, v in gs.items()} == shapes, {k: v.shape for k, v in gs.items()}
    assert all(v.dtype == torch.float32 for v in gs.values())
    xyz = gs["xyz"][0].reshape(rows, cols, 2, 3)
    x, y, z = xyz[..., 0, 0], xyz[..., 0, 1], xyz[..., 0, 2]
    assert -1 < x.min() and x.max() < 1 and (x[:, 1:] > x[:, :-1]).all(), "x runs left to right"
    assert -1 < z.min() and z.max() < 1 and (z[1:] < z[:-1]).all() and z[0, 0] > 0, "z = +1 at the top"
    assert 0 <= y.min() and y.max() <= 1
    assert (y[5, 1:] <= y[5, :-1]).all() and y[5, 0] > y[5, -1], "y falls as depth grows"
    sampled = depth[::2, ::2]
    middle = sampled.median()
    at_median = y[sampled == middle]
    assert torch.allclose(at_median, torch.tensor((1 / recon_engines.PIVOT_D - 0.2) / 9.8)), at_median
    assert (xyz[..., 1, :] == 0).all(), "no motion"
    rot = gs["rot"][0]
    assert (rot[:, 0] == torch.tensor([1.0, 0, 0, 0])).all() and (rot[:, 1] == 0).all()
    scale = gs["scale"][0]
    assert torch.allclose(scale[:, 0], torch.tensor(1.3 * 2 / width)) and torch.allclose(scale[:, 1], torch.tensor(1.3 * 2 / height))
    opacity = gs["opacity"][0]
    o0 = opacity[:, 0].reshape(rows, cols)
    want = recon_engines.OPACITY * (1 - 1 / conf[::2, ::2])
    assert torch.allclose(o0[2:, 2:], want[2:, 2:]) and (o0[:2, :2] == 0).all(), "opacity from conf, 0 behind"
    assert (opacity[:, 1:] == 0).all()
    sigmoid = lambda v: 1 / (1 + math.exp(-v))
    for row in opacity[::997].tolist():
        alphas = [row[0] * sigmoid(-row[1] * (abs(t - a) - row[2])) / sigmoid(row[1] * row[2])
                  for t in (0.0, 0.5, 1.0) for a in (0.0, 1.0)]
        assert max(alphas) - min(alphas) < 1e-9, alphas
    assert torch.equal(gs["rgb"][0], rgb[:, ::2, ::2].permute(1, 2, 0).reshape(n, 3))

    message = update_format.encode(gs, 0, "q8", {"user": 0, "keyframe": 1, "release": 0.0})
    header, out = update_format.decode(message)
    assert header["count"] == n and [f["shape"] for f in header["fields"]] == [s[1:] for s in shapes.values()]
    for entry in header["fields"]:
        error = np.abs(out[entry["name"]] - gs[entry["name"]][0].numpy()).reshape(n, -1).max(0)
        assert (error <= np.asarray(entry["step"]) * 0.5 + 1e-6).all(), (entry["name"], error, entry["step"])
    print(f"{width}x{height}: {n} Gaussians, q8 {len(message)} bytes, y {y.min():.3f}..{y.max():.3f}, "
          f"opacity {o0.min():.3f}..{o0.max():.3f}")

from PIL import Image
for size in ((512, 288), (640, 360)):
    buffer = io.BytesIO()
    Image.fromarray(np.random.default_rng(0).integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)).save(buffer, "JPEG")
    for engine in (recon_engines.Cut3rEngine, recon_engines.StreamVGGTEngine):
        frame = recon_engines.decode_rgb(buffer.getvalue(), engine.SIZE)
        assert frame.dtype == torch.uint8 and list(frame.shape) == [3, engine.SIZE[1], engine.SIZE[0]], frame.shape

kv = [(torch.zeros(1, 16, 3, 8), torch.ones(1, 16, 3, 8)) for _ in range(4)]
state = {"kv": kv, "kv_camera": [None, (torch.zeros(2, 5), torch.zeros(2, 5, dtype=torch.float16))]}
moved = live_server.tensors_to(state, "cpu")
assert isinstance(moved["kv"], list) and isinstance(moved["kv"][0], tuple) and moved["kv_camera"][0] is None
assert torch.equal(moved["kv"][3][1], kv[3][1])
assert live_server.tensors_bytes(state) == 4 * 2 * 384 * 4 + 10 * 4 + 10 * 2 == live_server.tensors_bytes(moved)

class FailingSteps:
    AUTHOR_HEADS = ()
    to_image = staticmethod(lambda frame, device: frame)
    flash_aggregator = staticmethod(lambda model: contextlib.nullcontext())
    new_state = staticmethod(lambda model: {"kv": [None] * 4, "kv_camera": [None] * 2})

    @staticmethod
    def step(model, image, state, heads):
        state["kv"][0] = (torch.zeros(1), torch.zeros(1))
        raise RuntimeError("a head ran out of memory")


engine = object.__new__(recon_engines.StreamVGGTEngine)
engine.steps, engine.model, engine.window = FailingSteps, None, 9
state = {"kv": [(torch.ones(1), torch.ones(1))] * 4, "kv_camera": [(torch.ones(1), torch.ones(1))] * 2}
try:
    engine.update(state, torch.zeros(3, 294, 518))
    raise AssertionError("the failed step was swallowed")
except RuntimeError:
    pass
assert state == FailingSteps.new_state(None), "a failed StreamVGGT step leaves empty caches"

offer = {"event": "offer", "profile": "M", "period": 1.0, "weight": 1.0, "state": "running", "next_keyframe": 3,
         "next_release": 5.0, "bytes": 100}
assert live_server.valid_offer({**offer, "model": "streamvggt", "quality": None}, "streamvggt")
assert not live_server.valid_offer({**offer, "model": "streamvggt", "quality": 17.7}, "streamvggt")
assert not live_server.valid_offer({**offer, "model": "cut3r", "quality": None}, "streamvggt")
assert live_server.valid_offer({**offer, "quality": 17.7}, "streamsplat")
assert not live_server.valid_offer({**offer, "quality": 17.7}, "cut3r")
assert not live_server.valid_offer({**offer, "model": "streamsplat", "quality": None}, "streamsplat")
print("RECON_GAUSSIANS_OK")
