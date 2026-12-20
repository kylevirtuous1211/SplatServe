"""G61's offline arms on the CPU (no GPU, no CUDA): the hold plan, the per-photo plan and fit views, the jitter's seeds,
GateStep's decisions on synthetic thumbnails, the arms' tau and the snapshot comparison. Prints GATE_OFFLINE_OK.

  python probes/gate_offline_check.py
"""
import sys, tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))
import wholescene_step0 as w  # noqa: E402
from novelty import SEED_B, jitter_image, novelty, seed_of, thumb_image  # noqa: E402

GATE_ARMS = ("S-bf16-h3-gate", "S-bf16-gate4", "S-bf16-gate0")
HELD_ARMS = ("S-bf16-h3",) + GATE_ARMS

root = Path(tempfile.mkdtemp())
scene = root / "fake"
(scene / "images_4").mkdir(parents=True)
rng = np.random.default_rng(0)
for i in range(41):
    pixels = (rng.random((300, 400, 3)) * 255).astype(np.uint8)
    Image.fromarray(pixels).filter(ImageFilter.GaussianBlur(4)).save(scene / "images_4" / f"frame_{i:03d}.png")
files, held, fed = w.scene_split(scene)

base = w.stream_plan("S-bf16", scene)
for arm in HELD_ARMS:
    assert w.stream_plan(arm, scene) == base, arm
    assert w.snapshot_counts(arm, scene) == w.snapshot_counts("S-bf16", scene), arm
    for count in w.snapshot_counts(arm, scene):
        views = w.Scorer.fed_views(SimpleNamespace(order=w.stream_plan(arm, scene)[1]), count)
        assert views == w.Scorer.fed_views(SimpleNamespace(order=base[1]), count), (arm, count)
        assert len(set(views)) == len(views) == min(w.FIT_VIEWS, count), (arm, count, views)

stream = w.held_images(files, fed, 3)
assert len(stream) == len(fed) and all(len(copies) == 4 for copies in stream)
for position, (index, copies) in enumerate(zip(fed, stream)):
    photo = w.square(Image.open(files[index]).convert("RGB"), 252)
    assert copies[0].tobytes() == photo.tobytes(), position
    for copy in (1, 2, 3):
        assert copies[copy].tobytes() == jitter_image(photo, seed_of(SEED_B, position, copy)).tobytes(), (position, copy)
        assert novelty(thumb_image(copies[copy]), thumb_image(photo)) > 0, (position, copy)
    assert len({image.tobytes() for image in copies}) == 4, position
plain = w.held_images(files, fed, 3, jitter=False)
assert all(novelty(thumb_image(image), thumb_image(copies[0])) == 0 for copies in plain for image in copies)
assert all(copies[0].tobytes() == stream[n][0].tobytes() for n, copies in enumerate(plain))
for index, (photo,) in zip(fed, w.held_images(files, fed, 0)):
    assert np.array_equal(np.asarray(photo, dtype=np.float32) / 255, w.load_rgb(files[index], lambda i: w.square(i, 252)))


class Model:
    def __init__(self):
        self.ran = []

    def step(self, frame, memory, precision):
        self.ran.append(frame)
        return f"out{frame}", memory + [frame]


zero = np.zeros((18, 32), np.float32)
for tau, offsets, expected in [(5.0, [0, 2, 4, 6, 6, 12, 9], [1, 0, 0, 1, 0, 1, 0]),
                               (5.0, [0, 5, 5, 10], [1, 1, 0, 1]), (0.0, [0, 0, 0, 3], [1, 1, 1, 1])]:
    model, memory, out = Model(), [], None
    step = w.GateStep(model, "bf16", tau)
    for frame, (offset, runs) in enumerate(zip(offsets, expected)):
        thumb = zero.copy()
        thumb[3, 7] = offset
        before_out, before_memory = out, memory
        out, memory = step(frame, memory, thumb)
        if runs:
            assert step.last_active is None and model.ran[-1] == frame and memory == before_memory + [frame], (tau, frame)
        else:
            assert step.last_active == 0 and out is before_out and memory is before_memory, (tau, frame)
            assert step.last_novelty < tau
    assert len(model.ran) == sum(expected), (tau, model.ran)

saved = w.TAU_OFFLINE
w.TAU_OFFLINE = None
for arm in GATE_ARMS:
    try:
        w.gate_tau(arm)
        raise AssertionError(f"{arm} ran with TAU_OFFLINE unset")
    except SystemExit:
        pass
w.TAU_OFFLINE = 3.0
assert [w.gate_tau(arm) for arm in GATE_ARMS] == [3.0, 12.0, 0.0]
assert w.gate_tau("S-bf16") is None and w.gate_tau("S-bf16-h3") is None
assert isinstance(w.make_stepper(Model(), "S-bf16-gate4", "bf16"), w.GateStep)
assert w.make_stepper(Model(), "S-bf16-gate4", "bf16").tau == 12.0
assert not isinstance(w.make_stepper(Model(), "S-bf16-h3", "bf16"), w.GateStep)
w.TAU_OFFLINE = saved

a, b = root / "a", root / "b"
for run in (a, b):
    (run / "snapshots").mkdir(parents=True)
    np.savez(run / "snapshots" / "n0001.npz", means=np.arange(6, dtype=np.float32).reshape(2, 3))
assert w.snapshots_differ(a, b) == []
np.savez(b / "snapshots" / "n0001.npz", means=np.arange(6, dtype=np.float64).reshape(2, 3))
np.savez(a / "snapshots" / "n0002.npz", means=np.zeros(3, np.float32))
assert w.snapshots_differ(a, b) == ["n0001.npz", "n0002.npz"]
print(f"GATE_OFFLINE_OK {len(fed)} photos x 4, {len(w.snapshot_counts('S-bf16-h3', scene))} snapshots")
