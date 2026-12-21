"""G61's bug check on the CPU: Server.gated() skips only an upload below --novelty against the user's last frame that
ran the model, never keyframe 0, a user with no result to send again, or with the gate off; and with the live
threshold, stump's jittered repeats are below it and its adjacent photos above it. Prints GATE_OK.

  python probes/gate_check.py <tau_live> <stump images_4 dir>
"""
import argparse, sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import live_server, novelty  # noqa: E402
from live_client import frames_of  # noqa: E402

tau, photos = float(sys.argv[1]), sys.argv[2]
server = live_server.Server.__new__(live_server.Server)
server.novelty = novelty
a, b = np.zeros((18, 32), np.float32), np.full((18, 32), 3 * tau, np.float32)
user = SimpleNamespace(previous={}, last_message=b"x", ran_thumb=a)
for gate, keyframe, previous, message, ran, thumb, expected in [
        (tau, 5, {}, b"x", a, a, 0.0), (tau, 5, {}, b"x", a, b, None), (tau, 0, {}, b"x", a, a, None),
        (tau, 5, None, b"x", a, a, None), (tau, 5, {}, None, a, a, None), (tau, 5, {}, b"x", None, a, None),
        (0.0, 5, {}, b"x", a, a, None)]:
    server.args = argparse.Namespace(novelty=gate)
    user.previous, user.last_message, user.ran_thumb = previous, message, ran
    got = server.gated(user, keyframe, thumb if gate else None)
    assert got == expected, (gate, keyframe, previous, message, got, expected)
frames = frames_of(photos, 0)
thumbs = [novelty.thumb(f) for f in frames]
repeats = [novelty.novelty(t, novelty.thumb(novelty.jitter_jpeg(f, novelty.seed_of(novelty.SEED_B, i, 1))))
           for i, (t, f) in enumerate(zip(thumbs, frames))]
adjacent = [novelty.novelty(x, y) for x, y in zip(thumbs, thumbs[1:])]
print(f"stump: repeats below tau {np.mean(np.array(repeats) < tau):.3f}, adjacent above tau {np.mean(np.array(adjacent) >= tau):.3f}")
assert np.mean(np.array(repeats) < tau) >= 0.9 and np.mean(np.array(adjacent) >= tau) >= 0.99
print("GATE_OK")
