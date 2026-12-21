#!/usr/bin/env python
"""Bug check for probes/live_client.py's frame choice, no GPU and no server:
  1. frame_index wraps without --bounce (the old `index * 7 + keyframe` order) and walks back from the last frame
     with it, never repeating the end frames.
  2. frames_of on a directory of 3:2 photos: in name order, centre-cropped to 16:9, 512x288 JPEGs; --frames 0 is all.
Prints LIVE_CLIENT_CHECK_OK.
  docker run --rm --network none --user "$(id -u):$(id -g)" -v "$PWD:$PWD:ro" -w "$PWD" s2tok-live:96e8f58 \\
    python -B probes/live_client_check.py
"""
import io, sys, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from live_client import frame_index, frames_of
from PIL import Image

assert [frame_index(0, k, 4, True) for k in range(8)] == [0, 1, 2, 3, 2, 1, 0, 1]
assert [frame_index(3 * 7, k, 48, False) for k in range(3)] == [(21 + k) % 48 for k in range(3)]
assert [frame_index(5, k, 4, True) for k in range(3)] == [1, 0, 1]
assert [frame_index(0, k, 1, True) for k in range(3)] == [0, 0, 0]

with tempfile.TemporaryDirectory() as folder:
    for name, shade in (("b.JPG", 200), ("a.JPG", 100), ("c.png", 50)):
        photo = Image.new("RGB", (600, 400), (0, 0, 0))
        photo.paste((shade, shade, shade), (0, 31, 600, 369))  # the 16:9 middle band
        photo.save(Path(folder, name))
    Path(folder, "notes.txt").write_text("not a frame")
    frames = [Image.open(io.BytesIO(f)) for f in frames_of(folder, 0)]
    assert len(frames) == 3 and len(frames_of(folder, 2)) == 2
    assert all(f.format == "JPEG" and f.size == (512, 288) for f in frames)
    for frame, shade in zip(frames, (100, 200, 50)):
        lo, hi = frame.convert("L").getextrema()
        assert abs(lo - shade) <= 3 and abs(hi - shade) <= 3, (lo, hi, shade)  # no black bars: the crop is 16:9

print("LIVE_CLIENT_CHECK_OK")
