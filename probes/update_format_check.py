"""G20 bug check, no GPU: bench/update_format.py round trips and the --stream transport.
  1. Synthetic updates shaped like OptD's pred_gs (73,728 Gaussians, value ranges of a real update, one constant
     channel): fp32 decodes bit-exact, fp16 equals a float16 cast, q8 is within half a step of every value;
     the payload starts at a multiple of 8 and every field at a multiple of 4 (JavaScript typed arrays need it).
  2. A static update shaped like S2Tok's whole scene (128,000 Gaussians, SH degree 1): the same three checks, the
     header's kind, sh_degree, capacity, centre and radius, and no anchors.
  3. capacity.Streamer with 2 users and 3 updates each over loopback: the viewers log every update, and the
     recorded .ssu files equal the bytes sent.
Prints UPDATE_FORMAT_OK. Usage (in the StreamSplat image, no --gpus): python probes/update_format_check.py"""
import json, struct, sys, tempfile, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))
import numpy as np, torch
import capacity, update_format

N = 73728
torch.manual_seed(0)
gs = {"xyz": torch.rand(1, N, 2, 3) * 2 - 1, "rot": torch.rand(1, N, 2, 4), "scale": torch.rand(1, N, 2) * 0.019 + 5e-4,
      "opacity": torch.rand(1, N, 3) * 62, "rgb": torch.rand(1, N, 3)}
gs["rot"][..., 1, 3] = 0.25  # a constant channel
meta = {"user": 3, "keyframe": 17, "release": 1.5}
for fmt in update_format.FORMATS:
    message = update_format.encode(gs, 0, fmt, meta)
    header, out = update_format.decode(message)
    length = struct.unpack("<I", message[4:8])[0]
    assert (8 + length) % 8 == 0 and all(entry["offset"] % 4 == 0 for entry in header["fields"]), fmt
    assert header["format"] == fmt and header["count"] == N and header["keyframe"] == 17, header
    assert len(message) == 8 + length + sum(entry["bytes"] for entry in header["fields"]), fmt
    worst = 0.0
    for name in update_format.FIELDS:
        want = gs[name][0].numpy()
        if fmt == "fp32":
            assert np.array_equal(out[name], want), name
        elif fmt == "fp16":
            assert np.array_equal(out[name], want.astype(np.float16).astype(np.float32)), name
        else:
            entry = next(e for e in header["fields"] if e["name"] == name)
            step = np.asarray(entry["step"], np.float32)
            error = np.abs(out[name].reshape(N, -1) - want.reshape(N, -1))
            assert (error <= step / 2 * 1.001 + 1e-6).all(), (name, error.max(), step.max())
            worst = max(worst, float((error / step).max()))
    print(f"{fmt}: {len(message):,} bytes, round trip OK" + (f" (worst error {worst:.3f} steps)" if fmt == "q8" else ""))

S = 128000
static = {"xyz": torch.randn(1, S, 3) * 3, "rot": torch.nn.functional.normalize(torch.randn(1, S, 4), dim=-1),
          "scale": torch.rand(1, S, 3) * 8 - 9, "opacity": torch.rand(1, S, 1), "sh": torch.randn(1, S, 4, 3) * 0.5,
          "_kind": "static", "_header": {"sh_degree": 1, "capacity": S, "center": [0.1, 0.2, 3.0], "radius": 4.5}}
for fmt in update_format.FORMATS:
    message = update_format.encode(static, 0, fmt, meta)
    header, out = update_format.decode(message)
    length = struct.unpack("<I", message[4:8])[0]
    assert (8 + length) % 8 == 0 and all(entry["offset"] % 4 == 0 for entry in header["fields"]), fmt
    assert header["kind"] == "static" and "anchors" not in header and header["sh_degree"] == 1, header
    assert header["capacity"] == S and header["center"] == [0.1, 0.2, 3.0] and header["radius"] == 4.5, header
    assert [entry["name"] for entry in header["fields"]] == list(update_format.STATIC_FIELDS), header
    for name in update_format.STATIC_FIELDS:
        want = static[name][0].numpy()
        if fmt == "fp32":
            assert np.array_equal(out[name], want), name
        elif fmt == "fp16":
            assert np.array_equal(out[name], want.astype(np.float16).astype(np.float32)), name
        else:
            entry = next(e for e in header["fields"] if e["name"] == name)
            error = np.abs(out[name].reshape(S, -1) - want.reshape(S, -1))
            magnitude = np.abs(want.reshape(S, -1)).max(axis=0)  # float32 rounding of min + q * step at |x| ~ 13
            tolerance = np.asarray(entry["step"], np.float32) / 2 + magnitude * 4e-6 + 1e-6
            assert (error <= tolerance).all(), (name, error.max())
    print(f"static {fmt}: {len(message):,} bytes ({len(message) / S:.1f} per Gaussian), round trip OK")

run = Path(tempfile.mkdtemp())
streamer = capacity.Streamer(2, 8766, run, record=1)
sent = {}
for keyframe in range(3):
    for rank in range(2):
        message = update_format.encode(gs, 0, "q8", {"user": rank, "keyframe": keyframe, "release": time.time()})
        sent[rank, keyframe] = message
        streamer.send(rank, message)
streamer.close()
rows = [json.loads(line) for line in (run / "recv.jsonl").read_text().splitlines()]
assert sorted((row["rank"], row["keyframe"]) for row in rows) == sorted(sent), rows
assert all(row["bytes"] == len(sent[row["rank"], row["keyframe"]]) for row in rows), rows
for keyframe in range(3):
    assert (run / "record/user0" / f"{keyframe:04d}.ssu").read_bytes() == sent[0, keyframe], keyframe
assert not (run / "record/user1").exists()
print(f"transport: {len(rows)} updates received, user 0 recorded")
print("UPDATE_FORMAT_OK")
