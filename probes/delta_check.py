"""G62's bug check on the CPU: delta streaming (bench/update_format.py's static-delta, live_server.py --delta).
  1. A synthetic S2Tok scene over 40 updates: each update changes a random quarter of the tokens, nudges one SH
     coefficient of one more token by one float32 step, and appends new tokens until a 600-token cap; token 0's
     Gaussian 0 sits at the visibility rule's edge (opacity 1/255, hidden), crosses it at update 5 and falls back at
     update 9. The first message is full, every later one a delta, decoded and applied as a client does
     (update_format.apply). After each: the delta's tokens are exactly the tokens whose values changed or are new (so no
     unchanged token is sent), the client's masks are the scene's, its hidden rows are 0, its visible rows are within
     half the q8 step of the message that last carried them and match the q8 decode of today's static update
     (recon_engines.static_scene) row for row. The full message's fields decode as static_scene's.
  2. A zero-row delta (a gated or parked keyframe) changes nothing; a delta of 0 changed tokens decodes and changes
     nothing, and one whose 2 changed tokens show no row decodes and zeroes those tokens' rows.
  3. Server.delta_message with --delta-check passes 12 updates, then both deltas of 2, each with its changed tokens
     in its update event; a changed token it misses, or a check that raises, stops the server (exit 3).
  4. The outbox: --delta queues every message in order and a full one replaces the queue; without it, the newest
     replaces the older unsent one, as before.
  5. A snapshot restore under --delta drops the queued deltas and the user's mirror, then sends the picture.
Prints DELTA_OK. Usage (in the s2tok-live image, no --gpus): python probes/delta_check.py"""
import argparse, asyncio, collections, sys, tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np, torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))
import live_server, recon_engines, update_format as fmt  # noqa: E402

G, CAP, STEPS = fmt.PER_TOKEN, 600, 40
EDGE = np.float32(1 / 255)
rng = np.random.default_rng(0)


def fresh(tokens):
    n = tokens * G
    quats = rng.normal(size=(n, 4))
    hidden = rng.random(n) < 0.4
    scene = {"means": rng.normal(0, 1, (n, 3)), "quats": quats / np.linalg.norm(quats, axis=1, keepdims=True),
             "scales": rng.uniform(1e-3, 0.1, (n, 3)),
             "opacities": np.where(hidden, rng.uniform(0, 1 / 255, n), rng.uniform(0, 1, n)),
             "sh": rng.normal(0, 0.5, (n, 4, 3))}
    return {k: v.astype(np.float32) for k, v in scene.items()}


def gaussians(scene):
    return SimpleNamespace(**{k: torch.from_numpy(v) for k, v in scene.items()})


def edge(step):
    return EDGE if step < 5 else np.nextafter(EDGE, np.float32(1)) if step < 9 else EDGE / 2


def evolve(old, step):
    """The next update's scene and the tokens whose values differ from old's or are new."""
    scene = {k: v.copy() for k, v in old.items()}
    tokens = len(scene["opacities"]) // G
    for t in rng.choice(tokens, tokens // 4, replace=False):
        for k, v in fresh(1).items():
            scene[k][t * G:(t + 1) * G] = v
    row = int(rng.integers(tokens)) * G + 5
    scene["sh"][row, 2, 1] = np.nextafter(scene["sh"][row, 2, 1], np.float32(9))
    scene["opacities"][0] = edge(step)
    new = min(int(rng.integers(0, 30)), CAP - tokens)
    for k, v in fresh(new).items():
        scene[k] = np.concatenate([scene[k], v])
    differs = np.ones(tokens + new, bool)
    differs[:tokens] = np.any([(scene[k][:tokens * G] != old[k]).reshape(tokens, -1).any(axis=1) for k in old], axis=0)
    return scene, set(np.flatnonzero(differs).tolist())


def masks(opacity):
    return ((opacity.reshape(-1, G) > EDGE).astype(np.int64) << np.arange(G)).sum(axis=1).astype(np.uint32)


def slots(fields):
    token = fields["token"].astype(np.int64) if "token" in fields else np.arange(len(fields["mask"]))
    bits = ((fields["mask"].astype(np.int64)[:, None] >> np.arange(G)) & 1).astype(bool)
    return (token[:, None] * G + np.arange(G))[bits]


def hide(scene):
    """scene with tokens 1 and 2 moved and every one of their Gaussians hidden."""
    scene = {k: v.copy() for k, v in scene.items()}
    scene["opacities"][G:3 * G] = EDGE / 2
    scene["means"][G:3 * G] += 1
    return scene


def tolerance(header, name, values):
    step = np.asarray(next(e for e in header["fields"] if e["name"] == name)["step"], np.float32)
    return step / 2 + np.abs(values.reshape(-1, len(step))).max(axis=0, initial=0) * 4e-6 + 1e-6


scene = fresh(40)
scene["opacities"][0] = edge(0)
mirror = client = None
tol, sizes, crossing = {}, {"delta": [], "static": []}, []
for step in range(STEPS):
    if step:
        scene, truth = evolve(scene, step)
    rows = recon_engines.scene_rows(gaussians(scene))
    tokens = None if mirror is None else fmt.changed_tokens(rows, mirror)
    if tokens is not None:
        assert set(tokens.tolist()) == truth, (step, sorted(set(tokens.tolist()) ^ truth))
        assert len(truth) < 0.4 * len(scene["opacities"]) // G + 30, len(truth)
    meta = {"user": 0, "keyframe": step + 1, **({} if tokens is None else {"base": step})}
    message, _ = fmt.encode_rows(rows, tokens, "q8", meta)
    mirror = {k: v.clone() for k, v in rows.items()}
    header, fields = fmt.decode(message)
    assert header["kind"] == ("static" if tokens is None else "static-delta"), header["kind"]
    client = fmt.apply(client, header, fields)
    carried = slots(fields)
    for name in fmt.STATIC_FIELDS:
        tol.setdefault(name, np.zeros((CAP * G, len(tolerance(header, name, fields[name]))), np.float32))
        tol[name][carried] = tolerance(header, name, fields[name])
    static = recon_engines.static_scene(gaussians(scene), CAP * G)
    static_message = fmt.encode(static, 0, "q8", meta)
    full_header, full = fmt.decode(static_message)
    assert np.array_equal(client["mask"], masks(scene["opacities"])), step
    visible = scene["opacities"] > EDGE
    assert visible.sum() == full_header["count"]
    for name in fmt.STATIC_FIELDS:
        got, bound = client[name].reshape(len(client[name]), -1), tol[name][:len(client[name])]
        exact = rows[name].numpy().reshape(got.shape)
        ref = full[name].reshape(full_header["count"], -1)
        assert not got[~visible].any(), (step, name)
        assert (np.abs(got[visible] - exact[visible]) <= bound[visible]).all(), (step, name)
        assert (np.abs(got[visible] - ref) <= bound[visible] + tolerance(full_header, name, ref)).all(), (step, name)
        if tokens is None:
            assert np.array_equal(fields[name], full[name]), f"the full message's {name} is not static_scene's"
    crossing.append(int(client["mask"][0] & 1))
    if tokens is None:
        first = (len(message), len(static_message))
    else:
        sizes["delta"].append(len(message))
        sizes["static"].append(len(static_message))
assert crossing == [0] * 5 + [1] * 4 + [0] * (STEPS - 9), crossing
assert len(client["mask"]) == CAP
ratio = np.median(np.array(sizes["delta"][-10:]) / np.array(sizes["static"][-10:]))
print(f"1. {STEPS} updates: deltas {min(sizes['delta']):,}-{max(sizes['delta']):,} bytes, {ratio:.3f} of a static "
      f"update at the cap; the full message {first[0]:,} bytes, the static update {first[1]:,}")

empty = fmt.empty_delta({"base": STEPS, "keyframe": STEPS + 1, "gated": True})
header, fields = fmt.decode(empty)
assert header["kind"] == "static-delta" and header["count"] == 0 and header["base"] == STEPS and not fields
assert fmt.apply(client, header, fields) is client

for case, (now, want) in {"no changed token": (scene, []), "2 hidden tokens": (hide(scene), [1, 2])}.items():
    rows = recon_engines.scene_rows(gaussians(now))
    tokens = fmt.changed_tokens(rows, mirror)
    assert tokens.tolist() == want, (case, tokens.tolist())
    header, fields = fmt.decode(fmt.encode_rows(rows, tokens, "q8", {"base": STEPS, "keyframe": STEPS + 1})[0])
    assert header["count"] == 0 and len(fields["token"]) == len(want), (case, header["count"])
    after = fmt.apply(client, header, fields)
    assert np.array_equal(after["mask"], masks(now["opacities"])), case
    kept = np.ones(CAP * G, bool)
    kept[[t * G + j for t in want for j in range(G)]] = False
    for name in fmt.STATIC_FIELDS:
        assert not after[name][~kept].any() and np.array_equal(after[name][kept], client[name][kept]), (case, name)
print(f"2. zero-row delta: {len(empty)} bytes, changes nothing; a delta of no changed token and one of 2 hidden tokens "
      "decode and apply")


def result_of(scene):
    result = recon_engines.static_scene(gaussians(scene), CAP * G)
    result["_rows"] = recon_engines.scene_rows(gaussians(scene))
    return result


server = live_server.Server.__new__(live_server.Server)
server.args, server.update_format = argparse.Namespace(delta=True, delta_check=True), fmt
stopped = []
server.loop = SimpleNamespace(call_soon_threadsafe=lambda function, *args: stopped.append(args))
user = live_server.User(0, None, 0.0, 1.0, None, 1.0)
scene = fresh(40)
for step in range(12):
    truth = set(range(40))
    if step:
        scene, truth = evolve(scene, step)
    message, flags = server.delta_message(user, result_of(scene), {"user": 0, "keyframe": step + 1})
    assert flags == {"checked": True, "changed": len(truth), **({"full": True} if step == 0 else {})}, flags
    assert fmt.decode(message)[0].get("base") == (None if step == 0 else step)
for step, (now, changed) in enumerate(((scene, 0), (hide(scene), 2)), 12):
    message, flags = server.delta_message(user, result_of(now), {"user": 0, "keyframe": step + 1})
    assert flags == {"checked": True, "changed": changed} and fmt.decode(message)[0]["count"] == 0, flags
old = hide(scene)
scene, truth = evolve(old, 14)
result = result_of(scene)
seen = (old["opacities"] > EDGE).reshape(-1, G)
missed = next(t for t in sorted(truth) if t < len(seen) and (seen[t] & (scene["means"][t * G:(t + 1) * G]
                                                                         != old["means"][t * G:(t + 1) * G]).any(1)).any())
for name, value in result["_rows"].items():
    user.mirror[name][missed * G:(missed + 1) * G] = value[missed * G:(missed + 1) * G]
try:
    server.delta_message(user, result, {"user": 0, "keyframe": 15})
    raise AssertionError("--delta-check passed a delta that missed a changed token")
except SystemExit as stop:
    assert stop.code == 3 and stopped and "--delta-check failed" in stopped[0][0], (stop.code, stopped)
try:
    server.check_delta(user, None, b"not SSU1", None, 16)
    raise AssertionError("a --delta-check that raised did not stop the server")
except SystemExit as stop:
    assert stop.code == 3 and "ValueError" in stopped[1][0], (stop.code, stopped)
print(f"3. --delta-check: 14 updates pass; missing token {missed} stops the server: {stopped[0][0]}; so does a check "
      f"that raises: {stopped[1][0]}")


async def outbox():
    class Socket:
        def __init__(self):
            self.gate, self.sent = asyncio.Event(), []

        async def send(self, message):
            await self.gate.wait()
            self.sent.append(int(message))
    out = {}
    for delta in (False, True):
        server = live_server.Server.__new__(live_server.Server)
        server.args, events = argparse.Namespace(delta=delta), []
        server.broadcast = lambda event, binary=None: events.append((event, binary))
        user = live_server.User(0, Socket(), 0.0, 1.0, None, 1.0)
        if delta:
            user.outbox = collections.deque()

        async def deliver(keyframe, full=False):
            server.deliver(user, keyframe, 0.0, 0.0, 0.0, b"%d" % keyframe, 0, {"full": True} if full else {})
            await asyncio.sleep(0)
        for k in (1, 2, 3, 4, 5, 6, 7, 8):
            if k == 5:
                user.socket.gate.set()
                await asyncio.sleep(0.01)
                user.socket.gate.clear()
            await deliver(k, delta and k in (1, 8))
        user.socket.gate.set()
        await asyncio.sleep(0.01)
        drops = [e["keyframe"] for e, _ in events if e["event"] == "drop"]
        previews = [e["keyframe"] for e, binary in events if e["event"] == "update" and binary is not None]
        out[delta] = user.socket.sent, drops, previews
    return out


got = asyncio.run(outbox())
assert got[False] == ([1, 4, 5, 8], [2, 3, 6, 7], [1, 2, 3, 4, 5, 6, 7, 8]), got[False]
assert got[True] == ([1, 2, 3, 4, 5, 8], [6, 7], [1, 8]), got[True]
print(f"4. outbox: latest wins sends {got[False][0]}, --delta sends {got[True][0]} (6, 7 replaced by the full 8)")


async def restore(snapshots):
    server = live_server.Server.__new__(live_server.Server)
    server.args = argparse.Namespace(delta=True, snapshots=snapshots, model="s2tok")
    server.engine, server.update_format = SimpleNamespace(torch=torch), fmt
    server.on_gpu = lambda function: asyncio.sleep(0, function())
    events, sent = [], []
    server.broadcast = lambda event, binary=None: events.append(event)

    async def send(message):
        sent.append(message)
    user = live_server.User(0, SimpleNamespace(send=send), 0.0, 1.0, None, 1.0)
    user.state, user.mirror, user.outbox = "suspended", {}, collections.deque([(2, b"2"), (3, b"3")])
    picture = fmt.encode_rows(recon_engines.scene_rows(gaussians(scene)), None, "q8", {"user": 0, "keyframe": 1})[0]
    torch.save({"previous": {}, "ssu": picture, "meta": {"model": "s2tok"}}, Path(snapshots, "a.pt"))
    await server.restore(user, "a")
    drops = [e["keyframe"] for e in events if e["event"] == "drop"]
    assert drops == [2, 3] and not user.outbox and user.mirror is None, (drops, user.outbox, user.mirror)
    assert len(sent) == 1 and fmt.decode(sent[0])[0]["restored"] == "a", sent
    return drops


with tempfile.TemporaryDirectory() as snapshots:
    print(f"5. restore: drops the queued deltas {asyncio.run(restore(snapshots))} and the mirror, sends the picture")
print("DELTA_OK")
