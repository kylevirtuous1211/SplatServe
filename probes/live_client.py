#!/usr/bin/env python
"""Headless browsers for the live server (bench/live_server.py, issue #20): each simulated user connects to /user,
uploads a 512x288 JPEG of the next frame of its clip whenever the server sends `capture`, reads each SSU1 result's
header and answers `shown` at once, as a browser does after drawing it. One dashboard listens on /control and
writes every event to <out>/control.jsonl. Prints, per user, results received and the e2e p50 / p95 the server
reported, and checks the protocol (exit 1 on a violation; under the server's --delta, G62, each static-delta must
apply to the user's previous result).

  python probes/live_client.py --users 4 --duration 30 [--url ws://127.0.0.1:8765] [--out dir] [--stagger 0.5]
                               [--video path ...] [--frames 48] [--offset 7] [--bounce] [--close-code 1001]
                               [--last-weight w] [--hold 0.5 --hold-seed 2]

User i streams the i-th --video (round robin), a clip or a directory of photos (centre-cropped to 16:9, in name order),
starting --offset * i frames in. --frames 0 takes every frame; --bounce walks back from the last frame instead of
wrapping to the first, so a static scene is walked along one path. --hold r (G61) makes a share r of the uploads repeats
of the photo before, as a phone held still sends: each photo goes out once and then r / (1 - r) times as a jittered copy
(bench/novelty.py's jitter_jpeg, seeded by --hold-seed and the photo, computed before the run).
"""
import argparse, asyncio, json, struct, time
from pathlib import Path


def frames_of(video, count=48):
    import imageio.v2 as iio, io
    from PIL import Image
    if Path(video).is_dir():
        def crop(image):  # a phone's 16:9 frame from the middle of the photo
            w, h = image.size
            ch = min(h, round(w * 9 / 16))
            cw = min(w, round(ch * 16 / 9))
            return image.crop(((w - cw) // 2, (h - ch) // 2, (w - cw) // 2 + cw, (h - ch) // 2 + ch))
        images = (crop(Image.open(f)) for f in sorted(Path(video).iterdir())
                  if f.suffix.lower() in (".jpg", ".jpeg", ".png"))
    else:
        images = (Image.fromarray(array) for array in iio.get_reader(video))
    out = []
    for index, image in enumerate(images):
        if count and index >= count:
            break
        buffer = io.BytesIO()
        image.convert("RGB").resize((512, 288), Image.BILINEAR).save(buffer, "JPEG", quality=90)
        out.append(buffer.getvalue())
    return out


def frame_index(start, keyframe, n, bounce):
    """The frame a user sends for a keyframe: wrapping to the first frame, or walking back from the last one."""
    j = start + keyframe
    if not bounce or n < 2:
        return j % n
    j %= 2 * n - 2
    return j if j < n else 2 * n - 2 - j


def pick_frame(clip, start, keyframe, bounce):
    """The upload for a keyframe: clip is a list of JPEGs, or (with --hold) a list of [photo, jittered copies...]."""
    if not isinstance(clip[0], list):
        return clip[frame_index(start, keyframe, len(clip), bounce)]
    per = len(clip[0])
    return clip[frame_index(start, keyframe // per, len(clip), bounce)][keyframe % per]


def held(frames, hold, seed):
    """Each photo followed by round(hold / (1 - hold)) jittered copies of itself."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
    from novelty import jitter_jpeg, seed_of
    copies = round(hold / (1 - hold))
    return [[f] + [jitter_jpeg(f, seed_of(seed, i, c)) for c in range(1, copies + 1)] for i, f in enumerate(frames)]


def ssu_header(data):
    if data[:4] != b"SSU1":
        raise ValueError("not SSU1")
    (length,) = struct.unpack("<I", data[4:8])
    return json.loads(data[8:8 + length])


async def user(index, args, frames, results):
    """One headless browser. On {"event": "migrate"} (SplatVisor live migration) it reconnects to the new server with
    the token, as user.html does, and records the gap between the last result before and the first after."""
    import websockets
    record = results[index] = {"admitted": None, "captures": 0, "results": [], "errors": [], "rejected": False,
                               "capture_t": {}, "connect": None}
    await asyncio.sleep(index * args.stagger)
    deadline = record["t_connect"] = time.time()
    deadline += args.duration
    url, query = args.url, f"?weight={args.last_weight}" if args.last_weight and index == args.users - 1 else ""
    while url is not None and time.time() < deadline:
        target, url = url, None
        try:
            async with websockets.connect(target + "/user" + query, max_size=None, origin="http://localhost:5173") as socket:
                record["connect"] = record["connect"] or time.time()  # G34: when the first connection opened
                while time.time() < deadline:
                    try:
                        message = await asyncio.wait_for(socket.recv(), timeout=max(0.1, deadline - time.time()))
                    except asyncio.TimeoutError:
                        break
                    if isinstance(message, bytes):
                        header = ssu_header(message)
                        if header["user"] != record["admitted"]["rank"]:
                            record["errors"].append(f"result for user {header['user']}")
                        if "restored" in header:  # SplatVisor: a snapshot's picture, outside the keyframe order
                            record.setdefault("restored", []).append(header["restored"])
                            continue
                        last = record["results"][-1]["keyframe"] if record["results"] else None
                        if header.get("kind") == "static-delta" and header["base"] != last:
                            record["errors"].append(f"delta of keyframe {header['keyframe']} applies to "
                                                    f"{header['base']}, the last result was {last}")
                        record["results"].append({"keyframe": header["keyframe"], "recv": time.time(),
                                                  "bytes": len(message), "server_end": header["server_end"],
                                                  "release": header["release"], "server": target,
                                                  "capture": record["capture_t"].get(header["keyframe"])})
                        await socket.send(json.dumps({"event": "shown", "keyframe": header["keyframe"]}))
                        continue
                    event = json.loads(message)
                    if event["event"] == "admitted":
                        if record["admitted"] is not None and not event.get("migrated"):
                            record["errors"].append("admitted twice")
                        record["admitted"] = event
                        record.setdefault("t_admitted", time.time())
                        if event.get("migrated"):
                            record["migrations"][-1]["admitted"] = time.time()
                    elif event["event"] == "capture":
                        record["captures"] += 1
                        record["capture_t"][event["keyframe"]] = time.time()
                        await socket.send(pick_frame(frames, index * args.offset, event["keyframe"], args.bounce))
                    elif event["event"] == "migrate":
                        last = record["results"][-1] if record["results"] else None
                        record.setdefault("migrations", []).append(
                            {"event": time.time(), "to": event["url"], "last_keyframe": last and last["keyframe"],
                             "last_recv": last and last["recv"]})
                        url, query = event["url"].rstrip("/"), f"?resume={event['token']}"
                        break
                await socket.close(1000 if url else args.close_code)
        except websockets.exceptions.ConnectionClosed as closed:
            if closed.rcvd and closed.rcvd.code == 4001:
                record["rejected"] = True
            elif closed.rcvd and closed.rcvd.code == 4003:  # SplatVisor: evicted by the operator
                record["evicted"] = True
            else:
                record["errors"].append(f"closed {closed.rcvd.code if closed.rcvd else None}")
    for migration in record.get("migrations", []):  # the first result from the new server
        after = [r for r in record["results"] if r["recv"] > migration["event"]]
        if after:
            migration["first_keyframe"], migration["first_recv"] = after[0]["keyframe"], after[0]["recv"]


async def control(args, events, stop):
    import websockets
    async with websockets.connect(args.url + "/control?preview=1", max_size=None) as socket:
        while not stop.is_set():
            try:
                message = await asyncio.wait_for(socket.recv(), timeout=0.5)
            except asyncio.TimeoutError:
                continue
            if isinstance(message, bytes):
                events.append({"event": "_preview", "user": ssu_header(message)["user"]})
            else:
                events.append(json.loads(message))


async def run(args):
    clips = {video: frames_of(video, args.frames) for video in dict.fromkeys(args.video)}
    if args.hold:
        clips = {video: held(frames, args.hold, args.hold_seed) for video, frames in clips.items()}
    results, events, stop = {}, [], asyncio.Event()
    watcher = asyncio.ensure_future(control(args, events, stop))
    await asyncio.sleep(0.5)
    await asyncio.gather(*(user(index, args, clips[args.video[index % len(args.video)]], results)
                           for index in range(args.users)))
    await asyncio.sleep(1.0)
    stop.set()
    await watcher
    return results, events


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="ws://127.0.0.1:8765")
    parser.add_argument("--users", type=int, default=4)
    parser.add_argument("--duration", type=float, default=30)
    parser.add_argument("--stagger", type=float, default=0.5, help="seconds between users' connects")
    parser.add_argument("--video", nargs="+", default=["third_party/data/kitti360/kitti360.mp4"])
    parser.add_argument("--frames", type=int, default=48, help="frames taken from each clip, 0 for all")
    parser.add_argument("--offset", type=int, default=7, help="user i starts this many frames times i into its clip")
    parser.add_argument("--bounce", action="store_true", help="walk back from the last frame instead of wrapping")
    parser.add_argument("--close-code", type=int, default=1001)
    parser.add_argument("--last-weight", type=float,
                        help="the last user joins with /user?weight=w (counts under --policy wfq --allow-weight; G53)")
    parser.add_argument("--hold", type=float, default=0.0,
                        help="G61: this share of uploads repeat the photo before as a jittered copy (0.5: each photo twice)")
    parser.add_argument("--hold-seed", type=int, default=2)
    parser.add_argument("--out")
    args = parser.parse_args()
    results, events = asyncio.run(run(args))
    if args.out:
        Path(args.out).mkdir(parents=True, exist_ok=True)
        Path(args.out, "control.jsonl").write_text("".join(json.dumps(event) + "\n" for event in events))
        Path(args.out, "users.json").write_text(json.dumps(results, indent=1))
    problems = []
    kinds = {}
    for event in events:
        kinds[event["event"]] = kinds.get(event["event"], 0) + 1
    if not events or events[0]["event"] != "snapshot":
        problems.append("the dashboard's first event is not snapshot")
    for index, record in sorted(results.items()):
        if record["rejected"]:
            print(f"user {index}: rejected (4001)")
            continue
        rank = record["admitted"]["rank"] if record["admitted"] else None
        e2e = sorted(event["e2e"] for event in events if event["event"] == "shown" and event["rank"] == rank)
        keyframes = [result["keyframe"] for result in record["results"]]
        if keyframes != sorted(set(keyframes)):
            problems.append(f"user {index}: results out of order or repeated")
        if record["errors"]:
            problems.append(f"user {index}: {record['errors']}")
        pick = lambda q: e2e[min(len(e2e) - 1, int(q * len(e2e)))] if e2e else float("nan")
        print(f"user {index} (rank {rank}): {record['captures']} captures, {len(keyframes)} results, "
              f"e2e p50 {pick(.5) * 1000:.0f} ms p95 {pick(.95) * 1000:.0f} ms")
        for m in record.get("migrations", []):
            if "first_recv" not in m:
                problems.append(f"user {index}: no result after migrating to {m['to']}")
                continue
            print(f"  migrated to {m['to']}: keyframe {m['last_keyframe']} -> {m['first_keyframe']}, "
                  f"{(m['first_recv'] - m['last_recv']) * 1000:.0f} ms between results "
                  f"(reconnected {(m.get('admitted', float('nan')) - m['event']) * 1000:.0f} ms after the event)")
    print("control events:", json.dumps(kinds, sort_keys=True))
    for problem in problems:
        print("PROBLEM:", problem)
    if problems:
        raise SystemExit(1)
    print("LIVE_CLIENT_OK")


if __name__ == "__main__":
    main()
