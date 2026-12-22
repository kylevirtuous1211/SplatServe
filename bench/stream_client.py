#!/usr/bin/env python
"""The viewers' side of --stream (G20): one WebSocket connection per user to the server's ws://127.0.0.1:PORT/user/<rank>,
started by the server in its own container. Logs one JSONL line per received update (rank, keyframe, release,
bytes, recv time) to --out; with --record K it also saves users 0..K-1's updates as <record>/user<rank>/<keyframe>.ssu,
the files a viewer replays without a GPU (docs/update-format.md). Exits when the server closes every connection."""
import argparse, asyncio, json, struct, time
from pathlib import Path

import websockets


async def user(rank, args, out):
    record = Path(args.record_dir, f"user{rank}") if rank < args.record else None
    if record:
        record.mkdir(parents=True, exist_ok=True)
    async with websockets.connect(f"ws://127.0.0.1:{args.port}/user/{rank}", max_size=None, compression=None,
                                  ping_interval=None) as socket:
        async for message in socket:
            now = time.time()
            length = struct.unpack("<I", message[4:8])[0]
            header = json.loads(message[8:8 + length])
            out.write(json.dumps({"rank": rank, "keyframe": header["keyframe"], "release": header["release"],
                                  "bytes": len(message), "recv": now}) + "\n")
            if record:
                (record / f"{header['keyframe']:04d}.ssu").write_bytes(message)


async def main(args):
    with open(args.out, "w", buffering=1) as out:
        await asyncio.gather(*(user(rank, args, out) for rank in range(args.n)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--record", type=int, default=0, help="save users 0..record-1's updates as .ssu files")
    parser.add_argument("--record-dir")
    asyncio.run(main(parser.parse_args()))
