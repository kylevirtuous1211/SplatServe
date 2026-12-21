"""splatctl: SplatVisor's command line, like virsh for the live server's sessions (bench/live_server.py).

  python bench/splatctl.py [--server ws://127.0.0.1:8765] list
  python bench/splatctl.py pause|resume|suspend|evict <rank>
  python bench/splatctl.py profile <rank> S|M|L
  python bench/splatctl.py snapshot <rank> [name]
  python bench/splatctl.py restore <rank> <name>
  python bench/splatctl.py snapshots
  python bench/splatctl.py hibernate|wake        the whole server process off / back on the GPU (cuda-checkpoint)
  python bench/splatctl.py migrate <rank> ws://127.0.0.1:8766 [--public ws://...]   live migration to another server

It sends one command on /control and prints the server's reply (exit 1 when the server refuses it). A server started
with --control-token needs --token (or $SPLATCTL_TOKEN) for every command but list and snapshots.
bench/splatctl.sh runs it in the StreamSplat image, which has the websockets package.
"""
import argparse, asyncio, json, os, sys, urllib.parse


async def call(server, message, token=None):
    import websockets
    query = f"?token={urllib.parse.quote(token)}" if token else ""
    async with websockets.connect(f"{server.rstrip('/')}/control{query}", max_size=None) as socket:
        await socket.send(json.dumps({**message, "id": 1}))
        async for text in socket:
            if isinstance(text, bytes):
                continue
            reply = json.loads(text)
            if reply.get("event") == "reply" and reply.get("id") == 1:
                return reply


def show(reply):
    if reply.get("cmd") == "list" and reply.get("ok"):
        print(f"load {reply['load']:.2f} (update {reply['service'] * 1000:.1f} ms), "
              f"GPU allocated {reply['gpu_allocated'] / 2**20:.0f} MiB"
              + (", HIBERNATED (off the GPU)" if reply.get("hibernated") else ""))
        batch = reply.get("batch") or {}
        if batch.get("pid"):
            print(f"best-effort tenant {batch['pid']}: {batch['state']} ({reply.get('batch_queries', 0)} cuda-checkpoint runs on it)")
        print(f"{'rank':>4}  {'state':<9} {'profile':<7} {'period':>6} {'weight':>6} {'quality':>7}  idle  features")
        for u in sorted(reply["users"], key=lambda u: u["rank"]):
            print(f"{u['rank']:>4}  {u['state']:<9} {u['profile']:<7} {u['period']:>5.2f}s {u['weight']:>6.1f} "
                  f"{'-' if u['quality'] is None else format(u['quality'], '.1f') + 'dB':>7}  {'yes' if u['idle'] else 'no ':<4}  "
                  f"{u['state_bytes'] / 2**20:.1f} MiB")
    elif reply.get("cmd") == "migrate" and reply.get("ok"):
        t = reply["times"]
        ms = lambda a, b: (t[b] - t[a]) * 1000
        print(f"migrated user {reply['rank']}: {reply['bytes'] / 2**20:.1f} MiB; keyframe in flight finished "
              f"{ms('start', 'quiet'):.0f} ms, packed {ms('quiet', 'packed'):.0f} ms, destination reserved "
              f"{ms('packed', 'reserved'):.0f} ms, copied and loaded {ms('reserved', 'copied'):.0f} ms; "
              f"total {ms('start', 'copied'):.0f} ms")
    elif reply.get("cmd") in ("hibernate", "wake") and reply.get("ok") and "ms" in reply:
        print(f"{'hibernated' if reply['hibernated'] else 'awake'} in {reply['ms']:.0f} ms")
    elif reply.get("cmd") == "snapshots" and reply.get("ok"):
        print("\n".join(reply["snapshots"]) or "(none)")
    else:
        print(json.dumps({k: v for k, v in reply.items() if k not in ("event", "id", "t")}))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--server", default="ws://127.0.0.1:8765")
    parser.add_argument("cmd", choices=["list", "pause", "resume", "suspend", "evict", "profile", "snapshot",
                                        "restore", "snapshots", "migrate", "hibernate", "wake"])
    parser.add_argument("rank", nargs="?", type=int)
    parser.add_argument("arg", nargs="?", help="the profile (S, M, L), the snapshot's name or the destination server")
    parser.add_argument("--public", help="migrate: the destination's URL as the browser reaches it, if not the same")
    parser.add_argument("--token", default=os.environ.get("SPLATCTL_TOKEN"), help="the server's --control-token")
    args = parser.parse_args()
    message = {"cmd": args.cmd}
    if args.cmd not in ("list", "snapshots", "hibernate", "wake"):
        if args.rank is None:
            parser.error(f"{args.cmd} needs a rank")
        message["rank"] = args.rank
    if args.cmd == "profile":
        message["profile"] = args.arg
    elif args.cmd in ("snapshot", "restore") and args.arg:
        message["name"] = args.arg
    elif args.cmd == "migrate":
        message["to"], message["public"] = args.arg, args.public
    reply = asyncio.run(call(args.server, message, args.token))
    show(reply)
    sys.exit(0 if reply.get("ok") else 1)


if __name__ == "__main__":
    main()
