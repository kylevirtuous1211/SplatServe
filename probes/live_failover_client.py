#!/usr/bin/env python
"""Headless browsers for G45 (issue #42): like probes/live_client.py's users (whose frames_of and ssu_header this
imports), but each one reconnects after an abnormal close the way viewer/src/ssu/user-client.ts does (0.5 s, then
doubling to 2 s, until the run ends), and records client-side times: every connect (rank, session token), every
close (code), every capture asked and every result received. `summarize` then reads those records and the
supervisor's events (bench/live_ha.py --log) and gives, per user, the recovery (the first result after the fault,
from the fault), the captures that never got a result, and the capture-to-result e2e before and after the fault.

  python probes/live_failover_client.py run --users 5 --duration 60 [--url ws://127.0.0.1:8765] [--stagger 0.5]
                                            [--video path] [--out dir] [--resume]
  python probes/live_failover_client.py summarize <out> <events.jsonl>     # writes <out>/summary.json, prints it

--resume reconnects with ?resume=<session token from `admitted`> (needs the server's snapshot hooks; without them a
plain reconnect joins as a new user, which is what the browser does by default).
Checks (exit 1): every result's user is this connection's rank; every user was admitted at least once."""
import argparse, asyncio, json, statistics, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from live_client import frames_of, ssu_header  # noqa: E402

BACKOFF_FIRST, BACKOFF_MAX = 0.5, 2.0


async def user(index, args, frames, results):
    import websockets
    record = results[index] = {"connects": [], "closes": [], "captures": [], "results": [], "errors": []}
    await asyncio.sleep(index * args.stagger)
    deadline = record["t_start"] = time.time()
    deadline += args.duration
    rank, session, backoff, frame = None, None, BACKOFF_FIRST, 0
    while time.time() < deadline:
        query = f"?resume={session}" if (args.resume and session) else "?profile=M"
        t_try = time.time()
        try:
            async with websockets.connect(args.url + "/user" + query, max_size=None, origin="http://localhost:5173",
                                          open_timeout=5) as socket:
                rank = None
                while time.time() < deadline:
                    try:
                        message = await asyncio.wait_for(socket.recv(), timeout=max(0.1, deadline - time.time()))
                    except asyncio.TimeoutError:
                        break
                    if isinstance(message, bytes):
                        header = ssu_header(message)
                        if rank is None or header["user"] != rank:
                            record["errors"].append(f"result for user {header['user']} while rank is {rank}")
                        if "restored" in header:
                            record.setdefault("restored", []).append({"t": time.time(), "name": header["restored"]})
                            continue
                        record["results"].append({"keyframe": header["keyframe"], "recv": time.time(), "rank": rank,
                                                  "release": header.get("release"), "server_end": header.get("server_end")})
                        await socket.send(json.dumps({"event": "shown", "keyframe": header["keyframe"]}))
                        continue
                    event = json.loads(message)
                    kind = event.get("event")
                    if kind == "admitted":
                        rank, backoff = event["rank"], BACKOFF_FIRST
                        resumed = bool(event.get("migrated") or event.get("restored"))
                        if event.get("session"):
                            session = event["session"]
                        record["connects"].append({"t": time.time(), "t_try": t_try, "rank": rank, "session": session,
                                                   "resumed": resumed, "state": event.get("state")})
                    elif kind == "capture":
                        record["captures"].append({"keyframe": event["keyframe"], "t": time.time(), "rank": rank})
                        await socket.send(frames[frame % len(frames)])
                        frame += 1
                    elif kind == "migrate":  # SplatVisor's planned move: follow, as the browser does
                        session = event.get("token")
                        break
                if time.time() >= deadline:
                    await socket.close(1001)
                    record["closes"].append({"t": time.time(), "code": 1001, "ours": True})
                    return
                code = socket.close_code if socket.close_code is not None else 1006
        except Exception as error:  # refused, reset, handshake failed while the server is away
            code = getattr(error, "code", None) or getattr(getattr(error, "rcvd", None), "code", None) or 1006
            if rank is None and not isinstance(error, (OSError, asyncio.TimeoutError)) and "4001" not in str(error):
                record["errors"].append(f"connect: {type(error).__name__}: {str(error)[:80]}") if len(record["errors"]) < 5 else None
        record["closes"].append({"t": time.time(), "code": code, "ours": False})
        if code in (4001, 4002):  # refused: do not hammer a full server
            await asyncio.sleep(2.0)
        else:
            await asyncio.sleep(backoff)
            backoff = min(BACKOFF_MAX, backoff * 2)


async def run(args):
    frames = frames_of(args.video)
    results = {}
    await asyncio.gather(*(user(index, args, frames, results) for index in range(args.users)))
    out = Path(args.out) if args.out else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
        (out / "users.json").write_text(json.dumps(results, indent=1))
    problems = []
    for index, record in sorted(results.items()):
        if not record["connects"]:
            problems.append(f"user {index}: never admitted")
        problems += [f"user {index}: {error}" for error in record["errors"]]
        print(f"user {index}: {len(record['connects'])} connects, {len(record['captures'])} captures, "
              f"{len(record['results'])} results, closes {[c['code'] for c in record['closes']]}")
    if problems:
        print("PROBLEM:", *problems, sep="\n  ")
        sys.exit(1)
    print("LIVE_FAILOVER_CLIENT_OK")


def percentile(values, q):
    if not values:
        return None
    values = sorted(values)
    return values[min(len(values) - 1, int(round(q * (len(values) - 1))))]


def summarize(out, events_path):
    """Per user: recovery from the fault, captures without a result, e2e before and after. Written to summary.json."""
    users = json.loads((Path(out) / "users.json").read_text())
    events = [json.loads(line) for line in Path(events_path).read_text().splitlines()]
    fault = next((e for e in events if e["event"] == "fault_injected"), None)
    died = next((e for e in events if e["event"] == "backend_died" and e.get("role") == "active"), None)
    switched = next((e for e in events if e["event"] == "switched"), None)
    t_fault = fault["at"] if fault else (died["t"] if died else None)
    summary = {"fault_at": t_fault, "died_at": died["t"] if died else None, "switched_at": switched["t"] if switched else None,
               "switched_after_s": switched["after_s"] if switched else None, "from_standby": switched.get("from_standby") if switched else None,
               "connections_closed": next((e["count"] for e in events if e["event"] == "connections_closed"), None),
               "standby_ready_after_s": next((e["after_s"] for e in events if e["event"] == "standby_ready" and switched and e["t"] > switched["t"]), None),
               "users": {}}
    for index, record in sorted(users.items(), key=lambda kv: int(kv[0])):
        results, captures = record["results"], record["captures"]
        admitted_at = [c["t"] for c in record["connects"]]

        def connection(t):  # the user's connection a time belongs to: the last admission before it. Not the rank: a
            return sum(1 for a in admitted_at if a <= t) - 1  # readmitted user may get its old rank and keyframe 0 again
        by_key = {}
        for capture in captures:  # a capture's result: the result with the same keyframe on the same connection
            by_key.setdefault((connection(capture["t"]), capture["keyframe"]), capture["t"])
        result_key = lambda r: (connection(r["recv"]), r["keyframe"])
        e2e = [(r["recv"] - by_key[result_key(r)], r["recv"]) for r in results if result_key(r) in by_key]
        entry = {"connects": len(record["connects"]), "ranks": [c["rank"] for c in record["connects"]],
                 "resumed": [c["resumed"] for c in record["connects"]], "closes": [c["code"] for c in record["closes"]],
                 "captures": len(captures), "results": len(results), "errors": record["errors"]}
        if t_fault is not None:
            before = [r for r in results if r["recv"] < t_fault]
            after = [r for r in results if r["recv"] >= t_fault]
            entry["last_before_fault"] = before[-1]["recv"] - t_fault if before else None
            entry["recovery"] = after[0]["recv"] - t_fault if after else None  # None: no result after the fault
            entry["gap"] = after[0]["recv"] - before[-1]["recv"] if before and after else None
            answered = {result_key(r) for r in results}
            entry["lost"] = sum(1 for c in captures if c["t"] < (after[0]["recv"] if after else float("inf"))
                                and (connection(c["t"]), c["keyframe"]) not in answered)
            if after:  # where the recovery went: the reconnect, the wait for the user's capture slot, the first result
                readmit = next((a for a in admitted_at if a > t_fault), None)
                first_capture = next((c["t"] for c in captures if readmit is not None and c["t"] > readmit), None)
                entry["readmit"] = readmit - t_fault if readmit is not None else None
                entry["first_capture"] = first_capture - readmit if first_capture is not None else None
                entry["first_result"] = after[0]["recv"] - first_capture if first_capture is not None else None
            entry["e2e_before_p50"] = percentile([d for d, t in e2e if t < t_fault], 0.5)
            entry["e2e_before_p95"] = percentile([d for d, t in e2e if t < t_fault], 0.95)
            post = [d for d, t in e2e if switched and t >= switched["t"] + 3]  # from 3 s after the takeover
            entry["e2e_after_p50"], entry["e2e_after_p95"] = percentile(post, 0.5), percentile(post, 0.95)
        else:
            entry["e2e_p50"], entry["e2e_p95"] = percentile([d for d, t in e2e], 0.5), percentile([d for d, t in e2e], 0.95)
        summary["users"][index] = entry
    (Path(out) / "summary.json").write_text(json.dumps(summary, indent=1))
    recoveries = [u["recovery"] for u in summary["users"].values() if u.get("recovery") is not None]
    print(json.dumps({"fault_at": t_fault, "switched_after_s": summary["switched_after_s"],
                      "recovery_median": statistics.median(recoveries) if recoveries else None,
                      "recovery_max": max(recoveries, default=None), "recovered": f"{len(recoveries)}/{len(summary['users'])}",
                      "lost_max": max((u.get("lost", 0) for u in summary["users"].values()), default=None)}))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    runp = sub.add_parser("run")
    runp.add_argument("--url", default="ws://127.0.0.1:8765")
    runp.add_argument("--users", type=int, default=5)
    runp.add_argument("--duration", type=float, default=60)
    runp.add_argument("--stagger", type=float, default=0.5)
    runp.add_argument("--video", default="third_party/data/kitti360/kitti360.mp4")
    runp.add_argument("--out")
    runp.add_argument("--resume", action="store_true", help="reconnect with ?resume=<session token>")
    summ = sub.add_parser("summarize")
    summ.add_argument("out")
    summ.add_argument("events")
    args = parser.parse_args()
    if args.command == "run":
        asyncio.run(run(args))
    else:
        summarize(args.out, args.events)


if __name__ == "__main__":
    main()
