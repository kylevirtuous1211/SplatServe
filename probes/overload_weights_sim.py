#!/usr/bin/env python
"""G53's step 0, on the CPU: the live server's GPU loop (bench/live_server.py gpu_loop) simulated with a fixed update
time, for 6 S2Tok users at 1 Hz on stump, one over G48's capacity of 5 (176 ms per update at 5-6 users, G48).
Each user releases a keyframe every period, phases evenly spread; a keyframe still waiting when its user's next one
is released is dropped (latest wins); the loop serves one waiting user at a time, round-robin by rank after the last
served (--policy rr) or by capacity.Stride (--policy wfq), the classes the server uses. Arms: rr, and wfq with the
sixth user at weight 1, 0.5 and 0.25. Per user: p95 latency from release to the end of its update, and the share of
its keyframes dropped.

  python probes/overload_weights_sim.py [out.json]     prints each arm and whether the gate passes; exit 0 either way

Gate (G53's plan): some weight arm keeps the first five users with no drop and a p95 under 0.5 s; if none does, G53
stops here. A positive control runs first: 5 users at 176 ms under rr must have no drop and a p95 under 1 s."""
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))
from capacity import Stride, percentile

SERVICE, PERIOD, DURATION, GATE_P95 = 0.176, 1.0, 180.0, 0.5


def simulate(weights, policy, service=SERVICE, period=PERIOD, duration=DURATION):
    n = len(weights)
    origin = [rank / n * period for rank in range(n)]
    released = [0] * n  # keyframes released so far per user
    waiting = {}  # rank -> release time of its one waiting keyframe
    latency, drops = [[] for _ in range(n)], [0] * n
    stride, last, now = Stride(list(weights)), -1, 0.0

    def next_release(rank):
        return origin[rank] + released[rank] * period

    while True:
        for rank in range(n):
            while next_release(rank) <= now and next_release(rank) < duration:
                if rank in waiting:
                    drops[rank] += 1
                waiting[rank] = next_release(rank)
                released[rank] += 1
        if not waiting:
            future = [next_release(rank) for rank in range(n) if next_release(rank) < duration]
            if not future:
                break
            now = min(future)
            continue
        ranks = sorted(waiting)
        if policy == "wfq":
            rank = stride.order(ranks, lambda r: waiting[r])[0]
        else:
            rank = min(ranks, key=lambda r: (r - last - 1) % n)
        release = waiting.pop(rank)
        now += service
        latency[rank].append(now - release)
        if policy == "wfq":
            stride.served(rank)
        last = rank
    return [{"p95": percentile(latency[rank], .95), "dropped": drops[rank] / released[rank], "served": len(latency[rank])}
            for rank in range(n)]


def main():
    control = simulate([1.0] * 5, "rr")
    assert all(u["dropped"] == 0 and u["p95"] < 1.0 for u in control), f"positive control failed: {control}"
    arms = {"rr": simulate([1.0] * 6, "rr")}
    for w in (1.0, 0.5, 0.25):
        arms[f"wfq-{w}"] = simulate([1.0] * 5 + [w], "wfq")
    result = {"control_5_rr": control, "arms": arms}
    for name, users in arms.items():
        first = users[:5]
        result.setdefault("summary", {})[name] = s = {
            "first5_worst_p95": max(u["p95"] for u in first), "first5_dropped": max(u["dropped"] for u in first),
            "sixth_p95": users[5]["p95"], "sixth_dropped": users[5]["dropped"]}
        print(f"{name:9s} first five: worst p95 {s['first5_worst_p95']:.3f} s, most dropped {s['first5_dropped']:.1%} | "
              f"sixth: p95 {s['sixth_p95']:.3f} s, dropped {s['sixth_dropped']:.1%}")
    result["gate_passes"] = any(s["first5_dropped"] == 0 and s["first5_worst_p95"] < GATE_P95
                                for name, s in result["summary"].items() if name.startswith("wfq"))
    print("gate passes:", result["gate_passes"])
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
