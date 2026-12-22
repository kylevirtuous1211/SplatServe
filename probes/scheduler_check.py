#!/usr/bin/env python
"""G21's bug check for the server's --policy, on the CPU.

  python probes/scheduler_check.py              order_pending on fixed cases, then a simulated server with one
                                                backlogged user: rr must keep the round-robin invariant, fifo must break it
  python probes/scheduler_check.py <run-dir>... the invariant on real batch-1 runs: prints each run's violation count

The invariant: a user is never served twice while another user, already waiting when the first of those two
services started, gets no service in between. A user's updates are served in release order, so that user was
waiting if its next update served after the first service had been released by then.
"""
import bisect, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))
from capacity import order_pending


def violations(services):
    """services: (rank, release, start) per update. Counts pairs of one user's consecutive services that another
    waiting user got no service between."""
    by_rank = {}
    for rank, release, start in sorted(services, key=lambda row: row[2]):
        by_rank.setdefault(rank, []).append((release, start))
    starts = {rank: [start for _, start in rows] for rank, rows in by_rank.items()}
    count = 0
    for rank, own in by_rank.items():
        for (_, first), (_, second) in zip(own, own[1:]):
            for other, rows in by_rank.items():
                following = bisect.bisect_right(starts[other], first)
                if other != rank and following < len(rows):
                    release, start = rows[following]
                    count += release <= first and start > second
    return count


def simulate(policy, users=4, heavy_period=0.1, period=1.0, service=0.2, duration=20.0):
    """The server loop of capacity.serve with a fixed service time: rank 0 sends every heavy_period."""
    origin = [rank / users * period for rank in range(users)]
    done, now, last_served, services = [0] * users, 0.0, users - 1, []

    def release(rank):
        return origin[rank] + done[rank] * (heavy_period if rank == 0 else period)

    while now < duration:
        released = [rank for rank in range(users) if release(rank) <= now]
        if not released:
            now = min(release(rank) for rank in range(users))
            continue
        rank = order_pending(released, release, policy, last_served, users)[0]
        services.append((rank, release(rank), now))
        done[rank] += 1
        last_served = rank
        now += service
    return services


def self_check():
    times = {0: 5.0, 2: 1.0, 3: 3.0}.get
    assert order_pending([2, 0, 3], times, "fifo", 1, 4) == [2, 3, 0]
    assert order_pending([2, 0, 3], times, "rr", 2, 4) == [3, 0, 2]
    assert order_pending([2, 0, 3], times, "rr", 3, 4) == [0, 2, 3]
    rr, fifo = violations(simulate("rr")), violations(simulate("fifo"))
    assert rr == 0, f"rr broke the round-robin invariant {rr} times"
    assert fifo > 0, "fifo with a backlogged user kept the invariant: the check cannot see a violation"
    print(f"scheduler check OK (simulated: rr 0 violations, fifo {fifo})")


def run_services(run):
    return [(row["rank"], row["release"], row["start"]) for log in Path(run).glob("user*.jsonl")
            for row in map(json.loads, log.read_text().splitlines()) if row["event"] == "update"]


if __name__ == "__main__":
    if len(sys.argv) == 1:
        self_check()
    for run in sys.argv[1:]:
        print(run, violations(run_services(run)))
