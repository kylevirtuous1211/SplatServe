#!/usr/bin/env python
"""G32's bug check for --policy wfq (bench/capacity.py Stride), on the CPU.

  python probes/stride_check.py              fixed cases, then a simulated batch-1 server
  python probes/stride_check.py <run-dir>... each real run's served count per user against its weighted share

Simulated cases:
  1. 12 users always backlogged, weights 1, 2, 4 (4 each): over 2,800 services every user's count is within one
     service of its weighted share.
  2. Equal weights reduce to taking turns: with all users backlogged, no user is served twice in a row while
     another waits.
  3. A user idle for a while gets no credit: once it releases again it is served within one round, and in the
     next 100 services it gets no more than its weighted share plus one.
  4. Rank breaks no tie: G32's tiers (18 users at 1 Hz on a batch-1 server of 15.7 updates/s, 6 at weight 4) give
     each weight class the same served count and mean wait (within 2% and 5%) whether the weight-4 users are ranks 0-5 or 12-17.
     Then, reported and not checked, the weight-4 users' worst p95 latency (release to end of service) in the same
     tiers, at ranks 0-5 and 12-17, with ties by release and with the rule before 03599ca (ties by rank).
  7. Of users with equal passes the one with the older release goes first; a lower pass goes before an older release.
  5. --weights takes only numbers in [0.1, 100]: inf, nan, 0, 200 and a non-number are refused.
  6. bench/live_server.py's /user?weight=w counts only when allowed (--allow-weight), is clamped to [0.1, 100], and
     is refused unless finite.
"""
import contextlib, io, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))
import capacity
from capacity import Stride


def simulate(weights, steps, idle=None):
    """Every user always has a released update, except idle = (rank, from, to) which has none in [from, to)."""
    stride, order = Stride(weights), []
    for step in range(steps):
        released = [rank for rank in range(len(weights)) if not (idle and rank == idle[0] and idle[1] <= step < idle[2])]
        rank = stride.order(released, lambda rank: 0.0)[0]  # every update released at once
        stride.served(rank)
        order.append(rank)
    return order


def check_simulated():
    weights = [1.0] * 4 + [2.0] * 4 + [4.0] * 4
    order = simulate(weights, 2800)
    for rank, weight in enumerate(weights):
        share = 2800 * weight / sum(weights)
        assert abs(order.count(rank) - share) <= 1, (rank, order.count(rank), share)
    order = simulate([1.0] * 5, 500)
    assert all(a != b for a, b in zip(order, order[1:])), "equal weights served a user twice in a row"
    order = simulate(weights, 1500, idle=(11, 200, 1000))
    after = order[1000:]
    assert 11 in after[:len(weights)], "the returning user waited more than a round"
    share = 100 * weights[11] / sum(weights)
    assert after[:100].count(11) <= share + 1, ("burst after idling", after[:100].count(11), share)
    print("stride simulated cases OK")


SERVICE = 1 / 15.7  # G22's server back to back, G32's


def tiers(weights, tie=None, period=1.0, duration=60.0):
    """capacity.serve's batch-1 loop with a fixed service time: each user's waits from release to the start of its
    service. tie(rank) breaks pass ties: the release by default, as capacity.serve; lambda rank: rank gives the
    (pass, rank) order of the rule before 03599ca exactly."""
    n = len(weights)
    origin = [rank / n * period for rank in range(n)]
    done, now, stride, waits = [0] * n, 0.0, Stride(weights), [[] for _ in weights]

    def release(rank):
        return origin[rank] + done[rank] * period

    while True:
        active = [rank for rank in range(n) if max(release(rank), now) - origin[rank] < duration]
        if not active:
            return waits
        released = [rank for rank in active if release(rank) <= now]
        if not released:
            now = min(release(rank) for rank in active)
            continue
        rank = stride.order(released, tie or release)[0]
        waits[rank].append(now - release(rank))
        stride.served(rank)
        done[rank] += 1
        now += SERVICE


PREMIUM_LOW, PREMIUM_HIGH = [4.0] * 6 + [1.0] * 12, [1.0] * 12 + [4.0] * 6  # weight 4 at ranks 0-5, at 12-17


def by_weight(weights, waits):
    """Per weight: (served, mean wait)."""
    pooled = {weight: [wait for rank, own in enumerate(waits) if weights[rank] == weight for wait in own] for weight in weights}
    return {weight: (len(wait), sum(wait) / len(wait)) for weight, wait in pooled.items()}


def check_ties():
    low, high = by_weight(PREMIUM_LOW, tiers(PREMIUM_LOW)), by_weight(PREMIUM_HIGH, tiers(PREMIUM_HIGH))
    for weight in (4.0, 1.0):
        assert abs(low[weight][0] - high[weight][0]) <= 0.02 * low[weight][0], ("served", weight, low, high)
        assert abs(low[weight][1] - high[weight][1]) <= 0.05 * high[weight][1], ("mean wait", weight, low, high)
    print(f"ties by release, not rank: weight 4 waits {low[4.0][1]:.3f} s as ranks 0-5, {high[4.0][1]:.3f} s as 12-17")
    for rule, tie in (("release", None), ("rank (before 03599ca)", lambda rank: rank)):
        for ranks, weights in (("0-5", PREMIUM_LOW), ("12-17", PREMIUM_HIGH)):
            waits = tiers(weights, tie)
            worst = max(capacity.percentile(own, .95) for rank, own in enumerate(waits) if weights[rank] == 4.0) + SERVICE
            print(f"tiers, ties by {rule}: weight 4 at ranks {ranks}, worst p95 latency {worst:.3f} s")


def check_tie_order():
    stride, released = Stride([1.0] * 3), {0: 3.0, 1: 1.0, 2: 2.0}.get
    assert stride.order([0, 1, 2], released) == [1, 2, 0], "equal passes: the older release did not go first"
    stride.served(1)
    assert stride.order([0, 1, 2], released) == [2, 0, 1], "an older release went before a lower pass"
    print("equal passes go by the older release; a lower pass goes first")


def check_weights_flag():
    for bad in ("inf", "nan", "0", "200", "x"):
        sys.argv = ["capacity.py", "sweep", "--model", "streamsplat", "--batch", "1", "--n", "2", "--policy", "wfq",
                    "--weights", f"1,{bad}"]
        error = io.StringIO()
        with contextlib.redirect_stderr(error), contextlib.suppress(SystemExit):
            capacity.main()
        assert "--weights needs" in error.getvalue(), (bad, error.getvalue())
    assert all(capacity.weight_ok(weight) for weight in ("0.1", "1", "4", "100"))
    print("--weights refuses inf, nan, 0, 200 and x")


def check_live_weight():
    import live_server
    assert live_server.weight_of({"weight": ["inf"]}, False) == 1.0 and live_server.weight_of({}, True) == 1.0
    for text, want in (("4", 4.0), ("0", 0.1), ("-3", 0.1), ("1e9", 100.0)):
        assert live_server.weight_of({"weight": [text]}, True) == want, (text, want)
    for bad in ("inf", "-inf", "nan", "x"):
        with contextlib.suppress(ValueError):
            live_server.weight_of({"weight": [bad]}, True)
            raise AssertionError(f"live weight {bad} accepted")
    print("live /user?weight: ignored unless allowed, clamped to [0.1, 100], inf, nan and x refused")


def check_run(run):
    """Served counts against the weighted max-min fair shares of the run's own total: returns the worst ratio."""
    users = json.loads((run / "summary.json").read_text())["users"]
    weights, demand, served = {}, {}, {}
    for user in users:
        ready = json.loads(next(line for line in (run / f"user{user['rank']}.jsonl").read_text().splitlines() if '"ready"' in line))
        weights[user["rank"]], demand[user["rank"]], served[user["rank"]] = ready["weight"], user["expected"], user["updates"]
    shares, left, open_ = {}, sum(served.values()), set(served)
    while open_:  # weighted water-filling: users asking less than their weighted part get what they ask
        per_weight = left / sum(weights[rank] for rank in open_)
        capped = {rank for rank in open_ if demand[rank] <= per_weight * weights[rank]}
        if not capped:
            shares.update({rank: per_weight * weights[rank] for rank in open_})
            break
        for rank in capped:
            shares[rank] = demand[rank]
            left -= demand[rank]
        open_ -= capped
    return min(served[rank] / shares[rank] for rank in served), max(served[rank] / shares[rank] for rank in served)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        for path in sys.argv[1:]:
            low, high = check_run(Path(path))
            print(f"{path} served / weighted share {low:.3f} {high:.3f}")
    else:
        check_simulated()
        check_tie_order()
        check_ties()
        check_weights_flag()
        check_live_weight()
        print("STRIDE_OK")
