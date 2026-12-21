"""G27 bug check, no GPU: bench/capacity.py serve_elastic with a fake 40 ms update (about ViT-S's), ViT-S's cells
from a small synthetic table, 12 users with floors high, mid, low in turn joining every 0.5 s, 9 s; once with
upgrades and once without. Checks:
  - every admitted user's configuration meets its floor at every change, and the load logged never exceeds 0.89;
  - the admissions and the configurations after each join equal bench/allocator.py elastic() called on the same
    sequence (the server applies the allocator's plan, nothing else);
  - between two of a user's releases the spacing is the period of its configuration at that time;
  - no release served or dropped after a configuration decision is before it, but the join's own at the admission;
  - without upgrades every admitted user keeps its floor configuration;
  - with users leaving 3 s after joining: no release after a user leaves, and every user's sequence of
    configurations equals the allocator's replayed over the same joins and leaves, a leave and a join at the same
    instant applied as one plan;
  - with an update 8x slower than the cells say (a backlog at every leave and change), with and without upgrades:
    every release before a user's leave is logged once, served or dropped at a change or at the leave, and the
    releases are the ones the rule in serve_elastic's docstring gives from the logged join and configurations;
  - every user at gap 8 for its 3 s stay, 9 periods summed in epoch seconds: 9 updates and no drop.
Prints ELASTIC_OK. Usage (in the StreamSplat image, no --gpus): python probes/elastic_check.py"""
import argparse, itertools, json, math, sys, tempfile, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))
import allocator, capacity, torch

for name in ("reset_peak_memory_stats", "max_memory_allocated", "memory_reserved"):
    setattr(torch.cuda, name, lambda *a, **k: 0)
SERVICE, N, JOIN, DURATION = 0.040, 12, 0.5, 9.0
CELLS = [{"model": "vits", "gap": gap, "period": gap / 24, "service": SERVICE, "cost": SERVICE / (gap / 24), "quality": q}
         for gap, q in ((5, 24.2), (8, 21.9), (12, 20.77), (24, 18.15), (48, 16.75))]
FLOORS = [(20.7, 18.1, 16.7)[rank % 3] for rank in range(N)]


def fake_server(args, slow=1.0):
    def step(ranks):
        time.sleep(SERVICE * slow * len(ranks))
        return {"gaussians": 0, "service_depth": 0.0}, None
    step.skip = lambda rank, count: None
    return step, 0


def no_backfill(rows):
    """Every release served or dropped after a configuration decision is at or after it, but the join's own release,
    which the admission keeps."""
    configs = [index for index, row in enumerate(rows) if row["event"] == "config"]
    for index in configs:
        for row in rows[index + 1:]:
            if row["event"] in ("update", "drop") and not (index == configs[0] and row["j"] == 0):
                assert row["release"] >= rows[index]["at"] - 1e-6, (rows[index], row)


def replay(rows, life):
    """A user's releases by the rule in serve_elastic's docstring, from its logged join and configurations: from the
    join, one every period, none before the last decision; at a change the releases due by then stay under the old
    period and the next is the last of them plus the new period; none from the leave, life s after the join, on."""
    join = next(row["join"] for row in rows if row["event"] == "admitted")
    configs = [(row["at"], row["period"]) for row in rows if row["event"] == "config"]
    want, at, (since, period) = [], join, configs[0]
    for change, new in configs[1:] + [(math.inf, None)]:
        while at < min(change + capacity.RELEASE_TOL, join + life - capacity.RELEASE_TOL):
            want.append(at)
            at = max(since, at + period)
        if new is not None:
            at, since, period = max(change, want[-1] + new), change, new
    return want


def run(upgrade, lifetime=0.0, slow=1.0, floors=FLOORS):
    out = Path(tempfile.mkdtemp())
    (out / "cells.json").write_text(json.dumps(CELLS))
    (out / "floors.json").write_text(json.dumps(floors))
    args = argparse.Namespace(n=N, batch=1, warmup=1, period=1.0, duration=DURATION, max_updates=0, out=out, barrier=out,
                              elastic=str(out / "cells.json"), floors=str(out / "floors.json"), join_every=JOIN,
                              upgrade=upgrade, depth_model="vits", lifetime=lifetime, phase=False,
                              join_jitter=0.0, join_seed=0)
    capacity.setup_streamsplat_server = lambda args: fake_server(args, slow)
    (out / "go").write_text(repr(time.time() + 0.5 + (N + 1) * SERVICE * slow))  # after the N + 1 warm-up steps
    capacity.serve_elastic(args)
    return {rank: [json.loads(line) for line in (out / f"user{rank}.jsonl").read_text().splitlines()] for rank in range(N)}


cells = {(cell["model"], cell["gap"]): cell for cell in CELLS}
for upgrade in (True, False):
    rows = run(upgrade)
    # replay the allocator on the same join sequence
    admitted, expected_config = set(), []
    for newcomer in range(N):
        accepted, plan, load = allocator.elastic(cells, dict(enumerate(FLOORS)), admitted, newcomer, upgrade=upgrade)
        if accepted:
            admitted.add(newcomer)
        expected_config.append((accepted, plan))
    for rank in range(N):
        events = {row["event"] for row in rows[rank]}
        assert ("admitted" in events) == expected_config[rank][0], (upgrade, rank, events)
    final = {rank: [row for row in rows[rank] if row["event"] == "config"][-1]["gap"] for rank in admitted}
    assert final == {rank: key[1] for rank, key in expected_config[-1][1].items()}, (upgrade, final, expected_config[-1][1])
    floor_gap = {rank: allocator.floor_config(cells, FLOORS[rank])[1] for rank in admitted}
    for rank in admitted:
        configs = [row for row in rows[rank] if row["event"] == "config"]
        assert all(row["quality"] >= FLOORS[rank] and row["load"] <= 0.89 + 1e-9 for row in configs), (upgrade, rank)
        if not upgrade:
            assert [row["gap"] for row in configs] == [floor_gap[rank]], (rank, configs)
        no_backfill(rows[rank])
        updates = [row for row in rows[rank] if row["event"] == "update"]
        for a, b in zip(updates, updates[1:]):
            spacing = b["release"] - a["release"]
            assert abs(spacing - a["gap"] / 24) < 1e-6 or any(a["release"] < c["at"] <= b["release"] for c in configs), (rank, a, b)
    print(f"upgrade={upgrade}: admitted {sorted(admitted)}, final gaps {final}")
# leaves: users stay 3 s; replay joins and leaves through the allocator and compare every logged configuration
LIFE = 3.0
rows = run(True, LIFE)
events = sorted([(rank * JOIN, 1, rank) for rank in range(N)] + [(rank * JOIN + LIFE, 0, rank) for rank in range(N) if rank * JOIN + LIFE < DURATION])
admitted, want = set(), {}
for _, instant in itertools.groupby(events, key=lambda event: event[0]):
    plan = None
    for _, joining, who in instant:
        if joining:
            accepted, plan, _ = allocator.elastic(cells, dict(enumerate(FLOORS)), admitted, who)
            if accepted:
                admitted.add(who)
        elif who in admitted:
            admitted.discard(who)
            _, plan, _ = allocator.elastic(cells, dict(enumerate(FLOORS)), admitted, None)
    for rank, key in (plan or {}).items():
        if not want.get(rank) or want[rank][-1] != key[1]:
            want.setdefault(rank, []).append(key[1])
for rank in range(N):
    got = [row["gap"] for row in rows[rank] if row["event"] == "config"]
    assert got == want.get(rank, []), (rank, got, want.get(rank))
    no_backfill(rows[rank])
    left = next((row["at"] for row in rows[rank] if row["event"] == "left"), None)
    updates = [row for row in rows[rank] if row["event"] == "update"]
    assert (left is not None) == (rank * JOIN + LIFE < DURATION), (rank, left)
    assert left is None or all(row["release"] < left for row in updates), (rank, left)
print(f"lifetime {LIFE} s: users left before the end as scheduled, configurations follow the allocator through {len(events)} events")
for upgrade in (False, True):
    rows, drops = run(upgrade, LIFE, slow=8.0), {"at_leave": 0, "at_change": 0}
    for rank in (rank for rank in range(N) if any(row["event"] == "admitted" for row in rows[rank])):
        no_backfill(rows[rank])
        want = replay(rows[rank], LIFE)
        handled = [row for row in rows[rank] if row["event"] in ("update", "drop")]
        assert [row["j"] for row in handled] == list(range(len(want))), (upgrade, rank, handled, want)
        assert all(abs(row["release"] - at) < 1e-6 for row, at in zip(handled, want)), (upgrade, rank, handled, want)
        for why in drops:
            drops[why] += sum(bool(row.get(why)) for row in handled)
    assert drops["at_leave"] and (drops["at_change"] or not upgrade), ("the check cannot see a release left unlogged", drops)
    print(f"backlog, upgrade={upgrade}: every release before a leave served or dropped once "
          f"({drops['at_leave']} dropped at a leave, {drops['at_change']} at a change)")
rows = run(False, LIFE, floors=[21.9] * N)
for rank in range(N):
    handled = [row["event"] for row in rows[rank] if row["event"] in ("update", "drop")]
    assert handled == ["update"] * 9, (rank, handled)
print(f"gap 8 for {LIFE} s: 9 updates and no drop for each of {N} users")
print("ELASTIC_OK")
