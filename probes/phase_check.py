"""G29 bug check, no GPU: bench/capacity.py serve_elastic with a fake 40 ms update, the cells and floors of
probes/elastic_check.py, 12 users joining every 0.5 s, 9 s, users leaving 4 s after joining; with and without
--phase, with and without --join-jitter. Checks:
  - --phase changes no decision: admissions and every user's sequence of configurations equal the run without it
    (the allocator replayed over the same joins and leaves);
  - with --phase every release is on the frame grid (go + m / 24 s), a newcomer's first release is within one period
    of its join, and between two releases with no configuration change in between the spacing is the period;
  - with --phase the most releases on one frame is below the run without it on the same joins;
  - --join-jitter: every logged join equals go + r * 0.5 + U(0, J) drawn with --join-seed.
Prints PHASE_OK. Usage (in the StreamSplat image, no --gpus): python probes/phase_check.py"""
import argparse, json, random, sys, tempfile, time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))
import allocator, capacity, torch

for name in ("reset_peak_memory_stats", "max_memory_allocated", "memory_reserved"):
    setattr(torch.cuda, name, lambda *a, **k: 0)
SERVICE, N, JOIN, DURATION, LIFE = 0.040, 12, 0.5, 9.0, 4.0
CELLS = [{"model": "vits", "gap": gap, "period": gap / 24, "service": SERVICE, "cost": SERVICE / (gap / 24), "quality": q}
         for gap, q in ((5, 24.2), (8, 21.9), (12, 20.77), (24, 18.15), (48, 16.75))]
FLOORS = [(20.7, 18.1, 16.7)[rank % 3] for rank in range(N)]


def fake_server(args):
    def step(ranks):
        time.sleep(SERVICE * len(ranks))
        return {"gaussians": 0, "service_depth": 0.0}, None
    step.skip = lambda rank, count: None
    return step, 0


def run(phase, jitter=0.0, seed=0):
    out = Path(tempfile.mkdtemp())
    (out / "cells.json").write_text(json.dumps(CELLS))
    (out / "floors.json").write_text(json.dumps(FLOORS))
    args = argparse.Namespace(n=N, batch=1, warmup=1, period=1.0, duration=DURATION, max_updates=0, out=out, barrier=out,
                              elastic=str(out / "cells.json"), floors=str(out / "floors.json"), join_every=JOIN,
                              upgrade=True, depth_model="vits", lifetime=LIFE, phase=phase, join_jitter=jitter,
                              join_seed=seed)
    capacity.setup_streamsplat_server = fake_server
    t0 = time.time() + 0.5
    (out / "go").write_text(repr(t0))
    capacity.serve_elastic(args)
    return t0, {rank: [json.loads(line) for line in (out / f"user{rank}.jsonl").read_text().splitlines()] for rank in range(N)}


def decisions(rows):
    return {rank: ([row["event"] for row in rows[rank] if row["event"] in ("admitted", "rejected")],
                   [row["gap"] for row in rows[rank] if row["event"] == "config"]) for rank in rows}


def per_frame(t0, rows):
    return Counter(round((row["release"] - t0) * 24) for user in rows.values() for row in user if row["event"] == "update")


for jitter in (0.0, 0.4):
    t_plain, plain = run(False, jitter, seed=7)
    t_phase, phased = run(True, jitter, seed=7)
    assert decisions(plain) == decisions(phased), (jitter, decisions(plain), decisions(phased))
    draw = random.Random(7)
    for rank in range(N):
        want = rank * JOIN + draw.uniform(0, jitter)
        for t0, rows in ((t_plain, plain), (t_phase, phased)):
            join = next(row["join"] for row in rows[rank] if row["event"] in ("admitted", "rejected"))
            assert abs(join - t0 - want) < 1e-4, (rank, join - t0, want)
        configs = [row for row in phased[rank] if row["event"] == "config"]
        updates = [row for row in phased[rank] if row["event"] == "update"]
        for row in updates:
            assert abs((row["release"] - t_phase) * 24 - round((row["release"] - t_phase) * 24)) < 1e-3, (rank, row)
        if updates:
            join = next(row["join"] for row in phased[rank] if row["event"] == "admitted")
            assert join - 1e-6 <= updates[0]["release"] < join + configs[0]["period"] + 1 / 24, (rank, join, updates[0])
        for a, b in zip(updates, updates[1:]):
            changed = any(a["release"] < c["at"] <= b["release"] for c in configs)
            assert changed or abs(b["release"] - a["release"] - a["gap"] / 24) < 1e-4, (rank, a, b)
    most_plain, most_phase = max(per_frame(t_plain, plain).values()), max(per_frame(t_phase, phased).values())
    assert most_phase < most_plain, (jitter, most_plain, most_phase)
    print(f"join jitter {jitter} s: same decisions; most releases on one frame {most_plain} without --phase, {most_phase} with")
print("PHASE_OK")
