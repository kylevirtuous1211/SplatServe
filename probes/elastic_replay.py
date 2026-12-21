"""G35, no GPU: bench/capacity.py serve_elastic replayed on a virtual clock with a fixed 44 ms update, as G29's
predictions were; ViT-S's cells at 40.2 ms (G23) with probes/elastic_check.py's qualities, 48 users with floors
20.7 / 18.1 / 16.7 dB in turn. G27's light scenario (a join every 3 s, 30 s stays, 171 s) with `floor` and `elastic`,
and G27's saturated one (every 2 s, 50 s, 144 s) with G29's four arms, joins aligned or with U(0, 2 s) jitter, seed 0.
Prints per arm the admitted users, updates, reconfigurations, drops at a leave and at a change, and the worst
per-user p95 latency (nearest rank). Usage (in the StreamSplat image, no --gpus): python probes/elastic_replay.py"""
import argparse, json, math, sys, tempfile, types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))
import capacity, torch

for name in ("reset_peak_memory_stats", "max_memory_allocated", "memory_reserved"):
    setattr(torch.cuda, name, lambda *a, **k: 0)
SERVICE, N, T0 = 0.044, 48, 1.78e9
CELLS = [{"model": "vits", "gap": gap, "period": gap / 24, "service": 0.0402, "cost": 0.0402 / (gap / 24), "quality": q}
         for gap, q in ((5, 24.2), (8, 21.9), (12, 20.77), (24, 18.15), (48, 16.75))]
FLOORS = [(20.7, 18.1, 16.7)[rank % 3] for rank in range(N)]
clock = [0.0]
capacity.time = types.SimpleNamespace(time=lambda: clock[0], sleep=lambda s: clock.__setitem__(0, clock[0] + max(0.0, s) + 1e-4))


def fake_server(args):
    def step(ranks):
        clock[0] += SERVICE * len(ranks)
        return {"gaussians": 0, "service_depth": 0.0}, None
    return step, 0


capacity.setup_streamsplat_server = fake_server


def run(every, life, duration, upgrade, phase, jitter):
    out = Path(tempfile.mkdtemp())
    (out / "cells.json").write_text(json.dumps(CELLS))
    (out / "floors.json").write_text(json.dumps(FLOORS))
    (out / "go").write_text(repr(T0))
    clock[0] = T0 - 1.0 - N * SERVICE  # the first keyframes end before go
    capacity.serve_elastic(argparse.Namespace(
        n=N, batch=1, warmup=0, period=1.0, duration=duration, max_updates=0, out=out, barrier=out,
        elastic=str(out / "cells.json"), floors=str(out / "floors.json"), join_every=every, upgrade=upgrade,
        depth_model="vits", lifetime=life, phase=phase, join_jitter=jitter, join_seed=0))
    return [[json.loads(line) for line in (out / f"user{rank}.jsonl").read_text().splitlines()] for rank in range(N)]


for name, every, life, duration, jitter, arms in (
        ("light", 3.0, 30.0, 171.0, 0.0, ("floor", "elastic")),
        ("aligned", 2.0, 50.0, 144.0, 0.0, ("floor", "floor-phase", "elastic", "elastic-phase")),
        ("jitter", 2.0, 50.0, 144.0, 2.0, ("floor", "floor-phase", "elastic", "elastic-phase"))):
    for arm in arms:
        users = run(every, life, duration, arm.startswith("elastic"), arm.endswith("phase"), jitter)
        latencies = [sorted(row["latency"] for row in rows if row["event"] == "update") for rows in users]
        print(f"{name} {arm}: admitted {sum(any(row['event'] == 'admitted' for row in rows) for rows in users)}, "
              f"updates {sum(map(len, latencies))}, "
              f"reconfigurations {sum(max(sum(row['event'] == 'config' for row in rows) - 1, 0) for rows in users)}, "
              f"dropped at a leave {sum(bool(row.get('at_leave')) for rows in users for row in rows)}, "
              f"at a change {sum(bool(row.get('at_change')) for rows in users for row in rows)}, "
              f"worst p95 {max(values[math.ceil(0.95 * len(values)) - 1] for values in latencies if values):.3f} s")
