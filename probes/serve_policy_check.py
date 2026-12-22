"""G19 bug check, no GPU: bench/capacity.py serve() with a fake update of fixed length (1 / 15.7 s, G16's
back-to-back rate) for 20 users at 1 Hz, once per arm. Checks, per arm:
  fifo      : no admitted/rejected/drop lines; each user's updates are keyframes 0, 1, 2, ... in order.
  admission : the admitted users are the first k ranks, k = the largest with k / period <= margin x rate (13 here);
              the rest have a rejected line and no update; no drops.
  latest    : every keyframe of a user is either served or dropped, exactly once; an update serves the newest
              keyframe released when it was picked; the clip advances by one frame per keyframe, dropped or not.
  both      : admission's and latest's checks together.
Prints SERVE_POLICY_OK. Usage (in the StreamSplat image, no --gpus): python probes/serve_policy_check.py"""
import argparse, json, math, sys, tempfile, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))
import capacity, torch

SERVICE, N, DURATION, MARGIN = 1 / 15.7, 20, 12.0, 0.89
for name in ("reset_peak_memory_stats", "max_memory_allocated", "memory_reserved"):
    setattr(torch.cuda, name, lambda *a, **k: 0)


def fake_server(args):
    consumed = [0] * args.n
    clip_at = {}  # (rank, consumed before the update) per update, in order

    def step(ranks):
        time.sleep(SERVICE * len(ranks))
        for rank in ranks:
            clip_at.setdefault(rank, []).append(consumed[rank])
            consumed[rank] += 1
        return {"gaussians": 0, "service_depth": 0.0}, None

    def skip(rank, count):
        consumed[rank] += count

    step.skip, step.clip_at = skip, clip_at
    return step, 0


def run(admission, latest):
    out = Path(tempfile.mkdtemp())
    args = argparse.Namespace(n=N, batch=1, warmup=1, period=1.0, duration=DURATION, max_updates=0, out=out,
                              barrier=out, admission=admission, admission_margin=MARGIN, latest_wins=latest)
    holder = {}

    def setup(a):
        holder["step"], weight = fake_server(a)
        return holder["step"], weight

    capacity.setup_streamsplat_server = setup
    (out / "go").write_text(repr(time.time() + 0.5))
    capacity.serve(args)
    rows = {rank: [json.loads(line) for line in (out / f"user{rank}.jsonl").read_text().splitlines()] for rank in range(N)}
    return rows, holder["step"].clip_at


def check(arm, admission, latest):
    rows, clip_at = run(admission, latest)
    last = math.ceil(DURATION) - 1
    events = {rank: {e: [row for row in user if row["event"] == e] for e in ("update", "drop", "admitted", "rejected")}
              for rank, user in rows.items()}
    if not admission:
        assert not any(events[r]["admitted"] or events[r]["rejected"] for r in rows), arm
        served = list(rows)
    else:
        rate = events[0]["admitted"][0]["rate"]
        k = max(n for n in range(N + 1) if n <= MARGIN * rate)
        served = [r for r in rows if events[r]["admitted"]]
        assert served == list(range(k)), (arm, served, k, rate)
        for r in rows:
            if r >= k:
                assert events[r]["rejected"] and not events[r]["update"] and not events[r]["drop"], (arm, r)
    for r in served:
        updates, drops = events[r]["update"], events[r]["drop"]
        jobs = sorted([row["j"] for row in updates] + [row["j"] for row in drops])
        assert [row["j"] for row in updates] == sorted(row["j"] for row in updates), (arm, r, "out of order")
        if not latest:
            assert not drops and jobs == list(range(len(jobs))), (arm, r, jobs)
            continue
        assert jobs == list(range(last + 1)), (arm, r, jobs)  # each keyframe once, served or dropped
        for row in updates:  # the newest released keyframe when picked: the next one was not yet out at start
            assert row["release"] <= row["start"] + 1e-6, (arm, r, row)
            assert row["j"] == last or row["release"] + 1.0 > row["start"] - 0.01, (arm, r, row)
        offsets = {clip - row["j"] for clip, row in zip(clip_at[r][-len(updates):], updates)}
        assert len(offsets) == 1, (arm, r, "the clip did not advance one frame per keyframe", offsets)
    total = sum(len(events[r]["update"]) + len(events[r]["drop"]) for r in served)
    dropped = sum(len(events[r]["drop"]) for r in served)
    print(f"{arm}: admitted {len(served)}/{N}, keyframes handled {total}, dropped {dropped}")


for arm, admission, latest in (("fifo", False, False), ("admission", True, False), ("latest", False, True),
                               ("both", True, True)):
    check(arm, admission, latest)
print("SERVE_POLICY_OK")
