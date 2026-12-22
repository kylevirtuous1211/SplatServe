"""G25 bug check, no GPU: bench/capacity.py serve() with --plan and a fake update of 10 ms for 6 users whose periods
are 0.5, 1, 2, 0.5, 1, 2 s over 8 s (a light load): each user is released every own period from its own phase,
serves ceil(8 / period) updates, and its ready line carries its own depth model and period; and summarise's
per-user expected count follows the plan. Prints PLAN_OK. Usage (in the StreamSplat image, no --gpus):
python probes/plan_check.py"""
import argparse, json, math, sys, tempfile, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))
import capacity, torch

for name in ("reset_peak_memory_stats", "max_memory_allocated", "memory_reserved"):
    setattr(torch.cuda, name, lambda *a, **k: 0)
PLAN = [{"depth_model": model, "period": period} for model, period in
        [("vits", 0.5), ("vitl", 1.0), ("vitb", 2.0), ("vits", 0.5), ("vitl", 1.0), ("vitb", 2.0)]]
DURATION = 8.0


def fake_server(args):
    def step(ranks):
        time.sleep(0.01 * len(ranks))
        return {"gaussians": 0, "service_depth": 0.0}, None
    step.skip = lambda rank, count: None
    return step, 0


out = Path(tempfile.mkdtemp())
(out / "plan.json").write_text(json.dumps(PLAN))
args = argparse.Namespace(n=len(PLAN), batch=1, warmup=1, period=1.0, duration=DURATION, max_updates=0, out=out,
                          barrier=out, plan=str(out / "plan.json"), depth_model="vitl")
capacity.setup_streamsplat_server = fake_server
(out / "go").write_text(repr(time.time() + 0.5))
capacity.serve(args)
for rank, entry in enumerate(PLAN):
    rows = [json.loads(line) for line in (out / f"user{rank}.jsonl").read_text().splitlines()]
    ready = next(row for row in rows if row["event"] == "ready")
    assert (ready["depth_model"], ready["period"]) == (entry["depth_model"], entry["period"]), (rank, ready)
    updates = [row for row in rows if row["event"] == "update"]
    assert len(updates) == math.ceil(DURATION / entry["period"]), (rank, len(updates))
    gaps = {round(b["release"] - a["release"], 6) for a, b in zip(updates, updates[1:])}
    assert gaps == {entry["period"]}, (rank, gaps)
    assert all(row["latency"] < 0.2 for row in updates), (rank, max(row["latency"] for row in updates))
    print(f"user {rank}: {entry['depth_model']}, period {entry['period']} s, {len(updates)} updates")
summary_args = argparse.Namespace(**{**vars(args), "k": 0, "mps": False, "slo": 1.0, "stream": "off"})
plan = capacity.user_plan(summary_args)
assert [args.max_updates or math.ceil(DURATION / period) for _, period in plan] == [16, 8, 4, 16, 8, 4]
print("PLAN_OK")
