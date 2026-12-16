#!/usr/bin/env python
"""Numbers from one run of the live server with simulated users (bench/live_lib.sh; G45b, G46): the server's events as
the users' dashboard saw them (<run>/control.jsonl), the users' records (<run>/users.json) and the runner's 1 s
samples (<run>/samples.txt: time | GPU compute PIDs | power W | GPU utilisation % | GPU memory MiB | /proc/stat).
nvidia-smi's utilisation read 0% through most S2Tok runs while the power rose (and 100% under a saturating matrix
multiply), so the GPU's busy share is loop_busy instead: the server's update times over the run's span, the share of
time its one GPU loop was updating someone.
  python bench/live_metrics.py contamination <run> [<expected PIDs file>]
                                                     writes <run>/contamination.txt, exit 2 if another process used
                                                     the GPU (beyond the one server, or beyond the listed PIDs) or the
                                                     CPUs were more than 25% busy over the run (G34)
  python bench/live_metrics.py numbers <run>         the run's numbers as JSON, with each user's updates
A user meets the SLO (G34) when it got a result for every keyframe it uploaded except the first (it only starts the
user's memory, no result) and the last (in flight when the user leaves), and the p95 of its e2e (JPEG arrival to
`shown`) is at most 1 s. A run passes when every admitted user meets it.
"""
import json, math, sys
from pathlib import Path

SLO = 1.0


def pct(values, q):
    """Nearest rank, as bench/capacity.py and G34."""
    values = sorted(values)
    return values[max(0, math.ceil(q * len(values)) - 1)] if values else None


def samples(run):
    return [line.split(" | ") for line in Path(run, "samples.txt").read_text().splitlines() if line.count(" | ") == 5]


def column(rows, i):
    out = []
    for row in rows:
        try:
            out.append(float(row[i]))
        except ValueError:
            pass
    return out


def cpu_busy(rows):
    stats = [[int(x) for x in row[5].split()[1:]] for row in rows]
    if len(stats) < 2:
        return 0.0
    d = [b - a for a, b in zip(stats[0], stats[-1])]
    return 100 * (1 - (d[3] + d[4]) / max(1, sum(d)))


def contamination(run, expected=None):
    rows = samples(run)
    pids = {pid for row in rows for pid in row[1].split()}
    busy = cpu_busy(rows)
    foreign = sorted(pids - set(Path(expected).read_text().split())) if expected else None
    Path(run, "contamination.txt").write_text(f"gpu_pids {len(pids)} cpu_busy {busy:.1f}"
                                              + (f" foreign {foreign}" if expected else "") + "\n")
    return (bool(foreign) if expected else len(pids) > 1) or busy > 25


def numbers(run, series=False):
    run = Path(run)
    users = json.loads((run / "users.json").read_text())
    events = [json.loads(line) for line in (run / "control.jsonl").read_text().splitlines()]
    meta = json.loads((run / "meta.json").read_text())
    shown, updates, drops = {}, {}, {}
    for event in events:
        if event["event"] == "shown":
            shown.setdefault(event["rank"], []).append(event["e2e"])
        elif event["event"] == "update":
            updates.setdefault(event["rank"], []).append(event)
        elif event["event"] == "drop":
            drops[event["stage"]] = drops.get(event["stage"], 0) + 1
    per_user = []
    for record in users.values():
        if record["rejected"] or not record["admitted"]:
            continue
        rank = record["admitted"]["rank"]
        e2e = shown.get(rank, [])
        expected, got = max(0, record["captures"] - 2), len(record["results"])
        per_user.append({"rank": rank, "captures": record["captures"], "expected": expected, "got": got,
                         "e2e_p50": pct(e2e, .5), "e2e_p95": pct(e2e, .95),
                         "meets": got >= expected and bool(e2e) and pct(e2e, .95) <= SLO})
    every = [event for events_of in updates.values() for event in events_of]
    times = [event["t"] for event in every]
    span = max(times) - min(times) if len(times) > 1 else None
    service, sent = [event["service"] for event in every], [event["bytes"] for event in every]
    rows = samples(run)
    power, util, memory = column(rows, 2), column(rows, 3), column(rows, 4)
    out = {"users_offered": meta["users"], "margin": meta["margin"], "admitted": len(per_user),
           "rejected": sum(bool(record["rejected"]) for record in users.values()),
           "pass": bool(per_user) and all(user["meets"] for user in per_user),
           "missing_slo": sum(not user["meets"] for user in per_user),
           "short": sum(user["got"] < user["expected"] for user in per_user),
           "e2e_p95_worst": max((u["e2e_p95"] for u in per_user if u["e2e_p95"] is not None), default=None),
           "e2e_p50_median": pct([u["e2e_p50"] for u in per_user if u["e2e_p50"] is not None], .5),
           "service_p50": pct(service, .5), "service_p95": pct(service, .95),
           "updates_per_s": len(every) / span if span else None,
           "loop_busy": sum(service) / span if span else None,
           "bytes_p50": pct(sent, .5), "bytes_max": max(sent, default=None),
           "egress_mbit_s": sum(sent) * 8 / 1e6 / span if span else None,
           "gpu_util_mean": sum(util) / len(util) if util else None,
           "gpu_mem_mib_max": max(memory, default=None),
           "power_w_mean": sum(power) / len(power) if power else None,
           "drops": drops, "cpu_busy": cpu_busy(rows), "gpu": meta["gpu"], "users": per_user}
    if series:
        out["series"] = {str(rank): [[e["keyframe"], e["service"], e["state_bytes"], e["bytes"]]
                                     for e in sorted(events_of, key=lambda e: e["keyframe"])]
                         for rank, events_of in updates.items()}
    return out


if __name__ == "__main__":
    command, run, *rest = sys.argv[1:]
    if command == "contamination":
        sys.exit(2 if contamination(run, *rest) else 0)
    print(json.dumps(numbers(run, series=True), indent=1))
