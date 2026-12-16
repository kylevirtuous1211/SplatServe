"""G39: what SplatVisor's mechanisms cost (LOG.md G39; runner run_G39_visor-costs.sh).

  python experiments/visor/g39.py a1|a2|b|c --out DIR [...]   one part against running servers (StreamSplat image,
                                                              which has websockets); writes DIR/part.json
  python experiments/visor/g39.py check --out DIR             contamination: foreign GPU processes, CPU busy > 25%
  python experiments/visor/g39.py metrics --out ROOT          every part's numbers and the predictions, from the raw
                                                              outputs; stdlib only
Parts (users are probes/live_client.py's headless browsers):
  a1  8 users; one session suspended then resumed 5 s later, 10 times
  a2  an idle server hibernated and woken 10 times; then 20 single-user joins, alternately to an awake and a
      hibernated server
  b   two servers with 8 users each; 60 s without migration, then one more user moved between them 20 times at
      random points of its period
  c   --arm C0|C1|C2: 2 cycles of 60 s with 4 users and 60 s without (the runner starts the batch job for C1, C2);
      G40 adds C2P and C2E, both preempted like C2 (run_G40_preempt-polling.sh; metrics in g40.py)
"""
import argparse, asyncio, json, math, random, statistics, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PERIOD = 1.0
# G39's settings; G47 (S2Tok) sets them from the command line: fewer users, a scene walked to its end and back
# (live_client --frames 0 --bounce), and the actions held back until the users' scene memories are full.
FRAMES, BOUNCE, USERS_A1, USERS_B, SETTLE_A1, SETTLE_B = 48, False, 8, 8, 12, 15


# ---------------------------------------------------------------------------------------------------------------
# Driving the servers
# ---------------------------------------------------------------------------------------------------------------
class Control:
    """One /control socket: every JSON event (with its local receive time) and SplatVisor commands."""

    def __init__(self, url):
        self.url, self.events, self.waiting, self.next_id = url, [], {}, 1

    async def start(self):
        import websockets
        self.socket = await websockets.connect(self.url + "/control", max_size=None)
        self.task = asyncio.ensure_future(self.reader())
        return self

    async def reader(self):
        async for message in self.socket:
            if isinstance(message, bytes):
                continue
            event = json.loads(message)
            event["recv"] = time.time()
            self.events.append(event)
            if event.get("event") == "reply" and event.get("id") in self.waiting:
                self.waiting.pop(event["id"]).set_result(event)

    async def cmd(self, **message):
        ident, self.next_id = self.next_id, self.next_id + 1
        future = asyncio.get_running_loop().create_future()
        self.waiting[ident] = future
        sent = time.time()
        await self.socket.send(json.dumps({**message, "id": ident}))
        reply = await asyncio.wait_for(future, 60)
        return {**reply, "sent": sent}

    async def close(self):
        await self.socket.close()
        self.task.cancel()


def users(url, first, count, duration, results, frames, stagger=0.25):
    """live_client users first..first+count-1 (user i connects at i * stagger)."""
    import live_client
    args = argparse.Namespace(url=url, duration=duration, stagger=stagger, close_code=1001, offset=7, bounce=BOUNCE)
    return [live_client.user(index, args, frames, results) for index in range(first, first + count)]


def frames_of(video):
    import live_client
    return live_client.frames_of(video, FRAMES)


def protocol_problems(results):
    problems = []
    for index, record in results.items():
        if record["rejected"] or record["errors"]:
            problems.append(f"user {index}: rejected {record['rejected']}, errors {record['errors']}")
        keyframes = [r["keyframe"] for r in record["results"]]
        if keyframes != sorted(set(keyframes)):
            problems.append(f"user {index}: results out of order or repeated")
    return problems


def save(out, part, **data):
    Path(out).mkdir(parents=True, exist_ok=True)
    Path(out, "part.json").write_text(json.dumps({"part": part, **data}))
    problems = protocol_problems(data.get("results", {}))
    for extra in data.get("cycles", []):
        problems += protocol_problems(extra["results"])
    if problems:
        print("PROBLEMS:", *problems, sep="\n  ")
        raise SystemExit(3)
    print(f"{part}: done")


async def part_a1(a):
    control = await Control(a.url).start()
    results, frames = {}, frames_of(a.video)
    clients = asyncio.gather(*users(a.url, 0, USERS_A1, SETTLE_A1 + 83, results, frames))
    await asyncio.sleep(SETTLE_A1)
    rows = []
    for i in range(10):
        rank = i % USERS_A1
        before = await control.cmd(cmd="list")
        suspend = await control.cmd(cmd="suspend", rank=rank)
        after = await control.cmd(cmd="list")
        await asyncio.sleep(5)
        resume = await control.cmd(cmd="resume", rank=rank)
        rows.append({"rank": rank, "suspend_sent": suspend["sent"], "suspend_reply": suspend["recv"],
                     "suspend_ok": suspend["ok"], "allocated_before": before["gpu_allocated"],
                     "allocated_after": after["gpu_allocated"], "resume_sent": resume["sent"],
                     "resume_reply": resume["recv"], "resume_ok": resume["ok"]})
        await asyncio.sleep(1.5)
    await clients
    await control.close()
    save(a.out, "a1", rows=rows, results=results, events=control.events)


async def part_a2(a):
    control = await Control(a.url).start()
    frames, toggles, joins = frames_of(a.video), [], []
    await asyncio.sleep(2)
    for _ in range(10):
        hibernate = await control.cmd(cmd="hibernate")
        await asyncio.sleep(3)
        wake = await control.cmd(cmd="wake")
        toggles.append({"hibernate": hibernate, "wake": wake})
        await asyncio.sleep(3)
    for i in range(20):
        mode = ("awake", "hibernated")[i % 2]
        if mode == "hibernated":
            await control.cmd(cmd="hibernate")
            await asyncio.sleep(2)
        results = {}
        await asyncio.gather(*users(a.url, 0, 1, 6, results, frames))
        joins.append({"mode": mode, "record": results[0]})
        await asyncio.sleep(3)
    await control.close()
    save(a.out, "a2", toggles=toggles, joins=joins, results={i: j["record"] for i, j in enumerate(joins)},
         events=control.events)


async def part_b(a):
    servers = (a.url, a.peer)
    controls = [await Control(url).start() for url in servers]
    results, frames = {}, frames_of(a.video)
    mover = 2 * USERS_B
    clients = (users(servers[0], 0, USERS_B, SETTLE_B + 170, results, frames)
               + users(servers[1], USERS_B, USERS_B, SETTLE_B + 170, results, frames)
               + users(servers[0], mover, 1, SETTLE_B + 170, results, frames))
    clients = asyncio.gather(*clients)
    await asyncio.sleep(SETTLE_B)
    baseline = [time.time(), None]
    await asyncio.sleep(60)
    baseline[1] = time.time()
    rng, rows = random.Random(39), []
    for _ in range(20):
        await asyncio.sleep(rng.uniform(2.5, 4.5))  # a random point of the period
        record = results[mover]
        here = record["migrations"][-1]["to"].rstrip("/") if record.get("migrations") else servers[0]
        side = servers.index(here)
        reply = await controls[side].cmd(cmd="migrate", rank=record["admitted"]["rank"], to=servers[1 - side])
        rows.append({"from": here, "sent": reply["sent"], "ok": reply["ok"], "error": reply.get("error"),
                     "times": reply.get("times"), "bytes": reply.get("bytes")})
        await asyncio.sleep(1.0)  # the browser is admitted at the destination before the next pick
    await clients
    for control in controls:
        await control.close()
    save(a.out, "b", rows=rows, baseline=baseline, results=results, mover=mover,
         events={url: c.events for url, c in zip(servers, controls)})


async def part_c(a):
    control = await Control(a.url).start()
    frames, cycles = frames_of(a.video), []
    deadline = time.time() + 180
    while time.time() < deadline:  # settle: C2 hibernated with the batch job running, C1 batch job running
        state = await control.cmd(cmd="list")
        progress = Path(a.progress) if a.progress else None
        lines = len(progress.read_text().splitlines()) if progress and progress.exists() else 0
        if a.arm == "C0" or (a.arm == "C1" and lines >= 10) or \
                (a.arm.startswith("C2") and state["hibernated"] and (state.get("batch") or {}).get("state") == "running"):
            break
        await asyncio.sleep(1)
    else:
        raise SystemExit(f"{a.arm}: did not settle")
    await asyncio.sleep(10)
    queries = [(await control.cmd(cmd="list")).get("batch_queries")]  # G40: cuda-checkpoint runs on the batch job
    for _ in range(2):
        results, joined = {}, time.time()
        await asyncio.gather(*users(a.url, 0, 4, 60, results, frames))
        left = time.time()
        await asyncio.sleep(60)
        cycles.append({"joined": joined, "left": left, "absent_end": time.time(), "results": results})
        queries.append((await control.cmd(cmd="list")).get("batch_queries"))
    await control.close()
    save(a.out, "c", arm=a.arm, cycles=cycles, events=control.events, batch_queries=queries)


# ---------------------------------------------------------------------------------------------------------------
# Contamination and metrics (stdlib only)
# ---------------------------------------------------------------------------------------------------------------
def read_smi(path):
    """[(t, {pid: MiB})] from the runner's nvidia-smi log ("t pid, mib;pid, mib;...")."""
    rows = []
    for line in Path(path).read_text().splitlines():
        t, _, rest = line.partition(" ")
        apps = {}
        for item in filter(None, rest.split(";")):
            pid, mib = (x.strip() for x in item.split(","))
            apps[int(pid)] = float(mib)
        rows.append((float(t), apps))
    return rows


def check(out):
    out = Path(out)
    expected = {int(p) for p in (out / "pids.txt").read_text().split()}
    foreign = sorted({pid for _, apps in read_smi(out / "smi.txt") for pid in apps if pid not in expected})
    busy = [float(x) for x in (out / "cpu.txt").read_text().split()]
    cpu = statistics.mean(busy) if busy else 0.0
    bad = bool(foreign) or cpu > 0.25
    (out / "contamination.txt").write_text(f"expected GPU pids {sorted(expected)}; foreign {foreign}; "
                                           f"CPU busy mean {cpu:.3f}; {'CONTAMINATED' if bad else 'clean'}\n")
    print((out / "contamination.txt").read_text().strip())
    raise SystemExit(2 if bad else 0)


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else float("nan")


def smi_mean(rows, pids, start, end):
    values = [sum(apps.get(p, 0.0) for p in pids) for t, apps in rows if start <= t <= end]
    return statistics.mean(values) if values else float("nan")


def metrics_a1(run):
    part, rows = json.loads((run / "part.json").read_text()), []
    smi, pids = read_smi(run / "smi.txt"), [int(p) for p in (run / "pids.txt").read_text().split()]
    by_rank = {r["admitted"]["rank"]: r for r in part["results"].values() if r["admitted"]}
    for row in part["rows"]:
        after = [r["recv"] for r in by_rank[row["rank"]]["results"] if r["recv"] > row["resume_reply"]]
        rows.append({"reply_ms": (row["suspend_reply"] - row["suspend_sent"]) * 1000,
                     "allocated_drop_mib": (row["allocated_before"] - row["allocated_after"]) / 2**20,
                     "smi_drop_mib": smi_mean(smi, pids, row["suspend_sent"] - 2, row["suspend_sent"])
                     - smi_mean(smi, pids, row["suspend_reply"] + 1, row["resume_sent"] - 0.5),
                     "resume_reply_ms": (row["resume_reply"] - row["resume_sent"]) * 1000,
                     "resume_to_result_s": after[0] - row["resume_reply"] if after else float("nan")})
    return rows


def metrics_a2(run):
    part = json.loads((run / "part.json").read_text())
    smi, pids = read_smi(run / "smi.txt"), [int(p) for p in (run / "pids.txt").read_text().split()]
    toggles = []
    for t in part["toggles"]:
        h, w = t["hibernate"], t["wake"]
        toggles.append({"hibernate_ms": h.get("ms"), "wake_ms": w.get("ms"), "ok": h["ok"] and w["ok"],
                        "smi_before_mib": smi_mean(smi, pids, h["sent"] - 2, h["sent"]),
                        "smi_hibernated_max_mib": max([sum(a.get(p, 0) for p in pids) for t_, a in smi
                                                       if h["recv"] + 0.5 <= t_ <= w["sent"] - 0.1] or [float("nan")])})
    joins = {"awake": [], "hibernated": []}
    for j in part["joins"]:
        r = j["record"]
        first = r["results"][0]["recv"] if r["results"] else float("nan")
        joins[j["mode"]].append({"admitted_s": r.get("t_admitted", math.nan) - r["t_connect"],
                                 "first_result_s": first - r["t_connect"]})
    return {"toggles": toggles, "joins": joins}


def metrics_b(run):
    part = json.loads((run / "part.json").read_text())
    key = str(part.get("mover", 16))
    mover = part["results"][key]
    rows = []
    for row, m in zip(part["rows"], mover.get("migrations", [])):
        t = row["times"] or {}
        rows.append({"ok": row["ok"], "total_ms": (t["copied"] - t["start"]) * 1000 if t else float("nan"),
                     "quiet_ms": (t["quiet"] - t["start"]) * 1000 if t else float("nan"),
                     "lost_keyframes": (m["first_keyframe"] - m["last_keyframe"] - 1) if "first_keyframe" in m else None,
                     "gap_s": m.get("first_recv", math.nan) - m["last_recv"], "bytes": row["bytes"]})
    others = [r for i, rec in part["results"].items() if i != key for r in rec["results"]]
    first_sent, last_sent = part["rows"][0]["sent"], part["rows"][-1]["sent"]
    e2e = lambda a, b: [r["recv"] - r["release"] for r in others if a <= r["recv"] <= b]
    base, during = e2e(*part["baseline"]), e2e(first_sent - 5, last_sent + 5)
    sent = [row["sent"] for row in part["rows"]]
    spacing = [b - a for a, b in zip(sent, sent[1:])]  # the drawn 2.5-4.5 s, plus the reply, plus 1 s
    return {"rows": rows, "spacing_s": [min(spacing), statistics.mean(spacing), max(spacing)],
            "others_p95_baseline_ms": pct(base, .95) * 1000, "others_p95_migrating_ms": pct(during, .95) * 1000,
            "others_p50_baseline_ms": pct(base, .5) * 1000, "others_p50_migrating_ms": pct(during, .5) * 1000,
            "others_results": [len(base), len(during)]}


def batch_rate(progress, start, end):
    """Batch updates per second over [start, end], from its once-a-second progress lines."""
    lines = [json.loads(l) for l in progress.read_text().splitlines()] if progress.exists() else []
    inside = [l for l in lines if start <= l["t"] <= end]
    before = [l for l in lines if l["t"] < start]
    if not inside:
        return 0.0, 0
    base = before[-1] if before else inside[0]
    return (inside[-1]["updates"] - base["updates"]) / (end - start), len(inside)


def server_timings(run):
    """ms of each cuda-checkpoint step the server logged: batch preempted / restored, hibernated, woke."""
    out = {"batch_preempted_ms": [], "batch_restored_ms": [], "hibernated_ms": [], "woke_ms": []}
    for log in run.glob("server_*.log"):
        for line in log.read_text().splitlines():
            if not line.rstrip().endswith(" ms") and " ms, " not in line:
                continue
            words = line.split()
            ms = next((float(w) for w, nxt in zip(words, words[1:] + [""]) if nxt.startswith("ms")
                       and w.replace(".", "", 1).isdigit()), None)
            if ms is None:
                continue
            for key, marker in (("batch_preempted_ms", " preempted ("), ("batch_restored_ms", " restored ("),
                                ("hibernated_ms", " hibernated ("), ("woke_ms", " woke (")):
                if marker in line:
                    out[key].append(ms)
    return out


def metrics_c(run):
    part = json.loads((run / "part.json").read_text())
    smi, pids = read_smi(run / "smi.txt"), [int(p) for p in (run / "pids.txt").read_text().split()]
    progress, out = run / "batch_progress.jsonl", {"arm": part["arm"], "cycles": []}
    for cycle in part["cycles"]:
        records = list(cycle["results"].values())
        admitted = min(r.get("t_admitted", math.inf) for r in records)
        ranks = {r["admitted"]["rank"] for r in records if r["admitted"]}
        e2e = [e["e2e"] for e in part["events"] if e.get("event") == "shown" and e["rank"] in ranks
               and e["keyframe"] > 1 and cycle["joined"] <= e["recv"] <= cycle["left"] + 2]
        first = [r["results"][0]["recv"] - r["t_connect"] for r in records if r["results"]]
        restored = [e["recv"] for e in part["events"] if e.get("event") == "batch" and e.get("state") == "running"
                    and cycle["left"] <= e["recv"] <= cycle["absent_end"]]
        runnable_from = restored[0] if part["arm"].startswith("C2") and restored else cycle["left"]
        present_rate, present_lines = batch_rate(progress, admitted, cycle["left"])
        out["cycles"].append({
            "e2e_p50_ms": pct(e2e, .5) * 1000, "e2e_p95_ms": pct(e2e, .95) * 1000, "e2e_n": len(e2e),
            "e2e_over_80ms": sum(1 for x in e2e if x > 0.080) / len(e2e) if e2e else float("nan"),
            "first_result_s": first, "results": sum(len(r["results"]) for r in records),
            "batch_present_rate": present_rate, "batch_present_lines": present_lines,
            "batch_absent_rate": batch_rate(progress, runnable_from + 1, cycle["absent_end"])[0],
            "batch_cycle_updates": batch_rate(progress, cycle["joined"], cycle["absent_end"])[0]
            * (cycle["absent_end"] - cycle["joined"]),
            "gpu_peak_mib": max([sum(a.get(p, 0) for p in pids) for t, a in smi
                                 if cycle["joined"] <= t <= cycle["absent_end"]] or [0])})
        by_keyframe = {}
        for e in part["events"]:
            if e.get("event") == "shown" and e["rank"] in ranks and cycle["joined"] <= e["recv"] <= cycle["left"] + 2:
                by_keyframe.setdefault(e["keyframe"], []).append(e["e2e"])
        out["cycles"][-1]["e2e_by_keyframe"] = by_keyframe
    out["server"] = server_timings(run)
    return out


def merge_lists(dicts):
    out = {}
    for d in dicts:
        for k, v in d.items():
            out.setdefault(k, []).extend(v)
    return out


def metrics(root):
    root = Path(root)
    done = lambda d: (d / "part.json").exists() and "clean" in (d / "contamination.txt").read_text() \
        if (d / "contamination.txt").exists() else False
    m = {}
    a1 = [r for d in sorted(root.glob("a1*")) if done(d) for r in metrics_a1(d)]
    a2 = [metrics_a2(d) for d in sorted(root.glob("a2*")) if done(d)]
    b = [metrics_b(d) for d in sorted(root.glob("b*")) if done(d)]
    c = [metrics_c(d) for d in sorted(root.glob("c*")) if done(d)]
    if a1:
        m["A1"] = {"suspend_reply_ms_max": max(r["reply_ms"] for r in a1),
                   "allocated_drop_mib": [round(r["allocated_drop_mib"], 2) for r in a1],
                   "smi_drop_mib": [round(r["smi_drop_mib"], 1) for r in a1],
                   "resume_to_result_s_max": max(r["resume_to_result_s"] for r in a1)}
        m["P1"] = (m["A1"]["suspend_reply_ms_max"] <= 100 and all(abs(x - 24.3) <= 1 for x in m["A1"]["allocated_drop_mib"])
                   and m["A1"]["resume_to_result_s_max"] <= PERIOD + 0.2)
    if a2:
        t = [x for r in a2 for x in r["toggles"]]
        aw = [x for r in a2 for x in r["joins"]["awake"]]
        hi = [x for r in a2 for x in r["joins"]["hibernated"]]
        m["A2"] = {"hibernate_ms": [round(x["hibernate_ms"]) for x in t], "wake_ms": [round(x["wake_ms"]) for x in t],
                   "smi_before_mib": statistics.median(x["smi_before_mib"] for x in t),
                   "smi_hibernated_max_mib": max(x["smi_hibernated_max_mib"] for x in t),
                   "first_result_s_awake_median": statistics.median(x["first_result_s"] for x in aw),
                   "first_result_s_hibernated_median": statistics.median(x["first_result_s"] for x in hi),
                   "admitted_s_awake_median": statistics.median(x["admitted_s"] for x in aw),
                   "admitted_s_hibernated_median": statistics.median(x["admitted_s"] for x in hi)}
        late = m["A2"]["first_result_s_hibernated_median"] - m["A2"]["first_result_s_awake_median"]
        m["A2"]["first_result_later_s"] = late
        m["P2"] = (all(800 <= x <= 2000 for x in m["A2"]["hibernate_ms"]) and all(500 <= x <= 1500 for x in m["A2"]["wake_ms"])
                   and m["A2"]["smi_hibernated_max_mib"] == 0 and 0.5 <= late <= 1.5)
    if b:
        rows = [r for x in b for r in x["rows"]]
        good = sum(1 for r in rows if r["ok"] and r["lost_keyframes"] == 0 and r["gap_s"] <= PERIOD + 0.3)
        m["B"] = {"total_ms": [round(r["total_ms"]) for r in rows], "lost_keyframes": [r["lost_keyframes"] for r in rows],
                  "gap_s": [round(r["gap_s"], 3) for r in rows], "good": good,
                  "bytes": sorted({r["bytes"] for r in rows if r["bytes"]}),
                  **{k: v for k, v in b[0].items() if k != "rows"}}
        m["P3"] = (all(40 <= r["total_ms"] <= 200 for r in rows) and good >= 19
                   and abs(b[0]["others_p95_migrating_ms"] - b[0]["others_p95_baseline_ms"]) < 50)
    if c:
        arms = {}
        for run in c:
            arms.setdefault(run["arm"], []).extend(run["cycles"])
        spread = lambda xs: [min(xs), max(xs)]
        summary = {arm: {"e2e_p95_ms_median": statistics.median(x["e2e_p95_ms"] for x in cyc),
                         "e2e_p95_ms_range": spread([x["e2e_p95_ms"] for x in cyc]),
                         "e2e_p50_ms_range": spread([x["e2e_p50_ms"] for x in cyc]),
                         "e2e_over_80ms_range": spread([x["e2e_over_80ms"] for x in cyc]),
                         "batch_present_rate_range": spread([x["batch_present_rate"] for x in cyc]),
                         "batch_absent_rate_range": spread([x["batch_absent_rate"] for x in cyc]),
                         "batch_cycle_updates_range": spread([x["batch_cycle_updates"] for x in cyc]),
                         "first_results": len([f for x in cyc for f in x["first_result_s"]]),
                         "per_cycle": [{k: v for k, v in x.items() if k not in ("e2e_by_keyframe", "first_result_s")}
                                       for x in cyc],
                         "e2e_ms_median_by_keyframe": {k: statistics.median(v) * 1000 for k, v in sorted(
                             merge_lists(x["e2e_by_keyframe"] for x in cyc).items()) if k <= 10},
                         "server": {k: spread(v) if v else None for k, v in merge_lists(
                             run["server"] for run in c if run["arm"] == arm).items()},
                         "e2e_p50_ms_median": statistics.median(x["e2e_p50_ms"] for x in cyc),
                         "first_result_s_median": statistics.median(f for x in cyc for f in x["first_result_s"]),
                         "first_result_s_max": max(f for x in cyc for f in x["first_result_s"]),
                         "batch_present_rate": statistics.median(x["batch_present_rate"] for x in cyc),
                         "batch_present_lines_max": max(x["batch_present_lines"] for x in cyc),
                         "batch_absent_rate": statistics.median(x["batch_absent_rate"] for x in cyc),
                         "batch_cycle_updates": statistics.median(x["batch_cycle_updates"] for x in cyc),
                         "gpu_peak_mib": max(x["gpu_peak_mib"] for x in cyc), "cycles": len(cyc)}
                   for arm, cyc in arms.items()}
        m["C"] = summary
        if {"C0", "C1", "C2"} <= set(summary):
            c0, c1, c2 = summary["C0"], summary["C1"], summary["C2"]
            m["P4"] = {"C1_over_C0": c1["e2e_p95_ms_median"] / c0["e2e_p95_ms_median"],
                       "C2_over_C0": c2["e2e_p95_ms_median"] / c0["e2e_p95_ms_median"],
                       "C2_first_result_in_1_3s": all(1.0 <= f <= 3.0 for run in c if run["arm"] == "C2"
                                                      for x in run["cycles"] for f in x["first_result_s"]),
                       "C2_batch_over_standalone": c2["batch_absent_rate"] / c1["batch_absent_rate"]}
            p = m["P4"]
            m["P4"]["holds"] = (p["C1_over_C0"] >= 1.5 and abs(p["C2_over_C0"] - 1) <= 0.25
                                and p["C2_first_result_in_1_3s"] and p["C2_batch_over_standalone"] >= 0.9)
            m["P4"]["refuted_C1"] = p["C1_over_C0"] < 1.2
            m["bug_C2_batch_ran_with_users"] = c2["batch_present_lines_max"] > 0
    (root / "metrics.json").write_text(json.dumps(m, indent=1, default=str))
    print(json.dumps(m, indent=1, default=str))


def main():
    global FRAMES, BOUNCE, USERS_A1, USERS_B, SETTLE_A1, SETTLE_B
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("part", choices=["a1", "a2", "b", "c", "check", "metrics"])
    parser.add_argument("--out", required=True)
    parser.add_argument("--url", default="ws://127.0.0.1:8780")
    parser.add_argument("--peer", default="ws://127.0.0.1:8781")
    parser.add_argument("--arm", choices=["C0", "C1", "C2", "C2P", "C2E"])
    parser.add_argument("--progress", help="part c: the batch job's progress file")
    parser.add_argument("--video", default="third_party/data/kitti360/kitti360.mp4")
    parser.add_argument("--frames", type=int, default=FRAMES, help="frames taken from the clip, 0 for all")
    parser.add_argument("--bounce", action="store_true", help="walk back from the clip's last frame")
    parser.add_argument("--users-a1", type=int, default=USERS_A1)
    parser.add_argument("--users-b", type=int, default=USERS_B, help="users on each server in part b, besides the mover")
    parser.add_argument("--settle-a1", type=float, default=SETTLE_A1, help="seconds before part a1's first suspend")
    parser.add_argument("--settle-b", type=float, default=SETTLE_B, help="seconds before part b's baseline")
    a = parser.parse_args()
    FRAMES, BOUNCE, USERS_A1, USERS_B = a.frames, a.bounce, a.users_a1, a.users_b
    SETTLE_A1, SETTLE_B = a.settle_a1, a.settle_b
    if a.part == "check":
        check(a.out)
    elif a.part == "metrics":
        metrics(a.out)
    else:
        sys.path.insert(0, str(ROOT / "probes"))
        asyncio.run({"a1": part_a1, "a2": part_a2, "b": part_b, "c": part_c}[a.part](a))


if __name__ == "__main__":
    main()
