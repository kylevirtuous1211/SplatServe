"""G44 bug check, no GPU: bench/capacity.py serve() with a fake update of fixed length (1 / 15.7 s, G16's
back-to-back rate) for N users at 1 Hz, through the injected fault and each recovery. Checks:
  primary : it raises the injected fault at the first update of --fault-rank released --fault-at s or more after go,
            after exactly one fault line in every user's log, and has served every earlier keyframe of every user.
  cold    : a restart started OUTAGE s after the fault takes over from the logs: every keyframe of every user is
            handled exactly once across the two processes (served or dropped); every drop is an outage drop,
            released before the takeover and after every keyframe served before the fault; the first update after
            the takeover serves the newest keyframe released by then; every user is forgotten (primes again) once.
  standby : the same, with the standby set up from the start on its own thread; before the takeover file it writes
            nothing to the users' logs, and the primary's lines survive whole.
  exit    : a standby told takeover {"at": null} returns without opening any user's log.
  summary : summarise() on the cold and standby runs gives each user's gap, recovery and outage drops as the logs
            give them, counts no process as another GPU user, and fills the phases its recovery has.
Prints FAILOVER_OK. Usage (in the StreamSplat image, no --gpus, or any Python with torch): python probes/failover_check.py"""
import json, math, sys, tempfile, threading, time, types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))
import capacity, torch

SERVICE, N, DURATION, FAULT_AT, FAULT_RANK, OUTAGE = 1 / 15.7, 4, 12.0, 3.0, 1, 1.5
LAST = math.ceil(DURATION) - 1  # each user's last keyframe at a 1 s period
for name in ("reset_peak_memory_stats", "max_memory_allocated", "memory_reserved"):
    setattr(torch.cuda, name, lambda *a, **k: 0)
forgotten = {}  # role -> the ranks its step forgot, in order


def setup(args):
    def step(ranks):
        time.sleep(SERVICE * len(ranks))
        return {"gaussians": 0, "service_depth": 0.0}, None

    step.skip = lambda rank, count: None
    step.forget = forgotten.setdefault(args.role, []).append
    return step, 0


capacity.setup_streamsplat_server = setup


def server_args(out, role, recovery):
    return capacity.build_parser().parse_args([
        "server", "--model", "streamsplat", "--batch", "1", "--n", str(N), "--period", "1", "--duration", str(DURATION),
        "--warmup", "1", "--out", str(out), "--barrier", str(out), "--fault-at", str(FAULT_AT),
        "--fault-rank", str(FAULT_RANK), "--recovery", recovery, "--role", role])


def logs(out):
    return {rank: [json.loads(line) for line in (out / f"user{rank}.jsonl").read_text().splitlines()] for rank in range(N)}


def run_primary(out, recovery):
    try:
        capacity.serve(server_args(out, "primary", recovery))
    except RuntimeError as error:
        assert "G44 injected fault" in str(error), error
        return time.time()
    raise AssertionError("the primary served its whole schedule without the fault")


def check_primary(out):
    t_go = float((out / "go").read_text())
    rows = logs(out)
    faults = [[row for row in user if row["event"] == "fault"] for user in rows.values()]
    assert all(len(user) == 1 for user in faults), faults
    at = faults[0][0]["at"]
    assert all(user[0]["at"] == at for user in faults), "the fault lines disagree on its time"
    fault_j = faults[0][0]["fault_j"]
    origin = t_go + FAULT_RANK / N  # the fault rank's first release, at a 1 s period
    assert origin + fault_j >= t_go + FAULT_AT > origin + fault_j - 1, ("not the first keyframe after --fault-at", fault_j)
    for rank, user in rows.items():
        updates = [row for row in user if row["event"] == "update"]
        assert all(row["end"] <= at for row in updates), (rank, "an update after the fault")
        assert [row["j"] for row in updates] == list(range(len(updates))), (rank, "the primary skipped a keyframe")
    return at


def check_takeover(out, at, role):
    rows = logs(out)
    for rank, user in rows.items():
        resumes = [row for row in user if row["event"] == "resume"]
        assert len(resumes) == 1 and resumes[0]["role"] == role, (rank, resumes)
        resume = resumes[0]
        updates = [row for row in user if row["event"] == "update"]
        drops = [row for row in user if row["event"] == "drop"]
        jobs = sorted([row["j"] for row in updates] + [row["j"] for row in drops])
        assert jobs == list(range(LAST + 1)), (rank, "a keyframe not handled exactly once", jobs)
        before = [row for row in updates if row["end"] <= at]
        after = [row for row in updates if row["end"] > at]
        assert all(row["start"] >= resume["resume_at"] for row in after), (rank, "served between the fault and the takeover")
        assert all(row.get("outage") for row in drops), (rank, "a drop that is not an outage drop")
        assert all(row["release"] < resume["resume_at"] for row in drops), (rank, "an outage drop released after the takeover")
        assert all(row["j"] > max((b["j"] for b in before), default=-1) for row in drops), (rank, "dropped a served keyframe")
        first = min(after, key=lambda row: row["start"])
        assert first["j"] == resume["next_j"], (rank, first["j"], resume["next_j"])
        assert first["release"] <= resume["resume_at"] < first["release"] + 1, (rank, "not the newest keyframe at the takeover")
    assert sorted(forgotten[role]) == list(range(N)), (role, forgotten[role])


def check_summary(out, recovery):
    t_go = float((out / "go").read_text())
    (out / "smi.jsonl").write_text(json.dumps({"t": time.time(), "apps": [], "gpu": "50, 1000, 100.0"}) + "\n")
    summary = capacity.summarise(out, server_args(out, "primary", recovery), [types.SimpleNamespace(returncode=0, pid=0)], t_go)
    rows = logs(out)
    for entry in summary["users"]:
        user = rows[entry["rank"]]
        at = next(row["at"] for row in user if row["event"] == "fault")
        ends = sorted(row["end"] for row in user if row["event"] == "update")
        last_before, first_after = max(end for end in ends if end <= at), min(end for end in ends if end > at)
        assert abs(entry["gap"] - (first_after - last_before)) < 1e-9, (entry["rank"], entry["gap"])
        assert abs(entry["recovery"] - (first_after - at)) < 1e-9, (entry["rank"], entry["recovery"])
        assert entry["outage_drops"] == sum(row["event"] == "drop" for row in user), entry
        assert entry["rc"] == 0 and entry["meets_slo"] and entry["post_updates"] > 0, entry
    assert not summary["foreign_procs"], summary["foreign_procs"]
    phases = summary["fault"]["phases"]
    wanted = {"cold": {"detect", "start", "setup", "warmup", "handover", "first_update", "last_first_update"},
              "standby": {"detect", "signal", "handover", "first_update", "last_first_update"}}[recovery]
    assert set(phases) == wanted and all(value >= 0 for value in phases.values()), phases
    worst = max(entry["recovery"] for entry in summary["users"])
    print(f"{recovery}: recovery worst {worst:.2f} s, outage drops {sum(e['outage_drops'] for e in summary['users'])}, "
          f"phases {json.dumps({key: round(value, 3) for key, value in phases.items()})}")


def cold():
    out = Path(tempfile.mkdtemp())
    (out / "go").write_text(repr(time.time() + 1.0))
    died = run_primary(out, "cold")
    at = check_primary(out)
    time.sleep(OUTAGE)
    (out / "fault.json").write_text(json.dumps({"detect": died, "primary_rc": 1, "launch": time.time()}))
    capacity.serve(server_args(out, "restart", "cold"))
    check_takeover(out, at, "restart")
    check_summary(out, "cold")


def standby():
    out = Path(tempfile.mkdtemp())
    (out / "go").write_text(repr(time.time() + 1.0))
    thread = threading.Thread(target=capacity.serve, args=(server_args(out, "standby", "standby"),))
    thread.start()
    died = run_primary(out, "standby")
    assert (out / "ready.standby").read_text().strip().isdigit(), "the standby did not write its PID"
    written = {rank: (out / f"user{rank}.jsonl").read_text() for rank in range(N)}
    time.sleep(OUTAGE)
    assert written == {rank: (out / f"user{rank}.jsonl").read_text() for rank in range(N)}, "the standby wrote early"
    at = check_primary(out)
    takeover = time.time()
    (out / "fault.json").write_text(json.dumps({"detect": died, "primary_rc": 1, "takeover": takeover}))
    (out / "takeover.tmp").write_text(json.dumps({"at": takeover}))
    (out / "takeover.tmp").replace(out / "takeover")
    thread.join(DURATION + 10)
    assert not thread.is_alive(), "the standby never finished"
    assert all((out / f"user{rank}.jsonl").read_text().startswith(text) for rank, text in written.items()), \
        "the standby overwrote the primary's lines"
    check_takeover(out, at, "standby")
    check_summary(out, "standby")


def standby_exit():
    out = Path(tempfile.mkdtemp())
    (out / "go").write_text(repr(time.time() + 1.0))
    thread = threading.Thread(target=capacity.serve, args=(server_args(out, "standby", "standby"),))
    thread.start()
    while not (out / "ready.standby").exists():
        time.sleep(0.01)
    (out / "takeover.tmp").write_text(json.dumps({"at": None}))
    (out / "takeover.tmp").replace(out / "takeover")
    thread.join(10)
    assert not thread.is_alive(), "the standby did not exit on takeover null"
    assert not any((out / f"user{rank}.jsonl").exists() for rank in range(N)), "the standby opened a user's log"
    print("exit: the standby exits without writing")


cold()
forgotten.clear()
standby()
standby_exit()
print("FAILOVER_OK")
