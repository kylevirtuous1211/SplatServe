"""CPU check of experiments/isolation/g41.py's bug checks and metrics (G41) on synthetic runs with known answers:
F, S, D1 and D2 when both hold; D2 failing when cap25 is slow; D1 failing in one repeat only; exit 3 with no numbers
when the cap does not bind, a tenant is not an MPS client, or another process holds the GPU on nano4; a crashed
tenant's own PID not taken for another process; runs from two Slurm jobs, or an MPS daemon of ours before a run, a
failed check; a contaminated local run kept and marked; exit 1 for a missing run.

  python3 probes/g41_metrics_check.py [--dir DIR]   (default: a temporary directory)
"""
import argparse, json, subprocess, sys, tempfile
from pathlib import Path

G41 = Path(__file__).resolve().parents[1] / "experiments/isolation/g41.py"
sys.path.insert(0, str(G41.parent))
import g41  # noqa: E402

PINS = {"streamsplat_commit": "s", "streamvggt_commit": "v", "sif_sha256": {"ss": "a", "vggt": "b"},
        "image_id": {"ss": "c", "vggt": "d"}}
GO, SECONDS = 1000.0, 30.0
PIDS, SERVER, FOREIGN = {"ss": 101, "vggt": 202}, 999, 555
PASSING = {"solo-ss": {"ss": 30}, "solo-ss-mps": {"ss": 30}, "solo-vggt": {"vggt": 50}, "solo-vggt-cap25": {"vggt": 100},
           "solo-vggt-cap50": {"vggt": 70}, "ts": {"ss": 60, "vggt": 100}, "mps": {"ss": 60, "vggt": 95},
           "cap25": {"ss": 36, "vggt": 200}, "cap50": {"ss": 45, "vggt": 120}}


def write_run(run, arm, service_ms, where="nano4", client=True, foreign=False, crash=None, job="1", mps_before=()):
    tenants = g41.ARMS[arm]
    mps = any(share is not None for share in tenants.values())
    run.mkdir(parents=True)
    for name, share in tenants.items():
        seconds, t = service_ms[name] / 1000, GO
        lines = [{"t": GO - 5, "event": "ready", "pid": PIDS[name], "sm_share": None if share is None else str(share),
                  "mps_pipe": "/tmp/mps-1" if mps else None}]
        while t < (GO + 10 if name == crash else GO + SECONDS):
            lines.append({"t": t + seconds, "event": "update", "start": t, "end": t + seconds})
            t += seconds
        lines.append({"t": t + 0.01, "event": "error", "pid": PIDS[name], "oom": False, "msg": "RuntimeError()"} if name == crash
                     else {"t": t + 0.01, "event": "summary", "peak_reserved": 2 ** 30})
        (run / f"tenant-{name}.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
    apps = [f"{PIDS[name]}, python, 4000" for name in tenants] + ([f"{SERVER}, nvidia-cuda-mps-server, 30"] if mps else [])
    apps += [f"{FOREIGN}, python, 9000"] if foreign else []
    (run / "smi.jsonl").write_text("".join(json.dumps({"t": GO + k, "apps": apps, "gpu": "90, 20000, 1980, 300.5"}) + "\n"
                                           for k in range(-10, int(SECONDS) + 1)))
    rows = "".join(f"|    0   N/A  N/A          {PIDS[name]}    {'M+C' if mps else 'C'}   python      4000MiB |\n"
                   for name in tenants)
    (run / "smi_table.jsonl").write_text(json.dumps({"t": GO + 10, "table": rows}) + "\n")
    if mps:
        (run / "mps").mkdir()
        (run / "mps/control.log").write_text(
            "[t Control 7] Starting control daemon using socket /tmp/mps-1/control\n[t Control 8] Starting new server "
            f"{SERVER} for user 1\n" + "".join(f"[t Control 7] NEW CLIENT {PIDS[name]} from user 1: Server already exists\n"
                                                for name in tenants if client))
    image = "sif_sha256" if where == "nano4" else "image_id"
    meta = {"arm": arm, "seconds": SECONDS, "mps": mps, "where": where, "node": "n1", "go": GO, "slurm_job": job,
            "mps_before": list(mps_before), "gpu": {"uuid": "GPU-1", "name": "H200", "driver": "1", "sm_clock_max_mhz": "1980",
                                                    "sm_app_clock_mhz": "1980"},
            "tenants": {name: {"share": share, "exit": 1 if name == crash else 0} for name, share in tenants.items()},
            "commit": "abc", "dirty": False, "streamsplat_commit": "s", "streamvggt_commit": "v", "assets_verified": True,
            **{f"{image}_{name}": PINS[image][name] for name in tenants}}
    (run / "meta.json").write_text(json.dumps(meta))


def tree(root, repeats, where="nano4", options=None):
    """repeats: {repeat dir: {arm: service ms}}; options: {(repeat, arm): write_run keywords}."""
    for repeat, arms in repeats.items():
        for arm, service in arms.items():
            write_run(root / repeat / arm, arm, service, where, **(options or {}).get((repeat, arm), {}))
    return root


def metrics(root, which="main"):
    done = subprocess.run([sys.executable, str(G41), "metrics", "--out", str(root), "--set", which, "--pins",
                           json.dumps(PINS)], capture_output=True, text=True)
    path = root / {"main": "metrics.json", "local": "local/metrics.json", "smoke": "smoke/metrics.json"}[which]
    return done.returncode, json.loads(path.read_text()) if path.exists() else None, done.stdout + done.stderr


def near(a, b, tolerance=1e-6):
    return abs(a - b) <= tolerance


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir")
    base = Path(parser.parse_args().dir or tempfile.mkdtemp(prefix="g41-synth-"))
    assert g41.nearest_rank(range(1, 101), 0.95) == 95 and g41.nearest_rank(range(1, 101), 0.5) == 50
    assert g41.nearest_rank([3, 1, 2], 0.5) == 2 and g41.nearest_rank([], 0.5) is None

    code, result, log = metrics(tree(base / "pass", {"r1": PASSING, "r2": PASSING}))
    assert code == 0 and result["bug_checks_pass"], log
    for repeat in ("r1", "r2"):
        values = result["repeats"][repeat]
        assert near(values["F"]["ts"], 2.0) and near(values["F"]["mps"], 2.0) and near(values["F"]["cap25"], 1.2), values["F"]
        assert near(values["F"]["cap50"], 1.5) and near(values["S"]["ts"], 1.0, 0.01), values
        assert near(values["cap_ratio"]["cap25"], 0.5, 0.01) and values["D1"] and values["D2"], values
    assert result["D1"] and result["D2"] and result["decision"] == "capacity run", result["decision"]
    assert result["runs"]["r1"]["ts"]["ss"]["svc_p95_ms"] > 59.9 and result["runs"]["r1"]["ts"]["gpu_mem_mib_max"] == 20000

    slow_cap = {**PASSING, "cap25": {"ss": 55, "vggt": 200}}
    code, result, log = metrics(tree(base / "d2-fails", {"r1": PASSING, "r2": slow_cap}))
    assert code == 0 and result["repeats"]["r1"]["D2"] and not result["repeats"]["r2"]["D2"], log
    assert near(result["repeats"]["r2"]["F"]["cap25"], 55 / 30) and not result["D2"] and result["D1"], result
    assert result["decision"].endswith("(D2 fails)"), result["decision"]

    mild = {**PASSING, "ts": {"ss": 33, "vggt": 100}, "mps": {"ss": 33, "vggt": 95}}
    code, result, log = metrics(tree(base / "d1-fails", {"r1": PASSING, "r2": mild}))
    assert code == 0 and result["repeats"]["r1"]["D1"] and not result["repeats"]["r2"]["D1"] and not result["D1"], log
    assert result["decision"].endswith("(D1 fails)"), result["decision"]

    loose_cap = {**PASSING, "solo-vggt-cap25": {"vggt": 52}}
    code, result, log = metrics(tree(base / "cap-loose", {"r1": PASSING, "r2": loose_cap}))
    assert code == 3 and not result["bug_checks_pass"] and "runs" not in result and "cap does not bind" in log, log

    code, result, log = metrics(tree(base / "no-client", {"r1": PASSING, "r2": PASSING}, options={("r1", "cap25"): {"client": False}}))
    assert code == 3 and "not a client in the MPS control log" in log, log
    run = base / "no-client/r1/cap25"
    assert subprocess.run([sys.executable, str(G41), "check", "--run", str(run)], capture_output=True).returncode == 3

    shared = tree(base / "foreign", {"r1": PASSING, "r2": PASSING}, options={("r2", "ts"): {"foreign": True}})
    assert subprocess.run([sys.executable, str(G41), "check", "--run", str(shared / "r2/ts")], capture_output=True).returncode == 4
    code, result, log = metrics(shared)
    assert code == 3 and "GPU not exclusive" in log, log

    local = tree(base / "local", {"local/r1": PASSING, "local/r2": PASSING}, where="local",
                 options={("local/r1", "mps"): {"foreign": True}})
    (local / "local/r1/mps/contaminated_twice").touch()
    code, result, log = metrics(local, "local")
    assert code == 0 and result["marked_contaminated"] == ["local/r1/mps"] and result["D1"], log

    code, result, log = metrics(tree(base / "crash", {"r1": PASSING, "r2": PASSING}, options={("r2", "cap25"): {"crash": "ss"}}))
    assert code == 3 and "r2/cap25: ss: exit 1" in log and "not exclusive" not in log, log

    code, result, log = metrics(tree(base / "two-jobs", {"r1": PASSING, "r2": PASSING}, options={("r2", "ts"): {"job": "2"}}))
    assert code == 3 and "Slurm job" in log, log

    code, result, log = metrics(tree(base / "mps-before", {"r1": PASSING, "r2": PASSING}, options={("r1", "ts"): {"mps_before": [77]}}))
    assert code == 3 and "r1/ts: an MPS daemon or server of ours ran before the run" in log, log

    hole = tree(base / "hole", {"r1": PASSING, "r2": {arm: PASSING[arm] for arm in PASSING if arm != "cap50"}})
    code, result, log = metrics(hole)
    assert code == 1 and "r2/cap50" in log, log
    print(f"g41 metrics check OK ({base})")


if __name__ == "__main__":
    main()
