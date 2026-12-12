"""G41 (LOG.md; runner run_G41_cross-env-step0.sh, whose header holds the registration): one run, its bug checks, the
metrics, and the nano4 job manifest. Stdlib only: it runs on the host, this machine (Docker) or a nano4 compute node
(Apptainer).

  g41.py arm --arm A --run DIR --seconds S --launcher docker|apptainer ...   one run: our MPS control daemon outside
      the containers (MPS arms), one container per tenant (bench/tenant_loop.py), nvidia-smi every second, ready, go,
      stop, then meta.json
  g41.py check --run DIR                  the run's own bug checks into DIR/check.json; exit 0, 3 (a bug) or 4 (only
                                          a foreign GPU process, which the local fallback reruns once)
  g41.py metrics --out ROOT --set main|smoke|local --pins JSON   every number and verdict into the set's
                                          metrics.json; exit 3 on a failed bug check (then no numbers), 1 on a hole
  g41.py manifest --file F [--set KEY JSON] [--append KEY JSON]   edit the nano4 job manifest (JSON, which is YAML)
"""
import argparse, json, math, os, re, shutil, signal, socket, subprocess, sys, threading, time
from pathlib import Path

ARMS = {  # arm -> {tenant: CUDA_MPS_ACTIVE_THREAD_PERCENTAGE, None without MPS}
    "solo-ss": {"ss": None}, "solo-ss-mps": {"ss": 100}, "solo-vggt": {"vggt": None},
    "solo-vggt-cap25": {"vggt": 25}, "solo-vggt-cap50": {"vggt": 50}, "ts": {"ss": None, "vggt": None},
    "mps": {"ss": 100, "vggt": 100}, "cap25": {"ss": 100, "vggt": 25}, "cap50": {"ss": 100, "vggt": 50}}
MODELS = {"ss": "streamsplat", "vggt": "streamvggt"}
SETS = {"main": ["r1", "r2"], "smoke": ["smoke"], "local": ["local/r1", "local/r2"]}
EDGE, READY_S, LATE_S, TABLE_EVERY = 5.0, 900, 120, 5
TABLE_ROW = re.compile(r"^\|\s+\d+\s+\S+\s+\S+\s+(\d+)\s+(\S+)\s+\S.*\|\s*$", re.M)


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()] if Path(path).exists() else []


def nearest_rank(values, q):
    values = sorted(values)
    return values[max(0, math.ceil(round(q * 1000) * len(values) / 1000) - 1)] if values else None


def number(text):
    try:
        return float(text)
    except ValueError:
        return None


def apps(row):
    """(PID or None, process name, MiB or None) per compute app in one smi.jsonl sample."""
    for line in row["apps"]:
        fields = line.split(", ")
        yield (int(fields[0]) if fields[0].isdigit() else None, fields[1] if len(fields) > 1 else line,
               number(fields[-1]) if len(fields) > 2 else None, line)


def logged(run, pattern):
    path = run / "mps/control.log"
    return [int(pid) for pid in re.findall(pattern, path.read_text())] if path.exists() else []


def smi(gpu, *query):
    return subprocess.run(["nvidia-smi", "-i", gpu, *query, "--format=csv,noheader,nounits"], capture_output=True,
                          text=True).stdout.strip()


def sample(run, gpu, stop):
    with open(run / "smi.jsonl", "w") as out, open(run / "smi_table.jsonl", "w") as tables:
        tick = 0
        while not stop.is_set():
            began = time.time()
            out.write(json.dumps({"t": began, "apps": smi(gpu, "--query-compute-apps=pid,process_name,used_memory").splitlines(),
                                  "gpu": smi(gpu, "--query-gpu=utilization.gpu,memory.used,clocks.sm,power.draw")}) + "\n")
            out.flush()
            if tick % TABLE_EVERY == 0:
                table = subprocess.run(["nvidia-smi", "-i", gpu], capture_output=True, text=True).stdout
                tables.write(json.dumps({"t": began, "table": table}) + "\n")
                tables.flush()
            tick += 1
            stop.wait(max(0.0, 1.0 - (time.time() - began)))


def command(args, run, name, share):
    """The container command of one tenant: the same paths inside as outside, except the StreamSplat clone at
    <repo>/third_party/StreamSplat and the run directory also at <repo>/outputs/live (StreamVGGT's load report)."""
    tenant = ["python", "-O", f"{args.repo}/bench/tenant_loop.py", "--model", MODELS[name], "--seconds",
              str(args.seconds), "--log", str(run / f"tenant-{name}.jsonl"), "--go", str(run / "go"), "--video", args.video]
    env = {"PYTHONUNBUFFERED": "1", "HF_HUB_OFFLINE": "1"}
    binds = [(args.repo, args.repo, "ro"), (str(run), str(run), "rw"), (args.video, args.video, "ro")]
    if name == "ss":
        env["TORCH_HOME"] = args.torch_home
        binds += [(args.streamsplat, f"{args.repo}/third_party/StreamSplat", "ro"), (args.torch_home, args.torch_home, "ro")]
    else:
        tenant += ["--weights", args.weights]
        env["PYTHONPATH"] = args.vggt_src
        binds += [(args.vggt_src, args.vggt_src, "ro"), (args.weights, args.weights, "ro"),
                  (str(run), f"{args.repo}/outputs/live", "rw")]
    if share is not None:
        env.update(CUDA_MPS_PIPE_DIRECTORY=args.pipe, CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=str(share))
        binds.append((args.pipe, args.pipe, "rw"))
    elif os.environ.get("CUDA_VISIBLE_DEVICES"):  # under MPS the daemon holds the job's device and remaps it to 0
        env["CUDA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"]
    image = args.ss_image if name == "ss" else args.recon_image
    if args.launcher == "docker":
        return ["docker", "run", "--rm", "--name", container(run, name), "--gpus", "all", "--network", "none",
                "--ipc=host", "--pid=host", "--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp",
                *[part for key, value in env.items() for part in ("-e", f"{key}={value}")],
                *[part for bind in binds for part in ("-v", ":".join(bind))], "-w", args.repo, image, *tenant]
    binds.append(("/dev/shm", "/dev/shm", "rw"))  # -c gives a private /dev/shm; MPS clients share the server's, as --ipc=host does
    return [args.apptainer, "exec", "--nv", "-c", "-e", *[part for key, value in env.items() for part in ("--env", f"{key}={value}")],
            *[part for bind in binds for part in ("--bind", ":".join(bind))], "--pwd", args.repo, image, *tenant]


def container(run, name):
    return f"g41-{os.getpid()}-{run.name}-{name}"


def gone(pids, seconds):
    deadline = time.time() + seconds
    while any(Path(f"/proc/{pid}").exists() for pid in pids):
        if time.time() > deadline:
            return False
        time.sleep(0.2)
    return True


def arm(args):
    for number in (signal.SIGTERM, signal.SIGHUP):  # so a kill still runs the finally that stops our containers and daemon
        signal.signal(number, lambda received, _: sys.exit(128 + received))
    run = Path(args.run).resolve()
    run.mkdir(parents=True)
    tenants = ARMS[args.arm]
    mps = any(share is not None for share in tenants.values())
    gpu = smi(args.gpu, "--query-gpu=uuid,name,driver_version,clocks.sm,clocks.max.sm,compute_mode,memory.total,"
                        "clocks.applications.graphics").split(", ")
    ours = subprocess.run(["pgrep", "-u", str(os.getuid()), "-x", "nvidia-cuda-mps"], capture_output=True, text=True).stdout
    meta = {"arm": args.arm, "seconds": args.seconds, "mps": mps, "where": args.where, "launcher": args.launcher,
            "node": socket.gethostname(), "slurm_job": os.environ.get("SLURM_JOB_ID"), "pipe": args.pipe if mps else None,
            "loadavg_start": Path("/proc/loadavg").read_text().strip(), "mps_before": [int(pid) for pid in ours.split()],
            "gpu": dict(zip(("uuid", "name", "driver", "sm_clock_mhz", "sm_clock_max_mhz", "compute_mode", "memory_mib",
                             "sm_app_clock_mhz"), gpu)),
            "tenants": {}, **json.loads(args.provenance)}
    env, procs, stop, daemon, made_pipe, started = dict(os.environ), {}, threading.Event(), [], False, False
    sampler = threading.Thread(target=sample, args=(run, args.gpu, stop))
    try:
        if mps:
            Path(args.pipe).mkdir(mode=0o700)
            made_pipe = True
            (run / "mps").mkdir()
            env.update(CUDA_MPS_PIPE_DIRECTORY=args.pipe, CUDA_MPS_LOG_DIRECTORY=str(run / "mps"))
            subprocess.run(["nvidia-cuda-mps-control", "-d"], env=env, check=True)
            started = True
            for _ in range(50):
                daemon = logged(run, r"Control (\d+)\] Starting control daemon")
                if daemon:
                    break
                time.sleep(0.2)
            else:
                meta["aborted"] = "our MPS control daemon did not log its start within 10 s"
                return
        sampler.start()
        for name, share in tenants.items():
            procs[name] = subprocess.Popen(command(args, run, name, share), env=env, stdout=open(run / f"tenant-{name}.log", "w"),
                                           stderr=subprocess.STDOUT)
        deadline = time.time() + READY_S
        while not all(any(row["event"] == "ready" for row in rows(run / f"tenant-{name}.jsonl")) for name in procs):
            if any(proc.poll() is not None for proc in procs.values()) or time.time() > deadline:
                meta["aborted"] = "a tenant exited before ready, or was not ready within %d s" % READY_S
                return
            time.sleep(0.2)
        meta["go"] = time.time() + 1.0
        (run / "go.tmp").write_text(repr(meta["go"]))
        os.replace(run / "go.tmp", run / "go")
        for proc in procs.values():
            try:
                proc.wait(timeout=max(1.0, meta["go"] + args.seconds + LATE_S - time.time()))
            except subprocess.TimeoutExpired:
                meta["aborted"] = f"a tenant still ran {LATE_S} s after its stop time"
                return
    finally:
        for name, proc in procs.items():
            if proc.poll() is None:
                if args.launcher == "docker":
                    subprocess.run(["docker", "kill", container(run, name)], capture_output=True)
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        stop.set()
        if sampler.is_alive():
            sampler.join()
        if started:
            subprocess.run(["nvidia-cuda-mps-control"], input="quit\n", text=True, env=env)
            servers = logged(run, r"Starting new server (\d+)")
            if not daemon or not gone(daemon + servers, 30):
                meta["mps_left"] = f"our MPS daemon {daemon or '(not in its log)'} or server {servers} may still run; stop them by {args.pipe}"
        if made_pipe and "mps_left" not in meta:
            shutil.rmtree(args.pipe, ignore_errors=True)
        meta["tenants"] = {name: {"share": tenants[name], "exit": proc.returncode, "image": args.ss_image if name == "ss" else args.recon_image}
                           for name, proc in procs.items()}
        meta["loadavg_end"] = Path("/proc/loadavg").read_text().strip()
        (run / "meta.json").write_text(json.dumps(meta, indent=1))
        if "mps_left" in meta:
            raise SystemExit(meta["mps_left"])


def check(run):
    """The bug checks one run can answer alone: {"bugs": [...], "foreign": [...]}."""
    meta = json.loads((run / "meta.json").read_text())
    tenants, mps, go, seconds = ARMS[meta["arm"]], meta["mps"], meta.get("go"), meta["seconds"]
    bugs, pids, spans, ours = [], {}, {}, set()
    if meta.get("aborted") or go is None:
        bugs.append(f"aborted: {meta.get('aborted')}")
    for name, share in tenants.items():
        log = rows(run / f"tenant-{name}.jsonl")
        ready = next((row for row in log if row["event"] == "ready"), None)
        summary = next((row for row in log if row["event"] == "summary"), None)
        updates = [row for row in log if row["event"] == "update"]
        errors = [row for row in log if row["event"] == "error"]
        exit_code = meta["tenants"].get(name, {}).get("exit")
        ours.update(row["pid"] for row in log if "pid" in row)
        if exit_code != 0 or errors or not ready or not summary or not updates or go is None:
            bugs.append(f"{name}: exit {exit_code}, errors {errors}, ready {bool(ready)}, summary {bool(summary)}, "
                        f"{len(updates)} updates")
            continue
        pids[name] = ready["pid"]
        spans[name] = (updates[0]["start"], updates[-1]["end"])
        if not (ready["t"] < go <= updates[0]["start"] and updates[-1]["start"] < go + seconds <= summary["t"]):
            bugs.append(f"{name}: ready, go and stop out of order")
        want = (str(share) if share is not None else None, share is not None)
        if (ready["sm_share"], bool(ready["mps_pipe"])) != want:
            bugs.append(f"{name}: ran with share {ready['sm_share']} and pipe {ready['mps_pipe']}, not {want}")
        if not any(go + EDGE <= row["end"] <= go + seconds - EDGE for row in updates):
            bugs.append(f"{name}: no update ends in the window")
    if len(spans) == len(tenants) and min(end for _, end in spans.values()) - max(start for start, _ in spans.values()) < seconds - 2 * EDGE:
        bugs.append(f"the tenants overlap for less than {seconds - 2 * EDGE:.0f} s: {spans}")
    clients, servers = set(logged(run, r"NEW CLIENT (\d+)")), set(logged(run, r"Starting new server (\d+)"))
    types = {}
    for row in rows(run / "smi_table.jsonl"):
        if go is not None and row["t"] >= go:
            for pid, kind in TABLE_ROW.findall(row["table"]):
                types.setdefault(int(pid), set()).add(kind)
    for name, pid in pids.items():
        if mps and pid not in clients:
            bugs.append(f"{name}: PID {pid} is not a client in the MPS control log")
        if types.get(pid) != {"M+C" if mps else "C"}:
            bugs.append(f"{name}: nvidia-smi typed PID {pid} {sorted(types.get(pid, []))}, not {'M+C' if mps else 'C'}")
    if meta["mps_before"]:
        bugs.append(f"an MPS daemon or server of ours ran before the run: PIDs {meta['mps_before']}")
    foreign = set()
    for row in rows(run / "smi.jsonl"):
        for pid, process, _, line in apps(row):
            if not (pid in ours or (pid in servers and process.endswith("nvidia-cuda-mps-server"))):
                foreign.add(line)
    return {"bugs": bugs, "foreign": sorted(foreign)}


def run_numbers(run):
    meta = json.loads((run / "meta.json").read_text())
    low, high = meta["go"] + EDGE, meta["go"] + meta["seconds"] - EDGE
    samples = [row for row in rows(run / "smi.jsonl") if low <= row["t"] <= high]
    gpu = [[number(value) for value in row["gpu"].split(", ")] for row in samples]
    column = lambda index: [values[index] for values in gpu if len(values) > index and values[index] is not None]
    numbers = {"gpu_mem_mib_max": max(column(1), default=None), "power_w_mean": mean(column(3)),
               "util_mean": mean(column(0)), "sm_clock_mhz_median": nearest_rank(column(2), 0.5)}
    for name in ARMS[meta["arm"]]:
        log = rows(run / f"tenant-{name}.jsonl")
        service = [row["end"] - row["start"] for row in log if row["event"] == "update" and low <= row["end"] <= high]
        pid = next(row["pid"] for row in log if row["event"] == "ready")
        memory = [mib for row in samples for app, _, mib, _ in apps(row) if app == pid]
        summary = next(row for row in log if row["event"] == "summary")
        numbers[name] = {"updates": len(service), "rate": len(service) / (high - low),
                         "svc_p50_ms": nearest_rank(service, 0.5) * 1000, "svc_p95_ms": nearest_rank(service, 0.95) * 1000,
                         "mem_mib_max": max([value for value in memory if value is not None], default=None),
                         "peak_reserved_mib": summary["peak_reserved"] / 2 ** 20}
    return numbers


def mean(values):
    return sum(values) / len(values) if values else None


def derived(runs):
    """One repeat's ratios and decisions from its nine runs' numbers."""
    base = runs["solo-ss"]["ss"]
    heavy = runs["solo-vggt"]["vggt"]["rate"]
    out = {"F": {}, "S": {}, "heavy_share": {}, "light_p95_ms": {}}
    for x in ("ts", "mps", "cap25", "cap50"):
        out["F"][x] = runs[x]["ss"]["svc_p50_ms"] / base["svc_p50_ms"]
        out["heavy_share"][x] = runs[x]["vggt"]["rate"] / heavy
        out["S"][x] = runs[x]["ss"]["rate"] / base["rate"] + out["heavy_share"][x]
        out["light_p95_ms"][x] = runs[x]["ss"]["svc_p95_ms"]
    worst = min(out["F"]["ts"], out["F"]["mps"])
    out["D1"] = worst >= 1.15
    out["D2"] = out["F"]["cap25"] <= 0.85 * worst
    out["S_mps_minus_S_ts"] = out["S"]["mps"] - out["S"]["ts"]
    out["S_within_0.05"] = abs(out["S_mps_minus_S_ts"]) < 0.05
    out["cap_ratio"] = {cap: runs[f"solo-vggt-{cap}"]["vggt"]["rate"] / heavy for cap in ("cap25", "cap50")}
    out["solo_ss_mps_rate_ratio"] = runs["solo-ss-mps"]["ss"]["rate"] / base["rate"]
    out["solo_ss_mps_svc_ratio"] = runs["solo-ss-mps"]["ss"]["svc_p50_ms"] / base["svc_p50_ms"]
    inside = lambda value, low, high: low <= value <= high
    out["predictions"] = {
        "P1": inside(base["svc_p50_ms"], 25, 45) and inside(runs["solo-vggt"]["vggt"]["svc_p50_ms"], 40, 70),
        "P2": inside(out["F"]["ts"], 1.7, 2.3) and inside(out["F"]["mps"], 1.7, 2.3) and abs(out["F"]["ts"] - out["F"]["mps"]) < 0.15,
        "P3": inside(out["F"]["cap25"], 1.15, 1.5) and inside(out["F"]["cap50"], 1.3, 1.8) and inside(out["heavy_share"]["cap25"], 0.3, 0.6),
        "P4": inside(out["S"]["ts"], 0.90, 1.02) and inside(out["S"]["mps"], 0.95, 1.10) and inside(out["S_mps_minus_S_ts"], 0.0, 0.08),
        "P5": inside(out["solo_ss_mps_rate_ratio"], 0.97, 1.00)}
    return out


def metrics(args):
    root, pins = Path(args.out), json.loads(args.pins)
    path = root / ("smoke/metrics.json" if args.set == "smoke" else "local/metrics.json" if args.set == "local" else "metrics.json")
    bugs, missing, metas, runs = [], [], [], {}
    for repeat in SETS[args.set]:
        for name in ARMS:
            run = root / repeat / name
            if not (run / "meta.json").exists():
                missing.append(f"{repeat}/{name}")
                continue
            meta = json.loads((run / "meta.json").read_text())
            metas.append((f"{repeat}/{name}", meta))
            verdict = check(run)
            bugs += [f"{repeat}/{name}: {bug}" for bug in verdict["bugs"]]
            if verdict["foreign"] and not (meta["where"] == "local" and (run / "contaminated_twice").exists()):
                bugs.append(f"{repeat}/{name}: GPU not exclusive: {verdict['foreign']}")
            runs.setdefault(repeat, {})[name] = run
    identity = {label: (meta["gpu"]["uuid"], meta["gpu"]["name"], meta["gpu"]["driver"], meta["node"],
                        meta["gpu"]["sm_clock_max_mhz"], meta["gpu"]["sm_app_clock_mhz"], meta["slurm_job"]) for label, meta in metas}
    if len(set(identity.values())) != 1:
        bugs.append(f"not one card, driver, node, SM clock setting and Slurm job: {sorted(set(identity.values()), key=str)}")
    for label, meta in metas:
        image = "sif_sha256" if meta["where"] == "nano4" else "image_id"
        want = {"streamsplat_commit": pins["streamsplat_commit"], "streamvggt_commit": pins["streamvggt_commit"],
                "dirty": False, "assets_verified": True, **{f"{image}_{name}": pins[image][name] for name in meta["tenants"]}}
        got = {key: meta.get(key) for key in want}
        if got != want:
            bugs.append(f"{label}: provenance {got}, not {want}")
    if len({meta.get("commit") for _, meta in metas}) != 1:
        bugs.append(f"more than one commit: {sorted({str(meta.get('commit')) for _, meta in metas})}")
    numbers = {} if bugs or missing else {repeat: {name: run_numbers(run) for name, run in arms.items()} for repeat, arms in runs.items()}
    repeats = {repeat: derived(arms) for repeat, arms in numbers.items()}
    for repeat, values in repeats.items():
        for cap, ratio in values["cap_ratio"].items():
            if ratio >= 0.90:
                bugs.append(f"{repeat}: solo-vggt-{cap} runs at {ratio:.3f} of solo-vggt (>= 0.90): the cap does not bind")
    if bugs:
        path.write_text(json.dumps({"set": args.set, "bug_checks_pass": False, "bugs": bugs}, indent=1))
        print("BUG CHECKS FAILED (exit 3, no numbers):", *bugs, sep="\n  ")
        raise SystemExit(3)
    if missing:
        print("missing runs (a hole, not a bug; no numbers):", ", ".join(missing))
        raise SystemExit(1)
    result = {"set": args.set, "bug_checks_pass": True, "marked_contaminated": [label for label, _ in metas
              if (root / label / "contaminated_twice").exists()], "card": metas[0][1]["gpu"], "runs": numbers,
              "repeats": repeats, "D1": all(values["D1"] for values in repeats.values()),
              "D2": all(values["D2"] for values in repeats.values()),
              "predictions": {p: all(values["predictions"][p] for values in repeats.values()) for p in ("P1", "P2", "P3", "P4", "P5")}}
    result["decision"] = ("capacity run" if result["D1"] and result["D2"] else
                          "negative: no isolation problem on this card (D1 fails)" if not result["D1"] else
                          "negative: the GPU layer does not protect the light tenant (D2 fails)")
    path.write_text(json.dumps(result, indent=1))
    print(f"set {args.set}: {result['card']['name']}, driver {result['card']['driver']}, node {metas[0][1]['node']}; "
          f"bug checks pass; marked contaminated: {result['marked_contaminated'] or 'none'}")
    for repeat, arms in numbers.items():
        for name, values in arms.items():
            tenants = "; ".join(f"{t} {v['svc_p50_ms']:.1f}/{v['svc_p95_ms']:.1f} ms p50/p95, {v['rate']:.2f}/s, "
                                f"{v['mem_mib_max']} MiB smi, {v['peak_reserved_mib']:.0f} MiB reserved"
                                for t, v in values.items() if t in MODELS)
            print(f"{repeat:8} {name:15} {tenants}; GPU {values['gpu_mem_mib_max']} MiB, {values['power_w_mean'] or 0:.0f} W, "
                  f"util {values['util_mean'] or 0:.0f}%, SM {values['sm_clock_mhz_median']} MHz")
    for repeat, values in repeats.items():
        print(f"{repeat}: F {fmt(values['F'])}; S {fmt(values['S'])}; heavy r / alone {fmt(values['heavy_share'])}; "
              f"light p95 ms {fmt(values['light_p95_ms'])}; D1 {values['D1']} D2 {values['D2']}; S_mps - S_ts "
              f"{values['S_mps_minus_S_ts']:+.3f} (|.| < 0.05: {values['S_within_0.05']}); cap bug check "
              f"{fmt(values['cap_ratio'])} (< 0.90); solo-ss-mps / solo-ss r {values['solo_ss_mps_rate_ratio']:.3f}, "
              f"median {values['solo_ss_mps_svc_ratio']:.3f}; predictions {values['predictions']}")
    for key in ("F", "S"):
        for x in ("ts", "mps", "cap25", "cap50"):
            spread = [values[key][x] for values in repeats.values()]
            print(f"range over repeats {key}_{x}: {min(spread):.3f}-{max(spread):.3f}")
    print(f"D1 {result['D1']}, D2 {result['D2']}: {result['decision']}; predictions over both repeats {result['predictions']}")


def fmt(values):
    return ", ".join(f"{key} {value:.3f}" for key, value in values.items())


def manifest(args):
    path = Path(args.file)
    data = json.loads(path.read_text()) if path.exists() else {}
    for key, value in args.set or []:
        data[key] = json.loads(value)
    for key, value in args.append or []:
        data.setdefault(key, []).append(json.loads(value))
    path.write_text(json.dumps(data, indent=1) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("arm")
    one.add_argument("--arm", choices=list(ARMS), required=True)
    one.add_argument("--run", required=True)
    one.add_argument("--seconds", type=float, required=True)
    one.add_argument("--launcher", choices=["docker", "apptainer"], required=True)
    one.add_argument("--apptainer", default="apptainer")
    one.add_argument("--where", choices=["nano4", "local"], required=True)
    for name in ("gpu", "pipe", "repo", "streamsplat", "vggt-src", "weights", "video", "torch-home", "ss-image",
                 "recon-image", "provenance"):
        one.add_argument(f"--{name}", required=True)
    commands.add_parser("check").add_argument("--run", required=True)
    summary = commands.add_parser("metrics")
    summary.add_argument("--out", required=True)
    summary.add_argument("--set", choices=list(SETS), required=True)
    summary.add_argument("--pins", required=True)
    edit = commands.add_parser("manifest")
    edit.add_argument("--file", required=True)
    edit.add_argument("--set", nargs=2, action="append", metavar=("KEY", "JSON"))
    edit.add_argument("--append", nargs=2, action="append", metavar=("KEY", "JSON"))
    args = parser.parse_args()
    if args.command == "arm":
        arm(args)
    elif args.command == "check":
        run = Path(args.run)
        verdict = check(run)
        (run / "check.json").write_text(json.dumps(verdict, indent=1))
        for bug in verdict["bugs"]:
            print(f"{run}: BUG {bug}")
        if verdict["foreign"]:
            print(f"{run}: foreign GPU processes {verdict['foreign']}")
        raise SystemExit(3 if verdict["bugs"] else 4 if verdict["foreign"] else 0)
    elif args.command == "metrics":
        metrics(args)
    else:
        manifest(args)


if __name__ == "__main__":
    main()
