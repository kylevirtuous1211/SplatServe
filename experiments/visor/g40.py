"""G40: is the tail of G39's C2 the awake server asking cuda-checkpoint for the batch job's state every 0.5 s?
(LOG.md G40; runner run_G40_preempt-polling.sh). Arms, as G39's part c (experiments/visor/g39.py):
  C0   no batch job
  C2P  preempted, --batch-poll 0.5 (G39's C2)
  C2E  preempted, --batch-poll 0 (cuda-checkpoint only when the batch job's PID changes, at hibernate and at wake)

  python3 experiments/visor/g40.py metrics --out ROOT   ROOT/metrics.json with the predictions; stdlib only;
                                                        exit 3 on a bug check
"""
import argparse, json, statistics, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import g39  # noqa: E402


def run_metrics(run):
    out = g39.metrics_c(run)
    part = json.loads((run / "part.json").read_text())
    q = part.get("batch_queries") or []
    out["batch_queries_per_cycle"] = [b - a for a, b in zip(q, q[1:])] if None not in q else []
    logs = list(run.glob("server_*.log"))
    text = "".join(p.read_text() for p in logs)
    out["traceback"] = "Traceback" in text
    out["log_preempted"], out["log_restored"] = text.count(" preempted ("), text.count(" restored (")
    return out


def metrics(root):
    root = Path(root)
    clean = lambda d: (d / "part.json").exists() and (d / "contamination.txt").exists() \
        and "clean" in (d / "contamination.txt").read_text()
    runs = {d.name: run_metrics(d) for d in sorted(root.glob("c_*")) if clean(d)}
    arms = {}
    for r in runs.values():
        arms.setdefault(r["arm"], []).append(r)
    med = lambda rs, k: statistics.median(c[k] for r in rs for c in r["cycles"])
    firsts = lambda rs: [f for r in rs for c in r["cycles"] for f in c["first_result_s"]]
    m = {"runs": runs, "C": {arm: {
        "e2e_p95_ms_median": med(rs, "e2e_p95_ms"), "e2e_p50_ms_median": med(rs, "e2e_p50_ms"),
        "e2e_over_80ms_median": med(rs, "e2e_over_80ms"),
        "first_result_s_median": statistics.median(firsts(rs)), "first_result_s_max": max(firsts(rs)),
        "batch_present_lines_max": max(c["batch_present_lines"] for r in rs for c in r["cycles"]),
        "batch_absent_rate": med(rs, "batch_absent_rate"), "batch_cycle_updates": med(rs, "batch_cycle_updates"),
        "batch_queries_per_cycle": [q for r in rs for q in r["batch_queries_per_cycle"]],
        "cycles": sum(len(r["cycles"]) for r in rs)} for arm, rs in arms.items()}}
    bugs = [f"{name}: traceback" for name, r in runs.items() if r["traceback"]]
    if {"C0", "C2P", "C2E"} <= set(m["C"]):
        c0, cp, ce = m["C"]["C0"], m["C"]["C2P"], m["C"]["C2E"]
        e_over = ce["e2e_p95_ms_median"] / c0["e2e_p95_ms_median"]
        p_over = cp["e2e_p95_ms_median"] / c0["e2e_p95_ms_median"]
        m["P1"] = {"C2E_over_C0": e_over, "holds": e_over <= 1.25, "refuted": e_over >= 1.6}
        m["P2"] = {"C2P_over_C0": p_over, "holds": p_over >= 1.5}
        m["P3"] = {"C2E_batch_present_lines_max": ce["batch_present_lines_max"],
                   "C2E_absent_over_C2P": ce["batch_absent_rate"] / cp["batch_absent_rate"],
                   "first_result_median_diff_s": ce["first_result_s_median"] - cp["first_result_s_median"]}
        p = m["P3"]
        p["holds"] = (p["C2E_batch_present_lines_max"] == 0 and p["C2E_absent_over_C2P"] >= 0.9
                      and abs(p["first_result_median_diff_s"]) <= 0.5)
        for arm in ("C2P", "C2E"):
            if m["C"][arm]["batch_present_lines_max"] > 0:
                bugs.append(f"{arm}: the batch job progressed while users were served")
        if not ce["batch_queries_per_cycle"] or max(ce["batch_queries_per_cycle"]) >= 10:
            bugs.append(f"C2E: {ce['batch_queries_per_cycle']} cuda-checkpoint runs per cycle (expected a few)")
        for name, r in runs.items():
            if r["arm"] == "C2E" and not (r["log_preempted"] and r["log_restored"]):
                bugs.append(f"{name}: the batch job was never preempted and restored")
    m["bugs"] = bugs
    (root / "metrics.json").write_text(json.dumps(m, indent=1))
    print(json.dumps({k: v for k, v in m.items() if k != "runs"}, indent=1))
    if bugs:
        print("BUGS:", *bugs, sep="\n  ")
        raise SystemExit(3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=["metrics"])
    parser.add_argument("--out", required=True)
    metrics(parser.parse_args().out)
