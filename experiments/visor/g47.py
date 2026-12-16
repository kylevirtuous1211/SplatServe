"""G47: SplatVisor's suspend / resume, hibernate / wake and live migration with S2Tok (LOG.md G47; runner
run_G47_s2tok-visor.sh). The parts are g39.py's a1, a2 and b, run in the s2tok-live image; this file adds what is new
for S2Tok, whose state is the user's whole scene: whether the scene survives each move, from the server's events
(`update` and `admitted` carry the user's state_bytes).
  python experiments/visor/g47.py metrics --out ROOT    every part's numbers and the pass criteria; stdlib only
"""
import json, statistics, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import g39

FULL = 4000 * 6668  # the state of a full scene memory: 4000 tokens of 6,668 B (G43)


def last_update(events, rank, before):
    rows = [e for e in events if e.get("event") == "update" and e["rank"] == rank and e["recv"] < before]
    return rows[-1] if rows else None


def first_update(events, rank, after):
    return next((e for e in events if e.get("event") == "update" and e["rank"] == rank and e["recv"] > after), None)


def scene_a1(run):
    """Per suspend: the user's state before the suspend and at its first update after the resume."""
    part = json.loads((run / "part.json").read_text())
    rows = []
    for row in part["rows"]:
        before = last_update(part["events"], row["rank"], row["suspend_sent"])
        after = first_update(part["events"], row["rank"], row["resume_reply"])
        rows.append({"before": before and before["state_bytes"], "after": after and after["state_bytes"]})
    return rows


def scene_b(run):
    """Per migration: the mover's state at its last update on the source and as the destination admitted it."""
    part = json.loads((run / "part.json").read_text())
    events = part["events"]
    rows = []
    for row in part["rows"]:
        source = next(url for url in events if url.rstrip("/") == row["from"].rstrip("/"))
        target = next(url for url in events if url != source)
        left = next((e for e in events[source] if e.get("event") == "left" and e.get("migrated")
                     and e["recv"] >= row["sent"]), None)
        before = left and last_update(events[source], left["rank"], left["recv"])
        admitted = next((e for e in events[target] if e.get("event") == "admitted" and e.get("migrated")
                         and e["recv"] >= row["sent"]), None)
        rows.append({"before": before and before["state_bytes"], "after": admitted and admitted["state_bytes"]})
    return rows


def kept(rows):
    return all(r["before"] is not None and r["before"] >= FULL and r["after"] == r["before"] for r in rows)


def metrics(root):
    root = Path(root)
    done = lambda d: (d / "part.json").exists() and (d / "contamination.txt").exists() \
        and "clean" in (d / "contamination.txt").read_text()
    m = {}
    for d in sorted(root.glob("a1*")):
        if done(d):
            rows, scene = g39.metrics_a1(d), scene_a1(d)
            m["A1"] = {"suspend_reply_ms": [round(r["reply_ms"], 1) for r in rows],
                       "allocated_drop_mib": [round(r["allocated_drop_mib"], 2) for r in rows],
                       "state_mib": [round(r["before"] / 2**20, 2) if r["before"] else None for r in scene],
                       "resume_reply_ms": [round(r["resume_reply_ms"], 1) for r in rows],
                       "resume_to_result_s": [round(r["resume_to_result_s"], 3) for r in rows],
                       "scene_full_and_kept": kept(scene), "scene": scene}
    for d in sorted(root.glob("a2*")):
        if done(d):
            a2 = g39.metrics_a2(d)
            t, aw, hi = a2["toggles"], a2["joins"]["awake"], a2["joins"]["hibernated"]
            m["A2"] = {"hibernate_ms": [round(x["hibernate_ms"]) for x in t], "wake_ms": [round(x["wake_ms"]) for x in t],
                       "toggles_ok": all(x["ok"] for x in t),
                       "smi_before_mib": statistics.median(x["smi_before_mib"] for x in t),
                       "smi_hibernated_max_mib": max(x["smi_hibernated_max_mib"] for x in t),
                       "first_result_s_awake_median": statistics.median(x["first_result_s"] for x in aw),
                       "first_result_s_hibernated_median": statistics.median(x["first_result_s"] for x in hi)}
            m["A2"]["first_result_later_s"] = (m["A2"]["first_result_s_hibernated_median"]
                                               - m["A2"]["first_result_s_awake_median"])
    for d in sorted(root.glob("b*")):
        if done(d):
            b, scene = g39.metrics_b(d), scene_b(d)
            rows = b.pop("rows")
            m["B"] = {"moves_tried": len(json.loads((d / "part.json").read_text())["rows"]),
                      "total_ms": [round(r["total_ms"]) for r in rows], "ok": [r["ok"] for r in rows],
                      "lost_keyframes": [r["lost_keyframes"] for r in rows], "gap_s": [round(r["gap_s"], 3) for r in rows],
                      "bytes": sorted({r["bytes"] for r in rows if r["bytes"]}),
                      "scene_full_and_kept": kept(scene), "scene": scene, **b}
    m["pass"] = {
        "migration_no_keyframe_lost": "B" in m and len(m["B"]["ok"]) == m["B"]["moves_tried"] > 0 and all(m["B"]["ok"])
                                      and all(x == 0 for x in m["B"]["lost_keyframes"]),
        "scene_kept": "A1" in m and "B" in m and m["A1"]["scene_full_and_kept"] and m["B"]["scene_full_and_kept"],
        "hibernate_releases_all": "A2" in m and m["A2"]["toggles_ok"] and m["A2"]["smi_hibernated_max_mib"] == 0}
    (root / "metrics.json").write_text(json.dumps(m, indent=1, default=str))
    print(json.dumps(m, indent=1, default=str))


if __name__ == "__main__":
    if sys.argv[1:2] != ["metrics"] or "--out" not in sys.argv:
        raise SystemExit(__doc__)
    metrics(sys.argv[sys.argv.index("--out") + 1])
