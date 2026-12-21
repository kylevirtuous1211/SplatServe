"""G62's offline number (H6), on the CPU from steps G55 (Ada) and G57 (H200) already ran: the share of an S2Tok scene's
tokens whose Gaussians change in one update, so the share of the scene a static-delta resends.
Each steps.jsonl line is one update: tokens (the memory after it), admitted (tokens it appended) and active (tokens it
ran, null when it ran them all). Under the partial update the tokens it does not run keep their Gaussians bit for bit
(G55's check-partial), so an update changes (active + admitted) / tokens of the scene; one that runs every token
(S-bf16) changes all of it, 1 by definition. H6 takes the updates after the memory is full (tokens >= 4000 after the
update, as G56 counts them), the median per scene, then the median over the scenes whose memory fills (bicycle,
bonsai, stump), in each source.
  python bench/delta_share.py <out.json> <source>...   (a source holds <arm>/<scene>_r1/steps.jsonl)
"""
import json, statistics, sys
from pathlib import Path

FULL = 4000
SCENES = ("bicycle", "bonsai", "stump")
ARMS = ("P-1000-random-s0", "S-bf16")


def shares(path):
    """The changed share of every update, and whether the memory was full after it."""
    out, previous = [], 0
    for step in map(json.loads, path.read_text().splitlines()):
        active = previous if step["active"] is None else step["active"]
        out.append(((active + step["admitted"]) / step["tokens"], step["tokens"] >= FULL))
        previous = step["tokens"]
    return out


def summary(series):
    full = [share for share, is_full in series if is_full]
    return {"updates": len(series), "updates_full": len(full), "median_full": statistics.median(full) if full else None,
            "min_full": min(full, default=None), "max_full": max(full, default=None),
            "median_all": statistics.median(share for share, _ in series), "series": [round(s, 4) for s, _ in series]}


def main(out, *sources):
    result = {"full_tokens": FULL, "scenes": SCENES, "sources": {}, "H6": {}}
    for source in sources:
        arms = result["sources"][source] = {}
        for arm in ARMS:
            for path in sorted(Path(source, arm).glob("*_r1/steps.jsonl")):
                arms.setdefault(arm, {})[path.parent.name.removesuffix("_r1")] = summary(shares(path))
        medians = [arms.get(ARMS[0], {}).get(scene, {}).get("median_full") for scene in SCENES]
        result["H6"][source] = statistics.median(medians) if None not in medians else None
    decided = list(result["H6"].values())
    result["H6_holds"] = all(m <= 0.5 for m in decided) if decided and None not in decided else None
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(result, indent=1))
    for source, arms in result["sources"].items():
        for arm, scenes in arms.items():
            for scene, s in scenes.items():
                print(f"{source} {arm} {scene}: {s['updates_full']} of {s['updates']} updates full, changed share "
                      f"median {s['median_full']} (range {s['min_full']}-{s['max_full']}), over all updates "
                      f"{s['median_all']:.3f}")
    print("H6 (median over", ", ".join(SCENES) + "):", result["H6"], "holds:", result["H6_holds"])


if __name__ == "__main__":
    main(*sys.argv[1:])
