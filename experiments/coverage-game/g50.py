"""G50's measurements (run_G50_scan-game.sh): the scan game's meter is S2Tok's memory fill, tokens / max_tokens.

  python g50.py replay <G45b step1 dir> <out>          the fire rule on the seven recorded single-user walks (no GPU)
  python g50.py walk <photos|video> <out> <weights> [--repeat N]
                                                       (s2tok-live image, GPU) the photos, or the first photo N times,
                                                       through S2Tok as the live server receives them; tokens per step
  python g50.py metrics <out>                          -> metrics.json
"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOKEN_BYTES = 6668  # one scene token: 1536 fp32 + 128 fp32 colour + 3 fp32 position (G45b)
MAX_TOKENS = 4000
WINDOW, STALL, HALF = 10, 0.02, 0.5
STILL_MAX = 0.02  # H2: growth after the first photo, as a fraction of the first photo's tokens


def fires(tokens, cap=MAX_TOKENS):
    """The index of the first displayed update at which the page fires the wave, or None: the memory is full, or it
    is at least half full and the last WINDOW updates added under STALL of its tokens. viewer/src/ssu/scan-game.ts
    is the same rule."""
    for i, n in enumerate(tokens):
        if n >= cap or (n >= HALF * cap and i >= WINDOW and n - tokens[i - WINDOW] < STALL * n):
            return i
    return None


def replay(step1, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    walks = {}
    for scene in sorted(Path(step1).iterdir()):
        updates = [e for e in map(json.loads, (scene / "control.jsonl").read_text().splitlines()) if e["event"] == "update"]
        tokens = [e["state_bytes"] // TOKEN_BYTES for e in updates]
        i = fires(tokens)
        walks[scene.name] = {"updates": len(tokens), "tokens": tokens, "fire_update": None if i is None else i + 1,
                             "fire_s": None if i is None else updates[i]["t"] - updates[0]["t"],
                             "fill_at_fire": None if i is None else tokens[i] / MAX_TOKENS}
    (out / "replay.json").write_text(json.dumps(walks, indent=1))


def walk(source, out, weights, repeat=0):
    import types
    sys.path[:0] = [str(ROOT / "bench"), str(ROOT / "probes")]
    from live_client import frames_of
    from recon_engines import S2TokEngine
    engine = S2TokEngine(types.SimpleNamespace(model="s2tok", weights=weights, scene_tokens=MAX_TOKENS))
    jpegs = frames_of(source, 1 if repeat else 0)
    jpegs = jpegs * repeat if repeat else jpegs
    memory, tokens = engine.model.init_memory(), []
    for jpeg in jpegs:
        _, memory = engine.model.step(engine.decode(jpeg).cuda().float().div_(255), memory, precision="bf16")
        tokens.append(memory.num_tokens)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "tokens.json").write_text(json.dumps({"source": source, "repeat": repeat, "tokens": tokens}))
    print(f"{out}: {len(tokens)} steps, tokens {tokens[0]} -> {tokens[-1]}, fires at {fires(tokens)}")


def metrics(out):
    out = Path(out)
    walks = json.loads((out / "replay.json").read_text())
    result = {"replay": {k: {f: v[f] for f in ("updates", "fire_update", "fire_s", "fill_at_fire")} for k, v in walks.items()},
              "still": {}, "unseen": {}}
    for run in sorted(out.glob("still/*/tokens.json")):
        t = json.loads(run.read_text())["tokens"]
        result["still"][run.parent.name] = {"steps": len(t), "first": t[0], "last": t[-1],
                                            "growth": (t[-1] - t[0]) / t[0], "fire_step": fires(t)}
    for run in sorted(out.glob("unseen/*/tokens.json")):
        t = json.loads(run.read_text())["tokens"]
        i = fires(t)
        result["unseen"][run.parent.name] = {"steps": len(t), "tokens": t, "fire_step": None if i is None else i + 1}
    result["H1_holds"] = all(v["fire_update"] is not None and v["fire_s"] <= 180 for v in result["replay"].values())
    result["H2_holds"] = bool(result["still"]) and all(v["growth"] < STILL_MAX and v["fire_step"] is None
                                                      for v in result["still"].values())
    for k, v in result["replay"].items():
        print(f"replay {k}: fires at update {v['fire_update']} ({v['fire_s'] and round(v['fire_s'])} s), "
              f"memory {v['fill_at_fire'] and round(100 * v['fill_at_fire'])}% full")
    for k, v in result["still"].items():
        print(f"still {k}: {v['steps']} steps, tokens {v['first']} -> {v['last']} (+{100 * v['growth']:.1f}%), fires {v['fire_step']}")
    for k, v in result["unseen"].items():
        print(f"unseen {k}: {v['steps']} steps, tokens {v['tokens'][0]} -> {v['tokens'][-1]}, fires at step {v['fire_step']}")
    print(f"H1 {result['H1_holds']}, H2 {result['H2_holds']}")
    (out / "metrics.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "walk":
        repeat = int(args[args.index("--repeat") + 1]) if "--repeat" in args else 0
        walk(args[0], args[1], args[2], repeat)
    else:
        {"replay": replay, "metrics": metrics}[cmd](*args)
