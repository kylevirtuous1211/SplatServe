#!/usr/bin/env python
"""Per-user quality-knob allocation (G25, issue #6). Stdlib only, no GPU.

A configuration is (depth model, keyframe gap in frames); its period is gap / FPS seconds, its cost the GPU seconds
it needs per second, service(model) / period, and its quality the authors' psnr_novel at that gap with that depth
model. The profile comes from two entries: G23's step 0 (median service per update for each depth model, back to
back) and G24's table (psnr_novel per model and gap, on the 24 val sequences every gap covers).

Users arrive in rank order, each with a quality floor (dB of psnr_novel). A policy either admits a user with a
configuration or rejects it; admitted users keep their configuration for the run. The load budget is MARGIN GPU
seconds per second (G16's capacity boundary: about 0.89 of the back-to-back rate).
  per-user : the cheapest configuration that meets the user's floor; admitted if the load still fits.
  single   : one configuration for everyone, the cheapest that meets the highest floor among the offered users
             (issue #6's "best single configuration"); users admitted in order while the load fits.
  fixed    : the report's configuration for everyone, ViT-L at one keyframe per second, whatever the floors;
             users admitted in order while the load fits (a user whose floor is above it counts as served below floor).
  per-user-rate, per-user-model : per-user with one knob only (ablations): the depth model fixed at ViT-L, or the
             keyframe rate fixed at one per second.

  python bench/allocator.py profile <g23-metrics.json> <g24-metrics.json> <model> <cells-out.json>   (G27)
  python bench/allocator.py plan <g23-metrics.json> <g24-metrics.json> <policy> <floors-json> <plan-out.json>
      floors-json: a JSON list of floors in arrival order. Writes the admitted users' plan ({depth_model, period}
      per user, the format bench/capacity.py --plan reads) and prints a summary line as JSON.
"""
import json, math, sys

FPS, MARGIN = 24, 0.89


def profile(g23_metrics, g24_metrics):
    """{(model, gap): {"service": s, "period": s, "cost": GPU s per s, "quality": dB}} for every measured cell."""
    step0 = json.load(open(g23_metrics))["step0"]
    service = {model: sum(entry["svc_p50_ms"]) / len(entry["svc_p50_ms"]) / 1000 for model, entry in step0.items()}
    table = json.load(open(g24_metrics))["table"]
    cells = {}
    for name, entry in table.items():
        model, gap = name.split("@")
        gap = int(gap)
        quality = entry.get("psnr_novel_on_long_24")
        if quality is None or model not in service:
            continue
        period = gap / FPS
        cells[model, gap] = {"service": service[model], "period": period, "cost": service[model] / period, "quality": quality}
    return cells


def allocate(cells, floors, policy, margin=MARGIN):
    """[(rank, model, gap) or (rank, None, None) if rejected], and the load of the admitted users."""
    if policy == "fixed":
        choice = {rank: ("vitl", 24) for rank in range(len(floors))}
    elif policy == "single":
        top = max(floors)
        feasible = [key for key, cell in cells.items() if cell["quality"] >= top]
        best = min(feasible, key=lambda key: cells[key]["cost"]) if feasible else None
        choice = {rank: best for rank in range(len(floors))}
    elif policy in ("per-user", "per-user-rate", "per-user-model"):
        allowed = {"per-user": lambda key: True, "per-user-rate": lambda key: key[0] == "vitl",
                   "per-user-model": lambda key: key[1] == FPS}[policy]
        choice = {}
        for rank, floor in enumerate(floors):
            feasible = [key for key, cell in cells.items() if cell["quality"] >= floor and allowed(key)]
            choice[rank] = min(feasible, key=lambda key: cells[key]["cost"]) if feasible else None
    else:
        raise ValueError(policy)
    load, out = 0.0, []
    for rank in range(len(floors)):
        key = choice[rank]
        if key is not None and load + cells[key]["cost"] <= margin + 1e-9:
            load += cells[key]["cost"]
            out.append((rank, *key))
        else:
            out.append((rank, None, None))
    return out, load


def floor_config(cells, floor):
    """The cheapest configuration meeting the floor, or None."""
    feasible = [key for key, cell in cells.items() if cell["quality"] >= floor]
    return min(feasible, key=lambda key: cells[key]["cost"]) if feasible else None


def elastic(cells, floors, admitted, newcomer=None, upgrade=True, margin=MARGIN):
    """G27: re-plan when a user joins. floors: {rank: floor} of everyone ever offered; admitted: the ranks already
    admitted. The newcomer is admitted if every admitted user plus it fits at its floor configuration; then, with
    upgrade, the remaining budget raises users' configurations, each step the one with the most dB per GPU second
    (ties to the lower rank), until nothing fits. Returns (newcomer admitted, {rank: (model, gap)}, load)."""
    users = sorted(admitted)
    base = {rank: floor_config(cells, floors[rank]) for rank in users}
    load = sum(cells[key]["cost"] for key in base.values())
    accepted = False
    if newcomer is not None:
        key = floor_config(cells, floors[newcomer])
        if key is not None and load + cells[key]["cost"] <= margin + 1e-9:
            base[newcomer], load, accepted = key, load + cells[key]["cost"], True
    while upgrade:
        best = None
        for rank in sorted(base):
            for key, cell in cells.items():
                gain = cell["quality"] - cells[base[rank]]["quality"]
                extra = cell["cost"] - cells[base[rank]]["cost"]
                if gain > 0 and extra > 0 and load + extra <= margin + 1e-9 and (best is None or gain / extra > best[0]):
                    best = (gain / extra, rank, key, extra)
        if best is None:
            break
        _, rank, key, extra = best
        base[rank], load = key, load + extra
    return accepted, base, load


def hyperperiod(gaps):
    """The least common multiple of the gaps, in frames: every user's releases repeat over it."""
    frames = 1
    for gap in gaps:
        frames = frames * gap // math.gcd(frames, gap)
    return frames


def place(phases, gap, earliest, horizon):
    """G29: the first release frame for a user with this gap, in [earliest, earliest + gap), chosen where the other
    users' releases are fewest. phases: {rank: (gap, offset)} of the other users, offset = any release frame modulo
    gap; horizon: a multiple of every gap (hyperperiod). Lowest score wins: the most releases already on one of the
    frames the user would take; then the releases on those frames and their two neighbours (one ViT-S update takes
    about one frame, 42 ms); then the delay."""
    occupied = [0] * horizon
    for other_gap, offset in phases.values():
        for frame in range(offset % other_gap, horizon, other_gap):
            occupied[frame] += 1
    best = None
    for first in range(earliest, earliest + gap):
        frames = range(first % gap, horizon, gap)
        score = (max(occupied[frame] for frame in frames),
                 sum(occupied[frame - 1] + occupied[frame] + occupied[(frame + 1) % horizon] for frame in frames),
                 first - earliest)
        if best is None or score < best[0]:
            best = (score, first)
    return best[1]


def summary(cells, floors, decisions, load):
    admitted = [(rank, model, gap) for rank, model, gap in decisions if model]
    meets = [rank for rank, model, gap in admitted if cells[model, gap]["quality"] >= floors[rank]]
    return {"offered": len(floors), "admitted": len(admitted), "admitted_meeting_floor": len(meets),
            "load": load, "configs": sorted({f"{model}@{gap}" for _, model, gap in admitted})}


if __name__ == "__main__":
    if sys.argv[1] == "profile":  # G27: the cells of one depth model as JSON, for bench/capacity.py --elastic
        _, _, g23, g24, model, out_path = sys.argv
        cells = profile(g23, g24)
        json.dump([{"model": key[0], "gap": key[1], **cell} for key, cell in sorted(cells.items()) if key[0] == model],
                  open(out_path, "w"), indent=1)
        sys.exit()
    mode, g23, g24, policy, floors_path, out_path = sys.argv[1:]
    assert mode == "plan"
    cells = profile(g23, g24)
    floors = json.load(open(floors_path))
    decisions, load = allocate(cells, floors, policy)
    plan = [{"depth_model": model, "period": cells[model, gap]["period"], "floor": floors[rank], "gap": gap,
             "rank_offered": rank} for rank, model, gap in decisions if model]
    json.dump(plan, open(out_path, "w"), indent=1)
    print(json.dumps(summary(cells, floors, decisions, load)))
