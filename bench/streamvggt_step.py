"""StreamVGGT per-user step for G37 (experiments/stateful-recon/run_G37_streamvggt-step0.sh), run in the recon image
with third_party/StreamVGGT/src (05682bc) as the only model code on PYTHONPATH.

The model is the authors' StreamVGGT(), loaded strictly from model.safetensors. step() is the loop body of
StreamVGGT.inference (streamvggt.py:113-168) for one user whose two KV caches the caller keeps; trim() keeps frame 0
and the latest W frames. flash_aggregator() forces SDPA's flash kernel inside the aggregator only: the camera head runs
in fp32 with autocast off (streamvggt.py:126), and the flash kernel takes only fp16 and bf16.

  python bench/streamvggt_step.py load-check <model.safetensors> <checks-dir>           CPU (S3)
  python bench/streamvggt_step.py check <model.safetensors> <clip.mp4> <checks-dir>    GPU, the bug checks
  python bench/streamvggt_step.py run <model.safetensors> <clip.mp4> <arm> <run-dir>   GPU, one timed run
  python bench/streamvggt_step.py metrics <G37-dir>                                     CPU, writes metrics.json
Exit 3 is a failed bug check.
"""
import contextlib, hashlib, json, math, re, sys, time
from pathlib import Path

import numpy as np
import torch

from cut3r_step import STRIDE, clip_frames, fail, sequence, weight_bytes, window

WIDTH, WARMUP, CHECK_FRAMES, CHECK_WINDOW = 518, 5, 12, 4
WINDOWS = (4, 9, 16, 32, 64)
ARMS = {"full-392-40": (392, None, True, 40), "full-392": (392, None, True, 200), "w50-392": (392, 50, True, 200),
        "full-294": (294, None, False, 200), **{f"w{w}-294": (294, w, False, 200) for w in WINDOWS}}
STEP0_REPEATS = {"full-392-40": 5, "full-392": 2, "w50-392": 2}
STEP1 = ("full-294", *(f"w{w}-294" for w in WINDOWS))
AUTHOR_HEADS, SERVING_HEADS = ("camera", "depth", "point"), ("camera", "point")
COMPARED = ("pts3d_in_other_view", "conf", "depth", "camera_pose")
DOWNLOADED = ("pts3d_in_other_view", "conf", "camera_pose")
TABLE7_MS = {1: 63, 5: 88, 10: 120, 20: 152, 30: 184, 40: 216}
TABLE8_FULL_MS, TABLE8_W50_MS = 733, 220
GPU_MIB, MARGIN_MIB, SERVING_PERIOD_S = 49_140, 2_048, 0.89


def load_model(weights, report, device):
    """torch.nn.Module's own strict load; the report also records the import (S1) and the torch build."""
    from safetensors.torch import load_file
    import streamvggt.models.streamvggt as module
    model = module.StreamVGGT()
    state = load_file(weights)
    try:
        keys = torch.nn.Module.load_state_dict(model, state, strict=True)
        missing, unexpected, error = list(keys.missing_keys), list(keys.unexpected_keys), None
    except RuntimeError as failure:
        own = set(model.state_dict())
        missing, unexpected, error = sorted(own - set(state)), sorted(set(state) - own), str(failure)[-4000:]
    result = {"weights": str(weights), "tensors": len(state), "values": sum(t.numel() for t in state.values()),
              "missing": missing, "unexpected": unexpected, "error": error, "module": module.__file__,
              "torch": torch.__version__}
    Path(report).write_text(json.dumps(result, indent=1))
    if missing or unexpected or error:
        fail(f"strict load failed: {len(missing)} missing, {len(unexpected)} unexpected, {error}")
    del state
    return model.to(device).eval()


@contextlib.contextmanager
def flash_aggregator(model):
    forward = model.aggregator.forward

    def flash_only(*args, **kwargs):
        with torch.backends.cuda.sdp_kernel(enable_flash=True, enable_math=False, enable_mem_efficient=False):
            return forward(*args, **kwargs)

    model.aggregator.forward = flash_only
    try:
        yield
    except RuntimeError as error:
        if "No available kernel" in str(error):
            fail(f"SDPA cannot run the aggregator on the flash kernel, a protocol difference: {error}")
        raise
    finally:
        del model.aggregator.forward


def new_state(model):
    return {"kv": [None] * model.aggregator.depth, "kv_camera": [None] * model.camera_head.trunk_depth}


def step(model, image, state, heads, between=None):
    """One frame [1, 1, 3, H, W] in [0, 1] for one user at batch 1. The authors' modules rewrite the cache lists they
    are given, so state is updated in place. `between`, a CUDA event, is recorded after the aggregator."""
    tokens, start, state["kv"] = model.aggregator(image, past_key_values=state["kv"], use_cache=True)
    if between is not None:
        between.record()
    out = {}
    with torch.cuda.amp.autocast(enabled=False):
        pose, state["kv_camera"] = model.camera_head(tokens, past_key_values_camera=state["kv_camera"], use_cache=True)
        out["camera_pose"] = pose[-1][:, 0, :]
        if "depth" in heads:
            depth, depth_conf = model.depth_head(tokens, images=image, patch_start_idx=start)
            out["depth"], out["depth_conf"] = depth[:, 0], depth_conf[:, 0]
        points, conf = model.point_head(tokens, images=image, patch_start_idx=start)
        out["pts3d_in_other_view"], out["conf"] = points[:, 0], conf[:, 0]
    return out


def trim(state, w):
    """Keeps frame 0 and the latest w frames: one slot per frame in the aggregator's cache, four in the camera head's
    (one per refinement iteration, camera_head.py:136-144)."""
    for cache, per_frame in ((state["kv"], 1), (state["kv_camera"], 4)):
        for layer, (k, v) in enumerate(cache):
            if k.shape[2] > per_frame * (1 + w):
                cache[layer] = tuple(torch.cat([t[:, :, :per_frame], t[:, :, -per_frame * w:]], 2) for t in (k, v))


def cache_bytes(state):
    return tuple(sum(t.nbytes for kv in state[key] if kv is not None for t in kv) for key in ("kv", "kv_camera"))


def pixels_at(frames, height):
    """uint8 [3, H, 518] per clip frame. 392: the clip resized as the authors' load_fn crop mode does (bicubic, width
    518; this clip needs no crop). 294: the server's 512x288 frame first (PIL bilinear, as in G38), then bicubic."""
    from PIL import Image

    def one(frame):
        if height == 294:
            frame = frame.resize((512, 288), Image.BILINEAR)
        resized = frame.resize((WIDTH, height), Image.BICUBIC)
        return torch.from_numpy(np.asarray(resized).copy()).permute(2, 0, 1).contiguous()

    return [one(frame) for frame in frames]


def to_image(pixels, device):
    """ToTensor's [0, 1] floats as [1, 1, 3, H, W]."""
    return pixels.to(device).float().div(255)[None, None]


def attention_ops(model, image, state, heads):
    """One profiled step: the attention ops it ran, and whether the aggregator's global attention (more than one query,
    keys longer than queries, so over the cache; the camera head has one query) ran on a flash kernel."""
    activities = [torch.profiler.ProfilerActivity.CPU]
    if torch.cuda.is_available():
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    with torch.profiler.profile(activities=activities, record_shapes=True) as profiler:
        out = step(model, image, state, heads)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    events = profiler.key_averages(group_by_input_shape=True)
    on_flash = [event.input_shapes[:2] for event in events if "flash" in event.key and len(event.input_shapes) > 1
                and len(event.input_shapes[0]) == 4 == len(event.input_shapes[1])
                and event.input_shapes[1][2] > event.input_shapes[0][2] > 1]
    found = {"ops": sorted({event.key for event in events if re.search(r"attention|fmha|flash", event.key, re.I)}),
             "global_attention_on_flash": bool(on_flash), "global_attention_shapes": on_flash}
    return out, found


def max_relative(ours, theirs, keys):
    """Per key, max |a - b| over the frames divided by max |b| over the frames."""
    result = {}
    for key in keys:
        a, b = torch.cat([o[key].float() for o in ours]), torch.cat([t[key].float() for t in theirs])
        result[key] = (a - b).abs().max().item() / max(b.abs().max().item(), 1e-30)
    return result


def window_failures(state, first, recent, w):
    found = []
    for layer, ((k, v), (k0, v0)) in enumerate(zip(state["kv"], first["kv"])):
        if k.shape[2] != 1 + w:
            found.append(f"layer {layer}: {k.shape[2]} slots")
        if not (torch.equal(k[:, :, 0], k0[:, :, 0]) and torch.equal(v[:, :, 0], v0[:, :, 0])):
            found.append(f"layer {layer}: slot 0 is not frame 0")
    k, v = state["kv"][0]
    if not (torch.equal(k[:, :, -w:], torch.stack([r[0] for r in recent], 2))
            and torch.equal(v[:, :, -w:], torch.stack([r[1] for r in recent], 2))):
        found.append("layer 0: the last W slots are not the latest W frames")
    for block, ((k, v), (k0, v0)) in enumerate(zip(state["kv_camera"], first["kv_camera"])):
        if k.shape[2] != 4 * (1 + w):
            found.append(f"camera block {block}: {k.shape[2]} entries")
        if not (torch.equal(k[:, :, :4], k0) and torch.equal(v[:, :, :4], v0)):
            found.append(f"camera block {block}: the first 4 entries are not frame 0's")
    return found


def window_check(model, images, w, heads):
    """trim() after every frame. Each trim must leave frame 0's slot first in every layer and 1 + W slots; layer 0's
    last W slots equal to the latest W frames' layer-0 keys and values computed alone (behind frame 0's cache only:
    layer 0's keys and values do not depend on the cache); the camera cache led by frame 0's 4 entries, 4 (1 + W) in
    all. The positive control keeps the latest 1 + W slots instead, dropping frame 0, and must fail."""
    state, layer0, trims = new_state(model), [], []
    for number, image in enumerate(images):
        step(model, image, state, heads)
        if number == 0:
            first = {key: list(value) for key, value in state.items()}
            layer0.append(tuple(t[:, :, 0] for t in first["kv"][0]))
        else:
            probe = list(first["kv"])
            model.aggregator(image, past_key_values=probe, use_cache=True)
            layer0.append(tuple(t[:, :, -1] for t in probe[0]))
        before = {key: list(value) for key, value in state.items()}
        trim(state, w)
        if state["kv"][0][0].shape[2] == before["kv"][0][0].shape[2]:
            continue
        dropped = {"kv": [tuple(t[:, :, -(1 + w):] for t in kv) for kv in before["kv"]],
                   "kv_camera": [tuple(t[:, :, -4 * (1 + w):] for t in kv) for kv in before["kv_camera"]]}
        trims.append({"frame": number + 1, "failures": window_failures(state, first, layer0[-w:], w),
                      "control_failures": window_failures(dropped, first, layer0[-w:], w)})
    return {"window": w, "frames": len(images), "trims": len(trims), "expected_trims": len(images) - 1 - w,
            "per_trim": trims, "ok": len(trims) == len(images) - 1 - w and all(
                not entry["failures"] and entry["control_failures"] for entry in trims)}


def check(weights, video, checks, device="cuda"):
    checks = Path(checks)
    model = load_model(weights, checks / "load_gpu.json", device)
    frames, order = clip_frames(video), sequence()[:CHECK_FRAMES]
    report, failures = {"clip_indices": order}, []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16), flash_aggregator(model):
        for height in (392, 294):
            name = f"{WIDTH}x{height}"
            pixels = pixels_at(frames, height)
            images = [to_image(pixels[index], device) for index in order]
            theirs = model.inference([{"img": image[0]} for image in images]).ress
            state = new_state(model)
            ours = [step(model, image, state, AUTHOR_HEADS) for image in images]
            entry = {"multiple_of_14": WIDTH % 14 == 0 and height % 14 == 0,
                     "max_relative": max_relative(ours, theirs, COMPARED),
                     "bitwise_equal": all(torch.equal(a[key], b[key]) for a, b in zip(ours, theirs) for key in COMPARED),
                     "shifted_by_one": max_relative(ours[1:], theirs[:-1], COMPARED)}
            _, entry["sdpa"] = attention_ops(model, images[-1], state, AUTHOR_HEADS)
            entry["window"] = window_check(model, images, CHECK_WINDOW, SERVING_HEADS)
            entry["finite"] = all(torch.isfinite(value).all().item() for o in ours for value in o.values())
            entry["conf_min"] = min(o["conf"].min().item() for o in ours)
            failures += [f"{name}: {what}" for what, ok in {
                "518 and the height are multiples of 14": entry["multiple_of_14"],
                "step against inference(), max relative <= 1e-4": max(entry["max_relative"].values()) <= 1e-4,
                "positive control: shifted by one frame >= 1e-2": max(entry["shifted_by_one"].values()) >= 1e-2,
                "global attention on the flash kernel": entry["sdpa"]["global_attention_on_flash"],
                "the window keeps frame 0 and the latest W frames; dropping frame 0 fails": entry["window"]["ok"],
                "no NaN or inf": entry["finite"], "conf >= 1": entry["conf_min"] >= 1}.items() if not ok]
            report[name] = entry
            del theirs, ours, state, images
    report["failures"] = failures
    (checks / "equivalence.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({key: report[key] for key in report if key != "clip_indices"})[:4000])
    if failures:
        fail(f"bug checks failed: {failures}")
    print("CHECKS_OK")


def run(weights, video, arm, run_dir):
    height, kept_window, author, count = ARMS[arm]
    heads = AUTHOR_HEADS if author else SERVING_HEADS
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    model = load_model(weights, run_dir / "load.json", "cuda")
    pixels, order = pixels_at(clip_frames(video), height), sequence(count)
    events = {name: torch.cuda.Event(enable_timing=True) for name in ("start", "between", "end", "trim_start", "trim_end")}
    rows, poses, points, kept, oom = [], [], [], [], None
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16), flash_aggregator(model):
        state = new_state(model)
        for index in order[:WARMUP - 1]:
            step(model, to_image(pixels[index], "cuda"), state, heads)
            if kept_window:
                trim(state, kept_window)
        attention = attention_ops(model, to_image(pixels[order[WARMUP - 1]], "cuda"), state, heads)[1]
        state = new_state(model)
        torch.cuda.synchronize()
        resident = torch.cuda.memory_allocated()
        with open(run_dir / "frames.jsonl", "w") as log:
            for number, index in enumerate(order, 1):
                torch.cuda.reset_peak_memory_stats()
                before = torch.cuda.memory_allocated()
                began = time.perf_counter()
                try:
                    image = to_image(pixels[index], "cuda")
                    events["start"].record()
                    out = step(model, image, state, heads, events["between"])
                    events["end"].record()
                    if kept_window:
                        events["trim_start"].record()
                        trim(state, kept_window)
                        events["trim_end"].record()
                    host = {key: out[key].cpu() for key in DOWNLOADED}
                except torch.cuda.OutOfMemoryError:
                    oom = number
                    break
                wall_ms = (time.perf_counter() - began) * 1000
                peak, reserved = torch.cuda.max_memory_allocated(), torch.cuda.memory_reserved()
                cache, camera_cache = cache_bytes(state)
                row = {"frame": number, "clip_index": index, "model_ms": events["start"].elapsed_time(events["end"]),
                       "aggregator_ms": events["start"].elapsed_time(events["between"]),
                       "trim_ms": events["trim_start"].elapsed_time(events["trim_end"]) if kept_window else None,
                       "wall_ms": wall_ms, "peak_alloc": peak, "reserved": reserved, "alloc_before": before,
                       "cache_bytes": cache, "camera_cache_bytes": camera_cache, "slots": state["kv"][0][0].shape[2],
                       "finite": all(torch.isfinite(value).all().item() for value in out.values()),
                       "conf_min": out["conf"].min().item()}
                log.write(json.dumps(row) + "\n")
                rows.append(row)
                poses.append(host["camera_pose"][0].numpy())
                points.append(host["pts3d_in_other_view"][0, ::STRIDE, ::STRIDE].numpy())
                if author:
                    kept.append(out)
                del out, image, host
        del state, kept
    torch.cuda.empty_cache()
    if rows:
        np.savez(run_dir / "outputs.npz", camera_pose=np.stack(poses), pts3d_in_other_view=np.stack(points))
    failures = [what for what, ok in {
        "a frame completed or an OOM ended the run": bool(rows) or oom is not None,
        "no NaN or inf": all(row["finite"] for row in rows),
        "conf >= 1": all(row["conf_min"] >= 1 for row in rows)}.items() if not ok]
    meta = {"arm": arm, "height": height, "width": WIDTH, "window": kept_window, "heads": heads,
            "outputs_kept_on_gpu": author, "frames_requested": count, "frames": len(rows), "oom_frame": oom,
            "warmup_frames": WARMUP, "clip_indices_sha256": hashlib.sha256(json.dumps(order).encode()).hexdigest(),
            "torch": torch.__version__, "cuda": torch.version.cuda, "device": torch.cuda.get_device_name(),
            "autocast": "bf16 over warm-up and every frame in one context, heads in fp32 (autocast off), inference_mode",
            "sdpa": "flash only inside the aggregator (sdp_kernel), the default selection in the camera head",
            "attention_ops_in_one_step": attention, "resident_after_warmup": resident,
            "weight_bytes": weight_bytes(model), "downloaded_per_frame": DOWNLOADED, "outputs_npz_stride": STRIDE,
            "checks": {"failures": failures}}
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    if failures:
        fail(f"{run_dir}: bug checks failed: {failures}")
    print("RUN_OK", f"oom at frame {oom}" if oom else "")


def fit(frames, values):
    """Least-squares line value = slope * frame + intercept, and its R^2."""
    x, y = np.asarray(frames, float), np.asarray(values, float)
    slope, intercept = np.polyfit(x, y, 1)
    residual = y - (slope * x + intercept)
    return {"slope": float(slope), "intercept": float(intercept),
            "r2": float(1 - (residual ** 2).sum() / ((y - y.mean()) ** 2).sum())}


def at(line, frame):
    return line["slope"] * frame + line["intercept"]


def spread(values):
    values = list(values)
    return [min(values), max(values)] if values else None


def load_runs(out):
    runs = {}
    for path in sorted(out.glob("*_r*/meta.json")):
        arm, repeat = path.parent.name.rsplit("_r", 1)
        if arm in ARMS and (path.parent / "frames.jsonl").exists():
            meta = json.loads(path.read_text())
            rows = [json.loads(line) for line in (path.parent / "frames.jsonl").read_text().splitlines()]
            runs.setdefault(arm, {})[repeat] = {"rows": rows, "meta": meta, "dir": path.parent}
    return runs


def series(run, key, first=1, last=None):
    rows = window(run["rows"], first, last or len(run["rows"]))
    return [row["frame"] for row in rows], [row[key] for row in rows]


def step0(runs):
    full40, full = runs.get("full-392-40", {}), runs.get("full-392", {})
    early_oom = {f"{arm}_r{rep}": run["meta"]["oom_frame"] for arm, reps in (("full-392-40", full40), ("full-392", full))
                 for rep, run in reps.items() if len(run["rows"]) < 40}
    r1, r2, r3 = {}, {}, {}
    for rep, run in sorted(full40.items()):
        if len(run["rows"]) < 40:
            continue
        frames, peaks = series(run, "peak_alloc", 1, 40)
        r1[rep] = fit(frames, [peak / 1e9 for peak in peaks])["slope"]
        line = fit(*series(run, "model_ms", 5, 40))
        r2[rep] = {frame: {"fit_ms": at(line, frame), "bound_ms": 2.5 * TABLE7_MS[frame],
                           "ratio_to_table7": at(line, frame) / TABLE7_MS[frame]} for frame in (1, 10, 40)}
    for rep, run in sorted(full.items()):
        if len(run["rows"]) < 40:
            continue
        line = fit(*series(run, "model_ms", 5))
        r3[rep] = {**line, "last_frame": len(run["rows"]), "fit_40_over_1": at(line, 40) / at(line, 1)}
    complete = all(str(rep) in runs.get(arm, {}) for arm, repeats in STEP0_REPEATS.items()
                   for rep in range(1, repeats + 1))
    holds = {
        "R1": len(r1) == 5 and all(0.09 <= slope <= 0.14 for slope in r1.values()),
        "R2": len(r2) == 5 and all(v["fit_ms"] <= v["bound_ms"] for rep in r2.values() for v in rep.values()),
        "R3": len(r3) == 2 and all(v["r2"] >= 0.95 and v["slope"] <= 9.8 and 2.3 <= v["fit_40_over_1"] <= 5.1
                                   for v in r3.values())}
    if early_oom:
        holds = dict.fromkeys(holds, False)
    criteria = {
        "R1": {"per_repeat": r1, "range": spread(r1.values()), "holds": holds["R1"],
               "threshold": "peak allocated (GB) against frame, frames 1-40, slope in 0.09-0.14 GB/frame"},
        "R2": {"per_repeat": r2, "holds": holds["R2"],
               "range": {frame: spread(v[frame]["fit_ms"] for v in r2.values()) for frame in (1, 10, 40)},
               "below_0.8x_table7": sorted({rep for rep, v in r2.items() for p in v.values() if p["ratio_to_table7"] < 0.8}),
               "threshold": "model time fit on frames 5-40, at frames 1, 10 and 40 <= 2.5 x table 7 (63, 120, 216 ms)"},
        "R3": {"per_repeat": r3, "holds": holds["R3"],
               "range": {key: spread(v[key] for v in r3.values()) for key in ("r2", "slope", "fit_40_over_1")},
               "threshold": "model time fit on frames 5-last: R^2 >= 0.95, slope <= 9.8 ms/frame, t(40)/t(1) in 2.3-5.1"}}
    reported = {}
    for rep, run in sorted(full40.items()):
        rows, resident = run["rows"], run["meta"]["resident_after_warmup"]
        if not rows:
            continue
        last = rows[min(40, len(rows)) - 1]
        reported[f"full-392-40 r{rep}"] = {
            "resident_after_warmup_gb": resident / 1e9, "peak_frame_40_gb": last["peak_alloc"] / 1e9,
            "peak_minus_resident_frame_40_gb": (last["peak_alloc"] - resident) / 1e9,
            "cache_bytes_frame_40": last["cache_bytes"] + last["camera_cache_bytes"],
            "cache_bytes_per_frame": float(np.median(np.diff([row["cache_bytes"] for row in rows]))),
            "camera_cache_bytes_per_frame": float(np.median(np.diff([row["camera_cache_bytes"] for row in rows]))),
            "model_ms_against_table7": {frame: rows[frame - 1]["model_ms"] / ms for frame, ms in TABLE7_MS.items()
                                        if frame <= len(rows)},
            "aggregator_ms_against_table7": {frame: rows[frame - 1]["aggregator_ms"] / ms
                                             for frame, ms in TABLE7_MS.items() if frame <= len(rows)}}
    for arm, table8 in (("full-392", TABLE8_FULL_MS), ("w50-392", TABLE8_W50_MS)):
        for rep, run in sorted(runs.get(arm, {}).items()):
            rows, resident = run["rows"], run["meta"]["resident_after_warmup"]
            if not rows:
                continue
            reported[f"{arm} r{rep}"] = {
                "frames": len(rows), "oom_frame": run["meta"]["oom_frame"],
                "last_frame_model_ms": rows[-1]["model_ms"], "last_frame_aggregator_ms": rows[-1]["aggregator_ms"],
                "frame_200_against_table8": rows[-1]["model_ms"] / table8 if len(rows) == 200 else None,
                "peak_max_gb": max(row["peak_alloc"] for row in rows) / 1e9,
                "peak_minus_resident_last_gb": (rows[-1]["peak_alloc"] - resident) / 1e9}
    return {"R": criteria, "early_oom": early_oom, "complete": complete,
            "reproduced": complete and all(holds.values()), "reported": reported}


def step1(runs, out):
    full = runs.get("full-294", {})
    lines = {rep: fit(*series(run, "model_ms", 5)) for rep, run in sorted(full.items()) if len(run["rows"]) >= 40}
    result = {"full-294 fit, frames 5-last": lines}
    result["largest cache length c with fit t(c) <= 900 ms"] = {
        rep: ">= 200 (bound)" if at(line, 200) <= 900 else math.floor((900 - line["intercept"]) / line["slope"])
        for rep, line in lines.items()}
    per_w = {}
    for w in WINDOWS:
        arm = f"w{w}-294"
        for rep, run in sorted(runs.get(arm, {}).items()):
            rows, meta = run["rows"], run["meta"]
            if not rows:
                continue
            last = rows[-1]
            entry = {"frames": len(rows), "oom_frame": meta["oom_frame"],
                     "t_ms": float(np.median([r["model_ms"] for r in window(rows, 100, 200)])),
                     "aggregator_ms": float(np.median([r["aggregator_ms"] for r in window(rows, 100, 200)])),
                     "wall_ms": float(np.median([r["wall_ms"] for r in window(rows, 100, 200)])),
                     "trim_ms": float(np.median([r["trim_ms"] for r in window(rows, 100, 200)])),
                     "c_bytes": last["cache_bytes"] + last["camera_cache_bytes"],
                     "c_registered_bytes": (1 + w) * (76_873_728 + 262_144),
                     "resident_after_warmup": meta["resident_after_warmup"],
                     "transient_max": max(r["peak_alloc"] - r["alloc_before"] for r in rows)}
            if rep in lines:
                entry["P4 t / full-294 fit at W+2 - 1"] = entry["t_ms"] / at(lines[rep], w + 2) - 1
            if rep in full:
                reference = full[rep]["rows"]
                entry["A/A frames 1-W+1, median model time ratio to full-294"] = float(np.median(
                    [a["model_ms"] / b["model_ms"] for a, b in zip(window(rows, 1, w + 1), window(reference, 1, w + 1))]))
                ours, theirs = (np.load(directory / "outputs.npz") for directory in (run["dir"], full[rep]["dir"]))
                count = min(len(ours["camera_pose"]), len(theirs["camera_pose"]))
                a, b = ours["pts3d_in_other_view"][40:count], theirs["pts3d_in_other_view"][40:count]
                gap = np.linalg.norm(a - b, axis=-1) / np.maximum(np.linalg.norm(b, axis=-1), 1e-30)
                moved = np.linalg.norm(ours["camera_pose"][40:count, :3] - theirs["camera_pose"][40:count, :3], axis=1)
                entry["outputs against full-294, frames 41-200"] = {
                    "pts3d_rel_median": float(np.median(gap)), "translation_gap_median": float(np.median(moved)),
                    "translation_gap_max": float(moved.max())}
            free = GPU_MIB * 2 ** 20 - entry["resident_after_warmup"] - entry["transient_max"] - MARGIN_MIB * 2 ** 20
            entry["P6 N_c"] = math.floor(SERVING_PERIOD_S / (entry["wall_ms"] / 1000))
            entry["P6 N_m"] = math.floor(free / entry["c_bytes"])
            per_w.setdefault(w, {})[rep] = entry
    result["windows"] = per_w
    means = {w: float(np.mean([entry["t_ms"] for entry in reps.values()])) for w, reps in per_w.items()}
    if len(means) >= 2:
        result["P5 t(W) = a + b (W + 2)"] = fit([w + 2 for w in means], list(means.values()))
    result["P6 some W with N_m < N_c"] = any(entry["P6 N_m"] < entry["P6 N_c"]
                                             for reps in per_w.values() for entry in reps.values())
    result["complete"] = all(rep in runs.get(arm, {}) for arm in STEP1 for rep in ("1", "2"))
    return result


def metrics(out):
    out = Path(out)
    runs = load_runs(out)
    contamination = {f"{arm}_r{rep}": run["meta"].get("host", {}).get("foreign_procs")
                     for arm, reps in runs.items() for rep, run in reps.items()
                     if run["meta"].get("host", {}).get("contaminated")}
    first = step0(runs)
    result = {"step0": first, "step0_complete": first["complete"], "step0_reproduced": first["reproduced"],
              "step1": step1(runs, out), "contaminated_runs": contamination,
              "runs": {f"{arm}_r{rep}": {"frames": len(run["rows"]), "oom_frame": run["meta"]["oom_frame"],
                                         "weight_bytes": run["meta"]["weight_bytes"],
                                         "reserved_max_gb": max(row["reserved"] for row in run["rows"]) / 1e9
                                         if run["rows"] else None,
                                         "attention": run["meta"]["attention_ops_in_one_step"]}
                       for arm, reps in runs.items() for rep, run in reps.items()}}
    result["step1_complete"] = result["step1"]["complete"]
    (out / "metrics.json").write_text(json.dumps(result, indent=1))
    for name, entry in first["R"].items():
        print(name, "holds" if entry["holds"] else "does not hold", json.dumps(entry))
    print("early OOM:", json.dumps(first["early_oom"]), "step 0 complete:", first["complete"],
          "reproduced:", first["reproduced"])
    for name, value in first["reported"].items():
        print(name, json.dumps(value))
    for name, value in result["step1"].items():
        print(name, json.dumps(value))
    print("reserved max GB:", json.dumps({name: run["reserved_max_gb"] for name, run in result["runs"].items()}))
    print("contaminated:", json.dumps(contamination))


if __name__ == "__main__":
    command, args = sys.argv[1], sys.argv[2:]
    if command == "load-check":
        weights, checks = args
        began = time.time()
        load_model(weights, Path(checks) / "load_cpu.json", "cpu")
        print(json.dumps({"torch": torch.__version__, "seconds": time.time() - began}))
        print("LOAD_OK")
    elif command == "check":
        check(*args)
    elif command == "run":
        run(*args)
    elif command == "metrics":
        metrics(*args)
    else:
        sys.exit(__doc__)
