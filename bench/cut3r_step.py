"""CUT3R/TTT3R per-user step for G38 (experiments/stateful-recon/run_G38_cut3r-step0.sh), run in the recon image
with third_party/TTT3R/src (edd6d8c) as the only model code on PYTHONPATH.

The model is the authors' ARCroco3DStereo, built from the configuration string stored in cut3r_512_dpt_4_64.pth with
the two edits their load_model makes (model.py:78-87), and loaded strictly from the state_dict convert-weights writes.
The original checkpoint is read only by convert-weights, through an unpickler that admits OrderedDict and
_rebuild_tensor_v2 and nothing else. step() is one frame of forward_recurrent_lighter (model.py:1180-1286) for one
user: the caller keeps the state, the outputs stay on the GPU, return_attn is a parameter (the authors pass True).

  python bench/cut3r_step.py convert-weights <cut3r.pth> <out.state_dict.pt> <checks-dir>   CPU, needs no TTT3R code
  python bench/cut3r_step.py load-check <state_dict.pt> <checks-dir>                         CPU
  python bench/cut3r_step.py check <state_dict.pt> <clip.mp4> <checks-dir>                   GPU, the bug checks
  python bench/cut3r_step.py run <state_dict.pt> <clip.mp4> <arm> <run-dir>                  GPU, one timed run
  python bench/cut3r_step.py metrics <G38-dir>                                               CPU, writes metrics.json
Exit 3 is a failed bug check.
"""
import contextlib, hashlib, io, json, math, pickle, re, sys, time, types
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

ARMS = {"cut3r-384-sdpa": (384, 512, "cut3r", False), "cut3r-384": (384, 512, "cut3r", True),
        "ttt3r-384": (384, 512, "ttt3r", True), "cut3r-288": (288, 512, "cut3r", True),
        "ttt3r-288": (288, 512, "ttt3r", True), "cut3r-288-sdpa": (288, 512, "cut3r", False)}
STEP0, STEP1 = ("cut3r-384-sdpa", "cut3r-384", "ttt3r-384"), ("cut3r-288", "ttt3r-288", "cut3r-288-sdpa")
CLIP_FRAMES, FRAMES, WARMUP, CHECK_FRAMES, STRIDE = 64, 200, 5, 12, 8
STATE_BYTES = 3_932_160
COMPARED = ("pts3d_in_self_view", "pts3d_in_other_view", "conf", "camera_pose")
DOWNLOADED = ("pts3d_in_self_view", "conf_self", "camera_pose")
KEY_SHAPES = {"pose_retriever.mem": [1, 256, 1536], "register_tokens.weight": [768, 1024], "pose_token": [1, 1, 768],
              "patch_embed.proj.weight": [1024, 3, 16, 16]}
PUBLISHED_MS = {"StreamVGGT v2 table 7, CUT3R": 101.0, "CUT3R table 4": 59.0, "TTT3R 20 FPS": 50.0}


def fail(message):
    print(message, file=sys.stderr)
    sys.exit(3)


class _Inert:
    """Stands in for the checkpoint's non-tensor globals: omegaconf's args, typing.Any, dict, defaultdict."""

    def __new__(cls, *args, **kwargs):
        return object.__new__(cls)

    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        pass

    def __setitem__(self, key, value):
        pass


def restricted_pickle():
    import collections, torch._utils
    allowed = {("collections", "OrderedDict"): collections.OrderedDict,
               ("torch._utils", "_rebuild_tensor_v2"): torch._utils._rebuild_tensor_v2}
    inert = {("typing", "Any"), ("__builtin__", "dict"), ("builtins", "dict"), ("collections", "defaultdict")}

    class Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if (module, name) in allowed:
                return allowed[module, name]
            if (module, name) in inert or module == "omegaconf" or module.startswith("omegaconf."):
                return _Inert
            raise pickle.UnpicklingError(f"refused global {module}.{name}")

    module = types.ModuleType("restricted_pickle")
    module.Unpickler = Unpickler
    return module


def convert_weights(source, target, checks):
    checkpoint = torch.load(source, map_location="cpu", pickle_module=restricted_pickle(), weights_only=False)
    state = OrderedDict((key[len("module."):] if key.startswith("module.") else key, value)
                        for key, value in checkpoint["model"].items())
    torch.save(state, target)
    loaded = torch.load(target, map_location="cpu", weights_only=True, mmap=True)
    storages = {tensor.untyped_storage().data_ptr(): tensor.untyped_storage().nbytes() for tensor in loaded.values()}
    result = {"source": str(source), "target": str(target), "checkpoint_keys": sorted(checkpoint),
              "source_tensors": len(checkpoint["model"]), "tensors": len(loaded), "storages": len(storages),
              "values": sum(storages.values()) // 4, "values_counted_per_tensor": sum(t.numel() for t in loaded.values()),
              "dtypes": sorted({str(tensor.dtype) for tensor in loaded.values()}),
              "key_shapes": {key: list(loaded[key].shape) if key in loaded else None for key in KEY_SHAPES},
              "equal_to_source": loaded.keys() == state.keys() and all(torch.equal(loaded[k], state[k]) for k in state)}
    failures = [name for name, ok in {
        "1,248 tensors": result["tensors"] == result["source_tensors"] == 1248,
        "793.3M values": round(result["values"] / 1e6, 1) == 793.3,
        "the four key shapes": result["key_shapes"] == KEY_SHAPES,
        "fp32 only": result["dtypes"] == ["torch.float32"],
        "weights_only reload equals the source": result["equal_to_source"]}.items() if not ok]
    result["failures"] = failures
    (Path(checks) / "convert.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result))
    if failures:
        fail(f"conversion checks failed: {failures}")
    print("CONVERT_OK")


def weight_bytes(model):
    """Bytes of the state_dict's distinct storages: DPT's scratch.layer_rn holds layer1_rn..layer4_rn again
    (croco/models/dpt_block.py:72-79), so summing per key counts those weights twice."""
    return sum({t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in model.state_dict().values()}.values())


def import_ttt3r():
    """dust3r.model and dust3r.inference, and whether RoPE2D is bound to curope's compiled kernel (pos_embed.py:116-124
    prints a warning and falls back to a PyTorch RoPE that breaks on the pose token's position -1)."""
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        import dust3r.model, dust3r.inference
    pos_embed, curope2d = sys.modules["models.pos_embed"], sys.modules.get("models.curope.curope2d")
    kernels = getattr(curope2d, "_kernels", None)
    binding = {"printed_on_import": printed.getvalue()[-2000:],
               "fallback_warning": "cannot find cuda-compiled version of RoPE2D" in printed.getvalue(),
               "rope2d": f"{pos_embed.RoPE2D.__module__}.{pos_embed.RoPE2D.__qualname__}",
               "kernels": getattr(kernels, "__file__", None), "rope_2d": type(getattr(kernels, "rope_2d", None)).__name__}
    binding["ok"] = (not binding["fallback_warning"] and curope2d is not None and pos_embed.RoPE2D is curope2d.cuRoPE2D
                     and str(binding["kernels"]).endswith(".so") and binding["rope_2d"] == "builtin_function_or_method")
    return sys.modules["dust3r.model"], sys.modules["dust3r.inference"], binding


def build_model(model_module):
    inf = float("inf")
    # the checkpoint's args.model string as load_model rewrites it, passed as arguments instead of eval'd
    config = model_module.ARCroco3DStereoConfig(
        freeze="encoder", state_size=768, state_pe="2d", pos_embed="RoPE100", rgb_head=True, pose_head=True,
        patch_embed_cls="PatchEmbedDust3R", img_size=(512, 512), head_type="dpt", output_mode="pts3d+pose",
        depth_mode=("exp", -inf, inf), conf_mode=("exp", 1, inf), pose_mode=("exp", -inf, inf), enc_embed_dim=1024,
        enc_depth=24, enc_num_heads=16, dec_embed_dim=768, dec_depth=12, dec_num_heads=12, landscape_only=False)
    return model_module.ARCroco3DStereo(config)


def load_strict(model, path, report):
    """nn.Module's own strict load: ARCroco3DStereo.load_state_dict (model.py:395-427) drops bad keys silently."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    try:
        keys = torch.nn.Module.load_state_dict(model, state, strict=True)
        missing, unexpected, error = list(keys.missing_keys), list(keys.unexpected_keys), None
    except RuntimeError as failure:
        own = set(model.state_dict())
        missing, unexpected, error = sorted(own - set(state)), sorted(set(state) - own), str(failure)[-4000:]
    result = {"weights": str(path), "tensors": len(state), "missing": missing, "unexpected": unexpected, "error": error}
    Path(report).write_text(json.dumps(result, indent=1))
    if missing or unexpected or error:
        fail(f"strict load failed: {len(missing)} missing, {len(unexpected)} unexpected, {error}")
    return model


def load_model(weights, report, device):
    model_module, inference, binding = import_ttt3r()
    if not binding["ok"]:
        fail(f"RoPE2D is not curope's CUDA kernel: {binding}")
    model = load_strict(build_model(model_module), weights, report)
    return model.to(device).eval(), inference, binding


def step(model, image, true_shape, state, rule, return_attn):
    """One frame for one user at batch 1; state is None before the first frame. Returns the head's outputs and the
    next state. The authors' to_cpu and reset are left out; everything else follows model.py:1180-1286 op for op."""
    from einops import rearrange
    if rule not in ("cut3r", "ttt3r") or (rule == "ttt3r" and not return_attn):
        raise ValueError(f"rule {rule} with return_attn={return_attn}")
    feat, pos, _ = model._encode_image(image, true_shape)
    feat = feat[-1]
    if state is None:
        state_feat, state_pos = model._init_state(feat, pos)
        mem = model.pose_retriever.mem.expand(feat.shape[0], -1, -1)
    else:
        state_feat, state_pos, mem = state["state_feat"], state["state_pos"], state["mem"]
    global_feat = model._get_img_level_feat(feat)
    pose_feat = (model.pose_token.expand(feat.shape[0], -1, -1) if state is None
                 else model.pose_retriever.inquire(global_feat, mem))
    pose_pos = -torch.ones(feat.shape[0], 1, 2, device=feat.device, dtype=pos.dtype)
    new_state_feat, dec, _, cross_attn_state, _, _ = model._recurrent_rollout(
        state_feat, state_pos, feat, pos, pose_feat, pose_pos, None, return_attn=return_attn)
    new_mem = model.pose_retriever.update_mem(mem, global_feat, dec[-1][:, 0:1])
    depth = model.dec_depth
    res = model._downstream_head([dec[0].float(), dec[depth * 2 // 4][:, 1:].float(), dec[depth * 3 // 4][:, 1:].float(),
                                  dec[depth].float()], true_shape, pos=pos)
    update = torch.ones(feat.shape[0], 1, 1, device=feat.device)
    if state is None or rule == "cut3r":
        gate = update
    else:
        logits = rearrange(torch.cat(cross_attn_state, dim=0), "l h nstate nimg -> 1 nstate nimg (l h)")
        gate = update * torch.sigmoid(logits.mean(dim=(-1, -2)))[..., None] * 1.0
    state_feat = new_state_feat * gate + state_feat * (1 - gate)
    mem = new_mem * update + mem * (1 - update)
    return res, {"state_feat": state_feat, "state_pos": state_pos, "mem": mem}


def clip_frames(video):
    import imageio.v2 as iio
    from PIL import Image
    frames = [Image.fromarray(array).convert("RGB") for array in iio.get_reader(video)]
    if len(frames) != CLIP_FRAMES:
        fail(f"{video} has {len(frames)} frames, not {CLIP_FRAMES}")
    return frames


def sequence(count=FRAMES):
    """The clip played back and forth, 0..63, 62..1, 2..63, 62..1, ..., cut at count frames (G37's and G38's)."""
    order = list(range(CLIP_FRAMES))
    while len(order) < count:
        order += list(range(CLIP_FRAMES - 2, 0, -1)) + list(range(2, CLIP_FRAMES))
    return order[:count]


def resized(frames, height, width):
    """uint8 [3, H, W] per clip frame, resized like the server's 512x288 frames (bench/live_server.py)."""
    from PIL import Image
    return [torch.from_numpy(np.asarray(frame.resize((width, height), Image.BILINEAR)).copy()).permute(2, 0, 1).contiguous()
            for frame in frames]


def normalized(pixels):
    """ToTensor then Normalize(0.5, 0.5), as dust3r/utils/image.py feeds the model: [1, 3, H, W] in [-1, 1]."""
    return pixels.float().div(255).sub(0.5).div(0.5)[None]


def authors_view(image, index):
    """One view as demo.py's prepare_input builds it for images only, never reset."""
    height, width = image.shape[-2:]
    return {"img": image, "ray_map": torch.full((1, 6, height, width), torch.nan),
            "true_shape": torch.from_numpy(np.int32([[height, width]])), "idx": index, "instance": str(index),
            "camera_pose": torch.eye(4)[None], "img_mask": torch.tensor(True).unsqueeze(0),
            "ray_mask": torch.tensor(False).unsqueeze(0), "update": torch.tensor(True).unsqueeze(0),
            "reset": torch.tensor(False).unsqueeze(0)}


def run_frames(model, images, true_shape, rule, return_attn):
    state, outputs = None, []
    for image in images:
        res, state = step(model, image, true_shape, state, rule, return_attn)
        outputs.append({key: value.cpu() for key, value in res.items()})
    return outputs


def max_relative(ours, theirs, frames):
    """Per compared output, max |a - b| over the frames divided by max |b| over the frames."""
    result = {}
    for key in COMPARED:
        a, b = torch.cat([ours[i][key] for i in frames]), torch.cat([theirs[i][key] for i in frames])
        result[key] = (a - b).abs().max().item() / max(b.abs().max().item(), 1e-30)
    return result


def path_difference(points, reference_points, poses, reference_poses):
    """The sdpa path's tolerance quantities. points [F, H, W, 3]; poses [F, 7] as (t, qw, qx, qy, qz)."""
    points, reference_points = np.asarray(points, np.float64), np.asarray(reference_points, np.float64)
    poses, reference_poses = np.asarray(poses, np.float64), np.asarray(reference_poses, np.float64)
    gap = (np.linalg.norm(points - reference_points, axis=-1)
           / np.maximum(np.linalg.norm(reference_points, axis=-1), 1e-30)).ravel()
    translations = reference_poses[:, :3]
    extent = float(np.linalg.norm(translations.max(0) - translations.min(0)))
    q = poses[:, 3:] / np.linalg.norm(poses[:, 3:], axis=1, keepdims=True)
    r = reference_poses[:, 3:] / np.linalg.norm(reference_poses[:, 3:], axis=1, keepdims=True)
    chord = np.minimum(np.linalg.norm(q - r, axis=1), np.linalg.norm(q + r, axis=1))
    # 4 asin(chord / 2) is the rotation angle; acos of the dot product loses it below about 0.1 degree in fp32
    angles = np.degrees(4 * np.arcsin(np.clip(chord / 2, 0, 1)))
    result = {"pts3d_self_rel_median": float(np.median(gap)), "pts3d_self_rel_p99": float(np.quantile(gap, 0.99)),
              "translation_gap_max": float(np.linalg.norm(poses[:, :3] - translations, axis=1).max()),
              "trajectory_extent": extent, "rotation_gap_max_deg": float(angles.max())}
    result["within"] = (result["pts3d_self_rel_median"] <= 1e-3 and result["pts3d_self_rel_p99"] <= 1e-2
                        and result["translation_gap_max"] <= 1e-3 * extent and result["rotation_gap_max_deg"] <= 0.1)
    return result


def check(weights, video, checks, device="cuda"):
    checks = Path(checks)
    model, inference, binding = load_model(weights, checks / "load_gpu.json", device)
    (checks / "curope.json").write_text(json.dumps(binding, indent=1))
    frames, order = clip_frames(video), sequence()[:CHECK_FRAMES]
    report, failures = {"clip_indices": order}, []
    for height, width in ((384, 512), (288, 512)):
        pixels = resized(frames, height, width)
        images = [normalized(pixels[index].to(device)) for index in order]
        true_shape = torch.tensor([[height, width]], dtype=torch.int32, device=device)
        out = {}
        with torch.no_grad(), torch.cuda.amp.autocast(enabled=False):
            for rule in ("cut3r", "ttt3r"):
                model.config.model_update_type = rule
                result, _ = inference.inference_recurrent_lighter(
                    [authors_view(image, index) for index, image in enumerate(images)], model, device, verbose=False)
                out[f"authors-{rule}"] = result["pred"]
                out[rule] = run_frames(model, images, true_shape, rule, True)
            out["sdpa"] = run_frames(model, images, true_shape, "cut3r", False)
        every, name = range(CHECK_FRAMES), f"{width}x{height}"
        entry = {rule: {"max_relative": max_relative(out[rule], out[f"authors-{rule}"], every),
                        "bitwise_equal": all(torch.equal(a[key], b[key]) for a, b in zip(out[rule], out[f"authors-{rule}"])
                                             for key in COMPARED)} for rule in ("cut3r", "ttt3r")}
        entry["rules_from_frame_3"] = max_relative(out["ttt3r"], out["cut3r"], range(2, CHECK_FRAMES))
        entry["rules_per_frame"] = [max(max_relative(out["ttt3r"], out["cut3r"], [i]).values()) for i in every]
        shifted = [out["cut3r"][i + 1] for i in range(CHECK_FRAMES - 1)]
        entry["shifted_by_one"] = max_relative(shifted, out["authors-cut3r"], range(CHECK_FRAMES - 1))
        reference = out["authors-cut3r"]
        entry["sdpa"] = path_difference(np.concatenate([o["pts3d_in_self_view"].numpy() for o in out["sdpa"]]),
                                        np.concatenate([o["pts3d_in_self_view"].numpy() for o in reference]),
                                        np.concatenate([o["camera_pose"].numpy() for o in out["sdpa"]]),
                                        np.concatenate([o["camera_pose"].numpy() for o in reference]))
        ours = [o for path in ("cut3r", "ttt3r", "sdpa") for o in out[path]]
        entry["finite"] = all(torch.isfinite(value).all().item() for o in ours for value in o.values())
        entry["conf_min"] = min(min(o["conf"].min().item(), o["conf_self"].min().item()) for o in ours)
        failures += [f"{name}: {what}" for what, ok in {
            "step against inference_recurrent_lighter, cut3r, max relative <= 1e-5":
                max(entry["cut3r"]["max_relative"].values()) <= 1e-5,
            "step against inference_recurrent_lighter, ttt3r, max relative <= 1e-5":
                max(entry["ttt3r"]["max_relative"].values()) <= 1e-5,
            "positive control: cut3r against ttt3r from frame 3 >= 1e-3": max(entry["rules_from_frame_3"].values()) >= 1e-3,
            "positive control: shifted by one frame >= 1e-2": max(entry["shifted_by_one"].values()) >= 1e-2,
            "sdpa path within its tolerance": entry["sdpa"]["within"],
            "no NaN or inf": entry["finite"], "conf >= 1": entry["conf_min"] >= 1}.items() if not ok]
        report[name] = entry
        del out, images
        torch.cuda.empty_cache()
    report["failures"] = failures
    (checks / "equivalence.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({key: report[key] for key in report if key != "clip_indices"})[:4000])
    if failures:
        fail(f"bug checks failed: {failures}")
    print("CHECKS_OK")


def run(weights, video, arm, run_dir):
    height, width, rule, return_attn = ARMS[arm]
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    model, _, binding = load_model(weights, run_dir / "load.json", "cuda")
    model.config.model_update_type = rule
    pixels, order = resized(clip_frames(video), height, width), sequence()
    true_shape = torch.tensor([[height, width]], dtype=torch.int32, device="cuda")
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    rows, poses, points = [], [], []
    with torch.no_grad(), torch.cuda.amp.autocast(enabled=False):
        state = None
        for index in order[:WARMUP - 1]:
            _, state = step(model, normalized(pixels[index].cuda()), true_shape, state, rule, return_attn)
        activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        with torch.profiler.profile(activities=activities) as profiler:
            res, state = step(model, normalized(pixels[order[WARMUP - 1]].cuda()), true_shape, state, rule, return_attn)
            torch.cuda.synchronize()
        attention = sorted({event.key for event in profiler.key_averages()
                            if re.search(r"attention|fmha|flash", event.key, re.IGNORECASE)})
        heads = sorted(res)
        del res, profiler
        state = None
        torch.cuda.synchronize()
        with open(run_dir / "frames.jsonl", "w") as log:
            for number, index in enumerate(order, 1):
                torch.cuda.reset_peak_memory_stats()
                before = torch.cuda.memory_allocated()
                began = time.perf_counter()
                image = normalized(pixels[index].cuda())
                start.record()
                res, state = step(model, image, true_shape, state, rule, return_attn)
                end.record()
                host = {key: res[key].cpu() for key in DOWNLOADED}
                wall_ms = (time.perf_counter() - began) * 1000
                peak, reserved = torch.cuda.max_memory_allocated(), torch.cuda.memory_reserved()
                row = {"frame": number, "clip_index": index, "model_ms": start.elapsed_time(end), "wall_ms": wall_ms,
                       "peak_alloc": peak, "reserved": reserved, "alloc_before": before,
                       "state_bytes": state["state_feat"].nbytes + state["mem"].nbytes,
                       "finite": all(torch.isfinite(value).all().item() for value in res.values()),
                       "conf_min": min(res["conf"].min().item(), res["conf_self"].min().item())}
                log.write(json.dumps(row) + "\n")
                rows.append(row)
                poses.append(host["camera_pose"][0].numpy())
                points.append(host["pts3d_in_self_view"][0, ::STRIDE, ::STRIDE].numpy())
                del res, image, host
    np.savez(run_dir / "outputs.npz", camera_pose=np.stack(poses), pts3d_in_self_view=np.stack(points))
    peaks = [row["peak_alloc"] for row in rows]
    flatness = float(np.median(peaks[189:200]) / np.median(peaks[9:20]))
    failures = [what for what, ok in {
        "no NaN or inf": all(row["finite"] for row in rows), "conf >= 1": min(row["conf_min"] for row in rows) >= 1,
        f"state exactly {STATE_BYTES} B": all(row["state_bytes"] == STATE_BYTES for row in rows),
        "peak memory flatness <= 1.05": flatness <= 1.05,
        "peak allocated <= 8 GB at 512x384": height != 384 or max(peaks) <= 8e9}.items() if not ok]
    meta = {"arm": arm, "height": height, "width": width, "rule": rule, "return_attn": return_attn,
            "frames": len(rows), "warmup_frames": WARMUP, "clip_indices_sha256": hashlib.sha256(
                json.dumps(order).encode()).hexdigest(), "torch": torch.__version__, "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(), "curope": binding,
            "tf32": {"matmul": torch.backends.cuda.matmul.allow_tf32, "cudnn": torch.backends.cudnn.allow_tf32},
            "autocast": "disabled for the whole run, fp32 (inference_recurrent_lighter's setting)",
            "outputs": heads, "attention_ops_in_one_step": attention,
            "weight_bytes": weight_bytes(model),
            "downloaded_per_frame": DOWNLOADED, "outputs_npz_stride": STRIDE,
            "checks": {"failures": failures, "peak_memory_flatness": flatness, "peak_alloc_max": max(peaks)}}
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    if failures:
        fail(f"{run_dir}: bug checks failed: {failures}")
    print("RUN_OK")


def window(values, first, last):
    """The 1-based frames first..last inclusive."""
    return values[first - 1:last]


def run_numbers(run):
    rows = [json.loads(line) for line in (run / "frames.jsonl").read_text().splitlines()]
    meta = json.loads((run / "meta.json").read_text())
    model, wall, peak = ([row[key] for row in rows] for key in ("model_ms", "wall_ms", "peak_alloc"))
    return {"frames": len(rows), "contaminated": meta.get("host", {}).get("contaminated"),
            "foreign_procs": meta.get("host", {}).get("foreign_procs"),
            "model_ms_median_10_200": float(np.median(window(model, 10, 200))),
            "wall_ms_median_10_200": float(np.median(window(wall, 10, 200))),
            "model_ms_first": model[0], "model_ms_flatness": float(np.median(window(model, 190, 200))
                                                                  / np.median(window(model, 10, 20))),
            "peak_flatness": float(np.median(window(peak, 190, 200)) / np.median(window(peak, 10, 20))),
            "peak_alloc_max_gb": max(peak) / 1e9, "peak_alloc_median_gb": float(np.median(peak)) / 1e9,
            "transient_median_gb": float(np.median([row["peak_alloc"] - row["alloc_before"] for row in rows])) / 1e9,
            "reserved_max_gb": max(row["reserved"] for row in rows) / 1e9,
            "state_bytes": sorted({row["state_bytes"] for row in rows}), "weight_bytes": meta.get("weight_bytes"),
            "attention_ops": meta.get("attention_ops_in_one_step")}


def metrics(out):
    out = Path(out)
    runs = {}
    for path in sorted(out.glob("*_r*/frames.jsonl")):
        arm, repeat = path.parent.name.rsplit("_r", 1)
        if arm in ARMS and (path.parent / "meta.json").exists():
            runs.setdefault(arm, {})[repeat] = run_numbers(path.parent)
    median = lambda arm, rep: runs[arm][rep]["model_ms_median_10_200"]
    repeats = ("1", "2")
    have = lambda *arms: all(rep in runs.get(arm, {}) for arm in arms for rep in repeats)

    def criterion(arms, value, test, threshold):
        if not have(*arms):
            return {"holds": False, "missing": True}
        values = {rep: value(rep) for rep in repeats}
        return {"per_repeat": values, "range": [min(values.values()), max(values.values())], "threshold": threshold,
                "holds": all(test(v) for v in values.values())}

    r = {"R1": criterion(["cut3r-384-sdpa"], lambda rep: median("cut3r-384-sdpa", rep), lambda v: v <= 2.5 * 101,
                         "model time median, frames 10-200, <= 2.5 x 101 ms"),
         "R2": criterion(["cut3r-384-sdpa"], lambda rep: runs["cut3r-384-sdpa"][rep]["model_ms_flatness"],
                         lambda v: 0.95 <= v <= 1.10, "time flatness (median 190-200 / median 10-20) in 0.95-1.10"),
         "R3": criterion(["ttt3r-384", "cut3r-384"], lambda rep: median("ttt3r-384", rep) / median("cut3r-384", rep),
                         lambda v: v <= 1.15, "ttt3r-384 / cut3r-384 median time <= 1.15"),
         "R4": criterion(["cut3r-384"], lambda rep: median("cut3r-384", rep), lambda v: v <= 2.5 * 50,
                         "model time median, frames 10-200, <= 2.5 x 50 ms")}
    reported = {}
    for arm in runs:
        reported[f"{arm} against the published times"] = {
            source: [median(arm, rep) / ms for rep in sorted(runs[arm])] for source, ms in PUBLISHED_MS.items()}
    mean = lambda arm, key: sum(run[key] for run in runs[arm].values()) / len(runs[arm])
    ratios = {"cut3r-384 / cut3r-384-sdpa (P2)": ("cut3r-384", "cut3r-384-sdpa"),
              "ttt3r-384 / cut3r-384 (P2)": ("ttt3r-384", "cut3r-384"),
              "cut3r-288 / cut3r-384 (P3)": ("cut3r-288", "cut3r-384"), "ttt3r-288 / ttt3r-384 (P3)": ("ttt3r-288", "ttt3r-384"),
              "cut3r-288-sdpa / cut3r-384-sdpa (P3)": ("cut3r-288-sdpa", "cut3r-384-sdpa"),
              "cut3r-288-sdpa / cut3r-288 (P5)": ("cut3r-288-sdpa", "cut3r-288")}
    for name, (a, b) in ratios.items():
        if a in runs and b in runs:
            reported[f"model time {name}"] = mean(a, "model_ms_median_10_200") / mean(b, "model_ms_median_10_200")
    for sdpa, full in (("cut3r-384-sdpa", "cut3r-384"), ("cut3r-288-sdpa", "cut3r-288")):
        for rep in sorted(set(runs.get(sdpa, {})) & set(runs.get(full, {}))):
            a, b = (np.load(out / f"{arm}_r{rep}" / "outputs.npz") for arm in (sdpa, full))
            reported[f"outputs {sdpa} against {full}, r{rep}, 200 frames, every {STRIDE}th pixel"] = path_difference(
                a["pts3d_in_self_view"], b["pts3d_in_self_view"], a["camera_pose"], b["camera_pose"])
            reported[f"peak {sdpa} minus {full}, r{rep} (GB)"] = (runs[sdpa][rep]["peak_alloc_max_gb"]
                                                                   - runs[full][rep]["peak_alloc_max_gb"])
    if "cut3r-288-sdpa" in runs:
        reported["N_c = floor(0.89 s / wall) for cut3r-288-sdpa (P6)"] = {
            rep: math.floor(0.89 / (run["wall_ms_median_10_200"] / 1000)) for rep, run in runs["cut3r-288-sdpa"].items()}
    result = {"runs": runs, "R": r, "step0_reproduced": all(entry["holds"] for entry in r.values()),
              "step0_complete": have(*STEP0), "step1_complete": have(*STEP1), "reported": reported}
    (out / "metrics.json").write_text(json.dumps(result, indent=1))
    for arm in [*STEP0, *STEP1]:
        for rep, run in sorted(runs.get(arm, {}).items()):
            print(f"{arm:15} r{rep}: model {run['model_ms_median_10_200']:.1f} ms, wall {run['wall_ms_median_10_200']:.1f} ms,"
                  f" flatness time {run['model_ms_flatness']:.3f} peak {run['peak_flatness']:.3f}, peak"
                  f" {run['peak_alloc_max_gb']:.2f} GB, reserved {run['reserved_max_gb']:.2f} GB, state {run['state_bytes']},"
                  f" contaminated {run['contaminated']}")
    for name, entry in r.items():
        print(name, "holds" if entry["holds"] else "does not hold", json.dumps(entry))
    print("step 0 reproduced:", result["step0_reproduced"])
    for name, value in reported.items():
        print(name, json.dumps(value))


if __name__ == "__main__":
    command, args = sys.argv[1], sys.argv[2:]
    if command == "convert-weights":
        convert_weights(*args)
    elif command == "load-check":
        weights, checks = args
        began = time.time()
        _, _, binding = load_model(weights, Path(checks) / "load_cpu.json", "cpu")
        (Path(checks) / "curope_cpu.json").write_text(json.dumps(binding, indent=1))
        print(json.dumps({"torch": torch.__version__, "curope": binding["ok"], "seconds": time.time() - began}))
        print("LOAD_OK")
    elif command == "check":
        check(*args)
    elif command == "run":
        run(*args)
    elif command == "metrics":
        metrics(*args)
    else:
        sys.exit(__doc__)
