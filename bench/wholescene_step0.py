"""G42 and G43: S2Tok and ReCoSplat on a stream of Mip-NeRF 360 photos (experiments/stateful-recon/run_G43_whole-scene-step0.sh).
G52 adds S2Tok in bf16 with its scene memory capped at 2000 and 1000 tokens (experiments/capacity/run_G52_s2tok-token-cap.sh).
G61 adds the novelty gate's arms: each photo held for `hold` jittered repeats, and the gate at a multiple of TAU_OFFLINE.
  look-check <look dir>                              stage A: both .ply exist, are non-empty and finite
  check-s2tok <scene> <checks dir> <weights dir>     bug checks 2, 3 and 6 for S2Tok (its image)
  check-gate <scene> <checks dir> <weights dir> <S-bf16 run dir>   G61's bug checks for the gate (S2Tok's image)
  check-recosplat <scene> <checks dir> <weights dir> bug checks 2-6 for ReCoSplat (its image)
  run <arm> <scene> <run dir> <weights dir>          one arm on one scene: steps.jsonl, snapshots, meta.json
  metrics <out dir> <data dir>                       scores every run with gsplat (ReCoSplat's image), metrics.json
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from novelty import SEED_B, jitter_image, novelty, seed_of, thumb_image

S2TOK_WEIGHTS = "s2tok/s2tok_252.pt"
RECO_WEIGHTS = "recosplat/recosplat.safetensors"
SCENES = ("bicycle", "bonsai", "counter", "garden", "kitchen", "room", "stump")
TIMING_SCENES = ("bonsai", "garden", "kitchen")
WARMUP_FRAMES = 16
DROPPED_UPDATES = 10
EVAL_SIZE = 224
FIT_VIEWS = 16
PAPER_REPRO_PSNR = 18.00
RECO_PIXELS = 224 * 224
TAU_OFFLINE = 54.44  # G61 step 0 (outputs/capacity/G61/step0/step0.json, offline tau 54.435), fixed 2026-12-20
ARMS = {
    "S-fp32": {"model": "s2tok", "precision": "fp32", "tf32": True, "cap": 4000},
    "S-bf16": {"model": "s2tok", "precision": "bf16", "tf32": True, "cap": 4000},
    "S-bf16-16k": {"model": "s2tok", "precision": "bf16", "tf32": True, "cap": 16000},
    "S-bf16-2k": {"model": "s2tok", "precision": "bf16", "tf32": True, "cap": 2000},
    "S-bf16-1k": {"model": "s2tok", "precision": "bf16", "tf32": True, "cap": 1000},
    "S-repro": {"model": "s2tok", "precision": "fp32", "tf32": False, "cap": 4000, "repro": True},
    "S-bf16-freeze": {"model": "s2tok", "precision": "bf16", "tf32": True, "cap": 4000, "freeze": True},
    "P-1000-attn": {"model": "s2tok", "precision": "bf16", "tf32": True, "cap": 4000, "active": 1000, "select": "attn"},
    "P-1000-recent": {"model": "s2tok", "precision": "bf16", "tf32": True, "cap": 4000, "active": 1000, "select": "recent"},
    "P-1000-random-s0": {"model": "s2tok", "precision": "bf16", "tf32": True, "cap": 4000, "active": 1000,
                         "select": "random", "seed": 0},
    "P-1000-random-s1": {"model": "s2tok", "precision": "bf16", "tf32": True, "cap": 4000, "active": 1000,
                         "select": "random", "seed": 1},
    "P-500-attn": {"model": "s2tok", "precision": "bf16", "tf32": True, "cap": 4000, "active": 500, "select": "attn"},
    "P-500-recent": {"model": "s2tok", "precision": "bf16", "tf32": True, "cap": 4000, "active": 500, "select": "recent"},
    "P-2000-attn": {"model": "s2tok", "precision": "bf16", "tf32": True, "cap": 4000, "active": 2000, "select": "attn"},
    "P-2000-recent": {"model": "s2tok", "precision": "bf16", "tf32": True, "cap": 4000, "active": 2000, "select": "recent"},
    "P-1000-attn-16k": {"model": "s2tok", "precision": "bf16", "tf32": True, "cap": 16000, "active": 1000,
                        "select": "attn"},
    "P-1000-recent-16k": {"model": "s2tok", "precision": "bf16", "tf32": True, "cap": 16000, "active": 1000,
                          "select": "recent"},
    "P-2000-random-s0": {"model": "s2tok", "precision": "bf16", "tf32": True, "cap": 4000, "active": 2000,
                         "select": "random", "seed": 0},
    "P-2000-random-s1": {"model": "s2tok", "precision": "bf16", "tf32": True, "cap": 4000, "active": 2000,
                         "select": "random", "seed": 1},
    "P-1000-random-16k-s0": {"model": "s2tok", "precision": "bf16", "tf32": True, "cap": 16000, "active": 1000,
                             "select": "random", "seed": 0},
    "P-1000-random-16k-s1": {"model": "s2tok", "precision": "bf16", "tf32": True, "cap": 16000, "active": 1000,
                             "select": "random", "seed": 1},
    "P-1000-rr": {"model": "s2tok", "precision": "bf16", "tf32": True, "cap": 4000, "active": 1000, "select": "rr"},
    "P-1000-stride": {"model": "s2tok", "precision": "bf16", "tf32": True, "cap": 4000, "active": 1000, "select": "stride"},
    "S-bf16-h3": {"model": "s2tok", "precision": "bf16", "tf32": True, "cap": 4000, "hold": 3},
    "S-bf16-h3-gate": {"model": "s2tok", "precision": "bf16", "tf32": True, "cap": 4000, "hold": 3, "gate": 1},
    "S-bf16-gate4": {"model": "s2tok", "precision": "bf16", "tf32": True, "cap": 4000, "gate": 4},
    "S-bf16-gate0": {"model": "s2tok", "precision": "bf16", "tf32": True, "cap": 4000, "gate": 0},
    "R8": {"model": "recosplat", "chunk": 8},
    "R4": {"model": "recosplat", "chunk": 4},
}
CANDIDATES = ("S-fp32", "S-bf16", "S-bf16-16k", "R8", "R4")


def fail(message):
    print(f"BUG CHECK FAILED: {message}", flush=True)
    sys.exit(3)


def read_ply(path):
    """A binary little-endian 3DGS .ply with float properties only: {name: array}."""
    raw = Path(path).read_bytes()
    end = raw.index(b"end_header\n") + len(b"end_header\n")
    header = raw[:end].decode().splitlines()
    count = next(int(line.split()[2]) for line in header if line.startswith("element vertex"))
    names = [line.split()[2] for line in header if line.startswith("property")]
    if not all(line.split()[1] == "float" for line in header if line.startswith("property")):
        raise ValueError(f"{path}: a property is not float")
    rows = np.frombuffer(raw[end:], dtype=np.dtype([(name, "<f4") for name in names]), count=count)
    return {name: rows[name] for name in names}


def ply_gaussians(path):
    """Activated Gaussians from an INRIA .ply: means, quats (wxyz, unit), linear scales, opacities, sh [N, K, 3]."""
    fields = read_ply(path)
    rest = sorted((name for name in fields if name.startswith("f_rest_")), key=lambda name: int(name[7:]))
    sh = np.stack([fields[f"f_dc_{channel}"] for channel in range(3)], 1)[:, None]
    if rest:
        coefficients = np.stack([fields[name] for name in rest], 1).reshape(len(sh), 3, -1).transpose(0, 2, 1)
        sh = np.concatenate([sh, coefficients], 1)
    quats = np.stack([fields[f"rot_{axis}"] for axis in range(4)], 1)
    return {"means": np.stack([fields[axis] for axis in "xyz"], 1),
            "quats": quats / np.linalg.norm(quats, axis=1, keepdims=True),
            "scales": np.exp(np.stack([fields[f"scale_{axis}"] for axis in range(3)], 1)),
            "opacities": 1 / (1 + np.exp(-fields["opacity"])), "sh": sh}


def look_check(look):
    plys = {"s2tok": look / "s2tok" / "scene.ply",
            "recosplat": look / "recosplat" / "garden" / "point_cloud" / "iteration_0" / "point_cloud.ply"}
    ok = True
    for model, path in plys.items():
        if not path.is_file():
            print(f"{model}: {path} is missing")
            ok = False
            continue
        fields = read_ply(path)
        count = len(fields["x"])
        finite = all(np.isfinite(values).all() for values in fields.values())
        print(f"{model}: {count:,} Gaussians, {path.stat().st_size / 1e6:.1f} MB, finite {finite}")
        ok = ok and count > 0 and finite
    sys.exit(0 if ok else 3)


def scene_split(scene):
    """Images in capture order; every 8th held out, the rest fed in order."""
    files = sorted(path for path in (scene / "images_4").iterdir() if path.suffix.lower() in (".jpg", ".jpeg", ".png"))
    held = [index for index in range(len(files)) if index % 8 == 0]
    fed = [index for index in range(len(files)) if index % 8]
    return files, held, fed


def repro_split(count):
    """S2Tok's 50-view protocol: 99 frames evenly over the sequence, even ones context and odd ones targets."""
    picked = np.round(np.linspace(0, count - 1, 99)).astype(int)
    return [int(index) for index in picked[0::2]], [int(index) for index in picked[1::2]]


def square(image, size):
    """S2Tok demo.py's centre crop to a square, then a LANCZOS resize."""
    width, height = image.size
    side = min(width, height)
    left, top = (width - side) // 2, (height - side) // 2
    return image.crop((left, top, left + side, top + side)).resize((size, size), Image.Resampling.LANCZOS)


def short_side(image, size=252, multiple=14):
    """S2Tok's evaluation preprocessing (appendix E): shorter side to 252, both sides cut to a multiple of 14."""
    width, height = image.size
    scale = size / min(width, height)
    scaled = image.resize((round(width * scale), round(height * scale)), Image.Resampling.LANCZOS)
    crop_w, crop_h = scaled.width // multiple * multiple, scaled.height // multiple * multiple
    left, top = (scaled.width - crop_w) // 2, (scaled.height - crop_h) // 2
    return scaled.crop((left, top, left + crop_w, top + crop_h))


def load_rgb(path, prepare):
    return np.asarray(prepare(Image.open(path).convert("RGB")), dtype=np.float32) / 255


def stream_plan(arm, scene):
    """The fed image indices in order and, for metrics, the targets and the fed count each one is scored at."""
    files, held, fed = scene_split(scene)
    if ARMS[arm].get("repro"):
        context, targets = repro_split(len(files))
        return files, context, targets
    return files, fed, held


def snapshot_counts(arm, scene):
    """The fed-frame counts after which S2Tok's scene is kept: the first update, before each target, a third, the end."""
    files, order, targets = stream_plan(arm, scene)
    counts = {1, len(order), sum(index < len(files) / 3 for index in order)}
    counts |= {sum(index < target for index in order) for target in targets}
    return sorted(count for count in counts if count >= 1)


def tensor_bytes(*tensors):
    return int(sum(tensor.numel() * tensor.element_size() for tensor in tensors if tensor is not None))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=1))


def update_meta(run, **fields):
    path = run / "meta.json"
    meta = json.loads(path.read_text()) if path.exists() else {}
    meta.update(fields)
    write_json(path, meta)


def s2tok_model(weights, arm):
    import torch
    from s2tok import load_model
    torch.backends.cuda.matmul.allow_tf32 = ARMS[arm]["tf32"]
    torch.backends.cudnn.allow_tf32 = ARMS[arm]["tf32"]
    model = load_model(str(weights / S2TOK_WEIGHTS), device="cuda")
    model.config.max_scene_tokens = ARMS[arm]["cap"]
    return model


def s2tok_frames(files, order, repro):
    import torch
    prepare = short_side if repro else (lambda image: square(image, 252))
    return [torch.from_numpy(load_rgb(files[index], prepare)).permute(2, 0, 1).contiguous().cuda() for index in order]


def held_images(files, order, hold, jitter=True):
    """Per fed photo, its 252x252 square and then `hold` repeats of it as a phone held still sends them: jittered after
    the square crop, seeded by the photo's position and the copy as the live client seeds its copies, or identical."""
    stream = []
    for position, index in enumerate(order):
        photo = square(Image.open(files[index]).convert("RGB"), 252)
        stream.append([photo] + [jitter_image(photo, seed_of(SEED_B, position, copy)) if jitter else photo
                                 for copy in range(1, hold + 1)])
    return stream


def cuda_frame(image):
    import torch
    return torch.from_numpy(np.asarray(image, dtype=np.float32) / 255).permute(2, 0, 1).contiguous().cuda()


def scene_state_bytes(memory):
    return tensor_bytes(memory.tokens, memory.colors, memory.positions, memory.lam_top, memory.lam_bot)


def check_s2tok_output(out, memory):
    gaussians = out.gaussians
    fields = (gaussians.means, gaussians.scales, gaussians.quats, gaussians.opacities, gaussians.sh)
    if not all(bool(field.isfinite().all()) for field in fields):
        fail("S2Tok produced a non-finite Gaussian")
    if len(gaussians) != 32 * memory.num_tokens:
        fail(f"S2Tok: {len(gaussians)} Gaussians for {memory.num_tokens} scene tokens")
    if float(gaussians.opacities.min()) < 0 or float(gaussians.opacities.max()) > 1:
        fail("S2Tok: an opacity outside [0, 1]")


class FreezeStep:
    """S-bf16-freeze (G55): once the memory holds max_scene_tokens no patch can enter it, so the frame is not run and
    the scene stays as the last update left it (the server's --park, G58)."""

    def __init__(self, model, precision):
        self.model, self.precision, self.out, self.last_active = model, precision, None, None

    def __call__(self, frame, memory):
        if self.out is not None and memory.num_tokens >= self.model.config.max_scene_tokens:
            self.last_active = 0
            return self.out, memory
        self.out, memory = self.model.step(frame, memory, precision=self.precision)
        self.last_active = None
        return self.out, memory


class GateStep:
    """G61's novelty gate (the live server's --novelty): model.step runs on a frame only when its thumbnail differs from
    that of the last frame that ran the model by at least tau (bench/novelty.py); otherwise the scene stays as that
    frame left it."""

    def __init__(self, model, precision, tau):
        self.model, self.precision, self.tau = model, precision, tau
        self.out = self.ran = self.last_active = self.last_novelty = None

    def __call__(self, frame, memory, thumb):
        self.last_novelty = None if self.ran is None else novelty(thumb, self.ran)
        if self.last_novelty is not None and self.last_novelty < self.tau:
            self.last_active = 0
            return self.out, memory
        self.out, memory = self.model.step(frame, memory, precision=self.precision)
        self.ran, self.last_active = thumb, None
        return self.out, memory


def gate_tau(arm):
    """The arm's novelty threshold, its multiple of TAU_OFFLINE; None for an arm without the gate."""
    if "gate" not in ARMS[arm]:
        return None
    if TAU_OFFLINE is None:
        sys.exit(f"{arm}: TAU_OFFLINE is not set yet (G61's step 0 sets it)")
    return ARMS[arm]["gate"] * TAU_OFFLINE


def make_stepper(model, arm, precision):
    """model.step for the S arms; the partial update (bench/s2tok_partial.py, imported here because the scoring image
    has no s2tok), FreezeStep or GateStep for the arms that ask for them."""
    spec = ARMS[arm]
    if spec.get("active"):
        from s2tok_partial import PartialStep
        return PartialStep(model, spec["active"], spec["select"], precision, spec.get("seed", 0))
    if spec.get("freeze"):
        return FreezeStep(model, precision)
    if "gate" in spec:
        return GateStep(model, precision, gate_tau(arm))
    return lambda frame, memory: model.step(frame, memory, precision=precision)


def run_s2tok(arm, scene, run, weights):
    """One arm on one scene. The plan, the snapshots and their names count fed photos; with `hold` each photo is fed
    1 + hold times and its snapshot is the scene after its last copy."""
    import torch
    spec, tau = ARMS[arm], gate_tau(arm)
    model = s2tok_model(weights, arm)
    files, order, _ = stream_plan(arm, scene)
    if "hold" in spec or "gate" in spec:
        stream = [[(cuda_frame(image), thumb_image(image)) for image in copies]
                  for copies in held_images(files, order, spec.get("hold", 0))]
    else:
        stream = [[(frame, None)] for frame in s2tok_frames(files, order, spec.get("repro", False))]
    precision = spec["precision"]
    keep = set(snapshot_counts(arm, scene))
    with torch.no_grad():
        memory = model.init_memory()
        for copies in stream[:WARMUP_FRAMES]:
            _, memory = model.step(copies[0][0], memory, precision=precision)
        del memory
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        memory, rows = model.init_memory(), []
        stepper = make_stepper(model, arm, precision)
        gated = isinstance(stepper, GateStep)
        (run / "snapshots").mkdir(parents=True, exist_ok=True)
        for photo, copies in enumerate(stream, 1):
            for copy, (frame, thumb) in enumerate(copies):
                torch.cuda.synchronize()
                began = time.perf_counter()
                out, memory = stepper(frame, memory, thumb) if gated else stepper(frame, memory)
                torch.cuda.synchronize()
                took = time.perf_counter() - began
                check_s2tok_output(out, memory)
                skipped = gated and stepper.last_active == 0
                rows.append({"n": len(rows) + 1, "photo": photo, "copy": copy, "t_ms": took * 1e3,
                             "tokens": memory.num_tokens, "gaussians": len(out.gaussians),
                             "admitted": 0 if skipped else int(out.admitted.numel()), "log_scale": float(out.log_scale),
                             "state_bytes": scene_state_bytes(memory), "allocated": torch.cuda.memory_allocated(),
                             "active": getattr(stepper, "last_active", None),
                             "novelty": getattr(stepper, "last_novelty", None)})
            if photo in keep:
                gaussians = out.gaussians
                np.savez(run / "snapshots" / f"n{photo:04d}.npz",
                         **{name: getattr(gaussians, name).float().cpu().numpy()
                            for name in ("means", "quats", "scales", "opacities", "sh")})
        out.gaussians.save_ply(run / "scene.ply")
    (run / "steps.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    update_meta(run, arm=arm, scene=scene.name, model="s2tok", order=order, snapshots=sorted(keep),
                hold=spec.get("hold", 0), novelty_tau=tau,
                peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved(),
                total_memory=torch.cuda.get_device_properties(0).total_memory, torch=torch.__version__,
                max_scene_tokens=model.config.max_scene_tokens, precision=precision,
                tf32=torch.backends.cuda.matmul.allow_tf32,
                ever_active=int(stepper.ever_active.sum()) if getattr(stepper, "ever_active", None) is not None else None)


def check_s2tok(scene, checks, weights):
    import torch
    files, _, fed = scene_split(scene)
    frames = s2tok_frames(files, fed[:24], False)
    report = {}
    with torch.no_grad():
        for arm in ("S-fp32", "S-bf16"):
            model = s2tok_model(weights, arm)
            memory = model.init_memory()
            for frame in frames:
                out, memory = model.step(frame, memory, precision=ARMS[arm]["precision"])
                check_s2tok_output(out, memory)
            report[arm] = {"tokens": memory.num_tokens, "gaussians": len(out.gaussians)}
            gaussians = out.gaussians
            del model, memory
            torch.cuda.empty_cache()
        path = checks / "s2tok_roundtrip.ply"
        gaussians.save_ply(path)
        read = ply_gaussians(path)
        expected = {name: getattr(gaussians, name).float().cpu().numpy() for name in read}
        expected["quats"] = expected["quats"] / np.linalg.norm(expected["quats"], axis=1, keepdims=True)
        gaps = {name: float(np.abs(read[name] - expected[name]).max() / max(1e-12, np.abs(expected[name]).max()))
                for name in read}
        report["ply_roundtrip_relative_gap"] = gaps
        if max(gaps.values()) > 1e-5:
            fail(f"S2Tok's .ply does not read back as written: {gaps}")
    write_json(checks / "check_s2tok.json", report)
    print("CHECKS_OK", json.dumps(report))


def check_partial(scene, checks, weights):
    """G55's bug checks, in one process on the scene's first 40 fed frames (252x252, bf16):
    with k >= M the partial update equals model.step bit for bit at every step (memory and Gaussians); with k = 400 < M
    and each selector, the frozen rows keep their tokens, colours and 32 Gaussians from the step before, the active
    rows change, at most k rows are active, the score covers every token and the memory stays within its cap; and a
    PartialStep rebuilt every step from the one before's dump() (as the live server does) picks the same active rows
    and writes the same memory as one kept across the steps."""
    import torch
    from s2tok_partial import FIELDS, PartialStep
    files, _, fed = scene_split(scene)
    frames = s2tok_frames(files, fed[:40], False)
    model = s2tok_model(weights, "S-bf16")
    G, k, report = model.config.gaussians_per_token, 400, {}
    with torch.no_grad():
        ref, mine, whole = model.init_memory(), model.init_memory(), PartialStep(model, 10 ** 9, "attn", "bf16")
        for n, frame in enumerate(frames, 1):
            ref_out, ref = model.step(frame, ref, precision="bf16")
            out, mine = whole(frame, mine)
            if not (all(torch.equal(getattr(ref, f), getattr(mine, f)) for f in ("tokens", "colors", "positions"))
                    and all(torch.equal(getattr(ref_out.gaussians, f), getattr(out.gaussians, f)) for f in FIELDS)):
                fail(f"k >= M: step {n} differs from model.step")
        report["k_ge_M"] = {"steps_equal": len(frames), "tokens": ref.num_tokens}
        for select in ("attn", "recent", "random", "rr", "stride"):
            step, memory, checked = PartialStep(model, k, select, "bf16"), model.init_memory(), 0
            twin_memory, cache = model.init_memory(), None
            for n, frame in enumerate(frames, 1):
                M = memory.num_tokens
                tokens, colors = memory.tokens.clone(), memory.colors.clone()
                before = {f: v.clone() for f, v in step.gaussians.items()} if step.gaussians else None
                out, memory = step(frame, memory)
                twin = PartialStep(model, k, select, "bf16")
                twin.load(cache)
                _, twin_memory = twin(frame, twin_memory)
                cache = twin.dump()
                if (step.active is None) != (twin.active is None) or (
                        step.active is not None and not torch.equal(step.active, twin.active)) or not torch.equal(
                        memory.tokens, twin_memory.tokens):
                    fail(f"{select} step {n}: rebuilt from dump() it picks other rows or writes another memory")
                check_s2tok_output(out, memory)
                if memory.num_tokens > model.config.max_scene_tokens:
                    fail(f"{select}: {memory.num_tokens} tokens over the cap")
                if n == 1:
                    continue
                if step.score.numel() != memory.num_tokens or step.last_active > k:
                    fail(f"{select} step {n}: score over {step.score.numel()} of {memory.num_tokens} tokens, "
                         f"{step.last_active} active")
                if M <= k:
                    continue
                frozen = torch.ones(M, dtype=torch.bool, device=tokens.device)
                frozen[step.active] = False
                if not (torch.equal(memory.tokens[:M][frozen], tokens[frozen])
                        and torch.equal(memory.colors[:M][frozen], colors[frozen])):
                    fail(f"{select} step {n}: a frozen token changed")
                for f in FIELDS:
                    now = getattr(out.gaussians, f)[: M * G].reshape(M, G, *before[f].shape[1:])
                    if not torch.equal(now[frozen], before[f].reshape(M, G, *before[f].shape[1:])[frozen]):
                        fail(f"{select} step {n}: a frozen token's Gaussians ({f}) changed")
                if torch.equal(memory.tokens[:M][~frozen], tokens[~frozen]):
                    fail(f"{select} step {n}: no active token changed")
                checked += 1
            if not checked:
                fail(f"{select}: the memory never grew past k = {k}")
            report[select] = {"frozen_steps_checked": checked, "tokens": memory.num_tokens,
                              "ever_active": int(step.ever_active.sum()), "rebuilt_steps_equal": len(frames)}
    write_json(checks / "check_partial.json", report)
    print("CHECKS_OK", json.dumps(report))


def snapshots_differ(a, b):
    """The snapshot names of two runs that are not the same bit for bit, or that one of them lacks."""
    def arrays(path):
        return {k: (v.dtype, v.shape, v.tobytes()) for k, v in np.load(path).items()} if path.exists() else None
    names = {path.name for run in (a, b) for path in (run / "snapshots").glob("n*.npz")}
    return sorted(name for name in names if arrays(a / "snapshots" / name) != arrays(b / "snapshots" / name))


def check_gate(scene, checks, weights, reference):
    """G61's bug checks, after S-bf16 has run on the scene into `reference`: S-bf16-gate0 (tau 0, through the gate's own
    frames and thumbnails) skips no step and keeps the same snapshots as S-bf16 bit for bit; and at the arms' tau, repeats
    identical to their photo (hold 3, no jitter) on the scene's first 40 fed photos are all skipped at novelty 0."""
    import torch
    run = checks / "S-bf16-gate0"
    run.mkdir(parents=True, exist_ok=True)
    run_s2tok("S-bf16-gate0", scene, run, weights)
    if any(row["active"] == 0 for row in steps_of(run)):
        fail("S-bf16-gate0 skipped a step at tau 0")
    differ = snapshots_differ(reference, run)
    if differ or not any((run / "snapshots").iterdir()):
        fail(f"S-bf16-gate0 and S-bf16 differ at {differ or 'no snapshot'}")
    torch.cuda.empty_cache()
    files, _, fed = scene_split(scene)
    model = s2tok_model(weights, "S-bf16")
    tau, originals = gate_tau("S-bf16-h3-gate"), 0
    step, memory = GateStep(model, "bf16", tau), model.init_memory()
    with torch.no_grad():
        for position, copies in enumerate(held_images(files, fed[:40], 3, jitter=False)):
            frame = cuda_frame(copies[0])
            for copy, image in enumerate(copies):
                out, memory = step(frame, memory, thumb_image(image))
                check_s2tok_output(out, memory)
                if copy and (step.last_active != 0 or step.last_novelty != 0):
                    fail(f"photo {position}: an identical repeat ran the model (novelty {step.last_novelty})")
                originals += copy == 0 and step.last_active == 0
    report = {"gate0_snapshots_equal": len(list((run / "snapshots").iterdir())), "tau": tau,
              "identical_repeats_skipped": 40 * 3, "originals_skipped_of_40": originals}
    write_json(checks / "check_gate.json", report)
    print("GATE_CHECKS_OK", json.dumps(report))


class ChunkTimer:
    """Times each chunk inside ReCoSplat's forward_streaming and keeps its KV caches and Gaussian accumulator."""

    def __init__(self, encoder):
        import torch
        from recosplat.model.adapter.types import AccumulatingGaussians
        self.starts, self.ends, self.caches, self.accumulator = [], [], None, None
        backbone, timer = encoder.backbone, self
        forward, make = backbone.forward_inference, backbone.make_streaming_kv_caches
        add = AccumulatingGaussians.add_adapter_output

        def timed_forward(*args, **kwargs):
            torch.cuda.synchronize()
            timer.starts.append(time.perf_counter())
            return forward(*args, **kwargs)

        def kept_caches(*args, **kwargs):
            timer.caches = make(*args, **kwargs)
            return timer.caches

        def timed_add(accumulator, *args, **kwargs):
            add(accumulator, *args, **kwargs)
            torch.cuda.synchronize()
            timer.ends.append(time.perf_counter())
            timer.accumulator = accumulator

        backbone.forward_inference, backbone.make_streaming_kv_caches = timed_forward, kept_caches
        AccumulatingGaussians.add_adapter_output = timed_add

    def reset(self):
        self.starts, self.ends, self.caches, self.accumulator = [], [], None, None

    def kv_bytes(self):
        return sum(cache.pos * cache.k_cache.shape[1] * cache.k_cache.shape[3] * cache.k_cache.element_size() * 2
                   for cache in self.caches if cache is not None)

    def gaussian_bytes(self):
        accumulator = self.accumulator
        per = sum(tensor[0, 0].numel() for tensor in (accumulator.means, accumulator.covariances,
                                                      accumulator.harmonics, accumulator.opacities))
        if accumulator.features is not None:
            per += accumulator.features.shape[-1]
        return accumulator.end * per * accumulator.means.element_size()


def reco_encoder(weights, mode="unposed_uncalibrated"):
    import recosplat
    import torch
    from omegaconf import OmegaConf
    from recosplat.checkpoints import load_encoder_weights
    from recosplat.config.loading import load_typed_config
    from recosplat.config.root import ModelCfg
    from recosplat.model.encoder import ReCoSplatEncoder
    root = Path(recosplat.__file__).resolve().parents[1]
    resolved = OmegaConf.to_container(OmegaConf.create({
        "input_mode": OmegaConf.load(root / f"configs/input_mode/{mode}.yaml"),
        "model": OmegaConf.load(root / "configs/model/recosplat.yaml")}), resolve=True)
    config = load_typed_config(OmegaConf.create(resolved["model"]), ModelCfg)
    torch.manual_seed(111123)
    encoder = ReCoSplatEncoder(config.encoder)
    load_encoder_weights(encoder, weights / RECO_WEIGHTS)
    return encoder.cuda().eval()


def reco_context(images, spread=1.0):
    """Unposed, uncalibrated input: placeholder intrinsics (focal overwritten by the prediction) and extrinsics."""
    import torch
    views = images.shape[0]
    intrinsics = torch.tensor([[0.5, 0, 0.5], [0, 0.5, 0.5], [0, 0, 1.0]], device="cuda").expand(views, 3, 3)
    extrinsics = torch.eye(4, device="cuda").repeat(views, 1, 1)
    extrinsics[:, 0, 3] = torch.linspace(0, spread, views, device="cuda")
    return {"image": images[None], "intrinsics": intrinsics[None].contiguous(), "extrinsics": extrinsics[None]}


def reco_images(files, order):
    import torch
    return torch.stack([torch.from_numpy(load_rgb(files[index], lambda image: square(image, 224))).permute(2, 0, 1)
                        for index in order]).cuda()


def reco_stream(encoder, timer, images, chunk):
    import torch
    timer.reset()
    torch.cuda.synchronize()
    began = time.perf_counter()
    with torch.inference_mode():
        output = encoder.forward_streaming(reco_context(images), chunk_size_f=8, chunk_size_s=chunk)
    torch.cuda.synchronize()
    return output, time.perf_counter() - began


def check_reco_output(output, frames):
    gaussians = output.gaussians
    fields = (gaussians.means, gaussians.covariances, gaussians.harmonics, gaussians.opacities)
    if not all(bool(field.isfinite().all()) for field in fields):
        fail("ReCoSplat produced a non-finite Gaussian")
    if gaussians.means.shape[1] != RECO_PIXELS * frames:
        fail(f"ReCoSplat: {gaussians.means.shape[1]} Gaussians for {frames} frames")
    if float(gaussians.opacities.min()) < 0 or float(gaussians.opacities.max()) > 1:
        fail("ReCoSplat: an opacity outside [0, 1]")


def chunk_rows(timer, total, frames, chunk):
    from recosplat.model.ar.chunk_schedule import ChunkScheduler
    intervals = list(ChunkScheduler(8, chunk).intervals(frames))
    if not len(timer.starts) == len(timer.ends) == len(intervals):
        fail(f"ReCoSplat: {len(timer.starts)} starts, {len(timer.ends)} ends, {len(intervals)} chunks")
    times = [end - start for start, end in zip(timer.starts, timer.ends)]
    if abs(sum(times) / total - 1) > 0.05:
        fail(f"ReCoSplat: the chunks sum to {sum(times):.3f} s of a {total:.3f} s call (bug check 5)")
    return [{"chunk": index + 1, "start": start, "end": end, "t_ms": took * 1e3}
            for index, ((start, end), took) in enumerate(zip(intervals, times))]


def export_reco(output, run):
    """The authors' .ply exporter (opacity > 0.005), with each kept Gaussian's fed-frame index alongside."""
    from recosplat.gaussian_export import gaussian_ply_attributes, write_gaussian_ply
    attributes = gaussian_ply_attributes(output.gaussians, 0.005)
    write_gaussian_ply(run / "scene.ply", attributes)
    kept = (output.gaussians.opacities[0] > 0.005).cpu().numpy()
    frame_of = (np.arange(len(kept)) // RECO_PIXELS)[kept].astype(np.int16)
    if len(frame_of) != len(attributes):
        fail(f"ReCoSplat's exporter kept {len(attributes)} Gaussians, the mask {len(frame_of)}")
    np.save(run / "frame_of.npy", frame_of)
    return len(attributes)


def run_reco(arm, scene, run, weights):
    import torch
    chunk = ARMS[arm]["chunk"]
    files, order, _ = stream_plan(arm, scene)
    encoder = reco_encoder(weights)
    timer = ChunkTimer(encoder)
    images = reco_images(files, order)
    reco_stream(encoder, timer, images[:WARMUP_FRAMES], chunk)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    output, total = reco_stream(encoder, timer, images, chunk)
    check_reco_output(output, len(order))
    rows = chunk_rows(timer, total, len(order), chunk)
    kv_bytes, gaussian_bytes = timer.kv_bytes(), timer.gaussian_bytes()
    peak = {"peak_allocated": torch.cuda.max_memory_allocated(), "peak_reserved": torch.cuda.max_memory_reserved()}
    (run / "steps.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    np.savez(run / "poses.npz", c2w=output.pred_camera_poses[0].float().cpu().numpy(),
             focal=output.pred_intrinsics[0].float().cpu().numpy())
    kept = export_reco(output, run)
    retained = 8 + math.ceil((len(order) - 8) / chunk)
    update_meta(run, arm=arm, scene=scene.name, model="recosplat", order=order, chunk=chunk, total_s=total,
                kv_bytes=kv_bytes, retained_views=retained, gaussian_bytes=gaussian_bytes, gaussians=len(order) * RECO_PIXELS,
                kept=kept, total_memory=torch.cuda.get_device_properties(0).total_memory, torch=torch.__version__,
                **peak)


def check_recosplat(scene, checks, weights):
    import torch
    from recosplat.model.rendering.splatting_gsplat import DecoderSplattingGSPlat
    from recosplat.model.rendering.types import DecoderSplattingSplatCfg
    files, _, fed = scene_split(scene)
    order = fed[:24]
    encoder = reco_encoder(weights)
    timer = ChunkTimer(encoder)
    images = reco_images(files, order)
    output, total = reco_stream(encoder, timer, images, 8)
    check_reco_output(output, len(order))
    rows = chunk_rows(timer, total, len(order), 8)
    means = output.gaussians.means.clone()
    with torch.inference_mode():
        again = encoder.forward_streaming(reco_context(images), chunk_size_f=8, chunk_size_s=8).gaussians.means
        spread = encoder.forward_streaming(reco_context(images, 2.0), chunk_size_f=8, chunk_size_s=8).gaussians.means
    extent = float((means.amax(1) - means.amin(1)).max())
    repeat_gap, spread_gap = float((again - means).abs().max()), float((spread - means).abs().max())
    if spread_gap > max(1e-4 * extent, repeat_gap):
        fail(f"ReCoSplat's Gaussians depend on the placeholder extrinsics: {spread_gap} against extent {extent}")
    export_reco(output, checks)
    ours = ply_gaussians(checks / "scene.ply")
    decoder = DecoderSplattingGSPlat(DecoderSplattingSplatCfg("splatting_gsplat", [0.0, 0.0, 0.0], True, 0.005)).cuda()
    views = [0, len(order) // 2, len(order) - 1]
    c2w = output.pred_camera_poses[0, views].float()
    focal = output.pred_intrinsics[0, views].float()
    intrinsics = torch.zeros(len(views), 3, 3, device="cuda")
    intrinsics[:, 0, 0], intrinsics[:, 1, 1] = focal[:, 0], focal[:, 1]
    intrinsics[:, 0, 2] = intrinsics[:, 1, 2] = 0.5
    intrinsics[:, 2, 2] = 1
    with torch.inference_mode():
        theirs = decoder(output.gaussians, c2w[None], intrinsics[None], None, None, (224, 224)).color[0]
    pixels = intrinsics.clone()
    pixels[:, :2] *= 224
    mine = render(to_torch(ours), torch.linalg.inv(c2w), pixels, 224, 224).permute(0, 3, 1, 2)
    render_gap = float((mine - theirs).abs().max())
    if render_gap >= 2 / 255:
        fail(f"our renderer differs from ReCoSplat's by {render_gap * 255:.2f}/255")
    report = {"chunks": rows, "total_s": total, "extent": extent, "repeat_gap": repeat_gap, "spread_gap": spread_gap,
              "render_gap_255": render_gap * 255, "gaussians": int(means.shape[1])}
    write_json(checks / "check_recosplat.json", report)
    print("CHECKS_OK", json.dumps({key: value for key, value in report.items() if key != "chunks"}))


def to_torch(gaussians):
    import torch
    return {name: torch.as_tensor(np.ascontiguousarray(value), dtype=torch.float32, device="cuda")
            for name, value in gaussians.items()}


def render(gaussians, viewmats, intrinsics, width, height, batch=4):
    """gsplat, as ReCoSplat's decoder calls it (classic, radius_clip 0.1, black), in groups of cameras: [C, H, W, 3]."""
    import torch
    from gsplat import rasterization
    degree = round(math.sqrt(gaussians["sh"].shape[1])) - 1
    images = []
    for first in range(0, len(viewmats), batch):
        image, _, _ = rasterization(
            gaussians["means"], gaussians["quats"], gaussians["scales"], gaussians["opacities"], gaussians["sh"],
            viewmats[first:first + batch], intrinsics[first:first + batch], width, height, sh_degree=degree,
            packed=False, radius_clip=0.1, rasterize_mode="classic",
            backgrounds=torch.zeros(len(viewmats[first:first + batch]), 3, device="cuda"))
        images.append(image.clamp(0, 1))
    return torch.cat(images)


class Cameras:
    """COLMAP's cameras for one scene, in the evaluation crop: relative to the first fed frame, intrinsics in pixels."""

    def __init__(self, scene, files, first, repro):
        from recosplat.data.colmap import load_colmap_model
        cameras, images = load_colmap_model(scene)
        by_name = {image.name: image for image in images.values()}
        missing = [path.name for path in files if path.name not in by_name]
        if missing:
            raise ValueError(f"{scene}: no COLMAP image for {missing[:3]}")
        self.records = [by_name[path.name] for path in files]
        self.cameras, self.repro = cameras, repro
        self.width4, self.height4 = Image.open(files[0]).size
        self.origin = np.linalg.inv(self.records[first].c2w())

    def c2w(self, index):
        return self.origin @ self.records[index].c2w()

    def intrinsics(self, index):
        """COLMAP's pixel-corner convention, as gsplat's: a resize scales, a crop shifts."""
        camera = self.cameras[self.records[index].camera_id]
        matrix = camera.intrinsic_matrix()
        fx, fy = matrix[0, 0] * self.width4 / camera.width, matrix[1, 1] * self.height4 / camera.height
        cx, cy = matrix[0, 2] * self.width4 / camera.width, matrix[1, 2] * self.height4 / camera.height
        if self.repro:
            scale = 252 / min(self.width4, self.height4)
            width, height = round(self.width4 * scale), round(self.height4 * scale)
            fx, cx = fx * width / self.width4, cx * width / self.width4
            fy, cy = fy * height / self.height4, cy * height / self.height4
            size = (width // 14 * 14, height // 14 * 14)
            cx, cy = cx - (width - size[0]) // 2, cy - (height - size[1]) // 2
        else:
            side = min(self.width4, self.height4)
            cx, cy = cx - (self.width4 - side) // 2, cy - (self.height4 - side) // 2
            fx, fy, cx, cy = (value * EVAL_SIZE / side for value in (fx, fy, cx, cy))
            size = (EVAL_SIZE, EVAL_SIZE)
        return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]]), size


class Scorer:
    """Renders one run's scenes at COLMAP's cameras with one fitted scale per scene and time point."""

    def __init__(self, run, meta, scene):
        import torch
        self.torch, self.meta = torch, meta
        self.files, self.order, self.targets = stream_plan(meta["arm"], scene)
        repro = ARMS[meta["arm"]].get("repro", False)
        self.cameras = Cameras(scene, self.files, self.order[0], repro)
        self.prepare = short_side if repro else (lambda image: square(image, EVAL_SIZE))
        self.images, self.cache = {}, {}
        if meta["model"] == "recosplat":
            self.all = to_torch(ply_gaussians(run / "scene.ply"))
            self.frame_of = torch.as_tensor(np.load(run / "frame_of.npy").astype(np.int64), device="cuda")
            ends = [json.loads(line)["end"] for line in (run / "steps.jsonl").read_text().splitlines()]
            self.available = lambda count: max((end for end in ends if end <= count), default=0)
        else:
            self.available = lambda count: count if (run / "snapshots" / f"n{count:04d}.npz").exists() else 0
        self.run = run

    def gaussians(self, count):
        if self.meta["model"] == "recosplat":
            keep = self.frame_of < count
            return {name: value[keep] for name, value in self.all.items()}
        return to_torch(dict(np.load(self.run / "snapshots" / f"n{count:04d}.npz")))

    def image(self, index, half=False):
        key = (index, half)
        if key not in self.images:
            image = self.prepare(Image.open(self.files[index]).convert("RGB"))
            if half:
                image = image.resize((image.width // 2, image.height // 2), Image.Resampling.LANCZOS)
            self.images[key] = self.torch.from_numpy(np.asarray(image, dtype=np.float32) / 255).cuda()
        return self.images[key]

    def views(self, indices, scale, half=False, focal=1.0):
        torch = self.torch
        c2w = np.stack([self.cameras.c2w(index) for index in indices])
        c2w[:, :3, 3] *= scale
        matrices = []
        for index in indices:
            matrix, size = self.cameras.intrinsics(index)
            matrix[0, 0] *= focal
            matrix[1, 1] *= focal
            if half:
                matrix, size = matrix * np.array([[0.5], [0.5], [1]]), (size[0] // 2, size[1] // 2)
            matrices.append(matrix)
        return (torch.as_tensor(np.linalg.inv(c2w), dtype=torch.float32, device="cuda"),
                torch.as_tensor(np.stack(matrices), dtype=torch.float32, device="cuda"), size)

    def mse(self, gaussians, indices, scale, half, focal=1.0):
        viewmats, intrinsics, size = self.views(indices, scale, half, focal)
        rendered = render(gaussians, viewmats, intrinsics, *size)
        truth = self.torch.stack([self.image(index, half) for index in indices])
        return ((rendered - truth) ** 2).flatten(1).mean(1)

    def fit(self, gaussians, indices, focal=1.0):
        """One scale on COLMAP's translations: a log grid, then a golden-section search around its best."""
        def loss(log_scale):
            return float(self.mse(gaussians, indices, math.exp(log_scale), True, focal).mean())
        grid = np.arange(-7, 7.001, 0.5)
        best = float(grid[int(np.argmin([loss(value) for value in grid]))])
        low, high, ratio = best - 0.5, best + 0.5, (math.sqrt(5) - 1) / 2
        inner, outer = high - ratio * (high - low), low + ratio * (high - low)
        inner_loss, outer_loss = loss(inner), loss(outer)
        for _ in range(16):
            if inner_loss < outer_loss:
                high, outer, outer_loss = outer, inner, inner_loss
                inner = high - ratio * (high - low)
                inner_loss = loss(inner)
            else:
                low, inner, inner_loss = inner, outer, outer_loss
                outer = low + ratio * (high - low)
                outer_loss = loss(outer)
        return math.exp((low + high) / 2)

    def fed_views(self, count):
        picks = np.unique(np.round(np.linspace(0, count - 1, min(FIT_VIEWS, count))).astype(int))
        return [self.order[pick] for pick in picks]

    def psnr(self, count, targets, scale_on=None):
        """PSNR at each target of the scene after `count` fed frames; the scale fitted on fed frames or on `scale_on`."""
        gaussians = self.gaussians(count)
        scale = self.fit(gaussians, scale_on if scale_on is not None else self.fed_views(count))
        errors = self.mse(gaussians, targets, scale, False)
        return [float(-10 * self.torch.log10(error)) for error in errors], scale, len(gaussians["means"])

    def psnr_focal_fitted(self, targets):
        """Reported only: Final with one focal multiplier fitted with the scale on the fed frames (a log grid)."""
        gaussians, fed = self.gaussians(len(self.order)), self.fed_views(len(self.order))
        best = None
        for focal in np.exp(np.linspace(math.log(0.4), math.log(2.5), 21)):
            scale = self.fit(gaussians, fed, float(focal))
            loss = float(self.mse(gaussians, fed, scale, True, float(focal)).mean())
            best = min(best or (loss, float(focal), scale), (loss, float(focal), scale))
        _, focal, scale = best
        errors = self.mse(gaussians, targets, scale, False, focal)
        return [float(-10 * self.torch.log10(error)) for error in errors], focal


def score_run(run, scene):
    meta = json.loads((run / "meta.json").read_text())
    scorer = Scorer(run, meta, scene)
    total = len(scorer.order)
    final, scale, count = scorer.psnr(total, scorer.targets)
    result = {"final_by_view": final, "final": float(np.mean(final)), "final_scale": scale, "gaussians": count,
              "ply_bytes": (run / "scene.ply").stat().st_size}
    if ARMS[meta["arm"]].get("repro"):
        return result
    length = len(scorer.files)
    late = [target for target in scorer.targets if target >= 2 * length / 3]
    early = [target for target in scorer.targets if target < length / 3]
    first = scorer.available(1 if meta["model"] == "s2tok" else 8)
    null, _, _ = scorer.psnr(first, late, scale_on=late)
    late_final = [value for target, value in zip(scorer.targets, final) if target in late]
    result["accumulation"] = float(np.mean(late_final) - np.mean(null))
    third = scorer.available(sum(index < length / 3 for index in scorer.order))
    if third and early:
        at_third, _, _ = scorer.psnr(third, early)
        early_final = [value for target, value in zip(scorer.targets, final) if target in early]
        result["forgetting"] = float(np.mean(at_third) - np.mean(early_final))
    intermediate = []
    for target in scorer.targets:
        available = scorer.available(sum(index < target for index in scorer.order))
        if available:
            intermediate.append(scorer.psnr(available, [target])[0][0])
    result["intermediate"] = float(np.mean(intermediate)) if intermediate else None
    focal_fitted, focal = scorer.psnr_focal_fitted(scorer.targets)
    result["final_focal_fitted"], result["focal_multiplier"] = float(np.mean(focal_fitted)), focal
    if meta["model"] == "recosplat":
        poses = np.load(run / "poses.npz")
        truth = np.stack([scorer.cameras.c2w(index)[:3, 3] for index in scorer.order])
        result["camera_error"] = camera_error(poses["c2w"][:, :3, 3], truth)
        result["predicted_over_colmap_focal"] = float(np.median(poses["focal"][:, 0]) * EVAL_SIZE
                                                      / scorer.cameras.intrinsics(scorer.order[0])[0][0, 0])
    return result


def camera_error(predicted, truth):
    """Umeyama Sim(3) of predicted to true camera centres; RMSE over the true trajectory's bounding-box diagonal."""
    mean_p, mean_t = predicted.mean(0), truth.mean(0)
    centred_p, centred_t = predicted - mean_p, truth - mean_t
    covariance = centred_t.T @ centred_p / len(predicted)
    left, singular, right = np.linalg.svd(covariance)
    sign = np.eye(3)
    sign[2, 2] = np.sign(np.linalg.det(left @ right))
    rotation = left @ sign @ right
    scale = np.trace(np.diag(singular) @ sign) / centred_p.var(0).sum()
    aligned = scale * centred_p @ rotation.T + mean_t
    rmse = math.sqrt(((aligned - truth) ** 2).sum(1).mean())
    return rmse / float(np.linalg.norm(truth.max(0) - truth.min(0)))


def steps_of(run):
    return [json.loads(line) for line in (run / "steps.jsonl").read_text().splitlines()]


def arm_timing(out, arm):
    times, growth = [], []
    for scene in TIMING_SCENES:
        for repeat in (1, 2):
            run = out / arm / f"{scene}_r{repeat}"
            if not (run / "steps.jsonl").exists():
                continue
            rows = steps_of(run)
            times += [row["t_ms"] for row in rows[DROPPED_UPDATES:]]
            if ARMS[arm]["model"] == "s2tok":
                late = [row["t_ms"] for row in rows if 170 <= row["n"] <= 180]
                early = [row["t_ms"] for row in rows if 10 <= row["n"] <= 20]
            else:
                late, early = [row["t_ms"] for row in rows[-3:]], [row["t_ms"] for row in rows[1:4]]
            if late and early:
                growth.append(float(np.median(late) / np.median(early)))
    if not times:
        return {}
    median = float(np.median(times))
    return {"t_ms": median, "t_p95_ms": float(np.percentile(times, 95, method="inverted_cdf")),
            "updates": len(times), "growth": growth, "U": int(0.9 / (median / 1e3))}


def per_user_bytes(out, arm):
    """Each scene's per-user memory at 3 minutes (180 updates); the worst scene counts."""
    by_scene, peaks = {}, []
    for scene in SCENES:
        run = out / arm / f"{scene}_r1"
        if not (run / "meta.json").exists():
            continue
        meta = json.loads((run / "meta.json").read_text())
        peaks.append(meta["peak_reserved"])
        total = meta["total_memory"]
        if ARMS[arm]["model"] == "s2tok":
            rows = steps_of(run)
            if len(rows) >= 180:
                by_scene[scene] = rows[179]["state_bytes"]
                continue
            tail = rows[-32:]
            slope = (tail[-1]["tokens"] - tail[0]["tokens"]) / max(1, len(tail) - 1)
            tokens = min(meta["max_scene_tokens"], tail[-1]["tokens"] + slope * (180 - len(rows)))
            by_scene[scene] = int(tail[-1]["state_bytes"] / tail[-1]["tokens"] * tokens)
        else:
            chunk, frames = meta["chunk"], len(meta["order"])
            per_view = meta["kv_bytes"] / meta["retained_views"]
            per_frame = meta["gaussian_bytes"] / frames
            session = 180 * chunk
            by_scene[scene] = int(per_view * (8 + math.ceil((session - 8) / chunk)) + per_frame * session)
    if not by_scene:
        return {}
    worst = max(by_scene.values())
    return {"per_user_3min_bytes": by_scene, "per_user_3min_worst": worst, "peak_reserved": max(peaks),
            "U_mem": int((total - max(peaks)) / worst)}


def select(arms):
    """The registered rule: eliminate, pick each model's candidate, then compare the models."""
    candidates = {}
    for arm in CANDIDATES:
        numbers = arms.get(arm, {})
        if not {"U", "U_mem", "Q", "A_pass"} <= numbers.keys():
            numbers["eliminated"] = ["incomplete"]
            continue
        reasons = []
        if min(numbers["U"], numbers["U_mem"]) < 3:
            reasons.append("min(U, U_mem) < 3")
        if numbers["Q"] < 15:
            reasons.append("Q < 15 dB")
        if numbers["A_pass"] < 5:
            reasons.append("A >= 3 dB in fewer than 5 scenes")
        numbers["eliminated"] = reasons
        if not reasons:
            candidates.setdefault(ARMS[arm]["model"], []).append(arm)
    chosen = {}
    for model, survivors in candidates.items():
        best = max(arms[arm]["Q"] for arm in survivors)
        close = [arm for arm in survivors if arms[arm]["Q"] >= best - 0.3]
        chosen[model] = min(close, key=lambda arm: arms[arm]["t_ms"])
    if len(chosen) == 2:
        s2tok, reco = arms[chosen["s2tok"]], arms[chosen["recosplat"]]
        if abs(s2tok["Q"] - reco["Q"]) > 1:
            winner = chosen["s2tok"] if s2tok["Q"] > reco["Q"] else chosen["recosplat"]
        else:
            users = {model: min(arms[arm]["U"], arms[arm]["U_mem"]) for model, arm in chosen.items()}
            winner = chosen["recosplat"] if users["recosplat"] > users["s2tok"] else chosen["s2tok"]
    else:
        winner = next(iter(chosen.values()), None)
    return {"candidates": chosen, "winner": winner}


def metrics(out, data):
    runs, arms = {}, {}
    for arm in ARMS:
        for scene in SCENES:
            run = out / arm / f"{scene}_r1"
            if (run / "meta.json").exists() and (run / "scene.ply").exists():
                runs[f"{arm}/{scene}"] = score_run(run, data / scene)
                print(arm, scene, json.dumps({key: value for key, value in runs[f"{arm}/{scene}"].items()
                                              if key != "final_by_view"}), flush=True)
    for arm in CANDIDATES:
        scored = {scene: runs[f"{arm}/{scene}"] for scene in SCENES if f"{arm}/{scene}" in runs}
        numbers = {**arm_timing(out, arm), **per_user_bytes(out, arm)}
        if len(scored) == len(SCENES):
            numbers["Q_by_scene"] = {scene: result["final"] for scene, result in scored.items()}
            numbers["Q"] = float(np.median(list(numbers["Q_by_scene"].values())))
            numbers["A_by_scene"] = {scene: result["accumulation"] for scene, result in scored.items()}
            numbers["A_pass"] = sum(value >= 3 for value in numbers["A_by_scene"].values())
            numbers["Q_focal_fitted"] = float(np.median([result["final_focal_fitted"] for result in scored.values()]))
        arms[arm] = numbers
    repro = {scene: runs[f"S-repro/{scene}"]["final"] for scene in SCENES if f"S-repro/{scene}" in runs}
    result = {"runs": runs, "arms": arms}
    if repro:
        mean = float(np.mean(list(repro.values())))
        result["repro"] = {"by_scene": repro, "mean": mean, "paper": PAPER_REPRO_PSNR, "scenes": len(repro),
                           "within_2db": len(repro) == len(SCENES) and abs(mean - PAPER_REPRO_PSNR) <= 2}
    result["selection"] = select(arms)
    write_json(out / "metrics.json", result)
    print(json.dumps({"repro": result.get("repro"), "selection": result["selection"],
                      "arms": {arm: {key: value for key, value in numbers.items()
                                     if not isinstance(value, (dict, list))} for arm, numbers in arms.items()}},
                     indent=1))


def main():
    command, *arguments = sys.argv[1:]
    if command == "look-check":
        look_check(Path(arguments[0]))
    elif command == "check-s2tok":
        check_s2tok(Path(arguments[0]), Path(arguments[1]), Path(arguments[2]))
    elif command == "check-partial":
        check_partial(Path(arguments[0]), Path(arguments[1]), Path(arguments[2]))
    elif command == "check-gate":
        check_gate(*(Path(argument) for argument in arguments[:4]))
    elif command == "check-recosplat":
        check_recosplat(Path(arguments[0]), Path(arguments[1]), Path(arguments[2]))
    elif command == "run":
        arm, scene, run, weights = arguments[0], Path(arguments[1]), Path(arguments[2]), Path(arguments[3])
        run.mkdir(parents=True, exist_ok=True)
        (run_s2tok if ARMS[arm]["model"] == "s2tok" else run_reco)(arm, scene, run, weights)
    elif command == "metrics":
        metrics(Path(arguments[0]), Path(arguments[1]))
    else:
        sys.exit(f"unknown command {command}")


if __name__ == "__main__":
    main()
