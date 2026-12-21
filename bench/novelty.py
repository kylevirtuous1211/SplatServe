"""The novelty gate (G61, LOG.md): skip the model for a keyframe that shows nothing new, whatever the model.

thumb(jpeg) or thumb_image(image): the frame as a 32x18 grey thumbnail (area mean, 0-255).
novelty(a, b): the largest absolute difference over the thumbnail's cells. The server compares each upload with the
last frame of that user that actually ran the model, not the last one received, so a slow pan still triggers.
jitter_image / jitter_jpeg: a held phone's repeat of one view (at most 1 px of shift, sensor noise, a JPEG re-encode),
seeded, so every arm and every run sees the same repeats.

python bench/novelty.py step0 <out> [--data <mipnerf360 dir>] [--davis <dir>] [--kitti <mp4>] [--teleego <dir>]
  G61's step 0 on the CPU: the novelty of adjacent fed photos (a new view) and of jittered repeats, in the offline
  pipeline (S2Tok's 252x252 square) and the live one (the client's 512x288 JPEG); tau from the calibration scenes,
  H1 and H1b on the held-out ones, false-skip shares out of sample. Writes <out>/step0.json.
"""
import argparse, io, json, sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

SIZE = (32, 18)
CALIBRATION, HELD_OUT = ("bicycle", "garden", "room"), ("bonsai", "counter", "kitchen", "stump")
SEED_A, SEED_B = 1, 2


def thumb_image(image):
    return np.asarray(image.convert("L").resize(SIZE, Image.Resampling.BOX), dtype=np.float32)


def thumb(jpeg):
    return thumb_image(Image.open(io.BytesIO(jpeg)))


def novelty(a, b):
    return float(np.abs(a - b).max())


def jitter_image(image, seed):
    """A repeat of the same view by a held phone: a shift of up to 1 px each way, noise of 2 grey levels."""
    rng = np.random.default_rng(seed)
    dx, dy = (int(v) for v in rng.integers(-1, 2, size=2))
    shifted = image.convert("RGB").transform(image.size, Image.Transform.AFFINE, (1, 0, dx, 0, 1, dy),
                                             resample=Image.Resampling.NEAREST, fillcolor=None)
    array = np.asarray(shifted, dtype=np.float32) + rng.normal(0, 2, size=(image.size[1], image.size[0], 3))
    return Image.fromarray(np.clip(array, 0, 255).round().astype(np.uint8))


def jitter_jpeg(jpeg, seed, quality=90):
    buffer = io.BytesIO()
    jitter_image(Image.open(io.BytesIO(jpeg)), seed).save(buffer, "JPEG", quality=quality)
    return buffer.getvalue()


def seed_of(base, *keys):
    return int(np.random.SeedSequence([base, *keys]).generate_state(1)[0])


def pairs_offline(scene, seed):
    """Adjacent fed photos and jittered repeats, as S2Tok's offline harness sees them (252x252 square)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from wholescene_step0 import scene_split, square
    files, _, fed = scene_split(scene)
    images = [square(Image.open(files[i]).convert("RGB"), 252) for i in fed]
    thumbs = [thumb_image(image) for image in images]
    new = [novelty(a, b) for a, b in zip(thumbs, thumbs[1:])]
    rep = [novelty(t, thumb_image(jitter_image(image, seed_of(seed, n)))) for n, (t, image) in enumerate(zip(thumbs, images))]
    return new, rep


def pairs_live(frames, seed):
    """Adjacent frames and jittered repeats, as the live server sees them (the client's 512x288 JPEG)."""
    thumbs = [thumb(f) for f in frames]
    new = [novelty(a, b) for a, b in zip(thumbs, thumbs[1:])]
    rep = [novelty(t, thumb(jitter_jpeg(f, seed_of(seed, n)))) for n, (t, f) in enumerate(zip(thumbs, frames))]
    return new, rep


def step0(args):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "probes"))
    from live_client import frames_of
    data = Path(args.data)
    result = {"size": SIZE, "calibration": CALIBRATION, "held_out": HELD_OUT, "pipelines": {}}
    for name, pairs in (("offline", lambda s, seed: pairs_offline(data / s, seed)),
                        ("live", lambda s, seed: pairs_live(frames_of(str(data / s / "images_4"), 0), seed))):
        cal = [pairs(s, SEED_A) for s in CALIBRATION]
        new_cal, rep_cal = sum((c[0] for c in cal), []), sum((c[1] for c in cal), [])
        p99_rep, p1_new = float(np.percentile(rep_cal, 99)), float(np.percentile(new_cal, 1))
        row = {"p99_repeat_cal": p99_rep, "p1_new_cal": p1_new, "separable": p99_rep < p1_new,
               "n_new_cal": len(new_cal), "n_repeat_cal": len(rep_cal)}
        if row["separable"]:
            tau = row["tau"] = float(np.sqrt(max(p99_rep, 1e-6) * p1_new))
            held = {s: pairs(s, SEED_B) for s in HELD_OUT}
            new_h, rep_h = sum((h[0] for h in held.values()), []), sum((h[1] for h in held.values()), [])
            row["false_skip_held"] = float(np.mean(np.array(new_h) < tau))
            row["skipped_repeats_held"] = float(np.mean(np.array(rep_h) < tau))
            row["H1"], row["H1b"] = row["false_skip_held"] <= 0.01, row["skipped_repeats_held"] >= 0.9
            row["n_new_held"], row["n_repeat_held"] = len(new_h), len(rep_h)
            row["by_scene_held"] = {s: {"false_skip": float(np.mean(np.array(h[0]) < tau)),
                                        "skipped_repeats": float(np.mean(np.array(h[1]) < tau))} for s, h in held.items()}
        row["dist"] = {"new_cal": new_cal, "repeat_cal": rep_cal}
        result["pipelines"][name] = row
    live = result["pipelines"]["live"]
    if live.get("tau"):
        tau, outside = live["tau"], {}
        if args.davis and Path(args.davis).is_dir():
            shares = []
            for name in (Path(args.davis) / "ImageSets/2017/val.txt").read_text().split():
                frames = frames_of(str(Path(args.davis) / "JPEGImages/480p" / name), 0)[::args.davis_stride]
                new, _ = pairs_live(frames, SEED_B)
                shares += new
            outside["davis"] = {"false_skip": float(np.mean(np.array(shares) < tau)), "n": len(shares),
                                "stride": args.davis_stride}
        if args.kitti and Path(args.kitti).exists():
            new, _ = pairs_live(frames_of(args.kitti, 0), SEED_B)
            outside["kitti360"] = {"false_skip": float(np.mean(np.array(new) < tau)), "n": len(new)}
        if args.teleego and Path(args.teleego).is_dir():
            new = []
            people = sorted(p for p in Path(args.teleego).iterdir() if p.is_dir())
            for person in people:  # 1 fps frames: each participant's first frames in a row, adjacent pairs only
                thumbs = []
                for f in sorted(person.glob("*.jpg"))[: args.teleego_max // len(people)]:
                    buffer = io.BytesIO()
                    Image.open(f).convert("RGB").resize((512, 288), Image.BILINEAR).save(buffer, "JPEG", quality=90)
                    thumbs.append(thumb(buffer.getvalue()))
                new += [novelty(a, b) for a, b in zip(thumbs, thumbs[1:])]
            outside["teleego"] = {"below_tau": float(np.mean(np.array(new) < tau)), "n": len(new)}
        live["out_of_sample"] = outside
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "step0.json").write_text(json.dumps(result, indent=1))
    for name, row in result["pipelines"].items():
        print(name, {k: v for k, v in row.items() if k not in ("dist", "by_scene_held")})


def _check():
    """The rule's pieces on synthetic frames: identical frames have novelty 0, a jittered repeat is small, a shifted
    view is large, and the jitter is the same for the same seed."""
    rng = np.random.default_rng(0)
    base = Image.fromarray((rng.random((288, 512, 3)) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(6))
    buffer = io.BytesIO()
    base.save(buffer, "JPEG", quality=90)
    jpeg = buffer.getvalue()
    assert novelty(thumb(jpeg), thumb(jpeg)) == 0.0
    assert jitter_jpeg(jpeg, 5) == jitter_jpeg(jpeg, 5)
    moved = io.BytesIO()
    base.transform(base.size, Image.Transform.AFFINE, (1, 0, 60, 0, 1, 0)).save(moved, "JPEG", quality=90)
    small, large = novelty(thumb(jpeg), thumb(jitter_jpeg(jpeg, 5))), novelty(thumb(jpeg), thumb(moved.getvalue()))
    assert small < large, (small, large)
    print("NOVELTY_OK", round(small, 2), round(large, 2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    s0 = sub.add_parser("step0")
    s0.add_argument("out")
    s0.add_argument("--data", default=str(Path.home() / "datasets/mipnerf360/360_v2"))
    s0.add_argument("--davis")
    s0.add_argument("--davis-stride", type=int, default=24, help="frames between keyframes: DAVIS is 24 fps, so 1 Hz")
    s0.add_argument("--kitti")
    s0.add_argument("--teleego")
    s0.add_argument("--teleego-max", type=int, default=2000)
    sub.add_parser("check")
    args = parser.parse_args()
    {"step0": step0, "check": lambda a: _check()}[args.command](args)
