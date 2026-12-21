"""G44b (LOG.md; runner run_G44b_s2tok-step0.sh): cameras for the viewer's eval mode, the same views rendered offline
with gsplat from the same SSU1 update, and the step's metrics. Runs in the recosplat image (torch, gsplat, PIL).
  python g44b.py clip <photo dir> <out.y4m>             the fake camera's video: the photos in name order at one frame
                                                     per second, centre-cropped to 16:9 and 512x288 as live_client
                                                     sends them, YUV 4:2:0 (Chromium's --use-file-for-fake-video-capture)
  python g44b.py cameras <last.ssu> <cameras.json>    7 views of the scene: the viewer's home view (the first
                                                     keyframe's camera facing the scene's centre) turned 20 and 40
                                                     degrees left and right and 15 degrees up and down about the centre
  python g44b.py render <last.ssu> <cameras.json> <dir>  gsplat (classic, grey 0.5 background as the viewer draws an
                                                     SSU1 scene) at each camera, <dir>/<img_name>.png
  python g44b.py metrics <run>                        <run>/metrics.json
"""
import json, math, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench"))
from update_format import decode  # noqa: E402

WIDTH, HEIGHT, FOV_Y = 640, 360, math.radians(50)  # the viewer's static-scene field of view (splat-app.ts)
VIEWS = [(0, 0), (-20, 0), (20, 0), (-40, 0), (40, 0), (0, -15), (0, 15)]  # (yaw, pitch) degrees about the centre
BACKGROUND = 0.5


def unit(v):
    return v / np.linalg.norm(v)


def look_at(eye, target):
    """Camera-to-world rotation, columns right, down, forward (the first keyframe's camera is the identity)."""
    forward = unit(target - eye)
    right = unit(np.cross([0.0, 1.0, 0.0], forward))
    return np.stack([right, np.cross(forward, right), forward], axis=1)


def rotate(v, axis, degrees):
    axis, a = unit(np.asarray(axis, float)), math.radians(degrees)
    return v * math.cos(a) + np.cross(axis, v) * math.sin(a) + axis * np.dot(axis, v) * (1 - math.cos(a))


def clip(photos, out):
    from PIL import Image
    sys.path.insert(0, str(ROOT / "probes"))
    from live_client import frames_of
    import io
    frames = frames_of(photos, 0)
    with open(out, "wb") as f:
        f.write(b"YUV4MPEG2 W512 H288 F1:1 Ip A1:1 C420jpeg\n")
        for jpeg in frames:
            y, cb, cr = Image.open(io.BytesIO(jpeg)).convert("YCbCr").split()
            f.write(b"FRAME\n" + y.tobytes() + cb.resize((256, 144), Image.BOX).tobytes()
                    + cr.resize((256, 144), Image.BOX).tobytes())


def cameras(ssu, out):
    header, _ = decode(Path(ssu).read_bytes())
    center, radius = np.asarray(header["center"], float), float(header["radius"])
    home = np.zeros(3) if np.linalg.norm(center) > 0.1 * radius else center + np.array([0.0, 0.0, -2 * radius])
    focal = 0.5 * HEIGHT / math.tan(FOV_Y / 2)
    rows = []
    for i, (yaw, pitch) in enumerate(VIEWS):
        offset = rotate(home - center, [0.0, 1.0, 0.0], yaw)
        offset = rotate(offset, look_at(center + offset, center)[:, 0], pitch)
        eye = center + offset
        rows.append({"id": i, "img_name": f"view{i}_yaw{yaw}_pitch{pitch}", "width": WIDTH, "height": HEIGHT,
                     "position": eye.tolist(), "rotation": look_at(eye, center).tolist(), "fx": focal, "fy": focal})
    Path(out).write_text(json.dumps(rows, indent=1))


def render(ssu, cams, out):
    import torch
    from gsplat import rasterization
    from PIL import Image
    header, g = decode(Path(ssu).read_bytes())
    cuda = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device="cuda")
    means, quats = cuda(g["xyz"]), torch.nn.functional.normalize(cuda(g["rot"]), dim=-1)
    scales, opacities, sh = torch.exp(cuda(g["scale"])), cuda(g["opacity"])[:, 0], cuda(g["sh"])
    Path(out).mkdir(parents=True, exist_ok=True)
    for cam in json.loads(Path(cams).read_text()):
        rotation, position = np.asarray(cam["rotation"]), np.asarray(cam["position"])
        viewmat = np.eye(4)
        viewmat[:3, :3], viewmat[:3, 3] = rotation.T, -rotation.T @ position
        k = np.array([[cam["fx"], 0, cam["width"] / 2], [0, cam["fy"], cam["height"] / 2], [0, 0, 1]])
        image, _, _ = rasterization(means, quats, scales, opacities, sh, cuda(viewmat)[None], cuda(k)[None],
                                    cam["width"], cam["height"], sh_degree=header["sh_degree"],
                                    packed=False, rasterize_mode="classic",
                                    backgrounds=torch.full((1, 3), BACKGROUND, device="cuda"))
        pixels = (image[0].clamp(0, 1) * 255).round().byte().cpu().numpy()
        Image.fromarray(pixels).save(Path(out, cam["img_name"] + ".png"))


def pct(values, q):
    values = sorted(values)
    return values[max(0, math.ceil(q * len(values)) - 1)] if values else None


def psnr(a, b):
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)) / 255 ** 2
    return 10 * math.log10(1 / mse) if mse > 0 else float("inf")


def metrics(run):
    from PIL import Image
    run = Path(run)
    events = [json.loads(line) for line in (run / "events.jsonl").read_text().splitlines()]
    updates = [e for e in events if e["event"] == "update"]
    e2e = [e["e2e"] for e in events if e["event"] == "shown"]
    shown = json.loads((run / "browser.json").read_text())["shown"]
    apply_ms = [s["applyMs"] for s in shown]
    views = {}
    for cam in json.loads((run / "cameras.json").read_text()):
        name = cam["img_name"]
        browser = np.asarray(Image.open(run / "browser" / f"{name}.png").convert("RGB"))
        offline = np.asarray(Image.open(run / "offline" / f"{name}.png").convert("RGB"))
        views[name] = psnr(browser, offline) if browser.shape == offline.shape else None
    service, sent = [e["service"] for e in updates], [e["bytes"] for e in updates]
    m = {"updates": len(updates), "shown_in_browser": len(shown),
         "service_ms": {"p50": pct(service, .5) * 1000, "p95": pct(service, .95) * 1000},
         "bytes": {"p50": pct(sent, .5), "max": max(sent)},
         "browser_apply_ms": {"p50": pct(apply_ms, .5), "p95": pct(apply_ms, .95)},
         "e2e_ms": {"p50": pct(e2e, .5) * 1000, "p95": pct(e2e, .95) * 1000},
         "last_update_gaussians": decode((run / "last.ssu").read_bytes())[0]["count"],
         "psnr_browser_vs_offline_db": views}
    finite = [v for v in views.values() if v is not None]
    m["pass"] = {"service_p95_le_300ms": m["service_ms"]["p95"] <= 300, "bytes_max_le_4MB": m["bytes"]["max"] <= 4e6,
                 "browser_apply_p95_le_300ms": m["browser_apply_ms"]["p95"] <= 300,
                 "psnr_min_ge_30dB": len(finite) == len(views) and min(finite) >= 30}
    (run / "metrics.json").write_text(json.dumps(m, indent=1))
    print(json.dumps(m, indent=1))


if __name__ == "__main__":
    command, *args = sys.argv[1:]
    {"clip": clip, "cameras": cameras, "render": render, "metrics": metrics}[command](*args)
