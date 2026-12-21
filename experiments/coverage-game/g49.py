"""G49's measurements (run_G49_coverage-game.sh).

  python g49.py pose <photo dir> <out dir> <weights>   (s2tok-live image, GPU) every photo in name order through S2Tok as the live
      server sends it (probes/live_client.py's 16:9 crop to 512x288, the engine's 448x252, bf16), and after each step
      the camera centre from the extra decode (bench/coverage.py), the step's and the extra decode's times
  python g49.py metrics <out>                 (any image with numpy) the camera centres against COLMAP's -> metrics.json
"""
import json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCENES = ("stump", "bonsai")
MEDIAN_MAX, P90_MAX, ORIGIN_MAX = 10.0, 20.0, 0.10  # degrees, degrees, fraction of the first photo's median depth


def pose(photos, out, weights):
    import types
    import torch
    sys.path[:0] = [str(ROOT / "bench"), str(ROOT / "probes")]
    import coverage
    from live_client import frames_of
    from recon_engines import S2TokEngine
    engine = S2TokEngine(types.SimpleNamespace(model="s2tok", weights=weights, scene_tokens=4000))
    model = engine.model
    coverage.keep_encoding(model)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    names = sorted(f.name for f in Path(photos).iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png"))
    memory, rows = model.init_memory(), []
    sync = torch.cuda.synchronize
    for index, jpeg in enumerate(frames_of(photos, 0)):
        image = engine.decode(jpeg).cuda().float().div_(255)
        sync()
        t0 = time.perf_counter()
        out_step, memory = model.step(image, memory, precision="bf16")
        sync()
        t1 = time.perf_counter()
        encoding = vars(model).pop("last_encoding")
        points, mass, pixels = coverage.patch_points(model, image, encoding)
        centre = coverage.camera_centre(points, mass, pixels)
        sync()
        t2 = time.perf_counter()
        del encoding
        rows.append({"photo": names[index], "tokens": memory.num_tokens, "step_s": t1 - t0, "extra_s": t2 - t1,
                     "centre": centre.tolist(), "median_depth": float(points[:, 2].median())})
    keep = out_step.gaussians.opacities > 1 / 255
    scene_centre = out_step.gaussians.means[keep].float().median(dim=0).values.tolist()
    (out / "pose.json").write_text(json.dumps({"photos": photos, "scene_centre": scene_centre, "rows": rows}, indent=1))
    print(f"{out}: {len(rows)} photos, step p50 {sorted(r['step_s'] for r in rows)[len(rows) // 2] * 1000:.0f} ms")


def umeyama(src, dst):
    """The similarity (s, R, t) minimising |s R src + t - dst|^2 over the rows."""
    import numpy as np
    mu_s, mu_d = src.mean(0), dst.mean(0)
    a, b = src - mu_s, dst - mu_d
    U, S, Vt = np.linalg.svd(b.T @ a / len(src))
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / (a ** 2).sum(1).mean()
    return s, R, mu_d - s * R @ mu_s


def angles(a, b):
    import numpy as np
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return np.degrees(np.arccos(np.clip((a * b).sum(1), -1, 1)))


def metrics(out):
    import numpy as np
    out, result = Path(out), {"scenes": {}}
    for scene in SCENES:
        run = json.loads((out / "pose" / scene / "pose.json").read_text())
        rows = run["rows"]
        colmap = np.load(Path(run["photos"]).parent / "poses_bounds.npy")[:, :15].reshape(-1, 3, 5)[:, :, 3]
        assert len(colmap) == len(rows), (scene, len(colmap), len(rows))
        ours = np.array([r["centre"] for r in rows])
        s, R, t = umeyama(ours, colmap)
        aligned = s * ours @ R.T + t
        centre = s * R @ np.array(run["scene_centre"]) + t
        error = angles(aligned - centre, colmap - centre)
        null = angles(np.repeat(colmap[:1], len(colmap), 0) - centre, colmap - centre)
        full = [r["extra_s"] for r in rows if r["tokens"] >= 4000]
        origin = float(np.linalg.norm(ours[0]) / rows[0]["median_depth"])
        q = lambda x, p: float(np.percentile(x, p))
        result["scenes"][scene] = {
            "photos": len(rows), "angle_p50": q(error, 50), "angle_p90": q(error, 90),
            "null_p50": q(null, 50), "null_p90": q(null, 90), "origin_over_depth": origin,
            "centre_error_over_spread": float(np.median(np.linalg.norm(aligned - colmap, axis=1))
                                              / np.median(np.linalg.norm(colmap - colmap.mean(0), axis=1))),
            "step_p50_ms": q([r["step_s"] for r in rows], 50) * 1000,
            "extra_p50_ms": q([r["extra_s"] for r in rows], 50) * 1000,
            "extra_full_p50_ms": q(full, 50) * 1000 if full else None, "photos_at_full": len(full),
            "aligned": aligned.round(4).tolist(), "colmap": colmap.round(4).tolist(), "angle": error.round(2).tolist()}
    sc = result["scenes"]
    result["origin_check"] = all(v["origin_over_depth"] < ORIGIN_MAX for v in sc.values())
    result["H1_holds"] = result["origin_check"] and all(v["angle_p50"] <= MEDIAN_MAX and v["angle_p90"] <= P90_MAX
                                                        for v in sc.values())
    full = sc["stump"]["extra_full_p50_ms"]
    result["H2_holds"] = full is not None and full <= 30
    for scene, v in sc.items():
        print(f"{scene}: {v['photos']} photos, angle p50 {v['angle_p50']:.1f} p90 {v['angle_p90']:.1f} deg "
              f"(null {v['null_p50']:.1f} / {v['null_p90']:.1f}), origin {v['origin_over_depth']:.3f} of depth, "
              f"centre error {v['centre_error_over_spread']:.2f} of the cameras' spread, step p50 {v['step_p50_ms']:.0f} ms, "
              f"extra p50 {v['extra_p50_ms']:.1f} ms (at full {v['extra_full_p50_ms']} ms over {v['photos_at_full']})")
    print(f"origin check {result['origin_check']}, H1 {result['H1_holds']}, H2 {result['H2_holds']}")
    (out / "metrics.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    {"pose": lambda: pose(*sys.argv[2:5]), "metrics": lambda: metrics(sys.argv[2])}[sys.argv[1]]()
