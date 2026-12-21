"""Static SSU1 updates from S2Tok scene snapshots, so the viewer can be tested without the server.
Each snapshot (G43's snapshots/nNNNN.npz: means, quats wxyz, linear scales, opacities, sh [N, 4, 3]) goes through the
live server's own path, bench/recon_engines.py static_scene and bench/update_format.py encode in q8, and is written as
<out>/0001.ssu, 0002.ssu, ... (keyframe 1, 2, ...), the names the viewer's ssu_play replays in a loop.
Usage (CPU only, no --gpus):
  docker run --rm --network none -v <repo>:/repo -v <out>:/out -v <snapshots>:/snap:ro s2tok:96e8f58 \
      python /repo/probes/static_ssu_write.py /out /snap/n0077.npz /snap/n0161.npz"""
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))
import numpy as np, torch
import recon_engines, update_format

CAPACITY = 32 * 4000  # S2Tok's Gaussians per token x the live server's default scene tokens

out = Path(sys.argv[1])
for keyframe, path in enumerate(sys.argv[2:], start=1):
    snapshot = np.load(path)
    gaussians = SimpleNamespace(**{key: torch.from_numpy(snapshot[key]) for key in ("means", "quats", "scales", "opacities", "sh")})
    update = recon_engines.static_scene(gaussians, CAPACITY)
    message = update_format.encode(update, 0, "q8", {"user": 0, "keyframe": keyframe, "release": 0.0})
    (out / f"{keyframe:04d}.ssu").write_bytes(message)
    header = update["_header"]
    print(f"{keyframe:04d}.ssu from {Path(path).name}: {update['xyz'].shape[1]} Gaussians, {len(message):,} bytes, "
          f"center {np.round(header['center'], 3).tolist()}, radius {header['radius']:.3f}")
