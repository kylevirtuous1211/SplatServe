"""G42: S2Tok and ReCoSplat on a stream of Mip-NeRF 360 photos (experiments/stateful-recon/run_G42_whole-scene-step0.sh).
  look-check <look dir>   stage A: both .ply exist, are non-empty and finite
"""
import sys
from pathlib import Path

import numpy as np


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


if __name__ == "__main__":
    command, *arguments = sys.argv[1:]
    if command == "look-check":
        look_check(Path(arguments[0]))
    else:
        sys.exit(f"unknown command {command}")
