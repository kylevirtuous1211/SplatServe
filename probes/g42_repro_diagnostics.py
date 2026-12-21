"""G42's check of its own scoring before blaming the S2Tok reproduction: for each S-repro scene, the first context frame
rendered from its own camera (no scale, no pose), the context and target views at the fitted scale, the targets with a
fitted focal multiplier, and the MSE over the scale grid. Runs in the ReCoSplat image (gsplat), with bench/ on sys.path:
  python probes/g42_repro_diagnostics.py <G42 out dir> <Mip-NeRF 360 dir> <bench dir>   (writes checks/repro_diagnostics.json)
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

out, data = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, sys.argv[3])
from wholescene_step0 import SCENES, Scorer  # noqa: E402

result = {}
for scene in SCENES:
    run = out / "S-repro" / f"{scene}_r1"
    scorer = Scorer(run, json.loads((run / "meta.json").read_text()), data / scene)
    gaussians, fed = scorer.gaussians(len(scorer.order)), scorer.fed_views(len(scorer.order))
    scale = scorer.fit(gaussians, fed)
    context = -10 * np.log10(scorer.mse(gaussians, scorer.order, scale, False).cpu().numpy())
    targets = -10 * np.log10(scorer.mse(gaussians, scorer.targets, scale, False).cpu().numpy())
    focal_fitted, focal = scorer.psnr_focal_fitted(scorer.targets)
    grid = np.arange(-7, 7.001, 0.5)
    losses = [float(scorer.mse(gaussians, fed, math.exp(value), True).mean()) for value in grid]
    best = int(np.argmin(losses))
    result[scene] = {"first_context_psnr": float(context[0]), "context_psnr": float(context.mean()),
                     "target_psnr": float(targets.mean()), "target_psnr_focal_fitted": float(np.mean(focal_fitted)),
                     "focal_multiplier": focal, "scale": scale, "grid_best_log_scale": float(grid[best]),
                     "grid_best_inside": 0 < best < len(grid) - 1, "grid_losses": losses}
    print(scene, {key: value for key, value in result[scene].items() if key != "grid_losses"}, flush=True)
(out / "checks" / "repro_diagnostics.json").write_text(json.dumps(result, indent=1))
