"""The coverage game's camera (G49): where the camera of a keyframe was, from S2Tok's own Gaussians.

S2Tok outputs no pose: it predicts every Gaussian in the first keyframe's camera frame. step() decodes only the patches
it admits into its memory (none once the memory is full), so the game decodes all of the keyframe's patches once more,
from the encoding step() already computed (keep_encoding), and leaves the scene step() returned untouched. Each patch's
3D point is the opacity-weighted geometric median of its Gaussians (S2Tok's own token_centroids), and it should lie on
the ray through the patch's centre, so the patches' points and pixels give the camera's centre by a DLT, which needs
no focal length.
"""
import torch


def keep_encoding(model):
    """Make every model.step() leave its encoder output in model.last_encoding; the caller pops it after each step."""
    if "_encode" in vars(model):
        return
    encode = model._encode

    def kept(image, memory):
        model.last_encoding = encode(image, memory)
        return model.last_encoding

    model._encode = kept


@torch.no_grad()
def patch_points(model, image, encoding):
    """Every patch's 3D point [T, 3], its opacity mass [T] and its centre in pixels [T, 2] (row-major patches), from
    image [3, H, W] in 0..1 and the encoding of the step() that consumed it."""
    from s2tok.modules.rope3d import token_centroids
    image = image[None] if image.dim() == 3 else image
    patches = encoding["frame_feats"][0].shape[1]
    every = torch.arange(patches, device=image.device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _, decoded = model._decode(encoding["scene_feats"], encoding["frame_feats"], every)
        colours = model._color_features(image, every)
        tokens = torch.cat([decoded, colours], dim=-1)[0]
    gaussians = model.gaussian_head(tokens.float())
    per_token = model.config.gaussians_per_token
    points, mass = token_centroids(gaussians.means.reshape(patches, per_token, 3).float(),
                                   gaussians.opacities.reshape(patches, per_token).float())
    size, cols = model.patch_size, image.shape[-1] // model.patch_size
    pixels = torch.stack([every % cols, every // cols], dim=1).float() * size + size / 2
    return points, mass, pixels


def _normaliser(points):
    """Hartley's similarity [d + 1, d + 1] taking points [N, d] to centroid 0 and mean distance sqrt(d)."""
    d = points.shape[1]
    centre = points.mean(0)
    scale = (d ** 0.5) / (points - centre).norm(dim=1).mean().clamp(min=1e-12)
    T = torch.eye(d + 1, dtype=points.dtype, device=points.device)
    T[:d, :d] *= scale
    T[:d, d] = -centre * scale
    return T


def camera_centre(points, mass, pixels, iters=5, floor_px=7.0):
    """The camera centre [3] of the pinhole camera that projects points [N, 3] to pixels [N, 2]: the DLT, Hartley-
    normalised, weighted by each point's mass and reweighted iteratively by 1 / max(reprojection error, floor_px), so
    the points far off their ray (sky, clamped background) count less. Planar points make it degenerate."""
    X = torch.cat([points.double(), torch.ones_like(points[:, :1], dtype=torch.float64)], 1)
    x = torch.cat([pixels.double(), torch.ones_like(pixels[:, :1], dtype=torch.float64)], 1)
    T3, T2 = _normaliser(X[:, :3]), _normaliser(x[:, :2])
    Xn, xn = X @ T3.T, x @ T2.T
    zero = torch.zeros_like(Xn)
    A = torch.cat([torch.cat([Xn, zero, -xn[:, :1] * Xn], 1), torch.cat([zero, Xn, -xn[:, 1:2] * Xn], 1)], 0)
    mass = mass.double().clamp(min=0)
    weight = mass / mass.sum().clamp(min=1e-12)
    for _ in range(iters):
        root = weight.sqrt().repeat(2)[:, None]
        P = torch.linalg.inv(T2) @ torch.linalg.svd(A * root).Vh[-1].reshape(3, 4) @ T3
        projected = X @ P.T
        error = (projected[:, :2] / projected[:, 2:] - x[:, :2]).norm(dim=1).nan_to_num(1e6, 1e6)
        weight = mass / error.clamp(min=floor_px)
    centre = torch.linalg.svd(P).Vh[-1]
    return (centre[:3] / centre[3]).float()


if __name__ == "__main__":
    # A synthetic camera: points in front of it, projected; the DLT must give its centre back, also with outliers.
    torch.manual_seed(0)
    angle = torch.tensor(0.4)
    R = torch.tensor([[torch.cos(angle), 0, torch.sin(angle)], [0, 1, 0], [-torch.sin(angle), 0, torch.cos(angle)]])
    C = torch.tensor([0.7, -0.2, -1.5])
    K = torch.tensor([[400.0, 0, 224], [0, 400, 126], [0, 0, 1]])
    world = torch.randn(576, 3) * torch.tensor([1.5, 1.0, 0.8]) + C + R.T @ torch.tensor([0, 0, 4.0])
    cam = (world - C) @ R.T
    pixels = (cam @ K.T)[:, :2] / (cam @ K.T)[:, 2:]
    mass = torch.ones(576)
    assert (camera_centre(world, mass, pixels) - C).norm() < 1e-3, camera_centre(world, mass, pixels)
    noisy = world.clone()
    noisy[:60] += torch.randn(60, 3) * 3  # a tenth of the points far off their rays
    assert (camera_centre(noisy, mass, pixels) - C).norm() < 0.1, camera_centre(noisy, mass, pixels)
    print("COVERAGE_CAMERA_OK")
