"""G20 step A: what each update format costs in bytes, time and image quality. OptD's server (batch 1, cache, bf16,
graphs, depth bf16, python -O) walks the clip's 64 frames as one user, giving 63 updates for the pairs (i, i+1).
Each update is encoded in every format (bench/update_format.py), decoded, and rendered with StreamSplat's renderer
(gaussian_renderer_dynamic.render, anchors 0 and 1, grey background, as SplatModel.forward at inference) at t = 0,
0.5 and 1. Per update and format: bytes, encode ms (GPU to bytes), decode ms (numpy), PSNR of each render against
fp32's render, and PSNR of the t = 0 and t = 1 renders against the two input frames (the keyframe quality).
Writes one JSONL line per update. Usage (in the image, GPU): python -O experiments/streaming/format_quality.py <clip> <out.jsonl> [pairs, smoke only]"""
import argparse, json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bench"))
import numpy as np, torch
import capacity, update_format
from configs.options_inference import Options
from gaussian_renderer_dynamic import render

TIMES = (0.0, 0.5, 1.0)
video, out_path = sys.argv[1], sys.argv[2]
limit = int(sys.argv[3]) if len(sys.argv) > 3 else None  # smoke runs only
args = argparse.Namespace(n=1, video=video, compile=False, cache=True, bf16=True, nosync=True, checkpointing=False,
                          graphs=True, depth_bf16=True, batch=1)
step, _ = capacity.setup_streamsplat_server(args)
opt = Options()
opt.input_frames, opt.output_frames = 1, len(TIMES)
times = torch.tensor([TIMES], device="cuda")
anchors = torch.tensor([0.0, 1.0], device="cuda")


def draw(gaussians):
    with torch.no_grad():
        return render(gaussians, None, timestamps=times, opt=opt, anchor_time=anchors, training=False)["render"][0].clamp(0, 1)


def psnr(a, b):
    return float(-10 * torch.log10(((a - b) ** 2).mean()))


import imageio.v2 as iio
from PIL import Image
truth = [torch.from_numpy(np.asarray(Image.fromarray(array).convert("RGB").resize((512, 288), Image.BILINEAR)).copy())
         .permute(2, 0, 1).float().div(255).cuda() for array in iio.get_reader(video)]
with open(out_path, "w") as out:
    for index in range(1, len(truth) if limit is None else limit + 1):
        _, pred_gs = step([0])  # the first call primes frame 0 and returns the pair (0, 1); call i the pair (i - 1, i)
        reference = {key: value.clone() for key, value in pred_gs.items()}
        if index == 1:  # the encoder's first calls allocate: warm each format once, untimed
            for fmt in update_format.FORMATS:
                update_format.encode(reference, 0, fmt, {})
        base = draw(reference)  # [3 times, 3, H, W]
        row = {"pair": [index - 1, index], "count": reference["xyz"].shape[1],
               "fp32_keyframe_psnr": [psnr(base[0], truth[index - 1]), psnr(base[2], truth[index])]}
        for fmt in update_format.FORMATS:
            torch.cuda.synchronize()
            begin = time.time()
            message = update_format.encode(reference, 0, fmt, {"user": 0, "keyframe": index})
            encode_s = time.time() - begin
            begin = time.time()
            _, fields = update_format.decode(message)
            decode_s = time.time() - begin
            image = draw({key: torch.from_numpy(value).cuda()[None] for key, value in fields.items()})
            row[fmt] = {"bytes": len(message), "encode_ms": encode_s * 1000, "decode_ms": decode_s * 1000,
                        "psnr_vs_fp32": [psnr(image[t], base[t]) if not torch.equal(image[t], base[t]) else None
                                         for t in range(len(TIMES))],
                        "keyframe_psnr": [psnr(image[0], truth[index - 1]), psnr(image[2], truth[index])]}
        out.write(json.dumps(row) + "\n")
        out.flush()
print("FORMAT_QUALITY_DONE", index)
