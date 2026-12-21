"""A best-effort GPU tenant for SplatVisor's preemption (bench/live_server.py --preempt): StreamSplat updates over the
capacity clip, as fast as the GPU allows, as an offline reconstruction job would run. It knows nothing about
preemption: the live server checkpoints this process off the GPU (cuda-checkpoint) while it has users, so its CUDA
calls block, and restores it when the server hibernates.

Writes its PID (as the live server's PID namespace sees it) to --pidfile and, every second, one JSON line
{"t", "updates"} to --progress.

  bash bench/batch.sh        (starts it in the StreamSplat image, in the live server container's PID namespace)
"""
import argparse, json, os, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import live_server  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--depth-model", default="vits")
    parser.add_argument("--video", default=str(live_server.capacity.VIDEO))
    parser.add_argument("--pidfile", default="outputs/live/batch.pid")
    parser.add_argument("--progress", default="outputs/live/batch_progress.jsonl")
    args = parser.parse_args()
    import imageio.v2 as iio, numpy as np, torch
    torch.set_num_threads(2)  # a best-effort tenant: PyTorch's default (one thread per core) spins ~7 cores idle
    from PIL import Image
    from torchvision.io import encode_jpeg
    engine = live_server.Engine(args)
    frames = []
    for index, array in enumerate(iio.get_reader(args.video)):
        if index >= 48:
            break
        image = Image.fromarray(array).convert("RGB").resize((live_server.WIDTH, live_server.HEIGHT), Image.BILINEAR)
        data = encode_jpeg(torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).contiguous(), quality=90)
        frames.append(engine.decode(bytes(data.numpy())))
    Path(args.pidfile).write_text(str(os.getpid()))
    progress = open(args.progress, "a")
    previous, updates, last = engine.prime(frames[0]), 0, time.time()
    print(f"batch job {os.getpid()}: running", flush=True)
    while True:
        for frame in frames[1:]:
            previous, _ = engine.update(previous, frame)
            updates += 1
            if time.time() - last >= 1.0:
                last = time.time()
                progress.write(json.dumps({"t": last, "updates": updates}) + "\n")
                progress.flush()


if __name__ == "__main__":
    main()
