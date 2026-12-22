"""G22 bug check, GPU, no model: bench/capacity.py upload_keyframes with pinned=True (--pinned-inputs) gives the same
tensors as the pageable path, for one frame and for a batch of 3, on frames shaped like the clip's (model 3x288x512,
depth 3x518x686, uint8); and pinning in place leaves the values unchanged. Prints PINNED_UPLOAD_OK.
Usage (in the StreamSplat image, --gpus all): python probes/pinned_upload_check.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))
import torch
import capacity

torch.manual_seed(0)
model_inputs = [torch.randint(0, 256, (3, 288, 512), dtype=torch.uint8) for _ in range(4)]
depth_inputs = [torch.randint(0, 256, (3, 518, 686), dtype=torch.uint8) for _ in range(4)]
inputs = (None, None, 288, 512, model_inputs, depth_inputs)
for indices in ([2], [0, 3, 1]):
    pageable = capacity.upload_keyframes(inputs, indices)
    pinned_lists = [[frame.pin_memory() for frame in frames] for frames in (model_inputs, depth_inputs)]
    assert all(torch.equal(a, b) and b.is_pinned() for a, b in zip(model_inputs + depth_inputs, sum(pinned_lists, [])))
    pinned = capacity.upload_keyframes((None, None, 288, 512, *pinned_lists), indices, pinned=True)
    torch.cuda.synchronize()
    assert all(torch.equal(a, b) and a.dtype == b.dtype for a, b in zip(pageable, pinned)), indices
    print(f"indices {indices}: rgb {tuple(pinned[0].shape)}, pixels {tuple(pinned[1].shape)}, equal")
print("PINNED_UPLOAD_OK")
