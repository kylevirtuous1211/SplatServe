"""The wire format of one StreamSplat update (G20, issue #2); docs/update-format.md is the spec for viewers.

One update = one message (one WebSocket binary frame, or one .ssu file), little-endian:
  bytes 0-3   b"SSU1"
  bytes 4-7   uint32 L, the length of the JSON header
  bytes 8..   the JSON header (UTF-8), padded with spaces so the payload starts at a multiple of 8
  payload     the fields in FIELDS order, each C-contiguous [count, ...], at the header's byte offsets

A static update (header "kind": "static") carries a whole scene in world space instead: STATIC_FIELDS, the extra header
keys the engine puts in pred_gs["_header"] (sh_degree, capacity, center, radius), and no anchors.

Formats: fp32 and fp16 store every field as floats. q8 stores each channel (the last axis, flattened with the
middle one) as an unsigned integer q, value = min + q * step: xyz in uint16, the other fields in uint8; min and step
per channel are in the header. Encoding runs on the GPU and copies the payload to the host once.
"""
import json, struct

import numpy as np

MAGIC = b"SSU1"
FIELDS = ("xyz", "rot", "scale", "opacity", "rgb")  # pred_gs keys; xyz [N, 2, 3], rot [N, 2, 4], scale [N, 2], opacity [N, 3], rgb [N, 3]
STATIC_FIELDS = ("xyz", "rot", "scale", "opacity", "sh")  # xyz [N, 3], rot [N, 4] wxyz, scale [N, 3] log, opacity [N, 1], sh [N, K, 3]
FORMATS = ("fp32", "fp16", "q8")
Q8_BITS = {"xyz": 16}  # every other field 8


def encode(pred_gs, slot, fmt, meta):
    """One user's update (row slot of the batch) as bytes. pred_gs holds GPU tensors [B, N, ...]; meta is a dict of
    JSON values copied into the header (user, keyframe, release, ...)."""
    import torch
    static = pred_gs.get("_kind") == "static"
    parts, fields, offset = [], [], 0
    for name in STATIC_FIELDS if static else FIELDS:
        value = pred_gs[name][slot].float()  # [N, ...]
        shape = list(value.shape)
        entry = {"name": name, "shape": shape}
        if fmt in ("fp32", "fp16"):
            data = value.to(torch.float32 if fmt == "fp32" else torch.float16).contiguous()
            entry["dtype"] = "float32" if fmt == "fp32" else "float16"
            raw = data.view(torch.uint8).reshape(-1)
        else:
            bits = Q8_BITS.get(name, 8)
            flat = value.reshape(shape[0], -1)  # [N, C]
            low, high = flat.amin(dim=0), flat.amax(dim=0)
            levels = (1 << bits) - 1
            step = torch.where(high > low, (high - low) / levels, torch.ones_like(high))
            q = torch.round((flat - low) / step).clamp_(0, levels).to(torch.int32)
            if bits == 16:  # little-endian uint16 as two bytes
                raw = torch.stack([q & 255, q >> 8], dim=-1).to(torch.uint8).reshape(-1)
            else:
                raw = q.to(torch.uint8).reshape(-1)
            entry.update(dtype=f"uint{bits}", min=low, step=step)
        entry.update(offset=offset, bytes=raw.numel())
        offset += raw.numel()
        parts.append(raw)
        fields.append(entry)
    payload = torch.cat(parts).cpu()  # the one host copy; it waits for the GPU
    for entry in fields:  # per-channel scales to the host only after the payload, in one go
        for key in ("min", "step"):
            if key in entry:
                entry[key] = entry[key].tolist()
    kind = {"kind": "static", **pred_gs["_header"]} if static else {"anchors": [0.0, 1.0]}
    header = json.dumps({"format": fmt, "count": fields[0]["shape"][0], **kind, "fields": fields, **meta},
                        separators=(",", ":")).encode()
    header += b" " * (-(8 + len(header)) % 8)
    return MAGIC + struct.pack("<I", len(header)) + header + payload.numpy().tobytes()


def rewrite(message, **meta):
    """The same SSU1 result with header keys replaced or added (SplatVisor: a restored snapshot's user)."""
    length = struct.unpack_from("<I", message, 4)[0]
    header = json.loads(bytes(message[8:8 + length]))
    header.update(meta)
    text = json.dumps(header, separators=(",", ":")).encode()
    text += b" " * (-(8 + len(text)) % 8)
    return MAGIC + struct.pack("<I", len(text)) + text + bytes(message[8 + length:])


def decode(buffer):
    """(header dict, {field: float32 array}) from encode's bytes."""
    if buffer[:4] != MAGIC:
        raise ValueError("not an SSU1 update")
    length = struct.unpack("<I", buffer[4:8])[0]
    header = json.loads(buffer[8:8 + length])
    base = 8 + length
    out = {}
    for entry in header["fields"]:
        shape = entry["shape"]
        raw = np.frombuffer(buffer, dtype=np.dtype(entry["dtype"]).newbyteorder("<"), offset=base + entry["offset"],
                            count=int(np.prod(shape)))
        if "min" in entry:
            flat = raw.reshape(shape[0], -1).astype(np.float32)
            raw = np.asarray(entry["min"], np.float32) + flat * np.asarray(entry["step"], np.float32)
        out[entry["name"]] = raw.astype(np.float32).reshape(shape)
    return header, out
