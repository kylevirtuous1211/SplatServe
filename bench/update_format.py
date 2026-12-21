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

Delta streaming (G62, the live server's --delta, S2Tok only): S2Tok's memory only appends tokens of 32 Gaussians each,
so row token * 32 + j names one Gaussian for the whole stream. A user's first message is a static update with one more
field, mask (uint32 per token, bit j set when Gaussian j is visible: opacity above 1/255); every later one is a
static-delta: the tokens changed since the last message (token, mask) and only their visible rows, in token order,
with "base" the keyframe of the message it applies to (encode_rows, changed_tokens, empty_delta; apply rebuilds it).
"""
import json, math, struct

import numpy as np

MAGIC = b"SSU1"
FIELDS = ("xyz", "rot", "scale", "opacity", "rgb")  # pred_gs keys; xyz [N, 2, 3], rot [N, 2, 4], scale [N, 2], opacity [N, 3], rgb [N, 3]
STATIC_FIELDS = ("xyz", "rot", "scale", "opacity", "sh")  # xyz [N, 3], rot [N, 4] wxyz, scale [N, 3] log, opacity [N, 1], sh [N, K, 3]
INDEX_FIELDS = ("token", "mask")  # G62, uint32 [C]
FORMATS = ("fp32", "fp16", "q8")
Q8_BITS = {"xyz": 16}  # every other field 8
PER_TOKEN = 32  # S2Tok's Gaussians per scene token
VISIBLE = 1 / 255  # recon_engines.static_scene's rule: the viewer's cull


def _pack(name, value, fmt):
    """One field [N, ...] as (its header entry, without offset and bytes, and its payload as a uint8 tensor)."""
    import torch
    shape = list(value.shape)
    entry = {"name": name, "shape": shape}
    if name in INDEX_FIELDS:
        entry["dtype"] = "uint32"
        raw = torch.stack([(value >> shift) & 255 for shift in (0, 8, 16, 24)], dim=-1).to(torch.uint8).reshape(-1)
    elif fmt in ("fp32", "fp16"):
        data = value.to(torch.float32 if fmt == "fp32" else torch.float16).contiguous()
        entry["dtype"] = "float32" if fmt == "fp32" else "float16"
        raw = data.view(torch.uint8).reshape(-1)
    else:
        bits = Q8_BITS.get(name, 8)
        flat = value.reshape(shape[0], math.prod(shape[1:]))  # [N, C]
        if shape[0]:
            low, high = flat.amin(dim=0), flat.amax(dim=0)
        else:  # a delta whose changed tokens show nothing
            low = high = flat.new_zeros(flat.shape[1])
        levels = (1 << bits) - 1
        step = torch.where(high > low, (high - low) / levels, torch.ones_like(high))
        q = torch.round((flat - low) / step).clamp_(0, levels).to(torch.int32)
        if bits == 16:  # little-endian uint16 as two bytes
            raw = torch.stack([q & 255, q >> 8], dim=-1).to(torch.uint8).reshape(-1)
        else:
            raw = q.to(torch.uint8).reshape(-1)
        entry.update(dtype=f"uint{bits}", min=low, step=step)
    return entry, raw


def _message(head, packed, meta):
    """SSU1 bytes: the header head + fields + meta, the packed fields' payloads one after another."""
    import torch
    fields, offset = [], 0
    for entry, raw in packed:
        entry.update(offset=offset, bytes=raw.numel())
        offset += raw.numel()
        fields.append(entry)
    payload = torch.cat([raw for _, raw in packed]).cpu().numpy().tobytes() if packed else b""  # the one host copy
    for entry in fields:  # per-channel scales to the host only after the payload, in one go
        for key in ("min", "step"):
            if key in entry:
                entry[key] = entry[key].tolist()
    header = json.dumps({**head, "fields": fields, **meta}, separators=(",", ":")).encode()
    header += b" " * (-(8 + len(header)) % 8)
    return MAGIC + struct.pack("<I", len(header)) + header + payload


def encode(pred_gs, slot, fmt, meta):
    """One user's update (row slot of the batch) as bytes. pred_gs holds GPU tensors [B, N, ...]; meta is a dict of
    JSON values copied into the header (user, keyframe, release, ...)."""
    static = pred_gs.get("_kind") == "static"
    packed = [_pack(name, pred_gs[name][slot].float(), fmt) for name in (STATIC_FIELDS if static else FIELDS)]
    kind = {"kind": "static", **pred_gs["_header"]} if static else {"anchors": [0.0, 1.0]}
    return _message({"format": fmt, "count": packed[0][0]["shape"][0], **kind}, packed, meta)


def encode_rows(rows, tokens, fmt, meta):
    """G62: (SSU1 bytes, the fields they carry before quantisation) from rows, every Gaussian of an S2Tok scene in
    token order ({STATIC_FIELDS name: [T * 32, ...]}). tokens None: a full message, the static update of the visible
    rows plus every token's mask; else the ascending int64 indices of the tokens to send, as a static-delta (meta
    carries its base)."""
    import torch
    visible = rows["opacity"].reshape(-1, PER_TOKEN) > VISIBLE  # [T, 32]
    index = torch.arange(visible.shape[0], device=visible.device) if tokens is None else tokens
    visible = visible[index]
    bit = torch.arange(PER_TOKEN, device=visible.device)
    picked = (index[:, None] * PER_TOKEN + bit)[visible]
    carried = {"mask": (visible.long() << bit).sum(dim=1)}
    if tokens is not None:
        carried = {"token": tokens, **carried}
    carried.update({name: rows[name][picked] for name in STATIC_FIELDS})
    packed = [_pack(name, value, fmt) for name, value in carried.items()]
    head = {"format": fmt, "count": int(picked.numel()), "kind": "static" if tokens is None else "static-delta"}
    return _message(head, packed, meta), carried


def changed_tokens(rows, mirror):
    """G62: the ascending indices of the tokens whose rows differ in any field from mirror's (the rows the user last
    received), and of every token past mirror's (just admitted)."""
    import torch
    old = mirror["opacity"].shape[0] // PER_TOKEN
    changed = torch.ones(rows["opacity"].shape[0] // PER_TOKEN, dtype=torch.bool, device=rows["opacity"].device)
    differs = [(rows[name][:old * PER_TOKEN] != mirror[name]).flatten(1).any(dim=1) for name in STATIC_FIELDS]
    changed[:old] = torch.stack(differs).any(dim=0).reshape(old, PER_TOKEN).any(dim=1)
    return changed.nonzero()[:, 0]


def empty_delta(meta):
    """G62: a static-delta that changes nothing (a gated or parked keyframe), no payload."""
    return _message({"format": "q8", "count": 0, "kind": "static-delta"}, [], meta)


def rewrite(message, **meta):
    """The same SSU1 result with header keys replaced or added (SplatVisor: a restored snapshot's user)."""
    length = struct.unpack_from("<I", message, 4)[0]
    header = json.loads(bytes(message[8:8 + length]))
    header.update(meta)
    text = json.dumps(header, separators=(",", ":")).encode()
    text += b" " * (-(8 + len(text)) % 8)
    return MAGIC + struct.pack("<I", len(text)) + text + bytes(message[8 + length:])


def decode(buffer):
    """(header dict, {field: array}) from encode's bytes: float32, but uint32 for G62's index fields."""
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
            flat = raw.reshape(shape[0], int(np.prod(shape[1:]))).astype(np.float32)
            raw = np.asarray(entry["min"], np.float32) + flat * np.asarray(entry["step"], np.float32)
        out[entry["name"]] = (raw.astype(np.uint32) if entry["dtype"] == "uint32" else raw.astype(np.float32)).reshape(shape)
    return header, out


def apply(state, header, fields):
    """G62, a client's side: the scene after one --delta message, {"mask": uint32 [T], STATIC_FIELDS name: [T * 32,
    ...]} with the rows the masks hide at 0. state is None before the first message; a full one (kind static) replaces
    it. fields are decode's arrays, or any float rows with the same names."""
    if header["kind"] == "static":
        tokens = np.arange(len(fields["mask"]))
        state = {"mask": np.zeros(0, np.uint32),
                 **{name: np.zeros((0, *fields[name].shape[1:]), np.float32) for name in STATIC_FIELDS}}
    elif not fields:
        return state
    else:
        tokens = fields["token"].astype(np.int64)
    count = max(len(state["mask"]), int(tokens.max()) + 1 if len(tokens) else 0)
    mask = np.zeros(count, np.uint32)
    mask[:len(state["mask"])] = state["mask"]
    mask[tokens] = fields["mask"]
    bits = (fields["mask"].astype(np.int64)[:, None] >> np.arange(PER_TOKEN)) & 1
    slots = tokens[:, None] * PER_TOKEN + np.arange(PER_TOKEN)
    out = {"mask": mask}
    for name in STATIC_FIELDS:
        rows = np.zeros((count * PER_TOKEN, *state[name].shape[1:]), np.float32)
        rows[:len(state[name])] = state[name]
        rows[slots.ravel()] = 0
        rows[slots[bits.astype(bool)]] = fields[name]
        out[name] = rows
    return out
