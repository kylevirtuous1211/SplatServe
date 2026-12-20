# The update format (SSU1)

One message is one StreamSplat update for one user: the Gaussians predicted from the user's (previous, new) keyframe pair.
The server sends it as one WebSocket binary frame on `ws://<server>/user/<rank>` (`bench/capacity.py --stream`), and the viewers save it as one `.ssu` file (`bench/stream_client.py --record`).
The Python encoder and decoder are `bench/update_format.py`; `probes/update_format_check.py` checks them.

## Layout

All numbers are little-endian.

| Bytes | Content |
|---|---|
| 0-3 | `SSU1` |
| 4-7 | uint32 `L`, the length of the JSON header |
| 8 to 8+L | the JSON header (UTF-8), padded with spaces so that the payload starts at a multiple of 8 |
| 8+L to end | the payload: the fields one after another, each C-contiguous, at the header's `offset` (bytes from the payload start); every offset is a multiple of 4 |

The header:

```json
{"format": "q8", "count": 73728, "anchors": [0.0, 1.0],
 "user": 3, "keyframe": 17, "release": 1795957713.89, "server_end": 1795957713.95,
 "fields": [{"name": "xyz", "shape": [73728, 2, 3], "dtype": "uint16", "offset": 0, "bytes": 884736,
             "min": [6 numbers], "step": [6 numbers]}, ...]}
```

- `format`: `fp32`, `fp16` or `q8`.
- `user`, `keyframe`: the user's rank and the index of the new keyframe (the pair is `keyframe - 1`, `keyframe`).
- `release`, `server_end`: Unix times (s) when the keyframe was released and when the server finished the update.
- `fields`: always in the order `xyz`, `rot`, `scale`, `opacity`, `rgb`; `dtype` is `float32`, `float16`, `uint16` or `uint8`.
- In `q8`, a field is stored as unsigned integers `q`, one channel per entry of the flattened trailing axes (`xyz` has 6 channels: static x, y, z, then velocity x, y, z), and `value = min[c] + q * step[c]`. `xyz` uses uint16, every other field uint8.

With OptD's 73,728 Gaussians a message is about 6.49 MB in `fp32`, 3.24 MB in `fp16` and 2.07 MB in `q8`.

## The fields

`count` Gaussians: the first half come from the older keyframe (anchor time 0), the second half from the newer one (anchor time 1).
For a time `t` (0 at the older keyframe, 1 at the newer) and a Gaussian with anchor `a`, let `dt = t - a`. StreamSplat's renderer (`third_party/StreamSplat/gaussian_renderer_dynamic/__init__.py`, `render`) computes:

| Field | Shape | At time t |
|---|---|---|
| `xyz` | [N, 2, 3] | position `xyz[:, 0] + dt * xyz[:, 1]` (static position plus velocity) |
| `rot` | [N, 2, 4] | quaternion (w, x, y, z) `rot[:, 0] + dt * rot[:, 1]`, used as is: StreamSplat's rasterizer does not normalise it (`forward.cu`, `computeCov3D`), so a viewer that does draws different shapes |
| `scale` | [N, 2] | scales `(s0, (s0 + s1) / 2, s1)` for x, y, z |
| `opacity` | [N, 3] | `o0 * sigmoid(-o1 * (abs(dt) - o2)) / sigmoid(o1 * o2)` with `(o0, o1, o2) = opacity[:, 0:3]` |
| `rgb` | [N, 3] | colour in 0..1, no spherical harmonics |

The position's second coordinate is a normalised inverse depth: where it lies in 0..1, the depth is `1 / (y * 9.8 + 0.2)`; elsewhere the renderer moves the Gaussian out of view (`y - 10`).
The camera is fixed and orthographic: rotation `[[1, 0, 0], [0, 0, 1], [0, -1, 0]]` (world y is the viewing direction), no translation, the view spanning -1..1 in x and z, near 0 and far 10; the image is 288 x 512, background grey 0.5.

## Static scenes

A static update carries the user's whole scene so far instead of one view: S2Tok's live server (`bench/recon_engines.py`, `static_scene`) sends one per keyframe.
It uses the same container, formats and q8 rule, and every update replaces the previous one; the count can grow or shrink from update to update.
The header has `"kind": "static"` and no `anchors`, plus:

- `sh_degree`: the spherical-harmonics degree `d` (1 for S2Tok), so each Gaussian has `K = (d + 1)^2` coefficients per colour channel.
- `capacity`: the most Gaussians this stream can ever send (S2Tok: Gaussians per token times its scene-token limit, 128,000 by default); `count <= capacity`.
- `center`, `radius`: the median position and the 90th-percentile distance from it, for the viewer's camera.
- `tokens`, `max_tokens`: how many tokens the user's scene memory holds and its limit; the user page's scan game (G50) shows `tokens / max_tokens`.

| Field | Shape | Content |
|---|---|---|
| `xyz` | [N, 3] | world position |
| `rot` | [N, 4] | quaternion (w, x, y, z), to be normalised |
| `scale` | [N, 3] | natural log of the standard deviations along the rotated x, y, z axes |
| `opacity` | [N, 1] | opacity, already activated, in 0..1 |
| `sh` | [N, K, 3] | spherical-harmonics coefficients in the 3DGS convention: colour = 0.5 + the SH evaluation, `sh[:, 0]` is `f_dc` |

The world frame is the first keyframe's camera with OpenCV axes (x right, y down, z forward), up to an unknown global scale.
The server sends only the Gaussians with opacity above 1/255, the ones a viewer would draw.
The viewer (`viewer/src/ssu/ssu.ts`, `evaluateStatic`) sizes its buffers for `capacity` at the first update, writes each update's rows over them and zeroes the rows past its count.
It draws them with a 50 degree perspective camera that starts at the first keyframe's camera facing `center` and turns around it, and it sets that view once, so later updates do not move it.

## Delta streaming

With `--delta` (G62, S2Tok only, off by default) the live server sends each user its scene once and then only what changed.
S2Tok's memory only appends tokens, 32 Gaussians each, and under the partial update (`--active-tokens`) the tokens it does not run keep their Gaussians bit for bit, so row `token * 32 + j` names one Gaussian for the whole stream.
The viewer does not read these messages; only `bench/update_format.py` (`apply`) and `probes/live_client.py` do, and `probes/delta_check.py` checks them.

Two extra fields carry the row names, both `uint32` and stored before the Gaussians:

| Field | Shape | Content |
|---|---|---|
| `token` | [C] | the token indices this message carries, ascending |
| `mask` | [C] | bit `j` set when the token's Gaussian `j` is visible (opacity above 1/255, the rule above) |

- The first message after a join, a reset, a snapshot restore or a migration is full: a static update as above, plus `mask` for every token (`C` = `tokens`, no `token` field).
  Its rows are the same visible rows in token order, so it costs 4 bytes per token more than a plain static update.
- Every later message has `"kind": "static-delta"` and `"base": k`, the keyframe of the user's previous message, which it applies to.
  It carries every token whose rows differ from the user's previous message in any field, plus every new token, and only their visible rows, in token order; `count` is that number of rows.
- A client writes each carried token's visible rows at `token * 32 + j` for the set bits `j` in order, and sets the token's other rows to 0, so they are not drawn.
  Tokens not carried keep their rows, and a token past the current end grows the scene.
- Each message's q8 `min` and `step` are its own rows' ranges, so a delta's values are decoded with its own scales, not with the full message's.
- A keyframe the server skips (G61's `--novelty` gate, or `--park`) sends a static-delta with `count` 0 and no fields.
  It changes nothing but moves `base` on.
- The server queues these messages in order and never drops one, and a full message replaces any still queued.
  A delta whose `base` is not the client's last keyframe is a protocol error.
- A snapshot restore drops the deltas still queued and sends the snapshot's picture at once: the session's last full message, with `"keyframe": -1` and `"restored"`.
  That message is outside the chain: no delta applies to it, and the next message is full.
