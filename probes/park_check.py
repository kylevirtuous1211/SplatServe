"""G58's bug check on the CPU: Server.parked() parks only a user whose S2Tok memory is full, who has a result to resend,
and only under --park; update_format.rewrite keeps the payload and replaces the header keys. Prints PARK_OK."""
import argparse, json, struct, sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))
import live_server, update_format  # noqa: E402

server = live_server.Server.__new__(live_server.Server)
server.engine = SimpleNamespace(model=SimpleNamespace(config=SimpleNamespace(max_scene_tokens=4000)))
user = SimpleNamespace(previous={"tokens": torch.zeros(4000, 1)}, last_message=b"x")
cases = [(True, 4000, b"x", True), (True, 3999, b"x", False), (False, 4000, b"x", False), (True, 4000, None, False)]
for park, tokens, message, expected in cases:
    server.args = argparse.Namespace(park=park)
    user.previous, user.last_message = {"tokens": torch.zeros(tokens, 1)}, message
    assert server.parked(user) == expected, (park, tokens, message)
user.previous = None
assert not server.parked(user)

payload = bytes(range(16))
header = json.dumps({"keyframe": 3, "user": 1, "count": 2}).encode()
header += b" " * (-(8 + len(header)) % 8)
message = b"SSU1" + struct.pack("<I", len(header)) + header + payload
again = update_format.rewrite(message, keyframe=9, release=1.5, server_end=2.5, parked=True)
length = struct.unpack_from("<I", again, 4)[0]
fields = json.loads(again[8:8 + length])
assert fields["keyframe"] == 9 and fields["parked"] is True and fields["count"] == 2 and again.endswith(payload)
print("PARK_OK")
