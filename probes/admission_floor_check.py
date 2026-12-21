"""G51 bug check, no GPU: the live server's admission rule (Server.fits, as a join calls it) with --service-floor.
Ten users at 1 Hz ask to join while the measured estimate is an empty S2Tok scene's 60 ms (G46), margin 0.89:
  floor 0      all ten are admitted (G46's behaviour);
  floor 0.157  five are admitted and the sixth to the tenth refused (G45b's full-scene update: 5 x 0.157 <= 0.89 < 6 x);
  an estimate above the floor is charged as measured (0.2 s: four).
Prints ADMISSION_FLOOR_OK. Usage (in the s2tok-live image, no --gpus): python -B probes/admission_floor_check.py"""
import argparse, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))
import live_server


def admitted(floor, estimate=0.060, offered=10, margin=0.89):
    server = live_server.Server.__new__(live_server.Server)
    server.args = argparse.Namespace(service_floor=floor, admission_margin=margin)
    server.service_estimate, server.users, server.pending = estimate, {}, {}
    for rank in range(offered):
        if server.fits(1.0):
            server.users[rank] = live_server.User(rank, None, 0.0, 1.0, None, 1.0)
    return len(server.users)


for floor, estimate, expected in ((0.0, 0.060, 10), (0.157, 0.060, 5), (0.157, 0.2, 4)):
    got = admitted(floor, estimate)
    assert got == expected, f"floor {floor}, estimate {estimate}: admitted {got}, expected {expected}"
print("ADMISSION_FLOOR_OK")
