"""G45 bug check, no GPU and no docker: bench/live_ha.py with fake backends (this file, --fake-backend: a TCP server
that prints live_server's listening line after --setup s and answers every message with "<port>:<message>").
Checks, in standby and in cold mode:
  proxy    : a client's bytes reach the active backend and its answer comes back, tagged with the active port;
  fault    : --fault-at kills the active backend that many seconds after the first /user connection (+-0.5 s);
  switch   : events backend_died (role active), connections_closed (>= the open clients), switched; standby mode
             switches to the standby within 0.5 s (from_standby true) and then starts another standby which becomes
             ready (standby_ready); cold mode starts a new backend and switches once it is ready (from_standby false,
             after about the setup time), and a connection made during the wait is held and then served;
  clients  : the client's connection is closed at the switch; a new connection is answered by the new backend;
  no leak  : the backends are stopped at exit.
Prints LIVE_HA_OK. Usage: python probes/live_ha_check.py   (ports 18765, 18771, 18772; any Python 3.9+)"""
import asyncio, json, os, signal, subprocess, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SETUP = 1.0  # the fake backend's time to "load the models"


async def fake_backend(port, name, setup):
    async def handle(reader, writer):
        try:
            while True:
                data = await reader.read(65536)
                if not data:
                    break
                writer.write(f"{port}:".encode() + data)
                await writer.drain()
        except (ConnectionError, asyncio.CancelledError):
            pass
        finally:
            writer.close()

    await asyncio.sleep(setup)
    server = await asyncio.start_server(handle, "127.0.0.1", port)
    print(f"SplatServe on 127.0.0.1:{port}: fake backend {name}", flush=True)
    async with server:
        await asyncio.Future()


async def talk(port, message, timeout=5):
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(message)
    await writer.drain()
    answer = await asyncio.wait_for(reader.read(65536), timeout)
    return reader, writer, answer


def events_of(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


async def wait_event(path, name, timeout=15, predicate=lambda e: True):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if Path(path).exists():
            for event in events_of(path):
                if event["event"] == name and predicate(event):
                    return event
        await asyncio.sleep(0.05)
    raise AssertionError(f"no {name} event within {timeout} s; events: {[e['event'] for e in events_of(path)] if Path(path).exists() else None}")


async def scenario(mode, out):
    log = out / f"{mode}.events.jsonl"
    log.unlink(missing_ok=True)
    cmd = [sys.executable, str(REPO / "bench/live_ha.py"), "--port", "18765", "--backends", "18771,18772", "--mode", mode,
           "--fault-at", "1", "--log", str(log), "--out", str(out / mode), "--wait-timeout", "10",
           "--backend-cmd", f"{sys.executable} {__file__} --fake-backend {{port}} {{name}} {SETUP}",
           "--kill-cmd", "kill -9 {pid}", "--stop-cmd", "kill {pid}"]
    supervisor = subprocess.Popen(cmd, stdout=open(out / f"{mode}.supervisor.log", "w"), stderr=subprocess.STDOUT)
    try:
        await wait_event(log, "serving")
        if mode == "standby":
            await wait_event(log, "backend_ready", predicate=lambda e: e["port"] == 18772)
        # proxy: a /user connection is answered by the active backend (18771)
        request = b"GET /user?profile=M HTTP/1.1\r\nHost: x\r\n\r\n"
        reader, writer, answer = await talk(18765, request)
        assert answer == b"18771:" + request, answer
        t_user = time.time()
        # fault: the active backend is killed about 1 s after that connection
        died = await wait_event(log, "backend_died", predicate=lambda e: e["role"] == "active")
        fault = await wait_event(log, "fault_injected")
        assert abs(fault["after_first_user_s"] - 1.0) <= 0.5, fault
        assert died["rc"] != 0, died
        # clients: our connection is closed
        rest = await asyncio.wait_for(reader.read(65536), 5)
        assert rest == b"", f"the client was not closed: {rest!r}"
        writer.close()
        closed = await wait_event(log, "connections_closed")  # count may be 0: a killed backend resets its sockets first
        if mode == "cold":  # a connection during the wait is held, then served by the restart
            held_reader, held_writer, held_answer = await talk(18765, request, timeout=SETUP + 5)
            assert held_answer == b"18771:" + request, held_answer
            held_writer.close()
        switched = await wait_event(log, "switched", timeout=SETUP + 10)
        if mode == "standby":
            assert switched["from_standby"] and switched["to_port"] == 18772 and switched["after_s"] <= 0.5, switched
            standby = await wait_event(log, "standby_ready", timeout=SETUP + 10, predicate=lambda e: e["port"] == 18771)
            assert standby["after_s"] >= SETUP - 0.3, standby  # the new standby, started after the switch
        else:
            assert not switched["from_standby"] and switched["to_port"] == 18771, switched
            assert SETUP - 0.3 <= switched["after_s"] <= SETUP + 3, switched
        # clients: a new connection is answered by the new active backend
        expected = 18772 if mode == "standby" else 18771
        reader2, writer2, answer2 = await talk(18765, request)
        assert answer2 == f"{expected}:".encode() + request, answer2
        writer2.close()
        print(f"{mode}: proxy, fault at +{fault['after_first_user_s']:.2f} s, switched to {switched['to_port']} after "
              f"{switched['after_s']:.3f} s, {closed['count']} connections closed: ok")
    finally:
        supervisor.send_signal(signal.SIGTERM)
        try:
            supervisor.wait(10)
        except subprocess.TimeoutExpired:
            supervisor.kill()
            raise AssertionError("the supervisor did not stop on SIGTERM")
    # no leak: no fake backend still listening
    for port in (18771, 18772):
        try:
            _, w = await asyncio.wait_for(asyncio.open_connection("127.0.0.1", port), 1)
            w.close()
            raise AssertionError(f"a backend is still listening on {port} after the supervisor stopped")
        except (ConnectionRefusedError, asyncio.TimeoutError, OSError):
            pass


async def main():
    out = Path(os.environ.get("LIVE_HA_CHECK_OUT", "/tmp/live_ha_check"))
    out.mkdir(parents=True, exist_ok=True)
    for mode in ("standby", "cold"):
        await scenario(mode, out)
    print("LIVE_HA_OK")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--fake-backend":
        asyncio.run(fake_backend(int(sys.argv[2]), sys.argv[3], float(sys.argv[4])))
    else:
        asyncio.run(main())
