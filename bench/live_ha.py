"""SplatServe HA (issue #42, G45): the public port is held by this process, a TCP proxy and supervisor, never by a
server. Behind it run one or two live servers (bench/live_server.py, each in its own container as bench/live.sh
starts them): the active one gets every connection; in standby mode a second one is set up and warmed up beside it
and waits. When the active server's process dies (a crash, an OOM kill, `docker kill`), the supervisor

  1. switches the active backend: to the standby (standby mode) or to a new server it starts and waits for (cold),
  2. closes every client connection, so that browsers see an abnormal close and reconnect (viewer/src/ssu/user-client.ts),
     landing on the new backend,
  3. in standby mode starts another standby in the background, to be redundant again.

The proxy copies bytes and knows nothing of WebSocket or SSU1, so the pages, the dashboard and splatctl keep their
URLs; only the start command changes (bench/live_ha.sh for bench/live.sh). G44 measured the same two recoveries on
bench/capacity.py's simulated users (cold 13 s and 11-12 keyframes lost, standby 1.3 s and none, on meow4).

  python bench/live_ha.py [--port 8765] [--backends 8771,8772] [--mode cold|standby] [--fault-at S] [--log events.jsonl]
                          [--out outputs/live/ha] -- <bench/live_server.py arguments>

--fault-at S kills the active server S seconds after the first /user connection (`docker kill --signal=KILL`): the
experiment's fault, a process dying as the OS sees it. Events (one JSON line each, --log): backend_start, backend_ready,
backend_died, switched, connections_closed, standby_ready, first_user, fault_injected, waiting_refused.

Environment: STREAMSPLAT_IMAGE (default streamsplat:5d686e9), DOCKER_GPUS (default "--gpus all"; meow4's Docker 29
needs "--device nvidia.com/gpu=all"), CUDA_CHECKPOINT (as live.sh). For probes/live_ha_check.py, which runs without
docker, --backend-cmd and --kill-cmd replace the docker commands.
"""
import argparse, asyncio, json, os, shlex, signal, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
READY_MARK = "SplatServe on "  # live_server.py prints this once it listens, after its warm-up


def now():
    return time.time()


class Backend:
    def __init__(self, port, name):
        self.port, self.name = port, name
        self.proc, self.pid, self.rc = None, None, None
        self.ready, self.dead = asyncio.Event(), asyncio.Event()
        self.started_at, self.ready_at, self.died_at = None, None, None


class Supervisor:
    def __init__(self, args, extra):
        self.args, self.extra = args, extra
        self.ports = [int(p) for p in args.backends.split(",")]
        self.generation = 0
        self.active, self.standby = None, None
        self.active_ready = asyncio.Event()  # set while there is a ready active backend
        self.clients = set()  # the writers (client side and backend side) of the connections being proxied
        self.backends = []  # every backend started, for the stop at exit
        self.stopping = False
        self.first_user_at, self.fault_task = None, None
        self.log_file = open(args.log, "a") if args.log else None
        self.out = Path(args.out)
        self.out.mkdir(parents=True, exist_ok=True)

    # -- events ---------------------------------------------------------------------------------------------------
    def log(self, event, **fields):
        record = {"t": now(), "event": event, **fields}
        line = json.dumps(record)
        print(f"{time.strftime('%H:%M:%S')} {event} {json.dumps(fields)}", flush=True)
        if self.log_file:
            self.log_file.write(line + "\n")
            self.log_file.flush()

    # -- backends -------------------------------------------------------------------------------------------------
    def docker_command(self, backend):
        """bench/live.sh's docker run, with the port, the name and the GPU flag as parameters."""
        a = self.args
        if a.backend_cmd:
            return shlex.split(a.backend_cmd.format(port=backend.port, name=backend.name)) + self.extra
        streamsplat = (REPO / "third_party/StreamSplat").resolve()
        video = (REPO / "third_party/data/kitti360/kitti360.mp4").resolve()
        home = Path.home()
        cmd = ["docker", "run", "--rm", "--init", "--name", backend.name,
               *os.environ.get("DOCKER_GPUS", "--gpus all").split(), "--network", "host", "--ipc=host",
               "--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp", "-e", "TORCH_HOME=/torch_home",
               "-e", "HF_HUB_OFFLINE=1", "-e", "PYTHONUNBUFFERED=1",
               "-v", f"{REPO}:{REPO}:ro", "-v", f"{REPO}/outputs:{REPO}/outputs", "-v", f"{streamsplat}:{streamsplat}:ro",
               "-v", f"{home}/.cache/torch:/torch_home:ro", "-v", f"{video}:{video}:ro"]
        if os.environ.get("CUDA_CHECKPOINT"):
            cmd += ["-v", f"{Path(os.environ['CUDA_CHECKPOINT']).resolve()}:/usr/local/bin/cuda-checkpoint:ro"]
        cmd += ["-w", str(REPO), os.environ.get("STREAMSPLAT_IMAGE", "streamsplat:5d686e9"),
                "python", "-O", "bench/live_server.py", "--port", str(backend.port), "--video", str(video), *self.extra]
        return cmd

    def kill_command(self, backend):
        template = self.args.kill_cmd or "docker kill --signal=KILL {name}"
        return shlex.split(template.format(name=backend.name, pid=backend.pid or 0, port=backend.port))

    async def start_backend(self, port, role):
        self.generation += 1
        backend = Backend(port, f"splatserve-ha-{port}-{self.generation}")
        backend.started_at = now()
        log_path = self.out / f"{backend.name}.log"
        backend.proc = await asyncio.create_subprocess_exec(*self.docker_command(backend), stdout=asyncio.subprocess.PIPE,
                                                            stderr=asyncio.subprocess.STDOUT, stdin=asyncio.subprocess.DEVNULL)
        backend.pid = backend.proc.pid
        self.backends.append(backend)
        self.log("backend_start", role=role, port=port, name=backend.name, pid=backend.pid, log=str(log_path))
        asyncio.ensure_future(self.watch_backend(backend, log_path))
        return backend

    async def watch_backend(self, backend, log_path):
        """Copies the backend's output to its log; marks it ready at live_server's listening line, dead at exit."""
        with open(log_path, "wb") as log:
            while True:
                line = await backend.proc.stdout.readline()
                if not line:
                    break
                log.write(line)
                log.flush()
                if not backend.ready.is_set() and READY_MARK in line.decode("utf-8", "replace"):
                    backend.ready_at = now()
                    backend.ready.set()
                    self.log("backend_ready", port=backend.port, name=backend.name,
                             setup_s=round(backend.ready_at - backend.started_at, 3))
        backend.rc = await backend.proc.wait()
        backend.died_at = now()
        backend.dead.set()
        self.log("backend_died", port=backend.port, name=backend.name, rc=backend.rc,
                 role="shutdown" if self.stopping else "active" if backend is self.active
                 else "standby" if backend is self.standby else "retired")
        if self.stopping:
            return
        if backend is self.active:
            await self.failover(backend)
        elif backend is self.standby:  # a standby that died on its own: replace it
            self.standby = None
            if self.args.mode == "standby":
                self.standby = await self.start_backend(self.other_port(self.active.port if self.active else None), "standby")

    def other_port(self, port):
        return next(p for p in self.ports if p != port) if port is not None else self.ports[1]

    async def failover(self, dead):
        """The active backend died: switch, close the clients, restore redundancy."""
        self.active, self.active_ready = None, asyncio.Event()
        replacement, waited_for_start = None, False
        if self.args.mode == "standby" and self.standby is not None:
            replacement, self.standby = self.standby, None
        else:  # cold: a new server from nothing (also standby mode when the standby is not there yet)
            replacement, waited_for_start = await self.start_backend(dead.port, "restart"), True
        closed = await self.close_clients()
        self.log("connections_closed", count=closed)
        await replacement.ready.wait()
        if replacement.dead.is_set():  # it died before serving: give up on it, try once more cold
            self.log("switch_failed", port=replacement.port, name=replacement.name)
            replacement = await self.start_backend(dead.port, "restart")
            await replacement.ready.wait()
        self.active = replacement
        self.active_ready.set()
        self.log("switched", to_port=replacement.port, name=replacement.name, after_s=round(now() - dead.died_at, 3),
                 from_standby=not waited_for_start)
        if self.args.mode == "standby":
            self.standby = await self.start_backend(self.other_port(replacement.port), "standby")
            asyncio.ensure_future(self.note_standby_ready(self.standby, dead.died_at))

    async def note_standby_ready(self, standby, since):
        await standby.ready.wait()
        if standby is self.standby:
            self.log("standby_ready", port=standby.port, name=standby.name, after_s=round(now() - since, 3))

    async def close_clients(self):
        clients, self.clients = list(self.clients), set()
        for writer in clients:
            try:
                writer.close()
            except Exception:
                pass
        return len(clients)

    # -- fault injection ------------------------------------------------------------------------------------------
    def saw_first_user(self):
        if self.first_user_at is not None:
            return
        self.first_user_at = now()
        self.log("first_user")
        if self.args.fault_at > 0:
            self.fault_task = asyncio.ensure_future(self.inject_fault())

    async def inject_fault(self):
        await asyncio.sleep(self.args.fault_at)
        target = self.active
        if target is None:
            self.log("fault_skipped", reason="no active backend")
            return
        at = now()
        proc = await asyncio.create_subprocess_exec(*self.kill_command(target), stdout=asyncio.subprocess.DEVNULL,
                                                    stderr=asyncio.subprocess.DEVNULL)
        rc = await proc.wait()
        self.log("fault_injected", port=target.port, name=target.name, at=at, after_first_user_s=round(at - self.first_user_at, 3),
                 kill_rc=rc)

    # -- proxy ----------------------------------------------------------------------------------------------------
    async def handle_client(self, reader, writer):
        peer = writer.get_extra_info("peername")
        try:
            first = await asyncio.wait_for(reader.read(65536), timeout=10)  # the HTTP request line and headers
        except (asyncio.TimeoutError, ConnectionError):
            writer.close()
            return
        if not first:
            writer.close()
            return
        if b"GET /user" in first.split(b"\r\n", 1)[0]:
            self.saw_first_user()
        if not self.active_ready.is_set():  # cold mode, between the death and the new server: hold the connection
            try:
                await asyncio.wait_for(self.active_ready.wait(), timeout=self.args.wait_timeout)
            except asyncio.TimeoutError:
                self.log("waiting_refused", peer=str(peer))
                writer.close()
                return
        backend = self.active
        try:
            up_reader, up_writer = await asyncio.open_connection("127.0.0.1", backend.port)
        except OSError as error:
            self.log("connect_failed", port=backend.port, error=str(error))
            writer.close()
            return
        self.clients.add(writer)
        self.clients.add(up_writer)
        up_writer.write(first)

        async def pump(src, dst):
            try:
                while True:
                    data = await src.read(65536)
                    if not data:
                        break
                    dst.write(data)
                    await dst.drain()
            except (ConnectionError, OSError):  # not CancelledError: the shutdown must be able to cancel a pump
                pass
            finally:
                try:
                    dst.close()
                except Exception:
                    pass

        await asyncio.gather(pump(reader, up_writer), pump(up_reader, writer))
        self.clients.discard(writer)
        self.clients.discard(up_writer)

    # -- lifecycle ------------------------------------------------------------------------------------------------
    async def run(self):
        self.active = await self.start_backend(self.ports[0], "primary")
        if self.args.mode == "standby":
            self.standby = await self.start_backend(self.ports[1], "standby")
            asyncio.ensure_future(self.note_standby_ready(self.standby, self.standby.started_at))
        server = await asyncio.start_server(self.handle_client, self.args.host, self.args.port)
        self.log("listening", host=self.args.host, port=self.args.port, mode=self.args.mode, backends=self.ports)
        await self.active.ready.wait()
        if not self.active.dead.is_set():
            self.active_ready.set()
            self.log("serving", port=self.active.port)
        stop = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, stop.set)
        await stop.wait()
        self.stopping = True
        self.log("stopping")
        server.close()  # no wait_closed(): Python 3.12's waits for every proxied connection to end
        for backend in self.backends:  # the active, the standby and any replacement still setting up
            if not backend.dead.is_set():
                stopper = await asyncio.create_subprocess_exec(*self.stop_command(backend), stdout=asyncio.subprocess.DEVNULL,
                                                               stderr=asyncio.subprocess.DEVNULL)
                await stopper.wait()
                try:
                    await asyncio.wait_for(backend.dead.wait(), 10)
                except asyncio.TimeoutError:
                    self.log("stop_timeout", name=backend.name)
        await self.close_clients()
        self.log("stopped")

    def stop_command(self, backend):
        template = self.args.stop_cmd or "docker stop -t 5 {name}"
        return shlex.split(template.format(name=backend.name, pid=backend.pid or 0, port=backend.port))


def parse(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765, help="the public port, as bench/live.sh's default")
    parser.add_argument("--backends", default="8771,8772", help="the two servers' ports on loopback")
    parser.add_argument("--mode", choices=["cold", "standby"], default="standby")
    parser.add_argument("--fault-at", type=float, default=0, help="kill the active server this many s after the first /user")
    parser.add_argument("--wait-timeout", type=float, default=60, help="cold: how long a new connection waits for the restart")
    parser.add_argument("--log", help="events, one JSON line each")
    parser.add_argument("--out", default="outputs/live/ha", help="the backends' logs")
    parser.add_argument("--backend-cmd", help="test hook: command starting a backend, with {port} and {name}; replaces docker run")
    parser.add_argument("--kill-cmd", help="test hook: the fault, with {name}, {pid}, {port}; default docker kill --signal=KILL {name}")
    parser.add_argument("--stop-cmd", help="test hook: stopping a backend at exit; default docker stop -t 5 {name}")
    if "--" in argv:
        split = argv.index("--")
        argv, extra = argv[:split], argv[split + 1:]
    else:
        extra = []
    return parser.parse_args(argv), extra


def main():
    args, extra = parse(sys.argv[1:])
    asyncio.run(Supervisor(args, extra).run())


if __name__ == "__main__":
    main()
