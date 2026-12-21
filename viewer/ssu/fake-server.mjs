#!/usr/bin/env node
// A fake SplatServe server for developing the browser side without a GPU (G28, issue #3).
// It speaks the protocol of issue #20 and answers each uploaded keyframe with a recorded
// StreamSplat update (G20's .ssu files), so the pages can be built and tested now and then
// pointed at the real server by changing only its address.
//
//   node ssu/fake-server.mjs [--port 8765] [--rec ../outputs/streaming/G20/record/q8] [--capacity 4]
//                            [--period 1] [--quality 17.7] [--service-ms 65] [--sim-users 0]
//                            [--log events.jsonl] [--metrics-dir dir]
//
// Routes (WebSocket only, ws://localhost:8765):
//   /user      one browser per user: admitted / capture / config, SSU1 results; it sends JPEG
//              keyframes after each capture and {"event":"shown"} after first drawing a result
//   /control   dashboards: snapshot / admitted / rejected / config / left / update / shown / drop / error
//   /control?preview=1   also forwards every SSU1 result (our extension, proposed in #20, not agreed yet)
//
// What is fake: the reconstruction (a recorded update, user rank % recorded users, keyframe
// k % 60, with its header rewritten), the service time (service-ms with jitter, no queueing
// between users) and the GPU memory (G16's scale: 4,534 MiB plus 25 MiB per user).
// --sim-users N adds N users inside the server that upload and confirm on their own, so a
// dashboard has something to show without browsers or cameras.
//
// Measurement hooks (G28, not part of #20): --log writes every /control event as one JSON line;
// --metrics-dir accepts POST /metrics from the pages' measurement mode and saves <arm>-run<n>.json.
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { acceptUpgrade } from './ws-mini.mjs';

// ---- options ----
const argv = process.argv.slice(2);
const opt = (name, def) => { const i = argv.indexOf(`--${name}`); return i >= 0 ? argv[i + 1] : def; };
const PORT = parseInt(opt('port', '8765'));
const REC = opt('rec', '../outputs/streaming/G20/record/q8');   // G20's recordings, run from viewer/
const CAPACITY = parseInt(opt('capacity', '4'));
const PERIOD = parseFloat(opt('period', '1'));
const QUALITY = parseFloat(opt('quality', '17.7'));   // dB, G24: novel frames at one keyframe per second
const SERVICE_MS = parseFloat(opt('service-ms', '65'));
const SIM_USERS = parseInt(opt('sim-users', '0'));
const LOG = opt('log', null);
const METRICS_DIR = opt('metrics-dir', null);
const MAX_JPEG = 1 << 20;
const SEND_LIMIT = 4 << 20;   // bytes still queued for a user; above it a result is dropped ("send")
const W = 512, H = 288;

const now = () => Date.now() / 1000;

// ---- recorded updates: rec/user<r>/<kf:04d>.ssu ----
if (!fs.existsSync(REC)) {
    console.error(`no recordings at ${REC}: run G20's step 2 (experiments/streaming/run_G20_stream-updates.sh), `
        + 'or unpack its q8 recordings there as user<r>/<keyframe>.ssu, or pass --rec <folder>');
    process.exit(2);
}
const recUsers = fs.readdirSync(REC).filter((d) => /^user\d+$/.test(d)).sort();
const recFiles = recUsers.map((d) => fs.readdirSync(path.join(REC, d)).filter((f) => f.endsWith('.ssu')).sort());
if (recUsers.length === 0) throw new Error(`no user*/ folders in ${REC}`);

// A recorded update with its header rewritten for this user and keyframe (SSU1: magic, uint32 L,
// JSON header padded so the payload starts at a multiple of 8, payload unchanged).
function resultFor(rank, keyframe, release, serverEnd) {
    const r = rank % recUsers.length, files = recFiles[r];
    const buf = fs.readFileSync(path.join(REC, recUsers[r], files[keyframe % files.length]));
    const L = buf.readUInt32LE(4);
    const header = JSON.parse(buf.subarray(8, 8 + L).toString('utf8'));
    Object.assign(header, { user: rank, keyframe, release, server_end: serverEnd, fake: true });
    let json = JSON.stringify(header);
    json += ' '.repeat((8 - ((8 + Buffer.byteLength(json)) % 8)) % 8);
    const len = Buffer.alloc(4);
    len.writeUInt32LE(Buffer.byteLength(json));
    return Buffer.concat([buf.subarray(0, 4), len, Buffer.from(json, 'utf8'), buf.subarray(8 + L)]);
}

// ---- state ----
const users = new Map();      // rank -> user
const controls = new Set();   // { conn, preview }
let rejected = 0;

const load = () => users.size * (SERVICE_MS / 1000) / PERIOD;   // planned share of GPU time
const reservedBytes = () => (4534 + 25 * users.size) * 1024 * 1024;
const logStream = LOG ? fs.createWriteStream(LOG, { flags: 'a' }) : null;
const toControls = (msg) => {
    const s = JSON.stringify({ t: now(), ...msg });
    logStream?.write(s + '\n');
    for (const c of controls) c.conn.send(s);
};
const state = (u) => ({ rank: u.rank, join: u.join, period: u.period, quality: u.quality });

function freeRank() { let r = 0; while (users.has(r)) r++; return r; }

function admit(conn, sim) {
    if (users.size >= CAPACITY) {
        rejected++;
        toControls({ event: 'rejected', load: load() });
        if (conn) conn.close(4001, 'server full');
        return null;
    }
    const rank = freeRank();
    const u = { rank, conn, sim, join: now(), period: PERIOD, quality: QUALITY, next: 0, waiting: null, release: new Map(), timer: null };
    users.set(rank, u);
    if (conn) conn.sendJson({ event: 'admitted', t: now(), rank, period: u.period, quality: u.quality, width: W, height: H });
    toControls({ event: 'admitted', ...state(u), load: load() });
    log(`user ${rank} ${sim ? '(simulated) ' : ''}admitted, ${users.size}/${CAPACITY}`);
    // Stagger users across the period like the real server: rank r starts r/capacity into it.
    const offset = ((rank % CAPACITY) / CAPACITY) * u.period * 1000;
    u.timer = setTimeout(() => { capture(u); u.timer = setInterval(() => capture(u), u.period * 1000); }, offset);
    return u;
}

function leave(u, why) {
    if (!users.has(u.rank)) return;
    clearTimeout(u.timer); clearInterval(u.timer);
    users.delete(u.rank);
    toControls({ event: 'left', rank: u.rank });
    log(`user ${u.rank} left (${why}), ${users.size}/${CAPACITY}`);
}

// Ask for the next keyframe. A keyframe not uploaded by the next capture is dropped ("queue").
function capture(u) {
    if (u.waiting !== null) toControls({ event: 'drop', rank: u.rank, keyframe: u.waiting, stage: 'queue' });
    const k = u.next++;
    u.waiting = k;
    if (u.conn) u.conn.sendJson({ event: 'capture', t: now(), keyframe: k });
    else setTimeout(() => uploaded(u, Buffer.alloc(0)), 15 + Math.random() * 10);   // a simulated upload
}

// A JPEG arrived. Keyframe 0 only starts the pair; from 1 on each keyframe yields a result.
function uploaded(u, jpeg) {
    if (u.waiting === null) return;                 // nobody asked for it: ignore, as the real server does
    if (jpeg.length > MAX_JPEG) return;
    const k = u.waiting, release = now();
    u.waiting = null;
    if (k === 0) return;
    u.release.set(k, release);
    const service = (SERVICE_MS * (0.9 + 0.2 * Math.random())) / 1000;
    setTimeout(() => finished(u, k, release, service), service * 1000);
}

function finished(u, k, release, service) {
    if (!users.has(u.rank)) return;
    const end = now();
    const msg = resultFor(u.rank, k, release, end);
    toControls({ event: 'update', rank: u.rank, keyframe: k, latency: end - release, service, batch: 1, reserved: reservedBytes() });
    for (const c of controls) if (c.preview && c.conn.bufferedBytes() < SEND_LIMIT) c.conn.send(msg);
    if (u.conn) {
        if (u.conn.bufferedBytes() > SEND_LIMIT) return toControls({ event: 'drop', rank: u.rank, keyframe: k, stage: 'send' });
        u.conn.send(msg);
    } else {
        setTimeout(() => shown(u, k), 10 + Math.random() * 10);   // a simulated browser draws it
    }
    for (const old of u.release.keys()) if (old < k - 10) u.release.delete(old);
}

function shown(u, k) {
    const release = u.release.get(k);
    if (release === undefined) return;
    u.release.delete(k);
    toControls({ event: 'shown', rank: u.rank, keyframe: k, e2e: now() - release });
}

// ---- WebSocket routes ----
const CORS = { 'access-control-allow-origin': '*', 'access-control-allow-methods': 'POST, OPTIONS', 'access-control-allow-headers': 'content-type' };

const server = http.createServer((req, res) => {
    if (req.method === 'OPTIONS') { res.writeHead(204, CORS); res.end(); return; }
    if (req.method === 'POST' && req.url === '/metrics' && METRICS_DIR) {
        const chunks = [];
        let size = 0;
        req.on('data', (c) => { size += c.length; if (size <= 64 << 20) chunks.push(c); });
        req.on('end', () => {
            try {
                const m = JSON.parse(Buffer.concat(chunks).toString('utf8'));
                const arm = String(m.arm).replace(/[^A-Za-z0-9_-]/g, ''), run = parseInt(m.run);
                if (!arm || !(run > 0)) throw new Error('arm and run are required');
                fs.mkdirSync(METRICS_DIR, { recursive: true });
                const file = path.join(METRICS_DIR, `${arm}-run${run}.json`);
                fs.writeFileSync(file, JSON.stringify({ received: now(), ...m }));
                log(`metrics saved: ${file} (${(size / 1024).toFixed(0)} KiB)`);
                res.writeHead(200, { ...CORS, 'content-type': 'application/json' });
                res.end('{"ok":true}');
            } catch (err) {
                res.writeHead(400, { ...CORS, 'content-type': 'text/plain' });
                res.end(String(err.message));
            }
        });
        return;
    }
    res.writeHead(404, { ...CORS, 'content-type': 'text/plain; charset=utf-8' });
    res.end('fake SplatServe server: WebSocket routes /user and /control only\n');
});

server.on('upgrade', (req, socket, head) => {
    const url = new URL(req.url, 'http://localhost');
    if (url.pathname !== '/user' && url.pathname !== '/control') { socket.end('HTTP/1.1 404 Not Found\r\n\r\n'); return; }
    const conn = acceptUpgrade(req, socket, head);
    if (!conn) return;

    if (url.pathname === '/control') {
        const c = { conn, preview: url.searchParams.get('preview') === '1' };
        controls.add(c);
        conn.sendJson({ event: 'snapshot', t: now(), users: [...users.values()].map(state), load: load() });
        conn.on('close', () => controls.delete(c));
        log(`dashboard connected${c.preview ? ' with preview' : ''}, ${controls.size} open`);
        return;
    }

    const u = admit(conn, false);
    if (!u) return;
    conn.on('binary', (data) => uploaded(u, data));
    conn.on('text', (text) => {
        let m;
        try { m = JSON.parse(text); } catch { return; }
        if (m.event === 'shown' && Number.isInteger(m.keyframe)) shown(u, m.keyframe);
    });
    conn.on('close', (code) => leave(u, `close ${code}`));
});

function log(s) { console.log(`${new Date().toISOString().slice(11, 19)} ${s}`); }

server.listen(PORT, () => {
    log(`fake server on ws://localhost:${PORT} (/user, /control), capacity ${CAPACITY}, period ${PERIOD} s, `
        + `recordings ${REC} (${recUsers.length} users x ${recFiles[0].length} updates)`);
    for (let i = 0; i < SIM_USERS; i++) admit(null, true);
});
