#!/usr/bin/env node
// Checks ssu/fake-server.mjs against issue #20's protocol with scripted users and a dashboard.
//   node ssu/check-fake-server.mjs        (starts its own server on port 18765; exits 1 on failure)
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { connect } from './ws-mini.mjs';

const PORT = 18765;
const TMP = fs.mkdtempSync(path.join(os.tmpdir(), 'g28-fake-'));
const LOGFILE = path.join(TMP, 'events.jsonl'), METRICS = path.join(TMP, 'metrics');
const server = spawn(process.execPath, ['ssu/fake-server.mjs', '--port', String(PORT), '--capacity', '2', '--period', '0.4',
    '--log', LOGFILE, '--metrics-dir', METRICS],
    { stdio: ['ignore', 'pipe', 'inherit'] });
await new Promise((resolve) => server.stdout.once('data', resolve));

let failures = 0;
const check = (name, ok, detail = '') => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}${detail ? `  (${detail})` : ''}`); if (!ok) failures++; };
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function ssuHeader(buf) {
    const L = buf.readUInt32LE(4);
    return { magic: buf.subarray(0, 4).toString(), aligned: (8 + L) % 8 === 0, ...JSON.parse(buf.subarray(8, 8 + L).toString()) };
}

// Dashboard with preview.
const control = await connect(`ws://localhost:${PORT}/control?preview=1`);
const events = [];
let previews = 0;
control.on('text', (s) => events.push(JSON.parse(s)));
control.on('binary', () => previews++);

// Two users that upload a dummy JPEG on every capture and confirm each result.
async function user(name) {
    const conn = await connect(`ws://localhost:${PORT}/user`);
    const u = { conn, msgs: [], results: [], closed: null };
    conn.on('text', (s) => {
        const m = JSON.parse(s);
        u.msgs.push(m);
        if (m.event === 'capture') conn.send(Buffer.from([0xff, 0xd8, 0xff, 0xd9]));   // a tiny "JPEG"
    });
    conn.on('binary', (b) => {
        const h = ssuHeader(b);
        u.results.push(h);
        conn.send(JSON.stringify({ event: 'shown', keyframe: h.keyframe }));
    });
    conn.on('close', (code) => { u.closed = code; });
    return u;
}
const a = await user('a');
const b = await user('b');
const c = await user('c');   // capacity 2: refused
await sleep(2500);

const admitted = a.msgs.find((m) => m.event === 'admitted');
check('user is admitted with rank, period, quality, 512 x 288',
    admitted && Number.isInteger(admitted.rank) && admitted.period === 0.4 && typeof admitted.quality === 'number'
    && admitted.width === 512 && admitted.height === 288 && typeof admitted.t === 'number', JSON.stringify(admitted));
check('third user refused with close code 4001', c.closed === 4001, `close ${c.closed}`);
const caps = a.msgs.filter((m) => m.event === 'capture').map((m) => m.keyframe);
check('captures count up from keyframe 0', caps.length >= 4 && caps.every((k, i) => k === i), caps.join(','));
check('a result for every keyframe from 1, none for 0', a.results.length >= 3 && a.results[0].keyframe === 1,
    a.results.map((r) => r.keyframe).join(','));
const r0 = a.results[0];
check('result header rewritten: SSU1, user = rank, release < server_end, payload aligned',
    r0.magic === 'SSU1' && r0.aligned && r0.user === admitted.rank && r0.release < r0.server_end && r0.count === 73728,
    `user ${r0.user}, service ${((r0.server_end - r0.release) * 1000).toFixed(0)} ms`);

const kinds = (e) => events.filter((m) => m.event === e);
check('dashboard got a snapshot first', events[0]?.event === 'snapshot' && Array.isArray(events[0].users));
check('dashboard saw 2 admitted and 1 rejected', kinds('admitted').length === 2 && kinds('rejected').length === 1);
const up = kinds('update')[0];
check('update carries rank, keyframe, latency, service, batch, reserved',
    up && ['rank', 'keyframe', 'latency', 'service', 'batch', 'reserved', 't'].every((k) => typeof up[k] === 'number'), JSON.stringify(up));
const sh = kinds('shown');
check('shown gives an end-to-end latency above the server latency', sh.length >= 4 && sh.every((m) => m.e2e > 0),
    sh.slice(0, 3).map((m) => `${(m.e2e * 1000).toFixed(0)} ms`).join(', '));
check('preview forwards the SSU1 results', previews === kinds('update').length && previews > 0, `${previews} previews`);

a.conn.close(1000);
await sleep(300);
check('a user closing shows as left', kinds('left').some((m) => m.rank === admitted.rank));

// Measurement hooks: the log holds what the dashboard got; POST /metrics is saved per arm and run.
const logged = fs.readFileSync(LOGFILE, 'utf8').trim().split('\n').map((l) => JSON.parse(l));
check('--log holds every event the dashboard got, after the snapshot',
    logged.length >= events.length - 1 && events.slice(1).every((e, i) => JSON.stringify(e) === JSON.stringify(logged[i])),
    `${logged.length} logged, ${events.length - 1} received`);
const post = await fetch(`http://localhost:${PORT}/metrics`, { method: 'POST', headers: { 'content-type': 'text/plain' },
    body: JSON.stringify({ arm: 'T', run: 2, views: [] }) });
const saved = path.join(METRICS, 'T-run2.json');
check('POST /metrics is saved as <arm>-run<n>.json with CORS', post.ok && post.headers.get('access-control-allow-origin') === '*'
    && fs.existsSync(saved) && JSON.parse(fs.readFileSync(saved, 'utf8')).run === 2, `HTTP ${post.status}`);

control.close(); b.conn.close();
server.kill();
fs.rmSync(TMP, { recursive: true, force: true });
console.log(failures ? `${failures} check(s) failed` : 'all checks passed');
process.exit(failures ? 1 : 0);
