// The monitoring dashboard (monitor.html, G28): everything the server reports on /control
// (issue #20), plus each user's reconstruction when the server forwards results (?preview=1, our
// proposal in #20).
//
// URL parameters: server=ws://localhost:8765, preview=1 (0 turns the pictures off),
// previews=4 (how many users get a picture; every user still gets a row in the tables),
// peers=ws://127.0.0.1:8766,... (SplatVisor: servers a session may be migrated to), token=<the server's
// --control-token> (SplatVisor commands; without it the panel only shows),
// measure=<s> with expect=<n> for G28's measurement: starts once n pictures are drawn (measure.ts).
import { sparkline, HISTORY, type Spark } from './sparkline';
import type { SsuStats } from './ssu-apply';
import { VisorPanel } from './visor-panel';
import { measureConfig, environment, clearStats, snapshotStats, banner, report, guardVisibility, INTERRUPTED_TEXT, viewerQuery } from './measure';

const params = new URLSearchParams(window.location.search);
const SERVER = (params.get('server') ?? 'ws://localhost:8765').replace(/\/$/, '');
const PREVIEW = params.get('preview') !== '0';
const MAX_PREVIEWS = parseInt(params.get('previews') ?? '4');
const SLO = 1;               // s, p95 end-to-end
const LOAD_WINDOW = 10;      // s, for the measured load
const $ = (id: string) => document.getElementById(id)!;

// G28 measurement: once `expect` previews are drawn, warm up, clear every viewer's statistics,
// measure, then report each viewer's numbers.
const MEASURE = measureConfig(params, SERVER);
const EXPECT = parseInt(params.get('expect') ?? String(MAX_PREVIEWS));
const card = MEASURE ? banner() : null;
let phase: 'idle' | 'warmup' | 'measuring' | 'paused' | 'done' = 'idle';
let windowStart = 0, timer = 0, restarts = 0;
const colour = (r: number) => (r < 4 ? `var(--series-${r + 1})` : 'var(--ink-2)');   // four validated colours, never cycled

$('server-chip').textContent = SERVER.replace(/^wss?:\/\//, '');
const tick = () => { $('clock').textContent = new Date().toLocaleTimeString('zh-TW', { hour12: false }); };
tick(); setInterval(tick, 1000);

function pct(xs: number[], p: number): number {
    const s = [...xs].sort((a, b) => a - b);
    return s[Math.min(s.length - 1, Math.floor((p / 100) * s.length))];
}
const push = (xs: number[], v: number, keep = HISTORY) => { xs.push(v); if (xs.length > keep) xs.shift(); };

// ------------------------------------------------------------------------------------------------
// Per-user state and its pieces of the page
// ------------------------------------------------------------------------------------------------
interface User {
    rank: number; join: number; period: number; quality: number;
    e2e: number[]; latency: number[]; resultTimes: number[]; drops: number; lastKf: number;
    panel?: HTMLElement; frame?: HTMLIFrameElement; ready: boolean; waiting: ArrayBuffer | null;
    latRow: HTMLElement; thrRow: HTMLElement; e2eSpark: Spark; latSpark: Spark;
}
const users = new Map<number, User>();
let rejected = 0, plannedLoad = 0;
const services: { t: number; s: number }[] = [];   // (server time, service / batch) of recent results
const memHistory: number[] = [];
const memSpark = sparkline('var(--neutral-line)', 'auto', (v) => `${Math.round(v).toLocaleString()} MiB`, 'result');
$('mem-spark').appendChild(memSpark.el);

// SplatVisor: session controls (pause, suspend, profile, snapshot, restore, evict) on the /control socket.
const visor = new VisorPanel((m) => {
    if (control?.readyState !== WebSocket.OPEN) return false;
    control.send(JSON.stringify(m));
    return true;
}, colour, (params.get('peers') ?? '').split(',').map((p) => p.trim().replace(/\/$/, '')).filter(Boolean));
document.querySelector('aside')!.prepend(visor.el);

function addUser(s: { rank: number; join: number; period: number; quality: number }) {
    if (users.has(s.rank)) return;
    const r = s.rank;
    const who = `<span class="who"><span class="swatch" style="background:${colour(r)}"></span>user ${r}</span>`;
    const latRow = document.createElement('div');
    latRow.className = 'row lat';
    latRow.innerHTML = `${who}<span data-k="spark"></span><span class="num" data-k="p50">–</span><span class="num" data-k="p95">–</span><span class="num" data-k="s"></span>`;
    const thrRow = document.createElement('div');
    thrRow.className = 'row thr';
    thrRow.innerHTML = `${who}<span data-k="spark"></span><span class="num" data-k="rate">–</span><span class="num muted" data-k="drop">0</span>`;
    const e2eSpark = sparkline(colour(r), 500, (v) => `${v.toFixed(0)} ms`, 'frame');
    const latSpark = sparkline(colour(r), 200, (v) => `${v.toFixed(0)} ms`, 'frame');
    latRow.querySelector('[data-k="spark"]')!.appendChild(e2eSpark.el);
    thrRow.querySelector('[data-k="spark"]')!.appendChild(latSpark.el);
    insertSorted($('lat-rows'), latRow, r);
    insertSorted($('thr-rows'), thrRow, r);

    const u: User = { ...s, e2e: [], latency: [], resultTimes: [], drops: 0, lastKf: -1, ready: false, waiting: null, latRow, thrRow, e2eSpark, latSpark };
    if (r < MAX_PREVIEWS) {
        const panel = document.createElement('div');
        panel.className = 'panel';
        panel.dataset.rank = String(r);
        panel.innerHTML = `
          <div class="panel-head">
            <span class="swatch" style="background:${colour(r)}"></span><span class="name">user ${r}</span>
            <span class="metrics"><span>keyframe <b data-k="kf">–</b></span><span>end to end <b data-k="e2e">–</b> ms</span><span><b data-k="fps">–</b> fps</span></span>
          </div>
          <div class="view${PREVIEW ? '' : ' nopreview'}">${PREVIEW ? `<iframe title="user ${r}" src="./?model_url=stream.ssu&ssu_external=1&ssu_label=0${viewerQuery(params)}"></iframe>` : ''}</div>`;
        insertSorted($('grid'), panel, r);
        u.panel = panel;
        u.frame = panel.querySelector('iframe') ?? undefined;
    }
    users.set(r, u);
    $('empty').style.display = 'none';
}

function insertSorted(parent: HTMLElement, el: HTMLElement, rank: number) {
    el.dataset.rank = String(rank);
    const after = [...parent.children].find((c) => (c as HTMLElement).dataset.rank !== undefined && Number((c as HTMLElement).dataset.rank) > rank);
    parent.insertBefore(el, after ?? null);
}

function removeUser(rank: number) {
    const u = users.get(rank);
    if (!u) return;
    u.panel?.remove(); u.latRow.remove(); u.thrRow.remove();
    users.delete(rank);
    if (users.size === 0) $('empty').style.display = '';
}

// ------------------------------------------------------------------------------------------------
// Previews: forward each forwarded SSU1 result to that user's viewer iframe, newest only
// ------------------------------------------------------------------------------------------------
function ssuUser(buf: ArrayBuffer): { user: number; fake: boolean } | null {
    const v = new DataView(buf);
    if (buf.byteLength < 8 || v.getUint32(0, false) !== 0x53535531) return null;   // "SSU1"
    const h = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 8, v.getUint32(4, true))));
    return { user: h.user, fake: !!h.fake };
}

function toViewer(u: User, buffer: ArrayBuffer) {
    if (!u.frame) return;
    if (!u.ready) { u.waiting = buffer; return; }
    u.frame.contentWindow!.postMessage({ type: 'ssu', buffer }, window.location.origin, [buffer]);
}

window.addEventListener('message', (e: MessageEvent) => {
    if (e.origin !== window.location.origin) return;
    const u = [...users.values()].find((x) => x.frame && x.frame.contentWindow === e.source);
    if (!u) return;
    if (e.data?.type === 'ssu-ready') {
        u.ready = true;
        if (u.waiting) { const b = u.waiting; u.waiting = null; toViewer(u, b); }
    } else if (e.data?.type === 'ssu-shown') {
        u.frame!.classList.add('ready');
    }
});

// ------------------------------------------------------------------------------------------------
// Events from /control
// ------------------------------------------------------------------------------------------------
function onEvent(m: any) {
    if (['snapshot', 'admitted', 'rejected', 'left'].includes(m.event)) queueMicrotask(render);   // show joins and leaves at once
    switch (m.event) {
        case 'snapshot':
            for (const r of [...users.keys()]) removeUser(r);
            m.users.forEach(addUser);
            visor.keepOnly(m.users.map((u: any) => u.rank));
            for (const u of m.users) visor.upsert(u);
            plannedLoad = m.load;
            if (m.profiles) void visor.refreshSnapshots();   // only the real server has SplatVisor
            if (m.hibernated !== undefined) visor.setServer({ hibernated: m.hibernated });
            if (m.batch) visor.setBatch(m.batch);
            break;
        case 'admitted': addUser(m); visor.upsert(m); plannedLoad = m.load; break;
        case 'rejected': rejected++; plannedLoad = m.load; break;
        case 'left': removeUser(m.rank); visor.remove(m.rank); break;
        case 'state': {
            const u = users.get(m.rank);
            if (u) { u.period = m.period; u.quality = m.quality; }
            visor.upsert(m);
            plannedLoad = m.load;
            break;
        }
        case 'reply': visor.onReply(m); break;
        case 'server': visor.setServer(m); break;
        case 'batch': visor.setBatch(m); break;
        case 'restored': break;   // the picture comes as the binary message that follows
        case 'config': {
            const u = users.get(m.rank);
            if (u) { u.period = m.period; u.quality = m.quality; }
            if (m.rank !== undefined) visor.upsert({ rank: m.rank, period: m.period, quality: m.quality });
            plannedLoad = m.load;
            break;
        }
        case 'update': {
            const u = users.get(m.rank);
            if (u) { push(u.latency, m.latency * 1000); push(u.resultTimes, m.t, 200); u.lastKf = m.keyframe; }
            services.push({ t: m.t, s: m.service / m.batch });
            push(memHistory, m.reserved / 2 ** 20);
            break;
        }
        case 'shown': { const u = users.get(m.rank); if (u) push(u.e2e, m.e2e * 1000); break; }
        case 'drop': { const u = users.get(m.rank); if (u && m.stage === 'send') u.drops++; break; }
        case 'error':
            $('banner').textContent = `Server error: ${m.msg}`;
            $('banner').style.display = 'block';
            break;
    }
}

function render() {
    const now = Date.now() / 1000;
    $('users').textContent = String(users.size);
    $('rejected').textContent = String(rejected);
    if (memHistory.length) { $('mem').textContent = Math.round(memHistory[memHistory.length - 1]).toLocaleString(); memSpark.update(memHistory); }
    while (services.length && services[0].t < now - LOAD_WINDOW) services.shift();
    const real = services.reduce((a, x) => a + x.s, 0) / LOAD_WINDOW;
    $('load-plan').textContent = `${(plannedLoad * 100).toFixed(0)}%`;
    $('load-real').textContent = `${(real * 100).toFixed(0)}%`;
    ($('load-bar') as HTMLElement).style.width = `${Math.min(100, real * 100)}%`;

    for (const u of users.values()) {
        const q = (row: HTMLElement, k: string) => row.querySelector(`[data-k="${k}"]`) as HTMLElement;
        u.e2eSpark.update(u.e2e);
        u.latSpark.update(u.latency);
        if (u.e2e.length) {
            const p95 = pct(u.e2e, 95);
            q(u.latRow, 'p50').textContent = `${pct(u.e2e, 50).toFixed(0)} ms`;
            q(u.latRow, 'p95').textContent = `${p95.toFixed(0)} ms`;
            q(u.latRow, 's').innerHTML = p95 <= SLO * 1000 ? '<span class="status ok">✓ Met</span>' : '<span class="status bad">✕ Missed</span>';
        }
        const recent = u.resultTimes.filter((t) => t > now - LOAD_WINDOW).length / LOAD_WINDOW;
        q(u.thrRow, 'rate').textContent = `${recent.toFixed(1)} / ${(1 / u.period).toFixed(1)}`;
        q(u.thrRow, 'drop').textContent = String(u.drops);
        if (u.panel) {
            q(u.panel, 'kf').textContent = u.lastKf >= 0 ? String(u.lastKf) : '–';
            q(u.panel, 'e2e').textContent = u.e2e.length ? u.e2e[u.e2e.length - 1].toFixed(0) : '–';
            const stats = (u.frame?.contentWindow as any)?.__ssu as SsuStats | undefined;
            q(u.panel, 'fps').textContent = stats?.fps ? String(stats.fps) : '–';
        }
    }
}
setInterval(render, 500);

// ---- G28 measurement ----
const previewed = () => [...users.values()].filter((u) => u.frame?.classList.contains('ready'));
const statsOf = (u: User) => (u.frame?.contentWindow as any)?.__ssu as SsuStats | undefined;

if (MEASURE) {
    card!.say(`Waiting for ${EXPECT} previews…`);
    const wait = setInterval(() => {
        if (phase !== 'idle' || previewed().length < EXPECT) return;
        clearInterval(wait);
        startWarmup();
    }, 250);
    guardVisibility(() => phase === 'warmup' || phase === 'measuring',
        () => { clearTimeout(timer); phase = 'paused'; restarts++; card!.say(INTERRUPTED_TEXT, 'var(--warning)'); },
        () => startWarmup());
}

function startWarmup() {
    phase = 'warmup';
    card!.countdown('Warming up', MEASURE!.warmup);
    timer = window.setTimeout(startMeasuring, MEASURE!.warmup * 1000);
}

function startMeasuring() {
    for (const u of previewed()) { const st = statsOf(u); if (st) clearStats(st); }
    windowStart = Date.now() / 1000;
    phase = 'measuring';
    card!.countdown(`Measuring (arm ${MEASURE!.arm}, run ${MEASURE!.run})`, MEASURE!.seconds);
    timer = window.setTimeout(finish, MEASURE!.seconds * 1000);
}

async function finish() {
    phase = 'done';
    const end = Date.now() / 1000;
    const views = previewed().map((u) => ({ rank: u.rank, ...snapshotStats(statsOf(u)!) }));
    card!.say('Sending the numbers…');
    try {
        await report(MEASURE!, {
            page: 'monitor', arm: MEASURE!.arm, run: MEASURE!.run, start: windowStart, end,
            users: users.size, rejected, restarts, env: await environment(), views,
        });
        card!.say('Done ✓ The numbers are sent; you can close this tab', 'var(--good)');
    } catch (err) {
        card!.say(`Sending failed: ${(err as Error).message}`, 'var(--critical)');
    }
    // Stop drawing and listening, so a finished page does not load the GPU during the next run.
    control?.close();
    for (const u of users.values()) if (u.frame) u.frame.src = 'about:blank';
}

// ------------------------------------------------------------------------------------------------
// Connection, reconnecting every 2 s while the server is away
// ------------------------------------------------------------------------------------------------
function setLive(text: string, cls: '' | 'live' | 'wait' | 'bad') {
    $('live-text').textContent = text;
    $('live').className = `chip ${cls}`;
}

let control: WebSocket | null = null;
function connect() {
    if (phase === 'done') return;
    const query = new URLSearchParams();
    if (PREVIEW) query.set('preview', '1');
    if (params.get('token')) query.set('token', params.get('token')!);   // a server started with --control-token
    const ws = new WebSocket(`${SERVER}/control${query.size ? `?${query}` : ''}`);
    control = ws;
    ws.binaryType = 'arraybuffer';
    setLive('Connecting', 'wait');
    ws.onopen = () => setLive('LIVE', 'live');
    ws.onmessage = (e) => {
        if (e.data instanceof ArrayBuffer) {
            const h = ssuUser(e.data);
            if (!h) return;
            if (h.fake) $('fake-badge').style.display = '';
            const u = users.get(h.user);
            if (u) toViewer(u, e.data);
            return;
        }
        onEvent(JSON.parse(e.data));
    };
    ws.onclose = () => { setLive('Server offline, retrying', 'bad'); setTimeout(connect, 2000); };
}
connect();
