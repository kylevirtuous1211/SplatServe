// The user's page (user.html, G28): one browser = one user of the server, as issue #20 defines.
//
//   1. Connect to ws://<server>/user. The server admits (event "admitted") or refuses (close 4001; 4002 bad weight).
//   2. On "capture" take one frame from the camera (or a test pattern), crop the middle to
//      512 x 288, and upload it as a JPEG binary frame.
//   3. Each SSU1 binary frame is a reconstruction result: hand it to the viewer iframe
//      (index.html in external mode) without copying, and when the viewer reports it drawn,
//      send {"event":"shown","keyframe":k} so the server can measure end-to-end latency.
//
// URL parameters: server=ws://localhost:8765 (the fake server, ssu/fake-server.mjs, or the real one),
// source=camera|pattern, connect=1 to connect on load, measure=<s> for G28's measurement (measure.ts),
// weight=<n> for the live server's weighted sharing (#28, with --policy wfq --allow-weight),
// profile=S|M|L for the session's SplatVisor profile (bench/live_server.py). Outside a measurement the page
// tells the server when it is hidden or shown ({"event":"idle"/"active"}), so the server can suspend it.
import { sparkline, HISTORY } from './sparkline';
import type { SsuStats } from './ssu-apply';
import { measureConfig, environment, clearStats, snapshotStats, banner, report, guardVisibility, INTERRUPTED_TEXT, viewerQuery } from './measure';

const params = new URLSearchParams(window.location.search);
const SERVER = (params.get('server') ?? 'ws://localhost:8765').replace(/\/$/, '');
let server = SERVER;   // changes when the session is migrated to another server
const W = 512, H = 288, JPEG_QUALITY = 0.85;
const $ = (id: string) => document.getElementById(id)!;

// G28 measurement: warm up after the first drawn result, clear the statistics, measure, report.
const MEASURE = measureConfig(params, SERVER);
const card = MEASURE ? banner() : null;
let phase: 'idle' | 'warmup' | 'measuring' | 'paused' | 'done' = 'idle';
const measuredE2e: number[] = [];
let windowStart = 0, timer = 0, restarts = 0;

$('server-chip').textContent = SERVER.replace(/^wss?:\/\//, '');

// ------------------------------------------------------------------------------------------------
// Input: camera or test pattern, cropped to 512 x 288
// ------------------------------------------------------------------------------------------------
const video = $('video') as HTMLVideoElement;
const pattern = $('pattern') as HTMLCanvasElement;
const grab = document.createElement('canvas');
grab.width = W; grab.height = H;
type Source = 'camera' | 'file' | 'pattern';
let source: Source = params.get('source') === 'pattern' ? 'pattern' : 'camera';
let stream: MediaStream | null = null;
let fileUrl: string | null = null;
const INPUT_NOTE = $('input-note').textContent ?? '';
const NOTES: Record<Source, string> = {
    camera: INPUT_NOTE,
    file: '影片檔：從這段影片目前播到的畫面裁 512 × 288 上傳，影片會循環播放。',
    pattern: '測試場景：程式畫的 3D 街景（地板、兩側建築、不同距離的箱子），相機慢慢移動；用來確認重建出來是立體的。',
};

async function startCamera(): Promise<boolean> {
    if (stream) return true;
    try {
        stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false });
        video.srcObject = stream;
        await video.play();
        return true;
    } catch (err) {
        $('input-note').textContent = `開不了相機（${(err as Error).name}），改用測試場景。`;
        $('input-note').classList.add('warn');
        return false;
    }
}

function stopCamera() {
    stream?.getTracks().forEach((t) => t.stop());
    stream = null;
    video.srcObject = null;
}

// A video file from this computer, played in a loop (for machines without a camera).
function startFile(file: File) {
    stopCamera();
    if (fileUrl) URL.revokeObjectURL(fileUrl);
    fileUrl = URL.createObjectURL(file);
    video.srcObject = null;
    video.src = fileUrl;
    video.loop = true;
    void video.play();
}

function stopFile() {
    if (!fileUrl) return;
    video.pause();
    video.removeAttribute('src');
    video.load();
    URL.revokeObjectURL(fileUrl);
    fileUrl = null;
}

async function setSource(s: Source) {
    let failed = false;
    if (s !== 'file') stopFile();
    if (s === 'camera' && !(await startCamera())) { s = 'pattern'; failed = true; }
    if (s === 'pattern') stopCamera();
    source = s;
    video.hidden = s === 'pattern';
    pattern.hidden = s !== 'pattern';
    for (const k of ['camera', 'file', 'pattern'] as const) $(`src-${k}`).classList.toggle('on', s === k);
    if (!failed) {
        $('input-note').textContent = NOTES[s];
        $('input-note').classList.remove('warn');
    }
}
$('src-camera').onclick = () => setSource('camera');
$('src-pattern').onclick = () => setSource('pattern');
$('src-file').onclick = () => ($('file-input') as HTMLInputElement).click();
$('file-input').onchange = () => {
    const file = ($('file-input') as HTMLInputElement).files?.[0];
    if (!file) return;
    startFile(file);
    void setSource('file');
};

// A test scene for machines without a camera: a street drawn in perspective (a checkered road,
// buildings on both sides, crates at several distances) seen from a camera that drifts slowly, so
// that consecutive keyframes differ and the depth model has the usual cues (perspective, occlusion,
// shading, haze). A flat picture would be reconstructed as a flat card.
type Box = { x: number; z: number; w: number; h: number; d: number; color: [number, number, number] };
const SCENE: Box[] = [];
for (let i = 0; i < 9; i++) {
    const z = 4 + i * 6.5;
    SCENE.push({ x: -6.5, z, w: 3, h: 3 + ((i * 7) % 5) * 1.6, d: 5, color: [176, 132 + (i % 3) * 18, 104] });
    SCENE.push({ x: 6.5, z: z + 2.5, w: 3, h: 4 + ((i * 5) % 4) * 1.8, d: 5, color: [118, 140, 168 - (i % 3) * 16] });
}
SCENE.push({ x: -1.6, z: 7, w: 1.2, h: 1.2, d: 1.2, color: [210, 160, 60] });
SCENE.push({ x: 1.8, z: 12, w: 1.6, h: 2.2, d: 1.6, color: [70, 150, 110] });
SCENE.push({ x: -0.4, z: 19, w: 2.4, h: 1.4, d: 1.4, color: [190, 70, 70] });
SCENE.push({ x: 2.6, z: 27, w: 1.4, h: 3.2, d: 1.4, color: [120, 100, 180] });
SCENE.push({ x: -2.4, z: 34, w: 2, h: 2, d: 2, color: [230, 200, 120] });

const SKY: [number, number, number] = [200, 214, 228];
const LIGHT = (() => { const l = [0.45, 0.8, -0.4]; const n = Math.hypot(...l); return l.map((v) => v / n); })();

function drawPattern(now: number) {
    const g = pattern.getContext('2d')!;
    const t = now / 1000;
    // Camera: eye height 1.6 m, drifting forward and back, side to side, turning a little.
    const cx = 0.9 * Math.sin(t * 0.37), cy = 1.6, cz = 2 + 3 * (1 - Math.cos(t * 0.25));
    const yaw = 0.12 * Math.sin(t * 0.21), cyaw = Math.cos(yaw), syaw = Math.sin(yaw);
    const f = 300, near = 0.2, horizon = H * 0.42;
    const toCam = (x: number, y: number, z: number) => {
        const dx = x - cx, dz = z - cz;
        return [cyaw * dx - syaw * dz, y - cy, syaw * dx + cyaw * dz];
    };
    // Clip a convex polygon (camera space) at the near plane, then project.
    const project = (poly: number[][]): number[][] | null => {
        const out: number[][] = [];
        for (let i = 0; i < poly.length; i++) {
            const a = poly[i], b = poly[(i + 1) % poly.length];
            if (a[2] >= near) out.push(a);
            if ((a[2] >= near) !== (b[2] >= near)) {
                const k = (near - a[2]) / (b[2] - a[2]);
                out.push([a[0] + k * (b[0] - a[0]), a[1] + k * (b[1] - a[1]), near]);
            }
        }
        if (out.length < 3) return null;
        return out.map((p) => [W / 2 + f * p[0] / p[2], horizon - f * p[1] / p[2], p[2]]);
    };
    const fog = (c: number[], z: number) => { const k = 1 - Math.exp(-z / 45); return c.map((v, i) => Math.round(v * (1 - k) + SKY[i] * k)); };
    const fill = (pts: number[][], c: number[]) => {
        g.fillStyle = `rgb(${c[0]},${c[1]},${c[2]})`;
        g.beginPath(); g.moveTo(pts[0][0], pts[0][1]);
        for (const p of pts.slice(1)) g.lineTo(p[0], p[1]);
        g.closePath(); g.fill();
    };

    const sky = g.createLinearGradient(0, 0, 0, horizon);
    sky.addColorStop(0, '#7fa6cf'); sky.addColorStop(1, `rgb(${SKY.join(',')})`);
    g.fillStyle = sky; g.fillRect(0, 0, W, H);

    // Road: 1 m checker tiles, far to near.
    for (let z = 60; z > -2; z -= 1) {
        for (let x = -5; x < 5; x += 1) {
            const quad = [toCam(x, 0, z), toCam(x + 1, 0, z), toCam(x + 1, 0, z + 1), toCam(x, 0, z + 1)];
            const pts = project(quad);
            if (!pts) continue;
            const base = (Math.floor(x) + z) % 2 === 0 ? [92, 92, 96] : [150, 150, 154];
            fill(pts, fog(base, (quad[0][2] + quad[2][2]) / 2));
        }
    }

    // Boxes: visible faces, far to near (painter's order).
    const faces: { pts: number[][]; c: number[]; depth: number; windows: number[][][] }[] = [];
    for (const b of SCENE) {
        const x0 = b.x - b.w / 2, x1 = b.x + b.w / 2, z0 = b.z, z1 = b.z + b.d, h = b.h;
        const sides: [number[][], number[]][] = [
            [[[x0, 0, z0], [x1, 0, z0], [x1, h, z0], [x0, h, z0]], [0, 0, -1]],
            [[[x1, 0, z0], [x1, 0, z1], [x1, h, z1], [x1, h, z0]], [1, 0, 0]],
            [[[x0, 0, z1], [x0, 0, z0], [x0, h, z0], [x0, h, z1]], [-1, 0, 0]],
            [[[x0, h, z0], [x1, h, z0], [x1, h, z1], [x0, h, z1]], [0, 1, 0]],
        ];
        for (const [world, n] of sides) {
            const mid = world.reduce((a, p) => [a[0] + p[0] / 4, a[1] + p[1] / 4, a[2] + p[2] / 4], [0, 0, 0]);
            if (n[0] * (cx - mid[0]) + n[1] * (cy - mid[1]) + n[2] * (cz - mid[2]) <= 0) continue;   // facing away
            const cam = world.map((p) => toCam(p[0], p[1], p[2]));
            const pts = project(cam);
            if (!pts) continue;
            const lit = 0.45 + 0.55 * Math.max(0, n[0] * LIGHT[0] + n[1] * LIGHT[1] + n[2] * LIGHT[2]);
            const depth = toCam(mid[0], mid[1], mid[2])[2];
            // Windows on the buildings' sides that face the street.
            const windows: number[][][] = [];
            if (h > 2.5 && n[0] !== 0 && Math.sign(n[0]) === -Math.sign(b.x)) {
                const wx = n[0] > 0 ? x1 + 0.01 : x0 - 0.01;
                for (let wy = 0.8; wy + 0.8 < h; wy += 1.3) {
                    for (let wz = z0 + 0.5; wz + 0.7 < z1; wz += 1.2) {
                        const q = project([toCam(wx, wy, wz), toCam(wx, wy, wz + 0.7), toCam(wx, wy + 0.8, wz + 0.7), toCam(wx, wy + 0.8, wz)]);
                        if (q) windows.push(q);
                    }
                }
            }
            faces.push({ pts, c: fog(b.color.map((v) => v * lit), depth), depth, windows });
        }
    }
    faces.sort((a, b) => b.depth - a.depth);
    for (const face of faces) {
        fill(face.pts, face.c);
        for (const w of face.windows) fill(w, fog([48, 58, 72], face.depth));
    }
    requestAnimationFrame(drawPattern);
}
requestAnimationFrame(drawPattern);

// One frame, middle cropped to 16:9 and scaled to 512 x 288, as a JPEG.
function captureJpeg(): Promise<Blob> {
    const g = grab.getContext('2d')!;
    if (source !== 'pattern' && video.videoWidth > 0) {
        const vw = video.videoWidth, vh = video.videoHeight, want = W / H;
        let sw = vw, sh = vh;
        if (vw / vh > want) sw = vh * want; else sh = vw / want;
        g.drawImage(video, (vw - sw) / 2, (vh - sh) / 2, sw, sh, 0, 0, W, H);
    } else {
        g.drawImage(pattern, 0, 0);
    }
    return new Promise((resolve, reject) => grab.toBlob((b) => (b ? resolve(b) : reject(new Error('JPEG encode failed'))), 'image/jpeg', JPEG_QUALITY));
}

// ------------------------------------------------------------------------------------------------
// The viewer iframe: send results without copying (transfer), keep only the newest while it loads
// ------------------------------------------------------------------------------------------------
const viewer = $('viewer') as HTMLIFrameElement;
viewer.src = `./?model_url=stream.ssu&ssu_external=1&ssu_label=0${viewerQuery(params)}`;
let viewerReady = false;
let waiting: ArrayBuffer | null = null;

function toViewer(buffer: ArrayBuffer) {
    if (!viewerReady) { waiting = buffer; return; }
    viewer.contentWindow!.postMessage({ type: 'ssu', buffer }, window.location.origin, [buffer]);
}

// ------------------------------------------------------------------------------------------------
// Connection to the server
// ------------------------------------------------------------------------------------------------
let ws: WebSocket | null = null;
let rank = -1, sent = 0, shownCount = 0;
const captureTime = new Map<number, number>();   // keyframe -> when the capture request arrived
const e2eHistory: number[] = [];
const e2eSpark = sparkline('var(--series-1)', 500, (v) => `${v.toFixed(0)} ms`, '張');
$('e2e-spark').appendChild(e2eSpark.el);

function setConn(text: string, cls: '' | 'live' | 'wait' | 'bad') {
    $('conn-text').textContent = text;
    $('conn').className = `chip ${cls}`;
}

const CLOSE_TEXT: Record<number, string> = { 1000: '已結束', 1011: 'server 出錯', 4001: 'server 已滿，被拒絕', 4002: '參數無效，被拒絕', 4003: '被管理者踢出', 4004: '已搬到別的 server', 4005: '搬移逾時', 1006: '連線中斷' };

// SplatVisor: the session's state and profile, as the server reports them.
const STATE_TEXT: Record<string, [string, '' | 'live' | 'wait' | 'bad', string]> = {
    running: ['執行中', 'live', ''],
    paused: ['已暫停', 'wait', '管理者暫停了這個工作階段：畫面停在最後一個結果，3D 狀態還在 GPU 上。'],
    suspended: ['休眠中', 'wait', '這個工作階段在休眠：3D 狀態搬到 server 的主機記憶體，GPU 讓給別人。回到這個分頁就會恢復。'],
    queued: ['排隊中', 'wait', 'GPU 目前滿了，輪到你時會自動開始。'],
};
let profile = params.get('profile') ?? 'M';
let sessionState = '';
function showState(state: string | undefined, p: string | undefined) {
    if (p) { profile = p; for (const b of document.querySelectorAll<HTMLButtonElement>('#profile button')) b.classList.toggle('on', b.dataset.p === p); }
    if (!state) return;
    sessionState = state;
    const [text, cls, note] = STATE_TEXT[state] ?? [state, 'wait', ''];
    setConn(`user ${rank} · ${text}`, cls);
    $('s-state').textContent = text;
    $('state-note').textContent = note;
    $('state-note').hidden = !note;
}
for (const b of document.querySelectorAll<HTMLButtonElement>('#profile button')) {
    b.onclick = () => {
        if (ws?.readyState === WebSocket.OPEN && rank >= 0) ws.send(JSON.stringify({ event: 'profile', profile: b.dataset.p }));
        else showState(undefined, b.dataset.p);   // before connecting: the profile to ask for
    };
}
showState(undefined, profile);
document.addEventListener('visibilitychange', () => {
    if (!MEASURE && ws?.readyState === WebSocket.OPEN && rank >= 0) ws.send(JSON.stringify({ event: document.hidden ? 'idle' : 'active' }));
});

// resume: a live migration's token; the old socket stays open (its last result may still arrive) until the new
// server admits the session.
function connect(resume?: string) {
    if (ws && !resume) return;
    retryResume = undefined;
    const old = resume ? ws : null;
    setConn(resume ? '搬移中' : '連線中', 'wait');
    // weight=<n> is passed to the server (#28: with --policy wfq --allow-weight this user gets n shares of the GPU, G32)
    const weight = params.get('weight');
    const query = new URLSearchParams(resume ? { resume } : { profile });
    if (weight && !resume) query.set('weight', weight);
    const socket = new WebSocket(`${server}/user?${query}`);
    let admitted = false;
    ws = socket;
    socket.binaryType = 'arraybuffer';
    $('connect').textContent = '中斷';

    socket.onmessage = async (e) => {
        if (e.data instanceof ArrayBuffer) { toViewer(e.data); return; }
        const m = JSON.parse(e.data);
        if (m.event === 'migrate') {   // SplatVisor live migration: follow the session to its new server
            server = String(m.url).replace(/\/$/, '');
            $('server-chip').textContent = server.replace(/^wss?:\/\//, '');
            connect(m.token);
            return;
        }
        if (m.event === 'admitted') {
            admitted = true;
            if (old) { old.onclose = null; old.close(1000); }
            rank = m.rank;
            setConn(`已加入 · user ${rank}`, 'live');
            $('who').textContent = `user ${rank}`;
            $('swatch').style.background = rank < 4 ? `var(--series-${rank + 1})` : 'var(--ink-2)';
            showConfig(m.period, m.quality);
            $('s-rank').textContent = String(rank);
            showState(m.state ?? 'running', m.profile);
            if (m.migrated) { $('state-note').textContent = `工作階段已搬到 ${server.replace(/^wss?:\/\//, '')}，3D 狀態一起搬過來了。`; $('state-note').hidden = false; }
        } else if (m.event === 'config') {
            showConfig(m.period, m.quality);
            showState(m.state, m.profile);
        } else if (m.event === 'refused') {
            $('state-note').textContent = `換規格失敗：${m.error === 'the GPU is full' ? 'GPU 已滿' : m.error}`;
            $('state-note').hidden = false;
        } else if (m.event === 'capture') {
            captureTime.set(m.keyframe, performance.now());
            const jpeg = await captureJpeg();
            if (socket.readyState === WebSocket.OPEN) { socket.send(jpeg); $('s-sent').textContent = String(++sent); }
        }
    };
    socket.onclose = (e) => {
        if (ws !== socket) return;   // an old socket after a migration
        setConn(CLOSE_TEXT[e.code] ?? `已關閉（${e.code}）`, e.code === 1000 ? '' : 'bad');
        ws = null; rank = -1; sessionState = '';
        $('s-state').textContent = '–';
        $('state-note').hidden = true;
        if (resume && !admitted) {   // the session moved to a server this browser cannot reach
            const port = server.match(/:(\d+)$/)?.[1] ?? '8766';
            setConn('搬移後連不上新 server', 'bad');
            $('state-note').textContent = `工作階段搬到了 ${server.replace(/^wss?:\/\//, '')}，但這台電腦連不到它。用 ssh 轉 port 時要多轉一個：-L ${port}:127.0.0.1:${port}，30 秒內按「連線」就能接回去。`;
            retryResume = resume;
            $('state-note').hidden = false;
            old?.close(1000);
        }
        $('connect').textContent = '連線';
        // the server may not be up yet; a refusal (4001 full, 4002 bad weight) would only repeat
        if (MEASURE && phase !== 'done' && e.code !== 4001 && e.code !== 4002) setTimeout(connect, 2000);
    };
}

function showConfig(period: number, quality: number | null) {
    $('s-period').textContent = `${period.toFixed(2)} s`;
    $('s-quality').textContent = quality == null ? '未量測' : `${quality.toFixed(1)} dB`;
}

let retryResume: string | undefined;   // a migration this browser could not follow: 連線 tries it again (30 s)
$('connect').onclick = () => { if (ws) ws.close(1000); else { const r = retryResume; retryResume = undefined; connect(r); } };

window.addEventListener('message', (e: MessageEvent) => {
    if (e.origin !== window.location.origin || e.source !== viewer.contentWindow) return;
    const m = e.data;
    if (m?.type === 'ssu-ready') {
        viewerReady = true;
        if (waiting) { const b = waiting; waiting = null; toViewer(b); }
    } else if (m?.type === 'ssu-shown') {
        viewer.classList.add('ready');
        if (ws?.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ event: 'shown', keyframe: m.keyframe }));
        $('s-shown').textContent = String(++shownCount);
        if (MEASURE && phase === 'idle') startWarmup();
        $('m-kf').textContent = String(m.keyframe);
        $('s-apply').textContent = `${m.applyMs.toFixed(1)} ms`;
        const t = captureTime.get(m.keyframe);
        if (t !== undefined) {
            const ms = performance.now() - t;
            $('m-e2e').textContent = ms.toFixed(0);
            e2eHistory.push(ms);
            if (e2eHistory.length > HISTORY) e2eHistory.shift();
            e2eSpark.update(e2eHistory);
            if (phase === 'measuring') measuredE2e.push(ms);
            for (const k of captureTime.keys()) if (k <= m.keyframe) captureTime.delete(k);
        }
    } else if (m?.type === 'ssu-error') {
        console.error('viewer:', m.message);
    }
});

setInterval(() => {
    const stats = (viewer.contentWindow as any)?.__ssu as SsuStats | undefined;
    if (stats?.fps) $('m-fps').textContent = String(stats.fps);
}, 500);

// ---- G28 measurement ----
const viewerStats = () => (viewer.contentWindow as any)?.__ssu as SsuStats | undefined;

function startWarmup() {
    phase = 'warmup';
    card!.countdown('暖機', MEASURE!.warmup);
    timer = window.setTimeout(startMeasuring, MEASURE!.warmup * 1000);
}

if (MEASURE) guardVisibility(() => phase === 'warmup' || phase === 'measuring',
    () => { clearTimeout(timer); phase = 'paused'; restarts++; card!.say(INTERRUPTED_TEXT, 'var(--warning)'); },
    () => startWarmup());

function startMeasuring() {
    const stats = viewerStats();
    if (stats) clearStats(stats);
    measuredE2e.length = 0;
    windowStart = Date.now() / 1000;
    phase = 'measuring';
    card!.countdown(`量測中（條件 ${MEASURE!.arm}，第 ${MEASURE!.run} 次）`, MEASURE!.seconds);
    timer = window.setTimeout(finish, MEASURE!.seconds * 1000);
}

async function finish() {
    phase = 'done';
    const end = Date.now() / 1000;
    const stats = viewerStats();
    ws?.close(1000);
    card!.say('送出數字中…');
    try {
        await report(MEASURE!, {
            page: 'user', arm: MEASURE!.arm, run: MEASURE!.run, start: windowStart, end, rank,
            source, sent, shown: shownCount, restarts, env: await environment(),
            views: stats ? [snapshotStats(stats)] : [], captureToShownMs: measuredE2e,
        });
        card!.say('完成 ✓ 數字已送出，可以關掉這個分頁', 'var(--good)');
    } catch (err) {
        card!.say(`送出失敗：${(err as Error).message}`, 'var(--critical)');
    }
    viewer.src = 'about:blank';   // stop drawing, so a finished page does not load the GPU during the next run
}

setSource(source).then(() => { if (params.get('connect') === '1' || MEASURE) connect(); });
