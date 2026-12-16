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
// source=camera|sample|pattern (sample: the server's real KITTI-360 clip; pattern: G28's and G33's flat test picture),
// connect=1 to connect on load, measure=<s> for G28's measurement (measure.ts),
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
type Source = 'camera' | 'file' | 'sample' | 'pattern';
const DRAWN = (s: Source) => s === 'pattern';  // drawn on the canvas, not from the video element
const asked = params.get('source');
let source: Source = asked === 'pattern' || asked === 'sample' ? asked : 'camera';
let sourceSeq = 0;  // the latest setSource call; an earlier one still awaiting the camera gives way
let stream: MediaStream | null = null;
let fileUrl: string | null = null;
const INPUT_NOTE = $('input-note').textContent ?? '';
const NOTES: Record<Source, string> = {
    camera: INPUT_NOTE,
    file: '影片檔：從這段影片目前播到的畫面裁 512 × 288 上傳，影片會循環播放。',
    sample: '範例影片：KITTI-360 的真實街景（車上相機往前開，G34–G40 量測用的同一段），由 server 提供、循環播放。',
    pattern: '測試圖：平面的漸層、移動的圓和時鐘（G28、G33 的量測用這張）。',
};

async function startCamera(): Promise<boolean> {
    if (stream) return true;
    try {
        // a phone films the scene with its back camera; a laptop has none and keeps its own
        stream = await navigator.mediaDevices.getUserMedia({
            video: { facingMode: { ideal: 'environment' }, width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false });
        video.srcObject = stream;
        await video.play();
        return true;
    } catch (err) {
        warn(`開不了相機（${(err as Error).name}），改用範例影片。`);
        return false;
    }
}

function warn(text: string) {
    $('input-note').textContent = text;
    $('input-note').classList.add('warn');
}

function stopCamera() {
    stream?.getTracks().forEach((t) => t.stop());
    stream = null;
    video.srcObject = null;
}

// A video played in a loop: a file from this computer, or the server's sample clip (GET /sample.mp4, the real
// KITTI-360 clip the server warms up on).
const SAMPLE_URL = './sample.mp4';
function startVideo(url: string) {
    stopCamera();
    stopVideo();
    fileUrl = url;
    video.srcObject = null;
    video.src = url;
    video.loop = true;
    video.play().catch(() => videoFailed());
}
const startFile = (file: File) => startVideo(URL.createObjectURL(file));

// A video the browser cannot play: say so and upload the flat test picture instead of a silent fallback.
function videoFailed() {
    if (source === 'file') {
        void setSource('sample').then(() => warn('這個影片檔瀏覽器播不了（格式或編碼不支援），改用範例影片；可以換一個 MP4 / WebM 檔。'));
    } else if (source === 'sample') {
        void setSource('pattern').then(() => warn('這個 server 沒有提供範例影片（/sample.mp4），改用平面測試圖。'));
    }
}
video.addEventListener('error', () => { if (fileUrl) videoFailed(); });

function stopVideo() {
    if (!fileUrl) return;
    video.pause();
    video.removeAttribute('src');
    video.load();
    if (fileUrl.startsWith('blob:')) URL.revokeObjectURL(fileUrl);
    fileUrl = null;
}

async function setSource(s: Source) {
    const seq = ++sourceSeq;
    let failed = false;
    if (s !== 'file' && s !== 'sample') stopVideo();
    if (s === 'camera' && !(await startCamera())) { s = 'sample'; failed = true; }
    if (s === 'sample' && fileUrl !== SAMPLE_URL) startVideo(SAMPLE_URL);
    if (seq !== sourceSeq) {  // another source was chosen while the camera prompt was open
        if (source !== 'camera') {
            stopCamera();  // the camera had taken the video element over; give it back to the file
            if (source === 'file' || source === 'sample') video.play().catch(() => videoFailed());
        }
        return;
    }
    if (DRAWN(s)) stopCamera();
    source = s;
    video.hidden = DRAWN(s);
    pattern.hidden = !DRAWN(s);
    for (const k of ['camera', 'file', 'sample'] as const) $(`src-${k}`).classList.toggle('on', s === k);
    if (!failed) {
        $('input-note').textContent = NOTES[s];
        $('input-note').classList.remove('warn');
    }
}
$('src-camera').onclick = () => setSource('camera');
$('src-sample').onclick = () => setSource('sample');
$('src-file').onclick = () => ($('file-input') as HTMLInputElement).click();
$('file-input').onchange = () => {
    const input = $('file-input') as HTMLInputElement;
    const file = input.files?.[0];
    input.value = '';  // choosing the same file again fires change again
    if (!file) return;
    sourceSeq++;  // a camera prompt still open gives way to the file
    startFile(file);
    void setSource('file');
};

// G28's and G33's test picture, unchanged (source=pattern): colour bands, a sweeping disc and a clock.
function drawPattern(now: number) {
    const g = pattern.getContext('2d')!;
    const grad = g.createLinearGradient(0, 0, W, H);
    grad.addColorStop(0, '#2b4a6b'); grad.addColorStop(1, '#6b4a2b');
    g.fillStyle = grad; g.fillRect(0, 0, W, H);
    const x = W / 2 + Math.sin(now / 1000) * W * 0.35;
    g.fillStyle = '#d9c27a'; g.beginPath(); g.arc(x, H / 2, 40, 0, Math.PI * 2); g.fill();
    g.fillStyle = '#e8ecf0'; g.font = '600 22px system-ui, sans-serif';
    g.fillText(new Date().toLocaleTimeString('zh-TW', { hour12: false }), 16, 34);
}

// Only the canvas being uploaded is drawn; a camera or a video file draws nothing here.
function drawInput(now: number) {
    if (source === 'pattern') drawPattern(now);
    requestAnimationFrame(drawInput);
}
requestAnimationFrame(drawInput);

// One frame, middle cropped to 16:9 and scaled to 512 x 288, as a JPEG.
function captureJpeg(): Promise<Blob> {
    const g = grab.getContext('2d')!;
    if (!DRAWN(source) && video.videoWidth > 0) {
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
// G45 HA: after an abnormal close (the server died; bench/live_ha.py closed us) the page reconnects by itself, 0.5 s
// then doubling to 2 s, until it is admitted again or the user presses 中斷. With ?ha=resume in the page URL it
// reconnects with the session token from `admitted` (needs the server's snapshot hooks); by default it joins anew.
let reconnectDelay = 500, reconnectTimer: number | undefined, session: string | undefined;
const HA_RESUME = params.get('ha') === 'resume';

function connect(resume?: string, reconnecting = false) {
    if (ws && !resume) return;
    retryResume = undefined;
    if (reconnectTimer) { clearTimeout(reconnectTimer); reconnectTimer = undefined; }
    const old = resume && !reconnecting ? ws : null;
    setConn(reconnecting ? 'server 離線，重新連線中' : resume ? '搬移中' : '連線中', 'wait');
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
            reconnectDelay = 500;
            if (typeof m.session === 'string') session = m.session;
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
        // G45 HA: not our own close (1000), not a refusal, not a migration we could not follow: reconnect
        if (!MEASURE && e.code !== 1000 && e.code !== 4001 && e.code !== 4002 && !(resume && !admitted && !reconnecting)) {
            setConn(`server 離線，${(reconnectDelay / 1000).toFixed(1)} 秒後重新連線`, 'wait');
            $('connect').textContent = '中斷';
            reconnectTimer = window.setTimeout(() => connect(HA_RESUME ? session : undefined, true), reconnectDelay);
            reconnectDelay = Math.min(2000, reconnectDelay * 2);
        }
    };
}

function showConfig(period: number, quality: number) {
    $('s-period').textContent = `${period.toFixed(2)} s`;
    $('s-quality').textContent = `${quality.toFixed(1)} dB`;
}

let retryResume: string | undefined;   // a migration this browser could not follow: 連線 tries it again (30 s)
$('connect').onclick = () => {
    if (reconnectTimer) { clearTimeout(reconnectTimer); reconnectTimer = undefined; setConn('已結束', ''); $('connect').textContent = '連線'; return; }
    if (ws) ws.close(1000); else { const r = retryResume; retryResume = undefined; connect(r); }
};

window.addEventListener('message', (e: MessageEvent) => {
    if (e.origin !== window.location.origin || e.source !== viewer.contentWindow) return;
    const m = e.data;
    if (m?.type === 'ssu-ready') {
        viewerReady = true;
        if (waiting) { const b = waiting; waiting = null; toViewer(b); }
    } else if (m?.type === 'ssu-error') {   // the viewer could not start (no WebGPU, a limit the GPU lacks, ...)
        viewer.parentElement!.dataset.msg = `這個瀏覽器畫不出 3D：${m.message}`;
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
