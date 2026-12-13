// Measurement mode for user.html and monitor.html (G28, experiments/viewer/run_G28_viewer-browser.sh).
//
// URL parameters: measure=<seconds> turns it on; warmup=5 (s, not counted); arm=A|B and run=<n>
// label the result. After the warm-up the page clears the viewers' statistics, measures for the
// given time, then POSTs everything to the server's /metrics (the fake server stores it; this is a
// measurement hook, not part of #20's protocol) and shows that it is done.
import type { SsuStats } from './ssu-apply';

// Viewer parameters a page passes on to the viewer iframes it embeds (G33: GPU path, replay, GPU timing;
// the view: ssu_view, ssu_depth, ssu_res).
export const VIEWER_PARAMS = ['ssu_gpu', 'ssu_interp', 'ssu_replay_ms', 'gpu_timing', 'ssu_view', 'ssu_depth', 'ssu_res'];
export function viewerQuery(params: URLSearchParams): string {
    const query = VIEWER_PARAMS.filter((k) => params.has(k)).map((k) => `&${k}=${encodeURIComponent(params.get(k)!)}`).join('');
    // Measurement mode keeps the view G28 and G33 measured: the flat slab at 512 x 288.
    return params.has('measure') && !params.has('ssu_view') ? `${query}&ssu_view=flat` : query;
}

export interface MeasureConfig { seconds: number; warmup: number; arm: string; run: number; metricsUrl: string; }

export function measureConfig(params: URLSearchParams, server: string): MeasureConfig | null {
    const seconds = parseFloat(params.get('measure') ?? '0');
    if (!(seconds > 0)) return null;
    return {
        seconds,
        warmup: parseFloat(params.get('warmup') ?? '5'),
        arm: params.get('arm') ?? 'X',
        run: parseInt(params.get('run') ?? '1'),
        metricsUrl: `${server.replace(/^ws/, 'http')}/metrics`,
    };
}

// What every report carries about the browser and the machine it ran on.
export async function environment() {
    let adapter: Record<string, unknown> = {};
    try {
        const a = await navigator.gpu?.requestAdapter();
        if (a) adapter = { vendor: a.info.vendor, architecture: a.info.architecture, device: a.info.device, description: a.info.description };
    } catch { /* no WebGPU adapter info */ }
    return {
        userAgent: navigator.userAgent,
        adapter,
        screen: { width: screen.width, height: screen.height, devicePixelRatio: window.devicePixelRatio },
        window: { width: window.innerWidth, height: window.innerHeight },
        hardwareConcurrency: navigator.hardwareConcurrency,
    };
}

export function clearStats(stats: SsuStats) {
    stats.cpuMs.length = 0;
    stats.gpuDoneMs.length = 0;
    stats.frameMs.length = 0;
    for (const xs of Object.values(stats.gpu)) xs.length = 0;
}

export function snapshotStats(stats: SsuStats) {
    return {
        user: stats.user, applied: stats.applied, path: stats.path, interp: stats.interp, check: stats.check,
        applyCpuMs: [...stats.cpuMs], applyGpuDoneMs: [...stats.gpuDoneMs], frameMs: [...stats.frameMs],
        gpuMs: Object.fromEntries(Object.entries(stats.gpu).map(([k, v]) => [k, [...v]])),
    };
}

// A small card in the corner that says what the measurement is doing.
export function banner() {
    const el = document.createElement('div');
    el.style.cssText = 'position:fixed;right:20px;bottom:20px;z-index:20;padding:12px 16px;border-radius:14px;'
        + 'background:var(--page);color:var(--ink-1);font:13px var(--sans);'
        + 'box-shadow:var(--raised);font-variant-numeric:tabular-nums';
    document.body.appendChild(el);
    let timer = 0;
    return {
        say(text: string, colour = 'var(--ink-1)') { clearInterval(timer); el.style.color = colour; el.textContent = text; },
        countdown(label: string, seconds: number) {
            clearInterval(timer);
            el.style.color = 'var(--ink-1)';
            const end = performance.now() + seconds * 1000;
            const tick = () => { el.textContent = `${label}: ${Math.max(0, Math.ceil((end - performance.now()) / 1000))} s left`; };
            tick();
            timer = window.setInterval(tick, 250);
        },
    };
}

export async function report(cfg: MeasureConfig, payload: object): Promise<void> {
    // text/plain keeps this a simple cross-origin request (no preflight); the server answers with CORS headers.
    const r = await fetch(cfg.metricsUrl, { method: 'POST', headers: { 'content-type': 'text/plain' }, body: JSON.stringify(payload) });
    if (!r.ok) throw new Error(`${cfg.metricsUrl}: ${r.status}`);
    // Tell bench.html (when it runs this page) to load the next one.
    if (window.parent !== window) window.parent.postMessage({ type: 'measure-done', arm: cfg.arm, run: cfg.run }, window.location.origin);
}

// Browsers stop drawing a page nobody can see: a hidden tab, a minimised window, or (Chrome on Windows) a window
// fully covered by another one all report visibilityState 'hidden' and get no animation frames. A window measured
// like that measures the browser's power saving, not the viewer, so it is thrown away (G28 amendment, 2026-12-08):
// `interrupt` runs when the page is hidden while `active()` holds, `resume` when it is visible again.
export function guardVisibility(active: () => boolean, interrupt: () => void, resume: () => void) {
    let interrupted = false;
    document.addEventListener('visibilitychange', () => {
        if (document.visibilityState === 'hidden' && active()) { interrupted = true; interrupt(); }
        else if (document.visibilityState === 'visible' && interrupted) { interrupted = false; resume(); }
    });
}

export const INTERRUPTED_TEXT = 'The tab was hidden or left, so this run does not count; it warms up again when you come back';
