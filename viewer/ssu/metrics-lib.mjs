// Helpers shared by the browser experiments' metrics scripts (g28-metrics.mjs, g33-metrics.mjs).
import fs from 'node:fs';
import path from 'node:path';

export const pct = (xs, p) => {
    if (!xs.length) return NaN;
    const s = [...xs].sort((a, b) => a - b);
    return s[Math.min(s.length - 1, Math.max(0, Math.ceil((p / 100) * s.length) - 1))];   // nearest rank
};
export const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;
export const r1 = (v) => Math.round(v * 10) / 10;
export const r2 = (v) => Math.round(v * 100) / 100;

// Refresh intervals of the displays (ms) and the one nearest a measured frame interval.
export function displays(meta) {
    const hz = (meta.refreshHz ?? []).filter((h) => h > 0);
    const intervals = hz.map((h) => 1000 / h);
    return {
        intervals,
        minHz: Math.min(...hz),
        nearest: (ms) => intervals.reduce((best, iv) => (Math.abs(iv - ms) < Math.abs(best - ms) ? iv : best), intervals[0] ?? NaN),
    };
}

export function viewSummary(v) {
    return {
        applies: v.applyGpuDoneMs.length,
        applyGpuP50: r1(pct(v.applyGpuDoneMs, 50)), applyGpuP95: r1(pct(v.applyGpuDoneMs, 95)),
        applyCpuP50: r1(pct(v.applyCpuMs, 50)),
        frames: v.frameMs.length,
        frameP50: r1(pct(v.frameMs, 50)), frameP99: r1(pct(v.frameMs, 99)),
        fps: r1(1000 / mean(v.frameMs)),
    };
}

// Validity (G28 amendment, 2026-12-08): a view whose page was not drawing the whole window measured the browser's
// power saving. Each view needs >= 90% of the frames the slowest display would show and >= 90% of the updates sent.
export const validView = (v, seconds, minHz, period = 1) => v.frames >= 0.9 * seconds * minHz && v.applies >= 0.9 * seconds / period;

// /control events (the fake server's --log) from the given files, inside [start, end].
export function eventsIn(files, start, end) {
    return files.filter((f) => fs.existsSync(f)).flatMap((f) => fs.readFileSync(f, 'utf8').trim().split('\n').filter(Boolean).map((l) => JSON.parse(l)))
        .filter((e) => e.t >= start && e.t <= end);
}

// End to end for one user's window: release -> first drawn (shown.e2e), server part (update.latency), and the browser part.
export function endToEnd(ev, end) {
    const lat = new Map(ev.filter((e) => e.event === 'update').map((e) => [e.keyframe, e.latency * 1000]));
    const shown = ev.filter((e) => e.event === 'shown' && e.t <= end);
    const e2e = shown.map((e) => e.e2e * 1000);
    const browser = shown.filter((e) => lat.has(e.keyframe)).map((e) => e.e2e * 1000 - lat.get(e.keyframe));
    return { results: shown.length, e2e, server: [...lat.values()], browser };
}

export const readJson = (dir, f) => JSON.parse(fs.readFileSync(path.join(dir, f), 'utf8'));
