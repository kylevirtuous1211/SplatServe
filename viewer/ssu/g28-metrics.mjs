#!/usr/bin/env node
// G28's numbers from the raw outputs of experiments/viewer/run_G28_viewer-browser.sh:
//   node viewer/ssu/g28-metrics.mjs outputs/viewer/G28
// Reads meta.json, metrics/<arm>-run<n>.json (what the pages measured) and <arm>/events.jsonl (what the
// fake server reported on /control), writes metrics.json and prints the tables LOG.md quotes.
import fs from 'node:fs';
import path from 'node:path';
import { pct, mean, r1, displays, viewSummary, validView as validViewLib, eventsIn } from './metrics-lib.mjs';

const OUT = process.argv[2] ?? 'outputs/viewer/G28';
const read = (f) => JSON.parse(fs.readFileSync(path.join(OUT, f), 'utf8'));
const meta = read('meta.json');

const { intervals, minHz, nearest } = displays(meta);
const PERIOD = 1;   // s, the fake server's --period in both arms
const validView = (v, seconds) => validViewLib(v, seconds, minHz, PERIOD);

function events(arm, start, end) {
    return eventsIn([path.join(OUT, arm, 'events.jsonl')], start, end);
}

const runs = fs.readdirSync(path.join(OUT, 'metrics')).filter((f) => /^[AB]-run\d+\.json$/.test(f)).sort();
const result = { meta, refreshIntervalsMs: intervals.map(r1), runs: {}, predictions: {} };

for (const f of runs) {
    const m = read(path.join('metrics', f));
    const key = f.replace('.json', '');
    const r = { arm: m.arm, run: m.run, seconds: r1(m.end - m.start), restarts: m.restarts ?? 0, adapter: m.env?.adapter, userAgent: m.env?.userAgent,
        views: m.views.map((v) => ({ rank: v.rank ?? m.rank ?? v.user, ...viewSummary(v) })) };
    r.views.forEach((v) => { v.valid = validView(v, r.seconds); });
    r.valid = r.views.length > 0 && r.views.every((v) => v.valid);
    if (m.arm === 'A') {
        // End to end from the server's own events: release -> first drawn (shown.e2e); server part from update.latency.
        const ev = events('A', m.start, m.end + 2);
        const lat = new Map(ev.filter((e) => e.event === 'update').map((e) => [e.keyframe, e.latency * 1000]));
        const shown = ev.filter((e) => e.event === 'shown' && e.t <= m.end);
        const e2e = shown.map((e) => e.e2e * 1000);
        const browser = shown.filter((e) => lat.has(e.keyframe)).map((e) => e.e2e * 1000 - lat.get(e.keyframe));
        Object.assign(r, {
            results: shown.length,
            e2eP50: r1(pct(e2e, 50)), e2eP95: r1(pct(e2e, 95)),
            serverP50: r1(pct([...lat.values()], 50)),
            browserP50: r1(pct(browser, 50)), browserP95: r1(pct(browser, 95)),
            captureToShownP50: r1(pct(m.captureToShownMs ?? [], 50)),
        });
    }
    result.runs[key] = r;
}

// The registered predictions (runner header): every run must satisfy each to hold.
const all = Object.values(result.runs).filter((r) => r.valid);   // predictions are judged on valid runs only
const invalid = Object.entries(result.runs).filter(([, r]) => !r.valid).map(([k]) => k);
result.invalid = invalid;
const A = all.filter((r) => r.arm === 'A'), B = all.filter((r) => r.arm === 'B');
const views = (rs) => rs.flatMap((r) => r.views);
const holds = (xs, ok) => (xs.length === 0 ? null : xs.every(ok));   // null: no valid run to judge
result.predictions = {
    P1: holds(views(all), (v) => v.applyGpuP50 <= 20),
    P2: holds(views(A), (v) => Math.abs(v.frameP50 - nearest(v.frameP50)) <= 0.1 * nearest(v.frameP50) && v.frameP99 <= 2 * nearest(v.frameP50)),
    P3: holds(views(B), (v) => v.frameP99 <= 2 * nearest(v.frameP50)),
    P4: holds(A, (r) => r.e2eP95 <= 250),
    P5: holds(A, (r) => r.browserP50 <= 80),
};
fs.writeFileSync(path.join(OUT, 'metrics.json'), JSON.stringify(result, null, 2));

// ---- tables ----
console.log(`G28 · ${meta.date} · ${meta.gpu} · displays ${(meta.refreshHz ?? []).join(', ')} Hz · commit ${meta.commit}${meta.dirty ? ' (dirty)' : ''}`);
const ua = all[0]?.userAgent?.match(/Chrome\/[\d.]+/)?.[0];
if (ua) console.log(`browser ${ua}, adapter ${JSON.stringify(all[0].adapter)}`);
console.log('\n(! = invalid)\nrun       view  applies  apply GPU p50/p95  CPU p50  frames  frame p50/p99    fps');
for (const [key, r] of Object.entries(result.runs)) {
    for (const v of r.views) {
        console.log(`${(v.valid ? ' ' : '!') + key.padEnd(8)} ${String(v.rank).padStart(4)}  ${String(v.applies).padStart(7)}  ${String(v.applyGpuP50).padStart(8)} / ${String(v.applyGpuP95).padEnd(6)}  ${String(v.applyCpuP50).padStart(7)}`
            + `  ${String(v.frames).padStart(6)}  ${String(v.frameP50).padStart(6)} / ${String(v.frameP99).padEnd(6)}  ${String(v.fps).padStart(5)}`);
    }
}
console.log('\narm A    results  e2e p50/p95 (ms)  server p50  browser p50/p95  capture->shown p50 (page clock)');
for (const r of A) {
    console.log(`run ${r.run}    ${String(r.results).padStart(7)}  ${String(r.e2eP50).padStart(7)} / ${String(r.e2eP95).padEnd(7)}  ${String(r.serverP50).padStart(10)}  ${String(r.browserP50).padStart(7)} / ${String(r.browserP95).padEnd(7)}  ${r.captureToShownP50}`);
}
console.log('\npredictions (valid runs only):', Object.entries(result.predictions).map(([k, v]) => `${k} ${v === null ? 'not judged' : v ? 'holds' : 'REFUTED'}`).join(', '));
if (invalid.length) {
    console.log(`\nINVALID (too few frames or updates, the page was not drawing): ${invalid.join(', ')}`);
    console.log(`  need >= ${Math.ceil(0.9 * 60 * minHz)} frames and >= ${Math.ceil(0.9 * 60 / PERIOD)} updates per view in 60 s; measure those runs again`);
    process.exit(4);
}
