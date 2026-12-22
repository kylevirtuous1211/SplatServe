#!/usr/bin/env node
// G33's numbers from the raw outputs of experiments/viewer/run_G33_gpu-eval.sh:
//   node viewer/ssu/g33-metrics.mjs outputs/viewer/G33
// Arms: A-cpu, A-gpu, A-replay (one user), B-cpu, B-gpu (four views); runs metrics/<arm>-run<n>.json,
// server events events-<group><n>.jsonl. Writes metrics.json, prints the tables; exits 3 if the GPU
// evaluation disagrees with the CPU one (bug check), 4 if a run is invalid.
import fs from 'node:fs';
import path from 'node:path';
import { pct, r1, r2, displays, viewSummary, validView, eventsIn, endToEnd, readJson } from './metrics-lib.mjs';

const OUT = process.argv[2] ?? 'outputs/viewer/G33';
const meta = readJson(OUT, 'meta.json');
const { intervals, minHz, nearest } = displays(meta);
const CHECK_LIMIT = 1e-5;
const ARMS = ['A-cpu', 'A-gpu', 'A-replay', 'B-cpu', 'B-gpu'];
// Each group of runs has its own server and log (events-<A|B><run>.jsonl); arm A's end to end reads only its group's.
const groupLog = (group, run) => [path.join(OUT, `events-${group}${run}.jsonl`)];

const runs = {};
for (const f of fs.readdirSync(path.join(OUT, 'metrics')).filter((x) => x.endsWith('.json')).sort()) {
    const m = readJson(path.join(OUT, 'metrics'), f);
    const seconds = m.end - m.start;
    const views = m.views.map((v) => {
        const s = { rank: v.rank ?? m.rank ?? v.user, path: v.path, interp: v.interp, check: v.check, ...viewSummary(v) };
        s.valid = validView(s, seconds, minHz);
        const g = v.gpuMs ?? {};
        const frames = (g.cull ?? []).map((_, i) => g.cull[i] + g.preprocess[i] + g.sort[i] + g.render[i] + (g.eval?.[i] ?? 0));
        const evalRan = (g.eval ?? []).filter((x) => x > 0);
        Object.assign(s, {
            gpuFrames: frames.length,
            gpuTotalP50: r2(pct(frames, 50)), gpuTotalP99: r2(pct(frames, 99)),
            gpuEvalP50: r2(pct(evalRan, 50)), gpuEvalP99: r2(pct(evalRan, 99)), evalFrames: evalRan.length,
            gpuSortP50: r2(pct(g.sort ?? [], 50)), gpuRenderP50: r2(pct(g.render ?? [], 50)),
            applyCpuP50x: r2(pct(v.applyCpuMs, 50)),
        });
        return s;
    });
    const r = { arm: m.arm, run: m.run, seconds: r1(seconds), restarts: m.restarts ?? 0, views, valid: views.length > 0 && views.every((v) => v.valid) };
    if (m.arm.startsWith('A-')) {
        const e = endToEnd(eventsIn(groupLog('A', m.run), m.start, m.end + 2), m.end);
        Object.assign(r, { results: e.results, e2eP50: r1(pct(e.e2e, 50)), e2eP95: r1(pct(e.e2e, 95)), serverP50: r1(pct(e.server, 50)),
            browserP50: r1(pct(e.browser, 50)), browserP95: r1(pct(e.browser, 95)), browser: e.browser });
        // Arm A also needs the end to end it is judged on: >= 90% of the window's results shown in its server's log.
        if (e.results < 0.9 * seconds) r.valid = false;
    }
    runs[f.replace('.json', '')] = r;
}

const valid = Object.values(runs).filter((r) => r.valid);
const invalid = Object.entries(runs).filter(([, r]) => !r.valid).map(([k]) => k);
const arm = (a) => valid.filter((r) => r.arm === a);
const views = (a) => arm(a).flatMap((r) => r.views);
const holds = (xs, ok) => (xs.length === 0 ? null : xs.every(ok));

// Bug check: every GPU view's first update evaluated on the GPU equals the CPU evaluation.
const checks = Object.values(runs).flatMap((r) => r.views).filter((v) => v.path === 'gpu');
const worstCheck = Math.max(...checks.map((v) => v.check?.maxErr ?? Infinity));

// P3 pools the browser part of both runs per arm.
const browserPool = (a) => arm(a).flatMap((r) => r.browser);
const p3gap = pct(browserPool('A-cpu'), 50) - pct(browserPool('A-gpu'), 50);

const predictions = {
    P1: holds([...views('A-gpu'), ...views('B-gpu')], (v) => v.applyCpuP50x <= 1),
    P2: holds(views('A-replay'), (v) => v.gpuEvalP50 <= 0.3),
    P3: arm('A-cpu').length && arm('A-gpu').length ? p3gap >= 3 && p3gap <= 10 : null,
    P4: holds(ARMS.flatMap(views), (v) => v.frameP99 <= 2 * nearest(v.frameP50)),
    P5: holds(views('A-replay'), (v) => v.gpuTotalP99 <= 8),
};
const result = { meta, refreshIntervalsMs: intervals.map(r1), worstCheck, p3BrowserGapMs: r1(p3gap), predictions, invalid,
    runs: Object.fromEntries(Object.entries(runs).map(([k, r]) => [k, { ...r, browser: undefined }])) };
fs.writeFileSync(path.join(OUT, 'metrics.json'), JSON.stringify(result, null, 2));

console.log(`G33 · ${meta.date} · ${meta.gpu} · displays ${(meta.refreshHz ?? []).join(', ')} Hz · commit ${meta.commit}${meta.dirty ? ' (dirty)' : ''}`);
console.log(`bug check: GPU against CPU evaluation, worst normalised error ${worstCheck.toExponential(2)} (limit ${CHECK_LIMIT})`);
console.log('\n(! = invalid)\nrun            view  applies  CPU p50  apply GPU-done p50/p95  frame p50/p99   GPU/frame p50/p99  eval p50  sort p50  render p50');
for (const [k, r] of Object.entries(runs)) {
    for (const v of r.views) {
        console.log(`${(v.valid ? ' ' : '!') + k.padEnd(14)}${String(v.rank).padStart(4)}  ${String(v.applies).padStart(7)}  ${String(v.applyCpuP50x).padStart(7)}  `
            + `${String(v.applyGpuP50).padStart(9)} / ${String(v.applyGpuP95).padEnd(9)}  ${String(v.frameP50).padStart(5)} / ${String(v.frameP99).padEnd(6)}  `
            + `${String(v.gpuTotalP50).padStart(7)} / ${String(v.gpuTotalP99).padEnd(7)}  ${String(v.gpuEvalP50).padStart(8)}  ${String(v.gpuSortP50).padStart(8)}  ${String(v.gpuRenderP50).padStart(10)}`);
    }
}
console.log('\narm A          results  e2e p50/p95 (ms)  server p50  browser p50/p95');
for (const [k, r] of Object.entries(runs).filter(([, r]) => r.arm.startsWith('A-'))) {
    console.log(`${k.padEnd(14)} ${String(r.results).padStart(7)}  ${String(r.e2eP50).padStart(7)} / ${String(r.e2eP95).padEnd(7)}  ${String(r.serverP50).padStart(10)}  ${String(r.browserP50).padStart(7)} / ${r.browserP95}`);
}
console.log(`\nP3: browser part p50, A-cpu minus A-gpu (both runs pooled): ${r1(p3gap)} ms`);
console.log('predictions (valid runs only):', Object.entries(predictions).map(([k, v]) => `${k} ${v === null ? 'not judged' : v ? 'holds' : 'REFUTED'}`).join(', '));
if (!(worstCheck <= CHECK_LIMIT)) { console.log('BUG CHECK FAILED: GPU and CPU evaluations differ'); process.exit(3); }
if (invalid.length) {
    console.log(`\nINVALID (too few frames, updates or shown results): ${invalid.join(', ')}; measure those runs again`);
    process.exit(4);
}
