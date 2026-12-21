// bench.html (G33 amendment, 2026-12-09): runs the measurement pages one after another in one window, so a
// runner can start Chrome on it and nobody has to open the URLs. Each page loads in a full-window iframe (its
// visibility follows this window's); when its report is saved it posts 'measure-done' (measure.ts) and the next
// page loads. Opened as bench.html?list=<encodeList(urls)> by experiments/viewer/run_G33_gpu-eval.sh.
import { decodeList, nextIndex } from './bench-list';

const frame = document.getElementById('run') as HTMLIFrameElement;
const status = document.getElementById('status')!;
let list: string[] = [];
let current = 0;

function label(i: number): string {
    const p = new URLSearchParams(list[i].split('?')[1] ?? '');
    return `${p.get('arm')} run ${p.get('run')}`;
}

function load(i: number) {
    current = i;
    status.textContent = `${i + 1} / ${list.length}: ${label(i)}`;
    frame.src = list[i];
}

try {
    list = decodeList(new URLSearchParams(window.location.search).get('list') ?? '');
    if (list.length === 0) throw new Error('empty list');
    load(0);
} catch (err) {
    status.textContent = `Bad schedule URL: ${(err as Error).message}`;
}

window.addEventListener('message', (e: MessageEvent) => {
    if (e.origin !== window.location.origin || e.source !== frame.contentWindow || e.data?.type !== 'measure-done') return;
    const next = nextIndex(list, current, e.data);
    if (next === current) return;
    if (next === -1) {
        frame.src = 'about:blank';
        status.textContent = `All ${list.length} done; you can close this window`;
        return;
    }
    setTimeout(() => load(next), 1500);   // let the finished page close its connection first
});
