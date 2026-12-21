// External mode (G28): the viewer draws updates that the page embedding it hands over, instead of
// fetching files. Used by user.html (one user's results from the server) and monitor.html
// (every user's results forwarded to the dashboard). Opened as
//   index.html?model_url=stream.ssu&ssu_external=1
//
// Messages with the parent page (window.postMessage, same origin only):
//   viewer -> parent  { type: 'ssu-ready' }                       listening; send updates now
//   parent -> viewer  { type: 'ssu', buffer: ArrayBuffer }        one SSU1 message; transfer the buffer
//   viewer -> parent  { type: 'ssu-shown', user, keyframe, applyMs }   first frame drawn with it
//   viewer -> parent  { type: 'ssu-error', message }
//   parent -> viewer  { type: 'ssu-camera', action, on }           an on-screen camera button (orbit-control.ts)
//
// If updates arrive faster than they are drawn, only the newest waiting one is kept, as the server
// keeps at most one unsent result per user (#20).
import type { PLYObject } from '../ply-loader';
import { ssuOptionsFromUrl } from './ssu-loader';
import { createApplier, afterNextDrawnFrame } from './ssu-apply';
import type { GaussianRenderer } from '../gaussian-renderer';

let pending: ArrayBuffer | null = null;
let wake: (() => void) | null = null;
let listening = false;

function post(msg: object) {
    if (window.parent !== window) window.parent.postMessage(msg, window.location.origin);
}

function listen() {
    if (listening) return;
    listening = true;
    window.addEventListener('message', (e: MessageEvent) => {
        if (e.origin !== window.location.origin || e.source !== window.parent) return;
        if (e.data?.type !== 'ssu' || !(e.data.buffer instanceof ArrayBuffer)) return;
        pending = e.data.buffer;   // a newer update replaces one not yet drawn
        if (wake) { const w = wake; wake = null; w(); }
    });
    post({ type: 'ssu-ready' });
}

function next(): Promise<ArrayBuffer> {
    return new Promise((resolve) => {
        const take = () => { const b = pending!; pending = null; resolve(b); };
        if (pending) take(); else wake = take;
    });
}

// The first update, which ssu-loader.ts needs to size the GPU buffers. It is kept and drawn again
// by startSsuExternal so the parent also gets 'ssu-shown' for it.
let first: ArrayBuffer | null = null;
export async function firstExternalUpdate(): Promise<ArrayBuffer> {
    listen();
    const b = await next();
    first = b.slice(0);
    return b;
}

export async function startSsuExternal(device: GPUDevice, pc: PLYObject, params: URLSearchParams,
    renderer: GaussianRenderer | null = null): Promise<void> {
    const { apply } = createApplier(device, pc, ssuOptionsFromUrl(params), { renderer, params });
    if (first) { pending = pending ?? first; first = null; }
    for (;;) {
        const buffer = await next();
        try {
            const r = await apply(buffer);
            await afterNextDrawnFrame(device);
            post({ type: 'ssu-shown', user: r.user, keyframe: r.keyframe, applyMs: r.gpuDoneMs });
        } catch (err) {
            post({ type: 'ssu-error', message: String((err as Error)?.message ?? err) });
        }
    }
}
