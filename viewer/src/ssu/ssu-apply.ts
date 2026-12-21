// Applying one SSU1 update to the buffers the renderer draws from, shared by the replay player
// (ssu-player.ts) and the external mode (ssu-external.ts). Every StreamSplat update has the same
// number of Gaussians, and a static scene's buffers hold its capacity, so the GPU buffers made by
// ssu-loader.ts are overwritten, never reallocated.
// Timings and the frame rate go to window.__ssu for the pages that embed the viewer.
//
// Two paths (G33):
//   CPU (default, G28): parse and evaluate in JavaScript (evaluateAt), then writeBuffer the result.
//   GPU (ssu_gpu=1):    copy the raw payload to the GPU and evaluate there (ssu-gpu.ts).
//                       StreamSplat updates only; static scenes always take the CPU path.
// With the GPU path, ssu_interp=replay re-evaluates every frame at t = (now - arrival) / period,
// clamped to 1, so the motion from the older keyframe to the newer one plays over one period
// (ssu_replay_ms, default 1000) instead of the picture jumping once per update.
// gpu_timing=1 (with timestamp-query) collects the renderer's per-stage GPU time every 2 s.
import type { PLYObject } from '../ply-loader';
import type { GaussianRenderer } from '../gaussian-renderer';
import { parseHeader, parseSsu, evaluateAt, evaluateStatic, GS_STRIDE, type Evaluated, type EvaluateOptions, type SsuUpdate } from './ssu';
import { GpuEvaluator, type CheckResult } from './ssu-gpu';

export interface GpuStageMs { cull: number[]; preprocess: number[]; sort: number[]; render: number[]; eval: number[]; }

export interface SsuStats {
    user: number;
    keyframe: number;      // keyframe of the update on screen
    applied: number;
    path: 'cpu' | 'gpu';
    interp: 'none' | 'replay';
    // per applied update, ms: the CPU part (CPU path: parse + evaluate + queue the copy; GPU path: read the
    // header + queue the payload copy and the evaluation), then until the GPU finished it
    cpuMs: number[];
    gpuDoneMs: number[];
    fps: number;           // animation frames in the last full second (the renderer draws one per frame)
    frameMs: number[];     // time between consecutive animation frames, ms (G28: frame time p50 / p99)
    gpu: GpuStageMs;       // per frame, from GPU timestamps (gpu_timing=1); eval 0 when it did not run
    check: CheckResult | null;   // G33 bug check: GPU against CPU evaluation of the first update
}

export interface Applied { user: number; keyframe: number; cpuMs: number; gpuDoneMs: number; }

export interface ApplierContext { renderer?: GaussianRenderer | null; params?: URLSearchParams; }

const KEEP = 20000;   // samples kept per series: 70 s at up to 240 Hz, for the measurement windows

export function createApplier(device: GPUDevice, pc: PLYObject, opts: { t: number } & EvaluateOptions, ctx: ApplierContext = {}) {
    const params = ctx.params ?? new URLSearchParams();
    const gpuPath = params.get('ssu_gpu') === '1';
    const replay = gpuPath && params.get('ssu_interp') === 'replay';
    const replayMs = parseFloat(params.get('ssu_replay_ms') ?? '1000');
    const stats: SsuStats = {
        user: -1, keyframe: -1, applied: 0, path: gpuPath ? 'gpu' : 'cpu', interp: replay ? 'replay' : 'none',
        cpuMs: [], gpuDoneMs: [], fps: 0, frameMs: [],
        gpu: { cull: [], preprocess: [], sort: [], render: [], eval: [] }, check: null,
    };
    (window as any).__ssu = stats;
    const push = (xs: number[], v: number) => { xs.push(v); if (xs.length > KEEP) xs.shift(); };

    // Count animation frames per second and keep each frame's interval; the renderer submits one
    // frame per requestAnimationFrame, so these are the renderer's frames.
    let frames = 0, since = performance.now(), last = -1;
    const countFrame = (now: number) => {
        frames++;
        if (last >= 0) push(stats.frameMs, now - last);
        last = now;
        if (now - since >= 1000) {
            stats.fps = Math.round((frames * 1000) / (now - since));
            frames = 0;
            since = now;
        }
        requestAnimationFrame(countFrame);
    };
    requestAnimationFrame(countFrame);

    // GPU stage times: the renderer keeps 200 frames of timestamps, so read them every 2 s.
    const renderer = ctx.renderer;
    if (renderer && params.get('gpu_timing') === '1' && device.features.has('timestamp-query')) {
        let reading = false;
        setInterval(async () => {
            if (reading) return;
            reading = true;
            try {
                const b = await renderer.readBreakdown();
                b.cull_ms.forEach((v, i) => {
                    push(stats.gpu.cull, v); push(stats.gpu.preprocess, b.preprocess_ms[i]);
                    push(stats.gpu.sort, b.sort_ms[i]); push(stats.gpu.render, b.render_ms[i]); push(stats.gpu.eval, b.pre_frame_ms[i]);
                });
            } finally { reading = false; }
        }, 2000);
    }

    let scratch: Evaluated | undefined;
    const evaluator = gpuPath ? new GpuEvaluator(device, pc, opts) : null;
    let arrival = 0;
    if (evaluator && replay && renderer) {
        renderer.pre_frame = (encoder, timestampWrites) => {
            if (arrival === 0) return false;
            const t = Math.min(1, (performance.now() - arrival) / replayMs);
            evaluator.encode(encoder, t, timestampWrites);
            return true;
        };
    }

    // A static scene's count changes from update to update: write its rows, and zero the rows the
    // previous update drew past them (opacity 0 is never drawn). The first update clears every row.
    let drawnRows = pc.num_points;
    function writeStatic(u: SsuUpdate) {
        if (u.header.sh_degree !== pc.sh_degree) throw new Error(`update has SH degree ${u.header.sh_degree}, the buffers hold ${pc.sh_degree}`);
        const n = u.header.count;
        evaluateStatic(u, pc.gaussian_cpu, pc.sh_cpu);
        const rows = Math.max(n, drawnRows);
        pc.gaussian_cpu.fill(0, n * GS_STRIDE, rows * GS_STRIDE);
        device.queue.writeBuffer(pc.gaussian_3d_buffer, 0, pc.gaussian_cpu, 0, rows * GS_STRIDE);
        device.queue.writeBuffer(pc.sh_buffer, 0, pc.sh_cpu, 0, n * pc.sh_stride);
        drawnRows = n;
    }

    // Apply one update; resolves when the GPU has finished it.
    async function apply(buffer: ArrayBuffer): Promise<Applied> {
        const gpu = evaluator && parseHeader(buffer).kind !== 'static' ? evaluator : null;
        if (gpu && !stats.check) {   // first update: the bug check, outside the timed part
            stats.check = await gpu.selfCheck(buffer, opts.t);
            console.log(`[ssu] GPU evaluation against CPU: max normalised error ${stats.check.maxErr.toExponential(2)} (component ${stats.check.component})`);
        }
        const a = performance.now();
        let user: number, keyframe: number;
        if (gpu) {
            const h = gpu.upload(buffer);
            user = h.user; keyframe = h.keyframe;
            if (replay) { arrival = performance.now(); gpu.evaluateNow(0); }   // the first frame shows t = 0
            else gpu.evaluateNow(opts.t);
        } else {
            const u = parseSsu(buffer);
            if (u.header.kind === 'static') {
                writeStatic(u);
            } else {
                if (u.header.count !== pc.num_points) {
                    throw new Error(`update has ${u.header.count} Gaussians, the buffers hold ${pc.num_points}`);
                }
                scratch = evaluateAt(u, opts.t, opts, scratch);
                device.queue.writeBuffer(pc.gaussian_3d_buffer, 0, scratch.gaussian);
                device.queue.writeBuffer(pc.sh_buffer, 0, scratch.sh);
            }
            user = u.header.user; keyframe = u.header.keyframe;
        }
        const b = performance.now();
        await device.queue.onSubmittedWorkDone();
        const c = performance.now();
        stats.user = user;
        stats.keyframe = keyframe;
        stats.applied++;
        push(stats.cpuMs, b - a);
        push(stats.gpuDoneMs, c - a);
        return { user, keyframe, cpuMs: b - a, gpuDoneMs: c - a };
    }

    return { apply, stats };
}

// Resolves once a frame drawn after this call has finished on the GPU: two animation frames
// (so the render loop has drawn with the new buffers), then the queue is drained.
export async function afterNextDrawnFrame(device: GPUDevice): Promise<void> {
    await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
    await device.queue.onSubmittedWorkDone();
}
