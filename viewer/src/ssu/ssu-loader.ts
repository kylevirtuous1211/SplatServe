// Loads one SSU1 update (a StreamSplat update or a static scene) into the same PLYObject the PLY
// loader returns, so WebSplatter's renderers draw it unchanged. All conversion rules are in ./ssu.ts.
// A static stream's buffers hold header.capacity Gaussians from the first update on, so every later
// update fits in place (ssu-apply.ts); the rows past count stay zero, and the renderer drops them.
//
// URL parameters (all optional):
//   ssu_t=1          time to draw, 0 = older keyframe, 1 = newer keyframe (StreamSplat's keyframe PSNR is at 0 and 1)
//   ssu_only=all     all | older | newer: draw both keyframes' Gaussians or one half
//   ssu_view=3d      3d: real depths, a narrow camera that turns around the scene (ssu.ts, FOV_3D);
//                    flat: G28's thin slab, the default in measurement mode (measure=...), which G28
//                    and G33 measured
//   ssu_depth        units of depth per unit of d: 0.55 in 3d, 0.01 in flat
import type { PLYObject } from '../ply-loader';
import { log } from '../utils/simple-console';
import { PadTo4Bytes } from '../utils/util';
import { parseSsu, evaluateAt, evaluateStatic, shStride, GS_STRIDE, DEPTH_SQUASH, DEPTH_3D, DIST_3D, PIVOT_D, type EvaluateOptions, type Evaluated, type SsuHeader, type SsuUpdate } from './ssu';
import { firstExternalUpdate } from './ssu-external';

export type SsuView = '3d' | 'flat';

export function ssuViewFromUrl(params: URLSearchParams): SsuView {
    const v = params.get('ssu_view');
    if (v === 'flat' || v === '3d') return v;
    return params.has('measure') ? 'flat' : '3d';
}

export function ssuOptionsFromUrl(params: URLSearchParams): { t: number } & EvaluateOptions {
    const view = ssuViewFromUrl(params);
    const depth = parseFloat(params.get('ssu_depth') ?? String(view === '3d' ? DEPTH_3D : DEPTH_SQUASH));
    return {
        t: parseFloat(params.get('ssu_t') ?? '1'),
        only: (params.get('ssu_only') ?? 'all') as EvaluateOptions['only'],
        depthSquash: depth,
        zBase: view === '3d' ? DIST_3D - depth * PIVOT_D : undefined,
    };
}

function staticCapacityRows(update: SsuUpdate): Evaluated {
    const capacity = update.header.capacity!;
    const gaussian = new Float32Array(capacity * GS_STRIDE);
    const sh = new Float32Array(capacity * shStride(update.header.sh_degree!));
    evaluateStatic(update, gaussian, sh);
    return { numPoints: capacity, gaussian, sh, hidden: 0 };
}

export async function loadSsuFromURL(url: string, device: GPUDevice, params: URLSearchParams): Promise<{ pc: PLYObject; header: SsuHeader }> {
    const opts = ssuOptionsFromUrl(params);
    const external = params.get('ssu_external') === '1';
    log(external ? 'waiting for the first SSU1 update from the page...' : `loading SSU1 update from URL... : ${url}`);
    const t0 = performance.now();
    let buffer: ArrayBuffer;
    if (external) {
        buffer = await firstExternalUpdate();   // ssu-external.ts: the embedding page sends it
    } else {
        const response = await fetch(url, { cache: 'no-store' });
        if (!response.ok) throw new Error(`Failed to fetch ${url}: ${response.status} ${response.statusText}`);
        buffer = await response.arrayBuffer();
    }
    const t1 = performance.now();

    const update = parseSsu(buffer);
    const h = update.header;
    const isStatic = h.kind === 'static';
    const shDegree = isStatic ? h.sh_degree! : 0;
    const t2 = performance.now();
    const ev = isStatic ? staticCapacityRows(update) : evaluateAt(update, opts.t, opts);
    const t3 = performance.now();

    const kind = isStatic ? ` static scene (capacity ${h.capacity}, SH degree ${shDegree})` : '';
    log(`📦 SSU1 ${h.format}${kind}, user ${h.user}, keyframe ${h.keyframe}, ${h.count} Gaussians, ${(buffer.byteLength / 1e6).toFixed(2)} MB`);
    log(`⏱️ fetch ${(t1 - t0).toFixed(1)} ms, parse ${(t2 - t1).toFixed(1)} ms, evaluate${isStatic ? '' : ` at t=${opts.t}`} ${(t3 - t2).toFixed(1)} ms`);
    if (!isStatic) log(`🙈 ${ev.hidden} Gaussians outside StreamSplat's depth range, not drawn; showing ${opts.only}`);

    const gaussian_3d_buffer = device.createBuffer({
        label: 'ssu 3d gaussians data buffer',
        size: PadTo4Bytes(ev.gaussian.byteLength),
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.STORAGE,
    });
    device.queue.writeBuffer(gaussian_3d_buffer, 0, ev.gaussian);
    const sh_buffer = device.createBuffer({
        label: 'ssu spherical harmonics data buffer',
        size: PadTo4Bytes(ev.sh.byteLength),
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.STORAGE,
    });
    device.queue.writeBuffer(sh_buffer, 0, ev.sh);

    const pc: PLYObject = {
        sh_degree: shDegree,
        num_points: ev.numPoints,
        ply_precision: 'f32',   // f16 would round StreamSplat's small covariances (about 1e-5) badly
        gaussian_3d_buffer,
        sh_buffer,
        gaussian_cpu: ev.gaussian,
        sh_cpu: ev.sh,
        gs_stride: GS_STRIDE,
        sh_stride: shStride(shDegree),
    };
    return { pc, header: h };
}
