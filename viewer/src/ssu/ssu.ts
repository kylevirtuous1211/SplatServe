// SSU1: one StreamSplat update for one user (docs/update-format.md in the project repo).
//
// This file has no WebGPU code, so the same functions run in the browser and in Node tests.
// It does three things:
//   parseSsu(buffer)       bytes -> header + float32 arrays, one per field
//   evaluateAt(update, t)  StreamSplat's fields at time t -> WebSplatter's per-Gaussian layout
//   evaluateStatic(...)    a static scene's fields (header "kind": "static") -> the same layout
//
// Every "how to read a number" rule lives in evaluateAt, evaluateStatic and the constants below, so
// a change in StreamSplat's or S2Tok's conventions is fixed here and nowhere else.

import { quat, vec3 } from 'wgpu-matrix';
import { build_cov } from '../utils/util';

export const SSU_MAGIC = 'SSU1';
export const SSU_FIELDS = ['xyz', 'rot', 'scale', 'opacity', 'rgb'] as const;
export const STATIC_FIELDS = ['xyz', 'rot', 'scale', 'opacity', 'sh'] as const;
export type SsuFieldName = typeof SSU_FIELDS[number] | typeof STATIC_FIELDS[number];

export interface SsuFieldHeader {
    name: SsuFieldName;
    shape: number[];
    dtype: 'float32' | 'float16' | 'uint16' | 'uint8';
    offset: number;        // bytes from the payload start
    bytes: number;
    min?: number[];        // q8 only, one per channel
    step?: number[];       // q8 only, one per channel
}

export interface SsuHeader {
    format: 'fp32' | 'fp16' | 'q8';
    count: number;
    anchors: [number, number];
    user: number;
    keyframe: number;
    release: number;       // Unix time (s) the keyframe was released
    server_end?: number;   // Unix time (s) the server finished the update
    fields: SsuFieldHeader[];
    // static scenes only; parseSsu checks that sh_degree and capacity are there
    kind?: 'static';
    sh_degree?: number;
    capacity?: number;     // the most Gaussians the stream can send
    center?: [number, number, number];
    radius?: number;
    [key: string]: unknown;
}

export interface SsuUpdate {
    header: SsuHeader;
    // Every field decoded to float32, flattened in C order: xyz [N*2*3], rot [N*2*4],
    // scale [N*2], opacity [N*3], rgb [N*3]; a static scene's xyz [N*3], rot [N*4], scale [N*3],
    // opacity [N], sh [N*K*3].
    fields: Record<SsuFieldName, Float32Array>;
    byteLength: number;
}

// ---------------------------------------------------------------------------------------------
// Parsing
// ---------------------------------------------------------------------------------------------

function halfToFloat(h: number): number {
    const sign = (h & 0x8000) ? -1 : 1;
    const exp = (h >> 10) & 0x1f;
    const frac = h & 0x3ff;
    if (exp === 0) return sign * Math.pow(2, -14) * (frac / 1024);
    if (exp === 31) return frac ? NaN : sign * Infinity;
    return sign * Math.pow(2, exp - 15) * (1 + frac / 1024);
}

export function parseHeader(buffer: ArrayBuffer): SsuHeader {
    const bytes = new Uint8Array(buffer);
    const magic = String.fromCharCode(bytes[0], bytes[1], bytes[2], bytes[3]);
    if (magic !== SSU_MAGIC) throw new Error(`not an SSU1 update (magic "${magic}")`);
    const headerLength = new DataView(buffer).getUint32(4, true);
    return JSON.parse(new TextDecoder().decode(bytes.subarray(8, 8 + headerLength))) as SsuHeader;
}

export function parseSsu(buffer: ArrayBuffer): SsuUpdate {
    const header = parseHeader(buffer);
    const base = 8 + new DataView(buffer).getUint32(4, true);
    if (base % 8 !== 0) throw new Error(`payload starts at byte ${base}, not a multiple of 8`);

    const fields = {} as Record<SsuFieldName, Float32Array>;
    for (const f of header.fields) {
        const count = f.shape.reduce((a, b) => a * b, 1);
        const start = base + f.offset;
        if (start + f.bytes > buffer.byteLength) throw new Error(`field ${f.name} runs past the end of the message`);

        let out: Float32Array;
        if (f.dtype === 'float32') {
            // Typed-array views need aligned offsets; the format guarantees offset % 4 == 0.
            out = new Float32Array(buffer, start, count);
        } else if (f.dtype === 'float16') {
            const raw = new Uint16Array(buffer, start, count);
            out = new Float32Array(count);
            for (let i = 0; i < count; i++) out[i] = halfToFloat(raw[i]);
        } else {
            // q8: value = min[c] + q * step[c], one channel per entry of the flattened trailing axes.
            const raw = f.dtype === 'uint16' ? new Uint16Array(buffer, start, count) : new Uint8Array(buffer, start, count);
            const channels = count / f.shape[0];
            if (!f.min || !f.step || f.min.length !== channels) throw new Error(`field ${f.name}: q8 needs ${channels} min/step values`);
            out = new Float32Array(count);
            for (let i = 0; i < count; i++) {
                const c = i % channels;
                out[i] = f.min[c] + raw[i] * f.step[c];
            }
        }
        fields[f.name] = out;
    }
    if (header.kind !== undefined && header.kind !== 'static') throw new Error(`unknown update kind "${header.kind}"`);
    for (const name of header.kind === 'static' ? STATIC_FIELDS : SSU_FIELDS) {
        if (!fields[name]) throw new Error(`field ${name} missing`);
    }
    if (header.kind === 'static' && !(Number.isInteger(header.sh_degree) && header.count <= header.capacity!)) {
        throw new Error(`static update needs sh_degree and count (${header.count}) <= capacity (${header.capacity})`);
    }
    return { header, fields, byteLength: buffer.byteLength };
}

// ---------------------------------------------------------------------------------------------
// StreamSplat conventions -> WebSplatter layout
// ---------------------------------------------------------------------------------------------
//
// StreamSplat (gaussian_renderer_dynamic/__init__.py, render) draws every update with one fixed
// orthographic camera. Its world has x to the right, z up, and y = normalised inverse depth in
// 0..1, which the renderer turns into a depth d = 1 / (y * 9.8 + 0.2). Points with y outside 0..1
// are moved behind the camera, so they are never drawn. The image is 512 x 288 and the projection
// maps x in -1..1 to the full width and z in -1..1 to the full height: 256 px per unit of x,
// 144 px per unit of z.
//
// WebSplatter has a perspective camera (45 degree vertical FOV) and looks along +z with y down.
// We keep its camera at the origin with no rotation and place the Gaussians so the picture matches
// StreamSplat's:
//   X = ASPECT * x            ASPECT = 512 / 288, so x and z keep StreamSplat's pixel ratio
//   Y = -z                    z up in StreamSplat, y down on WebSplatter's screen
//   Z = DIST + DEPTH_SQUASH * d
// DIST puts the plane where the 45 degree FOV shows z in -1..1 top to bottom. DEPTH_SQUASH presses
// the depths into a thin slab: an orthographic camera uses depth only for the drawing order, and a
// thin slab keeps that order while making the perspective camera's size change with depth small
// (2% across d = 0.1..5). The covariance gets the same linear map: Sigma' = A Sigma A^T.

export const STREAMSPLAT_IMAGE = { width: 512, height: 288 };
export const ASPECT = STREAMSPLAT_IMAGE.width / STREAMSPLAT_IMAGE.height;
export const DIST = 1 / Math.tan((45 / 180) * Math.PI / 2);   // 2.414: z = +-1 at the top and bottom edges
export const DEPTH_SQUASH = 0.01;

// The 3D view (ssu_view=3d, the default outside measurement mode). The flat slab above matches
// StreamSplat's picture but is a thin card once the camera turns. The 3D view keeps the real depths,
// scaled to DEPTH_3D units per unit of d (z spans 2 units top to bottom), and looks at them through
// a narrow 5 degree camera from far away, so it is nearly orthographic like StreamSplat's own camera:
// from the front the picture matches within 1-3% in size over the depths an update holds
// (d = 0.2-1.9 in G20's recordings). The camera turns around PIVOT_D, about their median depth.
//   Z = DIST_3D + DEPTH_3D * (d - PIVOT_D)
export const FOV_3D = 5 / 180 * Math.PI;
export const DIST_3D = 1 / Math.tan(FOV_3D / 2);   // 22.9: z = +-1 at the top and bottom edges
export const DEPTH_3D = 0.55;
export const PIVOT_D = 0.6;
export const SH_C0 = 0.28209479177387814;
export const GS_STRIDE = 10;   // WebSplatter: x, y, z, opacity, cov xx, xy, xz, yy, yz, zz
export const SH_STRIDE = 3;    // SH degree 0: the DC term per colour channel

function sigmoid(v: number): number {
    return 1 / (1 + Math.exp(-v));
}

export interface EvaluateOptions {
    depthSquash?: number;   // default DEPTH_SQUASH; 1 keeps the real depths (a 2.5D view)
    zBase?: number;         // Z of d = 0; default DIST (the flat slab)
    only?: 'all' | 'older' | 'newer';   // draw both keyframes' Gaussians, or one half
}

export interface Evaluated {
    numPoints: number;
    gaussian: Float32Array;  // numPoints * GS_STRIDE
    sh: Float32Array;        // numPoints * SH_STRIDE
    hidden: number;          // Gaussians StreamSplat would not draw (y outside 0..1)
}

// StreamSplat's Gaussians at time t (0 = older keyframe, 1 = newer keyframe), in WebSplatter's
// layout. The formulas follow StreamSplat's render() line for line; see docs/update-format.md.
// Pass `out` from an earlier call with the same count to reuse its arrays instead of allocating.
export function evaluateAt(update: SsuUpdate, t: number, opts: EvaluateOptions = {}, out?: Evaluated): Evaluated {
    const n = update.header.count;
    const half = n / 2;
    const [anchorOld, anchorNew] = update.header.anchors;
    const squash = opts.depthSquash ?? DEPTH_SQUASH;
    const zBase = opts.zBase ?? DIST;
    const only = opts.only ?? 'all';
    const { xyz, rot, scale, opacity, rgb } = update.fields;

    const reuse = out && out.numPoints === n;
    const gaussian = reuse ? out.gaussian : new Float32Array(n * GS_STRIDE);
    const sh = reuse ? out.sh : new Float32Array(n * SH_STRIDE);
    let hidden = 0;

    for (let i = 0; i < n; i++) {
        const g = i * GS_STRIDE;
        const anchor = i < half ? anchorOld : anchorNew;
        const dt = t - anchor;

        // Position: static + dt * velocity. xyz[i] = [[x, y, z], [vx, vy, vz]].
        const x = xyz[i * 6 + 0] + dt * xyz[i * 6 + 3];
        const yInv = xyz[i * 6 + 1] + dt * xyz[i * 6 + 4];
        const z = xyz[i * 6 + 2] + dt * xyz[i * 6 + 5];
        const valid = yInv >= 0 && yInv <= 1;
        const d = 1 / (yInv * 9.8 + 0.2 + 1e-6);

        // Opacity: o0 * sigmoid(-o1 * (|dt| - o2)) / sigmoid(o1 * o2).
        const o0 = opacity[i * 3 + 0], o1 = opacity[i * 3 + 1], o2 = opacity[i * 3 + 2];
        let alpha = o0 * sigmoid(-o1 * (Math.abs(dt) - o2)) / sigmoid(o1 * o2);
        const skipHalf = (only === 'older' && i >= half) || (only === 'newer' && i < half);
        if (!valid) hidden++;
        if (!valid || skipHalf) alpha = 0;

        gaussian[g + 0] = ASPECT * x;
        gaussian[g + 1] = -z;
        gaussian[g + 2] = zBase + squash * (valid ? d : 0);
        gaussian[g + 3] = alpha;

        // Rotation: static + dt * dynamic, (w, x, y, z), NOT normalised (StreamSplat's
        // computeCov3D builds R from the raw quaternion).
        const qw = rot[i * 8 + 0] + dt * rot[i * 8 + 4];
        const qx = rot[i * 8 + 1] + dt * rot[i * 8 + 5];
        const qy = rot[i * 8 + 2] + dt * rot[i * 8 + 6];
        const qz = rot[i * 8 + 3] + dt * rot[i * 8 + 7];
        const r00 = 1 - 2 * (qy * qy + qz * qz), r01 = 2 * (qx * qy - qw * qz), r02 = 2 * (qx * qz + qw * qy);
        const r10 = 2 * (qx * qy + qw * qz), r11 = 1 - 2 * (qx * qx + qz * qz), r12 = 2 * (qy * qz - qw * qx);
        const r20 = 2 * (qx * qz - qw * qy), r21 = 2 * (qy * qz + qw * qx), r22 = 1 - 2 * (qx * qx + qy * qy);

        // Scales: StreamSplat stores two, for x and z; y is their mean. Already activated.
        const sx = scale[i * 2 + 0], sz = scale[i * 2 + 1], sy = 0.5 * (sx + sz);
        const s0 = sx * sx, s1 = sy * sy, s2 = sz * sz;

        // Sigma = R diag(s^2) R^T in StreamSplat's world (x, d, z).
        const c00 = r00 * r00 * s0 + r01 * r01 * s1 + r02 * r02 * s2;
        const c01 = r00 * r10 * s0 + r01 * r11 * s1 + r02 * r12 * s2;
        const c02 = r00 * r20 * s0 + r01 * r21 * s1 + r02 * r22 * s2;
        const c11 = r10 * r10 * s0 + r11 * r11 * s1 + r12 * r12 * s2;
        const c12 = r10 * r20 * s0 + r11 * r21 * s1 + r12 * r22 * s2;
        const c22 = r20 * r20 * s0 + r21 * r21 * s1 + r22 * r22 * s2;

        // Sigma' = A Sigma A^T with A mapping (x, d, z) -> (ASPECT x, -z, squash d).
        // Rows of A: [ASPECT, 0, 0], [0, 0, -1], [0, squash, 0].
        const a = ASPECT, e = squash;
        gaussian[g + 4] = a * a * c00;   // XX
        gaussian[g + 5] = -a * c02;      // XY
        gaussian[g + 6] = a * e * c01;   // XZ
        gaussian[g + 7] = c22;           // YY
        gaussian[g + 8] = -e * c12;      // YZ
        gaussian[g + 9] = e * e * c11;   // ZZ

        // Colour: StreamSplat gives RGB in 0..1 with no view dependence; WebSplatter evaluates SH,
        // so store the degree-0 term that gives back the same colour.
        sh[i * 3 + 0] = (rgb[i * 3 + 0] - 0.5) / SH_C0;
        sh[i * 3 + 1] = (rgb[i * 3 + 1] - 0.5) / SH_C0;
        sh[i * 3 + 2] = (rgb[i * 3 + 2] - 0.5) / SH_C0;
    }
    return { numPoints: n, gaussian, sh, hidden };
}

// ---------------------------------------------------------------------------------------------
// Static scenes -> WebSplatter layout
// ---------------------------------------------------------------------------------------------
//
// A static update (S2Tok) is a whole scene in world space: the first keyframe's camera frame with
// OpenCV axes (x right, y down, z forward), which are WebSplatter's own, so positions are copied as
// they are. The rest follows the PLY loader (workers/ply-worker.ts): quaternion (w, x, y, z)
// normalised, log scales, covariance R S S^T R^T; opacity is already activated, and sh [N, K, 3] is
// WebSplatter's SH layout, colour = 0.5 + the SH evaluation.

export function shStride(shDegree: number): number {
    return 3 * (shDegree + 1) ** 2;
}

// Writes the update's Gaussians to the first `count` rows of `gaussian` and `sh` and leaves the
// rows after them as they are (ssu-loader.ts sizes the arrays for the stream's capacity).
export function evaluateStatic(update: SsuUpdate, gaussian: Float32Array | Float16Array, sh: Float32Array | Float16Array): void {
    const n = update.header.count;
    const { xyz, rot, scale, opacity, sh: coefs } = update.fields;
    if (coefs.length !== n * shStride(update.header.sh_degree!)) throw new Error(`field sh: ${coefs.length / n} values per Gaussian, SH degree ${update.header.sh_degree} has ${shStride(update.header.sh_degree!)}`);
    if (n * GS_STRIDE > gaussian.length || coefs.length > sh.length) throw new Error(`update has ${n} Gaussians, the buffers hold ${gaussian.length / GS_STRIDE}`);
    const q = quat.create();
    const s = vec3.create();
    for (let i = 0; i < n; i++) {
        const g = i * GS_STRIDE;
        gaussian[g + 0] = xyz[i * 3 + 0];
        gaussian[g + 1] = xyz[i * 3 + 1];
        gaussian[g + 2] = xyz[i * 3 + 2];
        gaussian[g + 3] = opacity[i];
        quat.set(rot[i * 4 + 1], rot[i * 4 + 2], rot[i * 4 + 3], rot[i * 4 + 0], q);
        quat.normalize(q, q);
        vec3.set(Math.exp(scale[i * 3 + 0]), Math.exp(scale[i * 3 + 1]), Math.exp(scale[i * 3 + 2]), s);
        gaussian.set(build_cov(q, s), g + 4);
    }
    sh.set(coefs);
}
