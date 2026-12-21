#!/usr/bin/env node
// Fake StreamSplat updates in SSU1 (docs/update-format.md), for developing the viewer without a GPU server.
//
//   node ssu/fake-ssu.mjs [--out public/ssu/fake] [--users 1] [--updates 60] [--format fp32|q8]
//
// Writes <out>/user<r>/<keyframe:04d>.ssu, the same layout as bench/stream_client.py --record.
// No dependencies; this encoder is written independently of src/ssu/ssu.ts so the two check each other.
//
// The scene, in StreamSplat's conventions (x right, z up, y = normalised inverse depth in 0..1):
//   * each keyframe is a 256 x 144 grid of pixel-aligned Gaussians (36,864), two keyframes per update
//     (73,728): the first half is the older keyframe (anchor 0), the second half the newer one (anchor 1);
//   * background: red grows to the right, green grows upwards, blue 0.2, at inverse depth 0.3;
//   * a white 16 x 16 block in the top-left corner: if it shows anywhere else, an axis is flipped;
//   * a blue square, closer (inverse depth 0.8), that moves right by 0.05 per keyframe and wraps;
//     its Gaussians carry that velocity, so at t = 1 the older keyframe's square sits on the newer one;
//   * an 8 x 8 cyan block in the bottom-right corner with inverse depth 1.5, outside 0..1:
//     StreamSplat never draws such points, so the corner must stay empty (black); cyan if the check is broken;
//   * opacity (o0, o1, o2) = (0.95, 10, 0.5): fully visible at its own keyframe, about 0.6% one keyframe away.
// User r's square starts r * 0.4 further right and its background blue is 0.2 + 0.15 r, so users differ.
import fs from 'node:fs';
import path from 'node:path';

const args = Object.fromEntries(process.argv.slice(2).reduce((acc, a, i, all) => {
    if (a.startsWith('--')) acc.push([a.slice(2), all[i + 1]]);
    return acc;
}, []));
const OUT = args.out ?? 'public/ssu/fake';
const USERS = parseInt(args.users ?? '1');
const UPDATES = parseInt(args.updates ?? '60');
const FORMAT = args.format ?? 'fp32';
if (!['fp32', 'q8'].includes(FORMAT)) throw new Error(`--format must be fp32 or q8 (fp16 needs Float16Array, not in Node 18)`);

const GW = 256, GH = 144, PER_KF = GW * GH, N = 2 * PER_KF;
const SPEED = 0.05;                   // square's motion per keyframe, in x units
const SQUARE = 0.3;                   // square's side, in x units (z units scaled to look square on screen)
const INV_BG = 0.3, INV_SQUARE = 0.8, INV_HIDDEN = 1.5;
const OPACITY = [0.95, 10, 0.5];
const SCALE = [0.005, 0.009];         // x, z: about 1.3 px on the 512 x 288 image, grid spacing 2 px

function squareCenterX(user, kf) {
    const travel = 1.6;               // the centre sweeps -0.8 .. 0.8, then wraps
    return -0.8 + ((user * 0.4 + kf * SPEED) % travel + travel) % travel;
}

// One keyframe's Gaussians: fill rows [base, base + PER_KF) of the arrays.
function fillKeyframe(arr, base, user, kf) {
    const cx = squareCenterX(user, kf);
    const halfX = SQUARE / 2, halfZ = (SQUARE / 2) * (512 / 288);   // square on screen
    for (let j = 0; j < GH; j++) {
        for (let i = 0; i < GW; i++) {
            const n = base + j * GW + i;
            const x = -1 + (i + 0.5) * 2 / GW;
            const z = 1 - (j + 0.5) * 2 / GH;          // j = 0 is the top row
            let inv = INV_BG, vx = 0;
            let rgb = [(x + 1) / 2, (z + 1) / 2, 0.2 + 0.15 * user];
            if (i < 16 && j < 16) rgb = [1, 1, 1];
            if (Math.abs(x - cx) <= halfX && Math.abs(z) <= halfZ) {
                inv = INV_SQUARE; vx = SPEED; rgb = [0.15, 0.35, 1.0];
            }
            if (i >= GW - 8 && j >= GH - 8) { inv = INV_HIDDEN; rgb = [0, 1, 1]; }   // cyan: stands out on the red corner
            arr.xyz.set([x, inv, z, vx, 0, 0], n * 6);
            arr.rot.set([1, 0, 0, 0, 0, 0, 0, 0], n * 8);
            arr.scale.set(SCALE, n * 2);
            arr.opacity.set(OPACITY, n * 3);
            arr.rgb.set(rgb, n * 3);
        }
    }
}

const FIELDS = [
    ['xyz', [N, 2, 3]], ['rot', [N, 2, 4]], ['scale', [N, 2]], ['opacity', [N, 3]], ['rgb', [N, 3]],
];

function encode(arr, meta) {
    const parts = [], fields = [];
    let offset = 0;
    for (const [name, shape] of FIELDS) {
        const values = arr[name];
        const entry = { name, shape };
        let raw;
        if (FORMAT === 'fp32') {
            entry.dtype = 'float32';
            raw = new Uint8Array(values.buffer.slice(0));
        } else {
            const channels = values.length / N, bits = name === 'xyz' ? 16 : 8, levels = (1 << bits) - 1;
            const min = new Array(channels).fill(Infinity), max = new Array(channels).fill(-Infinity);
            for (let k = 0; k < values.length; k++) {
                const c = k % channels;
                if (values[k] < min[c]) min[c] = values[k];
                if (values[k] > max[c]) max[c] = values[k];
            }
            const step = min.map((m, c) => (max[c] > m ? (max[c] - m) / levels : 1));
            const q = bits === 16 ? new Uint16Array(values.length) : new Uint8Array(values.length);
            for (let k = 0; k < values.length; k++) {
                const c = k % channels;
                q[k] = Math.min(levels, Math.max(0, Math.round((values[k] - min[c]) / step[c])));
            }
            raw = new Uint8Array(q.buffer);
            Object.assign(entry, { dtype: `uint${bits}`, min, step });
        }
        Object.assign(entry, { offset, bytes: raw.length });
        offset += raw.length;
        parts.push(raw);
        fields.push(entry);
    }
    let header = JSON.stringify({ format: FORMAT, count: N, anchors: [0.0, 1.0], fields, ...meta });
    header += ' '.repeat((8 - ((8 + header.length) % 8)) % 8);   // payload starts at a multiple of 8
    const headerBytes = Buffer.from(header, 'utf8');
    const lengthBytes = Buffer.alloc(4);
    lengthBytes.writeUInt32LE(headerBytes.length);
    return Buffer.concat([Buffer.from('SSU1'), lengthBytes, headerBytes, ...parts.map((p) => Buffer.from(p))]);
}

const t0 = Math.floor(Date.now() / 1000);
let total = 0;
for (let user = 0; user < USERS; user++) {
    const dir = path.join(OUT, `user${user}`);
    fs.mkdirSync(dir, { recursive: true });
    for (let kf = 1; kf <= UPDATES; kf++) {
        const arr = {
            xyz: new Float32Array(N * 6), rot: new Float32Array(N * 8), scale: new Float32Array(N * 2),
            opacity: new Float32Array(N * 3), rgb: new Float32Array(N * 3),
        };
        fillKeyframe(arr, 0, user, kf - 1);        // older keyframe, anchor 0
        fillKeyframe(arr, PER_KF, user, kf);       // newer keyframe, anchor 1
        const release = t0 + kf + user / USERS;    // evenly staggered, as in the server's workload
        const msg = encode(arr, { user, keyframe: kf, release, server_end: release + 0.07, fake: true });
        fs.writeFileSync(path.join(dir, `${String(kf).padStart(4, '0')}.ssu`), msg);
        total += msg.length;
    }
}
console.log(`wrote ${USERS} user(s) x ${UPDATES} update(s) in ${FORMAT} to ${OUT}: ${(total / 1e6).toFixed(1)} MB, ` +
    `${(total / USERS / UPDATES).toFixed(0)} bytes each`);
