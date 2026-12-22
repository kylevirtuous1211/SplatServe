// Checks src/ssu/ssu.ts against fake updates written by ssu/fake-ssu.mjs. No GPU needed.
//
//   npx esbuild ssu/check-ssu.ts --bundle --platform=node --format=esm --outfile=<tmp>/check.mjs
//   node <tmp>/check.mjs <dir with user0/0001.ssu in fp32> <same in q8>
//
// Exits 1 on the first failed check.
import fs from 'node:fs';
import path from 'node:path';
import { parseSsu, evaluateAt, ASPECT, DIST, DEPTH_SQUASH, GS_STRIDE } from '../src/ssu/ssu.ts';

const [fp32Dir, q8Dir] = process.argv.slice(2);
let failures = 0;
function check(name: string, ok: boolean, detail = '') {
    console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}${detail ? `  (${detail})` : ''}`);
    if (!ok) failures++;
}
const close = (a: number, b: number, tol: number) => Math.abs(a - b) <= tol;
const load = (dir: string, file = '0001.ssu') => {
    const b = fs.readFileSync(path.join(dir, 'user0', file));
    return parseSsu(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
};

const u = load(fp32Dir);
const q = load(q8Dir);
const N = u.header.count, half = N / 2;
check('header: 73,728 Gaussians, anchors [0, 1]', N === 73728 && u.header.anchors[0] === 0 && u.header.anchors[1] === 1);

// q8 against fp32: xyz is 16-bit over each channel's own range, the rest 8-bit.
let maxXyz = 0, maxRgb = 0;
for (let i = 0; i < u.fields.xyz.length; i++) maxXyz = Math.max(maxXyz, Math.abs(u.fields.xyz[i] - q.fields.xyz[i]));
for (let i = 0; i < u.fields.rgb.length; i++) maxRgb = Math.max(maxRgb, Math.abs(u.fields.rgb[i] - q.fields.rgb[i]));
check('q8 decodes to fp32 within its step', maxXyz < 2e-5 && maxRgb < 0.5 / 255 + 1e-6,
    `max |xyz| error ${maxXyz.toExponential(1)}, max |rgb| error ${maxRgb.toExponential(1)}`);

const e1 = evaluateAt(u, 1);
const g = (i: number, k: number) => e1.gaussian[i * GS_STRIDE + k];

// Newer keyframe's top-left Gaussian (white block).
const tl = half;
const x0 = u.fields.xyz[tl * 6], z0 = u.fields.xyz[tl * 6 + 2];
const d0 = 1 / (0.3 * 9.8 + 0.2 + 1e-6);
check('position: X = ASPECT x, Y = -z, Z = DIST + squash d',
    close(g(tl, 0), ASPECT * x0, 1e-6) && close(g(tl, 1), -z0, 1e-6) && close(g(tl, 2), DIST + DEPTH_SQUASH * d0, 1e-6),
    `(${g(tl, 0).toFixed(4)}, ${g(tl, 1).toFixed(4)}, ${g(tl, 2).toFixed(4)})`);
check('opacity at its own keyframe = o0', close(g(tl, 3), 0.95, 1e-6), g(tl, 3).toFixed(4));
check('older keyframe at t = 1 almost invisible', g(0, 3) < 0.01, g(0, 3).toFixed(4));
check('white SH DC term', close(e1.sh[tl * 3], 0.5 / 0.28209479177387814, 1e-4), e1.sh[tl * 3].toFixed(4));

// Identity rotation: Sigma' = diag(ASPECT^2 sx^2, sz^2, squash^2 sy^2), no off-diagonal terms.
const sx = 0.005, sz = 0.009, sy = 0.007;
const cov = [4, 5, 6, 7, 8, 9].map((k) => g(tl, k));
check('covariance for an unrotated Gaussian',
    close(cov[0], ASPECT ** 2 * sx ** 2, 1e-9) && close(cov[3], sz ** 2, 1e-9) && close(cov[5], (DEPTH_SQUASH * sy) ** 2, 1e-12)
    && cov[1] === 0 && cov[2] === 0 && cov[4] === 0, cov.map((c) => c.toExponential(2)).join(', '));

// Points with inverse depth outside 0..1 (the 8 x 8 red block in each keyframe) are hidden.
check('128 points outside 0..1 hidden', e1.hidden === 128 && g(N - 1, 3) === 0, `hidden ${e1.hidden}`);

// The older keyframe's square, moved by its velocity to t = 1, lands on the newer keyframe's square.
let olderSq = 0, newerSq = 0, olderX = 0, newerX = 0;
for (let i = 0; i < N; i++) {
    // Inverse depth 0.8 marks the square; float32(0.8) != 0.8, so compare loosely.
    if (Math.abs(u.fields.xyz[i * 6 + 1] - 0.8) < 1e-6) {
        if (i < half) { olderSq++; olderX += g(i, 0); } else { newerSq++; newerX += g(i, 0); }
    }
}
check('square: older keyframe moved to t = 1 sits on the newer one', olderSq > 0 && newerSq > 0
    && close(olderX / olderSq, newerX / newerSq, ASPECT * 2 / 256),
    `mean X ${(olderX / olderSq).toFixed(4)} vs ${(newerX / newerSq).toFixed(4)}`);

// Screen position: WebSplatter on a 16:9 canvas against StreamSplat's 512 x 288 orthographic image.
const W = 1920, H = 1080, f = 0.5 * H / Math.tan((45 / 180) * Math.PI / 2);
let worst = 0;
for (const i of [half, half + 255, N - 256 * 9, half + 128 + 72 * 256]) {
    const xs = u.fields.xyz[i * 6], zs = u.fields.xyz[i * 6 + 2];
    const uSS = (xs + 1) / 2, vSS = (1 - zs) / 2;                         // StreamSplat, 0..1 across the image
    const uWS = (W / 2 + f * g(i, 0) / g(i, 2)) / W, vWS = (H / 2 + f * g(i, 1) / g(i, 2)) / H;
    worst = Math.max(worst, Math.abs(uSS - uWS), Math.abs(vSS - vWS));
}
check('screen position matches StreamSplat within 2% of the image', worst < 0.02, `worst ${(worst * 100).toFixed(2)}%`);

console.log(failures ? `${failures} check(s) failed` : 'all checks passed');
process.exit(failures ? 1 : 0);
