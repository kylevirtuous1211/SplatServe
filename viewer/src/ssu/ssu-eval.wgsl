// G33: StreamSplat's Gaussians at time t, evaluated on the GPU from the raw SSU1 payload.
// One thread per Gaussian. The same formulas as evaluateAt in ssu.ts (which follows StreamSplat's
// render() line for line); the output is the layout WebSplatter's renderer already reads:
// 10 f32 per Gaussian (x, y, z, opacity, cov xx xy xz yy yz zz) and 3 f32 of SH DC colour.

struct Params {
    n: u32,
    half_n: u32,
    format: u32,        // 0 fp32, 1 fp16, 2 q8 (xyz uint16, the rest uint8)
    only: u32,          // 0 all, 1 older half only, 2 newer half only
    anchor_old: f32,
    anchor_new: f32,
    t: f32,
    squash: f32,
    aspect: f32,
    dist: f32,
    sh_c0: f32,
    _pad0: f32,
    off_xyz: u32,       // byte offsets of the fields from the payload start
    off_rot: u32,
    off_scale: u32,
    off_opacity: u32,
    off_rgb: u32,
    _pad1: u32,
    _pad2: u32,
    _pad3: u32,
};

// q8 dequantisation, value = qmin[c] + q * qstep[c], channels in field order:
// xyz 0-5, rot 6-13, scale 14-15, opacity 16-18, rgb 19-21.
const CH_XYZ: u32 = 0u;
const CH_ROT: u32 = 6u;
const CH_SCALE: u32 = 14u;
const CH_OPACITY: u32 = 16u;
const CH_RGB: u32 = 19u;

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> quant: array<f32>;          // 22 mins then 22 steps
@group(0) @binding(2) var<storage, read> payload: array<u32>;
@group(0) @binding(3) var<storage, read_write> gaussians: array<f32>;
@group(0) @binding(4) var<storage, read_write> sh: array<f32>;

// Element k (flattened C order) of a field starting at byte offset `off`; `ch` is its q8 channel.
fn read_f(off: u32, k: u32, ch: u32, wide: bool) -> f32 {
    if (P.format == 0u) {
        return bitcast<f32>(payload[off / 4u + k]);
    }
    if (P.format == 1u) {
        let b = off + 2u * k;
        let pair = unpack2x16float(payload[b / 4u]);
        return select(pair.x, pair.y, (b % 4u) != 0u);
    }
    var q: u32;
    if (wide) {                      // uint16, little endian
        let b = off + 2u * k;
        q = (payload[b / 4u] >> (8u * (b % 4u))) & 0xffffu;
    } else {                         // uint8
        let b = off + k;
        q = (payload[b / 4u] >> (8u * (b % 4u))) & 0xffu;
    }
    return quant[ch] + f32(q) * quant[22u + ch];
}

fn sigmoid(v: f32) -> f32 { return 1.0 / (1.0 + exp(-v)); }

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= P.n) { return; }
    let anchor = select(P.anchor_new, P.anchor_old, i < P.half_n);
    let dt = P.t - anchor;

    // Position: static + dt * velocity; xyz[i] = [[x, y, z], [vx, vy, vz]].
    let x = read_f(P.off_xyz, i * 6u + 0u, CH_XYZ + 0u, true) + dt * read_f(P.off_xyz, i * 6u + 3u, CH_XYZ + 3u, true);
    let y_inv = read_f(P.off_xyz, i * 6u + 1u, CH_XYZ + 1u, true) + dt * read_f(P.off_xyz, i * 6u + 4u, CH_XYZ + 4u, true);
    let z = read_f(P.off_xyz, i * 6u + 2u, CH_XYZ + 2u, true) + dt * read_f(P.off_xyz, i * 6u + 5u, CH_XYZ + 5u, true);
    let valid = y_inv >= 0.0 && y_inv <= 1.0;
    let d = 1.0 / (y_inv * 9.8 + 0.2 + 1e-6);

    // Opacity: o0 * sigmoid(-o1 * (|dt| - o2)) / sigmoid(o1 * o2).
    let o0 = read_f(P.off_opacity, i * 3u + 0u, CH_OPACITY + 0u, false);
    let o1 = read_f(P.off_opacity, i * 3u + 1u, CH_OPACITY + 1u, false);
    let o2 = read_f(P.off_opacity, i * 3u + 2u, CH_OPACITY + 2u, false);
    var alpha = o0 * sigmoid(-o1 * (abs(dt) - o2)) / sigmoid(o1 * o2);
    let skip = (P.only == 1u && i >= P.half_n) || (P.only == 2u && i < P.half_n);
    if (!valid || skip) { alpha = 0.0; }

    let g = i * 10u;
    gaussians[g + 0u] = P.aspect * x;
    gaussians[g + 1u] = -z;
    gaussians[g + 2u] = P.dist + P.squash * select(0.0, d, valid);
    gaussians[g + 3u] = alpha;

    // Rotation: static + dt * dynamic, (w, x, y, z), not normalised (as StreamSplat's computeCov3D).
    let qw = read_f(P.off_rot, i * 8u + 0u, CH_ROT + 0u, false) + dt * read_f(P.off_rot, i * 8u + 4u, CH_ROT + 4u, false);
    let qx = read_f(P.off_rot, i * 8u + 1u, CH_ROT + 1u, false) + dt * read_f(P.off_rot, i * 8u + 5u, CH_ROT + 5u, false);
    let qy = read_f(P.off_rot, i * 8u + 2u, CH_ROT + 2u, false) + dt * read_f(P.off_rot, i * 8u + 6u, CH_ROT + 6u, false);
    let qz = read_f(P.off_rot, i * 8u + 3u, CH_ROT + 3u, false) + dt * read_f(P.off_rot, i * 8u + 7u, CH_ROT + 7u, false);
    let r00 = 1.0 - 2.0 * (qy * qy + qz * qz); let r01 = 2.0 * (qx * qy - qw * qz); let r02 = 2.0 * (qx * qz + qw * qy);
    let r10 = 2.0 * (qx * qy + qw * qz); let r11 = 1.0 - 2.0 * (qx * qx + qz * qz); let r12 = 2.0 * (qy * qz - qw * qx);
    let r20 = 2.0 * (qx * qz - qw * qy); let r21 = 2.0 * (qy * qz + qw * qx); let r22 = 1.0 - 2.0 * (qx * qx + qy * qy);

    // Scales: two stored (x and z), y is their mean.
    let sx = read_f(P.off_scale, i * 2u + 0u, CH_SCALE + 0u, false);
    let sz = read_f(P.off_scale, i * 2u + 1u, CH_SCALE + 1u, false);
    let sy = 0.5 * (sx + sz);
    let s0 = sx * sx; let s1 = sy * sy; let s2 = sz * sz;

    // Sigma = R diag(s^2) R^T in StreamSplat's world (x, d, z).
    let c00 = r00 * r00 * s0 + r01 * r01 * s1 + r02 * r02 * s2;
    let c01 = r00 * r10 * s0 + r01 * r11 * s1 + r02 * r12 * s2;
    let c02 = r00 * r20 * s0 + r01 * r21 * s1 + r02 * r22 * s2;
    let c11 = r10 * r10 * s0 + r11 * r11 * s1 + r12 * r12 * s2;
    let c12 = r10 * r20 * s0 + r11 * r21 * s1 + r12 * r22 * s2;
    let c22 = r20 * r20 * s0 + r21 * r21 * s1 + r22 * r22 * s2;

    // Sigma' = A Sigma A^T, A rows [aspect, 0, 0], [0, 0, -1], [0, squash, 0].
    let a = P.aspect; let e = P.squash;
    gaussians[g + 4u] = a * a * c00;
    gaussians[g + 5u] = -a * c02;
    gaussians[g + 6u] = a * e * c01;
    gaussians[g + 7u] = c22;
    gaussians[g + 8u] = -e * c12;
    gaussians[g + 9u] = e * e * c11;

    // Colour as the SH degree-0 term.
    sh[i * 3u + 0u] = (read_f(P.off_rgb, i * 3u + 0u, CH_RGB + 0u, false) - 0.5) / P.sh_c0;
    sh[i * 3u + 1u] = (read_f(P.off_rgb, i * 3u + 1u, CH_RGB + 1u, false) - 0.5) / P.sh_c0;
    sh[i * 3u + 2u] = (read_f(P.off_rgb, i * 3u + 2u, CH_RGB + 2u, false) - 0.5) / P.sh_c0;
}
