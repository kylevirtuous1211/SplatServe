// G33: evaluating StreamSplat's Gaussians on the GPU (ssu-eval.wgsl) instead of in JavaScript (evaluateAt).
//
// On each update the CPU only reads the JSON header and copies the payload, unchanged, into a GPU buffer
// (q8: about 2 MB, against 3.8 MB of evaluated floats on the CPU path). A compute pass then writes the
// Gaussians at time t straight into the buffers the renderer draws from, so its shaders are unchanged.
// selfCheck() evaluates one update both ways and compares them (the G33 bug check).
import evalWGSL from './ssu-eval.wgsl';
import type { PLYObject } from '../ply-loader';
import { parseSsu, evaluateAt, ASPECT, DIST, DEPTH_SQUASH, SH_C0, GS_STRIDE, SH_STRIDE, type EvaluateOptions, type SsuHeader } from './ssu';

const WORKGROUP = 256;
const PARAMS_BYTES = 80;
const CHANNEL_BASE: Record<string, number> = { xyz: 0, rot: 6, scale: 14, opacity: 16, rgb: 19 };
const CHANNELS = 22;
const FORMAT_CODE: Record<string, number> = { fp32: 0, fp16: 1, q8: 2 };
const ONLY_CODE: Record<string, number> = { all: 0, older: 1, newer: 2 };

export interface CheckResult { maxErr: number; component: number; count: number; }

export class GpuEvaluator {
    private readonly pipeline: GPUComputePipeline;
    private readonly params: GPUBuffer;
    private readonly quant: GPUBuffer;
    private payload: GPUBuffer | null = null;
    private bindGroup: GPUBindGroup | null = null;
    private readonly paramData = new ArrayBuffer(PARAMS_BYTES);
    private readonly u32 = new Uint32Array(this.paramData);
    private readonly f32 = new Float32Array(this.paramData);
    private header: SsuHeader | null = null;

    constructor(private readonly device: GPUDevice, private readonly pc: PLYObject, private readonly opts: EvaluateOptions) {
        const module = device.createShaderModule({ label: 'ssu eval', code: evalWGSL });
        this.pipeline = device.createComputePipeline({ label: 'ssu eval', layout: 'auto', compute: { module, entryPoint: 'main' } });
        this.params = device.createBuffer({ label: 'ssu eval params', size: PARAMS_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        this.quant = device.createBuffer({ label: 'ssu eval quant', size: CHANNELS * 2 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    }

    // Read the header and copy the raw payload to the GPU. CPU work: JSON.parse of about 1 KB and one copy.
    upload(buffer: ArrayBuffer): SsuHeader {
        const view = new DataView(buffer);
        const length = view.getUint32(4, true);
        const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 8, length))) as SsuHeader;
        if (header.count !== this.pc.num_points) throw new Error(`update has ${header.count} Gaussians, the buffers hold ${this.pc.num_points}`);
        const base = 8 + length;
        const bytes = buffer.byteLength - base;
        const padded = (bytes + 3) & ~3;   // writeBuffer copies whole 4-byte words

        if (!this.payload || this.payload.size < padded) {
            this.payload?.destroy();
            this.payload = this.device.createBuffer({ label: 'ssu raw payload', size: padded, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
            this.bindGroup = this.makeBindGroup(this.pc.gaussian_3d_buffer, this.pc.sh_buffer);
        }
        if (bytes === padded) {
            this.device.queue.writeBuffer(this.payload, 0, buffer, base, bytes);
        } else {
            const tmp = new Uint8Array(padded);
            tmp.set(new Uint8Array(buffer, base, bytes));
            this.device.queue.writeBuffer(this.payload, 0, tmp);
        }

        const quant = new Float32Array(CHANNELS * 2);
        for (const f of header.fields) {
            if (!f.min || !f.step) continue;
            const c0 = CHANNEL_BASE[f.name];
            f.min.forEach((m, c) => { quant[c0 + c] = m; quant[CHANNELS + c0 + c] = f.step![c]; });
        }
        this.device.queue.writeBuffer(this.quant, 0, quant);
        this.header = header;
        return header;
    }

    private makeBindGroup(gaussians: GPUBuffer, sh: GPUBuffer): GPUBindGroup {
        return this.device.createBindGroup({
            label: 'ssu eval',
            layout: this.pipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.params } },
                { binding: 1, resource: { buffer: this.quant } },
                { binding: 2, resource: { buffer: this.payload! } },
                { binding: 3, resource: { buffer: gaussians } },
                { binding: 4, resource: { buffer: sh } },
            ],
        });
    }

    private writeParams(t: number) {
        const h = this.header!;
        const off = (name: string) => h.fields.find((f) => f.name === name)!.offset;
        const { u32, f32 } = this;
        u32[0] = h.count; u32[1] = h.count / 2; u32[2] = FORMAT_CODE[h.format]; u32[3] = ONLY_CODE[this.opts.only ?? 'all'];
        f32[4] = h.anchors[0]; f32[5] = h.anchors[1]; f32[6] = t; f32[7] = this.opts.depthSquash ?? DEPTH_SQUASH;
        f32[8] = ASPECT; f32[9] = this.opts.zBase ?? DIST; f32[10] = SH_C0; f32[11] = 0;
        u32[12] = off('xyz'); u32[13] = off('rot'); u32[14] = off('scale'); u32[15] = off('opacity'); u32[16] = off('rgb');
        this.device.queue.writeBuffer(this.params, 0, this.paramData);
    }

    // Record the evaluation at time t into `encoder` (one dispatch; the caller submits).
    encode(encoder: GPUCommandEncoder, t: number, timestampWrites?: GPUComputePassTimestampWrites, bindGroup?: GPUBindGroup) {
        if (!this.header) return;
        this.writeParams(t);
        const pass = encoder.beginComputePass({ label: 'ssu eval', timestampWrites });
        pass.setPipeline(this.pipeline);
        pass.setBindGroup(0, bindGroup ?? this.bindGroup!);
        pass.dispatchWorkgroups(Math.ceil(this.header.count / WORKGROUP));
        pass.end();
    }

    // Evaluate now, in a submit of its own (the update's first picture, before the next frame).
    evaluateNow(t: number) {
        const encoder = this.device.createCommandEncoder({ label: 'ssu eval now' });
        this.encode(encoder, t);
        this.device.queue.submit([encoder.finish()]);
    }

    // The G33 bug check: evaluate `buffer` at time t on the GPU into scratch buffers and compare with
    // evaluateAt. The error of each output component is normalised by that component's largest magnitude.
    async selfCheck(buffer: ArrayBuffer, t: number): Promise<CheckResult> {
        const n = this.pc.num_points;
        const gBytes = n * GS_STRIDE * 4, sBytes = n * SH_STRIDE * 4;
        const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC;
        const g = this.device.createBuffer({ size: gBytes, usage }), s = this.device.createBuffer({ size: sBytes, usage });
        const rg = this.device.createBuffer({ size: gBytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
        const rs = this.device.createBuffer({ size: sBytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
        this.upload(buffer);
        const encoder = this.device.createCommandEncoder({ label: 'ssu eval check' });
        this.encode(encoder, t, undefined, this.makeBindGroup(g, s));
        encoder.copyBufferToBuffer(g, 0, rg, 0, gBytes);
        encoder.copyBufferToBuffer(s, 0, rs, 0, sBytes);
        this.device.queue.submit([encoder.finish()]);
        await Promise.all([rg.mapAsync(GPUMapMode.READ), rs.mapAsync(GPUMapMode.READ)]);
        const gpuG = new Float32Array(rg.getMappedRange().slice(0)), gpuS = new Float32Array(rs.getMappedRange().slice(0));
        rg.unmap(); rs.unmap();
        [g, s, rg, rs].forEach((b) => b.destroy());

        const cpu = evaluateAt(parseSsu(buffer.slice(0)), t, this.opts);
        let maxErr = 0, component = -1;
        const compare = (a: Float32Array, b: Float32Array, stride: number, first: number) => {
            for (let c = 0; c < stride; c++) {
                let scale = 0, err = 0;
                for (let i = 0; i < n; i++) scale = Math.max(scale, Math.abs(b[i * stride + c]));
                for (let i = 0; i < n; i++) err = Math.max(err, Math.abs(a[i * stride + c] - b[i * stride + c]));
                const rel = scale > 0 ? err / scale : err;
                if (rel > maxErr) { maxErr = rel; component = first + c; }
            }
        };
        compare(gpuG, cpu.gaussian, GS_STRIDE, 0);
        compare(gpuS, cpu.sh, SH_STRIDE, GS_STRIDE);
        return { maxErr, component, count: n };
    }
}
