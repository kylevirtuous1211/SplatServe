import './style.css'
import init from './splat-app.ts';
import { assert } from './utils/util';

const pageParams = new URLSearchParams(window.location.search);
document.body.classList.toggle('debug-mode', pageParams.get('debug') === '1');
document.body.classList.toggle('viewer-mode', pageParams.has('model_url'));

// Inside the user page, say why the viewer could not start, instead of leaving it on 載入中.
function fail(message: string) {
  (document.querySelector('#title') as HTMLElement).innerText = message;
  if (window.parent !== window) window.parent.postMessage({ type: 'ssu-error', message }, window.location.origin);
}

(async () => {
  if (navigator.gpu === undefined) {
    fail('WebGPU is not supported in this browser.');
    return;
  }
  const adapter = await navigator.gpu.requestAdapter({
    powerPreference: 'high-performance',
  });
  if (adapter === null) {
    fail('No adapter is available for WebGPU.');
    return;
  }
  const evalParam = new URLSearchParams(window.location.search).get('eval');
  const features_list: GPUFeatureName[] = [];
  // eval=2 (Raw mode): must NOT request timestamp-query to avoid GPU observation overhead
  // eval=3 (Breakdown mode) and all other modes: request timestamp-query
  // G33: gpu_timing=1 asks for GPU timestamps too, for the per-stage GPU time of the measured views
  const gpuTiming = new URLSearchParams(window.location.search).get('gpu_timing') === '1';
  if ((evalParam === '3' || gpuTiming) && adapter.features.has('timestamp-query')) {
    features_list.push('timestamp-query');
  }
  // if support f16
  if (adapter.features.has('shader-f16')) {
    features_list.push('shader-f16');
  }
  // console.log(adapter.limits.maxComputeWorkgroupStorageSize);
  const device = await adapter.requestDevice({
    requiredLimits: {
      maxComputeWorkgroupStorageSize: adapter.limits.maxComputeWorkgroupStorageSize,
      maxBufferSize: adapter.limits.maxBufferSize,
      maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
      maxStorageBuffersPerShaderStage: 10, // 16 storage buffers per shader stage
    },
    requiredFeatures: features_list
  });

  const canvas = document.querySelector<HTMLCanvasElement>('#webgpu-canvas');
  assert(canvas !== null);
  const context = canvas.getContext('webgpu') as GPUCanvasContext;

  await init(canvas, context, device, features_list);
})().catch((e: unknown) => fail(e instanceof Error ? `${e.name}: ${e.message}` : String(e)));
