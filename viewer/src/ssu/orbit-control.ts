// Turntable camera for SSU1 updates: drag to turn around the scene, right-drag or Shift-drag to
// move, wheel to zoom, double-click (or R, 0) to go back to StreamSplat's own front view.
// WebSplatter's CameraControl flies the camera (it turns in place and the wheel moves it forward),
// so a single StreamSplat update, which only exists in front of the camera, slides out of view.
//
// The camera stays `distance` away from `pivot`, turned by yaw (around the vertical axis) and
// pitch (around the camera's horizontal axis). Zoom narrows the field of view instead of moving
// the camera, so the near-orthographic look of the 3D view (ssu.ts, FOV_3D) is kept.
// A static scene moves the home view once, with setHome; the views and reset are relative to it.
// Conventions (camera.ts): the camera looks along its local +z and its local +y points down the
// screen; camera.rotation is the world-to-camera rotation.
import { mat4, vec3, type Mat4, type Vec3 } from 'wgpu-matrix';
import type { Camera } from '../camera';

const TURN = 0.004;          // radians per CSS pixel of drag
const PITCH_MAX = 1.45;      // about 83 degrees
const ZOOM_MIN = 0.5;
const ZOOM_MAX = 10;

export const ORBIT_VIEWS = {
    front: { yaw: 0, pitch: 0 },
    side: { yaw: 0.9, pitch: -0.15 },
    top: { yaw: 0.25, pitch: -1.0 },
} as const;

export class OrbitControl {
    yaw = 0;
    pitch = 0;
    zoom = 1;
    readonly pivot: Vec3;
    private readonly home: Vec3;
    private homeYaw = 0;
    private homePitch = 0;
    private readonly toWorld: Mat4 = mat4.identity();
    private drag: { id: number; x: number; y: number; pan: boolean } | null = null;

    constructor(
        private readonly camera: Camera,
        private readonly canvas: HTMLCanvasElement,
        pivot: Vec3,
        public distance: number,
        private baseFov: number,
    ) {
        this.pivot = vec3.clone(pivot);
        this.home = vec3.clone(pivot);
        canvas.style.touchAction = 'none';
        canvas.addEventListener('pointerdown', this.down);
        canvas.addEventListener('pointermove', this.move);
        canvas.addEventListener('pointerup', this.up);
        canvas.addEventListener('pointercancel', this.up);
        canvas.addEventListener('wheel', this.wheel, { passive: false });
        canvas.addEventListener('dblclick', () => this.reset());
        canvas.addEventListener('contextmenu', (e) => e.preventDefault());
        window.addEventListener('keydown', this.key);
        this.apply();
    }

    get fovY(): number {
        return 2 * Math.atan(Math.tan(this.baseFov / 2) / this.zoom);
    }

    // Turn around `pivot`, starting with the camera at `from` facing it, with a new field of view.
    setHome(pivot: Vec3, from: Vec3, fov: number): void {
        const offset = vec3.sub(pivot, from);
        this.distance = vec3.length(offset);
        this.homeYaw = Math.atan2(offset[0], offset[2]);
        this.homePitch = Math.asin(-offset[1] / this.distance);
        this.baseFov = fov;
        vec3.copy(pivot, this.home);
        this.reset();
    }

    reset(): void {
        this.view('front');
        this.zoom = 1;
        vec3.copy(this.home, this.pivot);
        this.apply();
    }

    view(name: keyof typeof ORBIT_VIEWS): void {
        this.yaw = this.homeYaw + ORBIT_VIEWS[name].yaw;
        this.pitch = Math.max(-PITCH_MAX, Math.min(PITCH_MAX, this.homePitch + ORBIT_VIEWS[name].pitch));
        this.apply();
    }

    apply(): void {
        mat4.rotationY(this.yaw, this.toWorld);
        mat4.rotateX(this.toWorld, this.pitch, this.toWorld);
        const forward = vec3.transformMat4Upper3x3([0, 0, 1], this.toWorld);
        vec3.sub(this.pivot, vec3.mulScalar(forward, this.distance), this.camera.position);
        mat4.transpose(this.toWorld, this.camera.rotation);
        this.camera.set_fov_y(this.fovY);   // also writes the camera buffer
    }

    private readonly down = (e: PointerEvent) => {
        if (!e.isPrimary) return;
        this.canvas.setPointerCapture(e.pointerId);
        this.drag = { id: e.pointerId, x: e.clientX, y: e.clientY, pan: e.button !== 0 || e.shiftKey };
    };

    private readonly move = (e: PointerEvent) => {
        if (!this.drag || e.pointerId !== this.drag.id) return;   // a second finger does not move the view
        const dx = e.clientX - this.drag.x, dy = e.clientY - this.drag.y;
        this.drag.x = e.clientX;
        this.drag.y = e.clientY;
        if (this.drag.pan) {
            // Move the pivot so the scene follows the pointer at the pivot's depth.
            const perPixel = 2 * Math.tan(this.fovY / 2) * this.distance / Math.max(1, this.canvas.clientHeight);
            const right = vec3.transformMat4Upper3x3([1, 0, 0], this.toWorld);
            const down = vec3.transformMat4Upper3x3([0, 1, 0], this.toWorld);
            vec3.sub(this.pivot, vec3.mulScalar(right, dx * perPixel), this.pivot);
            vec3.sub(this.pivot, vec3.mulScalar(down, dy * perPixel), this.pivot);
        } else {
            // Dragging right turns the scene to the right; dragging down shows it from above.
            this.yaw += dx * TURN;
            this.pitch = Math.max(-PITCH_MAX, Math.min(PITCH_MAX, this.pitch - dy * TURN));
        }
        this.apply();
    };

    private readonly up = (e: PointerEvent) => {
        if (this.drag && e.pointerId !== this.drag.id) return;
        if (this.canvas.hasPointerCapture(e.pointerId)) this.canvas.releasePointerCapture(e.pointerId);
        this.drag = null;
    };

    private readonly wheel = (e: WheelEvent) => {
        e.preventDefault();
        const step = e.deltaMode === 1 ? e.deltaY * 16 : e.deltaY;   // lines to pixels
        this.zoom = Math.max(ZOOM_MIN, Math.min(ZOOM_MAX, this.zoom * Math.exp(-step * 0.0015)));
        this.apply();
    };

    private readonly key = (e: KeyboardEvent) => {
        if (e.ctrlKey || e.metaKey || e.altKey) return;
        const target = e.target as HTMLElement | null;
        if (target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA')) return;
        if (e.key === 'r' || e.key === 'R' || e.key === '0') this.reset();
        else if (e.key === '1') this.view('front');
        else if (e.key === '2') this.view('side');
        else if (e.key === '3') this.view('top');
    };
}

// A small bar of view buttons and a hint, bottom left of the viewer.
export function addOrbitBar(orbit: OrbitControl): HTMLElement {
    const bar = document.createElement('div');
    bar.className = 'orbit-bar';
    bar.innerHTML = `
        <button data-v="front" title="StreamSplat's original view (1 or double-click)">Front</button>
        <button data-v="side" title="Depth seen from the left (2)">Side</button>
        <button data-v="top" title="Depth seen from above (3)">Top</button>
        <span>Drag to rotate · right-drag or Shift-drag to pan · scroll to zoom · double-click to reset</span>`;
    const style = document.createElement('style');
    style.textContent = `
        .orbit-bar { position: fixed; left: 8px; bottom: 8px; display: flex; gap: 4px; align-items: center;
            font: 12px/1.2 system-ui, sans-serif; color: #fff; opacity: 0.35; transition: opacity 0.15s; z-index: 10;
            user-select: none; }
        .orbit-bar:hover, body:hover .orbit-bar { opacity: 0.9; }
        .orbit-bar button { font: inherit; color: #fff; background: rgba(0,0,0,0.55); border: 1px solid rgba(255,255,255,0.35);
            border-radius: 4px; padding: 3px 8px; cursor: pointer; }
        .orbit-bar button:hover { background: rgba(0,0,0,0.8); }
        .orbit-bar span { padding: 3px 6px; background: rgba(0,0,0,0.45); border-radius: 4px; white-space: nowrap; }
        @media (max-width: 520px) { .orbit-bar span { display: none; } }`;
    document.head.appendChild(style);
    bar.addEventListener('click', (e) => {
        const v = (e.target as HTMLElement).dataset.v as keyof typeof ORBIT_VIEWS | undefined;
        if (!v) return;
        if (v === 'front') orbit.reset(); else orbit.view(v);
    });
    document.body.appendChild(bar);
    return bar;
}
