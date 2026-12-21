// Turntable camera for SSU1 updates: drag to turn around the scene, right-drag, Shift-drag or two fingers
// to move, wheel or a two-finger pinch to zoom, double-click (or R, 0) to go back to StreamSplat's own front
// view; user.html's on-screen buttons hold moves and in-place turns (followParentCamera).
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
const MOVE_RATE = 0.5;       // held move buttons: orbit distances per second, so StreamSplat and S2Tok scenes feel alike
const TURN_RATE = 0.87;      // held turn buttons: radians per second, about 50 degrees

// The on-screen buttons of user.html: moves go along the camera's own axes, turns rotate the camera in place.
export type OrbitAction = 'forward' | 'back' | 'left' | 'right' | 'up' | 'down' | 'turnLeft' | 'turnRight';
const MOVES: Record<OrbitAction, [number, number, number] | null> = {
    forward: [0, 0, 1], back: [0, 0, -1], right: [1, 0, 0], left: [-1, 0, 0], up: [0, -1, 0], down: [0, 1, 0],
    turnLeft: null, turnRight: null,
};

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
    private drag: { x: number; y: number; pan: boolean } | null = null;
    private readonly pointers = new Map<number, { x: number; y: number }>();
    private pinch: { spread: number; x: number; y: number } | null = null;
    private readonly held = new Set<OrbitAction>();
    private lastTick = 0;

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

    // Start or stop a held on-screen button; the camera moves every frame while any is held.
    hold(action: OrbitAction): void {
        if (!(action in MOVES)) return;
        this.held.add(action);
        if (this.held.size === 1) {
            this.lastTick = performance.now();
            requestAnimationFrame(this.tick);
        }
    }

    release(action?: OrbitAction): void {
        if (action) this.held.delete(action); else this.held.clear();
    }

    step(seconds: number): void {
        const dt = Math.min(Math.max(seconds, 0), 0.1);
        for (const action of this.held) {
            const axis = MOVES[action];
            if (axis) {
                const along = vec3.transformMat4Upper3x3(axis, this.toWorld);
                vec3.add(this.pivot, vec3.mulScalar(along, MOVE_RATE * this.distance * dt), this.pivot);
                continue;
            }
            // Turn in place: keep the camera where it is and swing the pivot around it.
            const eye = vec3.sub(this.pivot, vec3.mulScalar(vec3.transformMat4Upper3x3([0, 0, 1], this.toWorld), this.distance));
            this.yaw += (action === 'turnRight' ? 1 : -1) * TURN_RATE * dt;
            mat4.rotationY(this.yaw, this.toWorld);
            mat4.rotateX(this.toWorld, this.pitch, this.toWorld);
            const forward = vec3.transformMat4Upper3x3([0, 0, 1], this.toWorld);
            vec3.add(eye, vec3.mulScalar(forward, this.distance), this.pivot);
        }
        this.apply();
    }

    private readonly tick = (now: number) => {
        if (this.held.size === 0) return;
        this.step((now - this.lastTick) / 1000);
        this.lastTick = now;
        requestAnimationFrame(this.tick);
    };

    // Move the pivot so the scene follows the pointer at the pivot's depth.
    private panBy(dx: number, dy: number): void {
        const perPixel = 2 * Math.tan(this.fovY / 2) * this.distance / Math.max(1, this.canvas.clientHeight);
        const right = vec3.transformMat4Upper3x3([1, 0, 0], this.toWorld);
        const down = vec3.transformMat4Upper3x3([0, 1, 0], this.toWorld);
        vec3.sub(this.pivot, vec3.mulScalar(right, dx * perPixel), this.pivot);
        vec3.sub(this.pivot, vec3.mulScalar(down, dy * perPixel), this.pivot);
    }

    // Two fingers: their spread zooms (as the wheel does) and their midpoint pans.
    private pinchState(): { spread: number; x: number; y: number } {
        const [a, b] = [...this.pointers.values()];
        return { spread: Math.max(1, Math.hypot(a.x - b.x, a.y - b.y)), x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
    }

    private readonly down = (e: PointerEvent) => {
        this.canvas.setPointerCapture(e.pointerId);
        this.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
        if (this.pointers.size >= 2) {
            this.drag = null;
            this.pinch = this.pinchState();
            return;
        }
        this.drag = { x: e.clientX, y: e.clientY, pan: e.button !== 0 || e.shiftKey };
    };

    private readonly move = (e: PointerEvent) => {
        const pointer = this.pointers.get(e.pointerId);
        if (!pointer) return;
        pointer.x = e.clientX;
        pointer.y = e.clientY;
        if (this.pinch && this.pointers.size >= 2) {
            const now = this.pinchState();
            this.zoom = Math.max(ZOOM_MIN, Math.min(ZOOM_MAX, this.zoom * now.spread / this.pinch.spread));
            this.panBy(now.x - this.pinch.x, now.y - this.pinch.y);
            this.pinch = now;
            this.apply();
            return;
        }
        if (!this.drag) return;
        const dx = e.clientX - this.drag.x, dy = e.clientY - this.drag.y;
        this.drag.x = e.clientX;
        this.drag.y = e.clientY;
        if (this.drag.pan) {
            this.panBy(dx, dy);
        } else {
            // Dragging right turns the scene to the right; dragging down shows it from above.
            this.yaw += dx * TURN;
            this.pitch = Math.max(-PITCH_MAX, Math.min(PITCH_MAX, this.pitch - dy * TURN));
        }
        this.apply();
    };

    private readonly up = (e: PointerEvent) => {
        if (this.canvas.hasPointerCapture(e.pointerId)) this.canvas.releasePointerCapture(e.pointerId);
        this.pointers.delete(e.pointerId);
        this.pinch = null;
        // One finger left after a pinch keeps rotating from where it is, without a jump.
        const rest = [...this.pointers.values()][0];
        this.drag = rest ? { x: rest.x, y: rest.y, pan: false } : null;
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

// The parent page (user.html) drives the camera with { type: 'ssu-camera', action, on }: on true holds an
// OrbitAction, false releases it (no action: all); action 'reset' goes back to the home view.
export function followParentCamera(orbit: OrbitControl): void {
    if (window.parent === window) return;
    window.addEventListener('message', (e: MessageEvent) => {
        if (e.origin !== window.location.origin || e.source !== window.parent || e.data?.type !== 'ssu-camera') return;
        const { action, on } = e.data as { action?: string; on?: boolean };
        if (action === 'reset') orbit.reset();
        else if (on && action) orbit.hold(action as OrbitAction);
        else orbit.release(action as OrbitAction | undefined);
    });
}

// A small bar of view buttons and a hint, bottom left of the viewer.
export function addOrbitBar(orbit: OrbitControl): HTMLElement {
    const bar = document.createElement('div');
    bar.className = 'orbit-bar';
    bar.innerHTML = `
        <button data-v="front" title="StreamSplat's original view (1 or double-click)">Front</button>
        <button data-v="side" title="Depth seen from the left (2)">Side</button>
        <button data-v="top" title="Depth seen from above (3)">Top</button>
        <span>One finger rotates · two fingers zoom and pan · double-tap to reset</span>`;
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
