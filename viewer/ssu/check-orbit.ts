// Checks the user page's camera pad and touch gestures (src/ssu/orbit-control.ts) and the demo servers
// (src/ssu/servers.ts) in Node, with a stand-in camera and canvas:
//   npx esbuild ssu/check-orbit.ts --bundle --platform=node --format=esm --outfile=<tmp>/o.mjs && node <tmp>/o.mjs
import { vec3 } from 'wgpu-matrix';
import { OrbitControl, type OrbitAction } from '../src/ssu/orbit-control.ts';
import { demoServers } from '../src/ssu/servers.ts';

let failures = 0;
const check = (name: string, ok: boolean, detail = '') => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}${detail ? `  (${detail})` : ''}`); if (!ok) failures++; };
const near = (a: ArrayLike<number>, b: ArrayLike<number>, eps = 1e-4) => Array.from(a).every((v, i) => Math.abs(v - b[i]) < eps);

(globalThis as any).window = { addEventListener() {} };
(globalThis as any).requestAnimationFrame = () => 0;
const handlers: Record<string, (e: any) => void> = {};
const canvas = { style: {}, clientHeight: 400, addEventListener: (t: string, f: (e: any) => void) => { handlers[t] = f; },
    setPointerCapture() {}, hasPointerCapture: () => false, releasePointerCapture() {} } as unknown as HTMLCanvasElement;
const camera = { position: vec3.create(), rotation: Array.from({ length: 16 }, () => 0), set_fov_y() {} } as any;
const orbit = new OrbitControl(camera, canvas, vec3.create(0, 0, 10), 10, 0.8);
const home = { pivot: vec3.clone(orbit.pivot), eye: vec3.clone(camera.position), yaw: orbit.yaw };
const forward = vec3.normalize(vec3.sub(orbit.pivot, camera.position));

function hold(action: OrbitAction, seconds: number) {
    orbit.hold(action);
    orbit.step(seconds);
    orbit.release(action);
}

hold('forward', 0.1);
const moved = vec3.sub(camera.position, home.eye);
check('forward moves the camera along its view by half a distance per second', near(moved, vec3.mulScalar(forward, 0.5)), `${Array.from(moved).map((v) => v.toFixed(3))}`);
orbit.step(0.1);
check('a released key no longer moves the camera', near(vec3.sub(camera.position, home.eye), moved));
hold('back', 0.1);
check('back undoes forward', near(camera.position, home.eye));
for (const [a, b] of [['left', 'right'], ['up', 'down']] as [OrbitAction, OrbitAction][]) {
    hold(a, 0.1);
    const away = vec3.distance(camera.position, home.eye);
    hold(b, 0.1);
    check(`${a} moves sideways and ${b} brings it back`, away > 0.4 && near(camera.position, home.eye) && near(orbit.pivot, home.pivot));
}
hold('turnLeft', 0.1);
check('turning keeps the camera in place and turns about 50 degrees a second', near(camera.position, home.eye) && Math.abs(orbit.yaw - (home.yaw - 0.087)) < 1e-6);
hold('turnRight', 0.1);
check('turn right undoes turn left', near(orbit.pivot, home.pivot) && Math.abs(orbit.yaw - home.yaw) < 1e-6);
orbit.hold('forward'); orbit.hold('turnRight'); orbit.release();
orbit.step(0.1);
check('release() with no action lets go of every key', near(camera.position, home.eye));
orbit.hold('nonsense' as OrbitAction); orbit.step(0.1);
check('an unknown action is ignored', near(camera.position, home.eye));

const pointer = (type: string, id: number, x: number, y: number) => handlers[type]({ pointerId: id, clientX: x, clientY: y, button: 0, shiftKey: false });
pointer('pointerdown', 1, 100, 200);
pointer('pointerdown', 2, 200, 200);
pointer('pointermove', 2, 300, 200);
check('a two-finger spread zooms in by the spread ratio', Math.abs(orbit.zoom - 2) < 1e-6, `zoom ${orbit.zoom.toFixed(3)}`);
const yawBefore = orbit.yaw;
const pivotBefore = vec3.clone(orbit.pivot);
pointer('pointermove', 1, 150, 200);
pointer('pointermove', 2, 350, 200);
check('two fingers moving together pan without turning', orbit.yaw === yawBefore && !near(orbit.pivot, pivotBefore));
pointer('pointerup', 2, 350, 200);
pointer('pointermove', 1, 170, 200);
check('the finger left after a pinch rotates from where it is', Math.abs(orbit.yaw - (yawBefore + 20 * 0.004)) < 1e-6);
pointer('pointerup', 1, 170, 200);
orbit.reset();
check('reset goes back to the home view', near(orbit.pivot, home.pivot) && orbit.zoom === 1 && Math.abs(orbit.yaw - home.yaw) < 1e-6);

const at = (url: string) => { const u = new URL(url); return demoServers({ protocol: u.protocol, hostname: u.hostname }).map((s) => `${s.name}=${s.url}`).join(','); };
check('https: 443 and 8443', at('https://demo.example.ts.net/user.html') === 'StreamSplat=wss://demo.example.ts.net,S2Tok=wss://demo.example.ts.net:8443');
check('https on 8443: the same two servers', at('https://demo.example.ts.net:8443/') === at('https://demo.example.ts.net/'));
check('http: 8765 and 8768', at('http://localhost:8765/user.html') === 'StreamSplat=ws://localhost:8765,S2Tok=ws://localhost:8768');
check('vite on 5173: still 8765 and 8768', at('http://localhost:5173/user.html') === at('http://localhost:8765/'));

console.log(failures ? `${failures} failed` : 'all passed');
process.exit(failures ? 1 : 0);
