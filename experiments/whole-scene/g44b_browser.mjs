// G44b's browser side (run_G44b_s2tok-step0.sh), over the DevTools protocol of a headless Chromium the runner started.
//   node g44b_browser.mjs live <devtools port> <page url> <seconds> <out dir>
//     the user page with the fake camera: every 'ssu-shown' (keyframe, applyMs: parse and GPU upload of an update)
//     to <out>/browser.json, and the last SSU1 update the page received to <out>/last.ssu
//   node g44b_browser.mjs eval <devtools port> <viewer url with eval=1> <out dir>
//     the viewer's eval mode: one PNG per camera of camera_url, to <out>/<img_name>.png
import fs from 'node:fs';
import path from 'node:path';

const [mode, port, url, ...rest] = process.argv.slice(2);
const tabs = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
const ws = new WebSocket(tabs.find((t) => t.type === 'page').webSocketDebuggerUrl);
await new Promise((resolve) => { ws.onopen = resolve; });
let id = 0;
const pending = new Map();
const errors = [];
let lastSsu = null;
ws.onmessage = (message) => {
    const d = JSON.parse(message.data);
    if (d.id && pending.has(d.id)) { pending.get(d.id)(d); pending.delete(d.id); return; }
    if (d.method === 'Network.webSocketFrameReceived' && d.params.response.opcode === 2) {
        const bytes = Buffer.from(d.params.response.payloadData, 'base64');
        if (bytes.subarray(0, 4).toString() === 'SSU1') lastSsu = bytes;
    } else if (d.method === 'Runtime.exceptionThrown') {
        errors.push(d.params.exceptionDetails.exception?.description ?? d.params.exceptionDetails.text);
    }
};
const send = (method, params = {}) => new Promise((resolve) => {
    const i = ++id;
    pending.set(i, resolve);
    ws.send(JSON.stringify({ id: i, method, params }));
});
const evaluate = async (expression) => (await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true })).result?.result?.value;
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
await send('Runtime.enable');
await send('Page.enable');
await send('Network.enable', { maxTotalBufferSize: 1e9 });

if (mode === 'live') {
    const [seconds, out] = rest;
    await send('Page.navigate', { url });
    await sleep(1500);
    await evaluate(`window.__shown = []; window.addEventListener('message', (e) => { if (e.data?.type === 'ssu-shown')
        window.__shown.push({ keyframe: e.data.keyframe, applyMs: e.data.applyMs, t: performance.timeOrigin + performance.now() }); }); true`);
    await sleep(1000 * Number(seconds));
    const shown = await evaluate('window.__shown');
    await send('Page.navigate', { url: 'about:blank' });
    await sleep(1000);
    fs.mkdirSync(out, { recursive: true });
    fs.writeFileSync(path.join(out, 'browser.json'), JSON.stringify({ shown, errors }));
    if (!lastSsu) throw new Error('no SSU1 update reached the page');
    fs.writeFileSync(path.join(out, 'last.ssu'), lastSsu);
    console.log(`live: ${shown.length} updates shown, last update ${lastSsu.length} bytes, ${errors.length} page errors`);
} else if (mode === 'eval') {
    const [out] = rest;
    await send('Page.navigate', { url });
    let progress = null;
    for (let i = 0; i < 600 && !progress?.done; i++) {
        await sleep(500);
        progress = await evaluate('window.__eval_progress && JSON.stringify(window.__eval_progress)').then((s) => s && JSON.parse(s));
    }
    if (!progress?.done) throw new Error(`eval did not finish: ${JSON.stringify(progress)?.slice(0, 200)} ${errors}`);
    fs.mkdirSync(out, { recursive: true });
    for (const { name, dataUrl } of progress.results) {
        fs.writeFileSync(path.join(out, `${name}.png`), Buffer.from(dataUrl.split(',')[1], 'base64'));
    }
    console.log(`eval: ${progress.results.length} views, ${errors.length} page errors`);
} else {
    throw new Error(`mode must be live or eval, not ${mode}`);
}
ws.close();
process.exit(errors.length ? 1 : 0);
