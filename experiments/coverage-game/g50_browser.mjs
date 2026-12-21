// G50's browser side (run_G50_scan-game.sh browser), over the DevTools protocol of a headless Chromium the runner
// started: node g50_browser.mjs <devtools port> <user page url with game=1> <seconds> <out dir>
// Every 250 ms the page's scan meter, its shown count and whether the wave is on screen, to <out>/browser.json;
// a screenshot when the wave first shows (<out>/wave.png) and one at the end (<out>/end.png).
import fs from 'node:fs';
import path from 'node:path';

const [port, url, seconds, out] = process.argv.slice(2);
const tabs = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
const ws = new WebSocket(tabs.find((t) => t.type === 'page').webSocketDebuggerUrl);
await new Promise((resolve) => { ws.onopen = resolve; });
let id = 0;
const pending = new Map();
const errors = [];
ws.onmessage = (message) => {
    const d = JSON.parse(message.data);
    if (d.id && pending.has(d.id)) { pending.get(d.id)(d); pending.delete(d.id); return; }
    if (d.method === 'Runtime.exceptionThrown') {
        errors.push(d.params.exceptionDetails.exception?.description ?? d.params.exceptionDetails.text);
    }
};
const send = (method, params = {}) => new Promise((resolve) => {
    const i = ++id;
    pending.set(i, resolve);
    ws.send(JSON.stringify({ id: i, method, params }));
});
const evaluate = async (expression) => (await send('Runtime.evaluate', { expression, returnByValue: true })).result?.result?.value;
const screenshot = async (file) => {
    const shot = await send('Page.captureScreenshot', { format: 'png' });
    fs.writeFileSync(path.join(out, file), Buffer.from(shot.result.data, 'base64'));
};
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
await send('Runtime.enable');
await send('Page.enable');
fs.mkdirSync(out, { recursive: true });

await send('Page.navigate', { url });
await sleep(1500);
const samples = [];
let waveShot = false;
const end = Date.now() + 1000 * Number(seconds);
while (Date.now() < end) {
    const s = await evaluate(`({ t: Date.now() / 1000, pct: document.getElementById('scan-pct').textContent,
        meter: document.getElementById('scan-meter').value, shown: Number(document.getElementById('s-shown').textContent),
        wave: !document.getElementById('wave').hidden, game: document.getElementById('game').getAttribute('aria-pressed') })`);
    samples.push(s);
    if (s.wave && !waveShot) { await screenshot('wave.png'); waveShot = true; }
    await sleep(250);
}
await screenshot('end.png');
await send('Page.navigate', { url: 'about:blank' });
await sleep(1000);
fs.writeFileSync(path.join(out, 'browser.json'), JSON.stringify({ samples, errors }));
const last = samples.at(-1);
console.log(`browser: ${samples.length} samples, ${last?.shown} updates shown, meter ${last?.pct}, wave seen ${waveShot}, ${errors.length} page errors`);
ws.close();
process.exit(errors.length ? 1 : 0);
