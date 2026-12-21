// Checks the run list of bench.html (src/ssu/bench-list.ts) in Node:
//   npx esbuild ssu/check-bench.ts --bundle --platform=node --format=esm --outfile=<tmp>/b.mjs && node <tmp>/b.mjs
import { encodeList, decodeList, nextIndex } from '../src/ssu/bench-list.ts';

let failures = 0;
const check = (name: string, ok: boolean, detail = '') => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}${detail ? `  (${detail})` : ''}`); if (!ok) failures++; };

const urls = ['A-cpu', 'A-gpu', 'A-replay', 'B-cpu', 'B-gpu'].flatMap((arm) => [1, 2].map((run) =>
    `user.html?server=ws://localhost:8780&measure=60&gpu_timing=1&ssu_gpu=1&arm=${arm}&run=${run}&note=量測`));
const enc = encodeList(urls);
check('list survives encode/decode, URL-safe', JSON.stringify(decodeList(enc)) === JSON.stringify(urls) && /^[A-Za-z0-9_-]+$/.test(enc), `${enc.length} chars`);
check('an absolute URL is refused', (() => { try { decodeList(encodeList(['https://example.com/x'])); return false; } catch { return true; } })());
check('the matching report moves on', nextIndex(urls, 0, { arm: 'A-cpu', run: 1 }) === 1);
check('a report for another page is ignored', nextIndex(urls, 3, { arm: 'A-cpu', run: 1 }) === 3);
check('the last report ends the list', nextIndex(urls, urls.length - 1, { arm: 'B-gpu', run: 2 }) === -1);

console.log(failures ? `${failures} check(s) failed` : 'all checks passed');
process.exit(failures ? 1 : 0);
