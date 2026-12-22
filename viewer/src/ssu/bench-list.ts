// The run list bench.html works through (G33 amendment, 2026-12-09): the runner passes the measurement pages'
// URLs as list=<base64url of a JSON array>. Pure functions, so ssu/check-bench.ts can test them in Node.

export function encodeList(urls: string[]): string {
    const b64 = btoa(unescape(encodeURIComponent(JSON.stringify(urls))));   // btoa/atob: browsers and Node 18+
    return b64.replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
}

export function decodeList(param: string): string[] {
    const b64 = param.replace(/-/g, '+').replace(/_/g, '/') + '='.repeat((4 - (param.length % 4)) % 4);
    const json = decodeURIComponent(escape(atob(b64)));
    const list = JSON.parse(json);
    if (!Array.isArray(list) || !list.every((u) => typeof u === 'string' && !/^[a-z]+:/i.test(u))) {
        throw new Error('list must be an array of same-origin relative URLs');
    }
    return list;
}

// Which page comes next after a 'measure-done' message; -1 when the list is finished. A message for any other
// arm or run than the current page's is ignored (it returns the same index).
export function nextIndex(list: string[], current: number, done: { arm: string; run: number }): number {
    const p = new URLSearchParams(list[current]?.split('?')[1] ?? '');
    if (p.get('arm') !== done.arm || Number(p.get('run')) !== done.run) return current;
    return current + 1 < list.length ? current + 1 : -1;
}
