// SplatVisor on the monitor: one row per session with its state, its vGPU profile and the lifecycle
// commands of bench/live_server.py (pause, resume, suspend, profile, snapshot, restore, evict), sent
// on the dashboard's /control socket as {"cmd": ..., "id": ...}; the server answers with a reply
// event and broadcasts a state event to every dashboard.

export interface SessionState {
    rank: number; state?: string; profile?: string; period?: number; weight?: number; quality?: number;
    idle?: boolean; state_bytes?: number;
}

const STATE_TEXT: Record<string, [string, string]> = {
    running: ['執行中', 'ok'],
    paused: ['暫停', 'warn'],
    suspended: ['休眠', 'idle'],
    queued: ['排隊中', 'warn'],
    migrating: ['搬移中', 'warn'],
    migrated: ['已搬走', 'idle'],
};

export class VisorPanel {
    readonly el: HTMLElement;
    private readonly rows = new Map<number, HTMLElement>();
    private readonly states = new Map<number, SessionState>();
    private readonly pending = new Map<number, (m: any) => void>();
    private snapshots: string[] = [];
    private nextId = 1;
    private readonly note: HTMLElement;
    private readonly list: HTMLElement;

    // peers: other servers' ws:// URLs a session may be migrated to (monitor.html?peers=ws://...,ws://...)
    constructor(private readonly send: (m: object) => boolean, private readonly colour: (rank: number) => string,
                private readonly peers: string[] = []) {
        this.el = document.createElement('div');
        this.el.className = 'panel visor';
        this.el.innerHTML = `
          <div class="panel-head"><span class="card-title">工作階段（SplatVisor）</span>
            </div>
          <div class="card-body">
            <div class="server-line"><span>整台 server</span><span class="st ok" data-k="server-state">在 GPU 上</span>
              <span style="flex:1"></span><span class="ops"><button data-k="hibernate" title="cuda-checkpoint：整個 process 的 GPU 狀態搬到主機記憶體，GPU 全部讓出">整台休眠</button><button data-k="wake">喚醒</button></span></div>
            <div class="server-line" data-k="batch-line" hidden><span>批次工作</span><span class="st" data-k="batch-state"></span>
              <span class="c" style="color:var(--ink-3);font-size:12px">server 休眠時才用 GPU</span></div>
            <div class="rows" data-k="rows">
              <div class="row visor head"><span>使用者</span><span>狀態</span><span>規格</span></div>
            </div>
            <div class="foot msg" data-k="note"></div>
            <div class="foot">像管理虛擬機一樣管理每位使用者。規格 S / M / L：每 2 / 1 / 0.5 秒一個 keyframe。暫停：不再取 keyframe，狀態留在 GPU；休眠：狀態搬到主機記憶體、GPU 記憶體還回去；快照可以還原到任何一位使用者；搬移：整個工作階段連同 3D 狀態搬到另一個 server，瀏覽器自動跟過去。</div>
          </div>`;
        this.list = this.el.querySelector('[data-k="rows"]')!;
        this.note = this.el.querySelector('[data-k="note"]')!;
        const button = (k: string) => this.el.querySelector(`[data-k="${k}"]`) as HTMLButtonElement;
        button('hibernate').onclick = () => this.run({ cmd: 'hibernate' }, '');
        button('wake').onclick = () => this.run({ cmd: 'wake' }, '');
        const style = document.createElement('style');
        style.textContent = `
          .row.visor { grid-template-columns: 62px 1fr 52px; align-items: center; height: auto; padding: 6px 0; row-gap: 6px; }
          .visor .ops { grid-column: 1 / -1; display: flex; flex-wrap: wrap; gap: 8px; padding: 4px 2px; }
          .visor .ops select { flex: 1; min-width: 0; }
          .visor .ops button, .visor select { font: inherit; font-size: 12px; height: 28px; padding: 0 10px; border-radius: 9px;
            border: 0; background: var(--page); box-shadow: var(--raised-sm); color: var(--ink-1); cursor: pointer; }
          .visor .ops button:active { box-shadow: var(--pressed); }
          .visor .ops button:disabled { opacity: 0.45; cursor: default; box-shadow: var(--pressed); }
          .visor .st { font-size: 12px; font-weight: 600; padding: 2px 9px; border-radius: 10px; box-shadow: var(--pressed); white-space: nowrap; }
          .visor .st.ok { color: var(--good); }
          .visor .st.warn { color: var(--warning); }
          .visor .st.idle { color: var(--ink-3); }
          .visor .msg.bad { color: var(--critical); }
          .visor .msg:empty { display: none; }
          .visor .server-line { display: flex; align-items: center; gap: 8px; font-size: 13px; padding-bottom: 8px;
            border-bottom: 1px solid var(--grid); margin-bottom: 4px; }
          .visor .server-line[hidden] { display: none; }
          .visor .server-line .ops { display: flex; gap: 8px; padding: 4px 2px; }`;
        document.head.appendChild(style);
    }

    // Sends a command; resolves with the server's reply (or a timeout, e.g. on the fake server).
    command(m: object): Promise<any> {
        const id = this.nextId++;
        if (!this.send({ ...m, id })) return Promise.resolve({ ok: false, error: 'not connected' });
        return new Promise((resolve) => {
            const timer = window.setTimeout(() => { this.pending.delete(id); resolve({ ok: false, error: 'no reply (this server has no SplatVisor)' }); }, 5000);
            this.pending.set(id, (reply) => { clearTimeout(timer); resolve(reply); });
        });
    }

    onReply(m: any) {
        const done = this.pending.get(m.id);
        if (done) { this.pending.delete(m.id); done(m); }
    }

    async refreshSnapshots() {
        const reply = await this.command({ cmd: 'snapshots' });
        if (reply.ok) { this.snapshots = reply.snapshots; for (const r of this.rows.keys()) this.draw(r); }
    }

    upsert(s: SessionState) {
        this.states.set(s.rank, { ...this.states.get(s.rank), ...s });
        if (!this.rows.has(s.rank)) {
            const row = document.createElement('div');
            row.className = 'row visor';
            row.dataset.rank = String(s.rank);
            const after = [...this.list.children].find((c) => (c as HTMLElement).dataset.rank !== undefined && Number((c as HTMLElement).dataset.rank) > s.rank);
            this.list.insertBefore(row, after ?? null);
            this.rows.set(s.rank, row);
        }
        this.draw(s.rank);
    }

    // After a reconnect the server's snapshot lists every session: rows of sessions it no longer has go.
    keepOnly(ranks: number[]) {
        for (const r of [...this.rows.keys()]) if (!ranks.includes(r)) this.remove(r);
    }

    remove(rank: number) {
        this.rows.get(rank)?.remove();
        this.rows.delete(rank);
        this.states.delete(rank);
    }

    // The whole process on or off the GPU (the server's "server" event, or the snapshot's hibernated flag).
    setServer(m: { hibernated: boolean; ms?: number; reason?: string }) {
        const chip = this.el.querySelector('[data-k="server-state"]')!;
        chip.textContent = m.hibernated ? '休眠中 · GPU 0 MiB' : '在 GPU 上';
        chip.className = `st ${m.hibernated ? 'idle' : 'ok'}`;
        (this.el.querySelector('[data-k="hibernate"]') as HTMLButtonElement).disabled = m.hibernated;
        (this.el.querySelector('[data-k="wake"]') as HTMLButtonElement).disabled = !m.hibernated;
        if (m.ms !== undefined) this.say(`整台 server ${m.hibernated ? '休眠' : '喚醒'}（${m.reason ?? ''}），${m.ms.toFixed(0)} ms`);
    }

    // --preempt: the best-effort tenant's CUDA state (the server's "batch" event).
    setBatch(m: { pid: number | null; state: string | null; ms?: number | null; reason?: string }) {
        const line = this.el.querySelector('[data-k="batch-line"]') as HTMLElement;
        line.hidden = !m.pid;
        const chip = this.el.querySelector('[data-k="batch-state"]')!;
        chip.textContent = m.state === 'running' ? `用 GPU 中（pid ${m.pid}）` : `被搶佔，在主機記憶體（pid ${m.pid}）`;
        chip.className = `st ${m.state === 'running' ? 'ok' : 'idle'}`;
        if (m.ms) this.say(`批次工作${m.state === 'running' ? '恢復' : '被搶佔'}（${m.reason ?? ''}），${m.ms.toFixed(0)} ms`);
    }

    private say(text: string, bad = false) {
        this.note.textContent = text;
        this.note.className = `foot msg${bad ? ' bad' : ''}`;
    }

    private async run(m: { cmd: string; rank?: number; [k: string]: unknown }, done: string) {
        const reply = await this.command(m);
        if (reply.ok) { if (done) this.say(done); }
        else this.say(`${m.rank !== undefined ? `user ${m.rank} ` : ''}${m.cmd} 失敗：${reply.error}`, true);
        return reply;
    }

    private draw(rank: number) {
        const s = this.states.get(rank)!, row = this.rows.get(rank)!;
        const [text, cls] = STATE_TEXT[s.state ?? 'running'] ?? [s.state ?? '?', ''];
        const running = s.state === 'running' || s.state === undefined;
        row.innerHTML = `
          <span class="who"><span class="swatch" style="background:${this.colour(rank)}"></span>user ${rank}</span>
          <span><span class="st ${cls}" title="${s.idle ? '使用者的分頁目前在背景' : ''}">${text}${s.idle ? ' · 背景' : ''}</span></span>
          <span><select data-k="profile" title="vGPU 規格">${['S', 'M', 'L'].map((p) => `<option${p === (s.profile ?? 'M') ? ' selected' : ''}>${p}</option>`).join('')}</select></span>
          <span class="ops">
            <button data-k="toggle">${running ? '暫停' : '恢復'}</button>
            <button data-k="suspend"${s.state === 'suspended' ? ' disabled' : ''} title="狀態搬到主機記憶體">休眠</button>
            <button data-k="snap" title="存下目前的 3D 狀態">快照</button>
            <select data-k="restore" title="把快照還原到這位使用者"><option value="">還原…</option>${this.snapshots.map((n) => `<option>${n}</option>`).join('')}</select>
            ${this.peers.length ? '<select data-k="migrate" title="live migration：搬到另一個 server"><option value="">搬到…</option></select>' : ''}
            <button data-k="evict" title="中斷這位使用者">踢出</button>
          </span>`;
        const q = (k: string) => row.querySelector(`[data-k="${k}"]`) as HTMLElement;
        q('toggle').onclick = () => this.run({ cmd: running ? 'pause' : 'resume', rank }, `user ${rank} ${running ? '已暫停' : '已恢復'}`);
        q('suspend').onclick = () => this.run({ cmd: 'suspend', rank }, `user ${rank} 已休眠，狀態在主機記憶體`);
        q('evict').onclick = () => { if (confirm(`中斷 user ${rank}？`)) void this.run({ cmd: 'evict', rank }, `user ${rank} 已踢出`); };
        q('snap').onclick = async () => {
            const reply = await this.run({ cmd: 'snapshot', rank }, `user ${rank} 的快照已存`);
            if (reply.ok) { this.say(`快照 ${reply.name}（${(reply.bytes / 2 ** 20).toFixed(1)} MB）已存`); void this.refreshSnapshots(); }
        };
        (q('profile') as HTMLSelectElement).onchange = (e) => {
            const p = (e.target as HTMLSelectElement).value;
            void this.run({ cmd: 'profile', rank, profile: p }, `user ${rank} 改成規格 ${p}`).then((r) => { if (!r.ok) this.draw(rank); });
        };
        const migrate = q('migrate') as HTMLSelectElement | null;
        for (const p of migrate ? this.peers : []) {   // from the URL: text, never markup
            const option = document.createElement('option');
            option.value = p;
            option.textContent = p;
            migrate!.append(option);
        }
        if (migrate) migrate.onchange = async () => {
            const to = migrate.value;
            if (!to) return;
            const reply = await this.run({ cmd: 'migrate', rank, to }, '');
            if (reply.ok) {
                const t = reply.times, ms = (a: string, b: string) => ((t[b] - t[a]) * 1000).toFixed(0);
                this.say(`user ${rank} 搬到 ${to.replace(/^wss?:\/\//, '')}：${(reply.bytes / 2 ** 20).toFixed(1)} MiB，共 ${ms('start', 'copied')} ms（等手上的 keyframe ${ms('start', 'quiet')} ms、複製與載入 ${ms('reserved', 'copied')} ms）`);
            } else this.draw(rank);
        };
        (q('restore') as HTMLSelectElement).onchange = (e) => {
            const name = (e.target as HTMLSelectElement).value;
            if (name) void this.run({ cmd: 'restore', rank, name }, `快照 ${name} 已還原到 user ${rank}`).then(() => this.draw(rank));
        };
    }
}
