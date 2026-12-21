// SplatVisor on the monitor: one row per session with its state, its vGPU profile and the lifecycle
// commands of bench/live_server.py (pause, resume, suspend, profile, snapshot, restore, evict), sent
// on the dashboard's /control socket as {"cmd": ..., "id": ...}; the server answers with a reply
// event and broadcasts a state event to every dashboard.

export interface SessionState {
    rank: number; state?: string; profile?: string; period?: number; weight?: number; quality?: number;
    idle?: boolean; state_bytes?: number;
}

const STATE_TEXT: Record<string, [string, string]> = {
    running: ['Running', 'ok'],
    paused: ['Paused', 'warn'],
    suspended: ['Suspended', 'idle'],
    queued: ['Queued', 'warn'],
    migrating: ['Migrating', 'warn'],
    migrated: ['Moved away', 'idle'],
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
          <div class="panel-head"><span class="card-title">Sessions · SplatVisor</span>
            </div>
          <div class="card-body">
            <div class="server-line"><span>Whole server</span><span class="st ok" data-k="server-state">On GPU</span>
              <span style="flex:1"></span><span class="ops"><button data-k="hibernate" title="cuda-checkpoint: the whole process's GPU state moves to host memory and the GPU is freed">Hibernate all</button><button data-k="wake">Wake</button></span></div>
            <div class="server-line" data-k="batch-line" hidden><span>Batch job</span><span class="st" data-k="batch-state"></span>
              <span class="c" style="color:var(--ink-3);font-size:12px">uses the GPU only while the server hibernates</span></div>
            <div class="rows" data-k="rows">
              <div class="row visor head"><span>User</span><span>State</span><span>Profile</span></div>
            </div>
            <div class="foot msg" data-k="note"></div>
            <div class="foot">Manage each user like a virtual machine. Profiles S / M / L take a keyframe every 2 / 1 / 0.5 s. Pause stops taking keyframes and keeps the state on the GPU. Suspend moves the state to host memory and returns the GPU memory. A snapshot can be restored to any user. Migrate moves the whole session, 3D state included, to another server, and the browser follows.</div>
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
          .visor .ops select { flex: 1; min-width: 88px; }
          .visor .ops button, .visor select { font: inherit; font-size: 12px; font-weight: 700; height: 28px; padding: 0 8px; border-radius: 9px;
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
        chip.textContent = m.hibernated ? 'Hibernated · GPU 0 MiB' : 'On GPU';
        chip.className = `st ${m.hibernated ? 'idle' : 'ok'}`;
        (this.el.querySelector('[data-k="hibernate"]') as HTMLButtonElement).disabled = m.hibernated;
        (this.el.querySelector('[data-k="wake"]') as HTMLButtonElement).disabled = !m.hibernated;
        if (m.ms !== undefined) this.say(`Whole server ${m.hibernated ? 'hibernated' : 'woken'} (${m.reason ?? ''}), ${m.ms.toFixed(0)} ms`);
    }

    // --preempt: the best-effort tenant's CUDA state (the server's "batch" event).
    setBatch(m: { pid: number | null; state: string | null; ms?: number | null; reason?: string }) {
        const line = this.el.querySelector('[data-k="batch-line"]') as HTMLElement;
        line.hidden = !m.pid;
        const chip = this.el.querySelector('[data-k="batch-state"]')!;
        chip.textContent = m.state === 'running' ? `On GPU (pid ${m.pid})` : `Preempted, in host memory (pid ${m.pid})`;
        chip.className = `st ${m.state === 'running' ? 'ok' : 'idle'}`;
        if (m.ms) this.say(`Batch job ${m.state === 'running' ? 'resumed' : 'preempted'} (${m.reason ?? ''}), ${m.ms.toFixed(0)} ms`);
    }

    private say(text: string, bad = false) {
        this.note.textContent = text;
        this.note.className = `foot msg${bad ? ' bad' : ''}`;
    }

    private async run(m: { cmd: string; rank?: number; [k: string]: unknown }, done: string) {
        const reply = await this.command(m);
        if (reply.ok) { if (done) this.say(done); }
        else this.say(`${m.rank !== undefined ? `user ${m.rank} ` : ''}${m.cmd} failed: ${reply.error}`, true);
        return reply;
    }

    private draw(rank: number) {
        const s = this.states.get(rank)!, row = this.rows.get(rank)!;
        const [text, cls] = STATE_TEXT[s.state ?? 'running'] ?? [s.state ?? '?', ''];
        const running = s.state === 'running' || s.state === undefined;
        row.innerHTML = `
          <span class="who"><span class="swatch" style="background:${this.colour(rank)}"></span>user ${rank}</span>
          <span><span class="st ${cls}" title="${s.idle ? 'The user\'s tab is in the background' : ''}">${text}${s.idle ? ' · background' : ''}</span></span>
          <span><select data-k="profile" title="vGPU profile">${['S', 'M', 'L'].map((p) => `<option${p === (s.profile ?? 'M') ? ' selected' : ''}>${p}</option>`).join('')}</select></span>
          <span class="ops">
            <button data-k="toggle">${running ? 'Pause' : 'Resume'}</button>
            <button data-k="suspend"${s.state === 'suspended' ? ' disabled' : ''} title="Move the state to host memory">Suspend</button>
            <button data-k="snap" title="Save the current 3D state">Snapshot</button>
            <select data-k="restore" title="Restore a snapshot to this user"><option value="">Restore…</option>${this.snapshots.map((n) => `<option>${n}</option>`).join('')}</select>
            ${this.peers.length ? '<select data-k="migrate" title="Live migration to another server"><option value="">Move to…</option></select>' : ''}
            <button data-k="evict" title="Disconnect this user">Evict</button>
          </span>`;
        const q = (k: string) => row.querySelector(`[data-k="${k}"]`) as HTMLElement;
        q('toggle').onclick = () => this.run({ cmd: running ? 'pause' : 'resume', rank }, `user ${rank} ${running ? 'paused' : 'resumed'}`);
        q('suspend').onclick = () => this.run({ cmd: 'suspend', rank }, `user ${rank} suspended; its state is in host memory`);
        q('evict').onclick = () => { if (confirm(`Disconnect user ${rank}?`)) void this.run({ cmd: 'evict', rank }, `user ${rank} evicted`); };
        q('snap').onclick = async () => {
            const reply = await this.run({ cmd: 'snapshot', rank }, `Snapshot of user ${rank} saved`);
            if (reply.ok) { this.say(`Snapshot ${reply.name} (${(reply.bytes / 2 ** 20).toFixed(1)} MB) saved`); void this.refreshSnapshots(); }
        };
        (q('profile') as HTMLSelectElement).onchange = (e) => {
            const p = (e.target as HTMLSelectElement).value;
            void this.run({ cmd: 'profile', rank, profile: p }, `user ${rank} set to profile ${p}`).then((r) => { if (!r.ok) this.draw(rank); });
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
                this.say(`user ${rank} moved to ${to.replace(/^wss?:\/\//, '')}: ${(reply.bytes / 2 ** 20).toFixed(1)} MiB in ${ms('start', 'copied')} ms (waiting for the keyframe in hand ${ms('start', 'quiet')} ms, copy and load ${ms('reserved', 'copied')} ms)`);
            } else this.draw(rank);
        };
        (q('restore') as HTMLSelectElement).onchange = (e) => {
            const name = (e.target as HTMLSelectElement).value;
            if (name) void this.run({ cmd: 'restore', rank, name }, `Snapshot ${name} restored to user ${rank}`).then(() => this.draw(rank));
        };
    }
}
