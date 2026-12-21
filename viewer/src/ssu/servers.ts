// The live demo's two servers sit on fixed ports: 443 and 8443 behind the tailnet's `tailscale serve`, 8765 and
// 8768 over plain http (on the machine itself or through ssh forwards). The front page's links and user.html
// opened without server= or servers= both take them from here.
export interface DemoServer { name: string; url: string }

export function demoServers(where: { protocol: string; hostname: string }): DemoServer[] {
    const secure = where.protocol === 'https:';
    const at = (port: string) => (secure ? 'wss://' : 'ws://') + where.hostname + (port ? `:${port}` : '');
    return [
        { name: 'StreamSplat', url: at(secure ? '' : '8765') },
        { name: 'S2Tok', url: at(secure ? '8443' : '8768') },
    ];
}
