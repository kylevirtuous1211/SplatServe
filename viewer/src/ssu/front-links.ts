// index.html's banner: the two demo servers' shared user page (with the model toggle) and their monitors.
import { demoServers } from './servers';

const servers = demoServers(window.location);
const list = servers.map((s) => `${s.name}=${s.url}`).join(',');
for (const s of servers) {
    const site = s.url.replace(/^ws/, 'http');
    document.getElementById(`demo-${s.name}`)?.setAttribute('href', './user.html?' + new URLSearchParams({ servers: list, server: s.url }));
    document.getElementById(`monitor-${s.name}`)?.setAttribute('href', `${site}/monitor.html?` + new URLSearchParams({ server: s.url }));
}
