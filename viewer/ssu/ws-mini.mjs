// A minimal WebSocket (RFC 6455) for the fake server and its tests, so no package is needed.
// Node 18 has no WebSocket server or client built in. Enough for this project: text and binary
// messages, fragmented messages, ping/pong, close codes; no extensions (no compression).
//
//   acceptUpgrade(req, socket)  -> WsConn   on an http.Server 'upgrade' event
//   connect(url)                -> Promise<WsConn>   a client, for tests
//
// WsConn emits 'text' (string), 'binary' (Buffer), 'close' (code, reason); send(string | Buffer),
// close(code, reason), and bufferedBytes() for how much is still waiting in the socket.
import crypto from 'node:crypto';
import net from 'node:net';
import { EventEmitter } from 'node:events';

const GUID = '258EAFA5-E914-47DA-95CA-C5AB0DC85B11';
const OP = { cont: 0x0, text: 0x1, binary: 0x2, close: 0x8, ping: 0x9, pong: 0xa };

export class WsConn extends EventEmitter {
    constructor(socket, { masked }) {
        super();
        this.socket = socket;
        this.masked = masked;          // clients mask what they send, servers do not
        this.buf = Buffer.alloc(0);
        this.fragments = null;         // { op, parts } while a fragmented message arrives
        this.closed = false;
        socket.setNoDelay(true);
        socket.on('data', (d) => this.onData(d));
        socket.on('close', () => this.finish(1006, 'socket closed'));
        socket.on('error', () => this.finish(1006, 'socket error'));
    }

    onData(d) {
        this.buf = this.buf.length ? Buffer.concat([this.buf, d]) : d;
        for (;;) {
            const f = this.parseFrame();
            if (!f) return;
            this.onFrame(f);
        }
    }

    // One frame from the front of the buffer, or null if it has not fully arrived.
    parseFrame() {
        const b = this.buf;
        if (b.length < 2) return null;
        const fin = (b[0] & 0x80) !== 0, op = b[0] & 0x0f, hasMask = (b[1] & 0x80) !== 0;
        let len = b[1] & 0x7f, off = 2;
        if (len === 126) { if (b.length < 4) return null; len = b.readUInt16BE(2); off = 4; }
        else if (len === 127) { if (b.length < 10) return null; len = Number(b.readBigUInt64BE(2)); off = 10; }
        const maskOff = off;
        if (hasMask) off += 4;
        if (b.length < off + len) return null;
        let payload = b.subarray(off, off + len);
        if (hasMask) {
            const m = b.subarray(maskOff, maskOff + 4);
            payload = Buffer.from(payload);
            for (let i = 0; i < payload.length; i++) payload[i] ^= m[i & 3];
        }
        this.buf = b.subarray(off + len);
        return { fin, op, payload };
    }

    onFrame({ fin, op, payload }) {
        if (op === OP.ping) return this.writeFrame(OP.pong, payload);
        if (op === OP.pong) return;
        if (op === OP.close) {
            const code = payload.length >= 2 ? payload.readUInt16BE(0) : 1005;
            const reason = payload.subarray(2).toString('utf8');
            if (!this.closed) this.writeFrame(OP.close, payload.subarray(0, 2));
            this.socket.end();
            return this.finish(code, reason);
        }
        if (op === OP.text || op === OP.binary) {
            if (fin) return this.deliver(op, payload);
            this.fragments = { op, parts: [payload] };
            return;
        }
        if (op === OP.cont && this.fragments) {
            this.fragments.parts.push(payload);
            if (fin) {
                const { op: first, parts } = this.fragments;
                this.fragments = null;
                this.deliver(first, Buffer.concat(parts));
            }
        }
    }

    deliver(op, payload) {
        if (op === OP.text) this.emit('text', payload.toString('utf8'));
        else this.emit('binary', Buffer.from(payload));
    }

    writeFrame(op, payload) {
        if (this.socket.destroyed) return;
        const len = payload.length;
        const head = Buffer.alloc(2 + (len >= 65536 ? 8 : len >= 126 ? 2 : 0) + (this.masked ? 4 : 0));
        head[0] = 0x80 | op;
        let off = 2;
        if (len >= 65536) { head[1] = 127; head.writeBigUInt64BE(BigInt(len), 2); off = 10; }
        else if (len >= 126) { head[1] = 126; head.writeUInt16BE(len, 2); off = 4; }
        else head[1] = len;
        let body = payload;
        if (this.masked) {
            head[1] |= 0x80;
            const m = crypto.randomBytes(4);
            m.copy(head, off);
            body = Buffer.from(payload);
            for (let i = 0; i < body.length; i++) body[i] ^= m[i & 3];
        }
        this.socket.write(head);
        this.socket.write(body);
    }

    send(data) {
        if (this.closed) return;
        if (typeof data === 'string') this.writeFrame(OP.text, Buffer.from(data, 'utf8'));
        else this.writeFrame(OP.binary, Buffer.isBuffer(data) ? data : Buffer.from(data));
    }

    sendJson(obj) { this.send(JSON.stringify(obj)); }

    close(code = 1000, reason = '') {
        if (this.closed) return;
        const p = Buffer.alloc(2 + Buffer.byteLength(reason));
        p.writeUInt16BE(code, 0);
        p.write(reason, 2);
        this.writeFrame(OP.close, p);
        this.socket.end();
        this.finish(code, reason);
    }

    bufferedBytes() { return this.socket.writableLength; }

    finish(code, reason) {
        if (this.closed) return;
        this.closed = true;
        this.emit('close', code, reason);
    }
}

// Server side: answer the HTTP upgrade request and return the connection. `head` is the first
// chunk of the upgraded stream that http.Server hands over with the 'upgrade' event.
export function acceptUpgrade(req, socket, head) {
    const key = req.headers['sec-websocket-key'];
    if (!key || (req.headers.upgrade ?? '').toLowerCase() !== 'websocket') {
        socket.end('HTTP/1.1 400 Bad Request\r\n\r\n');
        return null;
    }
    const accept = crypto.createHash('sha1').update(key + GUID).digest('base64');
    socket.write('HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n'
        + `Sec-WebSocket-Accept: ${accept}\r\n\r\n`);
    const conn = new WsConn(socket, { masked: false });
    if (head && head.length) conn.onData(head);
    return conn;
}

// Client side (tests only): connect to ws://host:port/path. Rejects with the HTTP status line
// if the server refuses the upgrade.
export function connect(url) {
    const u = new URL(url);
    return new Promise((resolve, reject) => {
        const socket = net.connect(Number(u.port || 80), u.hostname);
        const key = crypto.randomBytes(16).toString('base64');
        let head = Buffer.alloc(0);
        socket.once('error', reject);
        socket.on('connect', () => {
            socket.write(`GET ${u.pathname}${u.search} HTTP/1.1\r\nHost: ${u.host}\r\nUpgrade: websocket\r\n`
                + `Connection: Upgrade\r\nSec-WebSocket-Key: ${key}\r\nSec-WebSocket-Version: 13\r\n\r\n`);
        });
        const onData = (d) => {
            head = Buffer.concat([head, d]);
            const end = head.indexOf('\r\n\r\n');
            if (end < 0) return;
            socket.off('data', onData);
            const status = head.subarray(0, head.indexOf('\r\n')).toString();
            if (!status.includes(' 101 ')) { socket.destroy(); return reject(new Error(status)); }
            const conn = new WsConn(socket, { masked: true });
            resolve(conn);
            const rest = head.subarray(end + 4);
            if (rest.length) conn.onData(rest);
        };
        socket.on('data', onData);
    });
}
