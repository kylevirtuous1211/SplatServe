import rawPlugin from 'vite-raw-plugin';
import fs from 'fs';
import { resolve } from 'path';

const tlsCert = process.env.TLS_CERT;
const tlsKey = process.env.TLS_KEY;
const httpsConfig = tlsCert && tlsKey ? {
  cert: fs.readFileSync(tlsCert),
  key: fs.readFileSync(tlsKey),
} : undefined;

export default {
  base: './',
  build: {
    // G28: every page is an entry, so `npm run build` gives the live server (bench/live_server.py --static
    // viewer/dist, #28) all of them; dist/ is where it looks by default (upstream built to docs/ for GitHub Pages).
    outDir: 'dist',
    rollupOptions: {
      input: {
        main: resolve(__dirname, 'index.html'),
        user: resolve(__dirname, 'user.html'),
        monitor: resolve(__dirname, 'monitor.html'),
        bench: resolve(__dirname, 'bench.html'),   // G33: runs measurement pages unattended
      },
    },
  },
  plugins: [
    rawPlugin({
      fileRegex: /\.wgsl$/,
    }),
    {
      // public/ssu/ may hold local test data (fake*/, rec*: git-ignored, for development only); keep it out of dist/.
      name: 'drop-local-ssu-data',
      apply: 'build',
      closeBundle() {
        const dir = resolve(__dirname, 'dist', 'ssu');
        if (!fs.existsSync(dir)) return;
        for (const name of fs.readdirSync(dir)) {
          if (/^(fake|rec)/.test(name)) fs.rmSync(resolve(dir, name), { recursive: true, force: true });
        }
      },
    },
  ],
  server: {
    https: httpsConfig,
    headers: {
      'Cross-Origin-Opener-Policy': 'same-origin',
      'Cross-Origin-Embedder-Policy': 'require-corp',
    },
  },
};
