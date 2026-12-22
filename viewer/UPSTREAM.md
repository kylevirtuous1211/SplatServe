# viewer/: WebSplatter plus the G28 viewer

`viewer/` started as [WebSplatter](https://github.com/websplatter/WebSplatter) (MIT, see `LICENSE`) at commit
`16bb06e` (2026-11-30, "Merge pull request #1 from websplatter/debug"), the WebGPU 3DGS renderer of
Han et al., "WebSplatter: Efficient and Faithful In-Browser 3D Gaussian Splatting across Devices via WebGPU",
ACM MM 2026. The upstream `imgs/` (README screenshots, 3.9 MB) is left out; everything else came in unchanged.

What this project added on top (issue #3, LOG G28), all later commits under `viewer/`:

| Path | What |
|---|---|
| `src/ssu/` | Reading StreamSplat updates (SSU1), drawing them like StreamSplat, the user page and the monitor |
| `ssu/` | Node tools: the fake server (#20), fake data, checks |
| `user.html`, `monitor.html`, `public/ssu/cameras.json` | The two pages of #20 and StreamSplat's fixed camera |
| `src/splat-app.ts`, `src/gaussian-renderer.ts`, `src/camera.ts` | Small hooks: `.ssu` model URLs, 512 x 288 canvas, grey background, the turntable camera (`src/ssu/orbit-control.ts`) and its field of view |
| `index.html`, `src/style.css` | A note on the root page that points to `user.html` and `monitor.html` |

To see only our changes: `git diff <vendor commit> -- viewer/`.
