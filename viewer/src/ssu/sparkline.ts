// A small single-series sparkline for user.html and monitor.html: a 2 px line over a faint area,
// newest point at the right edge, hover crosshair with a tooltip (#tip in the page).
export const HISTORY = 60;   // points kept per sparkline

// ------------------------------------------------------------------------------------------------
const tip = () => document.getElementById('tip')!;
const SVG_NS = 'http://www.w3.org/2000/svg';
const W = 200, H = 26;

export interface Spark { el: SVGSVGElement; update(values: number[]): void; }

export function sparkline(stroke: string, maxValue: number | 'auto', format: (v: number) => string, unitAgo: string): Spark {
    const svg = document.createElementNS(SVG_NS, 'svg');
    svg.setAttribute('class', 'spark');
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    svg.setAttribute('preserveAspectRatio', 'none');
    // Colours go through `style`: SVG presentation attributes do not resolve CSS variables.
    const area = document.createElementNS(SVG_NS, 'path');
    area.style.fill = stroke;
    area.style.fillOpacity = '0.12';
    const line = document.createElementNS(SVG_NS, 'polyline');
    line.style.fill = 'none';
    line.style.stroke = stroke;
    line.setAttribute('stroke-width', '2');
    line.setAttribute('stroke-linejoin', 'round');
    line.setAttribute('vector-effect', 'non-scaling-stroke');
    const cross = document.createElementNS(SVG_NS, 'line');
    cross.setAttribute('y1', '0');
    cross.setAttribute('y2', String(H));
    cross.style.stroke = 'var(--ink-3)';
    cross.setAttribute('stroke-width', '1');
    cross.setAttribute('vector-effect', 'non-scaling-stroke');
    cross.style.display = 'none';
    svg.append(area, line, cross);

    let values: number[] = [];
    let lo = 0, hi = 1;
    const y = (v: number) => H - 1 - ((Math.min(v, hi) - lo) / (hi - lo || 1)) * (H - 4);

    function update(next: number[]) {
        values = next.slice(-HISTORY);
        if (values.length === 0) return;
        if (maxValue === 'auto') {
            const mn = Math.min(...values), mx = Math.max(...values), pad = Math.max(1, (mx - mn) * 0.2);
            lo = mn - pad; hi = mx + pad;
        } else {
            lo = 0; hi = maxValue;
        }
        // Newest point at the right edge; older points to the left, one slot per sample.
        const pts = values.map((v, i) => [W - (values.length - 1 - i) * (W / (HISTORY - 1)), y(v)]);
        line.setAttribute('points', pts.map((p) => p.join(',')).join(' '));
        area.setAttribute('d', `M${pts[0][0]},${H} L${pts.map((p) => p.join(',')).join(' L')} L${pts[pts.length - 1][0]},${H} Z`);
    }

    svg.addEventListener('mousemove', (e) => {
        if (values.length === 0) return;
        const rect = svg.getBoundingClientRect();
        const fromRight = Math.round(((rect.right - e.clientX) / rect.width) * (HISTORY - 1));
        const i = values.length - 1 - fromRight;
        if (i < 0) { cross.style.display = 'none'; tip().style.display = 'none'; return; }
        const cx = W - fromRight * (W / (HISTORY - 1));
        cross.setAttribute('x1', String(cx));
        cross.setAttribute('x2', String(cx));
        cross.style.display = '';
        tip().innerHTML = `<span class="k">${fromRight === 0 ? 'latest' : `${fromRight} ${unitAgo}${fromRight === 1 ? '' : 's'} ago`}</span>${format(values[i])}`;
        tip().style.display = 'block';
        tip().style.left = `${Math.min(e.clientX + 12, window.innerWidth - tip().offsetWidth - 8)}px`;
        tip().style.top = `${rect.top - tip().offsetHeight - 6}px`;
    });
    svg.addEventListener('mouseleave', () => { cross.style.display = 'none'; tip().style.display = 'none'; });
    return { el: svg, update };
}

