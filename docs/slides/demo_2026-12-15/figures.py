# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib>=3.8", "pillow>=10"]
# ///
"""Figures for the 2026-12-15 demo deck: the system diagram, the screenshots with English labels, SplatVisor's
verbs and the capacity chart. Every number is typed in below beside the LOG.md entry it comes from.

    cd docs/slides/demo_2026-12-15
    uv run figures.py                                                       # writes figures/*.png

splatserve-demo.pptx is committed, so anyone can edit it in PowerPoint or Google Slides and paste a new figure over
the old one. Rebuilding the whole deck from deck.yaml needs deckgen.py and the template of the deck-style Claude Code
skill, which are not in this repository; with that skill, its deckgen.py builds deck.yaml and render.py previews it.

screens/ holds the screenshots of the 2026-12-12 functional check (PR #38's pages on the real servers).
"""
from pathlib import Path

import matplotlib
matplotlib.use("agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image

HERE = Path(__file__).resolve().parent
SCREENS, OUT = HERE / "screens", HERE / "figures"

NAVY, DEEP, TEAL, RUST = "#31394D", "#002F4A", "#009384", "#B85741"
PALE, BEIGE, TAN, INK2, GRID = "#D0F6FF", "#EDE3DA", "#D9C4B1", "#626B73", "#E4E3DF"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "text.color": NAVY,
                     "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
W, H = 12, 12 / 2.41


def box(ax, x0, y0, x1, y1, face, edge=None, lw=1.2, ls="-", r=0.08):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=face, ec=edge or face, lw=lw, ls=ls))


def arrow(ax, a, b, color=NAVY, both=False, rad=0.0, lw=1.8):
    ax.annotate("", b, a, arrowprops=dict(arrowstyle="<|-|>" if both else "-|>", color=color, lw=lw,
                                          shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}"))


def canvas(w=W, h=H):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def system():
    fig, ax = canvas()
    box(ax, 0.1, 0.25, 2.95, 4.8, "white", NAVY, ls=(0, (4, 3)))
    ax.text(0.25, 4.45, "Laptops, Chrome", fontsize=13, weight="bold")
    for y, title, sub in [(3.1, "Laptop B: user page", "StreamSplat"),
                          (1.85, "Laptop C: user page", "StreamVGGT or CUT3R"),
                          (0.6, "Laptop A: monitor", "on the projector")]:
        box(ax, 0.25, y, 2.8, y + 1.0, PALE if "user" in title else BEIGE)
        ax.text(0.4, y + 0.65, title, fontsize=12.5, weight="bold")
        ax.text(0.4, y + 0.28, sub, fontsize=11.5)

    box(ax, 3.1, 0.25, 5.05, 4.8, "white", INK2, lw=1, ls=(0, (2, 3)))
    ax.text(4.07, 4.4, "ssh -L tunnels,\nports 8765-8768", ha="center", va="center", fontsize=11, color=INK2,
            linespacing=1.4)
    for y, above, below, color in [(3.6, "1 keyframe per second", "3D update back", NAVY),
                                   (2.35, "", "", NAVY),
                                   (1.1, "verbs, with the token", "every user's result", RUST)]:
        arrow(ax, (2.8, y), (5.2, y), both=True, color=color)
        ax.text(4.07, y + 0.2, above, fontsize=10.5, ha="center")
        ax.text(4.07, y - 0.3, below, fontsize=10.5, ha="center")

    box(ax, 5.2, 0.25, 11.9, 4.8, "white", NAVY, lw=1.6)
    ax.text(5.4, 4.45, "GPU server: one RTX 6000 Ada", fontsize=13, weight="bold")
    ax.text(11.7, 4.45, "one container per server", fontsize=11, color=INK2, ha="right")
    for x, y, name, sub in [(5.4, 3.05, "StreamSplat", "port 8765, serves the pages"),
                            (8.65, 3.05, "StreamVGGT", "port 8766"),
                            (5.4, 1.55, "StreamSplat B", "port 8768, migration target"),
                            (8.65, 1.55, "CUT3R", "port 8767")]:
        box(ax, x, y, x + 3.05, y + 1.1, "white", TEAL, lw=1.4)
        ax.text(x + 0.15, y + 0.82, name, fontsize=12.5, weight="bold")
        ax.text(x + 0.15, y + 0.55, sub, fontsize=10.5, color=INK2)
        for i in range(2):
            box(ax, x + 0.15 + i * 0.95, y + 0.1, x + 0.95 + i * 0.95, y + 0.38, PALE, r=0.05)
            ax.text(x + 0.55 + i * 0.95, y + 0.24, f"user {i}", fontsize=10, ha="center", va="center")
        ax.text(x + 2.1, y + 0.24, "sessions", fontsize=10, color=INK2, va="center")
    arrow(ax, (6.95, 3.05), (6.95, 2.65), color=RUST, lw=2.2)
    ax.text(7.1, 2.85, "migrate a session", fontsize=10.5, va="center")
    ax.text(5.4, 1.17, "SplatVisor per session: profile, pause, suspend, snapshot, migrate, evict", fontsize=11)
    ax.text(5.4, 0.87, "per process: hibernate and wake, preempt a batch job", fontsize=11)
    box(ax, 5.4, 0.38, 11.7, 0.68, NAVY, r=0.05)
    ax.text(8.55, 0.53, "one GPU, shared by every server process", fontsize=11.5, color="white",
            ha="center", va="center", weight="bold")
    fig.savefig(OUT / "system.png", dpi=200)


def labelled(ax, img, labels):
    ax.imshow(img)
    ax.axis("off")
    for x, y, text, *to in labels:  # an optional target draws an arrow from the label to it
        ax.annotate(text, to[0] if to else (x, y), (x, y), fontsize=11, color="white", weight="bold", ha="center",
                    va="center", bbox=dict(boxstyle="round,pad=0.35", fc=RUST, ec="white", lw=1.2),
                    arrowprops=dict(arrowstyle="-|>", color=RUST, lw=2.2) if to else None)


def audience():
    fig = plt.figure(figsize=(W, H))
    user = Image.open(SCREENS / "user-streamsplat.jpg")
    monitor = Image.open(SCREENS / "monitor.jpg")
    for i, (img, labels, caption) in enumerate([
        (user, [(400, 300, "the 3D scene, drag to turn"), (1060, 215, "camera in"),
                (1000, 520, "session state, S / M / L")], "User page: one per laptop"),
        (monitor, [(440, 230, "every user's live result"), (640, 440, "SplatVisor verbs", (880, 318)),
                   (560, 640, "GPU memory and load", (880, 640))], "Monitor: on the projector"),
    ]):
        ax = fig.add_axes([0.005 + i * 0.5, 0.2, 0.49, 0.79])
        labelled(ax, img, labels)
        fig.text(0.25 + i * 0.5, 0.135, caption, fontsize=14, weight="bold", ha="center", va="center")
    fig.text(0.5, 0.012, "Screenshots from the 2026-12-12 functional check; the numbers on them are not measurements.",
             fontsize=10.5, color=INK2, ha="center", va="bottom")
    fig.savefig(OUT / "audience.png", dpi=200)


MODELS = [
    ("user-streamsplat.jpg", "StreamSplat, port 8765",
     ["3D Gaussians; released code, full precision:", "keyframe PSNR 37.76 dB, paper 37.83 *"]),  # LOG G8
    # LOG G37 timed StreamVGGT with the camera and point heads only; the server also runs the depth head, so no time.
    ("user-streamvggt.jpg", "StreamVGGT, port 8766",
     ["point map; keeps frame 0 and the last 9", "speed in the server not measured yet"]),
    ("user-cut3r.jpg", "CUT3R, port 8767",
     ["point map; carries a recurrent state", "speed not measured yet"]),  # LOG G38: stopped at its bug checks
]


def models():
    w, h = 12, 12 / 3.04
    fig = plt.figure(figsize=(w, h))
    for i, (shot, name, lines) in enumerate(MODELS):
        crop = Image.open(SCREENS / shot).crop((21, 111, 857, 548))
        ax = fig.add_axes([0.01 + i * 0.33, 0.47, 0.315, 0.5])
        ax.imshow(crop)
        ax.axis("off")
        cx = 0.01 + i * 0.33 + 0.1575
        fig.text(cx, 0.38, name, fontsize=13.5, weight="bold", ha="center", va="center")
        for j, line in enumerate(lines):
            fig.text(cx, 0.28 - j * 0.085, line, fontsize=11.5, ha="center", va="center")
    fig.text(0.5, 0.015, "* DAVIS 2017 val, the authors' metric, RTX 6000 Ada before the 2026-12-09 driver update; port 8765 "
             "runs a faster bf16 setting, not this one.\nPictures: the 2026-12-12 functional check on the same street clip, "
             "not measurements.", fontsize=10, color=INK2, ha="center", va="bottom", linespacing=1.5)
    fig.savefig(OUT / "models.png", dpi=200)


VERBS = [
    ("profile S / M / L", "vGPU profile, resize", "a keyframe every 2 / 1 / 0.5 s", "", ""),
    ("pause / resume", "pause", "no keyframes; the state stays on the GPU", "", ""),
    ("suspend / resume", "suspend to RAM", "the session's state moves to host memory",
     "reply within 47 ms;", "next result within 0.93 s"),  # LOG G39 A1
    ("overcommit", "overcommit", "a user who does not fit waits in a queue", "", ""),
    ("snapshot / restore", "VM snapshot", "save the state; load it into any user", "", ""),
    ("evict", "destroy", "close the session", "", ""),
    ("migrate", "live migration", "move a session to another server", "58-128 ms,", "no keyframe lost"),  # LOG G39 B
    ("hibernate / wake", "suspend the whole VM", "the whole server process leaves the GPU",
     "off in 1.0-1.1 s,", "back in 0.63-0.70 s"),  # LOG G39 A2
    ("preempt", "spot instance", "a batch job runs only while nobody is served",
     "new user's first result 3.07 s *", "users' p95 60 ms *"),  # LOG G40, C2E; C0 in the caption
]


def verbs():
    fig, ax = canvas()
    cols = [(0.15, "Verb"), (2.35, "VM analogue"), (4.75, "What happens"), (8.7, "Measured cost")]
    top, row = 4.72, 0.405
    box(ax, 0.05, top - 0.2, 11.95, top + 0.22, NAVY, r=0.04)
    for x, head in cols:
        ax.text(x, top, head, fontsize=12.5, weight="bold", color="white", va="center")
    for i, (verb, vm, what, m1, m2) in enumerate(VERBS):
        y = top - 0.42 - i * row
        if i in (7, 8):
            box(ax, 0.05, y - row / 2 + 0.02, 11.95, y + row / 2 - 0.02, BEIGE, r=0.03)
        else:
            ax.plot([0.05, 11.95], [y - row / 2, y - row / 2], color=GRID, lw=0.8)
        ax.text(cols[0][0], y, verb, fontsize=12, weight="bold", va="center")
        ax.text(cols[1][0], y, vm, fontsize=12, va="center")
        ax.text(cols[2][0], y, what, fontsize=12, va="center")
        if m1:
            ax.text(cols[3][0], y + 0.09, m1, fontsize=11, va="center", color=DEEP)
            ax.text(cols[3][0], y - 0.1, m2, fontsize=11, va="center", color=DEEP)
        else:
            ax.text(cols[3][0], y, "works, not measured", fontsize=11, va="center", color=INK2)
    ax.text(0.15, 0.64, "Beige rows act on the whole server process; the others act on one session.", fontsize=10.5,
            color=INK2, va="center")
    ax.text(0.15, 0.41, "* Without the batch job: a new user's first result after 1.65 s, users' p95 58 ms.",
            fontsize=10.5, color=INK2, va="center")  # LOG G40 C0
    ax.text(0.15, 0.18, "Measured on one RTX 6000 Ada, driver 595.91.07, live-server defaults, 1 keyframe per second "
            "per user, users on the same machine.", fontsize=10.5, color=INK2, va="center")
    fig.savefig(OUT / "verbs.png", dpi=200)


CAPACITY = [  # what was measured before the driver update; what holds after it, and its colour
    ("Released code, one update at a time", 4, "not re-run", INK2),  # LOG G15 serial
    ("Less work per update (cache, bf16, graphs)", 10, "fails, both repeats", RUST),  # LOG G15 fast; G36
    ("+ depth model in bf16", 14, "fails, both repeats", RUST),  # LOG G16 depthbf16; G36
    ("+ pinned frames, smaller depth model", 23, "cannot pass \u2021", RUST),  # LOG G23 vits; G36 22.41 updates/s
    ("Live server, real WebSocket users \u2020", 20, "this card was not updated", INK2),  # LOG G34
]


def capacity():
    fig = plt.figure(figsize=(11, 11 / 3.04))
    ax = fig.add_axes([0.37, 0.3, 0.37, 0.5])
    rows = CAPACITY[::-1]
    ax.barh(range(len(rows)), [r[1] for r in rows], height=0.62, color=TEAL, edgecolor="white", linewidth=2)
    side = ax.get_yaxis_transform()
    for i, (_, n, after, color) in enumerate(rows):
        ax.text(n - 0.35, i, str(n), ha="right", va="center", color="white", fontsize=13, weight="bold")
        ax.text(1.04, i, after, transform=side, va="center", fontsize=12, color=color,
                weight="bold" if color == RUST else "normal")
    ax.text(0, 1.06, "Users served before the\n2026-12-09 driver update (595.91.07)",
            transform=ax.transAxes, fontsize=12, weight="bold", color=NAVY, va="bottom", linespacing=1.3)
    ax.text(1.04, 1.06, "After it\n(595.112.07)", transform=ax.transAxes, fontsize=12, weight="bold", color=NAVY,
            va="bottom", linespacing=1.3)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=12, color=NAVY)
    ax.set_xlim(0, 25)
    ax.set_xticks([0, 5, 10, 15, 20, 25])
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", labelsize=11)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    fig.text(0.01, 0.015,
             "Pass: worst user's p95 within 1 s, every keyframe served, both repeats; one RTX 6000 Ada, 1 keyframe per "
             "second per user.\nRows 1-4: users simulated inside the server, results not streamed back, latency "
             "timed inside the server.\n\u2020 WebSocket users on the same machine, JPEG in and results out; latency "
             "from the JPEG's arrival to the user's reply; a second RTX 6000 Ada.\n\u2021 After the update this setting runs 22.4 updates/s with one user back to back; "
             "23 users need 23.",
             fontsize=9.5, color=INK2, va="bottom", linespacing=1.45)
    fig.savefig(OUT / "capacity.png", dpi=200)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for make in (system, audience, models, verbs, capacity):
        make()
