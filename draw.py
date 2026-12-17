"""See a run from above: everyone as a circle, and every hard push between two people as an orange line.

    python draw.py room 200          out/room_200s.png, the room at 200 seconds
    python draw.py room film         out/room.gif, the whole run, sped up

Works for anything in out/: room, empty, gap.
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import EllipseCollection, LineCollection

from model import OUT

DARK, GREY, ORANGE = "#0d1117", "#8f9499", "#ff8c2b"


def pushes(x, y, r, k, least=250.0):
    """Pairs of people pressed together harder than `least` newtons (about 25 kg), and how hard."""
    o = np.argsort(x); x, y, r = x[o], y[o], r[o]; S, F = [], []
    for step in range(1, len(x)):
        dx = x[step:] - x[:-step]
        if dx.min() > 2 * r.max():
            break
        f = k * (r[step:] + r[:-step] - np.hypot(dx, y[step:] - y[:-step])); i = np.where(f > least)[0]
        S += [((x[a], y[a]), (x[a + step], y[a + step])) for a in i]; F += f[i].tolist()
    return S, np.array(F)


def main(name, when):
    rec = np.load(OUT / f"{name}.npy", mmap_mode="r"); about = json.loads((OUT / f"{name}.json").read_text())
    R, walls, k = np.array(about["radius"]), np.array(about["walls"]), about["values"]["k"]
    w, h = np.ptp(walls[:, [0, 2]]) + 1, np.ptp(walls[:, [1, 3]]) + 1
    fig = plt.figure(figsize=(12, 12 * h / w), facecolor=DARK); ax = fig.add_axes([0, 0, 1, 1]); ax.set_facecolor(DARK); ax.axis("off")
    ax.set_xlim(walls[:, [0, 2]].min() - 0.5, walls[:, [0, 2]].max() + 0.5); ax.set_ylim(walls[:, [1, 3]].min() - 0.5, walls[:, [1, 3]].max() + 0.5)
    ax.add_collection(LineCollection([((a, b), (c, d)) for a, b, c, d in walls], colors="white", lw=1.5))

    def show(i):
        for old in list(ax.collections)[1:]:
            old.remove()
        q = np.asarray(rec[i]); ok = ~np.isnan(q[:, 0]); x, y, r = q[ok, 0].astype(float), q[ok, 1].astype(float), R[ok]
        ax.add_collection(EllipseCollection(2 * r, 2 * r, np.zeros(len(r)), units="xy", offsets=np.c_[x, y], transOffset=ax.transData, facecolors=GREY, alpha=0.45))
        if len(x) > 1:
            S, F = pushes(x, y, r, k); ax.add_collection(LineCollection(S, colors=ORANGE, lw=np.clip(F / 400, 0.6, 5) if len(F) else 1, capstyle="round"))

    if when == "film":
        step = max(1, len(rec) // 150); FuncAnimation(fig, show, range(0, len(rec), step)).save(OUT / f"{name}.gif", PillowWriter(12), dpi=60); print("saved", OUT / f"{name}.gif")
    else:
        i = min(int(float(when) / about["every"]), len(rec) - 1); show(i); p = OUT / f"{name}_{when}s.png"; fig.savefig(p, dpi=120, facecolor=DARK); print("saved", p)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
