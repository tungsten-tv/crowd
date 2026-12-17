"""Does our crowd behave like real people? Four experiments with real volunteers, repeated with the model.

    python experiments.py            all four, with a table at the end (under a minute)
    python experiments.py gap        one of them: gap, push, ring or gate

Every experiment uses the same values (model.VALUES), except where a line says otherwise.
"""
import sys

import numpy as np

from model import Crowd

# How fast 60 people get through a gap, in people per second per metre of width (Seyfried et al. 2009, Table 2).
GAP = {0.8: 1.61, 0.9: 1.86, 1.0: 1.90, 1.1: 1.93, 1.2: 1.97}
# How fast a push runs along a row of 20 standing people: base + 0.003 x the push in N s (Feldmann et al. 2025).
PUSH = {"touching": (0.284, 2.256), "an elbow apart": (0.38, 1.464)}
# How fast waves of stopping move back round a 26.5 m ring, by the number of people in it (Ziemer et al. 2016).
RING = {52: -0.50, 59: -0.32}
# People per square metre in front of a 0.5 m gate, by (corridor width, people): told to hurry, and told there's no rush
# (Adrian et al. 2020, read off their Fig. 5).
GATE = {(1.2, 63): (5.9, 2.3), (2.3, 42): (7.6, 3.1), (3.4, 67): (7.4, 4.5), (4.5, 42): (8.2, 4.5), (5.6, 75): (7.8, 4.2)}


def corridor(W, E, width, length):
    """A room W wide and E long, ending in a gap of this width and length. Returns its walls."""
    a, b = 0.5 * (W - width), 0.5 * (W + width)
    return [[0, 0, E, 0], [0, W, E, W], [0, 0, 0, W], [E, 0, E, a], [E, b, E, W], [E, a, E + length, a], [E, b, E + length, b]]


def scatter(c, n, x0, x1, y0, y1, apart, seed):
    rng = np.random.default_rng(seed); tries = 0
    while c.n < n and tries < 100000:
        tries += 1; x, y = rng.uniform(x0, x1), rng.uniform(y0, y1)
        if c.free(x, y, apart):
            c.add(x, y)


def gap(width, n=60, seed=1, record=False):
    """60 people start 3 m before a gap 2.8 m long. People per second per metre, from the first through to the last."""
    W, E, length = 4.0, 6.0, 2.8; half = n / 3.3 / W / 2
    c = Crowd(corridor(W, E, width, length), (-0.5, E + length + 3, -0.5, W + 0.5), door=(E + 0.2, 0.5 * W), most=n, seed=seed)
    scatter(c, n, E - 3 - half, E - 3 + half, 0.25, W - 0.25, 0.42, seed)
    through = np.full(n, np.nan); t = 0.0
    while np.isnan(through).any() and t < 120:
        if record:
            c.record()
        c.run(0.05); t += 0.05; through[np.isnan(through) & (c.x[:n] > E + 0.5 * length)] = t
    if record:
        c.save("gap", every=0.05)
    return (n - 1) / (np.nanmax(through) - np.nanmin(through)) / width


def push(spacing, strength, n=20, seed=1):
    """Push the last person in a row of 20 and time how fast the push runs to the front (m/s). Here bodies are 0.284 m
    deep, chest to back, and nobody is trying to walk."""
    c = Crowd([], (-1.0, 2.5 + n * spacing, -1.0, 1.0), most=n, seed=seed, r=0.142, r_sd=0.0, alpha=0.0)
    c.v0[:] = 0.0; start = 0.35 + np.arange(n) * spacing; moved = np.full(n, np.nan)
    for x in start:
        c.add(x, 0.0)
    for f in range(400):
        if f < 20:
            c.vx[0] += strength / 20 / c.m[0]                   # the push, spread over 0.2 s
        c.run(0.01, dt=0.0005); moved[np.isnan(moved) & (c.x[:n] - start > 0.02)] = (f + 1) * 0.01
    ok = ~np.isnan(moved); return np.polyfit(moved[ok], start[ok], 1)[0] if ok.sum() > 2 else np.nan


def ring(n, seconds=400.0, warm=100.0, seed=1):
    """People walking round in single file, nobody told to stop. How fast do the jams move (m/s; minus: backwards)?
    Single file, people keep a longer gap: T = 1 s."""
    L, bins = 26.5, 53; rng = np.random.default_rng(seed)
    c = Crowd([[0, 0, L, 0], [0, 0.6, L, 0.6]], (0, L, 0.0, 0.6), ring=L, most=n, seed=seed, T=1.0, r=0.142, r_sd=0.0)
    for x in np.sort((np.arange(n) * L / n + rng.normal(0, 0.01, n)) % L):
        c.add(x, 0.3)
    c.run(warm); every = 0.1; frames = int((seconds - warm) / every); speed = np.zeros((bins, frames)); count = np.zeros_like(speed); still = 0.0
    for f in range(frames):
        c.run(every); b = (c.x[:n] / (L / bins)).astype(int) % bins
        np.add.at(speed[:, f], b, c.vx[:n]); np.add.at(count[:, f], b, 1); still += np.mean(np.abs(c.vx[:n]) < 0.05) / frames
    K = np.where(count > 0, speed / np.maximum(count, 1), np.nan); K = np.nan_to_num(K - np.nanmean(K)); found = []
    for shift in (2, 4, 6, 8):                                  # the same pattern, a little further back, a little later
        B = np.roll(K, shift, axis=0); match = []
        for lag in range(600):
            a, b = K[:, :frames - lag], B[:, lag:]; match.append((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))
        if np.argmax(match) > 0 and max(match) > 0.2:
            found.append(-shift * (L / bins) / (np.argmax(match) * every))
    return (float(np.median(found)) if found else np.nan), still


def gate(w, n, hurry, seed=1):
    """People per square metre in front of a 0.5 m gate, 5 to 10 seconds after they start."""
    G = n / (3.0 * w) + 1.0
    c = Crowd(corridor(w, G, 0.5, 0.6), (-0.5, G + 3.6, -0.5, w + 0.5), door=(G + 0.2, 0.5 * w), most=n, seed=seed, s_push=1.0 if hurry else 0.0)
    scatter(c, n, 0.3, G - 0.3, 0.25, w - 0.25, 0.5, seed); c.run(5.0); seen = []
    for _ in range(50):
        c.run(0.1); seen.append(np.sum((c.x[:n] > G - 0.8) & (c.x[:n] < G) & (np.abs(c.y[:n] - 0.5 * w) < 0.4)) / 0.64)
    return float(np.mean(seen))


def table(title, rows):
    print(f"\n{title}\n  {'':34}{'real people':>12}{'ours':>8}")
    for name, real, ours in rows:
        print(f"  {name:34}{real:12.2f}{ours:8.2f}", flush=True)
    print(f"  typical miss: {100 * np.sqrt(np.mean([((o - r) / r) ** 2 for _, r, o in rows])):.0f}%")


def main(which):
    if "gap" in which:
        gap(1.0, record=True)                                   # out/gap.npy, to draw
        table("Through a gap (people per second, per metre of width; the mean of 3 runs)",
              [(f"{b} m wide", real, np.mean([gap(b, seed=s) for s in (1, 2, 3)])) for b, real in GAP.items()])
    if "push" in which:
        table("A push along a row of 20 (m/s)", [(f"{name}, push of {J} N s", base + 0.003 * J, push(d, J))
                                                  for J in (75, 150, 250) for name, (d, base) in PUSH.items()])
    if "ring" in which:
        R = {n: ring(n) for n in RING}
        table("Jams moving back round a ring (m/s)", [(f"{n} people", real, R[n][0]) for n, real in RING.items()])
        print("  share of people standing still: " + ", ".join(f"{100 * R[n][1]:.0f}% of {n}" for n in RING))
    if "gate" in which:
        for hurry in (True, False):
            table(f"In front of a 0.5 m gate, {'told to hurry' if hurry else 'told there is no rush'} (people per square metre; 3 runs)",
                  [(f"{w} m corridor, {n} people", real[0 if hurry else 1], np.mean([gate(w, n, hurry, s) for s in (1, 2, 3)])) for (w, n), real in GATE.items()])


if __name__ == "__main__":
    main(sys.argv[1:] or ["gap", "push", "ring", "gate"])
