"""The video's room: 20 people a second walk into a 20 x 12 m room with one 2 m door. Then the arrivals stop.

    python room.py              fill it for five minutes, then measure it (saves out/room.npy, about 120 MB)
    python room.py 60           a quicker look: one minute
    python room.py empty        carry on from the end of out/room.npy with nobody new coming in

Nobody is told to panic. They all want the door, and when the way is blocked they keep trying (s_push = 1).
"""
import json
import sys
import time

import numpy as np

from model import OUT, Crowd

L, W, DOOR, PASSAGE = 20.0, 12.0, 2.0, 4.0; A, B = 0.5 * (W - DOOR), 0.5 * (W + DOOR); EVERY = 0.2
WALLS = [[0, 0, L, 0], [0, W, L, W], [0, 0, 0, W], [L, 0, L, A], [L, B, L, W], [L, A, L + PASSAGE, A], [L, B, L + PASSAGE, B]]


def room(seed=1):
    return Crowd(WALLS, (-0.5, L + PASSAGE + 0.5, -0.5, W + 0.5), door=(L + 0.3, 0.5 * W), most=20000, seed=seed, s_push=1.0)


def leave(c):
    """Take away everyone who has reached the end of the passage; how many was that?"""
    gone = c.alive[:c.n] & (c.x[:c.n] > L + PASSAGE - 0.5); c.alive[:c.n][gone] = False; return int(gone.sum())


def fill(seconds=300.0, arrivals=20.0):
    c = room(); waiting = 0.0; out = 0; t0 = time.time()
    for f in range(int(seconds / EVERY)):
        waiting += arrivals * EVERY
        while waiting >= 1:                                     # someone walks in wherever there's room at the back
            for _ in range(20):
                x, y = c.rng.uniform(0.3, 2.0), c.rng.uniform(0.3, W - 0.3)
                if c.free(x, y, 0.45):
                    c.add(x, y, vx=0.8); waiting -= 1; break
            else:
                break
        c.run(EVERY, dt=0.002); out += leave(c); c.record()
        if (f + 1) % int(20 / EVERY) == 0:
            print(f"{(f + 1) * EVERY:4.0f} s: {int(c.alive.sum()):5d} in the room, {out:5d} have left   ({time.time() - t0:.0f} s of computing)", flush=True)
    c.save("room", every=EVERY, seconds=seconds, left=out)


def empty():
    about = json.loads((OUT / "room.json").read_text()); last = np.load(OUT / "room.npy", mmap_mode="r")[-1]
    c = room(about["seed"]); c.n = n = len(last); here = ~np.isnan(last[:, 0]); c.alive[:n] = here
    for a, k in ((c.x, 0), (c.y, 1), (c.vx, 2), (c.vy, 3)):
        a[:n] = np.where(here, last[:, k], 0.0)
    c.record(); t = 0.0
    while c.alive.any() and t < 600:
        c.run(EVERY, dt=0.002); leave(c); c.record(); t += EVERY
    c.save("empty", every=EVERY, seconds=t); print(f"{here.sum()} people were out after {t:.0f} s")


def measure(since=150.0):
    """Who is squeezed hardest, and where? Once a second, from 150 s on."""
    about = json.loads((OUT / "room.json").read_text()); rec = np.load(OUT / "room.npy", mmap_mode="r")
    if about["seconds"] <= since:
        print(f"(the squeeze is measured from {since:.0f} s on: run it for longer to see it)"); return
    P = np.concatenate([q[~np.isnan(q[:, 0]) & (q[:, 0] < L)] for q in (np.asarray(rec[k]) for k in range(int(since / EVERY), len(rec), int(round(1 / EVERY))))])
    x, y, f = P[:, 0], P[:, 1], P[:, 4]
    front = np.where((y < A) | (y > B), L - x, np.minimum(np.hypot(L - x, y - A), np.hypot(L - x, y - B)))      # the end wall, or the door's corners
    wall = np.minimum.reduce([y, W - y, front]) < 0.6; hardest = f >= np.percentile(f, 99)
    door = [np.sum((np.abs(q[:, 0] - (L - 1)) < 1) & (np.abs(q[:, 1] - 0.5 * W) < 1)) / 4 for q in (np.asarray(rec[k]) for k in range(int(since / EVERY), len(rec), 5))]
    print(f"\nFrom {since:.0f} s on:\n  in front of the door: {np.mean(door):.1f} people per square metre"
          f"\n  squeezed harder than they can push back (250 N): {100 * np.mean(f > 250):.0f}% of people"
          f"\n  the middle person's squeeze: {np.median(f):.0f} N; the hardest 1% start at {np.percentile(f, 99):.0f} N"
          f"\n  of those hardest squeezes, {100 * wall[hardest].mean():.0f}% are within 0.6 m of a wall, where {100 * wall.mean():.0f}% of people stand")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["empty"]:
        empty()
    else:
        if a != ["measure"]:
            fill(float(a[0]) if a else 300.0)
        measure()
