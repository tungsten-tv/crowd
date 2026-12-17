"""The crowd: how each person walks, and what happens when bodies touch.

Two layers, worked out again 500 times a second for every person in a full room (200 in the small experiments).

1. What a person wants. Walk towards the door at your own preferred speed, keep a gap to whoever is in the way, never
   walk backwards. If `s_push` is above 0, keep trying to move forward at that speed even when the way is blocked.
   (The idea is the Collision-Free Speed model: Tordeux, Chraibi & Seyfried 2016.)

2. What bodies do. People are soft discs. When two overlap they push each other apart, equally and in opposite
   directions, with some damping and friction (after Helbing, Farkas & Vicsek 2000). Legs push back, but only up to
   `F_leg`: a smaller push is held, a bigger one moves you.

       push from others  F = sum over contacts of (k * overlap + c * closing speed) + friction + walls
       push from legs    G = m * (wanted velocity - velocity) / tau - F, never more than F_leg
       m * dv/dt = F + G

Nobody in here panics, and nobody can push harder than `F_leg`. Units: metres, seconds, kilograms, newtons
(10 newtons is about the weight of 1 kg).
"""
import json
import math
import pathlib

import numpy as np
from numba import njit

OUT = pathlib.Path(__file__).resolve().parent / "out"

# The values used in the video. "Fitted" means we chose it so the model matches real experiments (see experiments.py).
VALUES = dict(
    v0=1.34, v0_sd=0.26,        # preferred walking speed and its spread (Weidmann 1993)
    T=0.4,                      # the time gap people keep to whoever is ahead (fitted)
    lat=0.4,                    # how much two people must overlap sideways to block each other: shoulders turn (fitted)
    a_n=8.0, D_n=0.1,           # steering away from other people, and from how far (JuPedSim's defaults)
    a_w=5.0, D_w=0.02,          # the same for walls
    alpha=0.1, beta=5.0,        # small random changes of speed, and how long they last (fitted)
    s_push=0.0,                 # the speed people keep trying for when blocked: 0 calm, 1 in the video's room
    tau=0.5,                    # how quickly legs change your speed
    F_leg=250.0,                # the most your legs can push: like leaning your weight 36 cm off balance (fitted)
    crush=1.0,                  # squeezed harder than crush * F_leg, a person stops pushing and only braces
    k=40000.0, c=300.0,         # how stiff a body is, and how much it damps a push (fitted)
    kappa=240000.0, mu=0.15,    # friction between bodies, never above mu times the push (fitted)
    r=0.17, r_sd=0.01,          # body radius. Real people are wider across the shoulders: see the README's limits
    m=70.0, m_sd=10.0,          # mass
)
ORDER = ["T", "a_n", "D_n", "a_w", "D_w", "alpha", "beta", "tau", "F_leg", "k", "c", "kappa", "lat", "mu", "crush"]


@njit(cache=True)
def _seed(s):
    np.random.seed(s)


@njit(cache=True)
def advance(x, y, vx, vy, eps, v0, r, m, push, alive, n, steps, dt, P, walls, LX, goal, gx0, gy0, box, total, felt):
    """Move the first n people forward by `steps` steps of dt. LX > 0: a ring of that length (the x axis wraps round)."""
    T, a_n, D_n, a_w, D_w, alpha, beta, tau, F_leg, k, c, kappa, lat, mu, crush = (
        P[0], P[1], P[2], P[3], P[4], P[5], P[6], P[7], P[8], P[9], P[10], P[11], P[12], P[13], P[14])
    cell = 1.0                                                  # a 1 m grid, so each person only looks at those nearby
    if LX > 0:
        ncx = max(int(LX / cell), 3); cw = LX / ncx; x0 = 0.0
    else:
        x0 = box[0]; ncx = max(int((box[1] - box[0]) / cell) + 1, 3); cw = cell
    y0 = box[2]; ncy = max(int((box[3] - box[2]) / cell) + 1, 1)
    head = np.empty(ncx * ncy, np.int64); nxt = np.empty(n, np.int64)
    Fx = np.zeros(n); Fy = np.zeros(n); ux = np.zeros(n); uy = np.zeros(n); now = np.zeros(n)
    for step in range(steps):
        head[:] = -1
        for i in range(n):
            if alive[i]:
                cx = min(max(int((x[i] - x0) / cw), 0), ncx - 1) if LX <= 0 else int(x[i] / cw) % ncx
                cy = min(max(int((y[i] - y0) / cell), 0), ncy - 1)
                ci = cy * ncx + cx; nxt[i] = head[ci]; head[ci] = i
        for i in range(n):
            Fx[i] = 0.0; Fy[i] = 0.0
            if step > 0:
                felt[i] = now[i]                                # the squeeze each person felt a step ago
            now[i] = 0.0
        for i in range(n):
            if not alive[i]:
                continue
            # the way to go: straight on, or to the door and then straight on
            if not goal or x[i] >= gx0:
                ex = 1.0; ey = 0.0
            else:
                gx = gx0 - x[i]; gy = gy0 - y[i]; gl = math.sqrt(gx * gx + gy * gy) + 1e-9
                ex = gx / gl; ey = gy / gl
            # steer a little away from people and walls
            dx_ = ex; dy_ = ey
            cx = min(max(int((x[i] - x0) / cw), 0), ncx - 1) if LX <= 0 else int(x[i] / cw) % ncx
            cy = min(max(int((y[i] - y0) / cell), 0), ncy - 1)
            for ddy in range(-1, 2):
                cyy = cy + ddy
                if cyy < 0 or cyy >= ncy:
                    continue
                for ddx in range(-1, 2):
                    cxx = cx + ddx
                    if LX > 0:
                        cxx = cxx % ncx
                    elif cxx < 0 or cxx >= ncx:
                        continue
                    j = head[cyy * ncx + cxx]
                    while j >= 0:
                        if j != i:
                            qx = x[i] - x[j]
                            if LX > 0:
                                qx -= LX * math.floor(qx / LX + 0.5)
                            qy = y[i] - y[j]; d = math.sqrt(qx * qx + qy * qy)
                            if 1e-9 < d < 1.0:
                                w = a_n * math.exp((r[i] + r[j] - d) / D_n)
                                dx_ += w * qx / d; dy_ += w * qy / d
                        j = nxt[j]
            for wi in range(walls.shape[0]):
                X1 = walls[wi, 0]; Y1 = walls[wi, 1]; sx = walls[wi, 2] - X1; sy = walls[wi, 3] - Y1
                tt = min(max(((x[i] - X1) * sx + (y[i] - Y1) * sy) / (sx * sx + sy * sy), 0.0), 1.0)
                qx = x[i] - (X1 + tt * sx); qy = y[i] - (Y1 + tt * sy); dw = math.sqrt(qx * qx + qy * qy)
                if 1e-9 < dw < 0.6:
                    w = a_w * math.exp((r[i] - dw) / D_w)
                    dx_ += w * qx / dw; dy_ += w * qy / dw
            dl = math.sqrt(dx_ * dx_ + dy_ * dy_) + 1e-12
            hx = dx_ / dl; hy = dy_ / dl
            # the free gap that way, and the pushes from everyone touching
            gap = 1e9
            for ddy in range(-1, 2):
                cyy = cy + ddy
                if cyy < 0 or cyy >= ncy:
                    continue
                for ddx in range(-1, 2):
                    cxx = cx + ddx
                    if LX > 0:
                        cxx = cxx % ncx
                    elif cxx < 0 or cxx >= ncx:
                        continue
                    j = head[cyy * ncx + cxx]
                    while j >= 0:
                        if j != i:
                            qx = x[j] - x[i]
                            if LX > 0:
                                qx -= LX * math.floor(qx / LX + 0.5)
                            qy = y[j] - y[i]; d = math.sqrt(qx * qx + qy * qy); rr = r[i] + r[j]
                            ahead = qx * hx + qy * hy; side = abs(qx * hy - qy * hx)
                            if ahead > 0 and side < lat * rr:
                                g = ahead - math.sqrt(rr * rr - side * side)
                                if g < gap:
                                    gap = g
                            if 1e-9 < d < rr and j > i:          # each contact once, equal and opposite
                                nx = -qx / d; ny = -qy / d; overlap = rr - d
                                dvx = vx[j] - vx[i]; dvy = vy[j] - vy[i]
                                vn = dvx * nx + dvy * ny
                                fn = k * overlap + c * vn
                                if fn < 0.0:
                                    fn = 0.0
                                tx = -ny; ty = nx; vt = dvx * tx + dvy * ty
                                ft = kappa * overlap * vt
                                mr = m[i] * m[j] / (m[i] + m[j])
                                most = min(mu * fn, 0.5 * mr * abs(vt) / dt)      # friction can slow a slide, not reverse it
                                if abs(ft) > most:
                                    ft = most if ft > 0 else -most
                                fx = fn * nx + ft * tx; fy = fn * ny + ft * ty
                                Fx[i] += fx; Fy[i] += fy; Fx[j] -= fx; Fy[j] -= fy
                                total[i] += fn; total[j] += fn; now[i] += fn; now[j] += fn
                        j = nxt[j]
            for wi in range(walls.shape[0]):
                X1 = walls[wi, 0]; Y1 = walls[wi, 1]; sx = walls[wi, 2] - X1; sy = walls[wi, 3] - Y1
                tt = min(max(((x[i] - X1) * sx + (y[i] - Y1) * sy) / (sx * sx + sy * sy), 0.0), 1.0)
                qx = x[i] - (X1 + tt * sx); qy = y[i] - (Y1 + tt * sy); dw = math.sqrt(qx * qx + qy * qy)
                if 1e-9 < dw < r[i]:
                    nx = qx / dw; ny = qy / dw; overlap = r[i] - dw
                    vn = -(vx[i] * nx + vy[i] * ny)
                    fn = k * overlap + c * vn
                    if fn < 0.0:
                        fn = 0.0
                    tx = -ny; ty = nx; vt = vx[i] * tx + vy[i] * ty
                    ft = kappa * overlap * vt
                    most = min(mu * fn, 0.5 * m[i] * abs(vt) / dt)
                    if abs(ft) > most:
                        ft = most if ft > 0 else -most
                    Fx[i] += fn * nx - ft * tx; Fy[i] += fn * ny - ft * ty
                    total[i] += fn; now[i] += fn
            # the speed they choose: slower when the gap is small, never backwards
            s = gap / T
            if s > v0[i]:
                s = v0[i]
            s += eps[i]
            cap = max(gap, 0.0) / (0.5 * T)                     # randomness never walks anyone into the body ahead
            if s > cap:
                s = cap
            if s < 0.0:
                s = 0.0
            if s > 1.3 * v0[i]:
                s = 1.3 * v0[i]
            ux[i] = s * hx; uy[i] = s * hy
            pe = push[i]
            if crush > 0.0 and felt[i] > crush * F_leg:         # squeezed too hard: they stop pushing and brace
                pe = 0.0
            if s < pe:                                          # blocked and still trying: towards the door
                ux[i] += (pe - s) * ex; uy[i] += (pe - s) * ey
        for i in range(n):
            if not alive[i]:
                continue
            Gx = m[i] * (ux[i] - vx[i]) / tau - Fx[i]; Gy = m[i] * (uy[i] - vy[i]) / tau - Fy[i]
            G = math.sqrt(Gx * Gx + Gy * Gy)
            if G > F_leg:
                Gx *= F_leg / G; Gy *= F_leg / G
            vx[i] += dt * (Fx[i] + Gx) / m[i]; vy[i] += dt * (Fy[i] + Gy) / m[i]
            x[i] += dt * vx[i]; y[i] += dt * vy[i]
            if LX > 0:
                x[i] = x[i] % LX
            if alpha > 0.0:
                eps[i] += -eps[i] / beta * dt + alpha * math.sqrt(dt) * np.random.normal()


class Crowd:
    """People in a place with walls.

    walls   a list of [x1, y1, x2, y2]
    door    where everyone is heading, (x, y); None means straight on, towards +x
    box     the place's outer bounds, (x min, x max, y min, y max)
    ring    the length of a ring, if the place is one (x wraps round)
    values  anything in VALUES, to change it
    """

    def __init__(self, walls, box, door=None, ring=0.0, most=4000, seed=1, **values):
        self.p = dict(VALUES); self.p.update(values)
        unknown = set(values) - set(VALUES)
        if unknown:
            raise ValueError(f"unknown values: {sorted(unknown)}")
        self.P = np.array([self.p[q] for q in ORDER], float)
        self.walls = np.array(walls, float).reshape(-1, 4); self.box = np.array(box, float); self.ring = float(ring)
        self.goal = door is not None; self.door = door or (0.0, 0.0); self.most = most; self.seed = seed
        rng = self.rng = np.random.default_rng(seed); _seed(seed)
        self.v0 = np.clip(rng.normal(self.p["v0"], self.p["v0_sd"], most), 0.5, 2.2)
        self.r = np.clip(rng.normal(self.p["r"], self.p["r_sd"], most), 0.14, 0.24)
        self.m = np.clip(rng.normal(self.p["m"], self.p["m_sd"], most), 45, 110)
        self.push = np.full(most, self.p["s_push"])
        self.x, self.y, self.vx, self.vy, self.eps, self.total, self.felt = (np.zeros(most) for _ in range(7))
        self.alive = np.zeros(most, np.bool_); self.n = 0; self.frames = []

    def add(self, x, y, vx=0.0):
        i = self.n; self.x[i], self.y[i], self.vx[i] = x, y, vx; self.alive[i] = True; self.n += 1

    def free(self, x, y, gap):
        """Is there nobody within `gap` metres of this spot?"""
        n = self.n; dx = self.x[:n] - x; dy = self.y[:n] - y
        return not np.any(self.alive[:n] & (dx * dx + dy * dy < gap * gap))

    def run(self, seconds, dt=0.005):
        steps = int(round(seconds / dt)); self.total[:] = 0.0
        advance(self.x, self.y, self.vx, self.vy, self.eps, self.v0, self.r, self.m, self.push, self.alive, self.n, steps, dt,
                self.P, self.walls, self.ring, self.goal, float(self.door[0]), float(self.door[1]), self.box, self.total, self.felt)
        self.total /= max(steps, 1); a = self.alive[:self.n]
        if a.any() and np.hypot(self.vx[:self.n][a], self.vy[:self.n][a]).max() > 10.0:
            raise FloatingPointError("someone moved faster than 10 m/s: the step dt is too long for these forces")

    def record(self):
        """Keep this moment: x, y, vx, vy and the squeeze (the sum of the pushes on each person, in newtons)."""
        n = self.n; f = np.stack([self.x[:n], self.y[:n], self.vx[:n], self.vy[:n], self.total[:n]], 1).astype(np.float32)
        f[~self.alive[:n]] = np.nan; self.frames.append(f)

    def save(self, name, **about):
        n = max(len(f) for f in self.frames); rec = np.full((len(self.frames), n, 5), np.nan, np.float32)
        for i, f in enumerate(self.frames):
            rec[i, :len(f)] = f
        OUT.mkdir(exist_ok=True); np.save(OUT / f"{name}.npy", rec)
        about = dict(about, values=self.p, seed=self.seed, people=self.n, walls=self.walls.tolist(), radius=self.r[:n].round(4).tolist())
        (OUT / f"{name}.json").write_text(json.dumps(about)); return rec
