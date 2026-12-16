"""Ambient animation for static assets: flames flicker, plants sway in the wind, windmill sails turn,
flags wave. Everything becomes a rigid-skinned rig with a looping clip "ambient" (the water waves of
gltf.py join the same clip), so engines play one clip per asset and get all of it.

Rest pose = the unanimated model; engines that ignore animation see exactly the static asset.
"""
from __future__ import annotations
import math
import numpy as np

from .palette import C
from .gltf import WAVE_PERIOD
from .characters import q

FPS = 12
FLAME = {C.FIRE, C.FIRE_CORE}


def _components(m, sel):
    """Connected components (shared vertex index) of the selected faces. Returns list of face-index arrays."""
    idx = np.where(sel)[0]
    if not len(idx):
        return []
    parent = {}

    def find(a):
        while parent.get(a, a) != a:
            parent[a] = parent.get(parent[a], parent[a]); a = parent[a]
        return a
    # vertex -> rounded position key, so touching primitives (separate vertex sets) also join
    keys = {i: tuple(np.round(m.v[i], 4)) for i in np.unique(m.f[idx])}
    for fi in idx:
        a, b, c = (keys[v] for v in m.f[fi])
        for x, y in ((a, b), (b, c)):
            rx, ry = find(x), find(y)
            if rx != ry:
                parent[rx] = ry
    groups = {}
    for fi in idx:
        groups.setdefault(find(keys[m.f[fi][0]]), []).append(fi)
    return [np.array(g) for g in groups.values()]


class Rig:
    def __init__(self, duration=WAVE_PERIOD, clip="ambient"):
        self.clip = clip
        self.joints = [{"name": "root", "parent": -1, "head": (0.0, 0.0, 0.0)}]
        self.tracks = {}
        self.duration = duration

    def joint(self, name, head, parent=0):
        self.joints.append({"name": name, "parent": parent, "head": tuple(float(x) for x in head)})
        return len(self.joints) - 1

    def track(self, ji, fn, path="rotation"):
        """fn(u in 0..1) -> euler degrees (rotation) | offset (translation) | (sx, sy, sz)."""
        n = int(round(self.duration * FPS)) + 1
        keys = []
        for k in range(n):
            u = k / (n - 1)
            v = fn(u)
            keys.append((self.duration * u, q(*v) if path == "rotation" else tuple(v)))
        self.tracks.setdefault(self.joints[ji]["name"], {})[path] = keys

    def keys(self, ji, path, keys):
        """Raw keys [(t, value)], value euler degrees for rotation."""
        self.tracks.setdefault(self.joints[ji]["name"], {})[path] = [
            (t, q(*v) if path == "rotation" else tuple(v)) for t, v in keys]

    def cycle(self, ji, start, delta, cycles=1, phase=0.0, wobble=None, eps=1e-3, path="translation", shape=None):
        """Value running start -> start + delta `cycles` times per clip, jumping back after each run
        (rain drops, snow flakes, smoke puffs). phase 0..1 shifts the run; wobble(u) adds an offset."""
        T = self.duration
        per = T / cycles
        wraps = [(c - phase) * per for c in range(cycles + 2) if 0 < (c - phase) * per < T]
        ends = {round(w - eps, 6) for w in wraps}
        times = set(np.linspace(0, T, int(round(T * FPS)) + 1).round(6).tolist()) | ends | {round(w, 6) for w in wraps}
        out = []
        for t in sorted(times):
            f = 1.0 if t in ends else ((t / per) + phase) % 1.0
            v = np.array(shape(f), float) if shape else np.array(start, float) + np.array(delta, float) * f
            if wobble:
                v = v + np.array(wobble(t / T), float)
            out.append((t, tuple(v)))
        self.tracks.setdefault(self.joints[ji]["name"], {})[path] = out

    def build(self, part_joints):
        return {"joints": self.joints, "part_joints": part_joints,
                "clips": {self.clip: {"duration": self.duration, "tracks": self.tracks}}, "water_clip": "ambient"}


def _rot_about(axis, deg):
    ax = np.array(axis, float); ax /= np.linalg.norm(ax)
    return tuple(ax * deg)          # small-angle: euler ~ axis * angle (used only for tiny sways)


S = lambda u, f=1, ph=0.0: math.sin(2 * math.pi * (u * f + ph))


# ------------------------------------------------------------------ passes
def flames(rig, m, fj, rng):
    """Every connected flame (FIRE / FIRE_CORE faces) gets its own flickering joint."""
    sel = np.isin(m.c, list(FLAME))
    comps = _components(m, sel)
    for k, faces in enumerate(comps[:24]):
        pts = m.v[m.f[faces]].reshape(-1, 3)
        base = np.array((pts[:, 0].mean(), pts[:, 1].min(), pts[:, 2].mean()))
        h = pts[:, 1].max() - base[1]
        w = max(np.ptp(pts[:, 0]), np.ptp(pts[:, 2]))
        if h < 0.02 or h < 1.15 * w:            # flames are taller than wide (fruit, embers stay still)
            continue
        ji = rig.joint(f"flame_{k}", base)
        fj[faces] = ji
        p1, p2, p3 = rng.uniform(0, 1, 3)
        f1, f2 = int(rng.integers(3, 6)), int(rng.integers(7, 11))
        rig.track(ji, lambda u, p1=p1, p2=p2, f1=f1, f2=f2: (
            1 - 0.07 * S(u, f2, p2), 1 + 0.16 * S(u, f1, p1) + 0.08 * S(u, f2, p2), 1 - 0.07 * S(u, f1, p1 + 0.3)), "scale")
        rig.track(ji, lambda u, p3=p3, f1=f1: (4 * S(u, f1 + 1, p3), 12 * S(u, 2, p3), 4 * S(u, f1, p3 + 0.5)))
    return len(comps)


def sway(rig, m, fj, rng, crown_y, center=(0.0, 0.0), amp=1.6, sectors=6, base_amp=0.0):
    """Wind: faces above crown_y move with a crown joint (gentle lean), split into sectors that rustle
    with their own phase. base_amp sways the whole plant from the ground (grass, flowers)."""
    pts = m.v[m.f].mean(1)
    if base_amp:
        jb = rig.joint("stem", (center[0], 0.0, center[1]))
        fj[:] = np.where(fj == 0, jb, fj)
        ph = rng.uniform(0, 1)
        rig.track(jb, lambda u: (base_amp * S(u, 2, ph), 0, base_amp * 0.7 * S(u, 3, ph + 0.25)))
        parent = jb
    else:
        parent = 0
    up = (pts[:, 1] > crown_y) & (fj == 0 if not base_amp else fj == parent)
    if not up.any():
        return
    jc = rig.joint("crown", (center[0], crown_y, center[1]), parent)
    ph = rng.uniform(0, 1)
    rig.track(jc, lambda u: (amp * S(u, 1, ph), 0.5 * amp * S(u, 2, ph + 0.1), amp * 0.8 * S(u, 1, ph + 0.27)))
    ang = np.arctan2(pts[:, 2] - center[1], pts[:, 0] - center[0])
    sec = ((ang + math.pi) / (2 * math.pi) * sectors).astype(int) % sectors
    for s in range(sectors):
        faces = np.where(up & (sec == s))[0]
        if not len(faces):
            continue
        a = 2 * math.pi * (s + 0.5) / sectors - math.pi
        cy = pts[faces, 1].mean()
        piv = (center[0] + math.cos(a) * 0.05, crown_y + (cy - crown_y) * 0.3, center[1] + math.sin(a) * 0.05)
        js = rig.joint(f"leaves_{s}", piv, jc)
        fj[faces] = js
        p = rng.uniform(0, 1)
        f = int(rng.integers(2, 4))
        rig.track(js, lambda u, p=p, f=f, a=a: (1.4 * amp * S(u, f, p) * math.cos(a), 0.8 * amp * S(u, f + 1, p), 1.4 * amp * S(u, f, p + 0.2) * math.sin(a)))


def mover(rig, m, fj, faces, name, pivot, kind, axis=(0, 0, 1), amp=15.0, turns=1, rng=None):
    ji = rig.joint(name, pivot)
    fj[faces] = ji
    ax = np.array(axis, float); ax /= np.linalg.norm(ax)
    if kind == "spin":
        rig.track(ji, lambda u: tuple(ax * 360 * turns * u))
    elif kind == "wave":
        ph = rng.uniform(0, 1) if rng is not None else 0.0
        rig.track(ji, lambda u: tuple(ax * (amp * S(u, 2, ph) + amp * 0.35 * S(u, 5, ph))))
    return ji


def overlay_joints(src, src_fj, ov):
    """Season overlay faces follow the joint of the nearest palette face."""
    if not len(ov.f):
        return np.zeros(0, int)
    a = src.v[src.f].mean(1); b = ov.v[ov.f].mean(1)
    out = np.zeros(len(b), int)
    for i in range(0, len(b), 512):
        d = ((b[i:i + 512, None, :] - a[None, :, :]) ** 2).sum(-1)
        out[i:i + 512] = src_fj[d.argmin(1)]
    return out


# ------------------------------------------------------------------ entry
SWAY = {  # asset id -> (crown height as fraction of model height or absolute "m", amplitude, sectors, base amplitude)
    "pine": (0.25, 1.2, 6, 0), "pine_snowy": (0.25, 1.0, 6, 0), "oak": (0.42, 1.6, 7, 0), "acacia": (0.5, 1.3, 6, 0),
    "palm": (0.9, 2.6, 10, 0.8), "bush": (0.0, 2.5, 5, 0), "dead_tree": (0.45, 1.6, 5, 0),
    "grass": (0.0, 5.0, 4, 3.0), "flowers": (0.0, 5.0, 5, 3.0), "fern": (0.0, 4.0, 6, 1.5), "reeds": (0.0, 5.0, 4, 3.0),
    "kelp": (0.0, 7.0, 5, 4.0), "ivy": None,
}


def ambient(asset_id, kit, parts, rng, movers=None):
    """Return a rig for the asset's ambient animation, or None if nothing moves."""
    if kit in ("character", "enemy", "animal"):
        return None
    pal = [i for i, (_, k) in enumerate(parts) if k in ("palette", "detail", "fringe")]
    if not pal:
        return None
    main = pal[0]
    m = parts[main][0]
    fj = np.zeros(len(m.f), int)
    rig = Rig(8.0 if movers and any(mv["kind"] == "spin" for mv in movers) else WAVE_PERIOD)
    for mv in movers or []:
        mover(rig, m, fj, mv["faces"], mv["name"], mv["pivot"], mv["kind"], mv.get("axis", (0, 0, 1)),
              mv.get("amp", 15.0), mv.get("turns", 1), rng)
    sw = SWAY.get(asset_id)
    if sw:
        crown, amp, sectors, base = sw
        hmax = m.v[:, 1].max()
        sway(rig, m, fj, rng, crown * hmax, amp=amp, sectors=sectors, base_amp=base)
    if kit not in ("terrain",):
        flames(rig, m, fj, rng)
    if len(rig.joints) == 1:
        return None
    part_joints = []
    for i, (pm, k) in enumerate(parts):
        if i == main:
            part_joints.append(fj)
        elif k in ("snow", "leaves", "detail", "palette"):
            part_joints.append(overlay_joints(m, fj, pm))
        else:
            part_joints.append(None)
    return rig.build(part_joints)
