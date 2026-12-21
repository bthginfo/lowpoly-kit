"""Minimal GLB writer: flat-shaded primitives, shared palette texture, extras.

Materials (by name, identical in every file so engines can treat them alike):
  palette         opaque, palette texture (+ emissive mask when needed)
  palette_fringe  same, but takes the neighboring biome's palette (biome transitions)
  palette_detail  same palette as `palette`; small add-on geometry (roof shingles, ridge caps)
  water    alpha-blended, palette texture, low roughness
"""
import json
import struct
import numpy as np
from . import palette

WATER_ALPHA = 0.72


def _pad(b, fill=b"\0"):
    return b + fill * (-len(b) % 4)


WAVE_AMP = 0.022          # metres, water surface morph targets
WAVE_PERIOD = 4.0         # seconds; every ambient clip uses this period (or a divisor of it)


def wave_targets(v):
    """Two morph targets for water surfaces. Even, 2 m-periodic functions of the local x/z, so they
    agree across tile borders and quarter-turn rotations (terrain tiles are 2 m and rotate)."""
    x, z = v[:, 0], v[:, 2]
    t1 = 0.5 * (np.cos(np.pi * x) + np.cos(np.pi * z))
    t2 = np.cos(np.pi * x) * np.cos(np.pi * z) * 0.8 + 0.2 * np.cos(2 * np.pi * x) * np.cos(2 * np.pi * z)
    out = []
    for t in (t1, t2):
        d = np.zeros_like(v); d[:, 1] = t * WAVE_AMP
        out.append(d.astype(np.float32))
    return out


def wave_weights(duration=WAVE_PERIOD, n=17):
    ts = np.linspace(0, duration, n).astype(np.float32)
    ph = 2 * np.pi * ts / WAVE_PERIOD
    w = np.stack([np.sin(ph), np.cos(ph)], 1).astype(np.float32)
    return ts, w.reshape(-1)


def _paint(mesh, level):
    """Hand-painted look for hero parts, per corner (multiplies the palette colour):
    convex edges stay bright, hollows turn cool blue, a warm-top / cool-bottom gradient over the
    part (stronger on fur), and a faint per-face value jitter like brush strokes."""
    v, f = mesh.v, mesh.f
    fn = mesh.face_normals()
    t = v[f]
    area = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    vn = np.zeros_like(v)
    for k in range(3):
        np.add.at(vn, f[:, k], fn * area[:, None])
    vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12
    # convexity per vertex: mean of n . (v - neighbour) / |v - neighbour|
    acc = np.zeros(len(v)); cnt = np.zeros(len(v))
    for a, b in ((0, 1), (1, 2), (2, 0), (1, 0), (2, 1), (0, 2)):
        d = v[f[:, a]] - v[f[:, b]]
        L = np.linalg.norm(d, axis=1) + 1e-9
        np.add.at(acc, f[:, a], np.einsum("ij,ij->i", vn[f[:, a]], d) / L)
        np.add.at(cnt, f[:, a], 1)
    cv = acc / np.maximum(cnt, 1)
    s = max(np.percentile(np.abs(cv), 90), 1e-6)
    cv = np.clip(cv / s, -1, 1)[f].reshape(-1)
    cool = np.array((0.74, 0.82, 1.0)); warm = np.array((1.0, 0.985, 0.95))
    k_conc = np.clip(-cv, 0, 1)[:, None] * (0.8 if level == 2 else 0.35)
    out = (1 - k_conc) + k_conc * cool
    out = out * (1 - np.clip(cv, 0, 1)[:, None] * 0.0) # convex: keep full value
    y = t.reshape(-1, 3)[:, 1]
    g = np.clip((y - y.min()) / max(np.ptp(y), 1e-6), 0, 1) ** 0.75
    lo = np.array((0.7, 0.79, 0.98)) if level == 2 else np.array((0.86, 0.9, 0.98))
    out = out * (lo * (1 - g)[:, None] + warm * g[:, None])
    rng = np.random.default_rng(len(f))
    jit = np.repeat(1.0 - rng.uniform(0, 0.06 if level == 2 else 0.04, len(f)), 3)
    return out * jit[:, None]


def _finish(mesh):
    """Painted finish for every ordinary (flat-faceted) part, per corner, multiplied in:
    hollows a little cooler, faces turned away from a key light (upper front left) a soft lavender,
    and a faint per-face value jitter. Open borders count as flat, so modules that butt against each
    other (walls, roofs) get the same colour along the joint."""
    v, f = mesh.v, mesh.f
    fn = mesh.face_normals()
    t = v[f]
    area = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    vn = np.zeros_like(v)
    for k in range(3):
        np.add.at(vn, f[:, k], fn * area[:, None])
    vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12
    acc = np.zeros(len(v)); cnt = np.zeros(len(v))
    for a, b in ((0, 1), (1, 2), (2, 0), (1, 0), (2, 1), (0, 2)):
        d = v[f[:, a]] - v[f[:, b]]
        L = np.linalg.norm(d, axis=1) + 1e-9
        np.add.at(acc, f[:, a], np.einsum("ij,ij->i", vn[f[:, a]], d) / L)
        np.add.at(cnt, f[:, a], 1)
    cv = acc / np.maximum(cnt, 1)
    # boundary vertices (on an edge used by one face only) stay neutral
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    ue, ec = np.unique(e, axis=0, return_counts=True)
    bnd = np.zeros(len(v), bool); bnd[ue[ec == 1].ravel()] = True
    cv[bnd] = 0.0
    s = max(np.percentile(np.abs(cv), 90), 1e-6)
    cv = np.clip(cv / s, -1, 1)[f].reshape(-1)
    k_conc = np.clip(-cv, 0, 1)[:, None] * 0.3
    out = (1 - k_conc) + k_conc * np.array((0.78, 0.84, 1.0))
    L = np.array((-0.45, 0.75, 0.5)); L /= np.linalg.norm(L)
    lit = np.clip(fn @ L, 0, 1) ** 0.7
    shade = np.array((0.9, 0.9, 0.98))
    out = out * np.repeat(shade + (1 - shade) * lit[:, None], 3, axis=0)
    # deterministic per-face jitter from the face position (same face -> same value in every build)
    c = t.mean(1)
    h = np.sin(c @ np.array((12.9898, 78.233, 37.719)) * 43758.5453) % 1.0
    jit = np.repeat(1.0 - 0.035 * h, 3)
    return out * jit[:, None]


def _soft_normals(mesh, crease=52.0):
    """Per-corner normals averaged over the faces round a vertex that bend less than `crease`
    degrees from the corner's own face: soft surfaces that keep their hard edges."""
    fn = mesh.face_normals()
    t = mesh.v[mesh.f]
    area = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    cos_c = np.cos(np.radians(crease))
    out = np.repeat(fn, 3, axis=0).copy()
    by_v = {}
    for fi, tri in enumerate(mesh.f):
        for v in tri:
            by_v.setdefault(int(v), []).append(fi)
    for fi, tri in enumerate(mesh.f):
        for ci, v in enumerate(tri):
            fs = by_v[int(v)]
            ok = [g for g in fs if fn[g] @ fn[fi] > cos_c]
            n = (fn[ok] * area[ok, None]).sum(0)
            out[fi * 3 + ci] = n / max(np.linalg.norm(n), 1e-9)
    return out


def write_glb(path, parts, name, extras, colorway="summer", rig=None, finish=True, edges=None):
    """parts: Mesh, or list of (Mesh, "palette" | "water" | ...). Returns triangle count.

    rig (optional): {"joints": [{"name", "parent" (index or -1), "head" (x, y, z)}],
    "face_joint": [joint per face of parts[0]] or "part_joints": [per part: array or None (= joint 0)]
    (rigid skinning), "clips": {name: {"duration", "tracks": {joint: {"rotation": [(t, (x, y, z, w))],
    "translation": [(t, (dx, dy, dz))], "scale": [(t, (sx, sy, sz))]}}}}, "water_clip": clip name that
    also drives the water waves}. Translations are offsets from the joint's rest position.

    Water parts go into their own mesh (child node "water") with two wave morph targets; without a rig
    they get a clip "ambient" that animates the waves."""
    if not isinstance(parts, list):
        parts = [(parts, "palette")]
    if edges is not None:                                # soft carved edges, see lpk/bevel.py; edges = {"tile": bool, "budget": x}
        from . import bevel as bv
        allv = np.concatenate([m.v[np.unique(m.f)] for m, k in parts if len(m.f) and k not in ("snow", "leaves")])
        w = edges.get("width") or bv.width(float((allv.max(0) - allv.min(0)).max()))
        rig = dict(rig) if rig else None
        pj = list((rig or {}).get("part_joints") or [(rig or {}).get("face_joint")] + [None] * (len(parts) - 1))
        pj += [None] * (len(parts) - len(pj))
        parts, nr, hl = list(parts), [None] * len(parts), [None] * len(parts)
        for i, (m, k) in enumerate(parts):
            r = bv.bevel(m, w, edges.get("tile", False), edges.get("budget", 1.3), edges.get("sharp", 30.0), edges.get("strict", False) and k == "palette") if k in ("palette", "fringe", "detail") else None
            if r:
                parts[i] = (r[0], k); nr[i], hl[i] = r[2], r[3]
                if pj[i] is not None:
                    pj[i] = np.asarray(pj[i])[r[1]]
        if rig:
            rig["part_joints"] = pj
        nrm_edges, hl_edges = nr, hl
    else:
        nrm_edges, hl_edges = [None] * len(parts), [None] * len(parts)
    if any(k == "carved" for _, k in parts):             # hewn stones and turf on otherwise plain terrain tiles
        from . import bevel as bv
        parts, nrm_edges, hl_edges = list(parts), list(nrm_edges), list(hl_edges)
        for i, (m, k) in enumerate(parts):
            if k == "carved":
                r = bv.bevel(m, 0.022, budget=1.2)
                parts[i] = (r[0], "palette") if r else (m, "palette")
                if r:
                    nrm_edges[i], hl_edges[i] = r[2], r[3]
        join = True
    else:
        join = False
    pj_in = None
    if rig:
        pj_in = rig.get("part_joints") or [rig.get("face_joint")] + [None] * (len(parts) - 1)
    skin_in = (rig or {}).get("part_skin") or [None] * len(parts)
    soft_in = (rig or {}).get("part_soft") or [0] * len(parts)
    tex_in = (rig or {}).get("part_tex") or [0] * len(parts)
    nrm_in = (rig or {}).get("part_normals") or nrm_edges      # per corner, (faces, 3, 3)
    painter = (rig or {}).get("paint")                                    # see clay.Figure.paint
    clean, cjoints, csoft, ctex, cnrm, chl = [], [], [], [], [], []
    for pi, (m, k) in enumerate(parts):
        fj = None
        if len(m.f):
            t = m.v[m.f]
            area = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
            keep = area > 1e-9
            if rig:
                sk = skin_in[pi] if pi < len(skin_in) else None
                if sk is not None:
                    fj = (np.asarray(sk[0])[keep], np.asarray(sk[1])[keep])      # smooth skin: per corner
                else:
                    src = pj_in[pi] if pi < len(pj_in) else None
                    fj = np.asarray(src)[keep] if src is not None else np.zeros(int(keep.sum()), int)
            m = type(m)(m.v, m.f[keep], m.c[keep])
        if len(m.f):
            clean.append((m, k)); cjoints.append(fj); csoft.append(soft_in[pi] if pi < len(soft_in) else 0)
            ctex.append(tex_in[pi] if pi < len(tex_in) else 0)
            chl.append(hl_edges[pi][keep] if hl_edges[pi] is not None else None)
            cnrm.append((np.asarray(nrm_in[pi])[keep], pi) if nrm_in[pi] is not None else None)
    parts = clean
    kinds = []
    for _, k in parts:
        if k not in kinds:
            kinds.append(k)
    all_c = set(np.concatenate([m.c for m, _ in parts]).tolist())
    has_emissive = bool(all_c & palette.EMISSIVE)

    blobs, views, accessors = [], [], []

    def add_view(b, target=None):
        v = {"buffer": 0, "byteLength": len(b)}
        if target:
            v["target"] = target
        blobs.append(b); views.append(v); return len(views) - 1

    def acc(arr, ctype, typ, target=None, minmax=False, normalized=False):
        a = {"bufferView": add_view(arr.tobytes(), target), "componentType": ctype, "count": len(arr), "type": typ}
        if minmax:
            a["min"] = arr.min(0).tolist(); a["max"] = arr.max(0).tolist()
        if normalized:
            a["normalized"] = True
        accessors.append(a); return len(accessors) - 1

    solid_prims, water_prims, tris_total = [], [], 0
    merged = []

    def emit(at, material, weld=True):
        """Arrays per corner -> primitive; identical corners are stored once."""
        n = len(at["POSITION"]); idx = np.arange(n)
        if weld:
            raw = np.concatenate([np.ascontiguousarray(x).view(np.uint8).reshape(n, -1) for x in at.values()], 1)
            _, first, inv = np.unique(raw.view([("", raw.dtype, raw.shape[1])]).reshape(-1), return_index=True, return_inverse=True)
            o = np.argsort(first, kind="stable"); rank = np.empty_like(o); rank[o] = np.arange(len(o))      # keep file order
            idx, at = rank[inv.reshape(-1)], {k: x[first[o]] for k, x in at.items()}
        n = len(at["POSITION"]); idx = idx.astype(np.uint16 if n < 65536 else np.uint32)
        form = {"POSITION": (5126, "VEC3"), "NORMAL": (5126, "VEC3"), "TEXCOORD_0": (5126, "VEC2"), "TANGENT": (5126, "VEC4"),
                "COLOR_0": (5121, "VEC4"), "JOINTS_0": (5121, "VEC4"), "WEIGHTS_0": (5121, "VEC4")}
        return {"attributes": {k: acc(x, *form[k], 34962, minmax=k == "POSITION", normalized=k in ("COLOR_0", "WEIGHTS_0")) for k, x in at.items()},
                "indices": acc(idx, 5123 if idx.dtype == np.uint16 else 5125, "SCALAR", 34963), "material": material}
    hero_tex, hero_prims = [], []
    # one painted atlas per model: unwrap all painted parts together, bake once
    atlas_uv, atlas_tan = {}, {}
    paint_idx = [i for i, (_, k) in enumerate(parts) if ctex[i] and k != "water"]
    if paint_idx and not __import__("os").environ.get("LPK_NOPAINT"):
        from . import texbake
        vs, fs, cs, off = [], [], [], 0
        for i in paint_idx:
            m_ = parts[i][0]
            vs.append(m_.v); fs.append(m_.f + off); cs.append(m_.c); off += len(m_.v)
        V_, F_, C_ = np.concatenate(vs), np.concatenate(fs), np.concatenate(cs)
        U_ = V_; planes = None
        if painter and rig.get("part_region"):
            planes, base_ = [], 0
            for i in paint_idx:
                r_ = rig["part_region"][cnrm[i][1]]
                planes.append(np.full(len(parts[i][0].f), -1) if r_ is None else r_ + base_)
                base_ += 0 if r_ is None else int(r_.max()) + 1
            planes = np.concatenate(planes)
        if painter and rig.get("part_uv"):      # more texels for faces and trims, fewer for soles
            U_ = np.concatenate([parts[i][0].v * rig["part_uv"][cnrm[i][1]] for i in paint_idx])
        if painter and rig.get("part_rest"):   # painted in the modelling pose
            V_ = np.concatenate([rig["part_rest"][cnrm[i][1]] for i in paint_idx])
        store = (rig or {}).get("cache")
        uv_all = store["uv"] if store is not None and "uv" in store else texbake.unwrap(U_, F_, margin=0.004, tight=bool(painter), planes=planes)
        if store is not None:
            store["uv"] = uv_all
        if uv_all is not None:
            hero_req = max(ctex[i] for i in paint_idx) >= 512        # explicit hero parts may get a large atlas
            size = 1024 if (hero_req and len(F_) > 4500) else 512 if (hero_req or len(F_) > 2500) else 256
            if painter:
                size = int(rig.get("paint_size", 768))
                hero_tex.append(texbake.bake_field(V_, F_, uv_all, size, [(len(parts[i][0].f), *cnrm[i]) for i in paint_idx], painter, store, int(rig.get("normal_size", 512))))
            else:
                hero_tex.append(texbake.bake(V_, F_, C_, uv_all, size=size, colorway=colorway))
            tan_all = hero_tex[0][3] if painter else None
            pos_ = 0
            for i in paint_idx:
                n_ = len(parts[i][0].f) * 3
                atlas_uv[i] = uv_all[pos_:pos_ + n_]
                if painter:
                    atlas_tan[i] = tan_all[pos_ // 3:(pos_ + n_) // 3].reshape(-1, 4)
                pos_ += n_
    from .bake import ao as _ao
    solid_idx = [i for i, (_, k) in enumerate(parts) if k != "water"]
    ao_vals = dict(zip(solid_idx, _ao([parts[i][0] for i in solid_idx])))
    for pi_, ((mesh, kind), fj) in enumerate(zip(parts, cjoints)):
        tris = mesh.v[mesh.f].astype(np.float32)
        pos = tris.reshape(-1, 3)
        nrm = np.repeat(mesh.face_normals().astype(np.float32), 3, axis=0)
        if cnrm[pi_] is not None:
            nrm = cnrm[pi_][0].reshape(-1, 3).astype(np.float32)
        elif csoft[pi_]:
            nrm = _soft_normals(mesh, 30.0 if csoft[pi_] == 2 else 75.0).astype(np.float32)
        uv = np.repeat(np.array([palette.uv(c) for c in mesh.c], np.float32), 3, axis=0)
        hero = None
        if pi_ in atlas_uv:              # painted atlas shared by all painted parts (lpk/texbake.py)
            uvp = atlas_uv[pi_]
            uv = np.stack([uvp[:, 0], 1.0 - uvp[:, 1]], 1).astype(np.float32)   # glTF: v from the top
            hero = 0
        n = len(pos)
        at = {"POSITION": pos, "NORMAL": np.round(nrm, 5).astype(np.float32), "TEXCOORD_0": uv}
        if pi_ in atlas_tan:
            at["TANGENT"] = np.round(atlas_tan[pi_], 5).astype(np.float32)
        if pi_ in ao_vals and not painter and not __import__("os").environ.get("LPK_NOAO"):
            a = ao_vals[pi_][mesh.f].reshape(-1)
            if csoft[pi_] == 2:          # fur is all crevices: keep it bright, shade only the deep pockets
                a = 1 - (1 - a) * 0.55
            # painted look: occlusion cools towards blue instead of going grey (skylight bounce)
            rgb = np.stack([a ** 1.2, a ** 1.0, a ** 0.65], 1)
            if csoft[pi_]:
                rgb = rgb * _paint(mesh, csoft[pi_])
            elif finish and kind in ("palette", "detail"):
                rgb = rgb * _finish(mesh)
            if edges is not None or chl[pi_] is not None:        # painted edge light: chamfers full value, planes a touch below
                h_ = chl[pi_].reshape(-1, 1) if chl[pi_] is not None else 0.0
                rgb = np.minimum(rgb * (0.93 + 0.17 * h_), 1.0)
            rgb = rgb ** 2.2                                              # vertex colours are linear
            col = np.empty((n, 4), np.uint8)
            col[:, :3] = np.clip(np.round(rgb * 255), 0, 255).astype(np.uint8)
            col[:, 3] = 255
            at["COLOR_0"] = col
        if kind == "water":
            prim = emit(at, kinds.index(kind), weld=False)
            prim["targets"] = [{"POSITION": acc(d, 5126, "VEC3", 34962, minmax=True)} for d in wave_targets(pos)]
            water_prims.append(prim)
        else:
            if rig and isinstance(fj, tuple):
                jnt = fj[0].reshape(-1, 4).astype(np.uint8)
                w = fj[1].reshape(-1, 4).astype(np.float64)
                wgt = np.floor(w * 255 + 0.5).astype(np.int32)
                wgt[:, 0] += 255 - wgt.sum(1)                       # exact sum for normalized bytes
                wgt = wgt.astype(np.uint8)
                jnt = np.where(wgt == 0, 0, jnt).astype(np.uint8)  # no joint index without weight
                at["JOINTS_0"] = jnt
                at["WEIGHTS_0"] = wgt
            elif rig:
                jnt = np.zeros((n, 4), np.uint8); jnt[:, 0] = np.repeat(fj, 3)
                wgt = np.zeros((n, 4), np.uint8); wgt[:, 0] = 255
                at["JOINTS_0"] = jnt
                at["WEIGHTS_0"] = wgt
            if hero is not None and painter:  # all painted pieces of a figure in one draw call
                merged.append(at)
            elif join and kind == "palette":
                merged.append(at)
            else:
                prim = emit(at, kinds.index(kind)); solid_prims.append(prim)
                if hero is not None:
                    hero_prims.append((prim, hero))
        tris_total += len(mesh.f)
    if merged:
        prim = emit({k: np.concatenate([a[k] for a in merged]) for k in merged[0]}, 0)
        solid_prims.append(prim)
        if not join:
            hero_prims.append((prim, 0))

    images = [{"bufferView": add_view(palette.png(colorway)), "mimeType": "image/png", "name": "palette"}]
    textures = [{"sampler": 0, "source": 0}]
    has_gloss = bool(all_c & palette.GLOSS_SLOTS)
    if has_gloss:
        images.append({"bufferView": add_view(palette.mr_png()), "mimeType": "image/png", "name": "palette_surface"})
        textures.append({"sampler": 0, "source": len(images) - 1})
        gloss_tex = len(textures) - 1
    if has_emissive:
        images.append({"bufferView": add_view(palette.png(colorway, emissive=True)),
                       "mimeType": "image/png", "name": "palette_emissive"})
        textures.append({"sampler": 0, "source": len(images) - 1})
        emis_tex = len(textures) - 1

    materials = []
    for k in kinds:
        if k in ("palette", "fringe", "detail"):
            m = {"name": {"palette": "palette", "fringe": "palette_fringe", "detail": "palette_detail"}[k],
                 "pbrMetallicRoughness": {
                "baseColorTexture": {"index": 0}, "metallicFactor": 0.0, "roughnessFactor": 0.9}}
            if has_gloss:
                m["pbrMetallicRoughness"].update({"metallicRoughnessTexture": {"index": gloss_tex}, "metallicFactor": 1.0, "roughnessFactor": 1.0})
            if has_emissive:
                m["emissiveTexture"] = {"index": emis_tex}
                m["emissiveFactor"] = [1.0, 1.0, 1.0]
        elif k in ("snow", "leaves"):
            m = {"name": "season_" + k, "pbrMetallicRoughness": {
                "baseColorTexture": {"index": 0}, "metallicFactor": 0.0, "roughnessFactor": 0.95 if k == "snow" else 0.85}}
        elif k == "water":
            m = {"name": "water", "alphaMode": "BLEND", "pbrMetallicRoughness": {
                "baseColorTexture": {"index": 0}, "baseColorFactor": [1, 1, 1, WATER_ALPHA],
                "metallicFactor": 0.0, "roughnessFactor": 0.15}}
        else:
            raise ValueError(k)
        materials.append(m)
    for hi, (base_png, mr_png, *more) in enumerate(hero_tex):
        images.append({"bufferView": add_view(base_png), "mimeType": "image/png", "name": f"painted_{hi}"})
        textures.append({"sampler": 1, "source": len(images) - 1})
        images.append({"bufferView": add_view(mr_png), "mimeType": "image/png", "name": f"painted_{hi}_surface"})
        textures.append({"sampler": 1, "source": len(images) - 1})
        materials.append({"name": f"painted_{hi}", "pbrMetallicRoughness": {
            "baseColorTexture": {"index": len(textures) - 2}, "metallicRoughnessTexture": {"index": len(textures) - 1},
            "metallicFactor": 1.0, "roughnessFactor": 1.0}})
        if more:
            images.append({"bufferView": add_view(more[0]), "mimeType": "image/png", "name": f"painted_{hi}_normal"})
            textures.append({"sampler": 1, "source": len(images) - 1})
            materials[-1]["normalTexture"] = {"index": len(textures) - 1}
    for prim, hi in hero_prims:
        prim["material"] = len(materials) - len(hero_tex) + hi

    meshes, nodes = [], [{"name": name, "extras": extras}]
    water_node = None
    if solid_prims:
        meshes.append({"name": name, "primitives": solid_prims})
        if rig:
            nodes.append({"name": name + "_mesh", "mesh": 0, "skin": 0})
            nodes[0].setdefault("children", []).append(1)
        else:
            nodes[0]["mesh"] = 0
    if water_prims:
        meshes.append({"name": name + "_water", "primitives": water_prims, "weights": [0.0, 1.0]})
        water_node = len(nodes)
        nodes.append({"name": "water", "mesh": len(meshes) - 1})
        nodes[0].setdefault("children", []).append(water_node)

    skins, animations = None, []
    clips = dict(rig["clips"]) if rig else {}
    water_clips = []
    if water_node is not None:
        wc = (rig or {}).get("water_clip", "ambient")
        if wc not in clips:
            clips[wc] = {"duration": WAVE_PERIOD, "tracks": {}}
        water_clips = [wc]
    if rig:
        J = rig["joints"]
        heads = [np.array(j["head"], float) for j in J]
        jbase = len(nodes)
        for i, j in enumerate(J):
            rel = heads[i] - (heads[j["parent"]] if j["parent"] >= 0 else 0)
            nd = {"name": j["name"], "translation": [round(float(v), 5) for v in rel]}
            kids = [jbase + c for c, jj in enumerate(J) if jj["parent"] == i]
            if kids:
                nd["children"] = kids
            nodes.append(nd)
        roots = [jbase + i for i, j in enumerate(J) if j["parent"] < 0]
        nodes[0].setdefault("children", []).extend(roots)
        ibm = np.zeros((len(J), 4, 4), np.float32)
        for i, h in enumerate(heads):
            m4 = np.eye(4, dtype=np.float32); m4[:3, 3] = -h
            ibm[i] = m4.T                                     # column-major
        skins = [{"joints": [jbase + i for i in range(len(J))], "inverseBindMatrices": acc(ibm, 5126, "MAT4"),
                  "skeleton": roots[0]}]
        index = {j["name"]: i for i, j in enumerate(J)}
    for cname, clip in clips.items():
        samplers, channels = [], []
        for jname, tr in clip["tracks"].items():
            ji = index[jname]
            for path_, keys in tr.items():
                if not keys:
                    continue
                ts = np.array([k[0] for k in keys], np.float32)
                vals = np.array([k[1] for k in keys], np.float32)
                if path_ == "translation":
                    rest = heads[ji] - (heads[J[ji]["parent"]] if J[ji]["parent"] >= 0 else 0)
                    vals = (vals + rest).astype(np.float32)
                a_in = acc(ts.reshape(-1), 5126, "SCALAR")
                accessors[a_in]["min"] = [float(ts.min())]; accessors[a_in]["max"] = [float(ts.max())]
                a_out = acc(vals, 5126, "VEC4" if path_ == "rotation" else "VEC3")
                samplers.append({"input": a_in, "output": a_out, "interpolation": "LINEAR"})
                channels.append({"sampler": len(samplers) - 1, "target": {"node": jbase + ji, "path": path_}})
        if cname in water_clips:
            ts, w = wave_weights(clip["duration"])
            a_in = acc(ts, 5126, "SCALAR")
            accessors[a_in]["min"] = [float(ts.min())]; accessors[a_in]["max"] = [float(ts.max())]
            a_out = acc(w, 5126, "SCALAR")
            samplers.append({"input": a_in, "output": a_out, "interpolation": "LINEAR"})
            channels.append({"sampler": len(samplers) - 1, "target": {"node": water_node, "path": "weights"}})
        if channels:
            animations.append({"name": cname, "samplers": samplers, "channels": channels})

    buf, off = b"", 0
    for b, v in zip(blobs, views):
        v["byteOffset"] = off
        b = _pad(b); buf += b; off += len(b)

    gltf = {
        "asset": {"version": "2.0", "generator": "lowpoly-kit"},
        "scene": 0, "scenes": [{"nodes": [0]}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials, "textures": textures, "images": images,
        "samplers": [{"magFilter": 9728, "minFilter": 9728, "wrapS": 33071, "wrapT": 33071},
                     {"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}],
        "accessors": accessors, "bufferViews": views,
        "buffers": [{"byteLength": len(buf)}],
    }
    if skins:
        gltf["skins"] = skins
    if animations:
        gltf["animations"] = animations
    js = _pad(json.dumps(gltf, separators=(",", ":")).encode(), b" ")
    total = 12 + 8 + len(js) + 8 + len(buf)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<III", 0x46546C67, 2, total))
        fh.write(struct.pack("<II", len(js), 0x4E4F534A)); fh.write(js)
        fh.write(struct.pack("<II", len(buf), 0x004E4942)); fh.write(buf)
    return tris_total, [a["name"] for a in animations], {c: round(clips[c]["duration"], 3) for c in clips if any(a["name"] == c for a in animations)}
