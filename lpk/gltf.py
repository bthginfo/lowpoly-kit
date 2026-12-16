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


def write_glb(path, parts, name, extras, colorway="summer"):
    """parts: Mesh, or list of (Mesh, "palette" | "water"). Returns triangle count."""
    if not isinstance(parts, list):
        parts = [(parts, "palette")]
    clean = []
    for m, k in parts:
        if len(m.f):
            t = m.v[m.f]
            area = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
            keep = area > 1e-9
            m = type(m)(m.v, m.f[keep], m.c[keep])
        if len(m.f):
            clean.append((m, k))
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

    prims, tris_total = [], 0
    for mesh, kind in parts:
        tris = mesh.v[mesh.f].astype(np.float32)
        pos = tris.reshape(-1, 3)
        nrm = np.repeat(mesh.face_normals().astype(np.float32), 3, axis=0)
        uv = np.repeat(np.array([palette.uv(c) for c in mesh.c], np.float32), 3, axis=0)
        n = len(pos)
        idx = np.arange(n, dtype=np.uint16 if n < 65536 else np.uint32)
        a0 = len(accessors)
        accessors += [
            {"bufferView": add_view(pos.tobytes(), 34962), "componentType": 5126, "count": n, "type": "VEC3",
             "min": pos.min(0).tolist(), "max": pos.max(0).tolist()},
            {"bufferView": add_view(nrm.tobytes(), 34962), "componentType": 5126, "count": n, "type": "VEC3"},
            {"bufferView": add_view(uv.tobytes(), 34962), "componentType": 5126, "count": n, "type": "VEC2"},
            {"bufferView": add_view(idx.tobytes(), 34963),
             "componentType": 5123 if idx.dtype == np.uint16 else 5125, "count": n, "type": "SCALAR"},
        ]
        prims.append({"attributes": {"POSITION": a0, "NORMAL": a0 + 1, "TEXCOORD_0": a0 + 2},
                      "indices": a0 + 3, "material": kinds.index(kind)})
        tris_total += len(mesh.f)

    images = [{"bufferView": add_view(palette.png(colorway)), "mimeType": "image/png", "name": "palette"}]
    textures = [{"sampler": 0, "source": 0}]
    if has_emissive:
        images.append({"bufferView": add_view(palette.png(colorway, emissive=True)),
                       "mimeType": "image/png", "name": "palette_emissive"})
        textures.append({"sampler": 0, "source": 1})

    materials = []
    for k in kinds:
        if k in ("palette", "fringe", "detail"):
            m = {"name": {"palette": "palette", "fringe": "palette_fringe", "detail": "palette_detail"}[k],
                 "pbrMetallicRoughness": {
                "baseColorTexture": {"index": 0}, "metallicFactor": 0.0, "roughnessFactor": 0.9}}
            if has_emissive:
                m["emissiveTexture"] = {"index": 1}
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

    buf, off = b"", 0
    for b, v in zip(blobs, views):
        v["byteOffset"] = off
        b = _pad(b); buf += b; off += len(b)

    gltf = {
        "asset": {"version": "2.0", "generator": "lowpoly-kit"},
        "scene": 0, "scenes": [{"nodes": [0]}],
        "nodes": [{"name": name, "mesh": 0, "extras": extras}],
        "meshes": [{"name": name, "primitives": prims}],
        "materials": materials, "textures": textures, "images": images,
        "samplers": [{"magFilter": 9728, "minFilter": 9728, "wrapS": 33071, "wrapT": 33071}],
        "accessors": accessors, "bufferViews": views,
        "buffers": [{"byteLength": len(buf)}],
    }
    js = _pad(json.dumps(gltf, separators=(",", ":")).encode(), b" ")
    total = 12 + 8 + len(js) + 8 + len(buf)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<III", 0x46546C67, 2, total))
        fh.write(struct.pack("<II", len(js), 0x4E4F534A)); fh.write(js)
        fh.write(struct.pack("<II", len(buf), 0x004E4942)); fh.write(buf)
    return tris_total
