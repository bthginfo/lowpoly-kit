"""Minimal GLB writer: one flat-shaded mesh, palette texture + emissive mask, extras."""
import json
import struct
import numpy as np
from . import palette


def _pad(b, fill=b"\0"):
    return b + fill * (-len(b) % 4)


def write_glb(path, mesh, name, extras, colorway="summer"):
    tris = mesh.v[mesh.f].astype(np.float32)                 # F,3,3
    pos = tris.reshape(-1, 3)
    nrm = np.repeat(mesh.face_normals().astype(np.float32), 3, axis=0)
    uv = np.repeat(np.array([palette.uv(c) for c in mesh.c], np.float32), 3, axis=0)
    n = len(pos)
    idx = np.arange(n, dtype=np.uint16 if n < 65536 else np.uint32)
    has_emissive = bool(set(mesh.c.tolist()) & palette.EMISSIVE)

    blobs = [pos.tobytes(), nrm.tobytes(), uv.tobytes(), idx.tobytes(), palette.png(colorway)]
    if has_emissive:
        blobs.append(palette.png(colorway, emissive=True))
    views, buf, off = [], b"", 0
    targets = [34962, 34962, 34962, 34963, None, None]
    for b, t in zip(blobs, targets):
        v = {"buffer": 0, "byteOffset": off, "byteLength": len(b)}
        if t:
            v["target"] = t
        views.append(v); b = _pad(b); buf += b; off += len(b)

    material = {
        "name": "palette",
        "pbrMetallicRoughness": {"baseColorTexture": {"index": 0},
                                 "metallicFactor": 0.0, "roughnessFactor": 0.9},
    }
    images = [{"bufferView": 4, "mimeType": "image/png", "name": "palette"}]
    textures = [{"sampler": 0, "source": 0}]
    if has_emissive:
        images.append({"bufferView": 5, "mimeType": "image/png", "name": "palette_emissive"})
        textures.append({"sampler": 0, "source": 1})
        material["emissiveTexture"] = {"index": 1}
        material["emissiveFactor"] = [1.0, 1.0, 1.0]

    gltf = {
        "asset": {"version": "2.0", "generator": "lowpoly-kit"},
        "scene": 0, "scenes": [{"nodes": [0]}],
        "nodes": [{"name": name, "mesh": 0, "extras": extras}],
        "meshes": [{"name": name, "primitives": [{
            "attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2},
            "indices": 3, "material": 0}]}],
        "materials": [material],
        "textures": textures, "images": images,
        "samplers": [{"magFilter": 9728, "minFilter": 9728, "wrapS": 33071, "wrapT": 33071}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": n, "type": "VEC3",
             "min": pos.min(0).tolist(), "max": pos.max(0).tolist()},
            {"bufferView": 1, "componentType": 5126, "count": n, "type": "VEC3"},
            {"bufferView": 2, "componentType": 5126, "count": n, "type": "VEC2"},
            {"bufferView": 3, "componentType": 5123 if idx.dtype == np.uint16 else 5125,
             "count": n, "type": "SCALAR"},
        ],
        "bufferViews": views,
        "buffers": [{"byteLength": len(buf)}],
    }
    js = _pad(json.dumps(gltf, separators=(",", ":")).encode(), b" ")
    total = 12 + 8 + len(js) + 8 + len(buf)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<III", 0x46546C67, 2, total))
        fh.write(struct.pack("<II", len(js), 0x4E4F534A)); fh.write(js)
        fh.write(struct.pack("<II", len(buf), 0x004E4942)); fh.write(buf)
    return len(mesh.f)
