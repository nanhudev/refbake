"""Build or byte-check five self-contained GLB pairs using only local mathematics."""

import argparse
import json
import struct
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
from paint import atlases
from shapes import CASES, SIZE, distort, geometry, welded

HERE = Path(__file__).resolve().parent


def padded(data, char=b"\0"):
    return data + char * ((-len(data)) % 4)


def encode(points, faces, uv, atlas):
    # Explicit glTF encoding avoids renderer-specific extensions, time stamps,
    # material defaults and automatic remapping of seam vertices.
    smooth, reverse = welded(points, faces)
    if not (
        smooth.is_volume and smooth.body_count == 1 and smooth.area_faces.min() > 1e-10
    ):
        raise ValueError("Invalid geometry")
    normals = smooth.vertex_normals[reverse]
    binbuf = bytearray()
    views, accessors = [], []

    def append_block(data, target=None):
        record = {"buffer": 0, "byteOffset": len(binbuf), "byteLength": len(data)}
        if target is not None:
            record["target"] = target
        views.append(record)
        binbuf.extend(padded(data))
        return len(views) - 1

    def attr(data, kind, index=False):
        data = np.asarray(data, dtype="<u2" if index else "<f4")
        view = append_block(data.tobytes(order="C"), 34963 if index else 34962)
        item = {
            "bufferView": view,
            "componentType": 5123 if index else 5126,
            "count": len(data),
            "type": kind,
        }
        if kind == "VEC3" and not accessors:
            item["min"] = data.min(axis=0).tolist()
            item["max"] = data.max(axis=0).tolist()
        accessors.append(item)
        return len(accessors) - 1

    if len(points) >= 65535:
        raise ValueError("Too many vertices for uint16 indices")
    attributes = {
        "POSITION": attr(points, "VEC3"),
        "NORMAL": attr(normals, "VEC3"),
        "TEXCOORD_0": attr(uv, "VEC2"),
    }
    primitive = {
        "attributes": attributes,
        "indices": attr(faces.ravel(), "SCALAR", True),
        "material": 0,
        "mode": 4,
    }
    png = BytesIO()
    atlas.save(png, format="PNG", compress_level=8, optimize=False)
    image = {"bufferView": append_block(png.getvalue()), "mimeType": "image/png"}
    material = {
        "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
        "baseColorTexture": {"index": 0, "texCoord": 0},
        "metallicFactor": 0.0,
        "roughnessFactor": 0.74,
    }
    doc = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [primitive]}],
        "materials": [
            {
                "pbrMetallicRoughness": material,
                "alphaMode": "OPAQUE",
                "doubleSided": False,
            }
        ],
        "textures": [{"sampler": 0, "source": 0}],
        "samplers": [
            {"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}
        ],
        "images": [image],
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": len(binbuf)}],
    }
    text = padded(
        json.dumps(
            doc, ensure_ascii=True, allow_nan=False, separators=(",", ":")
        ).encode("ascii"),
        b" ",
    )
    head = struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(binbuf))
    return (
        head
        + struct.pack("<I4s", len(text), b"JSON")
        + text
        + struct.pack("<I4s", len(binbuf), b"BIN\0")
        + binbuf
    )


def build(key):
    p, faces, uv, charts = geometry(key)
    rough = distort(p, key)
    sharp, blur = atlases(charts)
    pair = {
        "truth": encode(p, faces, uv, sharp),
        "rough": encode(rough, faces, uv, blur),
    }
    a, b = p.astype("<f4").astype(float), rough.astype("<f4").astype(float)
    delta = (b[:, :2] - a[:, :2]) / np.ptp(a[:, :2], axis=0)
    if not (
        np.array_equal(a[:, 2], b[:, 2])
        and np.array_equal(a.min(0), b.min(0))
        and np.array_equal(a.max(0), b.max(0))
    ):
        raise ValueError("Depth or extents changed")
    info = {
        "id": key,
        "truth": key + "/truth.glb",
        "rough": key + "/rough.glb",
        "vertices": len(a),
        "triangles": len(faces),
        "span_xyz": np.ptp(a, axis=0).tolist(),
        "max_xy_displacement_in_spans": float(np.linalg.norm(delta, axis=1).max()),
        "max_abs_dz": float(np.abs(a[:, 2] - b[:, 2]).max()),
        "sha256": {name: sha256(blob).hexdigest() for name, blob in pair.items()},
    }
    return info, pair


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="rebuild in memory and compare bytes"
    )
    args = parser.parse_args()

    def emit(path, data):
        if args.check:
            if path.read_bytes() != data:
                raise ValueError("Reproduction failed for " + str(path))
        else:
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(data)

    cases = []
    for key in CASES:
        info, pair = build(key)
        for role, data in pair.items():
            emit(HERE / info[role], data)
        cases.append(info)
        print(
            key, info["triangles"], len(pair["truth"]), len(pair["rough"]), flush=True
        )
    manifest = {
        "schema": "textured-pairs/1",
        "up": "+Y",
        "front": "+Z",
        "height": 1,
        "center": [0, 0, 0],
        "atlas_size": [SIZE, SIZE],
        "cases": cases,
    }
    emit(
        HERE / "manifest.json", (json.dumps(manifest, indent=2) + "\n").encode("ascii")
    )


if __name__ == "__main__":
    main()
