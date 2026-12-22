"""Static, self-contained GLB geometry and diffuse colour access."""

import io
import json
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

from .raster import interp, sample


def linear_to_srgb(c):
    return np.where(
        c <= 0.0031308, c * 12.92, np.maximum(c, 0) ** (1 / 2.4) * 1.055 - 0.055
    )


def srgb_to_linear(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def check_container(raw):
    if len(raw) < 32 or len(raw) > 64_000_000:
        raise ValueError("invalid_glb")
    magic, ver, total, hsize, htag = struct.unpack_from("<4sIII4s", raw)
    if (
        magic != b"glTF"
        or ver != 2
        or len(raw) != total
        or htag != b"JSON"
        or hsize > 4_000_000
    ):
        raise ValueError("invalid_glb")
    h = json.loads(raw[20 : 20 + hsize])
    if any(
        x.get("uri") is not None for k in ["buffers", "images"] for x in h.get(k, [])
    ):
        raise ValueError("external_resources")
    if h.get("animations") or h.get("skins") or h.get("extensionsRequired"):
        raise ValueError("static_mesh_only")
    if len(h.get("buffers", [])) != 1 or any(
        x.get("sparse") for x in h.get("accessors", [])
    ):
        raise ValueError("invalid_glb")
    if (
        len(h.get("images", [])) > 8
        or len(h.get("nodes", [])) > 256
        or len(h.get("meshes", [])) > 64
    ):
        raise ValueError("mesh_limit")
    if sum(max(0, int(x["count"])) for x in h.get("accessors", [])) > 6_000_000:
        raise ValueError("mesh_limit")
    if len(h.get("accessors", [])) > 2048 or any(
        x.get("mode", 4) != 4 or x.get("targets")
        for m in h.get("meshes", [])
        for x in m.get("primitives", [])
    ):
        raise ValueError("static_mesh_only")
    parent = set()
    children = [n.get("children", []) for n in h.get("nodes", [])]
    for c in children:
        for j in c:
            if j in parent or j < 0 or j >= len(children):
                raise ValueError("invalid_glb")
            parent.add(j)
    stack = list(set(range(len(children))) - parent)
    seen = 0
    while stack:
        i = stack.pop()
        seen += 1
        stack.extend(children[i])
    if seen != len(children):
        raise ValueError("invalid_glb")


@dataclass
class Surface:
    vertices: np.ndarray
    faces: np.ndarray
    normals: np.ndarray
    colours: np.ndarray
    uv: np.ndarray
    images: list
    materials: np.ndarray

    def paint(self, ids, weights):
        values = interp(self.colours, self.faces, ids, weights)
        if self.images:
            which = self.materials[ids]
            for m, image in enumerate(self.images):
                use = which == m
                if not use.any():
                    continue
                uvs = interp(self.uv, self.faces, ids[use], weights[use])
                uvs[:, 1] = 1 - uvs[:, 1]
                uvs = np.where((uvs < 0) | (uvs > 1), np.mod(uvs, 1), uvs)
                xy = uvs * np.array([image.shape[1], image.shape[0]], np.float32) - 0.5
                values[use] *= sample(image, xy) / 255.0
        return values.clip(0, 1)

    def vertex_rgb(self):
        if not self.images:
            return self.colours
        rgb = self.colours.copy()
        for m, im in enumerate(self.images):
            ids = np.unique(self.faces[self.materials == m].reshape(-1))
            uv = self.uv[ids].copy()
            uv[:, 1] = 1 - uv[:, 1]
            rgb[ids] *= (
                sample(im, uv * np.array([im.shape[1], im.shape[0]]) - 0.5) / 255.0
            )
        return rgb


def load_surface(glb, *, vertex_srgb=False):
    raw = glb if isinstance(glb, bytes) else Path(glb).read_bytes()
    check_container(raw)
    scene = trimesh.load_scene(
        io.BytesIO(raw), file_type="glb", process=False, allow_remote=False
    )
    vs, fs, ns, cs, uv, im, mt = [], [], [], [], [], [], []
    off = 0
    for node in scene.graph.nodes_geometry:
        transform, key = scene.graph[node]
        m = scene.geometry[key].copy()
        if not isinstance(m, trimesh.Trimesh):
            raise ValueError("static_mesh_only")  # noqa: TRY004 - unsupported GLB primitive
        m.apply_transform(transform)
        if off + len(m.vertices) > 600_000 or len(m.faces) > 450_000:
            raise ValueError("mesh_limit")
        if (
            not np.isfinite(m.vertices).all()
            or (m.faces < 0).any()
            or (m.faces >= len(m.vertices)).any()
        ):
            raise ValueError("invalid_glb")
        s = m.visual
        public_colour = np.full((len(m.vertices), 3), 0.755, np.float32)
        mat_id = -1
        texcoord = np.zeros((len(m.vertices), 2), np.float32)
        if s.kind == "texture":
            material = s.material
            if hasattr(material, "to_pbr"):
                material = material.to_pbr()
            factor = getattr(material, "baseColorFactor", None)
            public_colour[:] = (
                linear_to_srgb(np.asarray(factor[:3]) / 255.0)
                if factor is not None
                else 1
            )
            tex = getattr(material, "baseColorTexture", None)
            if tex is not None and s.uv is not None:
                if tex.width * tex.height > 20_000_000:
                    raise ValueError("image_limit")
                mat_id = len(im)
                im.append(np.asarray(tex.convert("RGB")))
                texcoord[:] = s.uv
        elif s.kind == "vertex":
            public_colour[:] = np.asarray(s.vertex_colors)[:, :3] / 255.0
            if not vertex_srgb:
                public_colour[:] = linear_to_srgb(public_colour)
        if not np.isfinite(texcoord).all():
            raise ValueError("invalid_glb")
        cs.append(public_colour)
        uv.append(texcoord)
        mt.append(np.full(len(m.faces), mat_id, np.int32))
        vs.append(m.vertices)
        fs.append(m.faces + off)
        ns.append(m.vertex_normals)
        off += len(m.vertices)
    if not off or sum(map(len, fs)) > 450_000:
        raise ValueError("mesh_limit")
    return Surface(
        np.vstack(vs).astype(np.float32),
        np.vstack(fs).astype(np.int32),
        np.vstack(ns).astype(np.float32),
        np.vstack(cs),
        np.vstack(uv),
        im,
        np.concatenate(mt),
    )


def safe_normals(vectors, vertices, faces):
    from .geometry import normalized, triangles

    n = np.asarray(vectors, dtype=np.float64).copy()
    bad = (~np.isfinite(n).all(axis=1)) | (np.linalg.norm(n, axis=1) < 1e-9)
    if bad.any():
        cross = triangles(vertices, faces)
        order = np.argsort(np.linalg.norm(cross, axis=1))
        for face in order:
            ids = faces[face]
            n[ids[bad[ids]]] = cross[face]
        n[np.linalg.norm(n, axis=1) < 1e-24] = [0, 1, 0]
    return normalized(n).astype(np.float32)


def targets(tree):
    def mark(accessor, target):
        node = tree["accessors"][accessor]
        if "bufferView" in node:
            tree["bufferViews"][node["bufferView"]]["target"] = target

    for m in tree["meshes"]:
        for entry in m["primitives"]:
            if "indices" in entry:
                mark(entry["indices"], 34963)
            for accessor in entry["attributes"].values():
                mark(accessor, 34962)


def normals(vertices, faces):
    v = vertices[faces]
    cross = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    out = np.zeros_like(vertices)
    for k in range(3):
        np.add.at(out, faces[:, k], cross)
    return safe_normals(out, vertices, faces)


def write_glb(mesh, vertices, norm, layout, image, name="RefBake"):
    ix, faces, uv = layout
    pbr = trimesh.visual.material.PBRMaterial(
        name="BaseColor",
        baseColorTexture=Image.fromarray(image),
        metallicFactor=0.0,
        roughnessFactor=0.78,
        doubleSided=False,
    )
    visuals = trimesh.visual.texture.TextureVisuals(uv=uv, material=pbr)
    geo = trimesh.Trimesh(
        vertices=vertices[ix],
        faces=faces,
        vertex_normals=safe_normals(norm, vertices, mesh.faces)[ix],
        visual=visuals,
        process=False,
        validate=False,
    )
    s = trimesh.Scene()
    s.add_geometry(geo, node_name=name, geom_name=name)
    return trimesh.exchange.gltf.export_glb(
        s, include_normals=True, tree_postprocessor=targets
    )
