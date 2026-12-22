"""Bake in surface space with independent visibility and detail weights."""

from dataclasses import dataclass

import cv2
import numpy as np
import xatlas

from .mesh import normals
from .raster import interp, raster, sample


def atlas(vertices, faces, size):
    pack = xatlas.PackOptions()
    pack.resolution = size
    pack.padding = max(4, int(size / 192))
    pack.bruteForce = False
    pack.bilinear = True
    charts = xatlas.ChartOptions()
    charts.max_iterations = 1
    charts.fix_winding = False
    unwrapped = xatlas.Atlas()
    unwrapped.add_mesh(
        np.ascontiguousarray(vertices, np.float32),
        np.ascontiguousarray(faces, np.uint32),
    )
    unwrapped.generate(chart_options=charts, pack_options=pack)
    mapping, indices, uv = unwrapped[0]
    # Some atlas implementations can reorder faces. Reconstruct the mapping
    # to the original face ids instead of assuming an arbitrary face order.
    if not np.array_equal(mapping[indices], faces):
        ordering = {tuple(sorted(f)): k for k, f in enumerate(faces)}
        ordered = np.empty_like(faces)
        for out, orig in zip(indices, mapping[indices]):
            fid = ordering[tuple(sorted(orig))]
            mates = dict(zip(orig, out))
            ordered[fid] = [mates[j] for j in faces[fid]]
        indices = ordered
        if not np.array_equal(mapping[indices], faces):
            raise ValueError("atlas")
    if not np.isfinite(uv).all():
        raise ValueError("atlas")
    return mapping, indices, uv


def smoothstep(x, lo, hi):
    x = np.clip((x - lo) / (hi - lo), 0, 1)
    return x * x * (3.0 - 2.0 * x)


def padded(image, valid, amount):
    """Nearest valid atlas extension for bilinear/mipmap filtering."""
    yy, xx = np.where(
        ~valid
        & (
            cv2.dilate(
                valid.astype(np.uint8),
                np.ones((amount * 2 + 1, amount * 2 + 1), np.uint8),
            )
            > 0
        )
    )
    if not len(yy):
        return image
    _, idx = cv2.distanceTransformWithLabels(
        (~valid).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    image[yy, xx] = image[valid][idx[yy, xx] - 1]
    return image


@dataclass
class Bake:
    layout: tuple
    normals: np.ndarray
    image: np.ndarray
    baseline: np.ndarray | None
    original: np.ndarray | None
    heatmap: np.ndarray
    stats: dict


def bake(
    mesh,
    camera,
    vertices,
    reference,
    mask,
    size=1024,
    *,
    comparisons=False,
    detail=1.0,
    layout=None,
    transition=0.34,
    progress=None,
):
    """Transfer only reference-facing texels; wholly occluded texels keep their base values.

    The high and low bands converge to the source at face-on texels. In the
    transition the low frequencies feather sooner, so printed edges survive.
    The optional naive baseline uses the exact same atlas and camera.
    """
    tick = progress or (lambda *a: None)
    tick("atlas")
    if layout is None:
        layout = atlas(vertices, mesh.faces, size)
    ix, faces, uv = layout
    coords = np.column_stack((uv[:, 0], 1 - uv[:, 1], np.zeros(len(ix)))) * size - 0.5
    fragments = raster(coords, faces, size, size, max_overdraw=96)
    valid = fragments.keep
    flat = np.flatnonzero(valid)
    if len(flat) < 20:
        raise ValueError("atlas")
    H = len(mask)
    proj = camera.project(vertices, H)
    nf = normals(vertices, mesh.faces)
    if np.mean((nf * mesh.normals).sum(1)) < 0:
        nf = -nf
    # Guard against seams introduced by duplicated vertices in an input GLB.
    if np.allclose(mesh.vertices, vertices):
        nf = mesh.normals
    tick("visibility")
    z = raster(proj, mesh.faces, H, H).depth
    inside = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    photo = reference.astype(np.float32) / 255
    inv = np.float32(mask)
    blur = cv2.GaussianBlur(inv, (0, 0), max(H * 0.008, 2))
    low = cv2.GaussianBlur(
        photo * inv[:, :, None], (0, 0), max(H * 0.008, 2)
    ) / np.maximum(blur[:, :, None], 0.001)
    shape = (size * size, 3)
    image = np.zeros(shape, np.uint8)
    cover = np.zeros(shape, np.uint8)
    naive = np.zeros_like(image) if comparisons else None
    base = np.zeros_like(image) if comparisons else None
    tick("bake")
    for start in range(0, len(flat), 180_000):
        idc = flat[start : start + 180_000]
        fid = fragments.face.ravel()[idc]
        weights = fragments.weights.reshape(-1, 2)[idc]
        xyz = interp(vertices, mesh.faces, fid, weights)
        v = camera.project(xyz, H)
        px = v[:, :2]
        n = interp(nf, mesh.faces, fid, weights)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-8)
        cosine = (n * camera.ray(xyz)).sum(1)
        # Depth uses the actual 3D texel position. Account for steep local
        # slopes without allowing a broad tolerance at silhouettes.
        ij = np.clip(np.rint(px).astype(np.int32), 0, H - 1)
        screen_z = z[ij[:, 1], ij[:, 0]]
        tolerance = (0.9 / (H * camera.scale)) / np.maximum(cosine, 0.19) + 0.0005
        gap = screen_z - v[:, 2]
        visibility = (1 - smoothstep(gap / tolerance, 0.86, 2.05)) * np.isfinite(
            screen_z
        )
        support = smoothstep(sample(inside, px), 0.1, max(2.0, 0.0031 * H))
        plausible = visibility * support
        front = smoothstep(cosine, 0.04, transition)
        original = mesh.paint(fid, weights)
        sharp = sample(photo, px)
        coarse = sample(low, px)
        # Transparent and occluded texels never receive any photo information.
        global_w = (plausible * front * detail)[:, None]
        high_w = (plausible * smoothstep(cosine, 0.045, transition * 0.58) * detail)[
            :, None
        ]
        approx = original + (coarse - original) * global_w + (sharp - coarse) * high_w
        image[idc] = np.rint(np.clip(approx, 0, 1) * 255).astype(np.uint8)
        cover[idc] = np.rint(global_w * 255).astype(np.uint8)
        if comparisons:
            use = sample(inv, px)[:, None] > 0.5
            naive[idc] = np.rint(np.where(use, sharp, original) * 255).astype(np.uint8)
            base[idc] = np.rint(original * 255).astype(np.uint8)

    def fill(arr):
        return (
            padded(arr.reshape(size, size, 3), valid, max(6, int(size / 180)))
            if arr is not None
            else None
        )

    return Bake(
        layout,
        nf,
        fill(image),
        fill(naive),
        fill(base),
        fill(cover),
        {
            "atlas": size,
            "covered_texels": len(flat),
            "photo_weight": float(cover[flat, 0].mean() / 255),
        },
    )
