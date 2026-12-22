"""Deterministic, depth-tested triangle coverage in image or UV space.

Coordinates are in pixels, pixel centres at integers, larger z is nearer.
Triangles are expanded in bounded batches, never into an F x H x W tensor.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class Fragments:
    face: np.ndarray
    depth: np.ndarray
    weights: np.ndarray

    @property
    def keep(self):
        return self.face >= 0


def raster(vertices, faces, width, height, *, max_overdraw=48, batch=400_000):
    f = np.asarray(faces, dtype=np.int32)
    a, b, c = np.asarray(vertices, dtype=np.float32)[f].transpose(1, 0, 2)
    low = np.minimum(np.minimum(a[:, :2], b[:, :2]), c[:, :2])
    high = np.maximum(np.maximum(a[:, :2], b[:, :2]), c[:, :2])
    lim = np.array((width, height))
    lo = np.clip(np.ceil(low - 1e-4), 0, lim).astype(np.int32)
    hi = np.clip(np.floor(high + 1e-4) + 1, 0, lim).astype(np.int32)
    dx, dy = np.maximum(hi - lo, 0).T
    ab, ac = b - a, c - a
    det = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
    area = np.where(np.abs(det) > 1e-9, dx * dy, 0)
    end = np.cumsum(area, dtype=np.int64)
    pixels = width * height
    if not len(end) or end[-1] > pixels * max_overdraw + 4 * len(f):
        raise ValueError("raster_budget")
    depth = np.full(pixels, -np.inf, np.float32)
    ids = np.full(pixels, -1, np.int32)
    uv = np.zeros((pixels, 2), np.float32)
    begin = np.r_[0, end[:-1]]
    total = int(end[-1])
    for start in range(0, total, batch):
        flat = np.arange(start, min(start + batch, total), dtype=np.int64)
        tri = np.searchsorted(end, flat, "right")
        local = flat - begin[tri]
        x = lo[tri, 0] + local % dx[tri]
        y = lo[tri, 1] + local // dx[tri]
        vx = x.astype(np.float32) - a[tri, 0]
        vy = y.astype(np.float32) - a[tri, 1]
        u = (vx * ac[tri, 1] - vy * ac[tri, 0]) / det[tri]
        v = (vy * ab[tri, 0] - vx * ab[tri, 1]) / det[tri]
        inside = (u >= -1e-5) & (v >= -1e-5) & (u + v <= 1.00001)
        idx = (x[inside] + width * y[inside]).astype(np.int32)
        tri, u, v = tri[inside], u[inside], v[inside]
        z = a[tri, 2] + u * ab[tri, 2] + v * ac[tri, 2]
        np.maximum.at(depth, idx, z)
        seen = z == depth[idx]
        idx, tri = idx[seen], tri[seen]
        ids[idx] = tri
        uv[idx, 0], uv[idx, 1] = u[seen], v[seen]
    return Fragments(
        ids.reshape(height, width),
        depth.reshape(height, width),
        uv.reshape(height, width, 2),
    )


def interp(values, faces, face_ids, weights):
    tri = np.asarray(faces)[face_ids]
    v = np.asarray(values, dtype=np.float32)
    a, b, c = v[tri[:, 0]], v[tri[:, 1]], v[tri[:, 2]]
    return a + (b - a) * weights[:, :1] + (c - a) * weights[:, 1:]


def sample(array, xy):
    """Bilinear sampling with border extension."""
    h, w = array.shape[:2]
    x = np.clip(xy[:, 0], 0, w - 1)
    y = np.clip(xy[:, 1], 0, h - 1)
    i, j = x.astype(np.int32), y.astype(np.int32)
    i1, j1 = np.minimum(i + 1, w - 1), np.minimum(j + 1, h - 1)
    tx = (x - i).astype(np.float32)
    ty = (y - j).astype(np.float32)
    if array.ndim == 3:
        tx, ty = tx[:, None], ty[:, None]
    a = array[j, i] * (1 - tx) + array[j, i1] * tx
    b = array[j1, i] * (1 - tx) + array[j1, i1] * tx
    return a * (1 - ty) + b * ty
