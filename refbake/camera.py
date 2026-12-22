"""Reference camera search combining mask support and low-frequency appearance.

All transforms map world points into a square camera with the subject framed in
the centre. The stored transform leaves the object's original units untouched.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .raster import interp, raster


def square_frame(image, alpha, side=1024):
    make = np.asarray(alpha) > 127
    if not make.any():
        raise ValueError("empty_matte")
    x, y, w, h = cv2.boundingRect(make.astype(np.uint8))
    if min(w, h) < 12 or make.sum() < 300:
        raise ValueError("empty_matte")
    factor = 0.87 * side / max(w, h)
    matrix = np.array(
        [
            [factor, 0, (side - 1) / 2 - factor * (x + (w - 1) / 2)],
            [0, factor, (side - 1) / 2 - factor * (y + (h - 1) / 2)],
        ]
    )
    rgb = cv2.warpAffine(
        np.asarray(image).astype(np.uint8), matrix, (side, side), flags=cv2.INTER_LINEAR
    )
    mask = (
        cv2.warpAffine(np.asarray(alpha).astype(np.uint8), matrix, (side, side)) > 127
    )
    return rgb, mask


@dataclass(frozen=True)
class Camera:
    origin: np.ndarray
    unit: float
    rotation: np.ndarray
    scale: float
    offset: np.ndarray
    perspective: float
    angles: tuple

    def local(self, points):
        return ((points - self.origin) / self.unit) @ self.rotation.T

    def project(self, points, size):
        p = self.local(points)
        inv = 1 / np.maximum(1 - self.perspective * p[:, 2], 0.25)
        p[:, 0] = (p[:, 0] * inv * self.scale + self.offset[0]) * size - 0.5
        p[:, 1] = (-p[:, 1] * inv * self.scale + self.offset[1]) * size - 0.5
        return p

    def at_depth(self, points, uv, size):
        p = self.local(points)
        p[:, :2] = (
            ((uv + 0.5) / size - self.offset)
            * (1 - self.perspective * p[:, 2:3])
            / self.scale
        )
        p[:, 1] *= -1
        return (p @ self.rotation) * self.unit + self.origin

    def ray(self, positions):
        local = self.local(positions)
        direct = -local * self.perspective
        direct[:, 2] += 1.0
        return (
            direct / np.maximum(np.linalg.norm(direct, axis=1, keepdims=True), 1e-8)
        ) @ self.rotation

    def as_json(self):
        return {
            k: (v.tolist() if isinstance(v, np.ndarray) else v)
            for k, v in vars(self).items()
        }


def score_masks(a, b):
    return float(np.count_nonzero(a & b) / max(1, np.count_nonzero(a | b)))


def fit_camera(mesh, rgb, mask, expected_front=False, angles=None):
    vv = mesh.vertices
    origin = (vv.min(0) + vv.max(0)) * 0.5
    unit = float(np.ptp(vv, axis=0).max())
    if unit < 1e-8:
        raise ValueError("flat_input")
    p = (vv - origin) / unit
    # Fixed surface samples keep the search independent of vertex density.
    tris = p[mesh.faces]
    weights = np.linalg.norm(
        np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1
    ).astype(float)
    if weights.sum() < 1e-8:
        raise ValueError("flat_input")
    rng = np.random.default_rng(12)
    ids = rng.choice(len(weights), size=18000, p=weights / weights.sum())
    uv = rng.random((len(ids), 2), dtype=np.float32)
    uv[uv.sum(1) > 1] = 1 - uv[uv.sum(1) > 1]
    sample_pts = interp(p, mesh.faces, ids, uv)
    colour = mesh.paint(ids, uv)
    size = 80
    target = (
        cv2.resize(
            mask.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST_EXACT
        )
        > 0
    )
    ref = (
        cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
        / 255.0
    )
    x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
    centre = np.array(
        [(x + w / 2) / mask.shape[1], (y + h / 2) / mask.shape[0]], np.float32
    )
    extent = np.array([w / len(mask), h / len(mask)], np.float32)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    keypoints = sample_pts if len(p) > 60000 else p

    def pose(a, e, r, fov):
        rr = (
            Rotation.from_euler("yxz", [-a, e, -r], degrees=True)
            .as_matrix()
            .astype(np.float32)
        )
        pts = keypoints @ rr.T
        xy = pts[:, :2] / np.maximum(1 - fov * pts[:, 2:3], 0.25)
        xy[:, 1] *= -1
        bot, top = xy.min(0), xy.max(0)
        wh = top - bot
        scale = float((wh * extent).sum() / max((wh * wh).sum(), 1e-8))
        return Camera(
            origin,
            unit,
            rr,
            scale,
            centre - (top + bot) * (0.5 * scale),
            float(fov),
            (float(a), float(e), float(r)),
        )

    def loss(params):
        camera = pose(*params)
        projected = sample_pts @ camera.rotation.T
        xy = projected[:, :2] / np.maximum(
            1 - camera.perspective * projected[:, 2:3], 0.25
        )
        xy[:, 1] *= -1
        ij = np.clip(
            ((xy * camera.scale + camera.offset) * size).astype(np.int32), 0, size - 1
        )
        address = ij[:, 1] * size + ij[:, 0]
        nearest = np.full(size * size, -np.inf, np.float32)
        np.maximum.at(nearest, address, projected[:, 2])
        seen = nearest[address] == projected[:, 2]
        guess = (
            cv2.morphologyEx(
                np.isfinite(nearest).reshape(size, size).astype(np.uint8),
                cv2.MORPH_CLOSE,
                kernel,
            )
            > 0
        )
        overlap = score_masks(guess, target)
        good = seen & target.flat[address]
        mae = (
            np.mean(np.abs(colour[good] - ref[ij[good, 1], ij[good, 0]]))
            if good.any()
            else 1.0
        )
        penalty = (
            0.00048 * (abs(params[0]) + abs(params[1]))
            if expected_front
            else 0.000008 * abs(params[0])
        )
        return float(
            1.0
            - overlap
            + 0.56 * mae
            + penalty
            + 0.00095 * abs(params[2])
            + 0.003 * params[3]
        )

    if angles is not None:
        return pose(*angles)
    if expected_front:
        options = [
            (a, e, 0, q) for a in (0,) for e in (-12, -6, 0, 6, 12) for q in (0, 0.33)
        ]
    else:
        options = [(a, e, 0, 0.18) for e in (-30, 0, 30) for a in range(-180, 180, 20)]
    error, best = min((loss(k), k) for k in options)
    for step in [5, 2.5, 1] if expected_front else [12, 6, 3, 1.5]:
        for j in [0, 1, 2, 3]:
            for delta in [-1, 1]:
                delta *= step if j != 3 else min(0.22, step * 0.066)
                par = list(best)
                par[j] += delta
                if not (
                    0 <= par[3] <= 0.64 and abs(par[2]) <= 23 and abs(par[1]) <= 70
                ):
                    continue
                value = loss(par)
                if value < error:
                    error, best = value, tuple(par)
    return pose(*best)


def camera_preview(mesh, camera, vertices, size=512, colour=(236, 237, 235)):
    a = raster(camera.project(vertices, size), mesh.faces, size, size)
    valid = a.keep
    img = np.empty((size, size, 3), np.uint8)
    img[:] = colour
    img[valid] = np.clip(
        mesh.paint(a.face[valid], a.weights[valid]) * 255 + 0.5, 0, 255
    ).astype(np.uint8)
    return img, valid
