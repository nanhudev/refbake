"""Silhouette registration with a bounded, smooth, depth-preserving screen warp."""

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .camera import score_masks
from .geometry import limit_motion
from .raster import raster, sample


def contour_normals(mask):
    img = mask.astype(np.uint8)
    edges = img - cv2.erode(img, np.ones((3, 3), np.uint8))
    y, x = np.nonzero(edges)
    xy = np.column_stack((x, y)).astype(np.float32)
    field = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 2)
    vertical, horizontal = np.gradient(field)
    normals = -np.stack([horizontal[y, x], vertical[y, x]], axis=1)
    return xy, normals / np.maximum(
        np.linalg.norm(normals, axis=1, keepdims=True), 1e-6
    )


def displacement(source, target, sigma):
    """Bidirectional, normal-aware contour correspondence and Gaussian extension."""
    h = len(source)
    a, u = contour_normals(source)
    b, v = contour_normals(target)
    if not len(a) or not len(b):
        return None
    ax = np.hstack([a, u * (sigma * 0.53)])
    bx = np.hstack([b, v * (sigma * 0.53)])
    da, ia = cKDTree(bx).query(ax)
    db, ib = cKDTree(ax).query(bx)
    p = np.concatenate([a, a[ib]], axis=0)
    flow = np.concatenate([b[ia] - a, b - a[ib]], axis=0)
    distances = np.r_[da, db].astype(np.float32)
    certainty = 1 / (1 + (distances / (2 * sigma)) ** 2)
    response = flow * np.minimum(
        1, sigma * 0.79 / np.maximum(np.linalg.norm(flow, axis=1, keepdims=True), 1e-5)
    )
    density = np.zeros((h, h, 3), np.float32)
    np.add.at(
        density,
        (p[:, 1].astype(int), p[:, 0].astype(int)),
        np.column_stack([response * certainty[:, None], certainty]),
    )
    md = cv2.GaussianBlur(density, (0, 0), sigma, borderType=cv2.BORDER_CONSTANT)
    out = md[:, :, :2] / (md[:, :, 2:] + 0.09 / (sigma * 2.507))
    # Bound local stretching before composing the update: no mirroring or flips.
    gy, gx = np.gradient(out, axis=(0, 1))
    norm = np.sqrt(np.sum(gy * gy + gx * gx, axis=2)).max()
    out *= min(1.0, 0.61 / max(1e-8, float(norm)))
    return out


def refine(mesh, camera, mask, strength=1.0, size=320, *, protect_back=True):
    target = (
        cv2.resize(
            mask.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST_EXACT
        )
        > 0
    )
    p0 = camera.project(mesh.vertices, size)
    indices = mesh.faces
    fragment = raster(p0, indices, size, size)
    score = score_masks(fragment.keep, target)
    info = {"initial_iou": score, "fit_resolution": size, "accepted_steps": 0}
    p = p0.copy()
    max_shift = 0.065 * size
    if strength > 0.0 and score > 0.49:
        # Keep most silhouette support near the rim. Back-facing normals
        # receive a gentler offset, never an independent texture projection.
        n = np.einsum("ij,ij->i", mesh.normals, camera.ray(mesh.vertices))
        preservation = (
            1.0 - 0.72 * np.clip((-n - 0.27) / 0.65, 0, 1) ** 2
            if protect_back
            else np.ones_like(n)
        )
        for fraction in (0.071, 0.044, 0.026, 0.014, 0.008, 0.005):
            if score >= 0.999:
                break
            field = displacement(fragment.keep, target, size * fraction)
            if field is None:
                break
            motion = sample(field, p[:, :2]) * preservation[:, None]
            offset = p[:, :2] + motion - p0[:, :2]
            offset *= np.minimum(
                1,
                max_shift
                / np.maximum(np.linalg.norm(offset, axis=1, keepdims=True), 1e-6),
            )
            test = p.copy()
            test[:, :2] = p0[:, :2] + offset
            candidate = raster(test, indices, size, size)
            new_score = score_masks(candidate.keep, target)
            if new_score > score:
                fragment, p, score = candidate, test, new_score
                info["accepted_steps"] += 1
    adjusted = p0[:, :2] + strength * (p[:, :2] - p0[:, :2])
    world = camera.at_depth(mesh.vertices, adjusted, size)
    if info["accepted_steps"] == 0:
        world = mesh.vertices.copy()
    else:
        world, info["guard"] = limit_motion(mesh.vertices, world, indices)
    projected = camera.project(world, size)
    info["final_iou"] = score_masks(raster(projected, indices, size, size).keep, target)
    if info["final_iou"] < info["initial_iou"]:
        world = mesh.vertices.copy()
        projected = p0
        info["final_iou"] = info["initial_iou"]
        info["guard"]["fallback"] = True
    info["max_displacement_fraction"] = float(
        np.linalg.norm(projected[:, :2] - p0[:, :2], axis=1).max() / size
    )
    info["low_match"] = bool(info["initial_iou"] <= 0.60)
    return world, info
