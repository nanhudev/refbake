"""Local fold prevention and conservative tests for new triangle intersections."""

import numpy as np


def filter_shells(vertices, faces):
    """Remove zero-thickness duplicate sheets from generated isosurfaces.

    Simplification can collapse a tiny island into two opposite copies of one
    face. Only the optional generator uses this. Supplied GLBs retain their
    original triangles.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    faces = np.asarray(faces, dtype=np.int32)
    ordered = np.sort(faces, axis=1)
    _, label, counts = np.unique(
        ordered, axis=0, return_inverse=True, return_counts=True
    )
    f = faces[
        (counts[label.reshape(-1)] == 1) & (np.diff(ordered, axis=1) > 0).all(axis=1)
    ]
    if not len(f):
        raise ValueError("flat_input")
    i = f.ravel()
    j = np.roll(f, -1, axis=1).ravel()
    edges = coo_matrix((np.ones(len(i), np.uint8), (i, j)), shape=(len(vertices),) * 2)
    _, group = connected_components(edges, directed=False)
    labels = group[f[:, 0]]
    freq = np.bincount(labels)
    f = f[freq[labels] >= min(16, max(1, int(freq.max() * 0.001)))]
    used, index = np.unique(f.ravel(), return_inverse=True)
    return vertices[used], index.reshape(-1, 3).astype(np.int32)


def triangles(points, faces):
    p = points[faces].astype(np.float64)
    return np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])


def normalized(norms):
    return norms / np.maximum(np.linalg.norm(norms, axis=1, keepdims=True), 1e-30)


def morton(points):
    """Interleave the low ten bits of each coordinate, producing Z-order keys."""
    p = (points - points.min(axis=0)) / np.maximum(np.ptp(points, axis=0), 1e-10)
    x = np.uint32(p * 1023)
    for step, mask in (
        (16, 0x030000FF),
        (8, 0x0300F00F),
        (4, 0x030C30C3),
        (2, 0x09249249),
    ):
        x = (x | (x << step)) & mask
    return x[:, 0] | (x[:, 1] << 1) | (x[:, 2] << 2)


def candidates(points, faces):
    """Bottom-up bounding boxes followed by a simultaneous self-overlap walk."""
    vertices = points[faces]
    lo, hi = vertices.min(1), vertices.max(1)
    order = np.argsort(morton(lo + hi), kind="stable")
    levels = [(lo[order], hi[order])]
    while len(levels[-1][0]) > 1:
        a, b = levels[-1]
        starts = np.arange(0, len(a), 2)
        levels.append(
            (
                np.minimum.reduceat(a, starts, axis=0),
                np.maximum.reduceat(b, starts, axis=0),
            )
        )
    left = right = np.zeros(1, np.int32)
    for lo, hi in reversed(levels[:-1]):
        # Skip pathological coincident surfaces before materializing quadratic arrays.
        if len(left) > 900_000:
            return None
        i = (left[:, None] * 2 + np.array([0, 0, 1, 1], np.int32)).ravel()
        j = (right[:, None] * 2 + np.array([0, 1, 0, 1], np.int32)).ravel()
        valid = (i <= j) & (j < len(lo))
        i, j = i[valid], j[valid]
        valid = np.ones(len(i), bool)
        for d in range(3):
            valid &= (lo[i, d] <= hi[j, d]) & (lo[j, d] <= hi[i, d])
        left, right = i[valid], j[valid]
    if len(left) > 1_500_000:
        return None
    a, b = order[left], order[right]
    possible = a != b
    for x in range(3):
        for y in range(3):
            possible &= faces[a, x] != faces[b, y]
    return np.stack([a[possible], b[possible]], axis=-1)


def crossing(points, faces, pairs):
    """Strict edge-through-face intersections. Contacts and coplanar faces are excluded."""

    def hits(s, t):
        a, b, c = t.transpose(1, 0, 2)
        u, v = b - a, c - a
        n = np.cross(u, v)
        distances = ((s - a[:, None]) * n[:, None]).sum(axis=2)
        scale = np.linalg.norm(n, axis=1) * 1e-10
        found = np.zeros(len(s), bool)
        for e in range(3):
            e2 = (e + 1) % 3
            da, db = distances[:, e], distances[:, e2]
            k = np.flatnonzero(
                (np.minimum(da, db) < -scale) & (np.maximum(da, db) > scale)
            )
            f = da[k] / (da[k] - db[k])
            q = s[k, e] - a[k] + f[:, None] * (s[k, e2] - s[k, e])
            r = n[k]
            area = (r * r).sum(1)
            x = (np.cross(q, v[k]) * r).sum(1)
            y = (np.cross(u[k], q) * r).sum(1)
            eps = 1e-7 * area
            found[k] |= (x > eps) & (y > eps) & (x + y < area - eps)
        return found

    result = np.empty(len(pairs), bool)
    for start in range(0, len(pairs), 50000):
        piece = pairs[start : start + 50000]
        a, b = (
            points[faces[piece[:, 0]]].astype(float),
            points[faces[piece[:, 1]]].astype(float),
        )
        result[start : start + len(piece)] = hits(a, b) | hits(b, a)
    return result


def limit_motion(points, target, faces):
    """Backtrack locally where a proposed step folds or introduces a crossing.

    Apply identical movement at coincident UV-seam vertices. If the check
    exceeds budget or fails to converge, fall back to unmodified geometry.
    """
    _, representative, labels = np.unique(
        points, axis=0, return_inverse=True, return_index=True
    )
    labels = labels.reshape(-1)
    displacement = (target - points)[representative]
    step = np.ones(len(representative), np.float32)
    initial = triangles(points, faces)
    area = np.linalg.norm(initial, axis=1)
    directions = normalized(initial)
    rounds = 0
    for _ in range(52):
        new = points + (step[:, None] * displacement)[labels]
        normal = triangles(new, faces)
        length = np.linalg.norm(normal, axis=1)
        dot = np.sum(normal * directions, axis=1)
        bad = (area > 1e-20) & ((dot < 0.15 * length) | (length < 0.05 * area))
        if bad.any():
            step[np.unique(labels[faces[bad]])] *= 0.5
            continue
        pairs = candidates(new, faces)
        if pairs is None or rounds >= 8:
            break
        active = pairs[crossing(new, faces, pairs)]
        added = active[~crossing(points, faces, active)]
        if len(added) == 0:
            return new, {
                "limited_vertices": int(np.count_nonzero(step[labels] < 1)),
                "collision_steps": rounds,
                "fallback": False,
            }
        rounds += 1
        step[np.unique(labels[faces[added.ravel()]])] *= 0.5
    return points.copy(), {
        "limited_vertices": len(points),
        "collision_steps": rounds,
        "fallback": True,
    }
